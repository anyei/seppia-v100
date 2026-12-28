#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/moe/down_kq_sm70.h"
#include "kernels/moe/kq_lane_sm70.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Decode-time expert down matrices on the V100: int8 dot products for the pairs that exist, no emulated tensor-core
// products. docs/v100/TECHNICAL.md.
namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_dn_h = 2048, k_dn_i = 512, k_dn_experts = 256;
constexpr int k_dn_rows = 32;                 // rows per block, two per warp
constexpr int k_dn_threads = k_dn_rows * 16;  // one lane per 32 weights
constexpr int k_dn_slots = k_topk * k_max_m;

template <ExpertFormat kF>
constexpr int k_dn_row_bytes = static_cast<int>(expert_row_bytes(kF, k_dn_i));
// 16-byte pieces that cover two rows; a Q6_K row starts at any multiple of 4.
template <ExpertFormat kF>
constexpr int k_dn_pieces = (2 * k_dn_row_bytes<kF> + (kF == ExpertFormat::q6_k ? 12 : 0) + 15) / 16;

template <ExpertFormat kF>
struct DownSmem {
    uint4 x[k_dn_slots][k_dn_i / 16];
    // Per 32 activations. Q6_K: k_float_bias - 32 * (sum of each 16); else -(sum of 32) and scale, as floats.
    int2 sum[k_dn_slots][k_dn_i / 32];
    float scale[k_dn_slots][k_dn_i / 32];  // expert weight * step of the activations (Q6_K)
    float acc[k_max_m][k_dn_threads];
    uint4 row[k_dn_rows / 2][k_dn_pieces<kF>];
    uint64_t umask[k_dn_slots];
    int uexp[k_dn_slots];
    float wts[k_dn_slots];
    float out[k_max_m][k_dn_rows];
    uint32_t hi_for_lo[32];
    uint8_t first_lo_slot[k_dn_experts];
    int nuniq;
};

template <ExpertFormat kF, bool Tree>
__global__ void __launch_bounds__(k_dn_threads, 1)
moe_down_kq_sm70_kernel(const uint4* __restrict__ q8_qs, const float2* __restrict__ q8_ds, const int32_t* __restrict__ idx,
                        const float* __restrict__ wts, const uint8_t* __restrict__ w, int m,
                        const float* __restrict__ conv_w, float* __restrict__ conv_state, float* __restrict__ out,
                        float* __restrict__ conv_hist, const uint64_t* __restrict__ tree_mask) {
    extern __shared__ __align__(16) uint8_t raw[];
    auto& sm = *reinterpret_cast<DownSmem<kF>*>(raw);
    constexpr bool k_q6 = kF == ExpertFormat::q6_k;
    constexpr int k_rb = k_dn_row_bytes<kF>;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int tile = static_cast<int>(blockIdx.x), nslots = m * k_topk;

#pragma unroll 1
    for (int i = tid; i < nslots * k_dn_i / 32; i += k_dn_threads) {
        int s[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 x = __ldg(q8_qs + 2 * i + h);
            sm.x[0][2 * i + h] = x;
            s[h] = __dp4a(static_cast<int>(x.x), 0x01010101, 0);
            s[h] = __dp4a(static_cast<int>(x.y), 0x01010101, s[h]);
            s[h] = __dp4a(static_cast<int>(x.z), 0x01010101, s[h]);
            s[h] = __dp4a(static_cast<int>(x.w), 0x01010101, s[h]);
        }
        const float f = __ldg(q8_ds + i).x * __ldg(wts + (i >> 4));
        if constexpr (k_q6) {
            sm.sum[0][i] = make_int2(k_float_bias - 32 * s[0], k_float_bias - 32 * s[1]);
            sm.scale[0][i] = f;
        } else {
            sm.sum[0][i] = make_int2(__float_as_int(-static_cast<float>(s[0] + s[1])), __float_as_int(f));
        }
    }
#pragma unroll
    for (int t = 0; t < k_max_m; ++t) sm.acc[t][tid] = 0.0f;
    if (warp == 0) {
        load_wts_and_compact_warp0<k_dn_experts>(idx, wts, nslots, sm.uexp, sm.umask, sm.wts, &sm.nuniq, sm.first_lo_slot,
                                                 sm.hi_for_lo);
    }
    __syncthreads();

    const int n = sm.nuniq;
    const int row = tile * k_dn_rows + warp * 2;
    const int lead = k_q6 ? row * k_rb & 15 : 0;
    const int pieces = k_q6 ? (lead + 2 * k_rb + 15) >> 4 : k_dn_pieces<kF>;  // not one more: the matrix may end there
    const uint8_t* const w_row = w + static_cast<std::size_t>(row) * k_rb - lead + lane * 16;
    struct Raw { uint4 a, b; };
    const auto load = [&](int u) {
        const auto* const p = reinterpret_cast<const uint4*>(w_row + static_cast<std::size_t>(sm.uexp[u]) * (k_dn_h * k_rb));
        Raw r;
        r.a = p[0];
        if (lane + 32 < pieces) r.b = p[32];
        return r;
    };
    Raw cur, next, after;
    if (n > 0) cur = load(0);
    if (n > 1) next = load(1);
    const auto* const my_row = reinterpret_cast<const uint32_t*>(sm.row[warp]) + (lead + (lane >> 4) * k_rb) / 4;

#pragma unroll 1
    for (int u = 0; u < n; ++u) {
        if (u + 2 < n) after = load(u + 2);
        sm.row[warp][lane] = cur.a;
        if (lane + 32 < pieces) sm.row[warp][lane + 32] = cur.b;
        __syncwarp();
        const LaneWeights v = unpack<kF>(my_row, (lane >> 3) & 1, lane & 7);
        __syncwarp();
        cur = next;
        next = after;
        // Bit t * 8 + k: token t uses this expert as its k-th.
        const uint2 mask = *reinterpret_cast<const uint2*>(&sm.umask[u]);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            uint32_t left = part ? mask.y : mask.x;
            while (left != 0u) {
                const int slot = part * 32 + 31 - __clz(static_cast<int>(left));
                left ^= 1u << (slot & 31);
                const uint4* const x = sm.x[slot] + 2 * (lane & 15);
                const int2 sum = sm.sum[slot][lane & 15];
                int s[2] = {k_q6 ? sum.x : k_float_bias, sum.y};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 y = x[h];
                    int& to = s[k_q6 ? h : 0];
                    to = __dp4a(static_cast<int>(v.w[4 * h]), static_cast<int>(y.x), to);
                    to = __dp4a(static_cast<int>(v.w[4 * h + 1]), static_cast<int>(y.y), to);
                    to = __dp4a(static_cast<int>(v.w[4 * h + 2]), static_cast<int>(y.z), to);
                    to = __dp4a(static_cast<int>(v.w[4 * h + 3]), static_cast<int>(y.w), to);
                }
                constexpr float k_bias = 12582912.0f;
                const float r = k_q6 ? fmaf(v.d.x, __int_as_float(s[0]) - k_bias, v.d.y * (__int_as_float(s[1]) - k_bias))
                                     : fmaf(v.d.x, __int_as_float(s[0]) - k_bias, v.d.y * __int_as_float(sum.x));
                float& acc = sm.acc[slot >> 3][tid];
                acc = fmaf(k_q6 ? sm.scale[slot][lane & 15] : __int_as_float(sum.y), r, acc);
            }
        }
    }

#pragma unroll 1
    for (int t = 0; t < m; ++t) {
        float s = sm.acc[t][tid];
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if ((lane & 15) == 0) sm.out[t][tid >> 4] = round_bf16(s);
    }
    __syncthreads();
    apply_down_epilogue<k_dn_rows, Tree, k_dn_h>(tile, m, sm.out, conv_w, conv_state, out, conv_hist, tree_mask);
}

}  // namespace

bool down_kq_sm70(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts, const Expert& expert,
                  const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
                  const uint64_t* tree_mask, const Workspace& ws, const LaunchPolicy& policy, cudaStream_t stream) {
    const std::size_t blocks = static_cast<std::size_t>(m) * k_topk * (k_dn_i / 32);
    const std::size_t qs_bytes = math::align_up(blocks * 32, 256u);
    if (policy.cc < 70 || policy.cc >= 80 || ws.scratch == nullptr || ws.scratch_bytes < qs_bytes + blocks * sizeof(float2)) {
        return false;
    }
    const auto launch = [&](auto fmt_c) {
        constexpr ExpertFormat k_f = decltype(fmt_c)::value;
        const int smem_limit = policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 96 * 1024;
        if (static_cast<int>(sizeof(DownSmem<k_f>)) > smem_limit) return false;  // sm_75 has 64 KB
        auto* const qs = static_cast<uint32_t*>(ws.scratch);
        auto* const ds = reinterpret_cast<float2*>(static_cast<uint8_t*>(ws.scratch) + qs_bytes);
        launch_quantize_q8_mma_u4(act_bf16, m * k_topk, k_dn_i, qs, ds, false, stream);
        dispatch_bool(tree_mask != nullptr, [&](auto tree_c) {
            auto* const kernel = moe_down_kq_sm70_kernel<k_f, decltype(tree_c)::value>;
            set_dynamic_smem_once(kernel, sizeof(DownSmem<k_f>));
            kernel<<<k_dn_h / k_dn_rows, k_dn_threads, sizeof(DownSmem<k_f>), stream>>>(
                reinterpret_cast<const uint4*>(qs), ds, idx, wts,
                static_cast<const uint8_t*>(expert.w2), m, conv_w, conv_state, out_f32, conv_hist_f32, tree_mask);
            CUDA_CHECK(cudaGetLastError());
        });
        return true;
    };
    switch (expert.w2_format) {
        case ExpertFormat::q4_k: return launch(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{});
        case ExpertFormat::q5_k: return launch(std::integral_constant<ExpertFormat, ExpertFormat::q5_k>{});
        case ExpertFormat::q6_k: return launch(std::integral_constant<ExpertFormat, ExpertFormat::q6_k>{});
        default: return false;
    }
}

}  // namespace seppia::kernels::moe::detail
