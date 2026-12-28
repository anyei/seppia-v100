#include "kernels/attn/mla_prefill_sm70.h"

#include "core/cuda_check.h"
#include "kernels/attn/mla_common.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/sm70_gemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::mla::detail {
namespace {

using sm70gemm::mma_m8n8k4;

constexpr int k_warps = 16, k_heads = 64, k_rows = 16;
constexpr int k_hg = k_heads / 8;         // groups of eight heads
constexpr int k_rg = k_rows / 8;          // groups of eight rows
constexpr int k_ks = k_latent_dim / 4;    // groups of four dimensions
constexpr int k_parts = 14;               // pieces of the work for a token of a small batch; at most 32, always the same number

// All matrices lie as [group of eight rows][four values along k][row], so the lanes of a warp load 256 bytes in a row.
struct Smem {
    static constexpr std::size_t k_q = 0;
    static constexpr std::size_t k_kv = k_q + k_heads * k_latent_dim * 2;
    static constexpr std::size_t k_part = k_kv + k_rows * k_latent_dim * 2;
    static constexpr std::size_t k_p = k_part + 2u * k_heads * k_rows * sizeof(float);
    static constexpr std::size_t k_alpha = k_p + k_heads * k_rows * 2;
    static constexpr std::size_t k_ids = k_alpha + k_heads * sizeof(float);
    static constexpr std::size_t k_flags = k_ids + k_rows * sizeof(int32_t);
    static constexpr std::size_t k_bytes = k_flags + 2 * sizeof(uint32_t);
};
static_assert(Smem::k_bytes <= 98304);

__device__ __forceinline__ uint32_t half_bits(float v) { return __half_as_ushort(__float2half_rn(v)); }

// Split: the work for a token is cut into k_parts pieces, a piece is every k_parts-th tile. gridDim.y blocks share them; how many
// that are changes no bit. Each piece leaves its sums (o_part, by head, piece and dimension) and its largest score and sum of
// weights (ml_part, by head and piece) to dual_branch_join_sm70_kernel.
template <bool Split>
__global__ void __launch_bounds__(k_warps * 32, 1)
dual_branch_prefill_sm70_kernel(DualBranchArgs args, YarnCoeff yc, float softmax_scale, float* o_part, float2* ml_part) {
    extern __shared__ __align__(16) uint8_t smem[];
    auto* const s_q = reinterpret_cast<uint2*>(smem + Smem::k_q);
    auto* const s_kv = reinterpret_cast<uint2*>(smem + Smem::k_kv);
    auto* const s_part = reinterpret_cast<float2*>(smem + Smem::k_part);
    auto* const s_p = reinterpret_cast<uint2*>(smem + Smem::k_p);
    auto* const s_alpha = reinterpret_cast<float*>(smem + Smem::k_alpha);
    auto* const s_ids = reinterpret_cast<int32_t*>(smem + Smem::k_ids);
    auto* const s_flags = reinterpret_cast<uint32_t*>(smem + Smem::k_flags);

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    // See mma_m8n8k4: row p of a, column p of b; results for rows row0 + (e & 2), columns col0 + (e & 1) + (e & 4).
    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int row0 = (lane & 1) + ((lane >> 4) << 2), col0 = lane & 2;

    const int tok = static_cast<int>(blockIdx.x);
    int part = Split ? static_cast<int>(blockIdx.y) : 0;
    const int pos = args.pos_dev != nullptr ? __ldg(args.pos_dev + tok) : args.pos_base + tok;
    const int clen = args.compress_len_dev != nullptr ? __ldg(args.compress_len_dev) : args.compress_len;
    const int n_comp = clen > 0 && args.compressed_cache != nullptr ? min(clen, (pos + 1) / args.compress_ratio) : 0;

    int win_start = 0, win_end = 0;
    if (args.window_cache != nullptr && args.window_size > 0 && args.ring_slots > 0) {
        if (args.is_bidirectional_block) {
            const int first = args.pos_dev != nullptr ? __ldg(args.pos_dev) : args.pos_base;
            win_start = max(0, first - args.window_size);
            win_end = first + args.batch;
        } else {
            win_start = max(0, pos - args.window_size + 1);
            win_end = pos + 1;
        }
    }
    const int n_win = max(0, win_end - win_start);
    const int n_sel = n_comp > 0 ? (args.selected_indices != nullptr ? args.max_selected : n_comp) : 0;
    const int32_t* const sel =
        args.selected_indices != nullptr ? args.selected_indices + static_cast<std::size_t>(tok) * args.max_selected : nullptr;

    {   // The queries: this lane takes four values of head r.
        const auto* const q = static_cast<const uint16_t*>(args.q_bf16) + static_cast<std::size_t>(tok) * args.q_heads * k_latent_dim;
#pragma unroll 1
        for (int u = warp; u < k_hg * k_ks / 4; u += k_warps) {
            const int hg = u & (k_hg - 1), k = (u / k_hg) * 4 + (lane >> 3), r = hg * 8 + (lane & 7);
            uint2 v = make_uint2(0u, 0u);
            if (r < args.q_heads) {
                const uint2 b = __ldg(reinterpret_cast<const uint2*>(q + static_cast<std::size_t>(r) * k_latent_dim) + k);
                v.x = half_bits(__uint_as_float(b.x << 16)) | (half_bits(__uint_as_float(b.x & 0xFFFF0000u)) << 16);
                v.y = half_bits(__uint_as_float(b.y << 16)) | (half_bits(__uint_as_float(b.y & 0xFFFF0000u)) << 16);
            }
            s_q[(hg * k_ks + k) * 8 + (lane & 7)] = v;
        }
    }

    float o[k_hg][8];                    // sums for eight dimensions of all heads
    const int head = tid >> 3;           // in the softmax eight lanes share a head
    float m, l;                          // of that head: largest score so far, sum of exp(score - m)
next_piece:
#pragma unroll
    for (int hg = 0; hg < k_hg; ++hg) {
#pragma unroll
        for (int e = 0; e < 8; ++e) o[hg][e] = 0.0f;
    }
    m = -1e30f;
    l = 0.0f;

#pragma unroll 1
    for (int first = part * k_rows; first < n_win + n_sel; first += k_rows * (Split ? k_parts : 1)) {
        __syncthreads();
        if (warp == 0) {
            // Rows of this tile: ring places first, then chosen compressed rows. Bit j: row j counts; bit 16 + j: there may be more.
            int id = 0;
            bool valid = false, more = false;
            const int i = first + lane;
            if (lane < k_rows && i < n_win) {
                id = -1 - (win_start + i) % args.ring_slots;  // negative: from the ring
                valid = more = true;
            } else if (lane < k_rows && i < n_win + n_sel) {
                id = sel != nullptr ? __ldg(sel + (i - n_win)) : i - n_win;
                more = id >= 0;
                valid = more && id < n_comp;
            }
            if (lane < k_rows) s_ids[lane] = id;
            const uint32_t v = __ballot_sync(0xFFFFFFFFu, valid), w = __ballot_sync(0xFFFFFFFFu, more);
            if (lane == 0) {
                s_flags[0] = v;
                s_flags[1] = w;
            }
        }
        __syncthreads();
        const uint32_t valid = s_flags[0];
        if (s_flags[1] == 0u) break;
        if (valid == 0u) continue;

#pragma unroll
        for (int i = 0; i < k_rg * k_ks / 4 / k_warps; ++i) {
            const int u = warp + i * k_warps, rg = u & (k_rg - 1), k = (u / k_rg) * 4 + (lane >> 3), j = rg * 8 + (lane & 7);
            uint2 v = make_uint2(0u, 0u);
            if ((valid >> j) & 1u) {
                const int id = s_ids[j];
                const uint8_t* const row =
                    id < 0 ? static_cast<const uint8_t*>(args.window_cache) + static_cast<std::size_t>(-1 - id) * k_latent_row_fp16_bytes
                           : static_cast<const uint8_t*>(args.compressed_cache) +
                                 paged_row_offset(id, k_latent_row_fp16_bytes, args.block_table, args.page_tokens);
                v = __ldg(reinterpret_cast<const uint2*>(row) + k);
            }
            s_kv[(rg * k_ks + k) * 8 + (lane & 7)] = v;
        }
        __syncthreads();

        {   // Scores: eight heads and half of the dimensions per warp, a quarter of those per octet.
            float s[k_rg][8] = {};
            const int hg = warp & (k_hg - 1), half = warp >> 3;
            const uint2* const a = s_q + (hg * k_ks + half * (k_ks / 2) + oct) * 8 + p;
            const uint2* const b = s_kv + (half * (k_ks / 2) + oct) * 8 + p;
#pragma unroll 4
            for (int j = 0; j < k_ks / 2; j += 4) {
                const uint2 av = a[j * 8];
#pragma unroll
                for (int rg = 0; rg < k_rg; ++rg) mma_m8n8k4(s[rg], av, b[(rg * k_ks + j) * 8]);
            }
            const bool o0 = (oct & 1) != 0, o1 = (oct & 2) != 0;  // octets add up; each keeps one group of rows, half its columns
            float t[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) t[e] = (o0 ? s[1][e] : s[0][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[0][e] : s[1][e], 4);
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                float2 r;
                r.x = (o1 ? t[e + 4] : t[e]) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? t[e] : t[e + 4], 8);
                r.y = (o1 ? t[e + 5] : t[e + 1]) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? t[e + 1] : t[e + 5], 8);
                const int row = (o0 ? 8 : 0) + col0 + (o1 ? 4 : 0);
                s_part[(half * k_heads + hg * 8 + row0 + e) * (k_rows / 2) + (row >> 1)] = r;
            }
        }
        __syncthreads();

        {   // Softmax so far: weights relative to the largest score up to here.
            const int j = tid & 7;
            const float2 x = s_part[head * (k_rows / 2) + j], y = s_part[(k_heads + head) * (k_rows / 2) + j];
            const bool v0 = ((valid >> (2 * j)) & 1u) != 0u, v1 = ((valid >> (2 * j + 1)) & 1u) != 0u;
            const float s0 = v0 ? (x.x + y.x) * softmax_scale : -CUDART_INF_F, s1 = v1 ? (x.y + y.y) * softmax_scale : -CUDART_INF_F;
            float top = fmaxf(s0, s1);
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 2));
            top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 1));
            const float now = fmaxf(m, top), alpha = expf(m - now);
            const float p0 = v0 ? expf(s0 - now) : 0.0f, p1 = v1 ? expf(s1 - now) : 0.0f;
            float sum = p0 + p1;
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
            m = now;
            l = l * alpha + sum;
            reinterpret_cast<uint32_t*>(s_p)[(((head >> 3) * (k_rows / 4) + (j >> 1)) * 8 + (head & 7)) * 2 + (j & 1)] =
                half_bits(p0) | (half_bits(p1) << 16);
            if (j == 0) s_alpha[head] = alpha;
        }
        __syncthreads();

        {   // Weights times values: eight dimensions per octet, all heads.
            const int k = (warp * 4 + oct) * 2 + (p >> 2);
            const auto* const kv = reinterpret_cast<const uint16_t*>(s_kv);
#pragma unroll
            for (int hg = 0; hg < k_hg; ++hg) {
                const float a0 = s_alpha[hg * 8 + row0], a2 = s_alpha[hg * 8 + row0 + 2];
#pragma unroll
                for (int e = 0; e < 8; ++e) o[hg][e] *= (e & 2) != 0 ? a2 : a0;
            }
#pragma unroll
            for (int i = 0; i < k_rows / 4; ++i) {
                const int r4 = (i + oct) & (k_rows / 4 - 1);  // another four rows in each octet: no bank conflicts
                const uint16_t* const v = kv + (((r4 >> 1) * k_ks + k) * 8 + (r4 & 1) * 4) * 4 + (p & 3);
                const uint2 b = make_uint2(v[0] | (static_cast<uint32_t>(v[4]) << 16), v[8] | (static_cast<uint32_t>(v[12]) << 16));
#pragma unroll
                for (int hg = 0; hg < k_hg; ++hg) mma_m8n8k4(o[hg], s_p[(hg * (k_rows / 4) + r4) * 8 + p], b);
            }
        }
    }
    if constexpr (Split) {
        const std::size_t from = static_cast<std::size_t>(tok) * args.q_heads;
        if ((tid & 7) == 0 && head < args.q_heads) ml_part[(from + head) * k_parts + part] = make_float2(m, l);
#pragma unroll
        for (int hg = 0; hg < k_hg; ++hg) {
#pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const int h = hg * 8 + row0 + (e & 2);
                if (h < args.q_heads) {
                    *reinterpret_cast<float2*>(o_part + ((from + h) * k_parts + part) * k_latent_dim + (warp * 4 + oct) * 8 + col0 + (e & 4)) =
                        make_float2(o[hg][e], o[hg][e + 1]);
                }
            }
        }
        part += static_cast<int>(gridDim.y);
        if (part < k_parts) goto next_piece;
        return;
    }
    __syncthreads();

    if ((tid & 7) == 0) {
        float scale = l > 0.0f ? 1.0f / l : 0.0f;
        if (args.attn_sink != nullptr && head < args.q_heads) {
            const float sink = __ldg(args.attn_sink + head), top = fmaxf(m, sink);
            const float sum = l * expf(m - top) + expf(sink - top);
            scale = sum > 0.0f ? expf(m - top) / sum : 0.0f;
        }
        s_alpha[head] = scale;
    }
    __syncthreads();

    auto* const out = static_cast<uint16_t*>(args.out_bf16) + static_cast<std::size_t>(tok) * args.q_heads * k_latent_dim;
    const int rope_start = k_latent_dim - args.rope_dim;
#pragma unroll
    for (int c = 0; c < 8; c += 4) {
        const int d = (warp * 4 + oct) * 8 + col0 + c;
        float ce = 1.0f, se = 0.0f;
        if (args.apply_inverse_rope && d >= rope_start) {
            float s = 0.0f, co = 0.0f;
            sincos_cody_waite(static_cast<float>(pos) * pair_inv_freq((d - rope_start) >> 1, yc), s, co);
            ce = co * yc.attn_scale;
            se = s * yc.attn_scale;
        }
#pragma unroll
        for (int hg = 0; hg < k_hg; ++hg) {
#pragma unroll
            for (int e = 0; e < 4; e += 2) {
                const int h = hg * 8 + row0 + e;
                if (h >= args.q_heads) continue;
                const float scale = s_alpha[h], x = o[hg][c + e] * scale, y = o[hg][c + e + 1] * scale;
                const float rx = fmaf(x, ce, y * se), ry = fmaf(-x, se, y * ce);
                *reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(h) * k_latent_dim + d) =
                    __bfloat16_as_ushort(__float2bfloat16_rn(rx)) | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(ry))) << 16);
            }
        }
    }
}

// One block per token and head: the parts, each weighed against the largest score of all, then the rotation back.
__global__ void __launch_bounds__(256)
dual_branch_join_sm70_kernel(DualBranchArgs args, YarnCoeff yc, const float* __restrict__ o_part, const float2* __restrict__ ml_part) {
    __shared__ float s_w[k_parts];
    const int tok = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
    const std::size_t slot = static_cast<std::size_t>(tok) * args.q_heads + h;
    if (tid < 32) {
        const float2 ml = tid < k_parts ? __ldg(ml_part + slot * k_parts + tid) : make_float2(0.0f, 0.0f);
        const float sink = args.attn_sink != nullptr ? __ldg(args.attn_sink + h) : -CUDART_INF_F;
        float top = ml.y > 0.0f ? ml.x : -CUDART_INF_F;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, d));
        top = fmaxf(top, sink);
        const float w = ml.y > 0.0f ? expf(ml.x - top) : 0.0f;
        float sum = ml.y * w;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
        if (args.attn_sink != nullptr) sum += expf(sink - top);
        if (tid < k_parts) s_w[tid] = sum > 0.0f ? w / sum : 0.0f;
    }
    __syncthreads();

    float x = 0.0f, y = 0.0f;
    const auto* const o = reinterpret_cast<const float2*>(o_part + slot * k_parts * k_latent_dim) + tid;
#pragma unroll 4
    for (int i = 0; i < k_parts; ++i) {
        const float2 v = __ldg(o + i * (k_latent_dim / 2));
        x = fmaf(s_w[i], v.x, x);
        y = fmaf(s_w[i], v.y, y);
    }
    const int d = tid * 2, rope_start = k_latent_dim - args.rope_dim;
    if (args.apply_inverse_rope && d >= rope_start) {
        const int pos = args.pos_dev != nullptr ? __ldg(args.pos_dev + tok) : args.pos_base + tok;
        float s = 0.0f, c = 0.0f;
        sincos_cody_waite(static_cast<float>(pos) * pair_inv_freq((d - rope_start) >> 1, yc), s, c);
        const float ce = c * yc.attn_scale, se = s * yc.attn_scale;
        const float rx = fmaf(x, ce, y * se), ry = fmaf(-x, se, y * ce);
        x = rx;
        y = ry;
    }
    *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(args.out_bf16) + slot * k_latent_dim + d) =
        __bfloat16_as_ushort(__float2bfloat16_rn(x)) | (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(y))) << 16);
}

bool below_sm80() {
    static const bool below = [] {
        int dev = 0, major = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        return major < 8;
    }();
    return below;
}

}  // namespace

bool dual_branch_prefill_sm70_supported(const DualBranchArgs& args) noexcept {
    return args.kv_format == LatentKvFormat::fp16 && args.precision == PrecisionMode::fp16_tc && args.head_dim == k_latent_dim &&
           args.q_heads > 0 && args.q_heads <= k_heads && args.batch_slot_ids == nullptr && (args.rope_dim & 1) == 0 && below_sm80();
}

std::size_t dual_branch_split_sm70_bytes(int batch, int q_heads) noexcept {
    if (batch <= 0 || batch > k_split_sm70_max_tokens || q_heads <= 0 || !below_sm80()) return 0;
    return static_cast<std::size_t>(batch) * q_heads * k_parts * (k_latent_dim * sizeof(float) + sizeof(float2));
}

bool launch_dual_branch_split_sm70(const DualBranchArgs& args, const YarnCoeff& yc, float softmax_scale, Stream stream) {
    const std::size_t need = dual_branch_split_sm70_bytes(args.batch, args.q_heads);
    if (need == 0 || args.split_scratch == nullptr || args.split_scratch_bytes < need || !dual_branch_prefill_sm70_supported(args)) return false;
    auto* const o = static_cast<float*>(args.split_scratch);
    auto* const ml = reinterpret_cast<float2*>(o + static_cast<std::size_t>(args.batch) * args.q_heads * k_parts * k_latent_dim);
    kernels::set_dynamic_smem_once(dual_branch_prefill_sm70_kernel<true>, Smem::k_bytes);
    const int blocks = args.batch <= 5 ? k_parts : k_parts / 2;  // at most 70 on the card's 80 cores
    dual_branch_prefill_sm70_kernel<true><<<dim3(args.batch, blocks), k_warps * 32, Smem::k_bytes, stream>>>(args, yc, softmax_scale, o, ml);
    CUDA_CHECK(cudaGetLastError());
    dual_branch_join_sm70_kernel<<<dim3(args.batch, args.q_heads), 256, 0, stream>>>(args, yc, o, ml);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void launch_dual_branch_prefill_sm70(const DualBranchArgs& args, const YarnCoeff& yc, float softmax_scale, Stream stream) {
    kernels::set_dynamic_smem_once(dual_branch_prefill_sm70_kernel<false>, Smem::k_bytes);
    dual_branch_prefill_sm70_kernel<false><<<args.batch, k_warps * 32, Smem::k_bytes, stream>>>(args, yc, softmax_scale, nullptr, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::mla::detail
