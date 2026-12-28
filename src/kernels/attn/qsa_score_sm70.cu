#include "kernels/attn/qsa_radix.cuh"
#include "kernels/attn/qsa_score.cuh"
#include "kernels/attn/qsa_score_sm70.h"
#include "kernels/common/fp8x.cuh"
#include "kernels/common/sm70_gemm.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

using sm70gemm::bank_flip;

constexpr int k_bn = 128;                          // pool rows per block
constexpr int k_kg = k_qsa_head_dim / 4;           // groups of four values in a row
constexpr int k_pc = k_qsa_head_dim / 8;           // 16-byte pieces of a bf16 row

template <int BM>
struct Shared {
    uint2 k[k_kg * k_bn];
    uint2 q[2][k_kg * BM];  // this head and the next; the scores at the end
    float inv[2][BM];       // 1 / scale
    int nb[BM];             // visible pool rows
    float w[k_max_qsa_heads][BM];
};

// scores = scale * sum over heads of weight * max(q . k, 0). A block turns its pool rows into f16 once (fp8 is exact in f16)
// and keeps them for all heads; the questions of a head get a power of two per row, found while the head before is computed.
// One warp per 32x32 tile. An octet owns a quarter of it and goes through all values, so nothing has to be added up between
// lanes for a head; the 16 rows that the octets read at once fill the shared-memory banks.
template <int BM>
__global__ void __launch_bounds__(BM * k_bn / 32, 1)
qsa_score_sm70_kernel(const uint16_t* __restrict__ q_idx, const uint8_t* __restrict__ k_pool_fp8,
                      const uint16_t* __restrict__ q_weights_bf16, float eff_scale, int m, int q_heads, int compress_ratio,
                      int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks, float* __restrict__ scores,
                      char* __restrict__ aux_base, bool tree_mode, const int32_t* __restrict__ block_table, int max_pages,
                      int bpp_shift, int bpp_mask) {
    constexpr int k_threads = BM * k_bn / 32;
    constexpr int k_wn = k_bn / 32;
    constexpr int k_parts = BM * k_pc / k_threads;  // pieces of the questions per thread
    static_assert(k_parts == 4 && BM * k_bn * sizeof(float) == 2 * BM * k_kg * sizeof(uint2));
    extern __shared__ __align__(16) uint8_t smem[];
    auto& sm = *reinterpret_cast<Shared<BM>*>(smem);
    auto& s_k = sm.k;
    auto& s_q = sm.q;
    auto& s_inv = sm.inv;
    auto& s_nb = sm.nb;
    auto& s_w = sm.w;

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int m0 = static_cast<int>(blockIdx.y) * BM, n0 = static_cast<int>(blockIdx.x) * k_bn;
    const int m_end = min(m0 + BM, m);
    if (blockIdx.x == 0 && aux_base != nullptr) {
        for (int mi = m0; mi < m_end; ++mi) zero_par_row_aux(aux_base, mi, tid, k_threads);
    }

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    auto visible = [&](int mi) {
        const int64_t nv = (tree_mode ? p0 : (p0 + mi + 1)) / compress_ratio;
        return nv < max_blocks ? static_cast<int>(nv) : max_blocks;
    };
    const int n_max = visible(m_end - 1);
    if (n0 >= n_max) return;
    if (tid < BM) s_nb[tid] = m0 + tid < m ? visible(m0 + tid) : 0;
    for (int i = tid; i < q_heads * BM; i += k_threads) {
        const int mi = m0 + i % BM;
        s_w[i / BM][i % BM] = mi < m ? load_qsa_weight(q_weights_bf16, mi, q_heads, i / BM) : 0.0f;
    }

    // Four lanes read 64 bytes of a row.
    for (int i = tid; i < k_bn * (k_qsa_head_dim / 16); i += k_threads) {
        const int r = (i >> 5) / 2 * 8 + ((i >> 2) & 7), c = ((i >> 5) & 1) * 4 + (i & 3);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (n0 + r < n_max) {
            const int pb = qsa_map_pool_block(block_table, max_pages, bpp_shift, bpp_mask, n0 + r);
            v = __ldg(reinterpret_cast<const uint4*>(k_pool_fp8 + static_cast<std::size_t>(pb) * k_qsa_head_dim + c * 16));
        }
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int kg = c * 4 + g;
            s_k[kg * k_bn + (r ^ bank_flip(kg))] =
                make_uint2(fp8x::e4m3x2_to_f16x2(w[g] & 0xFFFFu), fp8x::e4m3x2_to_f16x2(w[g] >> 16));
        }
    }

    const int q_row = tid >> 2;
    uint4 next[k_parts];
    auto fetch = [&](int h) {
        const bool ok = m0 + q_row < m;
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(ok ? m0 + q_row : m0) * q_heads + h) * k_qsa_head_dim + (tid & 3) * 8;
#pragma unroll
        for (int j = 0; j < k_parts; ++j) {
            next[j] = ok ? *reinterpret_cast<const uint4*>(src + j * 32) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stage = [&](int buf) {
        uint32_t mx = 0u;
#pragma unroll
        for (int j = 0; j < k_parts; ++j) mx = max(mx, sm70gemm::largest_bf16(next[j]));
        mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        const float s = sm70gemm::row_scale(mx);
        const uint32_t c = sm70gemm::rebias_word(s);
        if ((tid & 3) == 0) s_inv[buf][q_row] = sm70gemm::pow2_inverse(s);
#pragma unroll
        for (int j = 0; j < k_parts; ++j) {
            const int kg = ((tid & 3) + j * 4) * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                s_q[buf][(kg + i) * BM + (q_row ^ bank_flip(kg + i))] = sm70gemm::Bf16In::put(next[j], i, c);
            }
        }
    };

    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int a_row = warp / k_wn * 32 + (oct >> 1) * 8, b_row = warp % k_wn * 32 + (oct & 1) * 8;
    // This lane gets rows row0 + 16 i + (e & 2) and columns col0 + 16 j + (e & 1) + (e & 4).
    const int row0 = a_row + (lane & 1) + ((lane >> 4) << 2), col0 = b_row + (lane & 2);

    float total[2][2][8] = {};
    fetch(0);
    stage(0);
    for (int h = 0; h < q_heads; ++h) {
        const int cur = h & 1;
        if (h + 1 < q_heads) fetch(h + 1);
        __syncthreads();
        float acc[2][2][8] = {};
#pragma unroll
        for (int kg = 0; kg < k_kg; ++kg) {
            const int flip = bank_flip(kg);
            uint2 a[2], b[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                a[t] = s_q[cur][kg * BM + ((a_row + t * 16 + p) ^ flip)];
                b[t] = s_k[kg * k_bn + ((b_row + t * 16 + p) ^ flip)];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) sm70gemm::mma_m8n8k4(acc[i >> 1][i & 1], a[i >> 1], b[i & 1]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int r = row0 + i * 16 + q * 2;
                const float w = s_w[h][r] * s_inv[cur][r];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float& t = total[i][e >> 2][q * 2 + (e & 1) + (e & 2) * 2];
                    t = fmaf(w, fmaxf(acc[i][e >> 2][q * 2 + (e & 1) + (e & 2) * 2], 0.0f), t);
                }
            }
        }
        if (h + 1 < q_heads) stage(cur ^ 1);
    }
    __syncthreads();

    auto* const so = reinterpret_cast<float*>(&s_q[0][0]);
    const bool has_weights = q_weights_bf16 != nullptr;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                so[(row0 + i * 16 + (e & 2)) * k_bn + col0 + j * 16 + (e & 1) + (e & 4)] =
                    finalize_qsa_score(total[i][j][e], eff_scale, has_weights);
            }
        }
    }
    __syncthreads();
    const bool by_four = max_blocks % 4 == 0 && (reinterpret_cast<std::uintptr_t>(scores) & 15u) == 0u;
    for (int i = tid; i < BM * (k_bn / 4); i += k_threads) {
        const int r = i / (k_bn / 4), c = i % (k_bn / 4) * 4;
        const int left = s_nb[r] - (n0 + c);
        float* const dst = scores + static_cast<std::size_t>(m0 + r) * max_blocks + n0 + c;
        if (by_four && left >= 4) {
            *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(so + r * k_bn + c);
        } else {
            for (int e = 0; e < min(left, 4); ++e) dst[e] = so[r * k_bn + c + e];
        }
    }
}

}  // namespace

void launch_qsa_score_blocks_sm70(const QsaIndexSelect& args, int max_blocks, int grid_blocks, float eff_scale, int bpp_shift,
                                  int bpp_mask, float* scores, char* fused_aux_base, cudaStream_t stream) {
    auto launch = [&](auto kernel, int bm, int shared_bytes) {
        set_dynamic_smem_once(kernel, shared_bytes);
        const dim3 grid(static_cast<unsigned>((grid_blocks + k_bn - 1) / k_bn), static_cast<unsigned>((args.m + bm - 1) / bm));
        kernel<<<grid, bm * k_bn / 32, shared_bytes, stream>>>(
            static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_weights_bf16, eff_scale, args.m, args.q_heads,
            args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores, fused_aux_base, args.tree_mode, args.block_table,
            args.max_pages, bpp_shift, bpp_mask);
        CUDA_CHECK(cudaGetLastError());
    };
    if (args.m <= 32) {
        launch(qsa_score_sm70_kernel<32>, 32, sizeof(Shared<32>));
    } else {
        launch(qsa_score_sm70_kernel<64>, 64, sizeof(Shared<64>));
    }
}

}  // namespace seppia::kernels::attn::detail
