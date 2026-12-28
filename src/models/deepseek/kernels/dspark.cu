#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::deepseek::dk {
namespace {

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// -log(-log(1 - v)), v uniform with its fine steps near 0, where the large values come from. Never +infinity.
__device__ __forceinline__ float gumbel(uint64_t seed, uint64_t pos, uint64_t idx) {
    const uint64_t h = splitmix64(splitmix64(seed ^ (pos * 0x9E3779B97F4A7C15ULL)) ^ idx);
    const float v = (static_cast<float>(static_cast<uint32_t>(h >> 32)) + 0.5f) * (1.0f / 4294967296.0f);
    return -logf(-log1pf(-v));
}

__global__ void __launch_bounds__(32)
fill_block_tokens_kernel(const int32_t* __restrict__ anchor_dev, int32_t noise_token,
                         int block_size, int32_t* __restrict__ out_tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= block_size) return;
    out_tokens[tid] = (tid == 0) ? *anchor_dev : noise_token;
}

__global__ void __launch_bounds__(256)
copy_markov_feat_kernel(const int32_t* __restrict__ prev_tok_dev,
                        const __nv_bfloat16* __restrict__ w1_bf16, int vocab, int rank,
                        __nv_bfloat16* __restrict__ out_feat) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d >= rank) return;
    const int32_t tok = *prev_tok_dev;
    if (tok >= 0 && tok < vocab) {
        out_feat[d] = w1_bf16[static_cast<std::size_t>(tok) * rank + d];
    } else {
        out_feat[d] = __float2bfloat16_rn(0.0f);
    }
}

// logits += w2 * feature, sixteen bytes of a row at a time. Each block leaves its best value and word: of the logits
// themselves, or (Draw) of logits / temperature + Gumbel noise, whose best word is a draw from softmax(logits / temperature).
template <bool Draw>
__global__ void __launch_bounds__(256)
markov_pick_kernel(float* __restrict__ logits, const __nv_bfloat16* __restrict__ feat,
                   const __nv_bfloat16* __restrict__ w2_bf16, int vocab, int rank, float temperature, uint64_t seed, int pos,
                   float2* __restrict__ block_best) {
    __shared__ float s_feat[512];
    __shared__ float2 s_best[8];
    const int tid = static_cast<int>(threadIdx.x);
    for (int d = tid; d < rank; d += 256) {
        s_feat[d] = __bfloat162float(feat[d]);
    }
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x) * 256 + tid;
    float best = -CUDART_INF_F;
    if (row < vocab) {
        const auto* const w = reinterpret_cast<const uint4*>(w2_bf16 + static_cast<std::size_t>(row) * rank);
        float acc = 0.0f;
        for (int q = 0; q < rank / 8; ++q) {
            const uint4 v = __ldg(w + q);
            const uint32_t word[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc = fmaf(__uint_as_float(word[k] << 16), s_feat[q * 8 + 2 * k], acc);
                acc = fmaf(__uint_as_float(word[k] & 0xFFFF0000u), s_feat[q * 8 + 2 * k + 1], acc);
            }
        }
        acc += logits[row];
        logits[row] = acc;
        if (!isnan(acc)) best = Draw ? acc / temperature + gumbel(seed, static_cast<uint64_t>(pos), static_cast<uint64_t>(row)) : acc;
    }
    const int lane = tid & 31, warp = tid >> 5;
    float top = best;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, d));
    const uint32_t who = __ballot_sync(0xFFFFFFFFu, best == top);
    if (lane == 0) s_best[warp] = make_float2(top, __int_as_float(row + __ffs(who) - 1));
    __syncthreads();
    if (tid == 0) {
        float2 b = s_best[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) {
            if (s_best[k].x > b.x) b = s_best[k];
        }
        block_best[blockIdx.x] = b;
    }
}

__global__ void __launch_bounds__(256)
pick_best_kernel(const float2* __restrict__ block_best, int blocks, int32_t* __restrict__ out_tok) {
    __shared__ float2 s_best[256];
    const int tid = static_cast<int>(threadIdx.x);
    float2 b = make_float2(-CUDART_INF_F, __int_as_float(0));
    const auto better = [](float2 p, float2 q) {  // is p to be taken instead of q
        return p.x > q.x || (p.x == q.x && __float_as_int(p.y) < __float_as_int(q.y));
    };
    for (int i = tid; i < blocks; i += 256) {
        if (i == tid || better(block_best[i], b)) b = block_best[i];
    }
    s_best[tid] = tid < blocks ? b : make_float2(-CUDART_INF_F, __int_as_float(0x7FFFFFFF));
    __syncthreads();
    for (int n = 128; n > 0; n >>= 1) {
        if (tid < n && better(s_best[tid + n], s_best[tid])) s_best[tid] = s_best[tid + n];
        __syncthreads();
    }
    if (tid == 0) *out_tok = __float_as_int(s_best[0].y);
}

__global__ void __launch_bounds__(256)
eval_conf_pre_norm_kernel(const __nv_bfloat16* __restrict__ hcout,
                          const __nv_bfloat16* __restrict__ markov_feat,
                          const float* __restrict__ conf_w, int hidden, int markov_dim,
                          int n_out, float* __restrict__ out_conf) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n_out) return;
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* h_row = hcout + static_cast<std::size_t>(r) * hidden;
    const __nv_bfloat16* m_row =
        markov_feat != nullptr ? (markov_feat + static_cast<std::size_t>(r) * markov_dim)
                               : nullptr;

    float sum = 0.0f;
    for (int d = tid; d < hidden; d += 256) {
        sum = fmaf(__bfloat162float(h_row[d]), __ldg(conf_w + d), sum);
    }
    if (m_row != nullptr) {
        for (int d = tid; d < markov_dim; d += 256) {
            sum = fmaf(__bfloat162float(m_row[d]), __ldg(conf_w + hidden + d),
                       sum);
        }
    }
    sum = kernels::warp_reduce_sum(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            out_conf[r] = 1.0f / (1.0f + expf(-tot));
        }
    }
}

__global__ void __launch_bounds__(256)
remap_expert_indices_kernel(const int32_t* __restrict__ local_idx,
                            const int32_t* __restrict__ active_map, int count,
                            int32_t* __restrict__ global_idx) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= count) return;
    const int32_t li = local_idx[i];
    global_idx[i] = active_map[li];
}

}  // namespace

void fill_block_tokens(const int32_t* anchor_dev, int32_t noise_token, int block_size,
                       int32_t* out_tokens_dev, Stream stream) {
    SEPPIA_CHECK(block_size > 0 && block_size <= 32, "dspark::fill_block_tokens: bad block_size");
    fill_block_tokens_kernel<<<1, 32, 0, stream>>>(anchor_dev, noise_token, block_size,
                                                   out_tokens_dev);
    CUDA_CHECK(cudaGetLastError());
}

void markov_pick(float* logits_f32, const int32_t* prev_tok_dev, const __nv_bfloat16* w1_bf16, const __nv_bfloat16* w2_bf16, int vocab,
                 int rank, __nv_bfloat16* out_feat_bf16, float temperature, uint64_t seed, int pos, float2* block_best,
                 int32_t* out_tok_dev, Stream stream) {
    const bool has_markov = w1_bf16 != nullptr && w2_bf16 != nullptr;
    SEPPIA_CHECK(vocab > 0 && rank >= 0 && rank <= 512 && rank % 8 == 0, "dspark::markov_pick: invalid dims");
    if (has_markov && rank > 0) {
        copy_markov_feat_kernel<<<static_cast<unsigned>((rank + 255) / 256), 256, 0, stream>>>(prev_tok_dev, w1_bf16, vocab, rank,
                                                                                              out_feat_bf16);
        CUDA_CHECK(cudaGetLastError());
    }
    const auto blocks = static_cast<unsigned>((vocab + 255) / 256);
    const auto kernel = temperature > 0.0f ? markov_pick_kernel<true> : markov_pick_kernel<false>;
    kernel<<<blocks, 256, 0, stream>>>(logits_f32, out_feat_bf16, w2_bf16, vocab, has_markov ? rank : 0, temperature, seed, pos, block_best);
    CUDA_CHECK(cudaGetLastError());
    pick_best_kernel<<<1, 256, 0, stream>>>(block_best, static_cast<int>(blocks), out_tok_dev);
    CUDA_CHECK(cudaGetLastError());
}

void eval_conf_pre_norm(const __nv_bfloat16* hcout_pre_norm_bf16,
                        const __nv_bfloat16* markov_feat_bf16, const float* conf_w_f32,
                        int hidden, int markov_dim, int n_out, float* out_conf_f32, Stream stream) {
    if (n_out <= 0) return;
    eval_conf_pre_norm_kernel<<<static_cast<unsigned>(n_out), 256, 0, stream>>>(
        hcout_pre_norm_bf16, markov_feat_bf16, conf_w_f32, hidden, markov_dim, n_out,
        out_conf_f32);
    CUDA_CHECK(cudaGetLastError());
}

void remap_expert_indices(const int32_t* local_idx, const int32_t* active_map, int count,
                          int32_t* global_idx, Stream stream) {
    if (count <= 0) return;
    const unsigned grid = static_cast<unsigned>((count + 255) / 256);
    remap_expert_indices_kernel<<<grid, 256, 0, stream>>>(local_idx, active_map, count, global_idx);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::deepseek::dk
