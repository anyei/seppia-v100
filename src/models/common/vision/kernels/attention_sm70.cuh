#pragma once

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/sm70_gemm.cuh"
#include "models/common/vision/attention_sm70.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

// Attention of picture encoders on the V100's f16 tensor cores: every patch looks at every patch, heads of 64, 72 or 128.
//
// q, k and v come in f16, head by head, in tiles of 64 patches (f16_tile_index). In a tile of q and k, the eight patches of a
// group lie side by side for each four dimensions; in a tile of v, the eight dimensions of a group for each four patches. So all three are
// what mma_m8n8k4 wants, and a tile is copied to shared memory as it is.
//
// A block takes one head and 128 patches, a warp eight of them (rows). For each tile of 64 patches (keys) a warp computes its scores, weighs
// them against the largest score so far and adds weights times values. Everything of a row stays in its warp.
//
// Limit: values of q, k and v above 65,504 become infinite in f16.
namespace seppia::models::vision {
namespace {

using kernels::sm70gemm::mma_m8n8k4;

constexpr int k_warps = 16;
constexpr int k_rows = k_warps * 8;
constexpr int k_keys = k_f16_tile_patches;
static_assert(k_rows == 2 * k_keys);

template <int HeadDim>
inline constexpr int k_tile_groups = k_keys * HeadDim / 4;  // of four values

template <int HeadDim, int Hidden>
__global__ void __launch_bounds__(k_warps * 32, 1)
attention_sm70_kernel(const uint2* __restrict__ q, const uint2* __restrict__ k, const uint2* __restrict__ v, int tokens, int tiles,
                      float scale_log2e, uint16_t* __restrict__ out) {
    constexpr int k_tile = k_tile_groups<HeadDim>, k_copy = k_tile / 2, k_threads = k_warps * 32;  // k_copy: in 16-byte pieces
    constexpr bool k_ninth = HeadDim == 72;
    static_assert(HeadDim == 64 || HeadDim == 72 || HeadDim == 128);
    constexpr int k_even = HeadDim / 64 * 2;             // groups of eight dimensions that every octet has for itself
    constexpr int k_sets = k_even + (k_ninth ? 1 : 0);  // with 72 dimensions, the last set is this octet's part of column group 8
    static_assert(k_copy <= 2 * k_threads);
    extern __shared__ __align__(16) uint2 smem[];
    uint2* const s_q = smem;
    uint2* const s_k = s_q + 2 * k_tile;
    uint2* const s_v = s_k + k_tile;
    uint2* const s_p = s_v + k_tile;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    // See mma_m8n8k4: row p of a, column p of b; results for rows row0 + (e & 2), columns col0 + (e & 1) + (e & 4).
    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int row0 = (lane & 1) + ((lane >> 4) << 2), col0 = lane & 2;
    // An octet has two of the eight groups of columns. Odd octets take them in the other order: no bank conflicts.
    const int group[2] = {oct * 2 + (oct & 1), oct * 2 + 1 - (oct & 1)};
    const auto dims_of = [&](int c) { return c < k_even ? group[c & 1] + (c >> 1) * 8 : 8; };  // group of eight dimensions of set c

    const int head = static_cast<int>(blockIdx.y), first = static_cast<int>(blockIdx.x) * k_rows;
    const std::size_t from = static_cast<std::size_t>(head) * tiles * k_tile;
    q += from;
    k += from;
    v += from;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = static_cast<int>(blockIdx.x) * 2 + i;
        const auto* const src = reinterpret_cast<const uint4*>(q + static_cast<std::size_t>(t < tiles ? t : 0) * k_tile);
        for (int at = tid; at < k_copy; at += k_threads) reinterpret_cast<uint4*>(s_q + i * k_tile)[at] = src[at];
    }
    const uint2* const row_q = s_q + (warp >> 3) * k_tile + (warp & 7) * 8 + p;
    uint2* const row_p = s_p + warp * (k_keys / 4) * 8;

    float o[k_sets][8];
#pragma unroll
    for (int e = 0; e < k_sets * 8; ++e) o[e >> 3][e & 7] = 0.0f;
    float m[2] = {-CUDART_INF_F, -CUDART_INF_F}, l[2] = {0.0f, 0.0f};  // of the two rows of this lane: largest score, sum of the weights

    uint4 next_k[2], next_v[2];
    const auto fetch = [&](int t) {
        const auto* const from_k = reinterpret_cast<const uint4*>(k + static_cast<std::size_t>(t) * k_tile);
        const auto* const from_v = reinterpret_cast<const uint4*>(v + static_cast<std::size_t>(t) * k_tile);
#pragma unroll
        for (int i = 0; i < (k_copy + k_threads - 1) / k_threads; ++i) {
            if (tid + i * k_threads >= k_copy) break;
            next_k[i] = from_k[tid + i * k_threads];
            next_v[i] = from_v[tid + i * k_threads];
        }
    };
    fetch(0);
    for (int t = 0; t < tiles; ++t) {
#pragma unroll
        for (int i = 0; i < (k_copy + k_threads - 1) / k_threads; ++i) {
            if (tid + i * k_threads >= k_copy) break;
            reinterpret_cast<uint4*>(s_k)[tid + i * k_threads] = next_k[i];
            reinterpret_cast<uint4*>(s_v)[tid + i * k_threads] = next_v[i];
        }
        __syncthreads();
        if (t + 1 < tiles) fetch(t + 1);

        float s[2][8];
#pragma unroll
        for (int e = 0; e < 16; ++e) s[e >> 3][e & 7] = 0.0f;
#pragma unroll k_ninth ? 6 : 4
        for (int d = 0; d < HeadDim / 4; ++d) {
            const uint2 a = row_q[d * 64];
#pragma unroll
            for (int c = 0; c < 2; ++c) mma_m8n8k4(s[c], a, s_k[(d * 8 + group[c]) * 8 + p]);
        }

        const int left = tokens - t * k_keys;  // keys behind the last patch do not count
        float top[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int c = i >> 3, e = i & 7, key = group[c] * 8 + col0 + (e & 1) + (e & 4);
            float& x = s[c][e];
            x = key < left ? x * scale_log2e : -CUDART_INF_F;
            top[(e >> 1) & 1] = fmaxf(top[(e >> 1) & 1], x);
        }
        float keep[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int d = 2; d <= 8; d <<= 1) top[r] = fmaxf(top[r], __shfl_xor_sync(0xFFFFFFFFu, top[r], d));
            top[r] = fmaxf(top[r], m[r]);
            keep[r] = exp2f(m[r] - top[r]);
            m[r] = top[r];
        }
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const int c = i >> 3, e = i & 7, r = (e >> 1) & 1;
            const __half x = __float2half_rn(exp2f(s[c][e] - m[r])), y = __float2half_rn(exp2f(s[c][e + 1] - m[r]));
            sum[r] += __half2float(x) + __half2float(y);  // of the weights as v gets them
            const int four = group[c] * 2 + (e >> 2);
            reinterpret_cast<uint32_t*>(row_p + four * 8 + row0 + (e & 2))[col0 >> 1] =
                __half_as_ushort(x) | (static_cast<uint32_t>(__half_as_ushort(y)) << 16);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int d = 2; d <= 8; d <<= 1) sum[r] += __shfl_xor_sync(0xFFFFFFFFu, sum[r], d);
            l[r] = fmaf(l[r], keep[r], sum[r]);
        }
        __syncwarp();

#pragma unroll
        for (int i = 0; i < k_sets * 8; ++i) o[i >> 3][i & 7] *= keep[(i >> 1) & 1];
#pragma unroll 4
        for (int four = 0; four < k_keys / 4; ++four) {
            const uint2 a = row_p[four * 8 + p];
#pragma unroll
            for (int c = 0; c < k_even; ++c) mma_m8n8k4(o[c], a, s_v[(four * (HeadDim / 8) + dims_of(c)) * 8 + p]);
        }
        if constexpr (k_ninth) {  // nine column groups, four octets: each octet takes a quarter of the keys for the last one
#pragma unroll
            for (int i = 0; i < k_keys / 16; ++i) {
                const int four = i * 4 + oct;
                mma_m8n8k4(o[2], row_p[four * 8 + p], s_v[(four * (HeadDim / 8) + 8) * 8 + p]);
            }
        }
        __syncthreads();
    }

    if constexpr (k_ninth) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            o[2][e] += __shfl_xor_sync(0xFFFFFFFFu, o[2][e], 4);
            o[2][e] += __shfl_xor_sync(0xFFFFFFFFu, o[2][e], 8);
        }
    }
#pragma unroll
    for (int i = 0; i < k_sets * 8; i += 2) {
        const int c = i >> 3, e = i & 7, r = (e >> 1) & 1, row = first + warp * 8 + row0 + (e & 2);
        if (row >= tiles * k_keys || (k_ninth && c == 2 && oct != 0)) continue;
        const int col = head * HeadDim + dims_of(c) * 8 + col0 + (e & 4);
        auto* const to = reinterpret_cast<uint32_t*>(out + static_cast<std::size_t>(row) * Hidden + col);
        if (row >= tokens) {
            *to = 0u;
            continue;
        }
        *to =
            __bfloat16_as_ushort(__float2bfloat16_rn(o[c][e] / l[r])) |
            (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(o[c][e + 1] / l[r]))) << 16);
    }
}

// Below sm_80 there are no bf16 tensor cores.
inline bool wants_f16_tiles() {
    int dev = 0, major = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    return major < 8;
}

// q, k, v: [Hidden / HeadDim heads][seq_padded][HeadDim] in f16 tiles. out: [seq_padded][Hidden] in bf16, 0 behind the last patch.
template <int HeadDim, int Hidden>
void attention_f16_tiles(const void* q, const void* k, const void* v, int tokens, int seq_padded, void* out_bf16, Stream stream) {
    static_assert(Hidden % HeadDim == 0);
    SEPPIA_CHECK(q != nullptr && k != nullptr && v != nullptr && out_bf16 != nullptr, "vision::attention_f16_tiles: null pointer");
    SEPPIA_CHECK(tokens > 0 && seq_padded >= tokens && seq_padded - tokens < k_keys && seq_padded % k_keys == 0,
                 "vision::attention_f16_tiles: invalid shape");
    constexpr std::size_t k_smem = (4 * k_tile_groups<HeadDim> + k_warps * (k_keys / 4) * 8) * sizeof(uint2);
    static_assert(k_smem <= 96 * 1024);
    const auto fn = attention_sm70_kernel<HeadDim, Hidden>;
    kernels::set_dynamic_smem_once(reinterpret_cast<const void*>(fn), k_smem);
    const dim3 grid(static_cast<unsigned>((seq_padded + k_rows - 1) / k_rows), static_cast<unsigned>(Hidden / HeadDim));
    fn<<<grid, k_warps * 32, k_smem, stream>>>(static_cast<const uint2*>(q), static_cast<const uint2*>(k), static_cast<const uint2*>(v), tokens,
                                               seq_padded / k_keys, 1.4426950408889634f / std::sqrt(static_cast<float>(HeadDim)),
                                               static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace
}  // namespace seppia::models::vision
