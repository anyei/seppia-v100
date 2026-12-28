#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/dense/bf16_gemv_sm70.h"
#include "kernels/dense/gemv_common.cuh"
#include "kernels/dense/s8tc_sm70.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Small bf16 matrices of a writing round on the V100, in f32: its tensor cores have no bf16.
// docs/v100/TECHNICAL.md.
namespace seppia::kernels::dense::detail {
namespace {

constexpr int k_team = 4;                    // warps per row
constexpr int k_rows = 8;                    // rows per block
constexpr int k_threads = k_rows * k_team * 32;
constexpr int k_tokens = 8;                  // tokens per block
constexpr int k_ahead = 4;                   // reads under way at once

// The order of the sums depends on the number of columns only: a token gets the same bits alone and in any batch.
__global__ void __launch_bounds__(k_threads, 1)
bf16_gemv_sm70_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ row_map, int rows, int cols, int m,
                      GemvEpi<1> epi) {
    __shared__ float part[k_tokens][k_rows][k_team];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int slot = warp / k_team, piece = warp % k_team;
    const int row = static_cast<int>(blockIdx.x) * k_rows + slot;
    const int t0 = static_cast<int>(blockIdx.y) * k_tokens, tokens = min(k_tokens, m - t0);
    const int vecs = cols >> 3, first = piece * 32 + lane;
    const auto* const x = reinterpret_cast<const uint4*>(epi.x) + static_cast<std::size_t>(t0) * vecs;

    float acc[k_tokens];
#pragma unroll
    for (int t = 0; t < k_tokens; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int from = row_map != nullptr ? row_map[row] : row;
        const auto* const wr = reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(from) * vecs;
#pragma unroll 1
        for (int i = first; i < vecs; i += k_ahead * k_team * 32) {
            uint4 wv[k_ahead];
#pragma unroll
            for (int a = 0; a < k_ahead; ++a) {
                const int at = i + a * k_team * 32;
                wv[a] = at < vecs ? wr[at] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll 1
            for (int t = 0; t < tokens; ++t) {
                uint4 xv[k_ahead];
#pragma unroll
                for (int a = 0; a < k_ahead; ++a) {
                    const int at = i + a * k_team * 32;
                    xv[a] = at < vecs ? x[static_cast<std::size_t>(t) * vecs + at] : make_uint4(0u, 0u, 0u, 0u);
                }
                float s = acc[t];
#pragma unroll
                for (int a = 0; a < k_ahead; ++a) {
                    float xf[8], wf[8];
                    unpack_bf16x8(xv[a], xf);
                    unpack_bf16x8(wv[a], wf);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s = fmaf(xf[j], wf[j], s);
                }
                acc[t] = s;
            }
        }
    }
#pragma unroll 1
    for (int t = 0; t < tokens; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) part[t][slot][piece] = s;
    }
    __syncthreads();
    if (piece == 0 && lane < tokens && row < rows) {
        const float* const p = part[lane][slot];
        epi.store1(row, t0 + lane, (p[0] + p[1]) + (p[2] + p[3]));
    }
}

}  // namespace

bool bf16_gemv_sm70_takes(const weights::Dense& w) {
    // Larger ones are held back by the memory, not by the emulation.
    return is_sm70_device() && w.format == weights::DenseFormat::bf16 && w.layout == weights::DenseLayout::row_major &&
           w.rows <= 1024 && (w.cols & 7) == 0;
}

bool bf16_gemv_sm70(const void* x_bf16, int m, const weights::Dense& w, float* out_f32, uint16_t* out_bf16, Stream stream,
                    DenseEpilogue epi) {
    if (!bf16_gemv_sm70_takes(w)) return false;
    SEPPIA_CHECK(m >= 1 && m <= k_max_batch_decode_m, "dense::bf16_gemv_sm70: m must be in 1..32");
    const dim3 grid(static_cast<unsigned>((w.rows + k_rows - 1) / k_rows), static_cast<unsigned>((m + k_tokens - 1) / k_tokens));
    bf16_gemv_sm70_kernel<<<grid, k_threads, 0, stream>>>(
        static_cast<const uint8_t*>(w.data), w.row_map, w.rows, w.cols, m,
        GemvEpi<1>{static_cast<const __nv_bfloat16*>(x_bf16), w.rows, out_f32, out_bf16, epi});
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace seppia::kernels::dense::detail
