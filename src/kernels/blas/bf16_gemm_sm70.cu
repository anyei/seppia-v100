#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/blas/bf16_gemm_sm70.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/sm70_gemm.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

// bf16 GEMM on the V100's f16 tensor cores. cuBLASLt emulates bf16 there.
// Rows of x and w are scaled by a power of two into f16 range: exact down to 2^-28 of the row's largest value
// (rows whose largest value is below 2^-97 keep less).
namespace seppia::kernels::blas {
namespace {

__global__ void __launch_bounds__(256) bf16_row_scale_kernel(const uint16_t* __restrict__ x, int ldx, int rows,
                                                             int k, float* __restrict__ scale) {
    const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row >= rows) return;
    const uint16_t* p = x + static_cast<std::size_t>(row) * ldx;
    uint32_t mx = 0;
    const int k8 = k >> 3;
    for (int i = lane; i < k8; i += 32) {
        mx = max(mx, sm70gemm::largest_bf16(*reinterpret_cast<const uint4*>(p + i * 8)));
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, s));
    if (lane == 0) scale[row] = sm70gemm::row_scale(mx);
}

constexpr int k_rows_threads = 256;

__global__ void __launch_bounds__(k_rows_threads)
bf16_rows_f32_kernel(const uint4* __restrict__ x, const uint4* __restrict__ w, float* __restrict__ y, int n, int vecs) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * (k_rows_threads / 32) + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= n) return;
    x += static_cast<std::size_t>(blockIdx.y) * vecs;
    w += static_cast<std::size_t>(row) * vecs;
    float acc = 0.0f;
    for (int i = lane; i < vecs; i += 32) {
        float xf[8], wf[8];
        unpack_bf16x8(x[i], xf);
        unpack_bf16x8(w[i], wf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc = fmaf(xf[j], wf[j], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[static_cast<std::size_t>(blockIdx.y) * n + row] = acc;
}

}  // namespace

void bf16_row_scale(const uint16_t* x, int ldx, int rows, int k, float* scale, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(k % 8 == 0 && ldx % 8 == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u,
                 "bf16_row_scale: needs whole, aligned groups of 8 values");
    bf16_row_scale_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(x, ldx, rows, k, scale);
    CUDA_CHECK(cudaGetLastError());
}

bool bf16_gemm_sm70(const Bf16GemmSm70& g, Stream stream) {
    const auto aligned = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; };
    const std::size_t scale_bytes = (static_cast<std::size_t>(g.m) + g.n) * sizeof(float);
    if (g.k % 8 != 0 || g.ldx % 8 != 0 || g.ldw % 8 != 0 || !aligned(g.x) || !aligned(g.w) ||
        g.workspace == nullptr || g.workspace_bytes < scale_bytes) {
        return false;
    }
    auto* const sx = static_cast<float*>(g.workspace);
    float* const sw = sx + g.m;
    bf16_row_scale_kernel<<<(g.m + 7) / 8, 256, 0, stream>>>(static_cast<const uint16_t*>(g.x), g.ldx, g.m, g.k, sx);
    bf16_row_scale_kernel<<<(g.n + 7) / 8, 256, 0, stream>>>(static_cast<const uint16_t*>(g.w), g.ldw, g.n, g.k, sw);
    const auto run = [&](auto* y) {
        sm70gemm::launch_gemm_sm70<sm70gemm::Bf16In>(static_cast<const uint16_t*>(g.x), g.ldx,
                                                     static_cast<const uint16_t*>(g.w), g.ldw, sx, sw, y, g.ldy, g.m,
                                                     g.n, g.k, g.sms, stream);
    };
    if (g.y_f32) {
        run(static_cast<float*>(g.y));
    } else {
        run(static_cast<uint16_t*>(g.y));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void bf16_rows_f32(const void* x_bf16, int m, const void* w_bf16, int n, int k, float* y, Stream stream) {
    SEPPIA_CHECK(m >= 0, "bf16_rows_f32: negative tokens");
    if (m == 0) return;
    SEPPIA_CHECK(x_bf16 && w_bf16 && y && n > 0 && k > 0 && k % 8 == 0 && m <= 65535, "bf16_rows_f32: invalid arguments");
    SEPPIA_CHECK(((reinterpret_cast<std::uintptr_t>(x_bf16) | reinterpret_cast<std::uintptr_t>(w_bf16)) & 15u) == 0u,
                 "bf16_rows_f32: x and w need 16-byte alignment");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(n, k_rows_threads / 32)), static_cast<unsigned>(m));
    bf16_rows_f32_kernel<<<grid, k_rows_threads, 0, stream>>>(static_cast<const uint4*>(x_bf16),
                                                              static_cast<const uint4*>(w_bf16), y, n, k / 8);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::blas
