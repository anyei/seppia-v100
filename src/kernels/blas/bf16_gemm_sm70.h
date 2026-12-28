#pragma once

#include "core/stream.h"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::blas {

// y[m][n] = x[m][k] * w[n][k]^T, all row-major bf16 (y optionally f32). Needs (m+n)*4 bytes of workspace.
struct Bf16GemmSm70 {
    const void* x;
    int ldx;
    const void* w;
    int ldw;
    void* y;
    int ldy;
    bool y_f32;
    int m, n, k;
    void* workspace;
    std::size_t workspace_bytes;
    int sms;
};

// For cards below sm_80. False when the shape or alignment does not fit; the caller then uses cuBLASLt.
bool bf16_gemm_sm70(const Bf16GemmSm70& g, Stream stream);

// scale[r] = the power of two that puts the largest value of row r just below 2^15 (inf for rows with inf or nan).
// k % 8 == 0, x 16-byte aligned.
void bf16_row_scale(const uint16_t* x, int ldx, int rows, int k, float* scale, Stream stream);

// y[m][n] = x[m][k] * w[n][k]^T in f32 arithmetic, one block per 8 rows and token: a token has the same bits alone and in
// any batch. For small n, such as an expert router. k % 8 == 0, x and w 16-byte aligned.
void bf16_rows_f32(const void* x_bf16, int m, const void* w_bf16, int n, int k, float* y, Stream stream);

}  // namespace seppia::kernels::blas
