#pragma once

#include "kernels/dense/dense.h"

// Small bf16 matrices (up to 1024 rows) on the V100, 1-32 tokens, out[m][rows]. False, having done nothing, for other cards or shapes.
namespace seppia::kernels::dense::detail {

bool bf16_gemv_sm70_takes(const weights::Dense& w);
bool bf16_gemv_sm70(const void* x_bf16, int m, const weights::Dense& w, float* out_f32, uint16_t* out_bf16, Stream stream,
                    DenseEpilogue epi = {});

}  // namespace seppia::kernels::dense::detail
