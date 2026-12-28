#pragma once

#include "kernels/moe/common.cuh"

namespace seppia::kernels::moe::detail {

// Down matrices of MXFP4 experts by columns, 1 to 32 tokens, on a V100. A token gets the bits of mxfp4_down_sparse_col_m1_kernel<2>,
// whatever stands beside it. False: not for this card or shape, or too little scratch; nothing was launched.
bool down_mxfp4_col_sm70(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts, const uint8_t* w, float* out_f32,
                         const Workspace& ws, const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape);

// Up matrices of MXFP4 experts with 768 or 1,536 inputs and squared ReLU, on a V100. False: not for this card or shape; nothing was launched.
bool up_mxfp4_sm70(const uint16_t* x_bf16, int m, const int32_t* idx, const uint8_t* w, uint16_t* out_bf16, const LaunchPolicy& policy,
                   cudaStream_t stream, const Shape& shape);

}  // namespace seppia::kernels::moe::detail
