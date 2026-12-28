#pragma once

#include "kernels/moe/moe.h"

namespace seppia::kernels::moe::detail {

// Decode-time gate and up matrices for cc 70-74 (Q4_K rows and tiles, Q5_K rows; 2048 x 512, 256 experts, top 8, 1-8 tokens).
// False: not taken, use another kernel.
bool up_kq_sm70(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert, uint16_t* out_bf16,
                const LaunchPolicy& policy, const Shape& shape, const float2* delta_gu, cudaStream_t stream);

}  // namespace seppia::kernels::moe::detail
