#pragma once

#include "kernels/moe/moe.h"

#include <cuda_runtime.h>

// Experts of any size and any number per token on the V100, 1-8 tokens: Q4_K and Q5_K gate and up, Q5_1 down, by rows.
// Slots without an expert (idx < 0) are skipped. False, having done nothing, for other cards, formats or shapes.
namespace seppia::kernels::moe::detail {

bool up_slots_sm70(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert, uint16_t* out_bf16,
                   const LaunchPolicy& policy, const Shape& shape, const float2* delta_gu, cudaStream_t stream);
bool down_slots_sm70(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts, const Expert& expert,
                     const float* conv_w, float* out_f32, const LaunchPolicy& policy, const Shape& shape, cudaStream_t stream);

}  // namespace seppia::kernels::moe::detail
