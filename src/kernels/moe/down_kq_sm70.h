#pragma once

#include "kernels/moe/moe.h"

namespace seppia::kernels::moe::detail {

// Decode-time down matrices for cc 70-79 (Q4_K, Q5_K, Q6_K; 2048 x 512, 256 experts). False: not taken, use another kernel.
bool down_kq_sm70(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts, const Expert& expert,
                  const float* conv_w, float* conv_state, float* out_f32, float* conv_hist_f32,
                  const uint64_t* tree_mask, const Workspace& ws, const LaunchPolicy& policy, cudaStream_t stream);

}  // namespace seppia::kernels::moe::detail
