#pragma once

#include "kernels/attn/gqa_qsa.h"

#include <cuda_runtime.h>

namespace seppia::kernels::attn::detail {

// Scores for cards below sm_80, on their f16 tensor cores. Any number of rows and heads.
void launch_qsa_score_blocks_sm70(const QsaIndexSelect& args, int max_blocks, int grid_blocks, float eff_scale, int bpp_shift,
                                  int bpp_mask, float* scores, char* fused_aux_base, cudaStream_t stream);

}  // namespace seppia::kernels::attn::detail
