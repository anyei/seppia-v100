#pragma once

#include "core/stream.h"
#include "kernels/attn/gqa_qsa.h"

namespace seppia::kernels::attn::detail {

// Sparse int8 attention for cards below sm_80, on their f16 tensor cores. Needs can_group_sparse_u8_i8().
void launch_gqa_prefill_sparse_i8_sm70(const GqaPrefill& args, int dense_tokens, int sparse_tokens, int kv_len, int gate_hs,
                                       int gate_rs, float scale_log2e, Stream stream);

// The same for blocks of one token, any number of them, any length. False: not for this shape; nothing was launched.
bool launch_gqa_prefill_sparse_one_i8_sm70(const GqaPrefill& args, int dense_tokens, int sparse_tokens, int gate_hs, int gate_rs,
                                           float scale_log2e, Stream stream);

}  // namespace seppia::kernels::attn::detail
