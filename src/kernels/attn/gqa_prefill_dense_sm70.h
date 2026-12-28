#pragma once

#include "kernels/attn/gqa_qsa.h"

namespace seppia::kernels::attn::detail {

// Attention of many tokens to all cached ones before them on the V100's f16 tensor cores. False, having done nothing, when the
// card, KV format or shape is not its own. K and V are f16 inside: a bf16 value above 65,504 becomes infinite.
bool launch_gqa_prefill_dense_sm70(const GqaPrefill& args, int dense_tokens, int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                                   Stream stream);

}  // namespace seppia::kernels::attn::detail
