#pragma once

#include "core/stream.h"

namespace seppia::models::nemochonk::kernels_nc {

// Pixtral attention on a card without bf16 tensor cores (sm_70). q, k, v: [tokens][16 heads][128] in bf16; q_pad, k_pad, v_pad: room for
// [16][seq_padded][128] values each; out_bf16: [seq_padded][2048], 0 behind the last patch.
bool pixtral_wants_f16_tiles();
void pixtral_vit_attn_f16_tiles(const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16, void* q_pad, void* k_pad,
                                void* v_pad, int tokens, int seq_padded, Stream stream);

}  // namespace seppia::models::nemochonk::kernels_nc
