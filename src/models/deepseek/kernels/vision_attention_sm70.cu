#include "models/common/vision/kernels/attention_sm70.cuh"
#include "models/deepseek/vision.h"

namespace seppia::models::deepseek::vk {

bool vit_wants_f16_tiles() { return vision::wants_f16_tiles(); }

void vit_attention_f16_tiles(const void* q, const void* k, const void* v, int tokens, int seq_padded, void* out_bf16, Stream stream) {
    vision::attention_f16_tiles<k_vit_head_dim, k_vit_hidden>(q, k, v, tokens, seq_padded, out_bf16, stream);
}

}  // namespace seppia::models::deepseek::vk
