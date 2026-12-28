#include "models/nemochonk/vision_attention_sm70.h"

#include "models/common/vision/kernels/attention_sm70.cuh"
#include "models/nemochonk/arch.h"

namespace seppia::models::nemochonk::kernels_nc {
namespace {

constexpr int k_dim = k_vision_head_dim, k_hidden = k_vision_heads * k_vision_head_dim;

// f16 ends at 65,504: larger values stay finite.
__device__ __forceinline__ uint16_t to_f16(__nv_bfloat16 x) {
    return __half_as_ushort(__float2half_rn(fminf(fmaxf(__bfloat162float(x), -65504.0f), 65504.0f)));
}

// One block per patch.
__global__ void __launch_bounds__(256)
pack_f16_tiles_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                      int tokens, int seq_padded, uint16_t* __restrict__ qt, uint16_t* __restrict__ kt, uint16_t* __restrict__ vt) {
    const int patch = static_cast<int>(blockIdx.x);
    const std::size_t from = static_cast<std::size_t>(patch) * k_hidden;
    for (int i = static_cast<int>(threadIdx.x); i < k_hidden; i += 256) {
        const int head = i / k_dim, dim = i % k_dim;
        const std::size_t to = static_cast<std::size_t>(head) * seq_padded * k_dim;
        const int qk = vision::f16_tile_index<k_dim>(patch, dim, false), at_v = vision::f16_tile_index<k_dim>(patch, dim, true);
        const bool is_patch = patch < tokens;
        qt[to + qk] = is_patch ? to_f16(q[from + i]) : uint16_t{0};
        kt[to + qk] = is_patch ? to_f16(k[from + i]) : uint16_t{0};
        vt[to + at_v] = is_patch ? to_f16(v[from + i]) : uint16_t{0};
    }
}

}  // namespace

bool pixtral_wants_f16_tiles() { return vision::wants_f16_tiles(); }

void pixtral_vit_attn_f16_tiles(const void* q_bf16, const void* k_bf16, const void* v_bf16, void* out_bf16, void* q_pad, void* k_pad,
                                void* v_pad, int tokens, int seq_padded, Stream stream) {
    SEPPIA_CHECK(q_bf16 && k_bf16 && v_bf16 && out_bf16 && q_pad && k_pad && v_pad, "pixtral_vit_attn_f16_tiles: null pointer");
    SEPPIA_CHECK(tokens > 0 && seq_padded >= tokens, "pixtral_vit_attn_f16_tiles: invalid shape");
    pack_f16_tiles_kernel<<<static_cast<unsigned>(seq_padded), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16), static_cast<const __nv_bfloat16*>(k_bf16), static_cast<const __nv_bfloat16*>(v_bf16), tokens,
        seq_padded, static_cast<uint16_t*>(q_pad), static_cast<uint16_t*>(k_pad), static_cast<uint16_t*>(v_pad));
    CUDA_CHECK(cudaGetLastError());
    vision::attention_f16_tiles<k_dim, k_hidden>(q_pad, k_pad, v_pad, tokens, seq_padded, out_bf16, stream);
}

}  // namespace seppia::models::nemochonk::kernels_nc
