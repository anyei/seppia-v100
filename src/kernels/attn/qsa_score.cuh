#pragma once

#include "kernels/attn/common.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

__device__ __forceinline__ int qsa_map_pool_block(const int32_t* __restrict__ block_table,
                                                  int max_pages, int bpp_shift, int bpp_mask,
                                                  int b) {
    if (block_table == nullptr) return b;
    const int lp = b >> bpp_shift;
    const int phys_page = (lp >= 0 && lp < max_pages) ? __ldg(block_table + lp) : 0;
    return (phys_page << bpp_shift) | (b & bpp_mask);
}

__device__ __forceinline__ float load_qsa_weight(const uint16_t* __restrict__ q_weights_bf16,
                                                 int mi, int q_heads, int h) {
    if (q_weights_bf16 == nullptr) return 1.0f;
    return __bfloat162float(
        __ushort_as_bfloat16(__ldg(q_weights_bf16 + static_cast<std::size_t>(mi) * q_heads + h)));
}

__device__ __forceinline__ float finalize_qsa_score(float total, float eff_scale,
                                                    bool has_weights) {
    const float s = total * eff_scale;
    return has_weights ? (s + 0.0f) : (fmaxf(s, 0.0f) + 0.0f);
}

}  // namespace seppia::kernels::attn::detail
