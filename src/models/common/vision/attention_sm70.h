#pragma once

#ifdef __CUDACC__
#define SEPPIA_VISION_HD __host__ __device__
#else
#define SEPPIA_VISION_HD
#endif

namespace seppia::models::vision {

inline constexpr int k_f16_tile_patches = 64;

// Place of a value in a head's matrix for the f16 attention of picture encoders (kernels/attention_sm70.cuh): tiles of 64 patches.
// q and k: [dim / 4][group of 8 patches][patch][dim % 4], v: [patch / 4][group of 8 dims][dim][patch % 4].
template <int HeadDim>
SEPPIA_VISION_HD constexpr int f16_tile_index(int patch, int dim, bool is_v) {
    static_assert(HeadDim % 8 == 0);
    const int j = patch % k_f16_tile_patches, a = is_v ? j : dim, b = is_v ? dim : j, groups = is_v ? HeadDim / 8 : k_f16_tile_patches / 8;
    return patch / k_f16_tile_patches * k_f16_tile_patches * HeadDim + ((a / 4 * groups + b / 8) * 8 + b % 8) * 4 + a % 4;
}

}  // namespace seppia::models::vision
