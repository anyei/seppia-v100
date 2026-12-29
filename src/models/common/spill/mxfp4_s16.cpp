#include "models/common/spill/mxfp4_s16.h"

#include "models/common/spill/host.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace seppia::models::detail {
namespace {

constexpr float k_top = 32767.0f;
constexpr float k_tiny = 1e-30f;  // a block without a larger value counts as zero: its scale would leave the range of f32

const float* scales_of(const void* x, int blocks) noexcept {
    return reinterpret_cast<const float*>(static_cast<const int16_t*>(x) + static_cast<std::size_t>(blocks) * 32);
}

// The eight running sums of a row, added as in the AVX2 loop.
float sum_lanes(const std::array<float, 8>& s) noexcept {
    const float a = s[0] + s[4], b = s[1] + s[5], c = s[2] + s[6], d = s[3] + s[7];
    return (a + c) + (b + d);
}

}  // namespace

void round_input_s16_plain(const float* x, int cols, void* dst) noexcept {
    auto* v = static_cast<int16_t*>(dst);
    auto* scale = reinterpret_cast<float*>(v + cols);
    for (int b = 0; b < cols / 32; ++b, x += 32, v += 32) {
        float most = 0.0f;
        bool finite = true;
        for (int i = 0; i < 32; ++i) {
            finite = finite && std::isfinite(x[i]);
            most = std::max(most, std::fabs(x[i]));
        }
        const bool zero = !finite || most < k_tiny;
        const float to_int = zero ? 0.0f : k_top / most;
        scale[b] = !finite ? std::numeric_limits<float>::quiet_NaN() : zero ? 0.0f : most / (k_top * 256.0f);
        for (int i = 0; i < 32; ++i) {
            v[i] = zero ? int16_t{0} : static_cast<int16_t>(std::clamp(std::nearbyint(to_int * x[i]), -k_top, k_top));
        }
    }
}

void mxfp4_rows_s16_plain(const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt, float* const* y) noexcept {
    const int blocks = cols / 32;
    for (int r = row_begin; r < row_end; ++r) {
        for (int t = 0; t < nt; ++t) {
            const uint8_t* p = w + static_cast<std::size_t>(r) * blocks * k_mxfp4_block_bytes;
            const auto* v = static_cast<const int16_t*>(x[t]);
            const float* const scale = scales_of(x[t], blocks);
            std::array<float, 8> sums{};
            for (int b = 0; b < blocks; ++b, p += k_mxfp4_block_bytes, v += 32) {
                std::array<int32_t, 8> part{};
                for (std::size_t i = 0; i < 16; ++i) {
                    part[i / 2] += 256 * (k_mxfp4_s8_lut[p[1 + i] & 15] * v[i] + k_mxfp4_s8_lut[p[1 + i] >> 4] * v[16 + i]);
                }
                const float f = k_e8m0_half_lut[p[0]] * scale[b];
                for (std::size_t i = 0; i < 8; ++i) sums[i] = std::fma(static_cast<float>(part[i]), f, sums[i]);
            }
            y[t][r - row_begin] = sum_lanes(sums);
        }
    }
}

#if !defined(__x86_64__) && !defined(_M_X64)
void round_input_s16_avx2(const float* x, int cols, void* dst) noexcept { round_input_s16_plain(x, cols, dst); }
void mxfp4_rows_s16_avx2(const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt, float* const* y) noexcept {
    mxfp4_rows_s16_plain(w, row_begin, row_end, cols, x, nt, y);
}

#endif

}  // namespace seppia::models::detail
