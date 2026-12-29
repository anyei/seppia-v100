#pragma once

#include <cstddef>
#include <cstdint>

namespace seppia::models::detail {

// MXFP4 rows (17 bytes per 32 weights) times inputs rounded to 16 bit, one scale per 32 values. A block's sum is exact in 32 bits
// (32 x 12 x 32,767 x 256 over 8 lanes); the blocks are added in f32, always in the same order.
// Rounded inputs: 32 int16 per block, then one float per block, which also takes out the factor 256 of the weights.
constexpr std::size_t s16_input_bytes(int cols) noexcept {
    return static_cast<std::size_t>(cols / 32) * (32 * sizeof(int16_t) + sizeof(float));
}

// A block with a NaN or an infinity gets the scale NaN, so that the result shows it.
void round_input_s16_plain(const float* x, int cols, void* dst) noexcept;
void round_input_s16_avx2(const float* x, int cols, void* dst) noexcept;

// y[t][r - row_begin] = row r times input t. A token's numbers do not depend on the other tokens or on how the rows are cut.
void mxfp4_rows_s16_plain(const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt, float* const* y) noexcept;
void mxfp4_rows_s16_avx2(const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt, float* const* y) noexcept;

}  // namespace seppia::models::detail
