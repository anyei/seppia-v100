#pragma once

#include "seppia/expert_types.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::detail {

// Rows of an expert as they stand in a GGUF, times inputs rounded to 8 bit. The rounding is llama.cpp's: K-quants take one scale
// per 256 values, the others one per 32. Scales and sums stay f32 (llama.cpp keeps some of them in f16).
struct QuantRowSpec {
    int block_cols = 0;  // 0: no CPU loop for this format
    std::size_t block_bytes = 0;

    constexpr explicit operator bool() const noexcept { return block_cols > 0; }
    constexpr bool takes(int cols) const noexcept { return block_cols > 0 && cols > 0 && cols % block_cols == 0; }
    constexpr std::size_t row_bytes(int cols) const noexcept {
        return static_cast<std::size_t>(cols / block_cols) * block_bytes;
    }
};

constexpr QuantRowSpec quant_row_spec(kernels::ExpertFormat f) noexcept {
    switch (f) {
        case kernels::ExpertFormat::q4_k: return {256, 144};
        case kernels::ExpertFormat::q5_k: return {256, 176};
        case kernels::ExpertFormat::q5_1: return {32, 24};
        case kernels::ExpertFormat::q8_0: return {32, 34};
        default: return {};
    }
}

struct RoundedInput256 {
    float scale;
    int16_t sums[8];  // of 32 values each
    int8_t v[256];
};
struct RoundedInput32 {
    float scale;
    float sum;  // scale times the sum of v
    int8_t v[32];
};

constexpr std::size_t rounded_input_bytes(int block_cols, int cols) noexcept {
    return static_cast<std::size_t>(cols / block_cols) *
           (block_cols == 256 ? sizeof(RoundedInput256) : sizeof(RoundedInput32));
}

// A block with a NaN or an infinity gets the scale NaN, so that the result shows it.
void round_input_plain(int block_cols, const float* x, int cols, void* dst) noexcept;
void round_input_avx2(int block_cols, const float* x, int cols, void* dst) noexcept;

// y[t][r - row_begin] = row r times input t. A token's numbers do not depend on the other tokens or on how the rows are cut.
using QuantRowsFn = void (*)(kernels::ExpertFormat f, const uint8_t* w, int row_begin, int row_end, int cols,
                             const void* const* x, int nt, float* const* y) noexcept;
void quant_rows_plain(kernels::ExpertFormat f, const uint8_t* w, int row_begin, int row_end, int cols,
                      const void* const* x, int nt, float* const* y) noexcept;
void quant_rows_avx2(kernels::ExpertFormat f, const uint8_t* w, int row_begin, int row_end, int cols,
                     const void* const* x, int nt, float* const* y) noexcept;

}  // namespace seppia::models::detail
