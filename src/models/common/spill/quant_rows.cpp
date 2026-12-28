#include "models/common/spill/quant_rows.h"

#include "core/convert.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace seppia::models::detail {
namespace {

using kernels::ExpertFormat;

float half_at(const uint8_t* p) noexcept {
    uint16_t h;
    std::memcpy(&h, p, sizeof(h));
    return f16_to_f32(h);
}

// Six bits each: eight scales, then eight offsets, in twelve bytes.
std::array<int, 16> k_scales(const uint8_t* p) noexcept {
    std::array<int, 16> out;
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = p[i] & 63;
        out[i + 8] = p[i + 4] & 63;
        out[i + 4] = (p[i + 8] & 15) | (p[i] >> 6 << 4);
        out[i + 12] = (p[i + 8] >> 4) | (p[i + 4] >> 6 << 4);
    }
    return out;
}

float dot_k(ExpertFormat f, const uint8_t* w, const void* input, int blocks) noexcept {
    const bool five = f == ExpertFormat::q5_k;
    const auto* x = static_cast<const RoundedInput256*>(input);
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b, w += quant_row_spec(f).block_bytes) {
        const std::array<int, 16> s = k_scales(w + 4);
        const uint8_t* const high = w + 16;
        const uint8_t* const low = five ? high + 32 : high;
        int32_t value = 0, offset = 0;
        for (int j = 0; j < 8; ++j) {
            int32_t part = 0;
            for (int i = 0; i < 32; ++i) {
                const int nibbles = low[j / 2 * 32 + i];
                int q = j % 2 == 0 ? nibbles & 15 : nibbles >> 4;
                if (five) q |= (high[i] >> j & 1) << 4;
                part += q * x[b].v[j * 32 + i];
            }
            value += s[static_cast<std::size_t>(j)] * part;
            offset += s[static_cast<std::size_t>(j) + 8] * x[b].sums[j];
        }
        sum += x[b].scale * (half_at(w) * static_cast<float>(value) - half_at(w + 2) * static_cast<float>(offset));
    }
    return sum;
}

float dot_32(ExpertFormat f, const uint8_t* w, const void* input, int blocks) noexcept {
    const auto* x = static_cast<const RoundedInput32*>(input);
    float sum = 0.0f;
    for (int b = 0; b < blocks; ++b, w += quant_row_spec(f).block_bytes) {
        int32_t value = 0;
        for (int i = 0; i < 32; ++i) {
            int q;
            if (f == ExpertFormat::q8_0) {
                q = static_cast<int8_t>(w[2 + i]);
            } else {
                q = i < 16 ? w[8 + i] & 15 : w[8 + i - 16] >> 4;
                q |= (w[4 + i / 8] >> (i % 8) & 1) << 4;
            }
            value += q * x[b].v[i];
        }
        sum += half_at(w) * x[b].scale * static_cast<float>(value);
        if (f == ExpertFormat::q5_1) sum += half_at(w + 2) * x[b].sum;
    }
    return sum;
}

}  // namespace

void round_input_plain(int block_cols, const float* x, int cols, void* dst) noexcept {
    constexpr float k_nan = std::numeric_limits<float>::quiet_NaN();
    for (int b = 0; b < cols / block_cols; ++b, x += block_cols) {
        float most = 0.0f;  // with its sign, the first of the largest
        bool finite = true;
        for (int i = 0; i < block_cols; ++i) {
            finite = finite && std::isfinite(x[i]);
            if (std::fabs(x[i]) > std::fabs(most)) most = x[i];
        }
        const bool wide = block_cols == 256;
        const float to_int = !finite || most == 0.0f ? 0.0f : wide ? -127.0f / most : 1.0f / (std::fabs(most) / 127.0f);
        const float scale = !finite ? k_nan : to_int == 0.0f ? 0.0f : wide ? 1.0f / to_int : std::fabs(most) / 127.0f;
        const auto value = [&](int i) noexcept {
            return static_cast<int8_t>(finite ? std::clamp(std::nearbyint(to_int * x[i]), -128.0f, 127.0f) : 0.0f);
        };
        if (wide) {
            auto& out = static_cast<RoundedInput256*>(dst)[b];
            out.scale = scale;
            for (int j = 0; j < 8; ++j) {
                int sum = 0;
                for (int i = j * 32; i < j * 32 + 32; ++i) sum += out.v[i] = value(i);
                out.sums[j] = static_cast<int16_t>(sum);
            }
        } else {
            auto& out = static_cast<RoundedInput32*>(dst)[b];
            int sum = 0;
            for (int i = 0; i < 32; ++i) sum += out.v[i] = value(i);
            out.scale = scale;
            out.sum = scale * static_cast<float>(sum);
        }
    }
}

void quant_rows_plain(ExpertFormat f, const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt,
                      float* const* y) noexcept {
    const QuantRowSpec spec = quant_row_spec(f);
    const auto dot = spec.block_cols == 256 ? dot_k : dot_32;
    for (int r = row_begin; r < row_end; ++r) {
        for (int t = 0; t < nt; ++t) {
            y[t][r - row_begin] = dot(f, w + static_cast<std::size_t>(r) * spec.row_bytes(cols), x[t], cols / spec.block_cols);
        }
    }
}

#if !defined(__x86_64__) && !defined(_M_X64)
void round_input_avx2(int block_cols, const float* x, int cols, void* dst) noexcept {
    round_input_plain(block_cols, x, cols, dst);
}
void quant_rows_avx2(ExpertFormat f, const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt,
                     float* const* y) noexcept {
    quant_rows_plain(f, w, row_begin, row_end, cols, x, nt, y);
}
#endif

}  // namespace seppia::models::detail
