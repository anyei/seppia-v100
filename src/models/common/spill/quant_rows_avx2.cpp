#include "models/common/spill/quant_rows.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <limits>

namespace seppia::models::detail {
namespace {

using kernels::ExpertFormat;

inline float sum_ps(__m128 s) noexcept {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
inline float sum_ps(__m256 v) noexcept { return sum_ps(_mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1))); }

inline int32_t sum_epi32(__m256i v) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

inline __m256i load32(const void* p) noexcept { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

// Two f16 at p.
inline __m128 half_pair(const uint8_t* p) noexcept {
    int32_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
}

template <bool Five>
inline float dot_k(const uint8_t* w, const void* input, int blocks) noexcept {
    const auto* x = static_cast<const RoundedInput256*>(input);
    const __m256i nibble = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1);
    __m256 values = _mm256_setzero_ps();
    __m128 offsets = _mm_setzero_ps();
    for (int b = 0; b < blocks; ++b, ++x, w += Five ? 176 : 144) {
        const __m128 scale = _mm_mul_ps(half_pair(w), _mm_set1_ps(x->scale));
        uint32_t u[4];
        std::memcpy(u, w + 4, 12);
        u[3] = (u[2] >> 4 & 0x0f0f0f0fu) | (u[1] >> 6 & 0x03030303u) << 4;
        const uint32_t second = u[1] & 0x3f3f3f3fu;
        u[1] = (u[2] & 0x0f0f0f0fu) | (u[0] >> 6 & 0x03030303u) << 4;
        u[2] = second;
        u[0] &= 0x3f3f3f3fu;
        const __m256i six = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(u)));
        const __m128i offset = _mm_madd_epi16(_mm256_extracti128_si256(six, 1),
                                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(x->sums)));
        const __m256i scales = _mm256_broadcastsi128_si256(_mm256_castsi256_si128(six));
        const __m256i high = Five ? load32(w + 16) : _mm256_setzero_si256();
        const uint8_t* const low = w + (Five ? 48 : 16);
        __m256i sum = _mm256_setzero_si256();
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            const __m256i bits = load32(low + j * 32);
            __m256i q0 = _mm256_and_si256(bits, nibble);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), nibble);
            if constexpr (Five) {
                q0 = _mm256_or_si256(q0, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(high, 2 * j), one), 4));
                q1 = _mm256_or_si256(q1, _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(high, 2 * j + 1), one), 4));
            }
            const __m256i p0 = _mm256_maddubs_epi16(q0, load32(x->v + j * 64));
            const __m256i p1 = _mm256_maddubs_epi16(q1, load32(x->v + j * 64 + 32));
            const __m256i s0 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(static_cast<int16_t>(0x0100 + 0x0404 * j)));
            const __m256i s1 = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(static_cast<int16_t>(0x0302 + 0x0404 * j)));
            sum = _mm256_add_epi32(sum, _mm256_add_epi32(_mm256_madd_epi16(s0, p0), _mm256_madd_epi16(s1, p1)));
        }
        values = _mm256_fmadd_ps(_mm256_broadcastss_ps(scale), _mm256_cvtepi32_ps(sum), values);
        offsets = _mm_fmadd_ps(_mm_shuffle_ps(scale, scale, 0x55), _mm_cvtepi32_ps(offset), offsets);
    }
    return sum_ps(values) - sum_ps(offsets);
}

inline float dot_q5_1(const uint8_t* w, const void* input, int blocks) noexcept {
    const auto* x = static_cast<const RoundedInput32*>(input);
    const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1), sixteen = _mm256_set1_epi8(16);
    const __m256i spread = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    const __m256i bit = _mm256_set1_epi64x(static_cast<int64_t>(0x8040201008040201ULL));
    __m256 values = _mm256_setzero_ps();
    float offsets = 0.0f;
    for (int b = 0; b < blocks; ++b, ++x, w += 24) {
        const __m128 scale = half_pair(w);
        int32_t fifth;
        std::memcpy(&fifth, w + 4, sizeof(fifth));
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 8));
        const __m256i low = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), nibble);
        const __m256i set = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(fifth), spread), bit);
        const __m256i q = _mm256_or_si256(low, _mm256_and_si256(_mm256_cmpeq_epi8(set, bit), sixteen));
        const __m256i sum = _mm256_madd_epi16(_mm256_maddubs_epi16(q, load32(x->v)), ones);
        values = _mm256_fmadd_ps(_mm256_set1_ps(_mm_cvtss_f32(scale) * x->scale), _mm256_cvtepi32_ps(sum), values);
        offsets += _mm_cvtss_f32(_mm_movehdup_ps(scale)) * x->sum;
    }
    return sum_ps(values) + offsets;
}

inline float dot_q8_0(const uint8_t* w, const void* input, int blocks) noexcept {
    const auto* x = static_cast<const RoundedInput32*>(input);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 values = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b, ++x, w += 34) {
        uint16_t half;
        std::memcpy(&half, w, sizeof(half));
        const __m256i q = load32(w + 2);
        const __m256i sum = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(load32(x->v), q)), ones);
        values = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(half) * x->scale), _mm256_cvtepi32_ps(sum), values);
    }
    return sum_ps(values);
}

template <class Dot>
inline void each_row(Dot dot, const uint8_t* w, std::size_t row_bytes, int rows, int blocks, const void* const* x, int nt,
                     float* const* y) noexcept {
    for (int r = 0; r < rows; ++r, w += row_bytes) {
        for (int t = 0; t < nt; ++t) y[t][r] = dot(w, x[t], blocks);
    }
}

// The largest size of n values and whether all are finite.
inline bool largest(const float* x, int n, float& most) noexcept {
    const __m256 abs_bits = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    __m256 top = _mm256_setzero_ps(), bad = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        const __m256 a = _mm256_and_ps(_mm256_loadu_ps(x + i), abs_bits);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(a, limit, _CMP_NLE_UQ));
        top = _mm256_max_ps(top, a);
    }
    const __m128 m = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps(top, 1));
    const __m128 k = _mm_max_ps(m, _mm_movehl_ps(m, m));
    most = _mm_cvtss_f32(_mm_max_ss(k, _mm_movehdup_ps(k)));
    return _mm256_movemask_ps(bad) == 0;
}

// 32 values to int8; returns their sum.
inline int32_t round_32(const float* x, __m256 to_int, int8_t* dst) noexcept {
    const auto part = [&](int i) noexcept { return _mm256_cvtps_epi32(_mm256_mul_ps(to_int, _mm256_loadu_ps(x + i))); };
    const __m256i v = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(_mm256_packs_epi32(part(0), part(8)), _mm256_packs_epi32(part(16), part(24))),
        _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
    return sum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), v), _mm256_set1_epi16(1)));
}

}  // namespace

void round_input_avx2(int block_cols, const float* x, int cols, void* dst) noexcept {
    constexpr float k_nan = std::numeric_limits<float>::quiet_NaN();
    if (block_cols == 256) {
        auto* out = static_cast<RoundedInput256*>(dst);
        for (int b = 0; b < cols / 256; ++b, x += 256, ++out) {
            float most;
            const bool finite = largest(x, 256, most);
            if (!finite || most == 0.0f) {
                std::memset(out, 0, sizeof(*out));
                if (!finite) out->scale = k_nan;
                continue;
            }
            int at = 0;  // the first of the largest gives the sign
            while (std::fabs(x[at]) != most) ++at;
            const float to_int = -127.0f / x[at];
            out->scale = 1.0f / to_int;
            const __m256 f = _mm256_set1_ps(to_int);
            for (int j = 0; j < 8; ++j) out->sums[j] = static_cast<int16_t>(round_32(x + j * 32, f, out->v + j * 32));
        }
        return;
    }
    auto* out = static_cast<RoundedInput32*>(dst);
    for (int b = 0; b < cols / 32; ++b, x += 32, ++out) {
        float most;
        const bool finite = largest(x, 32, most);
        if (!finite || most == 0.0f) {
            std::memset(out, 0, sizeof(*out));
            if (!finite) out->scale = k_nan;
            continue;
        }
        out->scale = most / 127.0f;
        out->sum = out->scale * static_cast<float>(round_32(x, _mm256_set1_ps(1.0f / out->scale), out->v));
    }
}

void quant_rows_avx2(ExpertFormat f, const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt,
                     float* const* y) noexcept {
    const QuantRowSpec spec = quant_row_spec(f);
    const std::size_t row_bytes = spec.row_bytes(cols);
    const int blocks = cols / spec.block_cols, rows = row_end - row_begin;
    w += static_cast<std::size_t>(row_begin) * row_bytes;
    switch (f) {
        case ExpertFormat::q4_k: return each_row([](auto... a) { return dot_k<false>(a...); }, w, row_bytes, rows, blocks, x, nt, y);
        case ExpertFormat::q5_k: return each_row([](auto... a) { return dot_k<true>(a...); }, w, row_bytes, rows, blocks, x, nt, y);
        case ExpertFormat::q5_1: return each_row([](auto... a) { return dot_q5_1(a...); }, w, row_bytes, rows, blocks, x, nt, y);
        case ExpertFormat::q8_0: return each_row([](auto... a) { return dot_q8_0(a...); }, w, row_bytes, rows, blocks, x, nt, y);
        default: return;
    }
}

}  // namespace seppia::models::detail

#endif
