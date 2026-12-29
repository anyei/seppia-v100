#include "models/common/spill/host.h"
#include "models/common/spill/mxfp4_s16.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include <algorithm>
#include <limits>

namespace seppia::models::detail {
namespace {

constexpr float k_top = 32767.0f;
constexpr float k_tiny = 1e-30f;  // as in the plain loop

inline const float* scales_of(const void* x, int blocks) noexcept {
    return reinterpret_cast<const float*>(static_cast<const int16_t*>(x) + static_cast<std::size_t>(blocks) * 32);
}

inline float sum_lanes(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// 32 weights as 16 bit, times 256: the table puts them into the upper byte and its entry for index 0 is 0.
struct Weights {
    __m256i low, high;
};
inline Weights unpack(const uint8_t* block, __m256i table, __m256i mask) noexcept {
    const __m256i raw = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 1)));
    return {_mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_slli_epi16(raw, 8), mask)),
            _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_slli_epi16(raw, 4), mask))};
}
inline __m256 block_sum(__m256i low, __m256i high, const int16_t* x) noexcept {
    const auto* const v = reinterpret_cast<const __m256i*>(x);
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(low, _mm256_loadu_si256(v)), _mm256_madd_epi16(high, _mm256_loadu_si256(v + 1))));
}
inline void fetch(const uint8_t* p) noexcept { _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0); }

template <int R>
inline void rows_one_token(const uint8_t* w, std::size_t row_bytes, int blocks, const int16_t* x, const float* scale, __m256i table, __m256i mask,
                           float* y) noexcept {
    const std::size_t ahead = 4 * row_bytes;  // the rows of the next round: the hardware prefetcher restarts at every row
    __m256 sums[R];
#pragma GCC unroll 4
    for (int q = 0; q < R; ++q) sums[q] = _mm256_setzero_ps();
    for (int b = 0; b < blocks; ++b, x += 32) {
#pragma GCC unroll 4
        for (int q = 0; q < R; ++q) {
            const uint8_t* const p = w + static_cast<std::size_t>(q) * row_bytes + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
            fetch(p + ahead);
            const Weights v = unpack(p, table, mask);
            const __m256 f = _mm256_broadcastss_ps(_mm_mul_ss(_mm_load_ss(&k_e8m0_half_lut[p[0]]), _mm_load_ss(scale + b)));
            sums[q] = _mm256_fmadd_ps(block_sum(v.low, v.high, x), f, sums[q]);
        }
    }
#pragma GCC unroll 4
    for (int q = 0; q < R; ++q) y[q] = sum_lanes(sums[q]);
}

// Many tokens: the same additions in the same order, but the weights of a few rows are unpacked once, a few blocks at a time so that
// they stay in L1.
constexpr int k_cut_blocks = 16, k_cut_rows = 4, k_cut_tokens = 32;
struct alignas(32) Unpacked {
    __m256i v[k_cut_rows][k_cut_blocks][2];
    float scale[k_cut_rows][k_cut_blocks];
};

template <int R>
inline void add_blocks(const Unpacked& u, const int16_t* x, const float* scale, int blocks, __m256* sums) noexcept {
    __m256 acc[R];
#pragma GCC unroll 4
    for (int q = 0; q < R; ++q) acc[q] = sums[q];
    for (int b = 0; b < blocks; ++b, x += 32) {
#pragma GCC unroll 4
        for (int q = 0; q < R; ++q) {
            const __m256 f = _mm256_broadcastss_ps(_mm_mul_ss(_mm_load_ss(&u.scale[q][b]), _mm_load_ss(scale + b)));
            acc[q] = _mm256_fmadd_ps(block_sum(u.v[q][b][0], u.v[q][b][1], x), f, acc[q]);
        }
    }
#pragma GCC unroll 4
    for (int q = 0; q < R; ++q) sums[q] = acc[q];
}

void rows_many_tokens(const uint8_t* w, int rows, std::size_t row_bytes, int blocks, const void* const* x, int nt, __m256i table, __m256i mask,
                      float* const* y, int at_row) noexcept {
    Unpacked u;
    __m256 sums[k_cut_tokens][k_cut_rows];
    for (int t = 0; t < nt; ++t) std::fill_n(sums[t], k_cut_rows, _mm256_setzero_ps());
    const std::size_t ahead = k_cut_rows * row_bytes;
    for (int at = 0; at < blocks; at += k_cut_blocks) {
        const int n = std::min(k_cut_blocks, blocks - at);
        for (int q = 0; q < rows; ++q) {
            const uint8_t* p = w + static_cast<std::size_t>(q) * row_bytes + static_cast<std::size_t>(at) * k_mxfp4_block_bytes;
            for (int b = 0; b < n; ++b, p += k_mxfp4_block_bytes) {
                fetch(p + ahead);
                const Weights v = unpack(p, table, mask);
                u.v[q][b][0] = v.low;
                u.v[q][b][1] = v.high;
                u.scale[q][b] = k_e8m0_half_lut[p[0]];
            }
        }
        for (int t = 0; t < nt; ++t) {
            const int16_t* const v = static_cast<const int16_t*>(x[t]) + static_cast<std::size_t>(at) * 32;
            const float* const scale = scales_of(x[t], blocks) + at;
            switch (rows) {
                case 4: add_blocks<4>(u, v, scale, n, sums[t]); break;
                case 3: add_blocks<3>(u, v, scale, n, sums[t]); break;
                case 2: add_blocks<2>(u, v, scale, n, sums[t]); break;
                default: add_blocks<1>(u, v, scale, n, sums[t]); break;
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        for (int q = 0; q < rows; ++q) y[t][at_row + q] = sum_lanes(sums[t][q]);
    }
}

}  // namespace

void round_input_s16_avx2(const float* x, int cols, void* dst) noexcept {
    auto* v = static_cast<int16_t*>(dst);
    auto* scale = reinterpret_cast<float*>(v + cols);
    const __m256 abs_bits = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    for (int b = 0; b < cols / 32; ++b, x += 32, v += 32) {
        __m256 top = _mm256_setzero_ps(), bad = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            const __m256 a = _mm256_and_ps(_mm256_loadu_ps(x + i), abs_bits);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps(a, limit, _CMP_NLE_UQ));
            top = _mm256_max_ps(top, a);
        }
        const __m128 m = _mm_max_ps(_mm256_castps256_ps128(top), _mm256_extractf128_ps(top, 1));
        const __m128 k = _mm_max_ps(m, _mm_movehl_ps(m, m));
        const float most = _mm_cvtss_f32(_mm_max_ss(k, _mm_movehdup_ps(k)));
        const bool finite = _mm256_movemask_ps(bad) == 0;
        if (!finite || most < k_tiny) {
            std::fill_n(v, 32, int16_t{0});
            scale[b] = finite ? 0.0f : std::numeric_limits<float>::quiet_NaN();
            continue;
        }
        scale[b] = most / (k_top * 256.0f);
        const __m256 f = _mm256_set1_ps(k_top / most);
        for (int i = 0; i < 32; i += 16) {
            const __m256i p = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(f, _mm256_loadu_ps(x + i))),
                                                 _mm256_cvtps_epi32(_mm256_mul_ps(f, _mm256_loadu_ps(x + i + 8))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(v + i), _mm256_permute4x64_epi64(p, 0xD8));
        }
    }
}

void mxfp4_rows_s16_avx2(const uint8_t* w, int row_begin, int row_end, int cols, const void* const* x, int nt, float* const* y) noexcept {
    const int blocks = cols / 32, rows = row_end - row_begin;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * k_mxfp4_block_bytes;
    const __m256i table = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(k_mxfp4_s8_lut)));
    const __m256i mask = _mm256_set1_epi16(0x0F00);
    w += static_cast<std::size_t>(row_begin) * row_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_cut_tokens) {
        const int n = std::min(k_cut_tokens, nt - t0);
        for (int r = 0; r < rows; r += 4) {
            const int m = std::min(4, rows - r);
            const uint8_t* const p = w + static_cast<std::size_t>(r) * row_bytes;
            if (n > 1) {
                rows_many_tokens(p, m, row_bytes, blocks, x + t0, n, table, mask, y + t0, r);
                continue;
            }
            const auto* const v = static_cast<const int16_t*>(x[t0]);
            const float* const scale = scales_of(v, blocks);
            float* const to = y[t0] + r;
            switch (m) {
                case 4: rows_one_token<4>(p, row_bytes, blocks, v, scale, table, mask, to); break;
                case 3: rows_one_token<3>(p, row_bytes, blocks, v, scale, table, mask, to); break;
                case 2: rows_one_token<2>(p, row_bytes, blocks, v, scale, table, mask, to); break;
                default: rows_one_token<1>(p, row_bytes, blocks, v, scale, table, mask, to); break;
            }
        }
    }
}

}  // namespace seppia::models::detail

#endif
