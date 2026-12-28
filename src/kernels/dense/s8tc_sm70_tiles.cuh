#pragma once

#include "kernels/dense/s8tc_device.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Dense weights in tiles of 16 rows x 32 columns, turned into f16 for the V100's tensor-core step (mma m8n8k4).
namespace seppia::kernels::dense::detail {
namespace {

constexpr float k_sp_w = 16.0f;  // the f16 weights are the true ones times this

// How a tile (16 rows x 32 columns) stores its weights. kSplit: columns 0-15 and 16-31 have a scale each. kMin: weight = scale * number - offset.
template <class T, class L, class H, class S, bool Split, bool Min>
struct TileInfo {
    using Tile = T;
    using Low = L;
    using High = H;  // void: none
    using Scale = S;
    static constexpr bool kSplit = Split, kMin = Min;
};
template <weights::DenseFormat F> struct Info;
template <> struct Info<weights::DenseFormat::q8_0> : TileInfo<S8tcTileQ8_0, uint4, void, __half, false, false> {};
template <> struct Info<weights::DenseFormat::q3_k> : TileInfo<S8tcTileQ3_K, uint32_t, uint16_t, __half2, true, false> {};
template <> struct Info<weights::DenseFormat::q4_k> : TileInfo<S8tcTileQ4_K, uint2, void, __half2, false, true> {};
template <> struct Info<weights::DenseFormat::q5_k> : TileInfo<S8tcTileQ5_K, uint2, uint16_t, __half2, false, true> {};
template <> struct Info<weights::DenseFormat::q6_k> : TileInfo<S8tcTileQ6_K, uint2, uint32_t, __half2, true, false> {};
template <> struct Info<weights::DenseFormat::iq4_nl> : TileInfo<S8tcTileIQ4_NL, uint2, void, __half, false, false> {};
template <> struct Info<weights::DenseFormat::iq4_xs> : TileInfo<S8tcTileIQ4_XS, uint2, void, float, false, false> {};

// Runs f with the format as a constant; false for a format without a loop here.
template <class Fn>
bool with_format(weights::DenseFormat f, Fn&& fn) {
    using D = weights::DenseFormat;
    switch (f) {
        case D::q8_0: return fn(std::integral_constant<D, D::q8_0>{});
        case D::q3_k: return fn(std::integral_constant<D, D::q3_k>{});
        case D::q4_k: return fn(std::integral_constant<D, D::q4_k>{});
        case D::q5_k: return fn(std::integral_constant<D, D::q5_k>{});
        case D::q6_k: return fn(std::integral_constant<D, D::q6_k>{});
        case D::iq4_nl: return fn(std::integral_constant<D, D::iq4_nl>{});
        case D::iq4_xs: return fn(std::integral_constant<D, D::iq4_xs>{});
        default: return false;
    }
}

template <weights::DenseFormat F>
constexpr bool k_has_high = !std::is_void_v<typename Info<F>::High>;

// Everything a lane needs from a tile for one step: 16 weights of row p and of row p + 8 (words oct and oct + 4 of each) and the
// scales of these two rows. p = (lane & 3) + 4 * (lane >> 4), oct = (lane >> 2) & 3.
template <weights::DenseFormat F>
struct Step {
    typename Info<F>::Low low;
    uint32_t high;
    typename Info<F>::Scale s0, s1;
};

__device__ __forceinline__ int lane_p(int lane) { return (lane & 3) + 4 * (lane >> 4); }
__device__ __forceinline__ int lane_oct(int lane) { return (lane >> 2) & 3; }

// One lane's places in a row of tiles, one address per field: tile i then costs one instruction for each.
template <weights::DenseFormat F>
struct Reader {
    using I = Info<F>;
    using Low = typename I::Low;
    using High = std::conditional_t<k_has_high<F>, typename I::High, uint16_t>;
    using Scale = typename I::Scale;
    static constexpr int k_tile = static_cast<int>(sizeof(typename I::Tile)), k_high_at = static_cast<int>(sizeof(Low)) * 32;
    static constexpr int k_scale_at = k_high_at + (k_has_high<F> ? static_cast<int>(sizeof(High)) * 32 : 0);
    static_assert(k_scale_at + 16 * static_cast<int>(sizeof(Scale)) == k_tile);
    const uint8_t *low, *high, *scale;
    __device__ __forceinline__ Reader(const uint8_t* w, int tile, int lane) {
        const uint8_t* const t = w + static_cast<std::size_t>(tile) * k_tile;
        const int i = lane_p(lane) * 4 + lane_oct(lane);
        low = t + i * sizeof(Low);
        high = t + k_high_at + i * sizeof(High);
        scale = t + k_scale_at + lane_p(lane) * sizeof(Scale);
    }
    __device__ __forceinline__ void load(Step<F>& v, int i) const {
        const int64_t at = static_cast<int64_t>(i) * k_tile;
        const auto* const s = reinterpret_cast<const Scale*>(scale + at);
        v.low = __ldg(reinterpret_cast<const Low*>(low + at));
        if constexpr (k_has_high<F>) v.high = __ldg(reinterpret_cast<const High*>(high + at));
        v.s0 = __ldg(s);
        v.s1 = __ldg(s + 8);
    }
};

// Four numbers 0..255 times a scale; from the number, kSub is taken before and from the product `min` after, with one rounding.
template <int kSub, bool kMin>
__device__ __forceinline__ uint2 unsigned_f16(uint32_t u, __half2 scale, __half2 minus) {
    const uint32_t v[2] = {__byte_perm(u, 0x64u, 0x4140u), __byte_perm(u, 0x64u, 0x4342u)}, c = 0xE400E400u + kSub * 0x10001u;
    const __half2 off = *reinterpret_cast<const __half2*>(&c);
    __half2 r[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const __half2 n = __hadd2(*reinterpret_cast<const __half2*>(&v[i]), off);
        r[i] = kMin ? __hfma2(n, scale, minus) : __hmul2(n, scale);
    }
    return make_uint2(*reinterpret_cast<const uint32_t*>(&r[0]), *reinterpret_cast<const uint32_t*>(&r[1]));
}

// Eight 4-bit codes to their values + 128. The codes of words oct (low halves of the bytes) and oct + 4 alternate, so as they
// lie they are the selectors of a byte permutation; its result is sorted back.
__device__ __forceinline__ void iq4_words(uint32_t codes, uint32_t& a, uint32_t& b) {
    constexpr uint32_t k_sign = 0x80808080u;
    const uint32_t at = codes & 0x77777777u, high = (codes >> 3) & 0x11111111u;
    uint32_t r[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t lo = __byte_perm(0xBFAD9881u ^ k_sign, 0xF6EADDCFu ^ k_sign, at >> (16 * i));
        const uint32_t hi = __byte_perm(0x26190D01u ^ k_sign, 0x71594535u ^ k_sign, at >> (16 * i));
        const uint32_t mask = __byte_perm(0x0000FF00u, 0u, high >> (16 * i));
        r[i] = (lo & ~mask) | (hi & mask);
    }
    a = __byte_perm(r[0], r[1], 0x6420u);
    b = __byte_perm(r[0], r[1], 0x7531u);
}

// Weights of a step as f16, times k_sp_w: a[0], a[1] row p, words oct and oct + 4; a[2], a[3] row p + 8.
template <weights::DenseFormat F>
__device__ __forceinline__ void step_weights(const Step<F>& v, uint2 (&a)[4]) {
    using D = weights::DenseFormat;
    uint32_t n[4];
    if constexpr (F == D::q8_0) {
        n[0] = v.low.x, n[1] = v.low.z, n[2] = v.low.y, n[3] = v.low.w;
    } else if constexpr (F == D::q3_k) {
        const uint32_t t = __byte_perm(v.high, v.high >> 4, 0x5140u), l = v.low;
        n[0] = (l & 0x03030303u) | ((t << 2) & 0x04040404u);
        n[1] = ((l >> 2) & 0x03030303u) | ((t << 1) & 0x04040404u);
        n[2] = ((l >> 4) & 0x03030303u) | (t & 0x04040404u);
        n[3] = ((l >> 6) & 0x03030303u) | ((t >> 1) & 0x04040404u);
    } else if constexpr (F == D::iq4_nl || F == D::iq4_xs) {
        iq4_words(v.low.x, n[0], n[1]);
        iq4_words(v.low.y, n[2], n[3]);
    } else {
        n[0] = v.low.x & 0x0F0F0F0Fu, n[1] = (v.low.x >> 4) & 0x0F0F0F0Fu;
        n[2] = v.low.y & 0x0F0F0F0Fu, n[3] = (v.low.y >> 4) & 0x0F0F0F0Fu;
        if constexpr (F == D::q5_k) {
            const uint32_t t = __byte_perm(v.high, v.high >> 4, 0x5140u);
            n[0] |= (t << 4) & 0x10101010u, n[1] |= (t << 3) & 0x10101010u;
            n[2] |= (t << 2) & 0x10101010u, n[3] |= (t << 1) & 0x10101010u;
        } else if constexpr (F == D::q6_k) {
            n[0] |= (v.high << 4) & 0x30303030u, n[1] |= (v.high << 2) & 0x30303030u;
            n[2] |= v.high & 0x30303030u, n[3] |= (v.high >> 2) & 0x30303030u;
        }
    }
    const __half2 sixteen = __float2half2_rn(k_sp_w);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto s = h == 0 ? v.s0 : v.s1;
        if constexpr (Info<F>::kMin) {
            const __half2 t = __hmul2(s, __floats2half2_rn(k_sp_w, -k_sp_w)), d = __low2half2(t), m = __high2half2(t);
            a[h * 2] = unsigned_f16<0, true>(n[h * 2], d, m);
            a[h * 2 + 1] = unsigned_f16<0, true>(n[h * 2 + 1], d, m);
        } else if constexpr (Info<F>::kSplit) {
            constexpr int k_sub = F == D::q6_k ? 32 : 4;
            const __half2 t = __hmul2(s, sixteen);
            a[h * 2] = unsigned_f16<k_sub, false>(n[h * 2], __low2half2(t), t);
            a[h * 2 + 1] = unsigned_f16<k_sub, false>(n[h * 2 + 1], __high2half2(t), t);
        } else {
            __half2 d;
            if constexpr (F == D::iq4_xs) d = __float2half2_rn(s * k_sp_w);
            else d = __hmul2(__half2half2(s), sixteen);
            // Q8_0 comes as signed bytes, the lookup above has 128 added already.
            constexpr uint32_t k_bias = F == D::q8_0 ? 0x80808080u : 0u;
            a[h * 2] = unsigned_f16<128, false>(n[h * 2] ^ k_bias, d, d);
            a[h * 2 + 1] = unsigned_f16<128, false>(n[h * 2 + 1] ^ k_bias, d, d);
        }
    }
}

}  // namespace
}  // namespace seppia::kernels::dense::detail
