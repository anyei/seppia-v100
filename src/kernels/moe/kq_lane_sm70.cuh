#pragma once

#include "kernels/moe/kquant_down_codec.cuh"

#include <cstdint>

// Unpacking of Q4_K, Q5_K, Q6_K for the V100 kernels that work with plain int8 dot products.
namespace seppia::kernels::moe::detail {

inline constexpr int k_float_bias = 0x4B400000;  // as a float 1.5 * 2^23: an integer added to it converts by a subtraction

// 32 weights of one lane. Q4_K, Q5_K: value = d.x * w - d.y; Q6_K: d.x * (w - 32) and d.y * (w - 32) for the two halves.
struct LaneWeights {
    uint32_t w[8];
    float2 d;
};

__device__ __forceinline__ uint32_t rotate_right(uint32_t v, int n) { return __funnelshift_r(v, v, static_cast<uint32_t>(n)); }

// row: 4-byte aligned for Q6_K, else 16. sb: super-block, sub: its sub-block of 32.
template <ExpertFormat kF>
__device__ __forceinline__ LaneWeights unpack(const uint32_t* row, int sb, int sub) {
    LaneWeights o;
    if constexpr (kF == ExpertFormat::q6_k) {
        const uint32_t* const blk = row + sb * 52;  // the second super-block starts 2 bytes later than this
        const uint32_t sel = sb ? 0x5432u : 0x3210u;
        const int half = sub >> 2, q = sub & 3;
        const uint32_t* const pl = blk + half * 16 + (q & 1) * 8;
        const uint32_t* const ph = blk + 32 + half * 8;
        const int sl = (q & 2) * 2, sh = (q * 2 - 4) & 31;  // two high bits to bits 4 and 5 of each byte
        uint32_t l = pl[0], hh = ph[0];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t l1 = pl[i + 1], h1 = ph[i + 1];
            o.w[i] = ((__byte_perm(l, l1, sel) >> sl) & 0x0F0F0F0Fu) |
                     (rotate_right(__byte_perm(hh, h1, sel), sh) & 0x30303030u);
            l = l1;
            hh = h1;
        }
        const auto* const b = reinterpret_cast<const uint8_t*>(row) + sb * 210;
        const char2 sc = *reinterpret_cast<const char2*>(b + 192 + 2 * sub);
        const float d = quant_f16_to_f32(*reinterpret_cast<const uint16_t*>(b + 208));
        o.d = make_float2(d * static_cast<float>(sc.x), d * static_cast<float>(sc.y));
    } else {
        constexpr int k_u4 = kF == ExpertFormat::q5_k ? 11 : 9;
        const auto* const blk = reinterpret_cast<const uint4*>(row) + sb * k_u4;
        const uint4 hdr = blk[0];
        const int sl = (sub & 1) * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 ql = blk[k_u4 - 8 + (sub >> 1) * 2 + h];
            const uint32_t v[4] = {ql.x, ql.y, ql.z, ql.w};
            uint32_t hi[4] = {0u, 0u, 0u, 0u};
            if constexpr (kF == ExpertFormat::q5_k) {
                const uint4 qh = blk[1 + h];
                const int sh = (sub - 4) & 31;  // its bit to bit 4 of each byte
                hi[0] = rotate_right(qh.x, sh) & 0x10101010u;
                hi[1] = rotate_right(qh.y, sh) & 0x10101010u;
                hi[2] = rotate_right(qh.z, sh) & 0x10101010u;
                hi[3] = rotate_right(qh.w, sh) & 0x10101010u;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) o.w[h * 4 + i] = ((v[i] >> sl) & 0x0F0F0F0Fu) | hi[i];
        }
        decode_q4k_subblock(hdr, sub, __half22float2(*reinterpret_cast<const __half2*>(&hdr.x)), o.d.x, o.d.y);
    }
    return o;
}

// Int8 of 32 inputs, 8 per lane. Returns the step and step * sum. The same rounding as quantize_block32_q8.
__device__ __forceinline__ float2 quantize_part32_q8(uint4 v, uint32_t four, uint2& q) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    float top = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    top = fmaxf(top, __shfl_xor_sync(four, top, 2));
    top = fmaxf(top, __shfl_xor_sync(four, top, 1));
    const float inv = top >= 1e-30f ? 127.0f / top : 0.0f, d = top * (1.0f / 127.0f);
    q = make_uint2(f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv), f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv));
    int sum = __dp4a(static_cast<int>(q.x), 0x01010101, __dp4a(static_cast<int>(q.y), 0x01010101, 0));
    sum += __shfl_xor_sync(four, sum, 2);
    sum += __shfl_xor_sync(four, sum, 1);
    return make_float2(d, d * static_cast<float>(sum));
}

// Four products more; weights unsigned, inputs signed. There is no intrinsic for the mix.
__device__ __forceinline__ int dot_u8s8(uint32_t weights, uint32_t inputs, int sum) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(weights), "r"(inputs), "r"(sum));
    return r;
}

}  // namespace seppia::kernels::moe::detail
