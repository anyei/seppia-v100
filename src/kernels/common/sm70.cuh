#pragma once

#include "kernels/common/arch.cuh"

#if SEPPIA_SM70_SHIMS

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// Software replacements for sm_75/sm_80 instructions, with the hardware's register layout (docs/v100/TECHNICAL.md).
namespace seppia::kernels::sm70 {

__device__ __forceinline__ int lane_id() {
    int l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}

__device__ __forceinline__ uint32_t shfl(uint32_t x, int lane) {
    return __shfl_sync(0xFFFFFFFFu, x, lane);
}

__device__ __forceinline__ float bf16_lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t x) { return __uint_as_float(x & 0xFFFF0000u); }

__device__ __forceinline__ float f16_lo(uint32_t x) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(x)));
}
__device__ __forceinline__ float f16_hi(uint32_t x) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(x >> 16)));
}

struct DotF16 {
    __device__ __forceinline__ float operator()(uint32_t a, uint32_t b, float s) const {
        return fmaf(f16_hi(a), f16_hi(b), fmaf(f16_lo(a), f16_lo(b), s));
    }
};
struct DotBf16 {
    __device__ __forceinline__ float operator()(uint32_t a, uint32_t b, float s) const {
        return fmaf(bf16_hi(a), bf16_hi(b), fmaf(bf16_lo(a), bf16_lo(b), s));
    }
};
struct DotF32 {
    __device__ __forceinline__ float operator()(uint32_t a, uint32_t b, float s) const {
        return fmaf(__uint_as_float(a), __uint_as_float(b), s);
    }
};
struct DotS8 {
    __device__ __forceinline__ int32_t operator()(uint32_t a, uint32_t b, int32_t s) const {
        return __dp4a(static_cast<int>(a), static_cast<int>(b), s);
    }
};
struct DotXorPopc {
    __device__ __forceinline__ int32_t operator()(uint32_t a, uint32_t b, int32_t s) const {
        return s + __popc(a ^ b);
    }
};

// d += A*B for one m16n8 tile. a = rows (g, g+8) x words (t, t+4); b = column g; d = (g, g+8) x (2t, 2t+1).
template <class Dot, class T>
__device__ __forceinline__ void mma_m16n8(T (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                          uint32_t a3, uint32_t b0, uint32_t b1) {
    const Dot dot;
    const int lane = lane_id();
    const int row = lane & 28;
    const int c0 = (lane & 3) * 8;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x0 = shfl(b0, c0 + q);
        const uint32_t y0 = shfl(b0, c0 + 4 + q);
        const uint32_t p0 = shfl(a0, row + q);
        const uint32_t p1 = shfl(a1, row + q);
        d[0] = dot(p0, x0, d[0]);
        d[1] = dot(p0, y0, d[1]);
        d[2] = dot(p1, x0, d[2]);
        d[3] = dot(p1, y0, d[3]);
        const uint32_t x1 = shfl(b1, c0 + q);
        const uint32_t y1 = shfl(b1, c0 + 4 + q);
        const uint32_t p2 = shfl(a2, row + q);
        const uint32_t p3 = shfl(a3, row + q);
        d[0] = dot(p2, x1, d[0]);
        d[1] = dot(p2, y1, d[1]);
        d[2] = dot(p3, x1, d[2]);
        d[3] = dot(p3, y1, d[3]);
    }
}

template <class Dot, class T>
__device__ __forceinline__ void mma_m16n8(T (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                          uint32_t b1) {
    mma_m16n8<Dot>(d, a[0], a[1], a[2], a[3], b0, b1);
}

template <class Dot, class T>
__device__ __forceinline__ void mma_m16n8_init(T (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                               uint32_t b1, T init) {
    d[0] = d[1] = d[2] = d[3] = init;
    mma_m16n8<Dot>(d, a[0], a[1], a[2], a[3], b0, b1);
}

template <int N>
__device__ __forceinline__ void ldmatrix(uint32_t (&r)[N], uint32_t addr) {
    const int lane = lane_id();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const uint32_t src = shfl(addr, i * 8 + (lane >> 2)) + (lane & 3) * 4;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r[i]) : "r"(src) : "memory");
    }
}

template <int N>
__device__ __forceinline__ void ldmatrix_trans(uint32_t (&r)[N], uint32_t addr) {
    const int lane = lane_id();
    const int t2 = (lane & 3) * 2;
    const uint32_t col = (lane >> 2) * 2;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const uint32_t s0 = shfl(addr, i * 8 + t2) + col;
        const uint32_t s1 = shfl(addr, i * 8 + t2 + 1) + col;
        unsigned short lo, hi;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(lo) : "r"(s0) : "memory");
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(hi) : "r"(s1) : "memory");
        r[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x) {
    const int lane = lane_id();
    const int g = lane >> 2;
    const int src = (lane & 3) * 8 + (g >> 1);
    const uint32_t lo = shfl(x, src);
    const uint32_t hi = shfl(x, src + 4);
    return __byte_perm(lo, hi, (g & 1) ? 0x7632u : 0x5410u);
}

// cp.async replacement: copies now, bypassing L1. Bytes at or past src_bytes are zero.
template <int Size>
__device__ __forceinline__ void cp(uint32_t dst, const void* src, int src_bytes = Size) {
    static_assert(Size == 4 || Size == 8 || Size == 16);
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    if (src_bytes >= Size) {
        if constexpr (Size == 16) {
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                         : "l"(src)
                         : "memory");
        } else if constexpr (Size == 8) {
            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
                         : "=r"(w[0]), "=r"(w[1])
                         : "l"(src)
                         : "memory");
        } else {
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(w[0]) : "l"(src) : "memory");
        }
    } else if (src_bytes > 0) {
#pragma unroll
        for (int i = 0; i < Size / 4; ++i) {
            const int left = src_bytes - 4 * i;
            if (left > 0) {
                asm volatile("ld.global.cg.u32 %0, [%1];"
                             : "=r"(w[i])
                             : "l"(static_cast<const uint32_t*>(src) + i)
                             : "memory");
                if (left < 4) w[i] &= (1u << (8 * left)) - 1u;
            }
        }
    }
    if constexpr (Size == 16) {
        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "r"(dst), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3])
                     : "memory");
    } else if constexpr (Size == 8) {
        asm volatile("st.shared.v2.b32 [%0], {%1,%2};"
                     :: "r"(dst), "r"(w[0]), "r"(w[1])
                     : "memory");
    } else {
        asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(w[0]) : "memory");
    }
}

// mbarrier replacement in the same 8 bytes: [0] = arrivals so far, [1] = arrivals per phase.
__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
    auto* b = reinterpret_cast<volatile uint32_t*>(bar);
    b[0] = 0u;
    b[1] = arrive_count;
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    __threadfence_block();
    atomicAdd(reinterpret_cast<unsigned int*>(bar), 1u);
}

// True once the phase with this parity is complete: the current phase then has the other parity.
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
    auto* b = reinterpret_cast<volatile uint32_t*>(bar);
    const uint32_t per_phase = b[1];
    while (((b[0] / per_phase) & 1u) == (parity & 1u)) {
    }
    __threadfence_block();
}

__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return u;
    return (u + 0x1000u) & 0xFFFFE000u;
}

__device__ __forceinline__ uint32_t f32_to_bf16_rn_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
    const float lo = fmaf(bf16_lo(a), bf16_lo(b), bf16_lo(c));
    const float hi = fmaf(bf16_hi(a), bf16_hi(b), bf16_hi(c));
    return f32_to_bf16_rn_bits(lo) | (f32_to_bf16_rn_bits(hi) << 16);
}

__device__ __forceinline__ __nv_bfloat162 hfma2(__nv_bfloat162 a, __nv_bfloat162 b,
                                                __nv_bfloat162 c) {
    const uint32_t r = fma_bf16x2(*reinterpret_cast<const uint32_t*>(&a),
                                  *reinterpret_cast<const uint32_t*>(&b),
                                  *reinterpret_cast<const uint32_t*>(&c));
    return *reinterpret_cast<const __nv_bfloat162*>(&r);
}

}  // namespace seppia::kernels::sm70

// cuda_bf16.h declares the bf16 __hfma2 for sm_80+ only.
__device__ __forceinline__ __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b,
                                                  __nv_bfloat162 c) {
    return seppia::kernels::sm70::hfma2(a, b, c);
}

#endif  // SEPPIA_SM70_SHIMS
