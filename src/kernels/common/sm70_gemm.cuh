#pragma once

#include "core/stream.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// GEMM on the V100's f16 tensor cores (mma m8n8k4) for bf16 and int8 inputs. docs/v100/TECHNICAL.md.
namespace seppia::kernels::sm70gemm {
namespace {

constexpr int k_wt = 32;      // warp tile, rows and columns

__device__ __forceinline__ float pow2_inverse(float s) { return __uint_as_float(0x7F000000u - __float_as_uint(s)); }

// Two bf16 to two f16 with integer steps (the V100 converts slowly): rebias both exponents at once. Values below 2^-14
// after scaling become 0 or a smaller number, which is under 2^-28 of the row's largest value.
// c = 0x8000 - 128 * offset in both halves; bit 15 of each half then says if the value stays in range.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v, uint32_t c) {
    const uint32_t t = (v & 0x7FFF7FFFu) + c;
    const uint32_t keep = t & 0x80008000u;
    return ((t & (keep - (keep >> 15))) << 3) | (v & 0x80008000u);
}
// f16 exponent = bf16 exponent + log2(s) - 112.
__device__ __forceinline__ uint32_t rebias_word(float s) {
    const int off = (112 + 127 - static_cast<int>(__float_as_uint(s) >> 23)) << 7;
    return (0x8000u - static_cast<uint32_t>(off)) * 0x00010001u;
}

constexpr int k_top_exp = 15;  // largest value of a row ends up below 2^15

// Power of two for a row whose largest bf16 value, without its sign, is mx.
__device__ __forceinline__ float row_scale(uint32_t mx) {
    const int e = static_cast<int>(mx >> 7);  // biased exponent: value < 2^(e-126)
    // 111 keeps the exponent offset positive, so zeros stay zero. Rows with inf/nan get inf: their output is inf/nan.
    const int s = min(k_top_exp + 126 - e, 111);
    return e == 255 ? INFINITY : __uint_as_float(static_cast<uint32_t>(s + 127) << 23);
}

// Largest of the eight bf16 values, without signs.
__device__ __forceinline__ uint32_t largest_bf16(const uint4& v) {
    const uint32_t a = max(max(v.x & 0x7FFFu, (v.x >> 16) & 0x7FFFu), max(v.y & 0x7FFFu, (v.y >> 16) & 0x7FFFu));
    const uint32_t b = max(max(v.z & 0x7FFFu, (v.z >> 16) & 0x7FFFu), max(v.w & 0x7FFFu, (v.w >> 16) & 0x7FFFu));
    return max(a, b);
}

// Four 8x8x4 products per warp, one per octet (lanes 4o..4o+3 and 4o+16..4o+19). With p = (lane&3) + 4*(lane>>4):
// a = row p, b = column p, four k values each. d[i] = row (lane&1) + 4*(lane>>4) + (i&2), column (lane&2) + (i&1) + (i&4).
__device__ __forceinline__ void mma_m8n8k4(float (&d)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

// As mma_m8n8k4, but b = k value lane & 3 of columns 4 * (lane >> 4) to + 3.
__device__ __forceinline__ void mma_m8n8k4_columns(float (&d)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

// Rows are 8 bytes wide per k group, so 8 rows fill half of the shared-memory banks. Flipping the half by group keeps
// both the copy (4 pieces of a row at once) and the mma loads (one group per octet) free of conflicts.
__device__ __forceinline__ constexpr int bank_flip(int group) { return ((group ^ (group >> 1) ^ (group >> 2)) & 1) << 3; }

// Input types. A 16-byte piece holds k_vals values = k_groups groups of four; put() turns group i into f16.
struct Bf16In {
    using T = uint16_t;
    static constexpr int k_ck = 64, k_vals = 8, k_groups = 2;  // k_ck: k values per chunk
    static __device__ __forceinline__ uint32_t param(float scale, bool) { return rebias_word(scale); }
    static __device__ __forceinline__ uint2 put(const uint4& v, int i, uint32_t c) {
        return i == 0 ? make_uint2(bf16x2_to_f16x2(v.x, c), bf16x2_to_f16x2(v.y, c))
                      : make_uint2(bf16x2_to_f16x2(v.z, c), bf16x2_to_f16x2(v.w, c));
    }
    static __device__ __forceinline__ float unscale(float r, float sx, float sw) {
        const float ix = pow2_inverse(sx), iw = pow2_inverse(sw);
        return r * fminf(ix, iw) * fmaxf(ix, iw);  // smaller first: no overflow on the way
    }
};

// int8 is exact in f16, and so are its products and their f32 sums up to 2^24.
template <bool WSignMag>
struct I8In {
    using T = uint8_t;
    static constexpr int k_ck = 128, k_vals = 16, k_groups = 4;
    static __device__ __forceinline__ uint32_t param(float, bool is_x) { return (WSignMag && !is_x) ? 1u : 0u; }
    static __device__ __forceinline__ uint2 put(const uint4& v, int i, uint32_t sign_mag) {
        uint32_t w = i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
        if constexpr (WSignMag) w = sign_mag != 0u ? i8_sm_word_to_i8x4(w) : w;
        w ^= 0x80808080u;  // value + 128; 0x64 above it makes the f16 number 1024 + 128 + value
        return make_uint2(minus_1152(__byte_perm(w, 0x64u, 0x4140u)), minus_1152(__byte_perm(w, 0x64u, 0x4342u)));
    }
    static __device__ __forceinline__ uint32_t minus_1152(uint32_t v) {
        const uint32_t c = 0xE480E480u;
        const __half2 h = __hadd2(*reinterpret_cast<const __half2*>(&v), *reinterpret_cast<const __half2*>(&c));
        return *reinterpret_cast<const uint32_t*>(&h);
    }
    static __device__ __forceinline__ float unscale(float r, float sx, float sw) { return r * (sx * sw); }
};

// y = x * w^T, rows of x and w hold k values side by side.
template <class In, int BM, int BN, class Out>
__global__ void __launch_bounds__(BM * BN / 32, 1)
gemm_sm70_kernel(const typename In::T* __restrict__ x, int ldx, const typename In::T* __restrict__ w, int ldw,
                      const float* __restrict__ sx, const float* __restrict__ sw, Out* __restrict__ y, int ldy, int m,
                      int n, int k) {
    constexpr int k_ck = In::k_ck;
    static_assert(k_ck % (4 * In::k_vals) == 0);
    static_assert((BM + BN) % 16 == 0);  // so flipping row bit 3 never carries into the group
    constexpr int k_threads = BM * BN / 32;  // one warp per 32x32 tile
    constexpr int k_rows = BM + BN;
    constexpr int k_wn = BN / k_wt;
    constexpr int k_pc = k_ck / In::k_vals;  // 16-byte pieces per row and chunk
    constexpr int k_parts = (k_rows * k_pc + k_threads - 1) / k_threads;
    constexpr int k_t = k_wt / 8;
    extern __shared__ __align__(16) uint8_t smem[];
    auto* const sm = reinterpret_cast<uint2*>(smem);

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int grid_m = (m + BM - 1) / BM, grid_n = (n + BN - 1) / BN;
    // Neighbouring blocks share rows of x or w, so their reads meet in L2.
    constexpr int k_group = 8;
    const int per_group = k_group * grid_n;
    const int group = static_cast<int>(blockIdx.x) / per_group;
    const int in_group = static_cast<int>(blockIdx.x) - group * per_group;
    const int group_m = min(grid_m - group * k_group, k_group);
    const int m0 = (group * k_group + in_group % group_m) * BM, n0 = in_group / group_m * BN;

    // A warp copies 64 bytes of 8 rows at a time: whole sectors, and every bank gets two words.
    constexpr int k_run = k_pc / 4;
    auto piece_row = [](int idx) { return (idx >> 5) / k_run * 8 + ((idx >> 2) & 7); };
    auto piece_col = [](int idx) { return (idx >> 5) % k_run * 4 + (idx & 3); };

    const typename In::T* src[k_parts];
    uint32_t param[k_parts];
    int dst[k_parts];
#pragma unroll
    for (int j = 0; j < k_parts; ++j) {
        const int idx = tid + j * k_threads, r = piece_row(idx), c = piece_col(idx);
        const bool is_x = r < BM;
        const int g = is_x ? m0 + r : n0 + r - BM;
        const bool ok = r < k_rows && g < (is_x ? m : n);
        src[j] = ok ? (is_x ? x + static_cast<std::size_t>(g) * ldx : w + static_cast<std::size_t>(g) * ldw) + c * In::k_vals
                    : nullptr;
        param[j] = In::param(ok ? (is_x ? sx[g] : sw[g]) : 1.0f, is_x);
        dst[j] = r < k_rows ? c * In::k_groups * k_rows + (r ^ bank_flip(c * In::k_groups)) : -1;  // its first group
    }

    float acc[k_t][k_t][8];
#pragma unroll
    for (int i = 0; i < k_t * k_t * 8; ++i) acc[i / (k_t * 8)][i / 8 % k_t][i % 8] = 0.0f;

    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int a_row = warp / k_wn * k_wt + p, b_row = BM + warp % k_wn * k_wt + p;

    uint4 next[k_parts];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int j = 0; j < k_parts; ++j) {
            const bool ok = src[j] != nullptr && k0 + piece_col(tid + j * k_threads) * In::k_vals < k;
            next[j] = ok ? *reinterpret_cast<const uint4*>(src[j] + k0) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    fetch(0);
    for (int k0 = 0; k0 < k; k0 += k_ck) {
#pragma unroll
        for (int j = 0; j < k_parts; ++j) {
            if (dst[j] < 0) continue;
            const uint4 v = next[j];
#pragma unroll
            for (int i = 0; i < In::k_groups; ++i) {
                sm[(dst[j] ^ bank_flip(i)) + i * k_rows] = In::put(v, i, param[j]);
            }
        }
        __syncthreads();
        if (k0 + k_ck < k) fetch(k0 + k_ck);
#pragma unroll
        for (int s = 0; s < k_ck / 16; ++s) {
            const uint2* const base = sm + (s * 4 + oct) * k_rows;
            const int flip = bank_flip(oct) ^ bank_flip(s * 4);
            uint2 a[k_t], b[k_t];
#pragma unroll
            for (int t = 0; t < k_t; ++t) {
                a[t] = base[(a_row + t * 8) ^ flip];
                b[t] = base[(b_row + t * 8) ^ flip];
            }
#pragma unroll
            for (int i = 0; i < k_t; ++i) {
#pragma unroll
                for (int j = 0; j < k_t; ++j) mma_m8n8k4(acc[i][j], a[i], b[j]);
            }
        }
        __syncthreads();
    }

    // The four octets hold partial sums of the same tile: each ends up with a quarter of it.
    auto* const so = reinterpret_cast<Out*>(smem);
    const bool o0 = (oct & 1) != 0, o1 = (oct & 2) != 0;
    const int row0 = warp / k_wn * k_wt + (lane & 1) + ((lane >> 4) << 2);
    const int col0 = warp % k_wn * k_wt + (lane & 2);
    // Scales of this lane's 4 rows and 8 columns; 0 marks a row or column outside y.
    float rs[2][2], cs[2][4];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int gm = m0 + row0 + (q * 2 + (oct >> 1)) * 8 + (e & 1) * 2;
            const int gn = n0 + col0 + (q * 2 + (oct & 1)) * 8 + (e & 1) + (e & 2) * 2;
            if (e < 2) rs[q][e] = gm < m ? sx[gm] : 0.0f;
            cs[q][e] = gn < n ? sw[gn] : 0.0f;
        }
    }
#pragma unroll
    for (int i = 0; i < k_t; i += 2) {
#pragma unroll
        for (int j = 0; j < k_t; j += 2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float h[2];
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float u = acc[i + q][j][e], v = acc[i + q][j + 1][e];
                    h[q] = (o0 ? v : u) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? u : v, 4);
                }
                const float r = (o1 ? h[1] : h[0]) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? h[0] : h[1], 8);
                const int row = row0 + (i + (oct >> 1)) * 8 + (e & 2);
                const int col = col0 + (j + (oct & 1)) * 8 + (e & 1) + (e & 4);
                const float sr = rs[i / 2][(e >> 1) & 1], sc = cs[j / 2][(e & 1) + ((e >> 1) & 2)];
                const float f = (sr != 0.0f && sc != 0.0f) ? In::unscale(r, sr, sc) : 0.0f;
                if constexpr (std::is_same_v<Out, float>) {
                    so[row * BN + col] = f;
                } else {
                    so[row * BN + col] = __bfloat16_as_ushort(__float2bfloat16_rn(f));
                }
            }
        }
    }
    __syncthreads();
    constexpr int k_v = 16 / sizeof(Out);
    const int vm = min(BM, m - m0), vn = min(BN, n - n0);
    if (vn == BN && ldy % k_v == 0 && (reinterpret_cast<std::uintptr_t>(y) & 15u) == 0u) {
        constexpr int k_pr = BN / k_v;
        for (int i = tid; i < vm * k_pr; i += k_threads) {
            const int r = i / k_pr, c = i % k_pr;
            *reinterpret_cast<uint4*>(y + static_cast<std::size_t>(m0 + r) * ldy + n0 + c * k_v) =
                *reinterpret_cast<const uint4*>(so + r * BN + c * k_v);
        }
    } else {
        for (int i = tid; i < vm * vn; i += k_threads) {
            const int r = i / vn, c = i % vn;
            y[static_cast<std::size_t>(m0 + r) * ldy + n0 + c] = so[r * BN + c];
        }
    }
}

template <class In, int BM, int BN, class Out>
void launch_gemm_sm70_shape(const typename In::T* x, int ldx, const typename In::T* w, int ldw, const float* sx,
                            const float* sw, Out* y, int ldy, int m, int n, int k, Stream stream) {
    constexpr int k_threads = BM * BN / 32;
    constexpr int k_in = (BM + BN) * In::k_ck * 2, k_out = BM * BN * static_cast<int>(sizeof(Out));
    const int blocks = ((m + BM - 1) / BM) * ((n + BN - 1) / BN);
    constexpr int k_smem = k_in > k_out ? k_in : k_out;
    auto fn = gemm_sm70_kernel<In, BM, BN, Out>;
    if constexpr (k_smem > 49152) set_dynamic_smem_once(fn, k_smem);
    fn<<<blocks, k_threads, k_smem, stream>>>(
        x, ldx, w, ldw, sx, sw, y, ldy, m, n, k);
}

// One block fills an SM: take the block shape that needs fewer rounds.
template <class In, class Out>
void launch_gemm_sm70(const typename In::T* x, int ldx, const typename In::T* w, int ldw, const float* sx,
                      const float* sw, Out* y, int ldy, int m, int n, int k, int sms, Stream stream) {
    if (sms <= 0) sms = 72;
    const auto rounds = [&](int bm, int bn) {
        return (((m + bm - 1) / bm) * ((n + bn - 1) / bn) + sms - 1) / sms;
    };
    if (rounds(256, 32) < rounds(128, 64)) {
        launch_gemm_sm70_shape<In, 256, 32, Out>(x, ldx, w, ldw, sx, sw, y, ldy, m, n, k, stream);
    } else {
        launch_gemm_sm70_shape<In, 128, 64, Out>(x, ldx, w, ldw, sx, sw, y, ldy, m, n, k, stream);
    }
}

}  // namespace
}  // namespace seppia::kernels::sm70gemm
