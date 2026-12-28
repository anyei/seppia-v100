#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/blas/bf16_gemm_sm70.h"
#include "kernels/common/format_predicates.h"
#include "kernels/common/sm70_gemm.cuh"
#include "kernels/dense/q8_gemm_sm70.h"
#include "kernels/dense/s8tc_sm70_tiles.cuh"
#include "kernels/moe/wgemm_common.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Prefill expert GEMM on the V100's f16 tensor cores (mma m8n8k4): bf16 activations, put into f16 beforehand, times Q4_K, Q5_K, Q6_K, Q5_1 (down only) or MXFP4 weights,
// and dense Q8_0 matrices the same way.
// Design: docs/v100/TECHNICAL.md.
namespace seppia::kernels::moe {
namespace {

using namespace detail;
using sm70gemm::mma_m8n8k4;
using sm70gemm::mma_m8n8k4_columns;
using Act = sm70gemm::Bf16In;

constexpr int k_rows = 64;    // pairs per pass
constexpr int k_chunk = 128;  // k values per chunk, half a super-block
constexpr int k_epi = 136;    // stride of an output row, 8 extra values for the same reason
// The f16 weights are the true ones times this. MXFP4 values are exact as they are.
template <ExpertFormat Fmt>
constexpr float k_w_scale = Fmt == ExpertFormat::mxfp4 ? 1.0f : 64.0f;
// MXFP4 results leave the "down" kernel as f32, to be added to those of the CPUs.
template <ExpertFormat Fmt, bool Up>
using Out = std::conditional_t<Fmt == ExpertFormat::mxfp4 && !Up, float, uint16_t>;

// Where group kg (0..31) of four k values starts in shared memory, in uint2. A warp reads 64 bytes from each of four groups at
// once, and the banks repeat every 128 bytes: two of the four must start at an odd multiple of 64. The four groups differ
// in bits 0,1 or 1,2 or 2,3 or 2,4 of kg, so the steps of bits 1 and 2 are odd.
__host__ __device__ constexpr int a_pos(int kg) {
    return 8 * ((kg & 1) * 8 + ((kg >> 1) & 1) * 17 + ((kg >> 2) & 1) * 35 + ((kg >> 3) & 1) * 68 + ((kg >> 4) & 1) * 136);
}
constexpr int k_a_buf = a_pos(31) + k_rows + 8;
constexpr int k_out_bytes = k_rows * k_epi * 2;
// Two ways to hold the activations. Two chunks at a time, for any k; the output reuses the space. Or, for k up to 512, all
// of them: a block then does k_span weight tiles with one load of the activations and no barrier per chunk.
constexpr int k_keep_chunks = 4, k_span = 4;
constexpr int k_smem = 2 * k_a_buf * 8, k_smem_keep = k_keep_chunks * k_a_buf * 8 + k_out_bytes;
static_assert(k_smem >= 2 * k_out_bytes && k_smem_keep <= 96 * 1024);

struct Args {
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;  // q8_0 only
    const uint16_t* a = nullptr;  // f16, row r times a_scale[r]
    const float* a_scale = nullptr;
    RouteWork w{};
    void* out = nullptr;
    int hidden = 0;
    int inter = 0;
    bool split = false;
};

__device__ __forceinline__ uint32_t f16x2_add(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t f16x2_fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t f16x2_mul(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
constexpr uint32_t k_x64 = 0x54005400u, k_xm64 = 0xD4005400u, k_xm1024 = 0xE400E400u;  // f16 pairs: 64 64, 64 -64, -1024 -1024

// The byte k (0..3) of sc4 and mv4 times the pair d2 = {d, -dmin} * 64: scale in the low half, minus the minimum in the high
// half. 1024 + byte and 1024 * d2 are exact (d < 1; beyond that nan), so there is one rounding.
__device__ __forceinline__ uint32_t kq_scale(uint32_t sc4, uint32_t mv4, uint32_t d2, uint32_t d2_1024, int k) {
    const uint32_t x = __byte_perm(sc4, mv4, 0x0040u + k * 0x0011u);
    return f16x2_fma(__byte_perm(x, 0x64u, 0x4140u), d2, d2_1024);
}
// The four 6-bit scales and minimums of half a super-block.
struct KqScales {
    uint32_t sc4, mv4, d2, d2_1024;
    __device__ __forceinline__ KqScales(const uint4& hdr, bool second) {
        sc4 = second ? (hdr.w & 0x0F0F0F0Fu) | ((hdr.y >> 2) & 0x30303030u) : hdr.y & 0x3F3F3F3Fu;
        mv4 = second ? ((hdr.w >> 4) & 0x0F0F0F0Fu) | ((hdr.z >> 2) & 0x30303030u) : hdr.z & 0x3F3F3F3Fu;
        d2 = f16x2_mul(hdr.x, k_xm64);
        d2_1024 = f16x2_mul(d2, k_xm1024);
    }
    __device__ __forceinline__ uint32_t operator()(int k) const { return kq_scale(sc4, mv4, d2, d2_1024, k); }
};

// Four codes, one per byte, to four f16 values: 1024 + code by placing bytes, minus 1024 (+ zero point), times s, minus m.
template <bool HasMin>
__device__ __forceinline__ uint2 codes_to_f16(uint32_t v, uint32_t scale) {
    const uint32_t s = __byte_perm(scale, 0u, 0x1010u), m = HasMin ? __byte_perm(scale, 0u, 0x3232u) : 0u;
    constexpr uint32_t k_zero = HasMin ? 0xE400E400u : 0xE420E420u;  // -1024, or -1056 for Q6_K
    return make_uint2(f16x2_fma(f16x2_add(__byte_perm(v, 0x64u, 0x4140u), k_zero), s, m),
                      f16x2_fma(f16x2_add(__byte_perm(v, 0x64u, 0x4342u), k_zero), s, m));
}

// 8 bytes from any address: the 16 aligned bytes around them.
struct Bytes8 {
    uint2 v[2];
    __device__ __forceinline__ void read(const uint8_t* p) {
        const auto at = reinterpret_cast<std::uintptr_t>(p);
        v[0] = __ldg(reinterpret_cast<const uint2*>(at & ~std::uintptr_t{7}));
        v[1] = __ldg(reinterpret_cast<const uint2*>((at + 7) & ~std::uintptr_t{7}));  // never beyond the 8 bytes
    }
    // addr: the low bits of p
    __device__ __forceinline__ uint2 get(uint32_t addr) const {
        const bool up = (addr & 4u) != 0u;
        const uint32_t a = up ? v[0].y : v[0].x, b = up ? v[1].x : v[0].y, c = up ? v[1].y : v[1].x;
        return make_uint2(__funnelshift_r(a, b, addr * 8u), __funnelshift_r(b, c, addr * 8u));
    }
};
__device__ __forceinline__ uint2 ldg2(const uint8_t* p) { return __ldg(reinterpret_cast<const uint2*>(p)); }
__device__ __forceinline__ uint4 ldg4(const uint8_t* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }

// The weights one lane needs: rows col + p and col + 8 + p, its share of the k values of a chunk in steps i = 0..7 of four
// values. fetch<0> reads what steps 0-3 need, fetch<1> the rest; begin makes the scales and may read the next header.
// Step i uses the group of four k values base(oct) + off(i); the two have no common bits.
template <ExpertFormat Fmt, bool S8tc>
struct Weights;

template <ExpertFormat Fmt>
struct KqRows {  // Q4_K and Q5_K, rows as in the file
    static constexpr bool k_q5 = Fmt == ExpertFormat::q5_k;
    static constexpr int k_block = k_q5 ? 176 : 144, k_codes = k_q5 ? 48 : 16;
    uint2 ql[2][2], qh[2][2];
    uint4 hdr[2];
    uint32_t scale[2][2];
    int sub = 0;

    __device__ __forceinline__ void head(const uint8_t* const (&row)[2], int block) {
#pragma unroll
        for (int c = 0; c < 2; ++c) hdr[c] = ldg4(row[c] + block * k_block);
    }
    template <int H>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t* const b = row[c] + (chunk >> 1) * k_block;
            ql[c][H] = ldg2(b + k_codes + (chunk & 1) * 64 + oct * 16 + H * 8);
            if constexpr (k_q5) {
                if ((chunk & 1) == 0) qh[c][H] = ldg2(b + 16 + (oct & 1) * 16 + H * 8);
            }
        }
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&row)[2], int chunk, int chunks, int, int oct) {
        const int kk = oct & 2;
        sub = (chunk & 1) * 4 + kk;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const KqScales s(hdr[c], (chunk & 1) != 0);
            scale[c][0] = kk != 0 ? s(2) : s(0);
            scale[c][1] = kk != 0 ? s(3) : s(1);
        }
        if ((chunk & 1) != 0 && chunk + 1 < chunks) head(row, (chunk + 1) >> 1);
    }
    __device__ __forceinline__ static int base(int oct) { return (oct >> 1) * 16 + (oct & 1) * 4; }
    __device__ __forceinline__ static constexpr int off(int i) { return (i & 1) * 8 + (i >> 1); }
    __device__ __forceinline__ uint2 values(int c, int i) const {
        const uint32_t q = (i & 2) != 0 ? ql[c][i >> 2].y : ql[c][i >> 2].x;
        uint32_t v = ((i & 1) != 0 ? q >> 4 : q) & 0x0F0F0F0Fu;
        if constexpr (k_q5) {
            const uint32_t h = ((i & 2) != 0 ? qh[c][i >> 2].y : qh[c][i >> 2].x) >> sub;
            v |= ((i & 1) != 0 ? h << 3 : h << 4) & 0x10101010u;
        }
        return codes_to_f16<true>(v, scale[c][i & 1]);
    }
};
template <>
struct Weights<ExpertFormat::q4_k, false> : KqRows<ExpertFormat::q4_k> {};
template <>
struct Weights<ExpertFormat::q5_k, false> : KqRows<ExpertFormat::q5_k> {};

template <>
struct Weights<ExpertFormat::q4_k, true> {  // Q4_K in tiles of 16 rows; row[0] is the tile, rows p and p + 8 lie side by side
    static constexpr int k_tile = static_cast<int>(moe_s8tc_tile_bytes(ExpertFormat::q4_k));
    uint4 ql[2], hdr[2];
    uint32_t scale[2][4];

    __device__ __forceinline__ void head(const uint8_t* const (&row)[2], int block, int p) {
#pragma unroll
        for (int c = 0; c < 2; ++c) hdr[c] = ldg4(row[0] + block * k_tile + 2048 + (c * 8 + p) * 16);
    }
    template <int H>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int p, int oct) {
        ql[H] = ldg4(row[0] + (chunk >> 1) * k_tile + (chunk & 1) * 1024 + (H * 32 + p * 4 + oct) * 16);
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&row)[2], int chunk, int chunks, int p, int) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const KqScales s(hdr[c], (chunk & 1) != 0);
#pragma unroll
            for (int i = 0; i < 4; ++i) scale[c][i] = s(i);
        }
        if ((chunk & 1) != 0 && chunk + 1 < chunks) head(row, (chunk + 1) >> 1, p);
    }
    __device__ __forceinline__ static int base(int oct) { return oct; }
    __device__ __forceinline__ static constexpr int off(int i) { return (i >> 1) * 8 + (i & 1) * 4; }
    __device__ __forceinline__ uint2 values(int c, int i) const {
        const uint4& u = ql[i >> 2];
        const uint32_t q = (i & 2) != 0 ? (c != 0 ? u.w : u.z) : (c != 0 ? u.y : u.x);
        return codes_to_f16<true>(((i & 1) != 0 ? q >> 4 : q) & 0x0F0F0F0Fu, scale[c][i >> 1]);
    }
};

template <>
struct Weights<ExpertFormat::q6_k, false> {
    static constexpr int k_block = static_cast<int>(sizeof(BlockQ6_K));
    Bytes8 ql[2][2], qh[2][2];
    uint32_t at = 0;  // rows p and p + 8 have the same alignment, and all offsets below are multiples of 8
    uint32_t sc[2], d[2];
    uint32_t scale[2][2];

    __device__ __forceinline__ void head(const uint8_t* const (&row)[2], int chunk, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t* const b = row[c] + (chunk >> 1) * k_block;
            const uint8_t* const s = b + 192 + (chunk & 1) * 8 + oct;
            sc[c] = __ldg(s) | (static_cast<uint32_t>(__ldg(s + 4)) << 16);
            d[c] = __ldg(reinterpret_cast<const uint16_t*>(b + 208));
        }
    }
    template <int H>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint8_t* const b = row[c] + (chunk >> 1) * k_block;
            ql[c][H].read(b + (chunk & 1) * 64 + oct * 16 + H * 8);
            qh[c][H].read(b + 128 + (chunk & 1) * 32 + (oct & 1) * 16 + H * 8);
        }
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&row)[2], int chunk, int chunks, int, int oct) {
        at = static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(row[0])) + (chunk >> 1) * k_block;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            // Signed bytes: 1152 + sc after flipping the sign bit, less 1152, times d * 64.
            const uint32_t x = f16x2_add(__byte_perm(sc[c] ^ 0x00800080u, 0x64u, 0x4240u), 0xE480E480u);
            const uint32_t s2 = f16x2_mul(x, f16x2_mul(d[c] * 0x10001u, k_x64));
            scale[c][0] = s2;
            scale[c][1] = s2 >> 16;
        }
        if (chunk + 1 < chunks) head(row, chunk + 1, oct);
    }
    __device__ __forceinline__ static int base(int oct) { return oct * 4; }
    __device__ __forceinline__ static constexpr int off(int i) { return (i & 1) * 16 + (i >> 1); }
    __device__ __forceinline__ uint2 values(int c, int i, int oct) const {
        const uint2 l = ql[c][i >> 2].get(at), u = qh[c][i >> 2].get(at);
        const uint32_t q = (i & 2) != 0 ? l.y : l.x, h = ((i & 2) != 0 ? u.y : u.x) >> (oct & 2);
        const uint32_t v = ((i & 1) != 0 ? q >> 4 : q) & 0x0F0F0F0Fu;
        return codes_to_f16<false>(v | (((i & 1) != 0 ? h : h << 4) & 0x30303030u), scale[c][i & 1]);
    }
};

// 2^(exponent - 113) as f16; 0 for 98 and less. Values are exact from exponent 104 on, below that within 2^-25.
__device__ __forceinline__ uint32_t mx_scale(uint32_t exponent) { return (max(exponent, 98u) - 98u) << 10; }

template <>
struct Weights<ExpertFormat::mxfp4, false> {  // blocks of 17 bytes: an exponent, then 32 values, the low halves of the bytes first
    static constexpr int k_block = 17;
    Bytes8 q[2][2];
    uint32_t at = 0;  // rows p and p + 8 have the same alignment
    uint32_t sc[2], scale[2];

    __device__ __forceinline__ static const uint8_t* block(const uint8_t* row, int chunk, int oct) {
        return row + (chunk * 4 + oct) * k_block;
    }
    __device__ __forceinline__ void head(const uint8_t* const (&row)[2], int chunk, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) sc[c] = __ldg(block(row[c], chunk, oct));
    }
    template <int H>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) q[c][H].read(block(row[c], chunk, oct) + 1 + H * 8);
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&row)[2], int chunk, int chunks, int, int oct) {
        at = static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(block(row[0], chunk, oct))) + 1u;
#pragma unroll
        for (int c = 0; c < 2; ++c) scale[c] = mx_scale(sc[c]) * 0x10001u;
        if (chunk + 1 < chunks) head(row, chunk + 1, oct);
    }
    __device__ __forceinline__ static int base(int oct) { return oct * 8; }
    __device__ __forceinline__ static constexpr int off(int i) { return (i & 1) * 4 + (i >> 1); }
    // The 4 bits (sign, 2 exponent, 1 mantissa) in the same places of an f16 are the value times 2^-14.
    __device__ __forceinline__ uint2 values(int c, int i) const {
        const uint2 w = q[c][i >> 2].get(at);
        const uint32_t b = (i & 2) != 0 ? w.y : w.x, v = ((i & 1) != 0 ? b >> 4 : b) & 0x0F0F0F0Fu;
        const auto f16 = [](uint32_t t) { return ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12); };
        return make_uint2(f16x2_mul(f16(__byte_perm(v, 0u, 0x4140u)), scale[c]), f16x2_mul(f16(__byte_perm(v, 0u, 0x4342u)), scale[c]));
    }
};

template <>
struct Weights<ExpertFormat::q5_1, false> {  // blocks of 24 bytes for 32 values: scale, offset, 32 fifth bits, then as in MXFP4
    static constexpr int k_block = static_cast<int>(sizeof(BlockQ5_1));
    uint2 q[2][2], hdr[2];
    uint32_t high[2], scale[2];

    __device__ __forceinline__ static const uint8_t* block(const uint8_t* row, int chunk, int oct) {
        return row + (chunk * 4 + oct) * k_block;
    }
    __device__ __forceinline__ void head(const uint8_t* const (&row)[2], int chunk, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) hdr[c] = ldg2(block(row[c], chunk, oct));
    }
    template <int H>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) q[c][H] = ldg2(block(row[c], chunk, oct) + 8 + H * 8);
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&row)[2], int chunk, int chunks, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            scale[c] = f16x2_mul(hdr[c].x, k_x64);  // the offset in the high half; it is added
            high[c] = hdr[c].y;
        }
        if (chunk + 1 < chunks) head(row, chunk + 1, oct);
    }
    __device__ __forceinline__ static int base(int oct) { return oct * 8; }
    __device__ __forceinline__ static constexpr int off(int i) { return (i & 1) * 4 + (i >> 1); }
    __device__ __forceinline__ uint2 values(int c, int i) const {
        const uint32_t b = (i & 2) != 0 ? q[c][i >> 2].y : q[c][i >> 2].x;
        const uint32_t h = (high[c] >> ((i & 1) * 16 + (i >> 1) * 4)) & 0xFu;
        return codes_to_f16<true>((((i & 1) != 0 ? b >> 4 : b) & 0x0F0F0F0Fu) | (((h * 0x00204081u) & 0x01010101u) << 4), scale[c]);
    }
};

template <>
struct Weights<ExpertFormat::q8_0, false> {  // int8 values, and apart from them an f16 scale for every 32
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    uint4 q[2][2];
    uint32_t d[2], scale[2];

    __device__ __forceinline__ static const uint8_t* block(const uint8_t* row, int chunk, int oct) {
        return row + (chunk * 4 + oct) * 32;
    }
    __device__ __forceinline__ void head(const uint8_t* const (&row)[2], int chunk, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) d[c] = __ldg(scales + ((block(row[c], chunk, oct) - codes) >> 5));
    }
    template <int H>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) q[c][H] = __ldg(reinterpret_cast<const uint4*>(block(row[c], chunk, oct)) + H);
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&row)[2], int chunk, int chunks, int, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) scale[c] = f16x2_mul(d[c] * 0x10001u, k_x64);
        if (chunk + 1 < chunks) head(row, chunk + 1, oct);
    }
    __device__ __forceinline__ static int base(int oct) { return oct * 8; }
    __device__ __forceinline__ static constexpr int off(int i) { return i; }
    __device__ __forceinline__ uint2 values(int c, int i) const {
        const uint32_t w[4] = {q[c][i >> 2].x, q[c][i >> 2].y, q[c][i >> 2].z, q[c][i >> 2].w};
        const uint32_t v = w[i & 3] ^ 0x80808080u;  // 1152 + value after placing the bytes
        return make_uint2(f16x2_mul(f16x2_add(__byte_perm(v, 0x64u, 0x4140u), 0xE480E480u), scale[c]),
                          f16x2_mul(f16x2_add(__byte_perm(v, 0x64u, 0x4342u), 0xE480E480u), scale[c]));
    }
};

// Dense tiles of 16 rows x 32 columns; row[0] is this warp's strip. A chunk is four of them, each two steps.
template <weights::DenseFormat F>
struct DenseTiles {
    static constexpr bool k_by_columns = false, k_squared_relu = false;
    static constexpr float k_scale = dense::detail::k_sp_w;
    // Chunks read ahead: two are 4 to 10 % faster, but 4 % slower for the IQ4 formats, which take longer to turn into numbers.
    static constexpr int k_ahead = F == weights::DenseFormat::iq4_nl || F == weights::DenseFormat::iq4_xs ? 1 : 2;
    using Out = uint16_t;
    dense::detail::Step<F> q[k_ahead][4];
    uint2 now[4];

    __device__ __forceinline__ void head(const uint8_t* const (&)[2], int, int) {}
    template <int H, int Place>
    __device__ __forceinline__ void fetch(const uint8_t* const (&row)[2], int chunk, int, int) {
        const dense::detail::Reader<F> tiles(row[0], chunk * 4, static_cast<int>(threadIdx.x) & 31);
        tiles.load(q[Place][H * 2], H * 2);
        tiles.load(q[Place][H * 2 + 1], H * 2 + 1);
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&)[2], int, int, int, int) {}
    __device__ __forceinline__ static int base(int oct) { return oct; }
    __device__ __forceinline__ static constexpr int off(int i) { return i * 4; }
    template <int Place>
    __device__ __forceinline__ void step(int i, int, uint2& b0, uint2& b1) {
        if ((i & 1) == 0) step_weights<F>(q[Place][i >> 1], now);
        b0 = now[i & 1], b1 = now[2 + (i & 1)];
    }
};

template <ExpertFormat Fmt, bool S8tc>
__device__ __forceinline__ uint2 weight_values(const Weights<Fmt, S8tc>& w, int c, int i, int oct) {
    if constexpr (Fmt == ExpertFormat::q6_k) {
        return w.values(c, i, oct);
    } else {
        return w.values(c, i);
    }
}
template <ExpertFormat Fmt, bool S8tc>
__device__ __forceinline__ void weight_head(Weights<Fmt, S8tc>& w, const uint8_t* const (&rows)[2], int p, int oct) {
    if constexpr (Fmt == ExpertFormat::q6_k || Fmt == ExpertFormat::mxfp4 || Fmt == ExpertFormat::q8_0 || Fmt == ExpertFormat::q5_1) {
        w.head(rows, 0, oct);
    } else if constexpr (S8tc) {
        w.head(rows, 0, p);
    } else {
        w.head(rows, 0);
    }
}

template <ExpertFormat Fmt, bool S8tc, bool Up>
struct ExpertRows : Weights<Fmt, S8tc> {
    static constexpr bool k_by_columns = false, k_squared_relu = false;
    static constexpr float k_scale = k_w_scale<Fmt>;
    static constexpr int k_ahead = 1;
    template <int H, int>
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int chunk, int p, int oct) {
        Weights<Fmt, S8tc>::template fetch<H>(rows, chunk, p, oct);
    }
    using Out = moe::Out<Fmt, Up>;
    __device__ __forceinline__ void head(const uint8_t* const (&rows)[2], int p, int oct) { weight_head<Fmt, S8tc>(*this, rows, p, oct); }
    template <int>
    __device__ __forceinline__ void step(int i, int oct, uint2& b0, uint2& b1) const {
        b0 = weight_values<Fmt, S8tc>(*this, 0, i, oct), b1 = weight_values<Fmt, S8tc>(*this, 1, i, oct);
    }
};

// MXFP4 experts without a gate: rows, results as bf16.
template <bool Up>
struct NongatedRows : ExpertRows<ExpertFormat::mxfp4, false, Up> {
    static constexpr bool k_squared_relu = Up;
    using Out = uint16_t;
};

// MXFP4 "down" matrices by columns (mxfp4_col_g32): for every 32 inner values an exponent per row, then 32 columns of 4-bit
// values. A lane takes 4 rows of a column, as mma_m8n8k4_columns wants them: k = lane & 3, rows 4 * (lane >> 4) on.
struct NongatedColumns {
    static constexpr bool k_by_columns = true, k_squared_relu = false;
    static constexpr float k_scale = 1.0f;
    static constexpr int k_ahead = 1;
    using Out = uint16_t;
    int hidden = 0, row = 0;  // row: first of this warp's 16
    uint2 q[2][4];            // 16 rows of a column each
    uint32_t e[2], scale[2][2];

    __device__ __forceinline__ const uint8_t* group(const uint8_t* expert, int chunk, int oct) const {
        return expert + static_cast<std::size_t>(chunk * 4 + oct) * (static_cast<std::size_t>(hidden) * 17);
    }
    __device__ __forceinline__ void head_of(const uint8_t* expert, int chunk, int p, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) e[c] = __ldg(reinterpret_cast<const uint32_t*>(group(expert, chunk, oct) + row + c * 8 + (p & 4)));
    }
    __device__ __forceinline__ void head(const uint8_t* const (&rows)[2], int p, int oct) { head_of(rows[0], 0, p, oct); }
    template <int H, int>
    __device__ __forceinline__ void fetch(const uint8_t* const (&rows)[2], int chunk, int p, int oct) {
        const uint8_t* const at = group(rows[0], chunk, oct) + hidden + (row >> 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) q[H][i] = __ldg(reinterpret_cast<const uint2*>(at + static_cast<std::size_t>((H * 4 + i) * 4 + (p & 3)) * (hidden >> 1)));
    }
    __device__ __forceinline__ void begin(const uint8_t* const (&rows)[2], int chunk, int chunks, int p, int oct) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            scale[c][0] = mx_scale(e[c] & 0xFFu) | (mx_scale((e[c] >> 8) & 0xFFu) << 16);
            scale[c][1] = mx_scale((e[c] >> 16) & 0xFFu) | (mx_scale(e[c] >> 24) << 16);
        }
        if (chunk + 1 < chunks) head_of(rows[0], chunk + 1, p, oct);
    }
    __device__ __forceinline__ static int base(int oct) { return oct * 8; }
    __device__ __forceinline__ static constexpr int off(int i) { return i; }
    template <int>
    __device__ __forceinline__ void step(int i, int, uint2& b0, uint2& b1) const {
        const int shift = (threadIdx.x & 16u) != 0u ? 16 : 0;
        const auto rows4 = [&](uint32_t w, const uint32_t (&s)[2]) {
            const uint32_t t = w >> shift;
            const auto f16 = [](uint32_t two) { return ((two & 0x00070007u) << 9) | ((two & 0x00080008u) << 12); };
            return make_uint2(f16x2_mul(f16((t & 0xFu) | ((t & 0xF0u) << 12)), s[0]), f16x2_mul(f16(((t >> 8) & 0xFu) | ((t & 0xF000u) << 4)), s[1]));
        };
        b0 = rows4(q[i >> 2][i & 3].x, scale[0]), b1 = rows4(q[i >> 2][i & 3].y, scale[1]);
    }
};

template <class W>
__device__ __forceinline__ void mma(float (&d)[8], uint2 a, uint2 b) {
    if constexpr (W::k_by_columns) mma_m8n8k4_columns(d, a, b);
    else mma_m8n8k4(d, a, b);
}

// Rows of 128 results from shared memory to their place; gate and up rows become activations on the way.
template <bool Up, bool SquaredRelu, class T>
__device__ __forceinline__ void flush(const Args& g, const T* s_out, int pb, int n, int n_tile) {
    const int tid = static_cast<int>(threadIdx.x);
    const bool split = Up && g.split;
    const int c8 = (tid & 7) * 8;
#pragma unroll 1
    for (int r = tid >> 3; r < n; r += 32) {
        const T* const s = s_out + r * k_epi;
        if constexpr (SquaredRelu) {
            auto* const to = reinterpret_cast<uint4*>(static_cast<uint16_t*>(g.out) + static_cast<std::size_t>(pb + r) * g.inter + n_tile * k_tn);
#pragma unroll
            for (int i = tid & 7; i < k_tn / 8; i += 8) {
                const uint4 x = reinterpret_cast<const uint4*>(s)[i];
                const auto act = [&](uint32_t two) {
                    const auto one = [&](uint32_t bits) { return static_cast<uint32_t>(f32_to_bf16_bits(squared_relu_tanh_act(__uint_as_float(bits), g.w.shape.act_clamp))); };
                    return one(two << 16) | (one(two & 0xFFFF0000u) << 16);
                };
                to[i] = make_uint4(act(x.x), act(x.y), act(x.z), act(x.w));
            }
        } else if constexpr (Up) {
            uint16_t v[8];
            const uint4 x = *reinterpret_cast<const uint4*>(s + (split ? c8 : 2 * c8));
            const uint4 y = *reinterpret_cast<const uint4*>(s + (split ? 64 + c8 : 2 * c8 + 8));
            const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, yw[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // split: gates in x, ups in y; else gate and up side by side.
                const uint32_t gs = (xw[i >> 1] >> (16 * (i & 1))) & 0xFFFFu, us = (yw[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;
                const uint32_t both = i < 4 ? xw[i & 3] : yw[i & 3];
                const float gate = __uint_as_float((split ? gs : both & 0xFFFFu) << 16);
                const float up = __uint_as_float((split ? us : both >> 16) << 16);
                v[i] = f32_to_bf16_bits(g.w.shape.softcap_act ? swiglu_act<true>(gate, up, g.w.shape.swiglu_limit)
                                                              : swiglu_act<false>(gate, up, g.w.shape.swiglu_limit));
            }
            *reinterpret_cast<uint4*>(static_cast<uint16_t*>(g.out) + static_cast<std::size_t>(pb + r) * g.inter + n_tile * (k_tn / 2) + c8) =
                make_uint4(v[0] | (static_cast<uint32_t>(v[1]) << 16), v[2] | (static_cast<uint32_t>(v[3]) << 16),
                           v[4] | (static_cast<uint32_t>(v[5]) << 16), v[6] | (static_cast<uint32_t>(v[7]) << 16));
        } else {
            auto* const to = reinterpret_cast<uint4*>(
                static_cast<T*>(g.out) + static_cast<std::size_t>(g.w.pair_dst != nullptr ? __ldg(g.w.pair_dst + pb + r) : pb + r) * g.hidden + n_tile * k_tn);
#pragma unroll
            for (int i = tid & 7; i < k_tn * static_cast<int>(sizeof(T)) / 16; i += 8) to[i] = reinterpret_cast<const uint4*>(s)[i];
        }
    }
}

// n pairs from pair pb times weight tile n_tile (with Keep: and the k_span - 1 after it). rows: this warp's 16 weight rows,
// tile_bytes further in the next tile. Patches = number of 8-row patches, so that the loops have no branches.
template <class W, bool Up, bool Keep, int Patches>
__device__ __forceinline__ void multiply(const Args& g, uint8_t* smem, const uint8_t* const (&first_rows)[2],
                                         std::size_t tile_bytes, int n_tile, int n_tiles, int pb, int n, int k) {
    auto* const s_a = reinterpret_cast<uint2*>(smem);
    auto* const s_out = reinterpret_cast<typename W::Out*>(smem + (Keep ? k_keep_chunks * k_a_buf * 8 : 0));
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;  // see mma_m8n8k4
    const int row0 = (lane & 1) + ((lane >> 4) << 2), col0 = lane & 2;
    const auto a_row_of = [&](int r) { return r < n ? (Up ? __ldg(g.w.pair_token + pb + r) : pb + r) : -1; };

    // Copies: a warp takes 64 bytes of 8 rows at a time, rows 16 apart in the parts.
    constexpr int k_parts = (Patches + 1) / 2;
    const int part_row = (warp >> 2) * 8 + ((lane >> 2) & 7), piece = (warp & 3) * 4 + (lane & 3);
    const uint16_t* src[k_parts];
    uint4 next[k_parts];
#pragma unroll
    for (int j = 0; j < k_parts; ++j) {
        const int a_row = a_row_of(part_row + j * 16);
        src[j] = a_row >= 0 ? g.a + static_cast<std::size_t>(a_row) * k + piece * 8 : nullptr;
    }
    const auto fetch_a = [&](int chunk) {
#pragma unroll
        for (int j = 0; j < k_parts; ++j) {
            next[j] = src[j] != nullptr ? __ldg(reinterpret_cast<const uint4*>(src[j] + chunk * k_chunk))
                                        : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    const auto store_a = [&](int chunk) {
        uint2* const to = s_a + (Keep ? chunk : chunk & 1) * k_a_buf + a_pos(piece * 2) + part_row;
#pragma unroll
        for (int j = 0; j < k_parts; ++j) {
            to[j * 16] = make_uint2(next[j].x, next[j].y);
            to[a_pos(1) + j * 16] = make_uint2(next[j].z, next[j].w);
        }
    };

    const int chunks = k / k_chunk;
    if constexpr (Keep) {
#pragma unroll 1
        for (int chunk = 0; chunk < chunks; ++chunk) {
            fetch_a(chunk);
            store_a(chunk);
        }
        __syncthreads();
    }
#pragma unroll 1
    for (int span = 0; span < (Keep ? k_span : 1) && n_tile + span < n_tiles; ++span) {
        const uint8_t* const rows[2] = {first_rows[0] + span * tile_bytes, first_rows[1] + span * tile_bytes};
        float acc[Patches][2][8];
#pragma unroll
        for (int i = 0; i < Patches * 16; ++i) acc[i >> 4][(i >> 3) & 1][i & 7] = 0.0f;
        W w;
        if constexpr (std::is_same_v<W, ExpertRows<ExpertFormat::q8_0, false, false>>) {
            w.codes = g.codes;
            w.scales = g.scales;
        }
        if constexpr (W::k_by_columns) {
            w.hidden = g.hidden;
            w.row = (n_tile + span) * k_tn + warp * 16;
        }
        w.head(rows, p, oct);
        constexpr int k_ahead = W::k_ahead;
#pragma unroll
        for (int c = 0; c < k_ahead; ++c) {
            if (c == 0) w.template fetch<0, 0>(rows, 0, p, oct), w.template fetch<1, 0>(rows, 0, p, oct);
            else w.template fetch<0, k_ahead - 1>(rows, 1, p, oct), w.template fetch<1, k_ahead - 1>(rows, 1, p, oct);
        }
        if constexpr (!Keep) {
            fetch_a(0);
            store_a(0);
            fetch_a(1);  // k is at least 256
        }
        const auto one_chunk = [&](int chunk, auto place) {
            constexpr int k_place = decltype(place)::value;
            [[maybe_unused]] const bool more = chunk + 1 < chunks;
            if constexpr (!Keep) {
                __syncthreads();
                // The other buffer was last read before the barrier.
                if (more) {
                    store_a(chunk + 1);
                    if (chunk + 2 < chunks) fetch_a(chunk + 2);
                }
            }
            w.begin(rows, chunk, chunks, p, oct);
            const uint2* const a = s_a + (Keep ? chunk : chunk & 1) * k_a_buf + a_pos(w.base(oct)) + p;
            const auto steps = [&](auto half) {
                constexpr int h = decltype(half)::value;
#pragma unroll
                for (int i = h * 4; i < h * 4 + 4; ++i) {
                    uint2 b0, b1;
                    w.template step<k_place>(i, oct, b0, b1);
#pragma unroll
                    for (int t = 0; t < Patches; t += 2) {
                        const uint2* const at = a + a_pos(w.off(i)) + t * 8;
                        const uint2 a0 = at[0], a1 = t + 1 < Patches ? at[8] : uint2{};
                        mma<W>(acc[t][0], a0, b0);
                        if (t + 1 < Patches) mma<W>(acc[t + 1][0], a1, b0);
                        mma<W>(acc[t][1], a0, b1);
                        if (t + 1 < Patches) mma<W>(acc[t + 1][1], a1, b1);
                    }
                }
                if (chunk + k_ahead < chunks) w.template fetch<h, k_place>(rows, chunk + k_ahead, p, oct);
            };
            steps(std::integral_constant<int, 0>{});
            steps(std::integral_constant<int, 1>{});
        };
#pragma unroll 1
        for (int chunk = 0; chunk < chunks; chunk += k_ahead) {
            one_chunk(chunk, std::integral_constant<int, 0>{});
            if constexpr (k_ahead == 2) one_chunk(chunk + 1, std::integral_constant<int, 1>{});
        }
        if constexpr (!Keep) __syncthreads();

        // Add the four octets' parts; octet o keeps row patches o and o + 4.
        const bool o0 = (oct & 1) != 0, o1 = (oct & 2) != 0;
#pragma unroll
        for (int q = 0; q < (Patches + 3) / 4; ++q) {
            float inv[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int a_row = a_row_of((q * 4 + oct) * 8 + row0 + i * 2);
                inv[i] = a_row >= 0 ? __ldg(g.a_scale + a_row) : 1.0f;
            }
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    float r[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const auto part = [&](int t) { return q * 4 + t < Patches ? acc[q * 4 + t][c][e + i] : 0.0f; };
                        const float u = (o0 ? part(1) : part(0)) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? part(0) : part(1), 4);
                        const float v = (o0 ? part(3) : part(2)) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? part(2) : part(3), 4);
                        r[i] = Act::unscale((o1 ? v : u) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? u : v, 8), inv[(e >> 1) & 1], W::k_scale);
                    }
                    auto* const to = s_out + ((q * 4 + oct) * 8 + row0 + (e & 2)) * k_epi + warp * 16 + c * 8 + col0 + (e & 4);
                    if constexpr (sizeof(*to) == 4) {
                        *reinterpret_cast<float2*>(to) = make_float2(r[0], r[1]);
                    } else {
                        *reinterpret_cast<uint32_t*>(to) = pack_bf16x2(r[0], r[1]);
                    }
                }
            }
        }
        __syncthreads();
        flush<Up, W::k_squared_relu>(g, s_out, pb, n, n_tile + span);
        __syncthreads();
    }
}

// run(number of 8-row patches), as a constant.
template <class Run>
__device__ __forceinline__ void for_patches(int n, const Run& run) {
    switch ((n + 7) >> 3) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 5: run(std::integral_constant<int, 5>{}); break;
        case 6: run(std::integral_constant<int, 6>{}); break;
        case 7: run(std::integral_constant<int, 7>{}); break;
        default: run(std::integral_constant<int, 8>{}); break;
    }
}

template <ExpertFormat Fmt, bool S8tc, bool Up, bool Keep>
__global__ void __launch_bounds__(k_nt, 1) wgemm_kq_sm70_kernel(const Args g) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5;
    const int p = (tid & 3) + (((tid >> 4) & 1) << 2);

    const int k = Up ? g.hidden : g.inter, ne = Up ? 2 * g.inter : g.hidden;
    const int n_tiles = ne / k_tn;
    const int per_tile = Keep ? (n_tiles + k_span - 1) / k_span : n_tiles;  // blocks
    const int tile = static_cast<int>(blockIdx.x) / per_tile;
    const int n_tile = static_cast<int>(blockIdx.x) % per_tile * (Keep ? k_span : 1);
    if (g.w.tiles_n != nullptr && tile >= *g.w.tiles_n) return;
    const TileDesc td = g.w.tiles[tile];

    // This warp's 16 weight rows. In the split layout a tile is 64 gate rows and the 64 up rows that go with them.
    const bool split = Up && g.split;
    const std::size_t row_bytes = expert_row_bytes(Fmt, k);
    const int first = split ? n_tile * 64 + (warp & 3) * 16 + (warp >> 2) * g.inter : n_tile * k_tn + warp * 16;
    const uint8_t* const base = g.codes + (static_cast<std::size_t>(td.expert) * ne + first) * row_bytes;
    const uint8_t* const rows[2] = {S8tc ? base : base + p * row_bytes, S8tc ? base : base + (p + 8) * row_bytes};

#pragma unroll 1
    for (int done = 0; done < td.pairs; done += k_rows) {
        const int pb = td.pair_begin + done, n = min(k_rows, td.pairs - done);
        const auto run = [&](auto patches) {
            multiply<ExpertRows<Fmt, S8tc, Up>, Up, Keep, decltype(patches)::value>(g, smem, rows, k_tn * row_bytes, n_tile, n_tiles, pb, n, k);
        };
        for_patches(n, run);
    }
}

// MXFP4 experts without a gate (up: squared ReLU), W = NongatedRows or NongatedColumns.
template <class W, bool Up>
__global__ void __launch_bounds__(k_nt, 1) wgemm_nongated_sm70_kernel(const Args g) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, p = (tid & 3) + (((tid >> 4) & 1) << 2);
    const int k = Up ? g.hidden : g.inter, ne = Up ? g.inter : g.hidden, n_tiles = ne / k_tn;
    const int tile = static_cast<int>(blockIdx.x) / n_tiles, n_tile = static_cast<int>(blockIdx.x) % n_tiles;
    if (g.w.tiles_n != nullptr && tile >= *g.w.tiles_n) return;
    const TileDesc td = g.w.tiles[tile];
    const std::size_t row_bytes = expert_row_bytes(ExpertFormat::mxfp4, k);
    const uint8_t* const expert = g.codes + static_cast<std::size_t>(td.expert) * ne * row_bytes;
    const uint8_t* const base = expert + static_cast<std::size_t>(n_tile * k_tn + warp * 16) * row_bytes;
    const uint8_t* const rows[2] = {W::k_by_columns ? expert : base + p * row_bytes, W::k_by_columns ? expert : base + (p + 8) * row_bytes};
#pragma unroll 1
    for (int done = 0; done < td.pairs; done += k_rows) {
        const int pb = td.pair_begin + done, n = min(k_rows, td.pairs - done);
        const auto run = [&](auto patches) { multiply<W, Up, false, decltype(patches)::value>(g, smem, rows, 0, n_tile, n_tiles, pb, n, k); };
        for_patches(n, run);
    }
}

// Rows of a dense matrix: block x + grid * y does 64 rows of a times 128 rows of the weights.
constexpr int k_group = 8;  // token blocks side by side
// row_bytes: of a row, or of a strip of 16 rows in tiles.
template <class W, int StripRows>
__global__ void __launch_bounds__(k_nt, 1) dense_gemm_sm70_kernel(const Args g, int m, int k, std::size_t row_bytes) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, p = (tid & 3) + (((tid >> 4) & 1) << 2);
    // Neighbouring blocks share a weight tile, and groups of them the activations: both then meet in L2.
    const int grid_n = static_cast<int>(gridDim.x), grid_m = static_cast<int>(gridDim.y);
    const int at = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x), per_group = k_group * grid_n, group = at / per_group;
    const int group_m = min(grid_m - group * k_group, k_group), in_group = at - group * per_group;
    const int n_tile = in_group / group_m, pb = (group * k_group + in_group % group_m) * k_rows;
    const uint8_t* const base = g.codes + static_cast<std::size_t>((n_tile * k_tn + warp * 16) / StripRows) * row_bytes;
    const uint8_t* const rows[2] = {base + (StripRows == 1 ? p * row_bytes : 0), base + (StripRows == 1 ? (p + 8) * row_bytes : 0)};
    const int n = min(k_rows, m - pb);
    const auto run = [&](auto patches) {
        multiply<W, false, false, decltype(patches)::value>(g, smem, rows, 0, n_tile, 0x7FFFFFFF, pb, n, k);
    };
    if (n > 32) {
        run(std::integral_constant<int, 8>{});
    } else if (n > 16) {
        run(std::integral_constant<int, 4>{});
    } else {
        run(std::integral_constant<int, 2>{});
    }
}

__global__ void __launch_bounds__(256) act_to_f16_kernel(const uint16_t* __restrict__ x, int rows, int k,
                                                         const float* __restrict__ scale, uint16_t* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (row >= rows) return;
    const uint32_t c = Act::param(scale[row], true);
    const std::size_t at = static_cast<std::size_t>(row) * k;
    for (int i = static_cast<int>(threadIdx.x & 31) * 8; i < k; i += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + at + i);
        const uint2 a = Act::put(v, 0, c), b = Act::put(v, 1, c);
        *reinterpret_cast<uint4*>(out + at + i) = make_uint4(a.x, a.y, b.x, b.y);
    }
}

// The same for the rows of the tiles only, scales included; a block per tile.
__global__ void __launch_bounds__(256) tiles_to_f16_kernel(const uint16_t* __restrict__ x, const TileDesc* __restrict__ tiles,
                                                           const int32_t* __restrict__ tiles_n, int k, float* __restrict__ scale,
                                                           uint16_t* __restrict__ out) {
    const int tile = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x & 31);
    if (tile >= *tiles_n) return;
    const TileDesc td = tiles[tile];
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x >> 5); i < td.pairs; i += 8) {
        const std::size_t row = static_cast<std::size_t>(td.pair_begin) + i;
        const auto* const from = reinterpret_cast<const uint4*>(x + row * k);
        auto* const to = reinterpret_cast<uint4*>(out + row * k);
        uint32_t mx = 0u;
        for (int j = lane; j < k >> 3; j += 32) mx = max(mx, sm70gemm::largest_bf16(from[j]));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = max(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, s));
        const float sc = sm70gemm::row_scale(mx);
        if (lane == 0) scale[row] = sc;
        const uint32_t c = Act::param(sc, true);
        for (int j = lane; j < k >> 3; j += 32) {
            const uint4 v = from[j];
            const uint2 a = Act::put(v, 0, c), b = Act::put(v, 1, c);
            to[j] = make_uint4(a.x, a.y, b.x, b.y);
        }
    }
}

template <bool Up>
void run(const void* codes, const float* factor, ExpertFormat fmt, GateUpLayout layout, ExpertLayout exp_layout,
         const uint16_t* a, const float* a_scale, int tokens, const RouteWork& work, uint16_t* out, const LaunchPolicy& policy,
         cudaStream_t stream, const char* tag) {
    SEPPIA_CHECK(tokens >= 0, tag);
    if (tokens == 0) return;
    SEPPIA_CHECK(wgemm_kq_sm70_supported(fmt, layout, Up, policy, work.shape) && factor == nullptr && codes != nullptr &&
                     a != nullptr && a_scale != nullptr && out != nullptr && work.tiles_n != nullptr && work.tiles != nullptr &&
                     (Up ? work.pair_token != nullptr : work.pair_dst != nullptr),
                 tag);
    if (fmt == ExpertFormat::mxfp4) {
        const bool columns = exp_layout == ExpertLayout::mxfp4_col_g32;
        SEPPIA_CHECK(columns ? !Up && (reinterpret_cast<std::uintptr_t>(codes) & 7u) == 0u : exp_layout == ExpertLayout::row_major, tag);
        int tr = 0;
        const int grid = plan_wgemm_grid<Up ? WgemmMode::up : WgemmMode::down>(tokens, work, tr, tag, GateUpLayout::nongated);
        const Args g{static_cast<const uint8_t*>(codes), nullptr, a, a_scale, work, out, work.shape.hidden, work.shape.inter, false};
        launch_dyn_smem(columns ? wgemm_nongated_sm70_kernel<NongatedColumns, false> : wgemm_nongated_sm70_kernel<NongatedRows<Up>, Up>, grid, k_smem, stream, g);
        return;
    }
    const bool s8tc = exp_layout == ExpertLayout::s8tc_16x256;
    SEPPIA_CHECK(s8tc ? fmt == ExpertFormat::q4_k : exp_layout == ExpertLayout::row_major, tag);
    int tr = 0;
    const int grid = plan_wgemm_grid<Up ? WgemmMode::up : WgemmMode::down>(tokens, work, tr, tag, layout);
    const Args g{static_cast<const uint8_t*>(codes), nullptr, a, a_scale, work, out, work.shape.hidden, work.shape.inter,
                 layout == GateUpLayout::split};
    const bool keep = !Up && work.shape.inter <= k_keep_chunks * k_chunk;
    const int n_tiles = Up ? 2 * work.shape.inter / k_tn : work.shape.hidden / k_tn;
    const auto launch = [&](auto two_chunks, auto all) {
        if (keep) {
            launch_dyn_smem(all, grid / n_tiles * math::ceil_div(n_tiles, k_span), k_smem_keep, stream, g);
        } else {
            launch_dyn_smem(two_chunks, grid, k_smem, stream, g);
        }
    };
    if (s8tc) {
        launch(wgemm_kq_sm70_kernel<ExpertFormat::q4_k, true, Up, false>, wgemm_kq_sm70_kernel<ExpertFormat::q4_k, true, Up, !Up>);
    } else if (fmt == ExpertFormat::q4_k) {
        launch(wgemm_kq_sm70_kernel<ExpertFormat::q4_k, false, Up, false>, wgemm_kq_sm70_kernel<ExpertFormat::q4_k, false, Up, !Up>);
    } else if (fmt == ExpertFormat::q5_k) {
        launch(wgemm_kq_sm70_kernel<ExpertFormat::q5_k, false, Up, false>, wgemm_kq_sm70_kernel<ExpertFormat::q5_k, false, Up, !Up>);
    } else if (fmt == ExpertFormat::q5_1) {
        if constexpr (!Up) {
            SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(codes) & 7u) == 0u, tag);
            launch(wgemm_kq_sm70_kernel<ExpertFormat::q5_1, false, false, false>, wgemm_kq_sm70_kernel<ExpertFormat::q5_1, false, false, true>);
        }
    } else {
        launch(wgemm_kq_sm70_kernel<ExpertFormat::q6_k, false, Up, false>, wgemm_kq_sm70_kernel<ExpertFormat::q6_k, false, Up, !Up>);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Up>
void run_mx(const Expert& expert, const uint16_t* a, const float* a_scale, const RouteWork& work, int tiles, void* out,
            const LaunchPolicy& policy, cudaStream_t stream) {
    if (tiles == 0) return;
    SEPPIA_CHECK(wgemm_mx_sm70_supported(expert, policy, work.shape) && tiles > 0 && a != nullptr && a_scale != nullptr &&
                     out != nullptr && work.tiles != nullptr && (Up ? work.pair_token : work.pair_dst) != nullptr,
                 "moe::wgemm_mx_sm70: invalid arguments");
    const Args g{static_cast<const uint8_t*>(Up ? expert.w13 : expert.w2), nullptr, a, a_scale, work, out, work.shape.hidden, work.shape.inter, true};
    launch_dyn_smem(wgemm_kq_sm70_kernel<ExpertFormat::mxfp4, false, Up, false>,
                    tiles * ((Up ? 2 * work.shape.inter : work.shape.hidden) / k_tn), k_smem, stream, g);
}

}  // namespace

bool wgemm_mx_sm70_supported(const Expert& expert, const LaunchPolicy& policy, const Shape& s) noexcept {
    return policy.cc >= 70 && policy.cc < 80 && expert.w13_format == ExpertFormat::mxfp4 && expert.w2_format == ExpertFormat::mxfp4 &&
           expert.gate_up == GateUpLayout::split && expert.w13_layout == ExpertLayout::row_major &&
           expert.w2_layout == ExpertLayout::row_major && expert.w13_factor == nullptr && expert.w2_factor == nullptr &&
           s.act == MoeAct::swiglu && s.hidden > 0 && s.inter > 0 && s.hidden % (2 * k_chunk) == 0 &&
           s.inter % (2 * k_chunk) == 0 && fast_smem_fits(policy, k_smem);
}

void wgemm_gate_up_mx_sm70(const Expert& expert, const uint16_t* x_f16, const float* x_scale, const RouteWork& work, int tiles,
                           uint16_t* act_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    run_mx<true>(expert, x_f16, x_scale, work, tiles, act_bf16, policy, stream);
}

void wgemm_down_mx_sm70(const Expert& expert, const uint16_t* act_f16, const float* act_scale, const RouteWork& work, int tiles,
                        float* down, const LaunchPolicy& policy, cudaStream_t stream) {
    run_mx<false>(expert, act_f16, act_scale, work, tiles, down, policy, stream);
}

bool wgemm_kq_sm70_supported(ExpertFormat format, GateUpLayout layout, bool is_up, const LaunchPolicy& policy,
                             const Shape& shape) noexcept {
    if (format == ExpertFormat::q5_1) {  // blocks of 32: any multiple of a chunk, two chunks at least
        return policy.cc >= 70 && policy.cc < 80 && !is_up && shape.hidden > 0 && shape.hidden % k_tn == 0 &&
               shape.inter >= 2 * k_chunk && shape.inter % k_chunk == 0 && fast_smem_fits(policy, k_smem_keep);
    }
    if (format == ExpertFormat::mxfp4) {  // without a gate; for exponent bytes to 128, see mx_scale
        return policy.cc >= 70 && policy.cc < 80 && (!is_up || layout == GateUpLayout::nongated) && shape.act == MoeAct::squared_relu_tanh &&
               shape.hidden > 0 && shape.inter > 0 && shape.hidden % (2 * k_chunk) == 0 && shape.inter % (2 * k_chunk) == 0 &&
               fast_smem_fits(policy, k_smem);
    }
    const bool fmt_ok = format == ExpertFormat::q4_k || format == ExpertFormat::q5_k || format == ExpertFormat::q6_k;
    return policy.cc >= 70 && policy.cc < 80 && fmt_ok && (!is_up || layout != GateUpLayout::nongated) &&
           wgemm_q8_supported(format, layout, is_up, policy, shape) && fast_smem_fits(policy, k_smem_keep);
}

void quantize_f16(const uint16_t* x_bf16, int rows, int cols, uint16_t* out_f16, float* out_scale, cudaStream_t stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(x_bf16 != nullptr && out_f16 != nullptr && out_scale != nullptr, "moe::quantize_f16: invalid arguments");
    blas::bf16_row_scale(x_bf16, cols, rows, cols, out_scale, stream);
    act_to_f16_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(x_bf16, rows, cols, out_scale, out_f16);
    CUDA_CHECK(cudaGetLastError());
}

void quantize_f16_tiles(const uint16_t* act_bf16, int tokens, const RouteWork& work, uint16_t* out_f16, float* out_scale,
                        cudaStream_t stream) {
    if (tokens <= 0) return;
    const int cols = work.shape.inter;
    SEPPIA_CHECK(act_bf16 != nullptr && out_f16 != nullptr && out_scale != nullptr && work.tiles != nullptr && work.tiles_n != nullptr &&
                     cols > 0 && cols % 8 == 0,
                 "moe::quantize_f16_tiles: invalid arguments");
    int tr = 0;
    const int grid = plan_wgemm_grid<WgemmMode::down>(tokens, work, tr, "moe::quantize_f16_tiles: bad tiles") / (work.shape.hidden / k_tn);
    tiles_to_f16_kernel<<<grid, 256, 0, stream>>>(act_bf16, work.tiles, work.tiles_n, cols, out_scale, out_f16);
    CUDA_CHECK(cudaGetLastError());
}

void wgemm_gate_up_kq_sm70(const Expert& expert, const uint16_t* x_f16, const float* x_scale, int tokens,
                           const RouteWork& work, uint16_t* act_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    run<true>(expert.w13, expert.w13_factor, expert.w13_format, expert.gate_up, expert.w13_layout, x_f16, x_scale, tokens,
              work, act_bf16, policy, stream, "moe::wgemm_gate_up_kq_sm70: invalid arguments");
}

void wgemm_down_kq_sm70(const Expert& expert, const uint16_t* act_f16, const float* act_scale, int tokens,
                        const RouteWork& work, uint16_t* down_bf16, const LaunchPolicy& policy, cudaStream_t stream) {
    run<false>(expert.w2, expert.w2_factor, expert.w2_format, GateUpLayout::interleaved, expert.w2_layout, act_f16, act_scale,
               tokens, work, down_bf16, policy, stream, "moe::wgemm_down_kq_sm70: invalid arguments");
}

}  // namespace seppia::kernels::moe

namespace seppia::kernels::dense {

bool q8_gemm_sm70_supported(const weights::Dense& w, const gpu::Facts& facts) noexcept {
    if (facts.cc_major != 7 || w.row_map != nullptr || w.data == nullptr || w.rows < 128 || w.cols % 256 != 0) return false;
    if (w.layout == weights::DenseLayout::s8tc_16x32) {
        return w.rows % 128 == 0 && detail::with_format(w.format, [](auto) { return true; });
    }
    return w.rows % 8 == 0 && w.format == weights::DenseFormat::q8_0 && w.layout == weights::DenseLayout::row_major && w.scales != nullptr && w.zeros == nullptr &&
           w.group_elems == 0;
}

void q8_gemm_sm70(const uint16_t* x_f16, const float* x_scale, int m, const weights::Dense& w, uint16_t* y_bf16, int ldy, Stream stream) {
    if (m <= 0) return;
    const bool tiles = w.layout == weights::DenseLayout::s8tc_16x32;
    SEPPIA_CHECK(x_f16 != nullptr && x_scale != nullptr && y_bf16 != nullptr && ldy >= w.rows && ldy % 8 == 0 && w.rows >= 128 &&
                     w.rows % (tiles ? 128 : 8) == 0 && w.cols % 256 == 0 && (reinterpret_cast<std::uintptr_t>(x_f16) & 15u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(y_bf16) & 15u) == 0u && (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u &&
                     (tiles || w.scales != nullptr),
                 "dense::q8_gemm_sm70: invalid arguments");
    moe::Args g{};
    g.codes = static_cast<const uint8_t*>(w.data);
    g.scales = static_cast<const uint16_t*>(w.scales);
    g.a = x_f16;
    g.a_scale = x_scale;
    g.out = y_bf16;
    g.hidden = ldy;
    const auto launch = [&](auto kernel, std::size_t row_bytes) {
        constexpr int smem = moe::k_smem;
        kernels::set_dynamic_smem_once(kernel, smem);
        const auto go = [&](const moe::Args& a, int n_tiles) {
            kernel<<<dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>((m + 63) / 64)), 256, smem, stream>>>(a, m, w.cols, row_bytes);
            CUDA_CHECK(cudaGetLastError());
        };
        go(g, w.rows / 128);
        if (w.rows % 128 != 0) {  // rows only: the last 128 once more as a tile of their own; the shared ones get the same bits
            moe::Args t = g;
            const std::size_t first = static_cast<std::size_t>(w.rows - 128);
            t.codes += first * row_bytes;
            t.scales += first * static_cast<std::size_t>(w.cols / 32);
            t.out = y_bf16 + first;
            go(t, 1);
        }
        return true;
    };
    if (tiles) {
        SEPPIA_CHECK(detail::with_format(w.format, [&](auto f) {
                         constexpr auto F = decltype(f)::value;
                         return launch(moe::dense_gemm_sm70_kernel<moe::DenseTiles<F>, 16>,
                                       static_cast<std::size_t>(w.cols / 32) * sizeof(typename detail::Info<F>::Tile));
                     }),
                     "dense::q8_gemm_sm70: format without a kernel");
    } else {
        launch(moe::dense_gemm_sm70_kernel<moe::ExpertRows<weights::ExpertFormat::q8_0, false, false>, 1>, static_cast<std::size_t>(w.cols));
    }
}

}  // namespace seppia::kernels::dense
