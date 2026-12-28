#include "kernels/dense/s8tc_sm70.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/dispatch.cuh"
#include "kernels/common/sm70_gemm.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/s8tc_sm70_tiles.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// The layers that run in every step of a writing round, on the V100's own tensor-core step (mma m8n8k4, f16). One loop for
// all four kinds of layer and short code: each runs once per layer, with its code out of every cache.
// docs/v100/TECHNICAL.md.
namespace seppia::kernels::dense::detail {
namespace {

constexpr int k_sp_warps = 32, k_sp_threads = k_sp_warps * 32, k_sp_m = 8;  // tokens per block
constexpr int k_sp_max_m = 32;  // more tokens are more blocks (grid z), so a token gets the same bits in any batch

// Both factors of a product carry their scale in f16. Activations enter as (q / 256) * (16 * scale) = 2^-4 of their value and
// weights as 2^4: activations up to 65504 * 8 fit (larger ones saturate), and both scales stay normal f16 numbers for blocks that peak above 5e-4.
constexpr float k_sp_x = 16.0f;
static_assert(k_sp_x == k_sp_w);

// Not fminf(): it would turn NaN into the limit, and a broken activation into a plausible result.
__device__ __forceinline__ __half2 x_scale(float ds) {
    if (ds == INFINITY) ds = NAN;  // an infinite activation: its bytes are all 0, and 0 * infinity must not become 0
    const float v = ds * k_sp_x;
    return __float2half2_rn(v > 65504.0f ? 65504.0f : v);
}

// Four int8 b times a scale: under the byte 0x44 they are the f16 numbers 4 + b / 256, so only the product is rounded.
__device__ __forceinline__ uint2 activation_f16(uint32_t w, __half2 scale) {
    w ^= 0x80808080u;
    const uint32_t v[2] = {__byte_perm(w, 0x44u, 0x4140u), __byte_perm(w, 0x44u, 0x4342u)}, c = 0xC480C480u;
    const __half2 off = *reinterpret_cast<const __half2*>(&c);
    const __half2 r[2] = {__hmul2(__hadd2(*reinterpret_cast<const __half2*>(&v[0]), off), scale),
                          __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&v[1]), off), scale)};
    return make_uint2(*reinterpret_cast<const uint32_t*>(&r[0]), *reinterpret_cast<const uint32_t*>(&r[1]));
}

// sum[h][i]: row 8 * h + (lane & 1) + 4 * (lane >> 4) + (i & 2), column (lane & 2) + (i & 1) + (i & 4).
__device__ __forceinline__ void add_products(const uint2 (&a)[4], uint2 x0, uint2 x1, float (&sum)[2][8]) {
    sm70gemm::mma_m8n8k4(sum[0], a[0], x0);
    sm70gemm::mma_m8n8k4(sum[0], a[1], x1);
    sm70gemm::mma_m8n8k4(sum[1], a[2], x0);
    sm70gemm::mma_m8n8k4(sum[1], a[3], x1);
}

// Place of a row among the 32 banks: no two lanes meet, neither storing (8 rows, 4 tokens) nor loading (32 rows).
__device__ __forceinline__ int bank(int row, int tok) { return (row + (tok >> 1) * 8) & 31; }

// The four octets hold the same 16 x 8 sums, each over a quarter of the columns. Adds them; every lane keeps v[h][i]:
// row 8 * h + lane_row(lane), column lane_token(lane) + i.
__device__ __forceinline__ int lane_row(int lane) { return (lane & 1) + 4 * (lane >> 4) + ((lane & 4) >> 1); }
__device__ __forceinline__ int lane_token(int lane) { return (lane & 2) + ((lane & 8) >> 1); }

__device__ __forceinline__ void add_octets(const float (&sum)[2][8], float (&v)[2][2], int lane) {
    const bool up_r = (lane & 4) != 0, up_c = (lane & 8) != 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float a[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = (i & 1) + (i & 2) * 2;
            a[i] = (up_r ? sum[h][e + 2] : sum[h][e]) + __shfl_xor_sync(0xFFFFFFFFu, up_r ? sum[h][e] : sum[h][e + 2], 4);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            v[h][i] = (up_c ? a[i + 2] : a[i]) + __shfl_xor_sync(0xFFFFFFFFu, up_c ? a[i] : a[i + 2], 8);
        }
    }
}

__device__ __forceinline__ void store_sums(const float (&sum)[2][8], float (&to)[k_sp_m][32], int row0, int lane) {
    float v[2][2];
    add_octets(sum, v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = row0 + (i & 2) * 4 + lane_row(lane), tok = lane_token(lane) + (i & 1);
        to[tok][bank(row, tok)] = v[i >> 1][i & 1];
    }
}

__device__ __forceinline__ float sigmoid(float v) { return __fdividef(1.0f, 1.0f + expf(-v)); }

// emit_q8_warp32, same results, in fewer instructions: loops, and every lane writes its own byte.
__device__ __forceinline__ void emit_q8(uint16_t bits, int32_t* qs_out, float2* ds_out, std::size_t blk, int lane) {
    const float v = bf16_bits_to_f32(bits);
    float top = fabsf(v);
#pragma unroll 1
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
    const int q = top > 0.0f ? max(-127, min(127, __float2int_rn(v * (127.0f / top)))) : 0;
    reinterpret_cast<int8_t*>(qs_out)[blk * 32 + lane] = static_cast<int8_t>(q);
    int sum = q;
#pragma unroll 1
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    const float d = top * (1.0f / 127.0f);
    if (lane == 0) ds_out[blk] = make_float2(d, d * static_cast<float>(sum));
}

// Layer kinds. k_parts: 16-row strips of weights per block; strips 2i and 2i + 1 are rows 0-15 and 16-31 of raw(i).
struct PlainOut {
    static constexpr int k_parts = 2, k_unit = 1;
    static constexpr bool k_split = false;
    void* out;
    int rows;
    bool f32;
    DenseEpilogue epi;
    __device__ __forceinline__ int strip(int part, int bx) const { return bx * 2 + part; }
    template <class Raw>
    __device__ __forceinline__ void finish(const Raw& raw, int bx, int tok, int lane) const {
        store(raw(0), bx * 32 + lane, tok);
    }
    __device__ __forceinline__ void store(float v, int r, int tok) const {
        if (r >= rows) return;
        const std::size_t at = static_cast<std::size_t>(tok) * rows + r;
        if (f32) static_cast<float*>(out)[at] = round_bf16(v);
        else store_dense_bf16(static_cast<uint16_t*>(out), at, v, epi);
    }
};

// Few rows and very many columns (hyper connections, 320 x 10,240): shares of the columns, or most of the card would stand still.
struct PlainSplitOut : PlainOut {
    static constexpr bool k_split = true;
};

struct SiluOut {
    static constexpr int k_parts = 2;
    static constexpr bool k_split = true;
    uint16_t* silu_out;
    float* tail_out;
    int32_t* qs_out;
    float2* ds_out;
    int silu_rows, tail_rows;
    float pre_scale, tail_scale;
    __device__ __forceinline__ int strip(int part, int bx) const { return bx * 2 + part; }
    template <class Raw>
    __device__ __forceinline__ void finish(const Raw& raw, int bx, int tok, int lane) const {
        const float scaled = round_bf16(raw(0)) * pre_scale, gate = sigmoid(scaled);
        const int r = bx * 32 + lane;
        if (bx * 32 < silu_rows) {
            const uint16_t bits = f32_to_bf16_bits(scaled * gate);
            if (silu_out != nullptr) silu_out[static_cast<std::size_t>(tok) * silu_rows + r] = bits;
            emit_q8(bits, qs_out, ds_out, static_cast<std::size_t>(tok) * (silu_rows >> 5) + bx, lane);
        } else if (tail_out != nullptr && lane < tail_rows) {
            tail_out[static_cast<std::size_t>(tok) * tail_rows + lane] = tail_scale * gate;
        }
    }
};

struct MixOut {
    static constexpr int k_parts = 8;
    static constexpr bool k_split = false;
    const __nv_bfloat16* xn;
    uint16_t* out;
    uint16_t* tap_out;
    std::size_t tap_row, tap_col;
    int32_t* qs_out;
    float2* ds_out;
    int dim;
    __device__ __forceinline__ int strip(int part, int bx) const { return (part >> 1) * (dim >> 4) + bx * 2 + (part & 1); }
    template <class Raw>
    __device__ __forceinline__ void finish(const Raw& raw, int bx, int tok, int lane) const {
        const int d = bx * 32 + lane;
        const __nv_bfloat16* x = xn + static_cast<std::size_t>(tok) * 4 * dim + d;
        float g = 0.0f;
#pragma unroll 1
        for (int i = 0; i < 4; ++i, x += dim) g = fmaf(sigmoid(round_bf16(raw(i))), __bfloat162float(*x), g);
        const uint16_t bits = f32_to_bf16_bits(g * 0.25f);
        out[static_cast<std::size_t>(tok) * dim + d] = bits;
        if (tap_out != nullptr) tap_out[static_cast<std::size_t>(tok) * tap_row + tap_col + d] = bits;
        if (qs_out != nullptr) emit_q8(bits, qs_out, ds_out, static_cast<std::size_t>(tok) * (dim >> 5) + bx, lane);
    }
};

struct SwigluOut {
    static constexpr int k_parts = 4, k_unit = 2;
    static constexpr bool k_split = true;
    uint16_t* out;
    int32_t* qs_out;
    float2* ds_out;
    int rows;
    __device__ __forceinline__ int strip(int part, int bx) const { return bx * 2 + (part & 1); }
    template <class Raw>
    __device__ __forceinline__ void finish(const Raw& raw, int bx, int tok, int lane) const {
        const float g = round_bf16(raw(0));
        const uint16_t bits = f32_to_bf16_bits(g * sigmoid(g) * round_bf16(raw(1)));
        if (out != nullptr) out[static_cast<std::size_t>(tok) * rows + bx * 32 + lane] = bits;
        if (qs_out != nullptr) emit_q8(bits, qs_out, ds_out, static_cast<std::size_t>(tok) * (rows >> 5) + bx, lane);
    }
};

struct SmallSmem {
    float sum[k_sp_warps / 2][k_sp_m][32];  // [pair of strips * k_sub + share][token][bank(row of 32, token)]
    float total[4][k_sp_m][32];
    uint32_t last;
};

// Grid: x = 32 output rows, y = share of the columns, z = 8 tokens. Every warp has its own strip and every k_sub-th tile of the share.
template <weights::DenseFormat F, class Out>
__global__ void __launch_bounds__(k_sp_threads, 1)
s8tc_step_sm70_kernel(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, const int32_t* __restrict__ all_qs,
                    const float2* __restrict__ all_ds, float* __restrict__ partial, uint32_t* __restrict__ done, int strips,
                    int nblk, int all_m, Out o) {
    extern __shared__ __align__(8) uint8_t raw_smem[];
    auto& sm = *reinterpret_cast<SmallSmem*>(raw_smem);
    constexpr int k_parts = Out::k_parts, k_sub = k_sp_warps / k_parts, k_raw = k_parts / 2;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x), sk = static_cast<int>(blockIdx.y), split = static_cast<int>(gridDim.y);
    const int group = static_cast<int>(blockIdx.z), tok0 = group * k_sp_m, m = min(k_sp_m, all_m - tok0);
    const int32_t* const q8_qs = all_qs + static_cast<std::size_t>(tok0) * nblk * 8;
    const float2* const q8_ds = all_ds + static_cast<std::size_t>(tok0) * nblk;
    const int part = warp / k_sub, strip = o.strip(part, bx);
    const int end = strip < strips ? (sk + 1) * nblk / split : 0;
    const int blk = sk * nblk / split + warp % k_sub;

    float sum[2][8] = {};
    const uint8_t* const w = w1 != nullptr && part >= k_parts / 2 ? w1 : w0;
    const int p = lane_p(lane), oct = lane_oct(lane), n = end > blk ? (end - blk + k_sub - 1) / k_sub : 0;
    const Reader<F> tiles(w, (strip < strips ? strip * nblk : 0) + blk, lane);
    const int32_t* const xs = q8_qs + static_cast<std::size_t>(p * nblk + blk) * 8 + oct;
    const float2* const ds = q8_ds + p * nblk + blk;
    Step<F> next{};
    uint32_t x[2] = {};
    float d = 0.0f;
    const auto load = [&](int i) {
        tiles.load(next, i * k_sub);
        if (p < m) {
            x[0] = static_cast<uint32_t>(__ldg(xs + i * k_sub * 8));
            x[1] = static_cast<uint32_t>(__ldg(xs + i * k_sub * 8 + 4));
            d = __ldg(&ds[i * k_sub].x);
        }
    };
    if (n > 0) load(0);
#pragma unroll 1
    for (int i = 0; i < n; ++i) {
        uint2 a[4];
        step_weights(next, a);
        const __half2 scale = x_scale(d);
        const uint2 x0 = activation_f16(x[0], scale), x1 = activation_f16(x[1], scale);
        if (i + 1 < n) load(i + 1);
        add_products(a, x0, x1, sum);
    }
    store_sums(sum, sm.sum[(part >> 1) * k_sub + warp % k_sub], (part & 1) * 16, lane);
    __syncthreads();

    const int tok = warp;
    float* const total = &sm.total[0][tok][lane];
    constexpr int k_next = k_sp_m * 32;  // from total(i) to total(i + 1)
    if (tok < m) {
#pragma unroll 1
        for (int i = 0; i < k_raw; ++i) {
            const float* const s = &sm.sum[i * k_sub][tok][bank(lane, tok)];
            float v = 0.0f;
#pragma unroll
            for (int j = 0; j < k_sub; ++j) v += s[j * 32 * k_sp_m];
            total[i * k_next] = v;
            if (Out::k_split && split > 1) __stcg(partial + (((static_cast<std::size_t>(bx) * split + sk) * all_m + tok0 + tok) * k_raw + i) * 32 + lane, v);
        }
    }
    if (Out::k_split && split > 1) {
        __syncthreads();
        if (tid == 0) sm.last = splitk_arrive_last(done, bx * static_cast<int>(gridDim.z) + group, split);
        __syncthreads();
        if (sm.last == 0u) return;
    }
    if (tok >= m) return;
    if (Out::k_split && split > 1) {
#pragma unroll 1
        for (int i = 0; i < k_raw; ++i) {
            const float* from = partial + ((static_cast<std::size_t>(bx) * split * all_m + tok0 + tok) * k_raw + i) * 32 + lane;
            float v = 0.0f;
#pragma unroll 1
            for (int s = 0; s < split; ++s, from += static_cast<std::size_t>(all_m) * k_raw * 32) v += __ldcg(from);
            total[i * k_next] = v;
        }
    }
    o.finish([&](int i) { return total[i * k_next]; }, bx, tok0 + tok, lane);
}

// For layers that use the activations many times per SM: converts them once. All threads of the block, then a barrier.
__device__ __forceinline__ float step_of(float2 d) { return d.x; }
__device__ __forceinline__ float step_of(float d) { return d; }

// to[block of 32 columns][4 of them][token], room tokens each, zeros from token m on. stride: blocks from token to token.
template <class D>
__device__ __forceinline__ void fill(uint2* to, const int32_t* qs, const D* ds, int nblk, int stride, int m, int room, int tid, int threads) {
#pragma unroll 1
    for (int i = tid; i < nblk * 8 * room; i += threads) {
        const int k = i / room, tok = i - k * room, word = k & 7, b = k >> 3;
        uint2 v{};
        if (tok < m) {
            const int at = tok * stride + b;
            v = activation_f16(static_cast<uint32_t>(__ldg(qs + at * 8 + word)), x_scale(step_of(__ldg(&ds[at]))));
        }
        to[i] = v;
    }
}

constexpr int k_run_ahead = 3;  // tiles under way per warp: one keeps the memory only three quarters busy

// Adds n tiles of a strip. x: this lane's first activation words, with room for `room` tokens; own: this lane has a token there.
// Whole groups first, without a branch in them, then the rest.
template <weights::DenseFormat F>
__device__ __forceinline__ void add_tiles(const Reader<F>& row, int n, const uint2* x, int room, bool own, float (&sum)[2][8]) {
    Step<F> next[k_run_ahead] = {};
#pragma unroll
    for (int k = 0; k < k_run_ahead; ++k) {
        if (k < n) row.load(next[k], k);
    }
    const auto add = [&](int k, int load) {
        uint2 a[4], x0{}, x1{};
        step_weights(next[k], a);
        if (load < n) row.load(next[k], load);
        if (own) x0 = x[k * 8 * room], x1 = x[k * 8 * room + 4 * room];
        add_products(a, x0, x1, sum);
    };
    int i = 0;
#pragma unroll 1
    for (; i + k_run_ahead <= n; i += k_run_ahead, x += 8 * room * k_run_ahead) {
#pragma unroll
        for (int k = 0; k < k_run_ahead; ++k) add(k, i + k + k_run_ahead);
    }
#pragma unroll
    for (int k = 0; k + 1 < k_run_ahead; ++k) {
        if (i + k < n) add(k, n);
    }
}

// Large layers: every SM gets one block with a run of strips, and every warp of it an equal run of tiles, no longer than a strip, so
// that it touches at most two of them. (Blocks of 32 rows would come in waves, each paying the start and the end again.)
// Grid: x = rows, y = shares of the columns, where the activations of all columns do not fit into shared memory.
constexpr int k_run_blk = 160, k_run_sum = 16 * k_sp_m;  // most tiles of a strip per block; sums of a strip
constexpr std::size_t k_run_keep = sizeof(float) * k_run_sum * k_sp_warps;

// Shared memory: activations, then what each warp has of a strip that ends inside its run. The sums at the end of the runs
// come last and take the place of the activations.
__host__ __device__ constexpr std::size_t run_keep_at(int blks) {
    return blks * 64 * sizeof(uint2) > k_run_keep ? blks * 64 * sizeof(uint2) : k_run_keep;
}

__device__ __forceinline__ void store_run(const float (&sum)[2][8], float* to, int lane) {
    float v[2][2];
    add_octets(sum, v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) to[((i & 2) * 4 + lane_row(lane)) * k_sp_m + lane_token(lane) + (i & 1)] = v[i >> 1][i & 1];
}

template <weights::DenseFormat F, class Out>
__global__ void __launch_bounds__(k_sp_threads, 1)
s8tc_run_sm70_kernel(const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, const int32_t* __restrict__ q8_qs,
                     const float2* __restrict__ q8_ds, float* __restrict__ partial, uint32_t* __restrict__ done, int strips, int nblk,
                     int m, int tok0, Out o) {
    extern __shared__ __align__(8) uint8_t raw_smem[];
    constexpr int k_unit = Out::k_unit, k_mats = Out::k_parts / 2;  // strips that must stay together, matrices
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x), nb = static_cast<int>(gridDim.x);
    const int share = static_cast<int>(blockIdx.y), split = static_cast<int>(gridDim.y);
    const int units = strips / k_unit, first = bx * units / nb * k_unit, count = (bx + 1) * units / nb * k_unit - first;
    const int blk0 = share * nblk / split, blks = (share + 1) * nblk / split - blk0, tiles = count * k_mats * blks;
    uint2* const x = reinterpret_cast<uint2*>(raw_smem);
    float* const ends = reinterpret_cast<float*>(raw_smem);
    float* const keep = reinterpret_cast<float*>(raw_smem + run_keep_at(blks));
    fill(x, q8_qs + static_cast<std::size_t>(blk0) * 8, q8_ds + blk0, blks, nblk, m, k_sp_m, tid, k_sp_threads);
    __syncthreads();

    const int p = lane_p(lane), oct = lane_oct(lane), begin = warp * tiles / k_sp_warps, end = (warp + 1) * tiles / k_sp_warps;
    float sum[2][8] = {};
#pragma unroll 1
    for (int from = begin; from < end;) {
        const int strip = from / blks, blk = from - strip * blks, n = min(blks - blk, end - from);
        const bool second = k_mats == 2 && strip >= count;
        const Reader<F> row(second ? w1 : w0, (first + (second ? strip - count : strip)) * nblk + blk0 + blk, lane);
        add_tiles(row, n, x + blk * 64 + oct * k_sp_m + p, k_sp_m, true, sum);
        from += n;
        if (from < end) {
            store_run(sum, keep + warp * k_run_sum, lane);
#pragma unroll
            for (int i = 0; i < 16; ++i) sum[i >> 3][i & 7] = 0.0f;
        }
    }
    __syncthreads();
    store_run(sum, ends + warp * k_run_sum, lane);
    __syncthreads();

    // Sum of a row of this block, over the warps that had a piece of its strip.
    const auto row_sum = [&](int row, int tok) {
        const int s = row >> 4, at_sum = (row & 15) * k_sp_m + tok, from = s * blks, to = from + blks;
        int k = from * k_sp_warps / tiles;
        float v = 0.0f;
#pragma unroll 1
        for (; k < k_sp_warps && k * tiles / k_sp_warps < to; ++k) {
            const int end = (k + 1) * tiles / k_sp_warps;
            if (end > from) v += (end <= to ? ends : keep)[k * k_run_sum + at_sum];
        }
        return v;
    };
    if constexpr (k_unit == 1) {
        const int rows = strips * 16;
        const auto part = [&](int s, int i) { return partial + (static_cast<std::size_t>(s) * k_sp_m + i % m) * rows + first * 16 + i / m; };
#pragma unroll 1
        for (int i = tid; i < count * 16 * m; i += k_sp_threads) {
            const float v = row_sum(i / m, i % m);
            if (split > 1) __stcg(part(share, i), v);
            else o.store(v, first * 16 + i / m, tok0 + i % m);
        }
        if (split == 1) return;
        __syncthreads();
        uint32_t& last = *reinterpret_cast<uint32_t*>(raw_smem);
        if (tid == 0) last = splitk_arrive_last(done, bx, split);
        __syncthreads();
        if (last == 0u) return;
#pragma unroll 1
        for (int i = tid; i < count * 16 * m; i += k_sp_threads) {
            float v = 0.0f;
#pragma unroll 1
            for (int s = 0; s < split; ++s) v += __ldcg(part(s, i));
            o.store(v, first * 16 + i / m, tok0 + i % m);
        }
    } else {
#pragma unroll 1
        for (int i = warp; i < count / 2 * m; i += k_sp_warps) {
            const int pair = i / m, tok = i - pair * m;
            o.finish([&](int mat) { return row_sum((mat * count + pair * 2) * 16 + lane, tok); }, first / 2 + pair, tok0 + tok, lane);
        }
    }
}

// Output head, Q6_K: every warp takes whole strips. Best token only: it remembers the best row per token.
constexpr weights::DenseFormat k_head_fmt = weights::DenseFormat::q6_k;

struct HeadSmem {
    float best[k_sp_warps][k_sp_m];
    int32_t row[k_sp_warps][k_sp_m];
    // then the activations
};

// Sums of one strip, 16 rows x 8 tokens: v[h][i] as in add_octets(). x: activations with room for `room` tokens.
__device__ __forceinline__ void head_strip(const uint8_t* w, int strip, int nblk, const uint2* x, int room, int lane, float (&v)[2][2]) {
    const int p = lane_p(lane);
    const Reader<k_head_fmt> row(w, strip * nblk, lane);
    float sum[2][8] = {};
    add_tiles(row, nblk, x + lane_oct(lane) * room + (p < room ? p : 0), room, p < room, sum);
    add_octets(sum, v, lane);
}

__global__ void __launch_bounds__(k_sp_threads, 1)
s8tc_q6k_argmax_sm70_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ q8_qs,
                            const float2* __restrict__ q8_ds, int nblk, int rows, int m, int stage_blocks,
                            float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    extern __shared__ __align__(8) uint8_t raw_smem[];
    auto& sm = *reinterpret_cast<HeadSmem*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x), nb = static_cast<int>(gridDim.x);
    const int strips = (rows + 15) >> 4;
    uint2* const x = reinterpret_cast<uint2*>(raw_smem + sizeof(HeadSmem));
    fill(x, q8_qs, q8_ds, nblk, nblk, m, k_sp_m, tid, k_sp_threads);
    __syncthreads();

    float best[2] = {-INFINITY, -INFINITY};
    int32_t best_row[2] = {0x7FFFFFFF, 0x7FFFFFFF};
#pragma unroll 1
    for (int strip = bx * k_sp_warps + warp; strip < strips; strip += nb * k_sp_warps) {
        float v[2][2];
        head_strip(w, strip, nblk, x, k_sp_m, lane, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = strip * 16 + (i & 2) * 4 + lane_row(lane);
            const float r = round_bf16(v[i >> 1][i & 1]);
            if (row < rows && common::topk_better(r, row, best[i & 1], best_row[i & 1])) {
                best[i & 1] = r;
                best_row[i & 1] = row;
            }
        }
    }
    // Lanes that differ in bits 0, 2 and 4 have the same two tokens.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll 1
        for (int o = 16; o > 0; o >>= 2) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best[i], o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_row[i], o);
            if (common::topk_better(ov, oi, best[i], best_row[i])) {
                best[i] = ov;
                best_row[i] = oi;
            }
        }
        if ((lane & 0x15) == 0) {
            sm.best[warp][lane_token(lane) + i] = best[i];
            sm.row[warp][lane_token(lane) + i] = best_row[i];
        }
    }
    __syncthreads();
    if (tid >= m) return;
    float v = sm.best[0][tid];
    int32_t id = sm.row[0][tid];
#pragma unroll 1
    for (int k = 1; k < k_sp_warps; ++k) {
        if (common::topk_better(sm.best[k][tid], sm.row[k][tid], v, id)) {
            v = sm.best[k][tid];
            id = sm.row[k][tid];
        }
    }
    // The next stage expects one entry per block of the shared kernel, which uses more blocks.
#pragma unroll 1
    for (int b = bx; b < stage_blocks; b += nb) {
        const std::size_t at = static_cast<std::size_t>(tid) * stage_blocks + b;
        stage_vals[at] = b == bx ? v : -INFINITY;
        stage_ids[at] = b == bx ? id : 0x7FFFFFFF;
    }
}

// Output head, Q6_K, best top_k rows per token. A block has a run of strips and keeps all their sums, then sorts.
// Shared memory: 32 sort keys per warp, then the activations with room for `room` tokens, then the sums, f32 or bf16
// [token][row of the block].
__host__ __device__ constexpr std::size_t topk_keys_bytes(int warps) { return sizeof(uint64_t) * 32 * warps; }
constexpr std::size_t activation_bytes(int nblk, int room) { return static_cast<std::size_t>(nblk) * 64 * room; }

// D: how the activations' steps are stored. kRound: sums rounded to bf16, as the main head has them.
template <class D, bool kRound>
__global__ void __launch_bounds__(k_sp_threads, 1)
s8tc_q6k_topk_sm70_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ q8_qs, const D* __restrict__ q8_d,
                          int nblk, int rows, int m, int room, int top_k, int stage_blocks, float* __restrict__ stage_vals,
                          int32_t* __restrict__ stage_ids) {
    extern __shared__ __align__(8) uint8_t raw_smem[];
    auto* const keys = reinterpret_cast<uint64_t(*)[32]>(raw_smem);
    using Sum = std::conditional_t<kRound, uint16_t, float>;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int threads = static_cast<int>(blockDim.x), warps = threads >> 5;
    uint2* const x = reinterpret_cast<uint2*>(raw_smem + topk_keys_bytes(warps));
    Sum* const sums = reinterpret_cast<Sum*>(x + nblk * 8 * room);
    const int bx = static_cast<int>(blockIdx.x), nb = static_cast<int>(gridDim.x), strips = (rows + 15) >> 4;
    const int first = bx * strips / nb, count = (bx + 1) * strips / nb - first, own = count * 16;
    fill(x, q8_qs, q8_d, nblk, nblk, m, room, tid, threads);
    __syncthreads();
#pragma unroll 1
    for (int s = warp; s < count; s += warps) {
        float v[2][2];
        head_strip(w, first + s, nblk, x, room, lane, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = lane_token(lane) + (i & 1);
            if (tok >= m) continue;
            Sum& to = sums[tok * own + s * 16 + (i & 2) * 4 + lane_row(lane)];
            if constexpr (kRound) to = f32_to_bf16_bits(v[i >> 1][i & 1]);
            else to = v[i >> 1][i & 1];
        }
    }
#pragma unroll 1
    for (int tok = 0; tok < m; ++tok) {
        const uint64_t none = common::rank_key(-INFINITY, common::k_no_id);
        const std::size_t at = static_cast<std::size_t>(tok) * stage_blocks * top_k;
        uint64_t bound = ~uint64_t{0};
#pragma unroll 1
        for (int done = 0; done < top_k; done += 32) {  // 32 at a time, each time those below the last one
            __syncthreads();
            uint64_t best = none;
#pragma unroll 1
            for (int base = warp * 32; base < own; base += threads) {
                uint64_t key = none;
                const int i = base + lane, row = first * 16 + i;
                if (i < own && row < rows) {
                    float v;
                    if constexpr (kRound) v = __uint_as_float(static_cast<uint32_t>(sums[tok * own + i]) << 16);
                    else v = sums[tok * own + i];
                    if (v == v) key = common::rank_key(v, row);
                    if (key >= bound) key = none;
                }
                key = common::sort_warp(key, lane);
                best = base < threads ? key : common::merge_warp(best, __shfl_xor_sync(0xFFFFFFFFu, key, 31), lane);
            }
            keys[warp][lane] = best;
#pragma unroll 1
            for (int step = k_sp_warps / 2; step > 0; step >>= 1) {
                __syncthreads();
                if (warp < step && warp + step < warps) {
                    best = common::merge_warp(best, keys[warp + step][31 - lane], lane);
                    keys[warp][lane] = best;
                }
            }
            if (warp == 0 && done + lane < top_k) {
                stage_vals[at + bx * top_k + done + lane] = common::key_value(best);
                stage_ids[at + bx * top_k + done + lane] = common::key_id(best);
            }
            __syncthreads();
            bound = keys[0][31];
        }
        // One entry per block of the shared kernel is expected, which uses more blocks: the others are empty.
#pragma unroll 1
        for (int i = nb * top_k + bx * threads + tid; i < stage_blocks * top_k; i += nb * threads) {
            stage_vals[at + i] = -INFINITY;
            stage_ids[at + i] = common::k_no_id;
        }
    }
}

// All sums of the head, with the same bits as in the two kernels above: whoever asks for one token, the best few or all of them
// must see the same order.
__global__ void __launch_bounds__(k_sp_threads, 1)
s8tc_q6k_all_sm70_kernel(const uint8_t* __restrict__ w, const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                         int nblk, int m, int tok0, PlainOut o) {
    extern __shared__ __align__(8) uint8_t raw_smem[];
    uint2* const x = reinterpret_cast<uint2*>(raw_smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int bx = static_cast<int>(blockIdx.x), nb = static_cast<int>(gridDim.x), strips = (o.rows + 15) >> 4;
    fill(x, q8_qs, q8_ds, nblk, nblk, m, k_sp_m, tid, k_sp_threads);
    __syncthreads();
#pragma unroll 1
    for (int strip = bx * k_sp_warps + warp; strip < strips; strip += nb * k_sp_warps) {
        float v[2][2];
        head_strip(w, strip, nblk, x, k_sp_m, lane, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = lane_token(lane) + (i & 1);
            if (tok < m) o.store(v[i >> 1][i & 1], strip * 16 + (i & 2) * 4 + lane_row(lane), tok0 + tok);
        }
    }
}

int device_attribute(cudaDeviceAttr what) {
    int dev = 0, n = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, what, dev));
    return n;
}

int device_sm_count() { return std::max(1, device_attribute(cudaDevAttrMultiProcessorCount)); }

bool takes(const weights::Dense& w, int m) {
    // One token too, though older kernels are a little faster there: a token must get the same bits alone and in a batch.
    return m >= 1 && m <= k_sp_max_m && w.layout == weights::DenseLayout::s8tc_16x32 &&
           with_format(w.format, [](auto) { return true; }) &&
           w.row_map == nullptr && (w.cols & 31) == 0 && is_sm70_device();
}

int token_groups(int m) { return (m + k_sp_m - 1) / k_sp_m; }

template <class Out>
bool launch(const weights::Dense& w, const void* w1, int m, const int32_t* qs, const float2* ds, float* partial, uint32_t* done,
            int blocks, int split, const Out& o, cudaStream_t stream) {
    const int groups = token_groups(m);
    if (Out::k_split && split > 1) {
        // Fewer shares where the partial sums have no room, reckoned for the most tokens: the choice must not depend on m.
        const std::size_t share = static_cast<std::size_t>(blocks) * k_sp_max_m * 32 * (Out::k_parts / 2);
        const int wanted = split;
        while (split > 1 && (share * split > k_q8_partial_floats || wanted % split != 0)) --split;
        if (split > 1 && (partial == nullptr || done == nullptr || blocks * token_groups(k_sp_max_m) > k_q8_done_max_tiles)) return false;
    }
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(split), static_cast<unsigned>(groups));
    return with_format(w.format, [&](auto f) {
        auto* const kernel = s8tc_step_sm70_kernel<decltype(f)::value, Out>;
        set_dynamic_smem_once(kernel, sizeof(SmallSmem));
        kernel<<<grid, k_sp_threads, sizeof(SmallSmem), stream>>>(static_cast<const uint8_t*>(w.data), static_cast<const uint8_t*>(w1),
                                                                  qs, ds, partial, done, (w.rows + 15) >> 4, w.cols >> 5, m, o);
        CUDA_CHECK(cudaGetLastError());
        return true;
    });
}

// Large layers only, and by shape, never by the number of tokens: which kernel runs decides the last bits.
template <class Out>
bool launch_run(const weights::Dense& w, const void* w1, int m, const int32_t* qs, const float2* ds, float* partial, uint32_t* done,
                int sms, const Out& o, cudaStream_t stream) {
    const int strips = (w.rows + 15) >> 4, nblk = w.cols >> 5, split = (nblk + k_run_blk - 1) / k_run_blk;
    const int units = strips / Out::k_unit, blocks = sms / split, blks = (nblk + split - 1) / split;
    if (blocks < 1 || units <= 2 * blocks || (units + blocks - 1) / blocks * Out::k_parts / 2 * Out::k_unit > k_sp_warps) return false;
    if (units / blocks * (nblk / split) < k_sp_warps) return false;
    if (split > 1 && (Out::k_unit > 1 || partial == nullptr || done == nullptr || blocks > k_q8_done_max_tiles ||
                      static_cast<std::size_t>(split) * k_sp_m * strips * 16 > k_q8_partial_floats)) return false;
    return with_format(w.format, [&](auto f) {
        auto* const kernel = s8tc_run_sm70_kernel<decltype(f)::value, Out>;
        const std::size_t smem = run_keep_at(blks) + k_run_keep;
        set_dynamic_smem_once(kernel, run_keep_at(k_run_blk) + k_run_keep);
        for (int t = 0; t < m; t += k_sp_m) {
            const std::size_t x = static_cast<std::size_t>(t) * nblk;
            kernel<<<dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(split)), k_sp_threads, smem, stream>>>(
                static_cast<const uint8_t*>(w.data), static_cast<const uint8_t*>(w1), qs + x * 8, ds + x, partial, done, strips, nblk,
                std::min(k_sp_m, m - t), t, o);
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    });
}

// As many shares as fill the card once, each a whole number of tiles per warp where that is possible.
int shares(int blocks, int nblk, int sub, int sms) {
    int s = std::max(1, sms / blocks);
    s = std::min(s, std::max(1, nblk / sub));
    while (s > 1 && nblk % (s * sub) != 0) --s;
    return s;
}

}  // namespace

bool is_sm70_device() {
    static std::atomic<uint32_t> probed{0};
    static std::atomic<uint32_t> volta{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 32) return false;
    const uint32_t bit = 1u << static_cast<unsigned>(dev);
    if ((probed.load(std::memory_order_acquire) & bit) == 0u) {
        int cc_major = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        if (cc_major < 8) volta.fetch_or(bit, std::memory_order_relaxed);
        probed.fetch_or(bit, std::memory_order_release);
    }
    return (volta.load(std::memory_order_relaxed) & bit) != 0u;
}

bool s8tc_sm70_takes(const weights::Dense& w, int m) { return takes(w, m); }

bool s8tc_sm70_gemv(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds, void* out_bf16, float* out_f32,
                    DenseEpilogue epi, int sms, float* split_partial, uint32_t* split_done, Stream stream) {
    if (w.format == weights::DenseFormat::q6_k && w.layout == weights::DenseLayout::s8tc_16x32 && w.row_map == nullptr && m >= 1 &&
        epi.kind == DenseEpilogueKind::none && s8tc_sm70_takes_head(w.cols) && (w.rows >> 4) >= k_sp_warps * device_sm_count()) {
        const int blocks = device_sm_count();
        const PlainOut o{out_f32 != nullptr ? static_cast<void*>(out_f32) : out_bf16, w.rows, out_f32 != nullptr, epi};
        const int nblk = w.cols >> 5;
        auto* const kernel = s8tc_q6k_all_sm70_kernel;
        const std::size_t smem = activation_bytes(nblk, k_sp_m);
        set_dynamic_smem_once(kernel, activation_bytes(k_run_blk, k_sp_m));
        for (int t = 0; t < m; t += k_sp_m) {
            const std::size_t x = static_cast<std::size_t>(t) * nblk;
            kernel<<<blocks, k_sp_threads, smem, stream>>>(static_cast<const uint8_t*>(w.data), q8_qs + x * 8,
                                                                       q8_ds + x, nblk, std::min(k_sp_m, m - t), t, o);
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }
    if (!takes(w, m)) return false;
    const PlainOut o{out_f32 != nullptr ? static_cast<void*>(out_f32) : out_bf16, w.rows, out_f32 != nullptr, epi};
    if (launch_run(w, nullptr, m, q8_qs, q8_ds, split_partial, split_done, sms, o, stream)) return true;
    const int blocks = (w.rows + 31) >> 5, nblk = w.cols >> 5;
    // By shape, never by the number of tokens. Up to 256 tiles as before: such layers keep their bits.
    if (const int split = nblk > 256 ? shares(blocks, nblk, k_sp_warps / PlainOut::k_parts, sms) : 1;
        split > 1 && split_partial != nullptr && split_done != nullptr &&
        launch(w, nullptr, m, q8_qs, q8_ds, split_partial, split_done, blocks, split, PlainSplitOut{o}, stream)) {
        return true;
    }
    return launch(w, nullptr, m, q8_qs, q8_ds, nullptr, nullptr, blocks, 1, o, stream);
}

bool s8tc_sm70_silu(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds, float* split_partial,
                    uint32_t* split_done, uint16_t* silu_bf16_out, float* tail_out, int32_t* q8_qs_out, float2* q8_ds_out,
                    const SiluQ8Spec& spec, int sms, Stream stream) {
    if (!takes(w, m)) return false;
    const SiluOut o{silu_bf16_out, tail_out, q8_qs_out, q8_ds_out, spec.silu_rows, spec.tail_rows, spec.pre_scale, spec.tail_scale};
    const int blocks = (w.rows + 31) >> 5;
    return launch(w, nullptr, m, q8_qs, q8_ds, split_partial, split_done, blocks, shares(blocks, w.cols >> 5, 16, sms), o, stream);
}

bool s8tc_sm70_gated_mix(const weights::Dense& w, int m, const int32_t* q8_qs, const float2* q8_ds, const __nv_bfloat16* xn,
                         uint16_t* out_bf16, int32_t* q8_qs_out, float2* q8_ds_out, const GatedMixSpec& spec, Stream stream) {
    if (!takes(w, m) || spec.groups != 4) return false;
    const MixOut o{xn, out_bf16, static_cast<uint16_t*>(spec.tap_out), spec.tap_row_elems, spec.tap_col_offset, q8_qs_out,
                   q8_ds_out, spec.group_dim};
    return launch(w, nullptr, m, q8_qs, q8_ds, nullptr, nullptr, spec.group_dim >> 5, 1, o, stream);
}

bool s8tc_sm70_swiglu(const weights::Dense& w_gate, const weights::Dense& w_up, int m, const int32_t* q8_qs,
                      const float2* q8_ds, float* split_partial, uint32_t* split_done, uint16_t* out_bf16, int32_t* q8_qs_out,
                      float2* q8_ds_out, int sms, Stream stream) {
    if (!takes(w_gate, m) || !takes(w_up, m) || w_gate.format != w_up.format) return false;
    const SwigluOut o{out_bf16, q8_qs_out, q8_ds_out, w_gate.rows};
    if (launch_run(w_gate, w_up.data, m, q8_qs, q8_ds, nullptr, nullptr, sms, o, stream)) return true;
    const int blocks = (w_gate.rows + 31) >> 5;
    return launch(w_gate, w_up.data, m, q8_qs, q8_ds, split_partial, split_done, blocks, shares(blocks, w_gate.cols >> 5, 8, sms), o,
                  stream);
}

bool s8tc_sm70_takes_head(int cols) {
    return (cols & 31) == 0 && (cols >> 5) <= k_run_blk && is_sm70_device();
}

bool s8tc_sm70_q6k_argmax(const uint8_t* w_tiles, int cols, int rows, int m, int stage_blocks, const int32_t* q8_qs,
                          const float2* q8_ds, float* stage_vals, int32_t* stage_ids, Stream stream) {
    if (!s8tc_sm70_takes_head(cols) || m < 1) return false;
    const int nblk = cols >> 5, sms = device_sm_count();
    auto* const kernel = s8tc_q6k_argmax_sm70_kernel;
    const std::size_t smem = sizeof(HeadSmem) + activation_bytes(nblk, k_sp_m);
    set_dynamic_smem_once(kernel, sizeof(HeadSmem) + activation_bytes(k_run_blk, k_sp_m));
    for (int t = 0; t < m; t += k_sp_m) {  // one launch fills the card
        const std::size_t x = static_cast<std::size_t>(t) * nblk, out = static_cast<std::size_t>(t) * stage_blocks;
        kernel<<<std::min(sms, stage_blocks), k_sp_threads, smem, stream>>>(
            w_tiles, q8_qs + x * 8, q8_ds + x, nblk, rows, std::min(k_sp_m, m - t),
            stage_blocks, stage_vals + out, stage_ids + out);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

namespace {

template <bool kRound, class D>
bool launch_topk(const uint8_t* w_tiles, int cols, int rows, int m, int top_k, int stage_blocks, const int32_t* q8_qs, const D* q8_d,
                 float* stage_vals, int32_t* stage_ids, Stream stream) {
    if (!s8tc_sm70_takes_head(cols) || m < 1 || rows < 1 || top_k < 1 || top_k > 64) return false;
    const int nblk = cols >> 5, strips = (rows + 15) >> 4, blocks = std::min({device_sm_count(), stage_blocks, strips});
    const int most = (strips + blocks - 1) / blocks;  // strips of a block
    // As many warps as finish together: 57 strips are 2 rounds of 29.
    const int rounds = (most + k_sp_warps - 1) / k_sp_warps, warps = (most + rounds - 1) / rounds;
    const auto bytes = [&](int tokens) { return topk_keys_bytes(warps) + activation_bytes(nblk, tokens) + static_cast<std::size_t>(tokens) * most * 16 * (kRound ? 2 : 4); };
    const auto limit = static_cast<std::size_t>(device_attribute(cudaDevAttrMaxSharedMemoryPerBlockOptin));
    int group = k_sp_m;
    while (group > 1 && bytes(group) > limit) group >>= 1;
    if (bytes(group) > limit) return false;
    auto* const kernel = s8tc_q6k_topk_sm70_kernel<D, kRound>;
    set_dynamic_smem_once(kernel, limit);
    for (int t = 0; t < m; t += group) {
        const std::size_t x = static_cast<std::size_t>(t) * nblk, out = static_cast<std::size_t>(t) * stage_blocks * top_k;
        const int tokens = std::min(group, m - t);
        kernel<<<blocks, warps * 32, bytes(tokens), stream>>>(w_tiles, q8_qs + x * 8, q8_d + x,
                                                              nblk, rows, tokens, tokens, top_k, stage_blocks, stage_vals + out,
                                                              stage_ids + out);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

}  // namespace

bool s8tc_sm70_q6k_topk(const uint8_t* w_tiles, int cols, int rows, int m, int top_k, int stage_blocks, const int32_t* q8_qs,
                        const float* q8_d, float* stage_vals, int32_t* stage_ids, Stream stream) {
    return launch_topk<false>(w_tiles, cols, rows, m, top_k, stage_blocks, q8_qs, q8_d, stage_vals, stage_ids, stream);
}

bool s8tc_sm70_q6k_topk_bf16(const uint8_t* w_tiles, int cols, int rows, int m, int top_k, int stage_blocks, const int32_t* q8_qs,
                             const float2* q8_ds, float* stage_vals, int32_t* stage_ids, Stream stream) {
    return launch_topk<true>(w_tiles, cols, rows, m, top_k, stage_blocks, q8_qs, q8_ds, stage_vals, stage_ids, stream);
}

}  // namespace seppia::kernels::dense::detail
