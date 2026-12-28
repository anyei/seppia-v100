#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/sm70_gemm.cuh"
#include "kernels/gdn/gdn_device.cuh"
#include "kernels/gdn/prefill_sm70.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

// Gated delta net prefill on the V100's f16 tensor cores (mma m8n8k4), 32 tokens per step.
// Design: docs/v100/TECHNICAL.md.
// Per head and chunk: X = K S, D = T' (V - e X), out = e Q S + PT' D's input, S = decay S + K^T (dec D).
namespace seppia::kernels::gdn {
namespace {

using sm70gemm::mma_m8n8k4;

constexpr int k_dim = 128;   // keys and values per head
constexpr int k_tok = 32;    // tokens per chunk
constexpr int k_cols = 64;   // value columns per block
constexpr int k_k_exp = 6, k_q_exp = 9;  // k and q are stored times 2^6 and 2^9 / sqrt(128)

// Four k values of an mma operand are in the order 0, 2, 1, 3: a lane holds results of rows r and r + 2, which then pack into
// one word.
__host__ __device__ constexpr int swap4(int i) { return (i & ~3) | ((i & 1) << 1) | ((i >> 1) & 1); }

// k and q as mma operands: [half of the tile * 16 + tile of 8 keys][token], four keys in swap4 order.
struct alignas(16) KeyChunk {  // per key head
    uint2 k[32][k_tok], q[32][k_tok];
};
struct alignas(16) GateChunk {  // per value head
    uint2 t[8][k_tok], pt[8][k_tok];  // T' and P T' as mma operands: [token group][row]
    float e[k_tok], dec[k_tok];
    float decay, t_inv, pt_inv, pad;  // t_inv, pt_inv undo the powers of two in t and pt
};
static_assert(sizeof(KeyChunk) == 16384 && sizeof(GateChunk) == 4368);

struct alignas(16) Stage {
    KeyChunk key;
    // k^T: [tile][token group][key]. The octets of a warp read four tiles at once; the banks repeat every 128 bytes, so the
    // ninth group makes tiles start at odd and even multiples of 64.
    uint2 kt[16][9][8];
    GateChunk gate;
    float v[3 + k_tok][k_cols];  // before the convolution, from three tokens earlier
};
struct alignas(16) ScanSmem {
    Stage stage[2];
    uint2 b[8][2][2][8][8];  // per warp, two f16 operands: [which][high, low][group][column]
};
static_assert(sizeof(ScanSmem) <= 96 * 1024);

__device__ __forceinline__ float pow2(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }
// The exponent that brings amax just below 2^15.
__device__ __forceinline__ int f16_exp(float amax) {
    if (!(amax > 1e-30f)) return 0;
    const int e = static_cast<int>((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, 14 - e));
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
    return v;
}
__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.0f + expf(-x)); }
__device__ __forceinline__ uint32_t f16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void split_f16x2(float a, float b, uint32_t& hi, uint32_t& lo) {
    hi = f16x2(a, b);
    const float2 r = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    lo = f16x2(a - r.x, b - r.y);
}

// Where a lane's operands and results are, see mma_m8n8k4.
struct Lane {
    int oct, p, b0, b4, row0, col0;
    __device__ __forceinline__ explicit Lane(int lane)
        : oct((lane >> 2) & 3), p((lane & 3) + ((lane >> 4) << 2)), b0(lane & 1), b4(lane >> 4),
          row0((lane & 1) + ((lane >> 4) << 2)), col0(lane & 2) {}
};
__device__ __forceinline__ void zero(float (&x)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = 0.0f;
}

struct ScanArgs {
    const KeyChunk* key = nullptr;
    const GateChunk* gate = nullptr;
    const __nv_bfloat16* v = nullptr;
    int v_stride = 0;
    const float* conv_w = nullptr;         // of the v channels
    const float* conv_state_in = nullptr;  // of the v channels, qkv_dim per row
    const float* state_in = nullptr;
    float* state_out = nullptr;
    __nv_bfloat16* out = nullptr;
    int qkv_dim = 0, k_heads = 0, v_heads = 0, v_per_k = 0, tokens = 0, chunks = 0;
};

struct PrepSmem {
    float ss[2][k_tok][4];
    float raw[2][k_tok][k_tok];  // k k^T and q k^T
    struct Head {
        float l[k_tok][k_tok], pm[k_tok][k_tok], t[k_tok][k_tok];
        float mx[4];
        GateChunk out;
    };
    union {
        KeyChunk key;
        Head head[2];
    };
};
static_assert(sizeof(PrepSmem) <= 48 * 1024);  // two blocks per SM

template <bool Tiled>
__global__ void __launch_bounds__(256, 2)
gdn_prepare_sm70_kernel(const __nv_bfloat16* __restrict__ qkv, int qkv_stride, const float* __restrict__ conv_w,
                        const float* __restrict__ conv_state_in, const __nv_bfloat16* __restrict__ a_ptr,
                        const __nv_bfloat16* __restrict__ b_ptr, int ba_stride, const float* __restrict__ a_log,
                        const float* __restrict__ dt_bias, bool a_is_neg_exp, KeyChunk* __restrict__ key,
                        GateChunk* __restrict__ gate, int k_heads, int v_heads, int v_per_k, int tokens, int chunks,
                        float eps) {
    extern __shared__ __align__(16) uint8_t raw_smem[];
    auto& sm = *reinterpret_cast<PrepSmem*>(raw_smem);
    const int hk = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
    const int start = c * k_tok, valid = min(tokens - start, k_tok);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const Lane at(lane);

    // q and k of this head: convolution, silu, unit length, f16.
    {
        const int is_k = tid >> 7, d = tid & 127;
        const int key_dim = k_heads * k_dim, qkv_dim = 2 * key_dim + v_heads * k_dim;
        const int ch = (is_k ? key_dim : 0) + hk * k_dim + d;
        const float4 w = detail::load_conv_w4(conv_w, ch);
        float hist[3], vals[k_tok];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int t = start - 3 + j;
            hist[j] = t >= 0 ? __bfloat162float(qkv[static_cast<std::size_t>(t) * qkv_stride + ch])
                             : (conv_state_in ? conv_state_in[static_cast<std::size_t>(t + 3) * qkv_dim + ch] : 0.0f);
        }
#pragma unroll
        for (int r = 0; r < k_tok; ++r) {
            const float x = r < valid ? __bfloat162float(qkv[static_cast<std::size_t>(start + r) * qkv_stride + ch]) : 0.0f;
            vals[r] = r < valid ? silu(fmaf(w.w, x, fmaf(w.z, hist[2], fmaf(w.y, hist[1], w.x * hist[0])))) : 0.0f;
            hist[0] = hist[1];
            hist[1] = hist[2];
            hist[2] = x;
            const float ss = warp_reduce_sum(vals[r] * vals[r]);
            if (lane == 0) sm.ss[is_k][r][warp & 3] = ss;
        }
        __syncthreads();
        const float extra = is_k ? pow2(k_k_exp) : rsqrtf(static_cast<float>(k_dim)) * pow2(k_q_exp);
        auto* const to = reinterpret_cast<uint16_t*>((is_k ? sm.key.k : sm.key.q)[((d >> 2) & 1) * 16 + (d >> 3)]) + swap4(d & 3);
#pragma unroll
        for (int r = 0; r < k_tok; ++r) {
            const float ss = sm.ss[is_k][r][0] + sm.ss[is_k][r][1] + sm.ss[is_k][r][2] + sm.ss[is_k][r][3];
            to[r * 4] = __half_as_ushort(__float2half_rn(r < valid ? vals[r] * (rsqrtf(ss + eps) * extra) : 0.0f));
        }
    }
    __syncthreads();
    {
        auto* const to = reinterpret_cast<uint4*>(key + static_cast<std::size_t>(hk) * chunks + c);
        const auto* const from = reinterpret_cast<const uint4*>(&sm.key);
#pragma unroll
        for (int i = 0; i < 4; ++i) to[i * 256 + tid] = from[i * 256 + tid];
        // k k^T (warps 0-3) and q k^T (4-7), eight columns per warp, eight rows per octet.
        const int m = warp >> 2, cp = (warp & 3) * 8;
        float sum[8];
        zero(sum);
        const uint2* const a = (m ? sm.key.q[0] : sm.key.k[0]) + at.oct * 8 + at.p;
#pragma unroll
        for (int kg = 0; kg < 32; ++kg) mma_m8n8k4(sum, a[kg * k_tok], sm.key.k[kg][cp + at.p]);
        const float un = m ? pow2(-(k_k_exp + k_q_exp)) : pow2(-2 * k_k_exp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm.raw[m][at.oct * 8 + at.row0 + (i & 2)][cp + at.col0 + (i & 1) + (i & 4)] = sum[i] * un;
        }
    }
    __syncthreads();

    // Two value heads at a time, four warps each. Lane = token or column.
    const int hp = warp >> 2, sw = warp & 3;
#pragma unroll 1
    for (int pk = 0; pk < v_per_k; pk += 2) {
        const bool on = pk + hp < v_per_k;
        const int h = Tiled ? (pk + hp) * k_heads + hk : hk * v_per_k + pk + hp;
        auto& hd = sm.head[hp];
        float g = 0.0f, beta = 0.0f;
        if (on && lane < valid) {
            const std::size_t i = static_cast<std::size_t>(start + lane) * ba_stride + h;
            g = (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) * softplus_f32(__bfloat162float(a_ptr[i]) + dt_bias[h]);
            beta = sigmoid_f32(__bfloat162float(b_ptr[i]));
        }
        float cg = g;
#pragma unroll
        for (int off = 1; off < k_tok; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
            if (lane >= off) cg += prev;
        }
        const float g_end = __shfl_sync(0xFFFFFFFFu, cg, valid - 1);
        // l[t][i] = beta_t exp(cg_t - cg_i) (k k^T)[t][i] for i < t; pm likewise with q k^T, i <= t, no beta
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = j * 4 + sw;
            const float cg_t = __shfl_sync(0xFFFFFFFFu, cg, t), bt = __shfl_sync(0xFFFFFFFFu, beta, t);
            const float f = lane <= t ? expf(cg_t - cg) : 0.0f;
            hd.l[t][lane] = lane < t ? f * bt * sm.raw[0][t][lane] : 0.0f;
            hd.pm[t][lane] = f * sm.raw[1][t][lane];
        }
        if (sw == 0) {
            hd.out.e[lane] = expf(cg);
            hd.out.dec[lane] = lane < valid ? expf(g_end - cg) : 0.0f;
        }
        __syncthreads();
        // T' = (1 + l)^-1 diag(beta), one column per lane.
        float tv[k_tok];
        if (sw == 0) {
#pragma unroll
            for (int t = 0; t < k_tok; ++t) {
                float x = lane == t ? beta : 0.0f;
#pragma unroll
                for (int i = 0; i < t; ++i) x = fmaf(-hd.l[t][i], tv[i], x);
                tv[t] = x;
                hd.t[t][lane] = x;
            }
        }
        __syncthreads();
        if (sw != 0) {
#pragma unroll
            for (int t = 0; t < k_tok; ++t) tv[t] = hd.t[t][lane];
        }
        // P T', eight rows per warp.
        float pt[8], mt = 0.0f, mp = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = j * 4 + sw;
            float x = 0.0f;
#pragma unroll
            for (int i = 0; i < k_tok; ++i) {
                if (i <= t) x = fmaf(hd.pm[t][i], tv[i], x);
            }
            pt[j] = x;
            mp = fmaxf(mp, fabsf(x));
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) mt = fmaxf(mt, fmaxf(fmaxf(fabsf(tv[t * 4]), fabsf(tv[t * 4 + 1])), fmaxf(fabsf(tv[t * 4 + 2]), fabsf(tv[t * 4 + 3]))));
        mt = warp_max(mt);
        mp = warp_max(mp);
        if (lane == 0) hd.mx[sw] = mp;
        __syncthreads();
        mp = fmaxf(fmaxf(hd.mx[0], hd.mx[1]), fmaxf(hd.mx[2], hd.mx[3]));
        const int et = f16_exp(mt), ep = f16_exp(mp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int t = j * 4 + sw;
            const float x = sw == 0 ? tv[j * 4] : sw == 1 ? tv[j * 4 + 1] : sw == 2 ? tv[j * 4 + 2] : tv[j * 4 + 3];
            reinterpret_cast<uint16_t*>(&hd.out.t[lane >> 2][t])[swap4(lane & 3)] = __half_as_ushort(__float2half_rn(x * pow2(et)));
            reinterpret_cast<uint16_t*>(&hd.out.pt[lane >> 2][t])[swap4(lane & 3)] = __half_as_ushort(__float2half_rn(pt[j] * pow2(ep)));
        }
        if (tid % 128 == 0) {
            hd.out.decay = expf(g_end);
            hd.out.t_inv = pow2(-et);
            hd.out.pt_inv = pow2(-ep);
            hd.out.pad = 0.0f;
        }
        __syncthreads();
        if (on) {
            auto* const to = reinterpret_cast<uint4*>(&gate[static_cast<std::size_t>(h) * chunks + c]);
            const auto* const from = reinterpret_cast<const uint4*>(&hd.out);
            for (int i = tid & 127; i < static_cast<int>(sizeof(GateChunk) / 16); i += 128) to[i] = from[i];
        }
        __syncthreads();
    }
}

template <bool Tiled>
__global__ void __launch_bounds__(256, 1) gdn_scan_sm70_kernel(const ScanArgs g) {
    extern __shared__ __align__(16) uint8_t raw_smem[];
    auto& sm = *reinterpret_cast<ScanSmem*>(raw_smem);
    const int h = static_cast<int>(blockIdx.x), j0 = static_cast<int>(blockIdx.y) * k_cols;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const Lane at(lane);
    const KeyChunk* const key = g.key + static_cast<std::size_t>(detail::key_head_of<Tiled>(h, g.k_heads, g.v_per_k)) * g.chunks;
    const GateChunk* const gate = g.gate + static_cast<std::size_t>(h) * g.chunks;

    // --- Copying a chunk. Each thread: four tokens x four keys of k and q, 16 bytes of the gates, 8 values of v (some 16).
    const int kg = tid >> 3, tg4 = tid & 7;
    const __nv_bfloat16* const v_head = g.v + static_cast<std::size_t>(h) * k_dim + j0;
    struct {
        uint4 k[2], q[2], gate, small;
        uint2 v[4];
    } next;
    const auto load_v = [&](int i, int t) {  // piece i of the 8 in a row of 64 columns
        const auto* const x = reinterpret_cast<const uint2*>(v_head + static_cast<std::size_t>(min(t, g.tokens - 1)) * g.v_stride) + i * 2;
        return make_uint4(__ldg(x).x, __ldg(x).y, __ldg(x + 1).x, __ldg(x + 1).y);
    };
    const auto fetch = [&](int c) {
        const auto* const k4 = reinterpret_cast<const uint4*>(key[c].k[kg] + tg4 * 4);
        const auto* const q4 = reinterpret_cast<const uint4*>(key[c].q[kg] + tg4 * 4);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            next.k[i] = __ldg(k4 + i);
            next.q[i] = __ldg(q4 + i);
        }
        next.gate = __ldg(reinterpret_cast<const uint4*>(gate + c) + tid);
        if (tid < 17) next.small = __ldg(reinterpret_cast<const uint4*>(gate[c].e) + tid);
        const uint4 v = load_v(tid & 7, c * k_tok + (tid >> 3));
        next.v[0] = make_uint2(v.x, v.y);
        next.v[1] = make_uint2(v.z, v.w);
        if (tid < 24 && c > 0) {
            const uint4 u = load_v(tid & 7, c * k_tok - 3 + (tid >> 3));
            next.v[2] = make_uint2(u.x, u.y);
            next.v[3] = make_uint2(u.z, u.w);
        }
    };
    const auto store = [&](int c) {
        Stage& s = sm.stage[c & 1];
        auto* const k4 = reinterpret_cast<uint4*>(s.key.k[kg] + tg4 * 4);
        auto* const q4 = reinterpret_cast<uint4*>(s.key.q[kg] + tg4 * 4);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            k4[i] = next.k[i];
            q4[i] = next.q[i];
        }
        // k^T: tokens 0, 2, 1, 3 of keys 0, 1 and of 2, 3 (words hold keys 0, 2 and 1, 3).
        const uint4 a = next.k[0], b = next.k[1];  // tokens 0, 1 and 2, 3
        auto* const kt = reinterpret_cast<uint4*>(&s.kt[kg & 15][tg4][(kg >> 4) * 4]);
        kt[0] = make_uint4(__byte_perm(a.x, b.x, 0x5410u), __byte_perm(a.z, b.z, 0x5410u), __byte_perm(a.y, b.y, 0x5410u),
                           __byte_perm(a.w, b.w, 0x5410u));
        kt[1] = make_uint4(__byte_perm(a.x, b.x, 0x7632u), __byte_perm(a.z, b.z, 0x7632u), __byte_perm(a.y, b.y, 0x7632u),
                           __byte_perm(a.w, b.w, 0x7632u));
        reinterpret_cast<uint4*>(&s.gate)[tid] = next.gate;
        if (tid < 17) reinterpret_cast<uint4*>(s.gate.e)[tid] = next.small;
        const auto put_v = [&](int row, uint2 x, uint2 y) {
            auto* const to = reinterpret_cast<float4*>(s.v[row] + (tid & 7) * 8);
            to[0] = make_float4(__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xFFFF0000u), __uint_as_float(x.y << 16),
                                __uint_as_float(x.y & 0xFFFF0000u));
            to[1] = make_float4(__uint_as_float(y.x << 16), __uint_as_float(y.x & 0xFFFF0000u), __uint_as_float(y.y << 16),
                                __uint_as_float(y.y & 0xFFFF0000u));
        };
        put_v(3 + (tid >> 3), next.v[0], next.v[1]);
        if (tid < 24) {
            if (c > 0) {
                put_v(tid >> 3, next.v[2], next.v[3]);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int col = (tid & 7) * 8 + i;
                    s.v[tid >> 3][col] =
                        g.conv_state_in ? g.conv_state_in[static_cast<std::size_t>(tid >> 3) * g.qkv_dim + h * k_dim + j0 + col] : 0.0f;
                }
            }
        }
    };
    float4 cw[4];  // convolution weights of this lane's columns
#pragma unroll
    for (int i = 0; i < 4; ++i) cw[i] = detail::load_conv_w4(g.conv_w, h * k_dim + j0 + warp * 8 + at.col0 + (i & 1) + (i & 2) * 2);

    // --- State: st[j][i] = S[key][value], key in tile oct + 4j.
    const std::size_t s_at = static_cast<std::size_t>(h) * k_dim * k_dim;
    const auto state_at = [&](int j, int i) {
        const int val = j0 + warp * 8 + at.col0 + (i & 1) + (i & 4), ky = (at.oct + j * 4) * 8 + at.row0 + (i & 2);
        return s_at + static_cast<std::size_t>(val) * k_dim + ky;
    };
    float st[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) st[j][i] = g.state_in ? g.state_in[state_at(j, i)] : 0.0f;
    }

    // --- Operands: a lane writes words (row0, row0 + 2) of four columns, and reads the four k values of column p.
    auto& bs = sm.b[warp];
    const auto put = [&](int which, int part, int group, int i, uint32_t word) {
        reinterpret_cast<uint32_t*>(&bs[which][part][group][at.col0 + (i & 1) + (i & 4)])[at.b0] = word;
    };
    constexpr int k_pair[4] = {0, 1, 4, 5};  // results i and i + 2 share a column

    fetch(0);
    store(0);
    if (g.chunks > 1) fetch(1);
#pragma unroll 1
    for (int c = 0; c < g.chunks; ++c) {
        __syncthreads();
        if (c + 1 < g.chunks) {
            store(c + 1);  // the other buffer was last read before the barrier
            if (c + 2 < g.chunks) fetch(c + 2);
        }
        const Stage& s = sm.stage[c & 1];

        // K S and Q S.
        float ms = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) ms = fmaxf(ms, fabsf(st[i >> 3][i & 7]));
        const int es = f16_exp(warp_max(ms));
        float x[8], q[8];
        zero(x);
        zero(q);
        const int row = at.oct * 8 + at.p;  // octet o computes tokens 8o..8o+7
#pragma unroll
        for (int jj = 0; jj < 4; jj += 2) {
#pragma unroll
            for (int j = jj; j < jj + 2; ++j) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int i = k_pair[m];
                    uint32_t hi, lo;
                    split_f16x2(st[j][i] * pow2(es), st[j][i + 2] * pow2(es), hi, lo);
                    put(j & 1, 0, at.b4 * 4 + at.oct, i, hi);
                    put(j & 1, 1, at.b4 * 4 + at.oct, i, lo);
                }
            }
            __syncwarp();
#pragma unroll
            for (int j = jj; j < jj + 2; ++j) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {  // half and octet that wrote it
                    const uint2 hi = bs[j & 1][0][n][at.p], lo = bs[j & 1][1][n][at.p];
                    const int kn = (n >> 2) * 16 + j * 4 + (n & 3);
                    const uint2 ak = s.key.k[kn][row], aq = s.key.q[kn][row];
                    mma_m8n8k4(x, ak, lo);
                    mma_m8n8k4(x, ak, hi);
                    mma_m8n8k4(q, aq, lo);
                    mma_m8n8k4(q, aq, hi);
                }
            }
            __syncwarp();
        }

        // V: convolution over four tokens, silu. Y = V - e X.
        const int t0 = at.oct * 8 + at.row0;
        const float e[2] = {s.gate.e[t0], s.gate.e[t0 + 2]};
        const float dx = pow2(-(k_k_exp + es)), dq = pow2(-(k_q_exp + es));
        float y[8], my = 0.0f;
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            float2 v[6];
#pragma unroll
            for (int i = 0; i < 6; ++i) v[i] = *reinterpret_cast<const float2*>(&s.v[t0 + i][warp * 8 + at.col0 + n * 4]);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const float4 a = cw[n * 2], b = cw[n * 2 + 1];
                const float2 *const w = v + m * 2;
                const float f = -e[m] * dx;
                float v0 = silu(fmaf(a.w, w[3].x, fmaf(a.z, w[2].x, fmaf(a.y, w[1].x, a.x * w[0].x))));
                float v1 = silu(fmaf(b.w, w[3].y, fmaf(b.z, w[2].y, fmaf(b.y, w[1].y, b.x * w[0].y))));
                if (c * k_tok + t0 + m * 2 >= g.tokens) v0 = v1 = 0.0f;
                const int i = n * 4 + m * 2;
                y[i] = fmaf(f, x[i], v0);
                y[i + 1] = fmaf(f, x[i + 1], v1);
                my = fmaxf(my, fmaxf(fabsf(y[i]), fabsf(y[i + 1])));
            }
        }
        const int ey = f16_exp(warp_max(my));
        const int tg = at.oct * 2 + at.b4;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int i = k_pair[m];
            put(0, 0, tg, i, f16x2(y[i] * pow2(ey), y[i + 2] * pow2(ey)));
        }
        __syncwarp();
        float d[8], o[8], md = 0.0f;
        zero(d);
        zero(o);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const uint2 b = bs[0][0][n][at.p];
            mma_m8n8k4(d, s.gate.t[n][row], b);
            mma_m8n8k4(o, s.gate.pt[n][row], b);
        }
        const float iy = pow2(-ey), dd = iy * s.gate.t_inv, dp = iy * s.gate.pt_inv;
        __nv_bfloat16* const out = g.out + (static_cast<std::size_t>(c * k_tok + t0) * g.v_heads + h) * k_dim + j0 + warp * 8 + at.col0;
        const std::size_t two_rows = static_cast<std::size_t>(2 * g.v_heads) * k_dim;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float f = e[r] * dq;
            if (c * k_tok + t0 + r * 2 < g.tokens) {
#pragma unroll
                for (int i = r * 2; i < 8; i += 4) {
                    detail::store_out_pair(out + r * two_rows + (i & 4), fmaf(f, q[i], o[i] * dp), fmaf(f, q[i + 1], o[i + 1] * dp));
                }
            }
        }

        // S = decay S + K^T (dec D).
        const float dec[2] = {s.gate.dec[t0] * dd, s.gate.dec[t0 + 2] * dd};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            d[i] *= dec[(i >> 1) & 1];
            md = fmaxf(md, fabsf(d[i]));
        }
        const int ed = f16_exp(warp_max(md));
        __syncwarp();
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int i = k_pair[m];
            uint32_t hi, lo;
            split_f16x2(d[i] * pow2(ed), d[i + 2] * pow2(ed), hi, lo);
            put(0, 0, tg, i, hi);
            put(0, 1, tg, i, lo);
        }
        __syncwarp();
        float u[4][8];
#pragma unroll
        for (int j = 0; j < 4; ++j) zero(u[j]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const uint2 hi = bs[0][0][n][at.p], lo = bs[0][1][n][at.p];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint2 a = s.kt[at.oct + j * 4][n][at.p];
                mma_m8n8k4(u[j], a, lo);
                mma_m8n8k4(u[j], a, hi);
            }
        }
        const float du = pow2(-(k_k_exp + ed)), decay = s.gate.decay;
#pragma unroll
        for (int i = 0; i < 32; ++i) st[i >> 3][i & 7] = fmaf(u[i >> 3][i & 7], du, st[i >> 3][i & 7] * decay);
        __syncwarp();
    }

    if (!g.state_out) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) g.state_out[state_at(j, i)] = st[j][i];
    }
}

}  // namespace

void prefill_conv_sm70(const Shape& shape, const PrefillConvArgs& a, cudaStream_t stream) {
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(a.qkv) & 7u) == 0u, "gdn::prefill_conv_sm70: unaligned qkv");
    const int chunks = math::ceil_div(a.tokens, k_tok);
    auto* const key = static_cast<KeyChunk*>(a.workspace);
    auto* const gate = reinterpret_cast<GateChunk*>(key + static_cast<std::size_t>(shape.k_heads) * chunks);
    const int v0 = 2 * shape.key_dim();
    const ScanArgs g{key, gate, a.qkv + v0, a.qkv_stride, a.conv_w + static_cast<std::size_t>(v0) * 4,
                     a.conv_state_in ? a.conv_state_in + v0 : nullptr, a.state_in, a.state_out, a.out, shape.qkv_dim(),
                     shape.k_heads, shape.v_heads, shape.v_per_k(), a.tokens, chunks};
    dispatch_bool(shape.head_map == HeadMap::tiled, [&](auto tiled_c) {
        constexpr bool k_tiled = decltype(tiled_c)::value;
        auto* const prepare = gdn_prepare_sm70_kernel<k_tiled>;
        auto* const scan = gdn_scan_sm70_kernel<k_tiled>;
        set_dynamic_smem_once(prepare, sizeof(PrepSmem));
        set_dynamic_smem_once(scan, sizeof(ScanSmem));
        prepare<<<dim3(shape.k_heads, chunks), 256, sizeof(PrepSmem), stream>>>(
            a.qkv, a.qkv_stride, a.conv_w, a.conv_state_in, a.a, a.b, a.ba_stride, a.a_log, a.dt_bias, a.a_is_neg_exp, key, gate,
            shape.k_heads, shape.v_heads, shape.v_per_k(), a.tokens, chunks, shape.rms_eps);
        CUDA_CHECK(cudaGetLastError());
        scan<<<dim3(shape.v_heads, k_dim / k_cols), 256, sizeof(ScanSmem), stream>>>(g);
        CUDA_CHECK(cudaGetLastError());
    });
}

}  // namespace seppia::kernels::gdn
