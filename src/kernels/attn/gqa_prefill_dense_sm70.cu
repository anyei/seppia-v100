#include "kernels/attn/gqa_prefill_dense_sm70.h"

#include "core/cuda_check.h"
#include "kernels/attn/gqa_prefill_device.cuh"
#include "kernels/common/sm70_gemm.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Same job as gqa_prefill_dense_tc_kernel. Design: docs/v100/TECHNICAL.md.
namespace seppia::kernels::attn::detail {
namespace {

using sm70gemm::mma_m8n8k4;
using I8 = sm70gemm::I8In<false>;

constexpr int k_warps = 8, k_threads = k_warps * 32;
constexpr int k_rows = k_warps * 8;  // query rows (token, head) per block, 8 per warp
constexpr int k_tile = 32;           // cached tokens per tile, 4 per warp to load
static_assert(k_gqa_d == 256 && k_gqa_i8_groups == 8);

struct Smem {
    static constexpr int k_buf = k_tile * k_gqa_d * 2;  // bytes of K or V of a tile, f16
    // Two tiles, each K [patch][four][group][row][4], then V [four][column][4].
    static constexpr int k_p = 4 * k_buf;                          // f16 [warp][four][row][4]
    static constexpr int k_sc = k_p + k_rows * k_tile * 2;         // f16 [token][K and V group]
    static constexpr int k_in_end = k_sc + k_tile * 16 * 2;
    static constexpr int k_out_bytes = k_rows * k_gqa_d * 4;       // f32 [row][column], over the buffers
    static_assert(k_out_bytes <= 4 * k_buf);
    static constexpr int k_row = k_in_end;                         // f32 [row]
    static constexpr int k_bytes = k_row + k_rows * 4;
};
static_assert(Smem::k_bytes <= 96 * 1024);

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
__device__ __forceinline__ uint32_t f16x2(float a, float b) {
    const __half2 v = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t bf16x2_f16x2(uint32_t v) { return f16x2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u)); }

// Rows are permuted by four and group: 32 lanes then hit every bank twice, storing one row or loading for one mma.
__device__ __forceinline__ constexpr int k_index(int patch, int four, int group, int row) {
    return ((patch * 8 + four) * 8 + group) * 8 + (row ^ ((four >> 1) | (((group >> 1) & 1) << 2)));
}

// v[base + i] without a run-time index, which would put v on the stack. The bits of base and i must not overlap.
__device__ __forceinline__ float pick(const float (&v)[8], int base, int i) {
    const float a = (base & 1) != 0 ? v[i | 1] : v[i], b = (base & 1) != 0 ? v[(i | 1) ^ 2] : v[i ^ 2];
    const float c = (base & 1) != 0 ? v[(i | 1) ^ 4] : v[i ^ 4], d = (base & 1) != 0 ? v[(i | 1) ^ 6] : v[i ^ 6];
    return (base & 4) != 0 ? ((base & 2) != 0 ? d : c) : ((base & 2) != 0 ? b : a);
}

// v[i] belongs to row (lane & 2) + (i & 1) + 2 * (i & 2). Combines all lanes; lane l < 8 gets row l.
template <class Op>
__device__ __forceinline__ float reduce_rows(const float (&v)[4], int lane, Op op) {
    const bool b0 = (lane & 1) != 0, b2 = (lane & 4) != 0;
    float w[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float lo = v[2 * j], hi = v[2 * j + 1];
        w[j] = op(b0 ? hi : lo, __shfl_xor_sync(0xFFFFFFFFu, b0 ? lo : hi, 1));
    }
    float r = op(b2 ? w[1] : w[0], __shfl_xor_sync(0xFFFFFFFFu, b2 ? w[0] : w[1], 4));
    r = op(r, __shfl_xor_sync(0xFFFFFFFFu, r, 8));
    return op(r, __shfl_xor_sync(0xFFFFFFFFu, r, 16));
}

// Grid: x = rows (the longest first), y = kv heads.
template <bool Int8>
__global__ void __launch_bounds__(k_threads, 1) gqa_prefill_dense_sm70_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride, int gate_row_stride,
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, const uint32_t* __restrict__ aux_cache, int q_heads,
    int kv_heads, int tokens, int pos0, const int64_t* __restrict__ pos_dev, int kv_len, const int32_t* __restrict__ block_table,
    int max_pages, int window, float scale_log2e, uint16_t* __restrict__ out) {
    using Eight = std::conditional_t<Int8, uint2, uint4>;  // eight values of the cache
    extern __shared__ __align__(16) uint8_t smem[];

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    // mma m8n8k4: this lane gives row p of a and column p of b, and gets rows row0 + (e & 2), columns col0 + (e & 1) + (e & 4).
    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int row0 = (lane & 1) + ((lane >> 4) << 2), col0 = lane & 2;
    auto* const s_p = reinterpret_cast<uint32_t*>(smem + Smem::k_p) + warp * 8 * k_tile / 2;
    auto* const s_sc = reinterpret_cast<uint32_t*>(smem + Smem::k_sc) + warp * 4 * 8;  // this warp's four tokens
    auto* const s_row = reinterpret_cast<float*>(smem + Smem::k_row) + warp * 8;

    const int g = static_cast<int>(blockIdx.y), gqa = q_heads / kv_heads, rows = tokens * gqa;
    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * k_rows, w0 = r0 + warp * 8;
    const auto place = [&](int row) { return static_cast<std::size_t>(row / gqa) * q_heads + g * gqa + row % gqa; };
    const int p0 = pos_dev != nullptr ? static_cast<int>(*pos_dev) : pos0, kvl = pos_dev != nullptr ? p0 + tokens : kv_len;

    // Query row p, columns 32 * oct ... and 128 + 32 * oct ..., times a power of two that brings the largest of the row to 2^8.
    uint2 qv[2][8];
    {
        const bool ok = w0 + p < rows;
        const uint16_t* const src = q + place(ok ? w0 + p : 0) * k_gqa_d + oct * 32;
        float f[2][8][4], top = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float(&v)[4] = f[i >> 3][i & 7];
            load_bf16x4(src + (i >> 3) * 128 + (i & 7) * 4, v);
            top = fmaxf(top, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        }
        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 4));
        top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, 8));
        const int e = max(16, min(254, static_cast<int>(__float_as_uint(top) >> 23)));
        const float s = __uint_as_float(static_cast<uint32_t>(max(1, 262 - e)) << 23);  // 2^(8 - (e - 127))
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float(&v)[4] = f[i >> 3][i & 7];
            qv[i >> 3][i & 7] = make_uint2(f16x2(v[0] * s, v[1] * s), f16x2(v[2] * s, v[3] * s));
        }
        if (oct == 0) s_row[p] = scale_log2e / s;
    }
    __syncwarp();
    // Of the rows col0 + {0, 1, 4, 5}: scale of a score and position.
    float q_scale[4];
    int q_pos[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = col0 + (i & 1) + (i & 2) * 2;
        q_scale[i] = s_row[r];
        q_pos[i] = w0 + r < rows ? p0 + (w0 + r) / gqa : -1;
    }

    const int first_pos = p0 + r0 / gqa, last_pos = p0 + min(r0 + k_rows - 1, rows - 1) / gqa;
    const int begin = window > 0 && first_pos - window + 1 > 0 ? (first_pos - window + 1) & ~(k_tile - 1) : 0;
    const int end = min(last_pos + 1, kvl), tiles = end > begin ? (end - begin + k_tile - 1) / k_tile : 0;
    // Tiles for this warp, and those of them that need no mask.
    const int warp_last = w0 < rows ? p0 + min(w0 + 7, rows - 1) / gqa : -1, warp_first = w0 + 7 < rows ? p0 + w0 / gqa : -1;

    float o[8][8], m[8], l[4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i >> 3][i & 7] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = -INFINITY;
#pragma unroll
    for (int i = 0; i < 4; ++i) l[i] = 0.0f;

    // This warp's four tokens of a tile: columns 8 * lane ... + 7 of K and V; int8: also two scales of token lane >> 3,
    // K groups 0-7 in lanes 0-3, V groups 0-7 in lanes 4-7 (mod 8).
    Eight kk[4], vv[4];
    uint32_t scales = 0u;
    const auto fetch = [&](int tile) {
        const int tok = begin + tile * k_tile + warp * 4, have = end - tok;
        const std::size_t at = static_cast<std::size_t>(have > 0 ? gqa_map_tok(block_table, max_pages, tok) : 0) * kv_heads + g;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const bool ok = r < have;
            const std::size_t from = ((at + r * kv_heads) * k_gqa_d + lane * 8) * (Int8 ? 1 : 2);
            kk[r] = ok ? *reinterpret_cast<const Eight*>(k_cache + from) : Eight{};
            vv[r] = ok ? *reinterpret_cast<const Eight*>(v_cache + from) : Eight{};
        }
        if constexpr (Int8) scales = (lane >> 3) < have ? aux_cache[(at + (lane >> 3) * kv_heads) * 8 + (lane & 7)] : 0u;
    };
    const auto store = [&](int tile) {
        auto* const s_k = reinterpret_cast<uint2*>(smem + (tile & 1) * 2 * Smem::k_buf);
        auto* const s_v = reinterpret_cast<uint2*>(smem + (tile & 1) * 2 * Smem::k_buf + Smem::k_buf) + warp * k_gqa_d + lane * 8;
        uint2 kf[4][2];
        if constexpr (Int8) {
            s_sc[lane] = scales;
            __syncwarp();
            const auto* const sc = reinterpret_cast<const uint16_t*>(s_sc) + (lane >> 2);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t ks = sc[r * 16] * 0x10001u;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint2 v = I8::put(make_uint4(kk[r].x, kk[r].y, 0u, 0u), h, 0u);
                    kf[r][h] = make_uint2(mul_f16x2(v.x, ks), mul_f16x2(v.y, ks));
                }
            }
            const uint32_t sc02 = sc[8] | (static_cast<uint32_t>(sc[40]) << 16), sc13 = sc[24] | (static_cast<uint32_t>(sc[56]) << 16);
            const auto turn = [&](uint32_t a, uint32_t b, uint32_t s, int sel, uint32_t& lo, uint32_t& hi) {
                const uint32_t w = __byte_perm(a, b, sel == 0 ? 0x5140u : 0x7362u);  // bytes sel and sel + 1 of two tokens
                lo = mul_f16x2(I8::minus_1152(__byte_perm(w, 0x64u, 0x4140u)), s);
                hi = mul_f16x2(I8::minus_1152(__byte_perm(w, 0x64u, 0x4342u)), s);
            };
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t b[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) b[r] = (w == 0 ? vv[r].x : vv[r].y) ^ 0x80808080u;
#pragma unroll
                for (int c = 0; c < 4; c += 2) {
                    uint4 u;
                    turn(b[0], b[2], sc02, c, u.x, u.z);
                    turn(b[1], b[3], sc13, c, u.y, u.w);
                    *reinterpret_cast<uint4*>(s_v + w * 4 + c) = u;
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                kf[r][0] = make_uint2(bf16x2_f16x2(kk[r].x), bf16x2_f16x2(kk[r].y));
                kf[r][1] = make_uint2(bf16x2_f16x2(kk[r].z), bf16x2_f16x2(kk[r].w));
            }
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t b[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) b[r] = w == 0 ? vv[r].x : w == 1 ? vv[r].y : w == 2 ? vv[r].z : vv[r].w;
                const auto low = [](uint32_t a, uint32_t c) { return bf16x2_f16x2(__byte_perm(a, c, 0x5410u)); };
                const auto high = [](uint32_t a, uint32_t c) { return bf16x2_f16x2(__byte_perm(a, c, 0x7632u)); };
                *reinterpret_cast<uint4*>(s_v + w * 2) = make_uint4(low(b[0], b[2]), low(b[1], b[3]), high(b[0], b[2]), high(b[1], b[3]));
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = warp * 4 + r;
#pragma unroll
            for (int h = 0; h < 2; ++h) s_k[k_index(row >> 3, (lane & 3) * 2 + h, lane >> 2, row & 7)] = kf[r][h];
        }
    };

    if (tiles > 0) {
        fetch(0);
        store(0);
        if (tiles > 1) fetch(1);
    }
#pragma unroll 1
    for (int tile = 0; tile < tiles; ++tile) {
        __syncthreads();
        if (tile + 1 < tiles) {  // the other buffer was last read before the barrier
            store(tile + 1);
            if (tile + 2 < tiles) fetch(tile + 2);
        }
        const int j0 = begin + tile * k_tile;
        if (j0 > warp_last) continue;
        const auto* const s_k = reinterpret_cast<const uint2*>(smem + (tile & 1) * 2 * Smem::k_buf);
        const auto* const s_v = reinterpret_cast<const uint2*>(smem + (tile & 1) * 2 * Smem::k_buf + Smem::k_buf);

        float s[4][8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s[t][e] = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) mma_m8n8k4(s[t], s_k[k_index(t, i & 7, oct + (i >> 3) * 4, p)], qv[i >> 3][i & 7]);
        }
        // Add the octets' parts; octet o keeps patch o.
        const bool o0 = (oct & 1) != 0, o1 = (oct & 2) != 0;
        const int tok0 = j0 + oct * 8 + row0;
        const bool mask = j0 + k_tile - 1 > warp_first || j0 + k_tile > kvl || window > 0;
        float sc[8], top[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float a = (o0 ? s[1][e] : s[0][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[0][e] : s[1][e], 4);
            const float b = (o0 ? s[3][e] : s[2][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[2][e] : s[3][e], 4);
            const int i = (e & 1) | ((e >> 1) & 2);
            sc[e] = ((o1 ? b : a) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? a : b, 8)) * q_scale[i];
            if (mask) {
                const int tok = tok0 + (e & 2);
                if (tok > q_pos[i] || tok >= kvl || (window > 0 && tok <= q_pos[i] - window)) sc[e] = -INFINITY;
            }
            top[i] = fmaxf(top[i], sc[e]);
        }
        const float row_top = reduce_rows(top, lane, [](float a, float b) { return fmaxf(a, b); });
        if (lane < 8) s_row[lane] = row_top;
        __syncwarp();
        float t_max[8];
        *reinterpret_cast<float4*>(t_max) = *reinterpret_cast<const float4*>(s_row);
        *reinterpret_cast<float4*>(t_max + 4) = *reinterpret_cast<const float4*>(s_row + 4);

        float ref[8], fade[8];
        bool fades = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float nm = fmaxf(m[i], t_max[i]);
            ref[i] = nm == -INFINITY ? 0.0f : nm;
            fade[i] = m[i] == -INFINITY ? 0.0f : ex2_approx_ftz(m[i] - ref[i]);
            fades = fades || fade[i] != 1.0f;
            m[i] = nm;
        }
        if (fades) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float a = pick(fade, row0, e & 2);
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j][e] *= a;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) l[i] *= pick(fade, col0, (i & 1) + (i & 2) * 2);
        }
        // Tokens r and r + 2 lie side by side, in P as in V.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = (i & 1) | ((i & 2) << 1);
            const float r = pick(ref, col0, e), a = ex2_approx_ftz(sc[e] - r), b = ex2_approx_ftz(sc[e + 2] - r);
            const uint32_t both = f16x2(a, b);
            // The sum is of the rounded weights, the ones V is multiplied by: what rounds to zero must not count.
            const __half2 h = *reinterpret_cast<const __half2*>(&both);
            l[i] += __low2float(h) + __high2float(h);
            s_p[((oct * 2 + (lane >> 4)) * 8 + col0 + e) * 2 + (lane & 1)] = both;
        }
        __syncwarp();
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            const uint2 a = *reinterpret_cast<const uint2*>(s_p + (f * 8 + p) * 2);
            const uint2* const b = s_v + f * k_gqa_d + oct * 8 + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) mma_m8n8k4(o[j], a, b[j * 32]);
        }
    }

    __syncthreads();
    if (w0 >= rows) return;
    const float sum = reduce_rows(l, lane, [](float a, float b) { return a + b; });
    if (lane < 8) s_row[lane] = sum;
    float* const s_out = reinterpret_cast<float*>(smem) + warp * 8 * k_gqa_d;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) s_out[(row0 + (e & 2)) * k_gqa_d + j * 32 + oct * 8 + col0 + (e & 1) + (e & 4)] = o[j][e];
    }
    __syncwarp();
#pragma unroll 1
    for (int r = 0; r < 8 && w0 + r < rows; ++r) {
        const float inv = s_row[r] > 0.0f ? __fdividef(1.0f, s_row[r]) : 0.0f;
        const float4 f0 = *reinterpret_cast<const float4*>(s_out + r * k_gqa_d + 4 * lane);
        const float4 f1 = *reinterpret_cast<const float4*>(s_out + r * k_gqa_d + 128 + 4 * lane);
        float a[4] = {f0.x, f0.y, f0.z, f0.w}, b[4] = {f1.x, f1.y, f1.z, f1.w};
        const int t = (w0 + r) / gqa, head = g * gqa + (w0 + r) % gqa;
        const uint16_t* const gate_ptr =
            gate != nullptr ? gate + static_cast<std::size_t>(t) * gate_row_stride + static_cast<std::size_t>(head) * gate_head_stride : nullptr;
        gqa_store_out<false>(a, b, inv, gate_ptr, out + place(w0 + r) * k_gqa_d, lane);
    }
}

bool on_volta(int cc) {
    if (cc <= 0) {  // not every caller says
        int dev = 0, major = 0, minor = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        cc = major * 10 + minor;
    }
    return cc >= 70 && cc < 75;
}

}  // namespace

bool launch_gqa_prefill_dense_sm70(const GqaPrefill& args, int dense_tokens, int kv_len, int gate_hs, int gate_rs, float scale_log2e,
                                   Stream stream) {
    const bool int8 = args.format == kv::Format::int8;
    if (!on_volta(args.cc) || args.shape.head_dim != k_gqa_d || (!int8 && args.format != kv::Format::bf16)) return false;
    const dim3 grid(static_cast<unsigned>((dense_tokens * args.shape.gqa() + k_rows - 1) / k_rows), static_cast<unsigned>(args.shape.kv_heads));
    const auto launch = [&](auto kernel) {
        set_dynamic_smem_once(kernel, Smem::k_bytes, true);
        kernel<<<grid, k_threads, Smem::k_bytes, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs, gate_rs,
            static_cast<const uint8_t*>(args.k_cache), static_cast<const uint8_t*>(args.v_cache), static_cast<const uint32_t*>(args.aux_cache),
            args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.pos0, args.pos_dev, kv_len, args.block_table, args.max_pages, args.window,
            scale_log2e, static_cast<uint16_t*>(args.out));
    };
    if (int8) launch(gqa_prefill_dense_sm70_kernel<true>);
    else launch(gqa_prefill_dense_sm70_kernel<false>);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace seppia::kernels::attn::detail
