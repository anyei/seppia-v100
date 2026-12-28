#include "core/cuda_check.h"
#include "kernels/attn/gqa_prefill_device.cuh"
#include "kernels/attn/gqa_prefill_sparse_i8_sm70.h"
#include "kernels/common/sm70_gemm.cuh"

#include <cstddef>
#include <cstdint>

// Sparse int8 attention on the V100's f16 tensor cores (mma m8n8k4). Same job as gqa_prefill_sparse_i8tc.cuh.
// Design: docs/v100/TECHNICAL.md.
namespace seppia::kernels::attn::detail {
namespace {

using sm70gemm::mma_m8n8k4;
using sm70gemm::mma_m8n8k4_columns;
using I8 = sm70gemm::I8In<false>;

constexpr int k_block_warps = k_pf_u8_nw;  // one warp per query token, 8 heads each
constexpr int k_block_threads = k_block_warps * 32;
constexpr int k_tile = 32;        // cached tokens per tile
constexpr int k_groups = k_gqa_i8_groups;
constexpr float k_skip_log2 = -24.0f;
static_assert(k_gqa_d == 256 && k_groups == 8 && k_block_warps == 8);

struct Smem {
    static constexpr int k_k = 0;                                // f16 [patch][four][group][row][4]
    static constexpr int k_v = k_k + k_tile * k_gqa_d * 2;       // f16 [four][column][4]
    static constexpr int k_ulist = k_v + k_tile * k_gqa_d * 2;
    static constexpr int k_ksc = k_ulist + k_pf_u8_max_unique * 4;  // f32 [token][group]
    static constexpr int k_qsc = k_ksc + k_tile * k_groups * 4;     // f32 [warp][head][group]
    static constexpr int k_p = k_qsc + k_block_warps * 8 * k_groups * 4;     // f16 [warp][four][head][4]
    static constexpr int k_qmask = k_p + k_block_warps * 8 * k_tile * 2;     // u8 [2][token]
    static constexpr int k_vsc = k_qmask + 2 * k_tile;               // f16 [token][group]
    static constexpr int k_in_end = k_vsc + k_tile * k_groups * 2;
    static constexpr int k_out_bytes = k_block_warps * 8 * k_gqa_d * 4;      // f32 [warp][head][column], over all of the above
    static constexpr int k_head = k_out_bytes > k_in_end ? k_out_bytes : k_in_end;  // f32 [warp][head]
    static constexpr int k_bytes = k_head + k_block_warps * 8 * 4;
};
static_assert(k_gqa_i8tc_max_bm_blocks <= Smem::k_ulist);
static_assert(Smem::k_bytes <= 96 * 1024);

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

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

// v[i] belongs to head (lane & 2) + (i & 1) + 2 * (i & 2). Combines all lanes; lane l < 8 gets head l.
template <class Op>
__device__ __forceinline__ float reduce_heads(const float (&v)[4], int lane, Op op) {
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

template <bool HasResTable>
__global__ void __launch_bounds__(k_block_threads, 1) gqa_prefill_sparse_i8_sm70_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride, int gate_row_stride,
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, const uint16_t* __restrict__ aux_cache,
    int q_heads, int kv_heads, int qi_offset, int pos0, int total_tokens, int kv_len,
    const int32_t* __restrict__ selected_blocks, int top_blocks, int compress_ratio, float scale_log2e,
    uint16_t* __restrict__ out, const int32_t* __restrict__ block_table, int max_pages,
    const int32_t* __restrict__ res_table, int res_table_pages) {
    extern __shared__ __align__(16) uint8_t smem[];
    auto* const s_k = reinterpret_cast<uint2*>(smem + Smem::k_k);
    auto* const s_v = reinterpret_cast<uint2*>(smem + Smem::k_v);
    auto* const u_list = reinterpret_cast<uint32_t*>(smem + Smem::k_ulist);
    auto* const s_ksc = reinterpret_cast<float*>(smem + Smem::k_ksc);
    auto* const s_qsc = reinterpret_cast<float*>(smem + Smem::k_qsc);
    auto* const s_qmask = smem + Smem::k_qmask;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    // mma m8n8k4: this lane gives row p of a and column p of b, and gets rows row0 + (e & 2), columns col0 + (e & 1) + (e & 4).
    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int row0 = (lane & 1) + ((lane >> 4) << 2), col0 = lane & 2;

    const int qi_base = qi_offset + static_cast<int>(blockIdx.x) * k_block_warps;
    const int n_q = min(k_block_warps, total_tokens - qi_base);
    const int g = static_cast<int>(blockIdx.y), qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;
    const int qi = qi_base + warp;
    auto* const s_p = reinterpret_cast<uint32_t*>(smem + Smem::k_p) + warp * 8 * k_tile / 2;
    auto* const s_head = reinterpret_cast<float*>(smem + Smem::k_head) + warp * 8;
    auto* const s_vsc = reinterpret_cast<uint16_t*>(smem + Smem::k_vsc) + warp * 4 * k_groups;  // this warp's tokens

    const int cr_shift = __ffs(compress_ratio) - 1, cr_mask = compress_ratio - 1;
    const int n_unique = build_sparse_u8_union_list<k_gqa_i8tc_max_bm_blocks, k_pf_u8_max_unique>(
        reinterpret_cast<uint32_t*>(smem), u_list, reinterpret_cast<uint32_t*>(s_ksc), selected_blocks, qi_base, n_q,
        kv_len, top_blocks, cr_shift, cr_mask, tid, warp, lane);
    __syncthreads();

    // Query head p, scale groups oct and oct + 4, as int8 values in f16.
    uint2 qv[2][8];
    {
        const int q_local = qg * 8 + p;
        const bool ok = warp < n_q && q_local < gqa;
        const uint16_t* const src =
            q + (static_cast<std::size_t>(ok ? qi : 0) * q_heads + (ok ? g * gqa + q_local : 0)) * k_gqa_d + oct * 32;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float f[8][4];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (ok) {
                    load_bf16x4(src + h * 128 + i * 4, f[i]);
                } else {
                    f[i][0] = f[i][1] = f[i][2] = f[i][3] = 0.0f;
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[i][0]), fabsf(f[i][1])), fmaxf(fabsf(f[i][2]), fabsf(f[i][3]))));
            }
            const float qsc = (amax > 1e-30f && isfinite(amax)) ? amax * (1.0f / 127.0f) : 0.0f;
            const float inv = qsc > 0.0f ? 1.0f / qsc : 0.0f;
            const auto quant = [&](float a, float b) {
                const __half2 v = __float22half2_rn(make_float2(fminf(127.0f, fmaxf(-127.0f, rintf(a * inv))),
                                                                fminf(127.0f, fmaxf(-127.0f, rintf(b * inv)))));
                return *reinterpret_cast<const uint32_t*>(&v);
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[h][i] = make_uint2(quant(f[i][0], f[i][1]), quant(f[i][2], f[i][3]));
            s_qsc[(warp * 8 + p) * k_groups + oct + h * 4] = qsc * scale_log2e;
        }
    }
    __syncwarp();
    float qsc[2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qsc[i >> 2][i & 3] = s_qsc[(warp * 8 + col0 + (i & 1) + (i & 2) * 2) * k_groups + oct + (i >> 2) * 4];
    }

    float o[8][8], m[8], l[4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i >> 3][i & 7] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = -INFINITY;
#pragma unroll
    for (int i = 0; i < 4; ++i) l[i] = 0.0f;

    const int blocks_per_tile = k_tile >> cr_shift;
    const int n_u_tiles = (n_unique + blocks_per_tile - 1) / blocks_per_tile;
    const int min_kv_end = min(pos0 + qi_base + 1, kv_len);
    const int max_kv_end = min(pos0 + qi_base + n_q, kv_len);
    const int min_tail = min_kv_end & ~cr_mask;
    const int n_tail_tiles = max_kv_end > min_tail ? (max_kv_end - min_tail + k_tile - 1) / k_tile : 0;
    const int total_tiles = n_u_tiles + n_tail_tiles;

    // This warp's four tokens of a tile: columns 8 * lane ... + 7 of K and V, and two scales of token
    // lane >> 3: K groups 0..7 in lanes 0..3, V groups 0..7 in lanes 4..7 (mod 8). One read instead of five.
    uint2 kk[4], vv[4];
    uint32_t scales = 0u;
    auto fetch = [&](int tile) {
        int mine = -1;
        if (lane < 4) {
            const int row = warp * 4 + lane;
            uint32_t qm = 0u;
            const int tok = resolve_grouped_tok_u8<k_tile>(tile, row, n_u_tiles, n_unique, blocks_per_tile, cr_shift, cr_mask,
                                                           min_tail, max_kv_end, pos0, qi_base, n_q, kv_len, u_list, qm);
            if (tok >= 0) mine = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table, res_table_pages, tok);
            s_qmask[(tile & 1) * k_tile + row] = static_cast<uint8_t>(mine >= 0 ? qm : 0u);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int ptok = __shfl_sync(0xFFFFFFFFu, mine, r);
            const bool ok = ptok >= 0;
            const std::size_t at = static_cast<std::size_t>(ok ? ptok : 0) * kv_heads + g;
            kk[r] = ok ? *reinterpret_cast<const uint2*>(k_cache + at * k_gqa_d + lane * 8) : make_uint2(0u, 0u);
            vv[r] = ok ? *reinterpret_cast<const uint2*>(v_cache + at * k_gqa_d + lane * 8) : make_uint2(0u, 0u);
        }
        const int own = __shfl_sync(0xFFFFFFFFu, mine, lane >> 3);
        scales = own >= 0 ? reinterpret_cast<const uint32_t*>(
                                aux_cache)[(static_cast<std::size_t>(own) * kv_heads + g) * k_groups + (lane & 7)]
                          : 0u;
    };

    if (total_tiles > 0) fetch(0);
#pragma unroll 1
    for (int tile = 0; tile < total_tiles; ++tile) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = warp * 4 + r;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                s_k[k_index(row >> 3, (lane & 3) * 2 + h, lane >> 2, row & 7)] =
                    I8::put(make_uint4(kk[r].x, kk[r].y, 0u, 0u), h, 0u);
            }
        }
        if ((lane & 7) < 4) {
            float* const ks = s_ksc + (warp * 4 + (lane >> 3)) * k_groups + (lane & 3) * 2;
            ks[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(scales)));
            ks[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(scales >> 16)));
        } else {
            *reinterpret_cast<uint32_t*>(s_vsc + (lane >> 3) * k_groups + (lane & 3) * 2) = scales;
        }
        __syncwarp();
        {
            const auto turn = [&](uint32_t a, uint32_t b, uint32_t sc, int sel, uint32_t& lo, uint32_t& hi) {
                // Bytes sel and sel + 1 of two tokens, each pair turned into f16 and scaled.
                const uint32_t w = __byte_perm(a, b, sel == 0 ? 0x5140u : 0x7362u);
                lo = mul_f16x2(I8::minus_1152(__byte_perm(w, 0x64u, 0x4140u)), sc);
                hi = mul_f16x2(I8::minus_1152(__byte_perm(w, 0x64u, 0x4342u)), sc);
            };
            const uint16_t* const vs = s_vsc + (lane >> 2);
            const uint32_t sc02 = vs[0] | (static_cast<uint32_t>(vs[2 * k_groups]) << 16);
            const uint32_t sc13 = vs[k_groups] | (static_cast<uint32_t>(vs[3 * k_groups]) << 16);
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
                    *reinterpret_cast<uint4*>(s_v + warp * k_gqa_d + lane * 8 + w * 4 + c) = u;
                }
            }
        }
        // Read the next tile now: its data arrives while this one is multiplied.
        if (tile + 1 < total_tiles) fetch(tile + 1);
        __syncthreads();

        const uint32_t rmask = __ballot_sync(0xFFFFFFFFu, ((s_qmask[(tile & 1) * k_tile + lane] >> warp) & 1u) != 0u);
        bool skip = !(warp < n_q && rmask != 0u);
        if (!skip) {
            float s[4][8];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int e = 0; e < 8; ++e) s[t][e] = 0.0f;
                if (((rmask >> (t * 8)) & 0xFFu) == 0u) continue;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 8; ++i) mma_m8n8k4(d, s_k[k_index(t, i, oct + h * 4, p)], qv[h][i]);
                    const float* const ks = s_ksc + (t * 8 + row0) * k_groups + oct + h * 4;
                    const float ks0 = ks[0], ks1 = ks[2 * k_groups];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s[t][e] = fmaf(d[e], qsc[h][(e & 1) | ((e >> 1) & 2)] * ((e & 2) != 0 ? ks1 : ks0), s[t][e]);
                    }
                }
            }
            // Add the octets' parts; octet o keeps patch o.
            const bool o0 = (oct & 1) != 0, o1 = (oct & 2) != 0;
            const int tok0 = oct * 8 + row0;
            const bool on0 = ((rmask >> tok0) & 1u) != 0u, on1 = ((rmask >> (tok0 + 2)) & 1u) != 0u;
            float sc[8];
            float top[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float a = (o0 ? s[1][e] : s[0][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[0][e] : s[1][e], 4);
                const float b = (o0 ? s[3][e] : s[2][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[2][e] : s[3][e], 4);
                const float r = (o1 ? b : a) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? a : b, 8);
                sc[e] = ((e & 2) != 0 ? on1 : on0) ? r : -INFINITY;
                const int i = (e & 1) | ((e >> 1) & 2);
                top[i] = fmaxf(top[i], sc[e]);
            }
            const float head_top = reduce_heads(top, lane, [](float a, float b) { return fmaxf(a, b); });
            if (lane < 8) s_head[lane] = head_top;
            __syncwarp();
            float t_max[8];
            *reinterpret_cast<float4*>(t_max) = *reinterpret_cast<const float4*>(s_head);
            *reinterpret_cast<float4*>(t_max + 4) = *reinterpret_cast<const float4*>(s_head + 4);

            // Tiles below 2^-24 of the running sum change nothing (the old kernel's rule).
            skip = tile > 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) skip = skip && m[i] > -1e29f && (t_max[i] - m[i]) < k_skip_log2;
            if (!skip) {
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
                    const int e = (i & 1) | ((i & 2) << 1), head = col0 + e;
                    const float top_score = pick(ref, col0, e);
                    const float p0 = ex2_approx_ftz(sc[e] - top_score), p1 = ex2_approx_ftz(sc[e + 2] - top_score);
                    l[i] += p0 + p1;
                    const __half2 h2 = __float22half2_rn(make_float2(p0, p1));
                    s_p[((oct * 2 + (lane >> 4)) * 8 + head) * 2 + (lane & 1)] = *reinterpret_cast<const uint32_t*>(&h2);
                }
            }
        }

        if (!skip) __syncwarp();
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            if (skip || ((rmask >> (f * 4)) & 0xFu) == 0u) continue;
            const uint2 a = *reinterpret_cast<const uint2*>(s_p + (f * 8 + p) * 2);
            const uint2* const b = s_v + f * k_gqa_d + oct * 8 + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) mma_m8n8k4(o[j], a, b[j * 32]);
        }
        __syncthreads();
    }

    __syncthreads();
    if (warp >= n_q) return;
    const float head_sum = reduce_heads(l, lane, [](float a, float b) { return a + b; });
    if (lane < 8) s_head[lane] = head_sum;
    float* const s_out = reinterpret_cast<float*>(smem) + warp * 8 * k_gqa_d;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_out[(row0 + (e & 2)) * k_gqa_d + j * 32 + oct * 8 + col0 + (e & 1) + (e & 4)] = o[j][e];
        }
    }
    __syncwarp();
#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const int q_local = qg * 8 + r;
        if (q_local >= gqa) break;
        const float sum = s_head[r];
        const float inv = sum > 0.0f ? __fdividef(1.0f, sum) : 0.0f;
        const float4 f0 = *reinterpret_cast<const float4*>(s_out + r * k_gqa_d + 4 * lane);
        const float4 f1 = *reinterpret_cast<const float4*>(s_out + r * k_gqa_d + 128 + 4 * lane);
        float o0[4] = {f0.x, f0.y, f0.z, f0.w}, o1[4] = {f1.x, f1.y, f1.z, f1.w};
        const int hq = g * gqa + q_local;
        const uint16_t* const gate_ptr =
            gate != nullptr ? gate + static_cast<std::size_t>(qi) * gate_row_stride +
                                  static_cast<std::size_t>(hq) * gate_head_stride
                            : nullptr;
        gqa_store_out<false>(o0, o1, inv, gate_ptr, out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d, lane);
    }
}

// Sparse attention with blocks of one token (NemoChonk): 8 query tokens may choose 16,384 different tokens, too many for a common
// list. So a block has one query token, and its warps share out the chosen tokens, 32 at a time. Nothing goes through shared
// memory on its way: the rows of K and the columns of V are what the lanes need as they lie. The query stays exact.
struct SmemOne {
    static constexpr int k_o = 0;                                          // f32 [warp][head][column]
    static constexpr int k_p = k_o + k_block_warps * 8 * k_gqa_d * 4;      // f16 [warp][four][head][4]
    static constexpr int k_tok = k_p + k_block_warps * 8 * k_tile * 2;     // i32 [warp][token], place in the cache or -1
    static constexpr int k_top = k_tok + k_block_warps * k_tile * 4;       // f32 [warp][head]
    static constexpr int k_sum = k_top + k_block_warps * 8 * 4;            // f32 [warp][head]
    static constexpr int k_qsc = k_sum + k_block_warps * 8 * 4;            // f32 [head][group]
    static constexpr int k_bytes = k_qsc + 8 * k_groups * 4;
};
static_assert(SmemOne::k_bytes <= 96 * 1024);

template <bool HasResTable>
__global__ void __launch_bounds__(k_block_threads, 1) gqa_prefill_sparse_one_i8_sm70_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate, int gate_head_stride, int gate_row_stride,
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, const uint16_t* __restrict__ aux_cache,
    int q_heads, int kv_heads, int qi_offset, const int32_t* __restrict__ selected, int top, float scale_log2e,
    uint16_t* __restrict__ out, const int32_t* __restrict__ block_table, int max_pages,
    const int32_t* __restrict__ res_table, int res_table_pages) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int p = (lane & 3) + ((lane >> 4) << 2), oct = (lane >> 2) & 3;
    const int row0 = (lane & 1) + ((lane >> 4) << 2), col0 = lane & 2;
    auto* const s_p = reinterpret_cast<uint32_t*>(smem + SmemOne::k_p) + warp * 8 * k_tile / 2;
    auto* const s_tok = reinterpret_cast<int*>(smem + SmemOne::k_tok) + warp * k_tile;
    auto* const s_top = reinterpret_cast<float*>(smem + SmemOne::k_top);
    auto* const s_sum = reinterpret_cast<float*>(smem + SmemOne::k_sum);
    auto* const s_qsc = reinterpret_cast<float*>(smem + SmemOne::k_qsc);
    const int qi = qi_offset + static_cast<int>(blockIdx.x), g = static_cast<int>(blockIdx.y), qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;
    const auto group = [&](int i) { return (i & 1) | ((i & 2) << 1); };  // head of the lane's column pair i: col0 + this

    // Query head p, groups oct and oct + 4, as f16 with a power of two for each: no rounding.
    uint2 qv[2][8];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = qg * 8 + p;
        const auto* const src = reinterpret_cast<const uint2*>(q + (static_cast<std::size_t>(qi) * q_heads + g * gqa + (head < gqa ? head : 0)) * k_gqa_d +
                                                               oct * 32 + h * 128);
        uint2 raw[8];
        uint32_t amax = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            raw[i] = head < gqa ? __ldg(src + i) : make_uint2(0u, 0u);
            const auto larger = [&](uint32_t w) { amax = max(amax, max(w & 0x7FFFu, (w >> 16) & 0x7FFFu)); };
            larger(raw[i].x), larger(raw[i].y);
        }
        const uint32_t e = min(max(amax >> 7, 1u), 253u);  // of the largest value, which becomes 1 to 2
        const float down = __uint_as_float((254u - e) << 23), up = __uint_as_float(e << 23);
        const auto turn = [&](uint32_t w) {
            const __half2 v = __float22half2_rn(make_float2(__uint_as_float(w << 16) * down, __uint_as_float(w & 0xFFFF0000u) * down));
            return *reinterpret_cast<const uint32_t*>(&v);
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[h][i] = make_uint2(turn(raw[i].x), turn(raw[i].y));
        if (warp == 0) s_qsc[p * k_groups + oct + h * 4] = up * scale_log2e;
    }
    __syncthreads();
    float qsc[2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) qsc[i >> 2][i & 3] = s_qsc[(col0 + group(i & 3)) * k_groups + oct + (i >> 2) * 4];

    float o[8][8], m[8], l[4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i >> 3][i & 7] = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = -INFINITY;
#pragma unroll
    for (int i = 0; i < 4; ++i) l[i] = 0.0f;
    const auto row_of = [&](int tok) { return static_cast<std::size_t>(tok) * kv_heads + g; };
    const auto half_at = [&](const uint16_t* at) { return __half2float(__ushort_as_half(__ldg(at))); };

#pragma unroll 1
    for (int first = warp * k_tile; first < top; first += k_block_warps * k_tile) {
        int mine = first + lane < top ? selected[static_cast<std::size_t>(qi) * top + first + lane] : -1;
        if (mine >= 0) mine = gqa_map_tok_res<HasResTable>(block_table, max_pages, res_table, res_table_pages, mine);
        __syncwarp();  // the last tile's readers are done
        s_tok[lane] = mine;
        __syncwarp();
        const uint32_t rmask = __ballot_sync(0xFFFFFFFFu, mine >= 0);
        if (rmask == 0u) continue;

        // Scores: token t * 8 + p of the tile is this lane's row of patch t.
        uint4 k[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int tok = s_tok[t * 8 + p];
            const auto* const from = reinterpret_cast<const uint4*>(k_cache + row_of(tok >= 0 ? tok : 0) * k_gqa_d + oct * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[t][i] = tok >= 0 ? __ldg(from + (i >> 1) * 8 + (i & 1)) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        float s[4][8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s[t][e] = 0.0f;
            const int a = s_tok[t * 8 + row0], b = s_tok[t * 8 + row0 + 2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int i = 0; i < 8; ++i) mma_m8n8k4(d, I8::put(k[t][h * 2 + (i >> 2)], i & 3, 0u), qv[h][i]);
                const float ka = a >= 0 ? half_at(aux_cache + row_of(a) * 2 * k_groups + oct + h * 4) : 0.0f;
                const float kb = b >= 0 ? half_at(aux_cache + row_of(b) * 2 * k_groups + oct + h * 4) : 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) s[t][e] = fmaf(d[e], qsc[h][(e & 1) | ((e >> 1) & 2)] * ((e & 2) != 0 ? kb : ka), s[t][e]);
            }
        }
        // Add the octets' parts; octet o keeps patch o.
        const bool o0 = (oct & 1) != 0, o1 = (oct & 2) != 0;
        const int tok0 = oct * 8 + row0;
        const bool on0 = ((rmask >> tok0) & 1u) != 0u, on1 = ((rmask >> (tok0 + 2)) & 1u) != 0u;
        float sc[8], best[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float a = (o0 ? s[1][e] : s[0][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[0][e] : s[1][e], 4);
            const float b = (o0 ? s[3][e] : s[2][e]) + __shfl_xor_sync(0xFFFFFFFFu, o0 ? s[2][e] : s[3][e], 4);
            const float r = (o1 ? b : a) + __shfl_xor_sync(0xFFFFFFFFu, o1 ? a : b, 8);
            sc[e] = ((e & 2) != 0 ? on1 : on0) ? r : -INFINITY;
            const int i = (e & 1) | ((e >> 1) & 2);
            best[i] = fmaxf(best[i], sc[e]);
        }
        const float head_top = reduce_heads(best, lane, [](float a, float b) { return fmaxf(a, b); });
        if (lane < 8) s_top[warp * 8 + lane] = head_top;
        __syncwarp();
        float ref[8], fade[8];
        bool skip = true, fades = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float t_max = s_top[warp * 8 + i], nm = fmaxf(m[i], t_max);
            // Below 2^-24 of the running sum for every head: changes nothing.
            skip = skip && m[i] > -1e29f && (t_max - m[i]) < k_skip_log2;
            ref[i] = nm == -INFINITY ? 0.0f : nm;
            fade[i] = m[i] == -INFINITY ? 0.0f : ex2_approx_ftz(m[i] - ref[i]);
            fades = fades || fade[i] != 1.0f;
            m[i] = nm;
        }
        if (skip) continue;
        if (fades) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float a = pick(fade, row0, e & 2);
#pragma unroll
                for (int j = 0; j < 8; ++j) o[j][e] *= a;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) l[i] *= pick(fade, col0, group(i));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = group(i), head = col0 + e;
            const float top_score = pick(ref, col0, e);
            const float p0 = ex2_approx_ftz(sc[e] - top_score), p1 = ex2_approx_ftz(sc[e + 2] - top_score);
            l[i] += p0 + p1;
            const __half2 h2 = __float22half2_rn(make_float2(p0, p1));
            s_p[((oct * 2 + (lane >> 4)) * 8 + head) * 2 + (lane & 1)] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        __syncwarp();

        // Values: of token f * 4 + mid the columns j * 32 + oct * 8 + 4 * (lane >> 4) to + 3. P has the tokens of a four
        // in the order 0, 2, 1, 3, so V needs it too.
        const int mid = ((lane & 1) << 1) | ((lane >> 1) & 1);
        // Two halves of the tile, so that the numbers read ahead fit in the registers.
#pragma unroll 1
        for (int half = 0; half < 8; half += 4) {
            uint32_t v[4][8];
            uint4 vs[4];
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int tok = s_tok[(half + f) * 4 + mid];
                const std::size_t row = row_of(tok >= 0 ? tok : 0);
                vs[f] = tok >= 0 ? __ldg(reinterpret_cast<const uint4*>(aux_cache + row * 2 * k_groups) + 1) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[f][j] = tok >= 0 ? __ldg(reinterpret_cast<const uint32_t*>(v_cache + row * k_gqa_d + oct * 8 + (lane >> 4) * 4) + j * 8) : 0u;
                }
            }
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const uint2 a = *reinterpret_cast<const uint2*>(s_p + ((half + f) * 8 + p) * 2);
                const uint32_t w[4] = {vs[f].x, vs[f].y, vs[f].z, vs[f].w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t scale = __byte_perm(w[j >> 1], 0u, (j & 1) != 0 ? 0x3232u : 0x1010u);
                    const uint2 b = I8::put(make_uint4(v[f][j], 0u, 0u, 0u), 0, 0u);
                    mma_m8n8k4_columns(o[j], a, make_uint2(mul_f16x2(b.x, scale), mul_f16x2(b.y, scale)));
                }
            }
        }
    }

    // Add up the warps, each relative to its own largest score.
    if (lane < 8) s_top[warp * 8 + lane] = m[lane];
    const float head_sum = reduce_heads(l, lane, [](float a, float b) { return a + b; });
    if (lane < 8) s_sum[warp * 8 + lane] = head_sum;
    float* const s_o = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_o[(warp * 8 + row0 + (e & 2)) * k_gqa_d + j * 32 + oct * 8 + col0 + (e & 1) + (e & 4)] = o[j][e];
        }
    }
    __syncthreads();
    const int head = qg * 8 + warp;
    if (head >= gqa) return;
    float all = -INFINITY, sum = 0.0f, o0[4] = {}, o1[4] = {};
#pragma unroll
    for (int w = 0; w < k_block_warps; ++w) all = fmaxf(all, s_top[w * 8 + warp]);
#pragma unroll
    for (int w = 0; w < k_block_warps; ++w) {
        const float mw = s_top[w * 8 + warp], a = mw == -INFINITY ? 0.0f : ex2_approx_ftz(mw - all);
        sum += s_sum[w * 8 + warp] * a;
        const float* const at = s_o + (w * 8 + warp) * k_gqa_d + 4 * lane;
        const float4 f0 = *reinterpret_cast<const float4*>(at), f1 = *reinterpret_cast<const float4*>(at + 128);
        const float x0[4] = {f0.x, f0.y, f0.z, f0.w}, x1[4] = {f1.x, f1.y, f1.z, f1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) o0[i] = fmaf(a, x0[i], o0[i]), o1[i] = fmaf(a, x1[i], o1[i]);
    }
    const int hq = g * gqa + head;
    const uint16_t* const gate_ptr =
        gate != nullptr ? gate + static_cast<std::size_t>(qi) * gate_row_stride + static_cast<std::size_t>(hq) * gate_head_stride : nullptr;
    gqa_store_out<false>(o0, o1, sum > 0.0f ? __fdividef(1.0f, sum) : 0.0f, gate_ptr, out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d, lane);
}

}  // namespace

bool launch_gqa_prefill_sparse_one_i8_sm70(const GqaPrefill& args, int dense_tokens, int sparse_tokens, int gate_hs, int gate_rs,
                                           float scale_log2e, Stream stream) {
    if (args.compress_ratio != 1 || args.pos_dev != nullptr || args.shape.head_dim != k_gqa_d || args.selected_blocks == nullptr) return false;
    const dim3 grid(static_cast<unsigned>(sparse_tokens), static_cast<unsigned>(args.shape.kv_heads), static_cast<unsigned>((args.shape.gqa() + 7) / 8));
    const auto launch = [&](auto kernel) {
        set_dynamic_smem_once(kernel, SmemOne::k_bytes, true);
        kernel<<<grid, k_block_threads, SmemOne::k_bytes, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs, gate_rs,
            static_cast<const uint8_t*>(args.k_cache), static_cast<const uint8_t*>(args.v_cache),
            static_cast<const uint16_t*>(args.aux_cache), args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.selected_blocks,
            args.top_blocks, scale_log2e, static_cast<uint16_t*>(args.out), args.block_table, args.max_pages, args.res_table, args.res_table_pages);
    };
    if (args.res_table != nullptr) launch(gqa_prefill_sparse_one_i8_sm70_kernel<true>);
    else launch(gqa_prefill_sparse_one_i8_sm70_kernel<false>);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void launch_gqa_prefill_sparse_i8_sm70(const GqaPrefill& args, int dense_tokens, int sparse_tokens, int kv_len,
                                       int gate_hs, int gate_rs, float scale_log2e, Stream stream) {
    const dim3 grid(static_cast<unsigned>((sparse_tokens + k_block_warps - 1) / k_block_warps), static_cast<unsigned>(args.shape.kv_heads),
                    static_cast<unsigned>((args.shape.gqa() + 7) / 8));
    const auto launch = [&](auto kernel) {
        set_dynamic_smem_once(kernel, Smem::k_bytes, true);
        kernel<<<grid, k_block_threads, Smem::k_bytes, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs, gate_rs,
            static_cast<const uint8_t*>(args.k_cache), static_cast<const uint8_t*>(args.v_cache),
            static_cast<const uint16_t*>(args.aux_cache), args.shape.q_heads, args.shape.kv_heads, dense_tokens, args.pos0,
            args.tokens, kv_len, args.selected_blocks, args.top_blocks, args.compress_ratio, scale_log2e,
            static_cast<uint16_t*>(args.out), args.block_table, args.max_pages, args.res_table, args.res_table_pages);
    };
    if (args.res_table != nullptr) {
        launch(gqa_prefill_sparse_i8_sm70_kernel<true>);
    } else {
        launch(gqa_prefill_sparse_i8_sm70_kernel<false>);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail
