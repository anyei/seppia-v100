#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/moe/kq_lane_sm70.cuh"
#include "kernels/moe/s8tc_device.cuh"
#include "kernels/moe/up_kq_sm70.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Decode-time gate and up matrices on the V100: int8 dot products for the pairs that exist, no emulated tensor-core
// products. docs/v100/TECHNICAL.md.
namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_up_h = 2048, k_up_i = 512, k_up_experts = 256;
constexpr int k_up_subs = k_up_h / 32;   // sub-blocks: 32 inputs with one scale
constexpr int k_up_cols = 16;            // output columns per task: 32 matrix rows, gate and up
constexpr int k_up_groups = k_up_i / k_up_cols;
constexpr int k_up_team = 4;             // warps per task: gate or up, first or second 1024 inputs
constexpr int k_up_pieces = 4;           // per warp and task
constexpr int k_up_sums = 40;            // sums a block can hold: one per task and token that uses its expert

// 16-byte parts of a piece: one tile of 16 rows x 256 without its headers, or 4 rows x 1024.
template <ExpertFormat kF, bool kTiles>
constexpr int k_up_parts = kTiles ? 128 : static_cast<int>(4 * expert_row_bytes(kF, k_up_h / 2) / 16);

template <ExpertFormat kF, bool kTiles, int kWarps>
struct UpSmem {
    uint4 x[k_max_m][2][k_up_subs];  // first and second 16 of each sub-block's inputs
    float2 xd[k_max_m][k_up_subs];   // step, -step * sum
    uint4 w[kWarps][k_up_parts<kF, kTiles>];
    uint4 scale[kWarps][2][16];      // per 4 sub-blocks: steps of scale and offset (floats), 4 scales, 4 offsets (bytes)
    float part[k_up_sums][2 * k_up_cols][2];  // 32 rows, two halves of the inputs
    int choice[k_up_sums];                    // where it goes: group of 16 columns, token (3 bits), its k that name the expert (8 bits)
    uint64_t umask[k_topk * k_max_m];
    int uexp[k_topk * k_max_m];
    uint32_t hi_for_lo[32];
    uint8_t first_lo_slot[k_up_experts];
    int nuniq;
};

// Header of 256 weights to two halves of 4 sub-blocks.
__device__ __forceinline__ void split_scales(uint4 h, uint4& lo, uint4& hi) {
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    lo = make_uint4(__float_as_uint(dm.x), __float_as_uint(dm.y), h.y & 0x3F3F3F3Fu, h.z & 0x3F3F3F3Fu);
    hi = make_uint4(lo.x, lo.y, (h.w & 0x0F0F0F0Fu) | (h.y >> 2 & 0x30303030u),
                    (h.w >> 4 & 0x0F0F0F0Fu) | (h.z >> 2 & 0x30303030u));
}

// Number of tokens that use an expert: bytes of its mask that are not 0. A token may name an expert twice.
__device__ __forceinline__ int count_tokens(uint64_t mask) {
    constexpr uint64_t k_low7 = 0x7F7F7F7F7F7F7F7Full;
    return __popcll((((mask & k_low7) + k_low7) | mask) & ~k_low7);
}

template <ExpertFormat kF, bool kTiles, bool kSoftcap, int kWarps>
__global__ void __launch_bounds__(kWarps * 32, 1)
moe_up_kq_sm70_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx, const uint8_t* __restrict__ w, int m,
                      bool split, float swiglu_limit, uint16_t* __restrict__ out) {
    static_assert(!kTiles || kF == ExpertFormat::q4_k);
    constexpr int k_open = kWarps / k_up_team;  // tasks a block works on at once
    static_assert(kWarps % k_up_team == 0 && k_up_sums >= k_open * k_max_m);
    constexpr int k_rb = static_cast<int>(expert_row_bytes(kF, k_up_h));
    constexpr int k_parts = k_up_parts<kF, kTiles>, k_row_parts = k_parts / 4, k_block_parts = k_row_parts / 4;
    constexpr int k_loads = (k_parts + 31) / 32;
    constexpr int k_piece_bytes = kTiles ? static_cast<int>(sizeof(MoeS8tcTileQ4_K)) : 4 * k_rb;
    extern __shared__ __align__(16) uint8_t raw[];
    auto& sm = *reinterpret_cast<UpSmem<kF, kTiles, kWarps>*>(raw);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

    // The input, 8 values per lane. All reads first: one after the other they would cost a wait each.
    constexpr int k_rounds = (k_max_m * k_up_subs + kWarps * 8 - 1) / (kWarps * 8);
    const int eighth = lane & 3;
    const auto block_of = [&](int round) { return (tid >> 2) + round * (kWarps * 8); };
    uint4 in[k_rounds];
#pragma unroll
    for (int i = 0; i < k_rounds; ++i) {
        if (block_of(i) < m * k_up_subs) in[i] = *reinterpret_cast<const uint4*>(x + block_of(i) * 32 + eighth * 8);
    }
    if (warp == 0) {
        compact_unique_warp0<k_up_experts>(idx, m * k_topk, sm.uexp, sm.umask, &sm.nuniq, sm.first_lo_slot, sm.hi_for_lo);
    }
    __syncthreads();

    // A task is one expert and 16 output columns: 16 gate rows and 16 up rows of 2048. A lane has the same 32 columns of 4 rows,
    // so that it reads the inputs once for four products.
    const int cta = static_cast<int>(blockIdx.x), step = static_cast<int>(gridDim.x), tasks = sm.nuniq * k_up_groups;
    if (cta >= tasks) return;
    const int team = warp / k_up_team, half = warp & 1, is_up = (warp >> 1) & 1;
    // Every warp makes the turns of the block's first team, which has the most tasks.
    const int turns = (tasks - 1 - cta) / (k_open * step) + 1;

    // The lanes with bit 0 have their two pairs of rows swapped: then all lanes send the same two of their four sums.
    const int swap = lane & 1;
    const int pair = (lane >> 3) * 2;                      // tiles: rows pair, pair + 8, pair + 1, pair + 9
    const int sb = (lane >> 3) & 3, sub = lane & 7;        // rows: super-block and its sub-block
    uint4* const buf = sm.w[warp];
    // Rows: this lane's sub-block in the first row of either pair of rows. The other row lies k_row_parts further.
    const uint4* const high_a = buf + sb * k_block_parts + swap * (2 * k_row_parts);
    const uint4* const high_b = buf + sb * k_block_parts + (1 - swap) * (2 * k_row_parts);
    const uint4* const low_a = high_a + k_block_parts - 8 + (sub >> 1) * 2;
    const uint4* const low_b = high_b + k_block_parts - 8 + (sub >> 1) * 2;

    struct Raw {
        uint4 v[k_loads];
        uint4 hdr;
    };
    const auto start_of = [&](int task) {
        const int group = task % k_up_groups, strip = split ? group + is_up * k_up_groups : 2 * group + is_up;  // of 16 rows
        const std::size_t row = static_cast<std::size_t>(sm.uexp[task / k_up_groups]) * (2 * k_up_i) + strip * 16;
        return w + row * k_rb + half * (kTiles ? k_up_pieces * k_piece_bytes : k_rb / 2);
    };
    // Rows: the parts of the 4 half rows one after the other; the other halves lie between them.
    int part_at[k_loads];
#pragma unroll
    for (int i = 0; i < k_loads; ++i) {
        const int n = lane + 32 * i;
        part_at[i] = kTiles ? n : n + n / k_row_parts * k_row_parts;
    }
    const int hdr_at = kTiles ? k_parts + lane : ((lane >> 2) & 3) * (2 * k_row_parts) + (lane & 3) * k_block_parts;
    const auto load = [&](const uint8_t* piece) {
        const auto* const p = reinterpret_cast<const uint4*>(piece);
        Raw r;
#pragma unroll
        for (int i = 0; i < k_loads; ++i) {
            if (kTiles || lane + 32 * i < k_parts) r.v[i] = p[part_at[i]];
        }
        if (lane < 16) r.hdr = p[hdr_at];
        return r;
    };

    int task = cta + team * step;
    const uint8_t* from = w;
    Raw cur;
    if (task < tasks) {
        from = start_of(task);
        cur = load(from);
    }

    // The input as int8, while the first weights are on their way.
#pragma unroll 1
    for (int i = 0; i < k_rounds && block_of(i) < m * k_up_subs; ++i) {
        const int t = block_of(i) / k_up_subs, s = block_of(i) % k_up_subs;
        uint2 q;
        const float2 d = quantize_part32_q8(in[i], 0xFu << (lane & ~3), q);
        reinterpret_cast<uint2*>(&sm.x[t][eighth >> 1][s])[eighth & 1] = q;
        if (eighth == 0) sm.xd[t][s] = make_float2(d.x, -d.y);
    }
    __syncthreads();

    int turn = 0;
#pragma unroll 1
    while (true) {
        int used = 0;  // of sm.part
#pragma unroll 1
        for (; turn < turns; ++turn) {
            // Where the sums of this turn's tasks go. All warps of the block find the same, also when there is no room left.
            int to_first = 0, end = used;
#pragma unroll
            for (int o = 0; o < k_open; ++o) {
                const int other = task + (o - team) * step;
                if (o == team) to_first = end;
                if (other < tasks) end += count_tokens(sm.umask[other / k_up_groups]);
            }
            if (end > k_up_sums) break;
            used = end;
            const int next = task + k_open * step;
            if (task < tasks) {
                // Bit t * 8 + k: token t uses this expert as its k-th.
                const uint2 users = *reinterpret_cast<const uint2*>(&sm.umask[task / k_up_groups]);
#pragma unroll 1
                for (int piece = 0; piece < k_up_pieces; ++piece) {
                    Raw after;
                    if (piece + 1 < k_up_pieces) {
                        from += k_piece_bytes;
                        after = load(from);
                    } else if (next < tasks) {
                        from = start_of(next);
                        after = load(from);
                    }

                    // The piece goes through shared memory, where each lane finds its own 4 x 32 weights.
                    uint32_t v[4][8];
                    int row[4];  // among the piece's 16 headers
                    __syncwarp();
                    if (lane < 16) split_scales(cur.hdr, sm.scale[warp][0][lane], sm.scale[warp][1][lane]);
                    if constexpr (kTiles) {
                        // Lane 4 * r + q holds word q of 8 sub-blocks for the rows r and r + 8. In this order the 128-bit writes
                        // (one g) and the 64-bit reads (one q) both meet every bank equally often.
                        const int q0 = lane & 3, to = ((lane >> 2) & 1) * 64 + q0 * 16 + (lane >> 3) * 4;
#pragma unroll
                        for (int g = 0; g < 4; ++g) buf[to + ((g + q0) & 3)] = cur.v[g];
                        __syncwarp();
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4* const p = buf + q * 16 + (lane >> 3) * 4 + (((sub >> 1) + q) & 3);
#pragma unroll
                            for (int o = 0; o < 2; ++o) {
                                const uint2 a = reinterpret_cast<const uint2*>(p + (o ^ swap) * 64)[sub & 1];
                                v[2 * o][q] = a.x & 0x0F0F0F0Fu;
                                v[2 * o][4 + q] = a.x & 0xF0F0F0F0u;  // 16 times the weights
                                v[2 * o + 1][q] = a.y & 0x0F0F0F0Fu;
                                v[2 * o + 1][4 + q] = a.y & 0xF0F0F0F0u;
                            }
                        }
#pragma unroll
                        for (int r = 0; r < 4; ++r) row[r] = pair + ((r >> 1) ^ swap) + 8 * (r & 1);
                    } else {
#pragma unroll
                        for (int i = 0; i < k_loads; ++i) {
                            if (lane + 32 * i < k_parts) buf[lane + 32 * i] = cur.v[i];
                        }
                        __syncwarp();
                        const int low_at = (sub & 1) * 4, high_at = (sub - 4) & 31;  // its bit to bit 4 of each byte
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            row[r] = (r ^ (swap * 2)) * 4 + sb;
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const uint4 l = (r < 2 ? low_a : low_b)[(r & 1) * k_row_parts + h];
                                uint32_t* const to = &v[r][4 * h];
                                to[0] = (l.x >> low_at) & 0x0F0F0F0Fu;
                                to[1] = (l.y >> low_at) & 0x0F0F0F0Fu;
                                to[2] = (l.z >> low_at) & 0x0F0F0F0Fu;
                                to[3] = (l.w >> low_at) & 0x0F0F0F0Fu;
                                if constexpr (kF == ExpertFormat::q5_k) {
                                    const uint4 f = (r < 2 ? high_a : high_b)[(r & 1) * k_row_parts + 1 + h];
                                    to[0] |= rotate_right(f.x, high_at) & 0x10101010u;
                                    to[1] |= rotate_right(f.y, high_at) & 0x10101010u;
                                    to[2] |= rotate_right(f.z, high_at) & 0x10101010u;
                                    to[3] |= rotate_right(f.w, high_at) & 0x10101010u;
                                }
                            }
                        }
                    }
                    float2 d[4];  // weight = d.x * v - d.y
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint4 c = sm.scale[warp][(sub >> 2) & 1][row[r]];
                        // Byte sub & 3 under 0x4B0000 is, as a float, 2^23 more than the byte.
                        const uint32_t byte = 0x7550u + (sub & 3);
                        constexpr float k_2p23 = 8388608.0f;
                        d[r].x = __uint_as_float(c.x) * (__uint_as_float(__byte_perm(c.z, 0x4B000000u, byte)) - k_2p23);
                        d[r].y = __uint_as_float(c.y) * (__uint_as_float(__byte_perm(c.w, 0x4B000000u, byte)) - k_2p23);
                        if (kTiles) d[r].x *= 0.0625f;
                    }

                    const int x_sub = kTiles ? (half * 4 + piece) * 8 + sub : half * 32 + lane;
                    int to = to_first;
#pragma unroll
                    for (int word = 0; word < 2; ++word) {
                        uint32_t left = word ? users.y : users.x;
#pragma unroll 1
                        for (; left != 0u; ++to) {
                            const int at = (31 - __clz(static_cast<int>(left))) & 24, t = word * 4 + (at >> 3);
                            if (piece == 0 && tid % (k_up_team * 32) == 0) {
                                sm.choice[to] = (task % k_up_groups) << 11 | t << 8 | static_cast<int>(left >> at);
                            }
                            left &= (1u << at) - 1u;
                            const uint4 a = sm.x[t][0][x_sub], b = sm.x[t][1][x_sub];
                            const float2 xd = sm.xd[t][x_sub];
                            float acc[4];
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const uint32_t* const q = v[r];
                                int n = kTiles ? 0 : k_float_bias;
                                n = dot_u8s8(q[3], a.w, dot_u8s8(q[2], a.z, dot_u8s8(q[1], a.y, dot_u8s8(q[0], a.x, n))));
                                if constexpr (kTiles) n = n * 16 + k_float_bias;
                                n = dot_u8s8(q[7], b.w, dot_u8s8(q[6], b.z, dot_u8s8(q[5], b.y, dot_u8s8(q[4], b.x, n))));
                                acc[r] = fmaf(d[r].x * xd.x, __int_as_float(n) - 12582912.0f, d[r].y * xd.y);
                            }
                            // Two exchanges leave each lane the sum of one row, then the lanes with the same row add up.
                            const float s0 = acc[0] + __shfl_xor_sync(0xFFFFFFFFu, acc[2], 1);
                            const float s1 = acc[1] + __shfl_xor_sync(0xFFFFFFFFu, acc[3], 1);
                            const int second = (lane >> 1) & 1;
                            float s = (second ? s1 : s0) + __shfl_xor_sync(0xFFFFFFFFu, second ? s0 : s1, 2);
#pragma unroll
                            for (int o = 4; o < (kTiles ? 8 : 32); o <<= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
                            if constexpr (kTiles) {
                                float& sum = sm.part[to][is_up * 16 + pair + swap + 8 * second][half];
                                if ((lane & 4) == 0) sum = piece == 0 ? s : sum + s;
                            } else {
                                if (lane < 4) sm.part[to][is_up * 16 + piece * 4 + 2 * swap + second][half] = s;
                            }
                        }
                    }
                    cur = after;
                }
            }
            task = next;
        }
        __syncthreads();

        // Activation and output of all tasks so far.
#pragma unroll 1
        for (int c = warp; c < used; c += kWarps) {
            const int col = lane & 15, r = split ? lane : 2 * col + (lane >> 4);  // lanes 0-15 gate, 16-31 up
            const float s = sm.part[c][r][0] + sm.part[c][r][1];
            const float up = __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            const int choice = sm.choice[c];
            if (lane < 16) {
                const uint16_t v = f32_to_bf16_bits(swiglu_act<kSoftcap>(s, up, swiglu_limit));
                const int t = (choice >> 8) & 7, place = (choice >> 11) * k_up_cols + col;
#pragma unroll 1
                for (uint32_t ks = choice & 0xFF; ks != 0u; ks &= ks - 1u) {
                    out[static_cast<std::size_t>(t * k_topk + __ffs(static_cast<int>(ks)) - 1) * k_up_i + place] = v;
                }
            }
        }
        if (turn == turns) return;
        __syncthreads();
    }
}

}  // namespace

bool up_kq_sm70(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert, uint16_t* out_bf16,
                const LaunchPolicy& policy, const Shape& shape, const float2* delta_gu, cudaStream_t stream) {
    if (policy.cc < 70 || policy.cc >= 75 || m < 1 || m > k_max_m || delta_gu != nullptr || expert.w13_factor != nullptr ||
        expert.gate_up == GateUpLayout::nongated || shape.act != MoeAct::swiglu ||
        !shape.matches(k_up_h, k_up_i, k_up_experts, k_topk)) {
        return false;
    }
    const auto launch_warps = [&](auto fmt_c, auto tiles_c, auto warps_c) {
        constexpr ExpertFormat k_f = decltype(fmt_c)::value;
        constexpr bool k_tiles = decltype(tiles_c)::value;
        constexpr int k_warps = decltype(warps_c)::value;
        using Smem = UpSmem<k_f, k_tiles, k_warps>;
        const int smem_limit = policy.smem_block_optin_bytes > 0 ? policy.smem_block_optin_bytes : 96 * 1024;
        if (static_cast<int>(sizeof(Smem)) > smem_limit) return false;
        const int blocks = std::min(policy.sms > 0 ? policy.sms : 80, m * k_topk * k_up_groups);
        dispatch_bool(shape.softcap_act, [&](auto soft_c) {
            auto* const kernel = moe_up_kq_sm70_kernel<k_f, k_tiles, decltype(soft_c)::value, k_warps>;
            set_dynamic_smem_once(kernel, sizeof(Smem));
            kernel<<<blocks, k_warps * 32, sizeof(Smem), stream>>>(x_bf16, idx, static_cast<const uint8_t*>(expert.w13), m,
                                                                   expert.gate_up == GateUpLayout::split,
                                                                   shape.swiglu_limit, out_bf16);
            CUDA_CHECK(cudaGetLastError());
        });
        return true;
    };
    // Fewer warps are faster for one token. The sums, and so the bits, are the same.
    const auto launch = [&](auto fmt_c, auto tiles_c) {
        return m == 1 ? launch_warps(fmt_c, tiles_c, std::integral_constant<int, 8>{})
                      : launch_warps(fmt_c, tiles_c, std::integral_constant<int, 12>{});
    };
    using F = ExpertFormat;
    const bool tiles = expert.w13_layout == ExpertLayout::s8tc_16x256;
    if (!tiles && expert.w13_layout != ExpertLayout::row_major) return false;
    if (expert.w13_format == F::q4_k) {
        return tiles ? launch(std::integral_constant<F, F::q4_k>{}, std::true_type{})
                     : launch(std::integral_constant<F, F::q4_k>{}, std::false_type{});
    }
    if (tiles) return false;
    if (expert.w13_format == F::q5_k) return launch(std::integral_constant<F, F::q5_k>{}, std::false_type{});
    return false;
}

}  // namespace seppia::kernels::moe::detail
