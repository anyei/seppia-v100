#include "kernels/moe/mxfp4_decode_sm70.h"

#include "core/convert.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_rows = 256;   // rows per block: 8 of each lane, one 32-bit read per column
constexpr int k_halves = 2;   // parts of an expert, by groups of 32 inner values
constexpr int k_ahead = 8;    // columns read together: the kernel waits for memory, not for its sums
constexpr int k_groups = 8;   // groups a warp keeps the activations of

// Twice the 8 values of a 32-bit piece of a column, as floats, each times a, added to g.
__device__ __forceinline__ void add_column(uint32_t q, float a, float (&g)[8]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t n = h == 0 ? q : q >> 16, sel = n & 0x7777u;
        // 0 1 2 3 4 6 8 12: the two upper bytes of the floats, and the sign.
        const uint32_t hi = __byte_perm(0x40403F00u, 0x41414040u, sel) | __byte_perm(0u, 0x80808080u, (n & 0x8888u) >> 1);
        const uint32_t lo = __byte_perm(0x40008000u, 0x4000C080u, sel);
        const uint32_t p = __byte_perm(lo, hi, 0x5140u), r = __byte_perm(lo, hi, 0x7362u);
        g[h * 4 + 0] = fmaf(a, __uint_as_float(p << 16), g[h * 4 + 0]);
        g[h * 4 + 1] = fmaf(a, __uint_as_float(p & 0xFFFF0000u), g[h * 4 + 1]);
        g[h * 4 + 2] = fmaf(a, __uint_as_float(r << 16), g[h * 4 + 2]);
        g[h * 4 + 3] = fmaf(a, __uint_as_float(r & 0xFFFF0000u), g[h * 4 + 3]);
    }
}

// Block (rows, token * parts + part), part = expert of the token * 2 + half. The last block of a token's rows adds the parts up.
__global__ void __launch_bounds__(256, 4)
mxfp4_down_col_sm70_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx, const float* __restrict__ wts,
                           const uint8_t* __restrict__ w, int hidden, int inter, int top_k, float* __restrict__ out,
                           float* __restrict__ partials, uint32_t* __restrict__ counters) {
    __shared__ float s_red[8][k_rows];
    __shared__ uint32_t s_last;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int parts = top_k * k_halves, token = static_cast<int>(blockIdx.y) / parts, part = static_cast<int>(blockIdx.y) % parts;
    const int slot = token * top_k + part / k_halves, d_tile = static_cast<int>(blockIdx.x), d0 = d_tile * k_rows;
    const int n_groups = inter >> 5, half = n_groups / k_halves;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * sizeof(BlockMXFP4);
    const int e = idx[slot];

    float t[8] = {};
    if (e >= 0) {
        const uint8_t* const w_e = w + static_cast<std::size_t>(e) * n_groups * group_bytes;
        const uint16_t* const a_row = act + static_cast<std::size_t>(slot) * inter + lane;
        const int beg = (part % k_halves) * half + warp, end = (part % k_halves) * half + half;
#pragma unroll 1
        for (int g0 = beg; g0 < end; g0 += 8 * k_groups) {
            uint16_t bits[k_groups];
#pragma unroll
            for (int i = 0; i < k_groups; ++i) bits[i] = g0 + i * 8 < end ? a_row[(g0 + i * 8) * 32] : 0;
#pragma unroll 1
            for (int i = 0; i < k_groups; ++i) {
                const uint32_t b = bits[0];
#pragma unroll
                for (int j = 0; j + 1 < k_groups; ++j) bits[j] = bits[j + 1];
                uint32_t nz = __ballot_sync(0xFFFFFFFFu, (b & 0x7FFFu) != 0u);
                if (nz == 0u) continue;
                const float a = __uint_as_float(b << 16);
                const uint8_t* const w_g = w_e + static_cast<std::size_t>(g0 + i * 8) * group_bytes;
                const uint2 sc = *reinterpret_cast<const uint2*>(w_g + d0 + lane * 8);
                const uint8_t* const col = w_g + hidden + (d0 >> 1) + lane * 4;
                float g[8] = {};
#pragma unroll 1
                while (nz != 0u) {
                    uint32_t q[k_ahead];
                    float ak[k_ahead];
#pragma unroll
                    for (int c = 0; c < k_ahead; ++c) {  // past the last column: k = -1, a zero for a, any column
                        const int k = __ffs(static_cast<int>(nz)) - 1;
                        nz &= nz - 1u;
                        ak[c] = k >= 0 ? __shfl_sync(0xFFFFFFFFu, a, k & 31) : 0.0f;
                        q[c] = k >= 0 ? *reinterpret_cast<const uint32_t*>(col + static_cast<std::size_t>(k) * (hidden >> 1)) : 0u;
                    }
#pragma unroll
                    for (int c = 0; c < k_ahead; ++c) add_column(q[c], ak[c], g);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    t[r] = fmaf(g[r], seppia::ue8m0_to_f32_half(static_cast<uint8_t>((r < 4 ? sc.x : sc.y) >> ((r & 3) * 8))), t[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) s_red[warp][lane * 8 + r] = t[r];
    __syncthreads();

    float* const mine = partials + (static_cast<std::size_t>(token) * hidden + d0) * parts + tid;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += s_red[i][tid];
    __stcg(mine + static_cast<std::size_t>(part) * k_rows, e >= 0 ? sum * wts[slot] : 0.0f);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t* const count = counters + token * static_cast<int>(gridDim.x) + d_tile;
        s_last = atomicAdd(count, 1u) == static_cast<uint32_t>(parts - 1) ? 1u : 0u;
        if (s_last != 0u) *count = 0u;
    }
    __syncthreads();
    if (s_last == 0u) return;
    __threadfence();
    sum = 0.0f;
#pragma unroll 4
    for (int p = 0; p < parts; ++p) sum += __ldcg(mine + static_cast<std::size_t>(p) * k_rows);
    out[static_cast<std::size_t>(token) * hidden + d0 + tid] = sum;
}

}  // namespace

bool down_mxfp4_col_sm70(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts, const uint8_t* w, float* out_f32,
                         const Workspace& ws, const LaunchPolicy& policy, cudaStream_t stream, const Shape& shape) {
    if (policy.cc < 70 || policy.cc >= 80 || shape.hidden % k_rows != 0 || shape.inter % 512 != 0 || shape.top_k < 2) return false;
    const int tiles = shape.hidden / k_rows, parts = shape.top_k * k_halves;
    if (ws.scratch == nullptr || ws.counters == nullptr ||
        ws.scratch_bytes < static_cast<std::size_t>(m) * parts * shape.hidden * sizeof(float) ||
        ws.counter_bytes < static_cast<std::size_t>(m) * tiles * sizeof(uint32_t)) {
        return false;
    }
    mxfp4_down_col_sm70_kernel<<<dim3(static_cast<unsigned>(tiles), static_cast<unsigned>(m * parts)), 256, 0, stream>>>(
        act_bf16, idx, wts, w, shape.hidden, shape.inter, shape.top_k, out_f32, static_cast<float*>(ws.scratch), ws.counters);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

}  // namespace seppia::kernels::moe::detail
