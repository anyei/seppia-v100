#include "kernels/moe/mxfp4_decode_sm70.h"

#include "core/convert.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cstddef>
#include <cstdint>

// Up matrices of MXFP4 experts with 768 or 1,536 inputs, for writing on a V100.
//
// A warp computes 32 inner values of one expert for one token. Lane b < 24 has input group b (32 values) and reads that group of every row.
// The inputs are 16-bit integers times a scale of their group (largest value: 32,767), a weight is an integer of -12 to 12 times the scale of
// its block. So a group's sum is exact in 32 bits: two dp4a for four weights, one for the upper and one for the lower byte of the inputs.
// With 1,536 inputs two warps share 32 inner values, 24 groups each, and their two sums are added at the end.
// All blocks do the same whatever else is computed: a token gets the same bits alone and in any batch.
namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_groups = 24;  // of 32 inputs, per warp
constexpr int k_part_bytes = k_groups * static_cast<int>(sizeof(BlockMXFP4));
constexpr int k_warps = 4;  // per block
constexpr int k_ahead = 4;  // rows read together
static_assert(k_part_bytes % 4 == 0);

// The instruction itself: __byte_perm clears bit 3 of every selector. With bit 3 set a byte becomes 0 here (the sign of a byte below 128).
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t selectors) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(selectors));
    return r;
}

// 2^(e - 127) of the scale byte e, without a branch. The lowest bit is set so that e = 255 is "not a number", as the format wants (without it:
// infinity, which the limit of the activation would hide). For 1 to 254 that is a relative error of 1.2e-7; 0 gives about zero.
__device__ __forceinline__ float block_scale(uint32_t e) {
    return __uint_as_float(((e & 0xFFu) << 23) | 1u);
}

// Weights + 12 of the four codes in the lower 16 bits: 0 1 2 3 4 6 8 12, bit 3 is the sign. flipped: the codes with the other sign.
__device__ __forceinline__ uint32_t weights_plus_12(uint32_t codes, uint32_t flipped) {
    return prmt(0x0F0E0D0Cu, 0x18141210u, codes) | prmt(0x090A0B0Cu, 0x00040608u, flipped);
}

// Block (inner values, token * top_k + expert of the token).
template <int Parts>
__global__ void __launch_bounds__(k_warps * 32, 5)
mxfp4_up_sm70_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx, const uint8_t* __restrict__ w, int inter, int top_k,
                     uint16_t* __restrict__ out, float act_clamp) {
    static_assert(k_warps % Parts == 0);
    constexpr int k_hidden = Parts * k_groups * 32, k_row_bytes = Parts * k_part_bytes, k_row_sets = k_warps / Parts;
    const int slot = static_cast<int>(blockIdx.y), warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int e = idx[slot];
    if (e < 0) return;
    const bool has_group = lane < k_groups;
    const int part = warp % Parts, b = part * k_groups + (has_group ? lane : 0);
    const int row0 = (static_cast<int>(blockIdx.x) * k_row_sets + warp / Parts) * 32;

    const auto* const xb = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(slot / top_k) * k_hidden + b * 32);
    uint32_t xw[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 v = __ldg(xb + i);
        xw[i * 4] = v.x;
        xw[i * 4 + 1] = v.y;
        xw[i * 4 + 2] = v.z;
        xw[i * 4 + 3] = v.w;
    }
    float top = 0.0f, bad = 0.0f;  // bad: not a number if an input is infinite or not a number
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float p = __uint_as_float(xw[i] << 16), q = __uint_as_float(xw[i] & 0xFFFF0000u);
        top = fmaxf(top, fmaxf(fabsf(p), fabsf(q)));
        bad += p * 0.0f + q * 0.0f;
    }
    const float inv = top > 1e-30f ? 32767.0f / top : 0.0f, scale = has_group ? top * (0.5f / 32767.0f) + bad : 0.0f;  // half: a weight is twice its value
    int hi[8], sum = 0;
    uint32_t lo[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {  // a byte has the codes of inputs k and 16 + k: 16 bits those of 2 i, 16 + 2 i, 2 i + 1, 17 + 2 i
        const int q0 = __float2int_rn(__uint_as_float(xw[i] << 16) * inv), q1 = __float2int_rn(__uint_as_float(xw[i] & 0xFFFF0000u) * inv);
        const int q2 = __float2int_rn(__uint_as_float(xw[i + 8] << 16) * inv), q3 = __float2int_rn(__uint_as_float(xw[i + 8] & 0xFFFF0000u) * inv);
        sum += q0 + q1 + q2 + q3;
        const uint32_t a = (static_cast<uint32_t>(q0) & 0xFFFFu) | (static_cast<uint32_t>(q1) << 16);
        const uint32_t c = (static_cast<uint32_t>(q2) & 0xFFFFu) | (static_cast<uint32_t>(q3) << 16);
        lo[i] = __byte_perm(a, c, 0x6240u);
        hi[i] = static_cast<int>(__byte_perm(a, c, 0x7351u));
    }
    sum *= 12;

    const std::size_t at = (static_cast<std::size_t>(e) * inter + row0) * k_row_bytes + b * sizeof(BlockMXFP4);
    const auto* src = reinterpret_cast<const uint32_t*>(w + (at & ~std::size_t{3}));
    const unsigned shift = (b & 3) * 8;  // 17 b mod 4
    float acc[32];
#pragma unroll
    for (int r0 = 0; r0 < 32; r0 += k_ahead) {
        uint32_t v[k_ahead][5];
#pragma unroll
        for (int i = 0; i < k_ahead * 5; ++i) v[i / 5][i % 5] = __ldg(src + (r0 + i / 5) * (k_row_bytes / 4) + i % 5);
#pragma unroll
        for (int i = 0; i < k_ahead; ++i) {
            int up = 0;
            uint32_t low = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t n = __funnelshift_rc(v[i][j], v[i][j + 1], shift + 8), f = n ^ 0x88888888u;
                const uint32_t u0 = weights_plus_12(n, f), u1 = weights_plus_12(n >> 16, f >> 16);
                up = __dp4a(static_cast<int>(u0), hi[j * 2], up);
                up = __dp4a(static_cast<int>(u1), hi[j * 2 + 1], up);
                low = __dp4a(u0, lo[j * 2], low);
                low = __dp4a(u1, lo[j * 2 + 1], low);
            }
            const float s = static_cast<float>(up * 256 + static_cast<int>(low) - sum) * scale;
            acc[r0 + i] = s * block_scale(v[i][0] >> shift);
        }
    }
    // Every lane adds up one row: in each step two lanes swap half of their rows.
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        const bool upper = (lane & step) != 0;
#pragma unroll
        for (int i = 0; i < step; ++i) {
            const float keep = upper ? acc[i + step] : acc[i], give = upper ? acc[i] : acc[i + step];
            acc[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, give, step);
        }
    }
    float total = acc[0];
    if constexpr (Parts > 1) {
        __shared__ float sums[k_warps * 32];
        sums[warp * 32 + lane] = total;
        __syncthreads();
        if (part != 0) return;
#pragma unroll
        for (int i = 1; i < Parts; ++i) total += sums[(warp + i) * 32 + lane];
    }
    out[static_cast<std::size_t>(slot) * inter + row0 + lane] = eval_up_act_bf16<UpActMode::nongated_sqrelu_tanh>(total, 0.0f, 0.0f, act_clamp);
}

template <int Parts>
void launch(const uint16_t* x, int m, const int32_t* idx, const uint8_t* w, uint16_t* out, cudaStream_t stream, const Shape& shape) {
    mxfp4_up_sm70_kernel<Parts><<<dim3(static_cast<unsigned>(shape.inter / (k_warps / Parts * 32)), static_cast<unsigned>(m * shape.top_k)),
                                  k_warps * 32, 0, stream>>>(x, idx, w, shape.inter, shape.top_k, out, shape.act_clamp);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

bool up_mxfp4_sm70(const uint16_t* x_bf16, int m, const int32_t* idx, const uint8_t* w, uint16_t* out_bf16, const LaunchPolicy& policy,
                   cudaStream_t stream, const Shape& shape) {
    if (policy.cc < 70 || policy.cc >= 80 || shape.inter % (k_warps * 32) != 0) return false;
    if (shape.hidden == k_groups * 32) {
        launch<1>(x_bf16, m, idx, w, out_bf16, stream, shape);
    } else if (shape.hidden == 2 * k_groups * 32) {
        launch<2>(x_bf16, m, idx, w, out_bf16, stream, shape);
    } else {
        return false;
    }
    return true;
}

}  // namespace seppia::kernels::moe::detail
