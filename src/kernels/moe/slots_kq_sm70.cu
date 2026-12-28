#include "core/cuda_check.h"
#include "kernels/moe/kq_lane_sm70.cuh"
#include "kernels/moe/slots_kq_sm70.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Decode-time experts whose sizes the Qwen4 kernels (up_kq_sm70, down_kq_sm70) do not have: a loop over the slots, no mask of
// tokens and experts. docs/v100/TECHNICAL.md.
namespace seppia::kernels::moe::detail {
namespace {

constexpr int k_threads = 320;
constexpr int k_supers = k_threads / 4;  // gate and up: super-blocks of 256 weights per block, 4 lanes each
constexpr int k_max_slots = 128;
constexpr float k_2p23 = 8388608.0f;

// A lane's 64 weights of a super-block: two sub-blocks, low and high nibbles of the same bytes.
template <ExpertFormat kF>
struct UpRaw {
    uint4 hdr, low[2];
    uint4 high[kF == ExpertFormat::q5_k ? 2 : 1];
};

// Shared memory: x int8 [m][hidden], its step and -step * sum [m][hidden / 32], sums [slots][rows][super-blocks], experts [slots].
template <ExpertFormat kF, bool kSoftcap>
__global__ void __launch_bounds__(k_threads)
moe_up_slots_sm70_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx, const uint8_t* __restrict__ w, int m,
                         int hidden, int inter, int top_k, float swiglu_limit, uint16_t* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t raw[];
    const int tid = static_cast<int>(threadIdx.x), lane4 = tid & 3;
    const int subs = hidden >> 5, supers = hidden >> 8, slots = m * top_k;
    auto* const sx = reinterpret_cast<uint2*>(raw);                         // [m][subs][4]
    auto* const sd = reinterpret_cast<float2*>(sx + m * subs * 4);          // [m][subs]
    auto* const part = reinterpret_cast<float*>(sd + m * subs);             // [slots][k_supers]
    auto* const se = reinterpret_cast<int*>(part + slots * k_supers);       // [slots]

    if (tid < slots) se[tid] = idx[tid];
#pragma unroll 1
    for (int i = tid >> 2; i < m * subs; i += k_supers) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(i) * 32 + lane4 * 8);
        uint2 q;
        const float2 d = quantize_part32_q8(v, 0xFu << (tid & 28), q);
        sx[i * 4 + lane4] = q;
        if (lane4 == 0) sd[i] = make_float2(d.x, -d.y);
    }
    __syncthreads();

    // Rows of this block: gate and up of its columns, alternating.
    const int rows = k_supers / supers, cols = rows / 2;
    const int super = (tid >> 2) % supers, r = (tid >> 2) / supers;
    const int col = static_cast<int>(blockIdx.x) * cols + (r >> 1);
    const std::size_t rb = expert_row_bytes(kF, hidden);
    const std::size_t at = ((r & 1) * inter + col) * rb + super * (rb / supers);
    const bool mine = col < inter;
    const auto next_slot = [&](int s) {
        while (s < slots && se[s] < 0) ++s;
        return s;
    };
    const auto load = [&](int s) {
        UpRaw<kF> o;
        const auto* const p = reinterpret_cast<const uint4*>(w + static_cast<std::size_t>(se[s]) * (2 * inter) * rb + at);
        constexpr int k_low = kF == ExpertFormat::q5_k ? 3 : 1;
        o.hdr = p[0];
        o.low[0] = p[k_low + 2 * lane4];
        o.low[1] = p[k_low + 2 * lane4 + 1];
        if constexpr (kF == ExpertFormat::q5_k) {
            o.high[0] = p[1];
            o.high[1] = p[2];
        }
        return o;
    };
    int s0 = next_slot(0), s1 = s0 < slots ? next_slot(s0 + 1) : slots, s2 = slots;
    UpRaw<kF> cur, next, after;
    if (mine && s0 < slots) cur = load(s0);
    if (mine && s1 < slots) next = load(s1);
#pragma unroll 1
    while (s0 < slots) {
        s2 = s1 < slots ? next_slot(s1 + 1) : slots;
        if (mine && s2 < slots) after = load(s2);
        float acc = 0.0f;
        if (mine) {
            const int t = s0 / top_k;
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&cur.hdr.x));
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int sub = lane4 * 2 + half, xi = t * subs + super * 8 + sub;
                const auto* const xq = reinterpret_cast<const uint4*>(sx + xi * 4);
                int n = k_float_bias;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 l = cur.low[h], v = xq[h];
                    uint32_t q[4] = {(l.x >> (4 * half)) & 0x0F0F0F0Fu, (l.y >> (4 * half)) & 0x0F0F0F0Fu,
                                     (l.z >> (4 * half)) & 0x0F0F0F0Fu, (l.w >> (4 * half)) & 0x0F0F0F0Fu};
                    if constexpr (kF == ExpertFormat::q5_k) {
                        const int sh = (sub - 4) & 31;  // its bit to bit 4 of each byte
                        q[0] |= rotate_right(cur.high[h].x, sh) & 0x10101010u;
                        q[1] |= rotate_right(cur.high[h].y, sh) & 0x10101010u;
                        q[2] |= rotate_right(cur.high[h].z, sh) & 0x10101010u;
                        q[3] |= rotate_right(cur.high[h].w, sh) & 0x10101010u;
                    }
                    n = dot_u8s8(q[3], v.w, dot_u8s8(q[2], v.z, dot_u8s8(q[1], v.y, dot_u8s8(q[0], v.x, n))));
                }
                float dw, dl;
                decode_q4k_subblock(cur.hdr, sub, dm, dw, dl);
                const float2 xd = sd[xi];
                acc += fmaf(dw * xd.x, __int_as_float(n) - 12582912.0f, dl * xd.y);
            }
        }
        const uint32_t four = 0xFu << (tid & 28);
        acc += __shfl_xor_sync(four, acc, 2);
        acc += __shfl_xor_sync(four, acc, 1);
        if (lane4 == 0) part[s0 * k_supers + (tid >> 2)] = acc;
        s0 = s1;
        s1 = s2;
        cur = next;
        next = after;
    }
    __syncthreads();

#pragma unroll 1
    for (int i = tid; i < slots * cols; i += k_threads) {
        const int s = i / cols, c = i % cols, to = static_cast<int>(blockIdx.x) * cols + c;
        if (se[s] < 0 || to >= inter) continue;
        const float* const p = part + s * k_supers + 2 * c * supers;
        float gate = 0.0f, up = 0.0f;
#pragma unroll 1
        for (int b = 0; b < supers; ++b) {
            gate += p[b];
            up += p[supers + b];
        }
        out[static_cast<std::size_t>(s) * inter + to] = f32_to_bf16_bits(swiglu_act<kSoftcap>(gate, up, swiglu_limit));
    }
}

// A lane's 32 weights of a row and the activations for them.
template <ExpertFormat kF>
struct DownRaw;

template <>
struct DownRaw<ExpertFormat::q5_1> {
    static constexpr int k_bytes = 24;
    static constexpr float k_bias = k_2p23;
    uint2 w[3];  // scale and offset (f16), high bits, 32 low nibbles
    uint4 x[4];

    __device__ __forceinline__ void fetch(const uint8_t* row, int b) {
#pragma unroll
        for (int i = 0; i < 3; ++i) w[i] = reinterpret_cast<const uint2*>(row + b * k_bytes)[i];
    }
    __device__ __forceinline__ float2 step(int) const { return __half22float2(*reinterpret_cast<const __half2*>(&w[0].x)); }
    __device__ __forceinline__ uint32_t code4(int i, int) const {
        const uint32_t low[4] = {w[1].x, w[1].y, w[2].x, w[2].y};
        const uint32_t bits = ((w[0].y >> (4 * i)) & 0xFu) * 0x00204081u & 0x01010101u;
        return ((low[i & 3] >> (i & 4)) & 0x0F0F0F0Fu) | bits << 4;
    }
};

template <>
struct DownRaw<ExpertFormat::q8_0> {
    static constexpr int k_bytes = 34;
    static constexpr float k_bias = k_2p23 + 128.0f;
    uint32_t w[9];  // f16 scale and 32 int8; a block with an odd number starts in the middle of a word
    uint4 x[4];

    __device__ __forceinline__ void fetch(const uint8_t* row, int b) {
#pragma unroll
        for (int i = 0; i < 9; ++i) w[i] = reinterpret_cast<const uint32_t*>(row + b * k_bytes - 2 * (b & 1))[i];
    }
    __device__ __forceinline__ float2 step(int b) const {
        const uint32_t bits = w[0] >> (16 * (b & 1));
        return make_float2(__half22float2(*reinterpret_cast<const __half2*>(&bits)).x, 0.0f);
    }
    __device__ __forceinline__ uint32_t code4(int i, int b) const {
        return __funnelshift_rc(w[i], w[i + 1], 16 + 16 * (b & 1)) ^ 0x80808080u;
    }
};

// In f32: the activations keep all their bits, and need no pass of their own to be rounded.
template <ExpertFormat kF>
__global__ void __launch_bounds__(k_threads)
moe_down_slots_sm70_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ idx, const float* __restrict__ wts,
                           const uint8_t* __restrict__ w, int m, int hidden, int inter, int top_k, float* __restrict__ out) {
    __shared__ float part[k_max_m][k_threads];
    __shared__ int se[k_max_slots];
    __shared__ float swt[k_max_slots];
    const int tid = static_cast<int>(threadIdx.x), slots = m * top_k;
#pragma unroll 1
    for (int t = 0; t < m; ++t) part[t][tid] = 0.0f;
    if (tid < slots) {
        se[tid] = idx[tid];
        swt[tid] = wts[tid];
    }
    __syncthreads();

    const int blocks = inter >> 5, rows = k_threads / blocks;
    const int b = tid % blocks, row = static_cast<int>(blockIdx.x) * rows + tid / blocks;
    const std::size_t rb = static_cast<std::size_t>(blocks) * DownRaw<kF>::k_bytes;
    const auto next_slot = [&](int s) {
        while (s < slots && se[s] < 0) ++s;
        return s;
    };
    const auto load = [&](int s) {
        DownRaw<kF> o;
        o.fetch(w + (static_cast<std::size_t>(se[s]) * hidden + row) * rb, b);
        const auto* const a = reinterpret_cast<const uint4*>(act + static_cast<std::size_t>(s) * inter + b * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) o.x[i] = a[i];
        return o;
    };
    if (row < hidden) {
        int s0 = next_slot(0), s1 = s0 < slots ? next_slot(s0 + 1) : slots;
        DownRaw<kF> cur, next;
        if (s0 < slots) cur = load(s0);
#pragma unroll 1
        while (s0 < slots) {
            if (s1 < slots) next = load(s1);
            const float2 dm = cur.step(b);
            float sum = 0.0f, sum_x = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t q = cur.code4(i, b);
                const uint4 v = cur.x[i >> 1];
                const uint32_t xa = i & 1 ? v.z : v.x, xb = i & 1 ? v.w : v.y;
                const float xf[4] = {__uint_as_float(xa << 16), __uint_as_float(xa & 0xFFFF0000u), __uint_as_float(xb << 16),
                                     __uint_as_float(xb & 0xFFFF0000u)};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // A byte under 0x4B0000 is, as a float, 2^23 more than the byte.
                    sum = fmaf(__uint_as_float(__byte_perm(q, 0x4B000000u, 0x7550u + j)) - DownRaw<kF>::k_bias, xf[j], sum);
                    if constexpr (kF == ExpertFormat::q5_1) sum_x += xf[j];
                }
            }
            float& acc = part[s0 / top_k][tid];
            acc = fmaf(swt[s0], kF == ExpertFormat::q5_1 ? fmaf(dm.x, sum, dm.y * sum_x) : dm.x * sum, acc);
            s0 = s1;
            if (s1 < slots) s1 = next_slot(s1 + 1);
            cur = next;
        }
    }
    __syncthreads();
    if (tid < m * rows) {
        const int t = tid / rows, r = tid % rows, to = static_cast<int>(blockIdx.x) * rows + r;
        if (to < hidden) {
            float sum = 0.0f;
#pragma unroll 1
            for (int i = 0; i < blocks; ++i) sum += part[t][r * blocks + i];
            out[static_cast<std::size_t>(t) * hidden + to] = round_bf16(sum);
        }
    }
}

// A shape is taken for every number of tokens or for none: else the bits of a token would depend on its batch.
bool on_sm70(const LaunchPolicy& policy, int m, const Shape& shape) {
    return policy.cc >= 70 && policy.cc < 75 && m >= 1 && m <= k_max_m && k_max_m * shape.top_k <= k_max_slots;
}

}  // namespace

bool up_slots_sm70(const uint16_t* x_bf16, int m, const int32_t* idx, const Expert& expert, uint16_t* out_bf16,
                   const LaunchPolicy& policy, const Shape& shape, const float2* delta_gu, cudaStream_t stream) {
    const int supers = shape.hidden / 256;
    if (!on_sm70(policy, m, shape) || delta_gu != nullptr || expert.w13_factor != nullptr ||
        expert.w13_layout != ExpertLayout::row_major || expert.gate_up != GateUpLayout::split || shape.act != MoeAct::swiglu ||
        shape.hidden % 256 != 0 || supers == 0 || k_supers % (2 * supers) != 0) {
        return false;
    }
    const int cols = k_supers / supers / 2;
    const std::size_t per_token = shape.hidden + shape.hidden / 32 * sizeof(float2) +
                                  static_cast<std::size_t>(shape.top_k) * (k_supers * sizeof(float) + sizeof(int));
    if (k_max_m * per_token > 96 * 1024) return false;
    const std::size_t smem = m * per_token;
    const auto launch = [&](auto fmt_c) {
        dispatch_bool(shape.softcap_act, [&](auto soft_c) {
            auto* const kernel = moe_up_slots_sm70_kernel<decltype(fmt_c)::value, decltype(soft_c)::value>;
            set_dynamic_smem_once(kernel, 96 * 1024);
            kernel<<<(shape.inter + cols - 1) / cols, k_threads, smem, stream>>>(
                x_bf16, idx, static_cast<const uint8_t*>(expert.w13), m, shape.hidden, shape.inter, shape.top_k,
                shape.swiglu_limit, out_bf16);
            CUDA_CHECK(cudaGetLastError());
        });
        return true;
    };
    if (expert.w13_format == ExpertFormat::q4_k) return launch(std::integral_constant<ExpertFormat, ExpertFormat::q4_k>{});
    if (expert.w13_format == ExpertFormat::q5_k) return launch(std::integral_constant<ExpertFormat, ExpertFormat::q5_k>{});
    return false;
}

bool down_slots_sm70(const uint16_t* act_bf16, int m, const int32_t* idx, const float* wts, const Expert& expert,
                     const float* conv_w, float* out_f32, const LaunchPolicy& policy, const Shape& shape, cudaStream_t stream) {
    const int blocks = shape.inter / 32;
    if (!on_sm70(policy, m, shape) || conv_w != nullptr || expert.w2_factor != nullptr ||
        expert.w2_layout != ExpertLayout::row_major || shape.inter % 64 != 0 ||
        blocks == 0 || k_threads % blocks != 0 || k_max_m > blocks) {
        return false;
    }
    const int rows = k_threads / blocks;
    const auto launch = [&](auto fmt_c) {
        moe_down_slots_sm70_kernel<decltype(fmt_c)::value><<<(shape.hidden + rows - 1) / rows, k_threads, 0, stream>>>(
            act_bf16, idx, wts, static_cast<const uint8_t*>(expert.w2), m, shape.hidden, shape.inter, shape.top_k, out_f32);
        CUDA_CHECK(cudaGetLastError());
        return true;
    };
    if (expert.w2_format == ExpertFormat::q5_1) return launch(std::integral_constant<ExpertFormat, ExpertFormat::q5_1>{});
    if (expert.w2_format == ExpertFormat::q8_0) return launch(std::integral_constant<ExpertFormat, ExpertFormat::q8_0>{});
    return false;
}

}  // namespace seppia::kernels::moe::detail
