#include "kernels/norm/mhc.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::norm::mhc {
namespace {

constexpr int k_max_hc = 4;
constexpr int k_mix_threads = 128;
constexpr int k_vec_threads = 256;

__host__ __device__ constexpr int mix_rows(int hc_count) noexcept { return 2 * hc_count + hc_count * hc_count; }

// A token's work is cut into fixed parts: for every row of the mixing matrix, and for the token's sum of squares (the row after the
// last), one part per copy of the hidden state. A block takes one part or many; the sum of a part does not depend on that.
template <class W>
__global__ void __launch_bounds__(k_mix_threads)
mhc_mix_parts_kernel(const __nv_bfloat16* __restrict__ x, const W* __restrict__ fn, float* __restrict__ parts, int total, int per_block,
                     int parts_per_token, int hidden, int hc_count) {
    __shared__ float sm_red[k_mix_threads / 32];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int first = static_cast<int>(blockIdx.x) * per_block, vec_n = hidden >> 3;
#pragma unroll 1
    for (int u = first; u < min(total, first + per_block); ++u) {
        const int tok = u / parts_per_token, k = u - tok * parts_per_token, row = k / hc_count, copy = k - row * hc_count;
        const auto* x4 = reinterpret_cast<const uint4*>(x + (static_cast<std::size_t>(tok) * hc_count + copy) * hidden);
        const auto* w4 = reinterpret_cast<const uint4*>(fn + (static_cast<std::size_t>(row) * hc_count + copy) * hidden);
        const bool is_sq = row == mix_rows(hc_count);
        float sum = 0.0f;
#pragma unroll 1
        for (int i = tid; i < vec_n; i += k_mix_threads) {
            float xf[8], wf[8];
            unpack_bf16x8(__ldg(x4 + i), xf);
            if (is_sq) {
#pragma unroll
                for (int j = 0; j < 8; ++j) wf[j] = xf[j];
            } else if constexpr (std::is_same_v<W, float>) {
                *reinterpret_cast<uint4*>(wf) = __ldg(w4 + 2 * i);
                *reinterpret_cast<uint4*>(wf + 4) = __ldg(w4 + 2 * i + 1);
            } else {
                unpack_bf16x8(__ldg(w4 + i), wf);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(xf[j], wf[j], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) sm_red[warp] = sum;
        __syncthreads();
        if (tid == 0) {
            float all = sm_red[0];
#pragma unroll
            for (int w = 1; w < k_mix_threads / 32; ++w) all += sm_red[w];
            parts[u] = all;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(32)
mhc_finish_mixes_kernel(const float* __restrict__ parts, const float* __restrict__ alpha, const float* __restrict__ bias,
                        float* __restrict__ pre_out, float* __restrict__ post_out, float* __restrict__ comb_out, int parts_per_token,
                        int hidden, int hc_count, int sinkhorn_iters, float rms_eps, float sinkhorn_eps) {
    const int tok = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x);
    const float* const mine = parts + static_cast<std::size_t>(tok) * parts_per_token;
    const auto row_sum = [&](int row) {
        float v = 0.0f;
        for (int k = 0; k < hc_count; ++k) v += __ldg(mine + row * hc_count + k);
        return v;
    };
    const float rsqrt_rms = rsqrtf(row_sum(mix_rows(hc_count)) / static_cast<float>(hc_count * hidden) + rms_eps);
    const auto proj = [&](int o) {
        return fmaf(row_sum(o) * rsqrt_rms, alpha != nullptr ? alpha[o] : 1.0f, bias != nullptr ? bias[o] : 0.0f);
    };
    if (lane < hc_count) {
        pre_out[static_cast<std::size_t>(tok) * hc_count + lane] = sigmoid_f32(proj(lane)) + sinkhorn_eps;
        post_out[static_cast<std::size_t>(tok) * hc_count + lane] = 2.0f * sigmoid_f32(proj(hc_count + lane));
    }
    const int mat_n = hc_count * hc_count;
    if (lane >= mat_n) return;
    const int r = lane / hc_count, c = lane - r * hc_count;
    const unsigned active = (1u << mat_n) - 1u;
    const auto over_row = [&](float v) {
        float sum = 0.0f;
        for (int j = 0; j < hc_count; ++j) sum += __shfl_sync(active, v, r * hc_count + j);
        return sum;
    };
    const auto over_col = [&](float v) {
        float sum = 0.0f;
        for (int i = 0; i < hc_count; ++i) sum += __shfl_sync(active, v, i * hc_count + c);
        return sum;
    };
    float val = proj(2 * hc_count + lane);
    float rmax = val;
    for (int j = 0; j < hc_count; ++j) rmax = fmaxf(rmax, __shfl_sync(active, val, r * hc_count + j));
    val = expf(val - rmax);
    const float rsum = over_row(val);
    val = (rsum > 0.0f ? (val / rsum) : 0.0f) + sinkhorn_eps;
    val = val / (over_col(val) + sinkhorn_eps);
    for (int it = 1; it < sinkhorn_iters; ++it) {
        val = val / (over_row(val) + sinkhorn_eps);
        val = val / (over_col(val) + sinkhorn_eps);
    }
    comb_out[static_cast<std::size_t>(tok) * mat_n + lane] = val;
}

__global__ void __launch_bounds__(k_vec_threads)
mhc_pre_collapse_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ pre,
                        __nv_bfloat16* __restrict__ out, int tokens, int hidden, int hc_count) {
    const int tok = static_cast<int>(blockIdx.y);
    const int vec_col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || vec_col >= vec_n) return;

    const float* pm = pre + static_cast<std::size_t>(tok) * hc_count;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::size_t base_vec =
        static_cast<std::size_t>(tok) * static_cast<std::size_t>(hc_count) * vec_n;
    const auto* x4 = reinterpret_cast<const uint4*>(x);
    for (int s = 0; s < hc_count; ++s) {
        const float w = pm[s];
        float xf[8];
        unpack_bf16x8(x4[base_vec + static_cast<std::size_t>(s) * vec_n + vec_col], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, xf[j], acc[j]);
    }
    auto* o4 = reinterpret_cast<uint4*>(out);
    o4[static_cast<std::size_t>(tok) * vec_n + vec_col] =
        make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                   pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

template <int Hc>
__global__ void __launch_bounds__(k_vec_threads)
mhc_post_expand_kernel(const __nv_bfloat16* __restrict__ sub, const __nv_bfloat16* __restrict__ res,
                       const float* __restrict__ post, const float* __restrict__ comb,
                       __nv_bfloat16* __restrict__ out, int tokens, int hidden) {
    const int tok = static_cast<int>(blockIdx.y);
    const int vec_col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || vec_col >= vec_n) return;

    const auto* sub4 = reinterpret_cast<const uint4*>(sub);
    const auto* res4 = reinterpret_cast<const uint4*>(res);
    auto* out4 = reinterpret_cast<uint4*>(out);

    float sf[8];
    unpack_bf16x8(sub4[static_cast<std::size_t>(tok) * vec_n + vec_col], sf);

    float rf[Hc][8];
    const std::size_t base_vec =
        static_cast<std::size_t>(tok) * static_cast<std::size_t>(Hc) * vec_n;
#pragma unroll
    for (int r = 0; r < Hc; ++r) {
        unpack_bf16x8(res4[base_vec + static_cast<std::size_t>(r) * vec_n + vec_col], rf[r]);
    }

    const float* pm = post + static_cast<std::size_t>(tok) * Hc;
    const float* cm = comb + static_cast<std::size_t>(tok) * (Hc * Hc);
#pragma unroll
    for (int c = 0; c < Hc; ++c) {
        const float pw = pm[c];
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = pw * sf[j];
#pragma unroll
        for (int r = 0; r < Hc; ++r) {
            const float cw = cm[r * Hc + c];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(cw, rf[r][j], acc[j]);
        }
        out4[base_vec + static_cast<std::size_t>(c) * vec_n + vec_col] =
            make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                       pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
mhc_pre_collapse_carried_kernel(const __nv_bfloat16* __restrict__ res, const float* __restrict__ comb, const float* __restrict__ pre,
                                __nv_bfloat16* __restrict__ out, int tokens, int hidden, int hc) {
    const int tok = static_cast<int>(blockIdx.y), col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || col >= vec_n) return;
    const uint4* const x = reinterpret_cast<const uint4*>(res) + static_cast<std::size_t>(tok) * hc * vec_n + col;
    float acc[8] = {};
    for (int r = 0; r < hc; ++r) {
        float w = 0.0f, xf[8];
        for (int c = 0; c < hc; ++c) w = fmaf(pre[tok * hc + c], comb[(tok * hc + r) * hc + c], w);
        unpack_bf16x8(x[static_cast<std::size_t>(r) * vec_n], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, xf[j], acc[j]);
    }
    reinterpret_cast<uint4*>(out)[static_cast<std::size_t>(tok) * vec_n + col] =
        make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]), pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

constexpr int k_expand_hc = 4, k_expand_max_hidden = 8192, k_expand_max_tokens = 32;

__global__ void __launch_bounds__(k_vec_threads) mhc_expand_to_norm_kernel(const ExpandToNormArgs a) {
    extern __shared__ uint4 sm_z[];  // the collapsed row
    __shared__ float sm_red[k_vec_threads / 32];
    const int tid = static_cast<int>(threadIdx.x), vec_n = a.hidden >> 3;
    const std::size_t tok = blockIdx.x;
    const float *post = a.post_mix + tok * k_expand_hc, *comb = a.comb + tok * k_expand_hc * k_expand_hc, *pre = a.pre_mix + tok * k_expand_hc;
    const uint4* const res = static_cast<const uint4*>(a.res_bf16) + tok * k_expand_hc * vec_n;
    uint4* const out = static_cast<uint4*>(a.out_bf16) + tok * k_expand_hc * vec_n;
#pragma unroll 1
    for (int v = tid; v < vec_n; v += k_vec_threads) {
        const uint4 sub = static_cast<const uint4*>(a.sub_bf16)[tok * vec_n + v];
        uint4 r4[k_expand_hc];
#pragma unroll
        for (int r = 0; r < k_expand_hc; ++r) r4[r] = res[r * vec_n + v];
        float sf[8], z[8] = {};
        unpack_bf16x8(sub, sf);
        if (a.sub_f32 != nullptr) {
            const float4* const p = reinterpret_cast<const float4*>(a.sub_f32 + tok * a.hidden) + 2 * v;
            const float4 lo = p[0], hi = p[1];
            float e[8];
            unpack_bf16x8(make_uint4(pack_bf16x2(lo.x, lo.y), pack_bf16x2(lo.z, lo.w), pack_bf16x2(hi.x, hi.y), pack_bf16x2(hi.z, hi.w)), e);
#pragma unroll
            for (int j = 0; j < 8; ++j) e[j] += sf[j];
            unpack_bf16x8(make_uint4(pack_bf16x2(e[0], e[1]), pack_bf16x2(e[2], e[3]), pack_bf16x2(e[4], e[5]), pack_bf16x2(e[6], e[7])), sf);
        }
#pragma unroll 1
        for (int c = 0; c < k_expand_hc; ++c) {
            float acc[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = post[c] * sf[j];
#pragma unroll
            for (int r = 0; r < k_expand_hc; ++r) {
                const float w = comb[r * k_expand_hc + c];
                float rf[8];
                unpack_bf16x8(r4[r], rf);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = fmaf(w, rf[j], acc[j]);
            }
            const uint4 o = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]), pack_bf16x2(acc[4], acc[5]),
                                       pack_bf16x2(acc[6], acc[7]));
            out[c * vec_n + v] = o;
            unpack_bf16x8(o, acc);
#pragma unroll
            for (int j = 0; j < 8; ++j) z[j] = fmaf(pre[c], acc[j], z[j]);
        }
        sm_z[v] = make_uint4(pack_bf16x2(z[0], z[1]), pack_bf16x2(z[2], z[3]), pack_bf16x2(z[4], z[5]), pack_bf16x2(z[6], z[7]));
    }
    __syncthreads();
    // The sums are split over the threads as in rms_norm: another split would round differently.
    const auto* const zs = reinterpret_cast<const uint16_t*>(sm_z);
    float ss = 0.0f;
#pragma unroll 1
    for (int c = tid; c < a.hidden; c += k_vec_threads) {
        const float d = bf16_bits_to_f32(zs[c]);
        ss = fmaf(d, d, ss);
    }
    const float inv = rsqrtf(block_reduce_sum_256(ss, sm_red) / static_cast<float>(a.hidden) + a.eps);
#pragma unroll 1
    for (int v = tid; v < vec_n; v += k_vec_threads) {
        const float4 *const w = reinterpret_cast<const float4*>(a.norm_w) + 2 * v, w0 = w[0], w1 = w[1];
        float z[8];
        unpack_bf16x8(sm_z[v], z);
        static_cast<uint4*>(a.norm_out_bf16)[tok * vec_n + v] =
            make_uint4(pack_bf16x2(z[0] * inv * w0.x, z[1] * inv * w0.y), pack_bf16x2(z[2] * inv * w0.z, z[3] * inv * w0.w),
                       pack_bf16x2(z[4] * inv * w1.x, z[5] * inv * w1.y), pack_bf16x2(z[6] * inv * w1.z, z[7] * inv * w1.w));
    }
}

__global__ void __launch_bounds__(k_vec_threads)
mhc_mean_streams_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                        int tokens, int hidden, int hc_count) {
    const int tok = static_cast<int>(blockIdx.y);
    const int vec_col = static_cast<int>(blockIdx.x) * k_vec_threads + static_cast<int>(threadIdx.x);
    const int vec_n = hidden >> 3;
    if (tok >= tokens || vec_col >= vec_n) return;

    const auto* x4 = reinterpret_cast<const uint4*>(x);
    auto* o4 = reinterpret_cast<uint4*>(out);
    const std::size_t base_vec =
        static_cast<std::size_t>(tok) * static_cast<std::size_t>(hc_count) * vec_n;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < hc_count; ++s) {
        float xf[8];
        unpack_bf16x8(x4[base_vec + static_cast<std::size_t>(s) * vec_n + vec_col], xf);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += xf[j];
    }
    const float inv = 1.0f / static_cast<float>(hc_count);
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] *= inv;
    o4[static_cast<std::size_t>(tok) * vec_n + vec_col] =
        make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                   pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
}

}  // namespace

void compute_mixes(const void* x_bf16, int tokens, const void* hc_fn,
                   const float* hc_alpha_f32, const float* hc_bias_f32, float* pre_out_f32,
                   float* post_out_f32, float* comb_out_f32, float* scratch_f32, const Params& params, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::compute_mixes: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(params.hc_count >= 1 && params.hc_count <= k_max_hc,
                 "mhc::compute_mixes: hc_count must be in 1..4");
    SEPPIA_CHECK(params.hidden > 0 && (params.hidden % 8 == 0),
                 "mhc::compute_mixes: hidden must be a positive multiple of 8");
    SEPPIA_CHECK(params.sinkhorn_iters >= 1, "mhc::compute_mixes: sinkhorn_iters must be >= 1");
    SEPPIA_CHECK(x_bf16 && hc_fn && pre_out_f32 && post_out_f32 && comb_out_f32 && scratch_f32,
                 "mhc::compute_mixes: null pointer");

    // Few tokens: a part per block, so that the whole card works on them. Many: a block takes enough to be worth its launch.
    const int per_token = static_cast<int>(mix_scratch_floats(1, params.hc_count)), total = tokens * per_token;
    const int per_block = tokens <= 8 ? 1 : per_token / 4;
    const auto launch = [&](const auto* fn) {
        mhc_mix_parts_kernel<<<static_cast<unsigned>(math::ceil_div(total, per_block)), k_mix_threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16), fn, scratch_f32, total, per_block, per_token, params.hidden, params.hc_count);
    };
    if (params.fn_is_f32) launch(static_cast<const float*>(hc_fn));
    else launch(static_cast<const __nv_bfloat16*>(hc_fn));
    CUDA_CHECK(cudaGetLastError());
    mhc_finish_mixes_kernel<<<static_cast<unsigned>(tokens), 32, 0, stream>>>(
        scratch_f32, hc_alpha_f32, hc_bias_f32, pre_out_f32, post_out_f32, comb_out_f32, per_token, params.hidden, params.hc_count,
        params.sinkhorn_iters, params.rms_eps, params.sinkhorn_eps);
    CUDA_CHECK(cudaGetLastError());
}

void pre_collapse(const void* x_bf16, const float* pre_mix_f32, int tokens, int hidden,
                  int hc_count, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::pre_collapse: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && (hidden % 8 == 0),
                 "mhc::pre_collapse: invalid dims");
    SEPPIA_CHECK(x_bf16 && pre_mix_f32 && out_bf16, "mhc::pre_collapse: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)),
                    static_cast<unsigned>(tokens));
    mhc_pre_collapse_kernel<<<grid, k_vec_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), pre_mix_f32,
        static_cast<__nv_bfloat16*>(out_bf16), tokens, hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void post_expand(const void* sub_bf16, const void* res_bf16, const float* post_mix_f32,
                 const float* comb_f32, int tokens, int hidden, int hc_count, void* out_bf16,
                 Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::post_expand: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && (hidden % 8 == 0),
                 "mhc::post_expand: invalid dims");
    SEPPIA_CHECK(sub_bf16 && res_bf16 && post_mix_f32 && comb_f32 && out_bf16,
                 "mhc::post_expand: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)),
                    static_cast<unsigned>(tokens));
    auto launch = [&](auto hc_tag) {
        constexpr int k_hc = decltype(hc_tag)::value;
        mhc_post_expand_kernel<k_hc><<<grid, k_vec_threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(sub_bf16),
            static_cast<const __nv_bfloat16*>(res_bf16), post_mix_f32, comb_f32,
            static_cast<__nv_bfloat16*>(out_bf16), tokens, hidden);
    };
    switch (hc_count) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: SEPPIA_CHECK(false, "mhc::post_expand: unsupported hc_count");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool can_expand_to_norm(int tokens, int hidden, int hc_count) noexcept {
    return tokens > 0 && tokens <= k_expand_max_tokens && hc_count == k_expand_hc && hidden > 0 && hidden <= k_expand_max_hidden &&
           hidden % 8 == 0;
}

void expand_to_norm(const ExpandToNormArgs& a, Stream stream) {
    SEPPIA_CHECK(can_expand_to_norm(a.tokens, a.hidden, k_expand_hc), "mhc::expand_to_norm: invalid dims");
    SEPPIA_CHECK(a.sub_bf16 && a.res_bf16 && a.post_mix && a.comb && a.pre_mix && a.norm_w && a.out_bf16 && a.norm_out_bf16,
                 "mhc::expand_to_norm: null pointer");
    mhc_expand_to_norm_kernel<<<static_cast<unsigned>(a.tokens), k_vec_threads, static_cast<std::size_t>(a.hidden) * 2, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void pre_collapse_carried(const void* res_bf16, const float* comb_f32, const float* pre_mix_f32, int tokens, int hidden, int hc_count,
                          void* out_bf16, Stream stream) {
    if (tokens == 0) return;
    SEPPIA_CHECK(tokens > 0 && hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && hidden % 8 == 0, "mhc::pre_collapse_carried: invalid dims");
    SEPPIA_CHECK(res_bf16 && comb_f32 && pre_mix_f32 && out_bf16, "mhc::pre_collapse_carried: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)), static_cast<unsigned>(tokens));
    mhc_pre_collapse_carried_kernel<<<grid, k_vec_threads, 0, stream>>>(static_cast<const __nv_bfloat16*>(res_bf16), comb_f32, pre_mix_f32,
                                                                        static_cast<__nv_bfloat16*>(out_bf16), tokens, hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void mean_streams(const void* x_bf16, int tokens, int hidden, int hc_count, void* out_bf16,
                  Stream stream) {
    SEPPIA_CHECK(tokens >= 0, "mhc::mean_streams: negative tokens");
    if (tokens == 0) return;
    SEPPIA_CHECK(hc_count >= 1 && hc_count <= k_max_hc && hidden > 0 && (hidden % 8 == 0),
                 "mhc::mean_streams: invalid dims");
    SEPPIA_CHECK(x_bf16 && out_bf16, "mhc::mean_streams: null pointer");
    const dim3 grid(static_cast<unsigned>(math::ceil_div(hidden >> 3, k_vec_threads)),
                    static_cast<unsigned>(tokens));
    mhc_mean_streams_kernel<<<grid, k_vec_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), static_cast<__nv_bfloat16*>(out_bf16), tokens,
        hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::norm::mhc
