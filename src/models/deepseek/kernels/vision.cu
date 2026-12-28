#include "models/deepseek/vision.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/mma.cuh"
#include "models/common/vision/kernels/device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::models::deepseek::vk {
namespace {

__global__ void __launch_bounds__(256)
patchify_rgb_gray_pad_kernel(const uint8_t* __restrict__ rgb, int src_h, int src_w, int patch_size,
                             int grid_h, int grid_w, __nv_bfloat16* __restrict__ out) {
    const int patch = static_cast<int>(blockIdx.x);
    const int n_patches = grid_h * grid_w;
    if (patch >= n_patches) return;
    const int py = patch / grid_w;
    const int px = patch - py * grid_w;
    const int tid = static_cast<int>(threadIdx.x);
    const int patch_elems = 3 * patch_size * patch_size;
    const int area = patch_size * patch_size;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(patch) * patch_elems;
    for (int idx = tid; idx < patch_elems; idx += 256) {
        const int c = idx / area;
        const int rem = idx - c * area;
        const int dy = rem / patch_size;
        const int dx = rem - dy * patch_size;
        const int y = py * patch_size + dy;
        const int x = px * patch_size + dx;
        const uint8_t pix =
            (y < src_h && x < src_w)
                ? rgb[(static_cast<std::size_t>(y) * src_w + x) * 3u + c]
                : static_cast<uint8_t>(127u);
        const float norm = (static_cast<float>(pix) * (1.0f / 255.0f) - 0.5f) * 2.0f;
        dst[idx] = __float2bfloat16_rn(norm);
    }
}

namespace vc = seppia::kernels::vision_common;

struct DeepSeekFaTraits {
    static constexpr int k_fa_bc = 64;
    static constexpr int k_head_dim = k_vit_head_dim;
    static constexpr int k_head_dim_pad = k_head_dim;
    static constexpr int k_hidden = k_vit_hidden;
    static constexpr int k_fa_stride = k_head_dim;
    static constexpr float k_scale_log2 = 0.125f * 1.4426950408889634f;  // 1 / sqrt(64), exp2 for exp

    __device__ __forceinline__ static int smem_off(int row, int ch) {
        return kernels::swizzle_chunk<k_head_dim / 8>(row, ch);
    }
};
constexpr int k_fa_warps = 8;
static_assert((DeepSeekFaTraits::k_fa_bc * (DeepSeekFaTraits::k_head_dim_pad / 8)) % (k_fa_warps * 32) == 0);
static_assert(k_vit_seq_align % vc::k_fa_br == 0);

// The three parts of a row (q, k, v) get their bias and go to one matrix each, head by head. q and k are turned by the place of the patch:
// value j of a head goes with value j + 32; the first 16 pairs by the row, the next 16 by the column (vision.py: get_vision_cos_sin).
// Tiles: in the order and format of the V100's attention (vit_tile_index), else [head][patch][64] in bf16. Patches from `tokens` on are 0.
template <bool Tiles>
__global__ void __launch_bounds__(256)
vit_qkv_split_kernel(const float* __restrict__ qkv, const float* __restrict__ bias, int first, int tokens, int grid_w, int seq_padded,
                     float neg_2_log_theta_over_axis, uint16_t* __restrict__ q, uint16_t* __restrict__ k,
                     uint16_t* __restrict__ v) {
    constexpr int k_half = k_vit_head_dim / 2;
    constexpr int k_axis = k_half / 2;
    const int tok = first + static_cast<int>(blockIdx.x);
    const int py = tok / grid_w;
    const int px = tok - py * grid_w;
    const float* row = qkv + static_cast<std::size_t>(blockIdx.x) * (3 * k_vit_hidden);
    for (int i = static_cast<int>(threadIdx.x); i < k_vit_hidden / 2; i += 256) {
        const int head = i / k_half;
        const int j = i - head * k_half;
        const bool is_col = j >= k_axis;
        const float inv_freq = expf(static_cast<float>(is_col ? j - k_axis : j) * neg_2_log_theta_over_axis);
        float s = 0.0f;
        float c = 0.0f;
        kernels::sincos_cody_waite(static_cast<float>(is_col ? px : py) * inv_freq, s, c);
        const int a = head * k_vit_head_dim + j;
        const int b = a + k_half;
        const auto put = [&](uint16_t* dst, bool is_v, int col, float x) {
            const std::size_t base = static_cast<std::size_t>(head) * seq_padded * k_vit_head_dim;
            if constexpr (Tiles) {
                dst[base + vit_tile_index(tok, col, is_v)] = __half_as_ushort(__float2half_rn(x));
            } else {
                dst[base + static_cast<std::size_t>(tok) * k_vit_head_dim + col] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
            }
        };
        if (tok >= tokens) {
            for (int c2 = j; c2 < k_vit_head_dim; c2 += k_half) {
                put(q, false, c2, 0.0f);
                put(k, false, c2, 0.0f);
                put(v, true, c2, 0.0f);
            }
            continue;
        }
        const auto at = [&](int part, int col) { return row[part * k_vit_hidden + col] + bias[part * k_vit_hidden + col]; };
        const float qa = at(0, a), qb = at(0, b), ka = at(1, a), kb = at(1, b);
        put(q, false, j, fmaf(qa, c, -qb * s));
        put(q, false, j + k_half, fmaf(qa, s, qb * c));
        put(k, false, j, fmaf(ka, c, -kb * s));
        put(k, false, j + k_half, fmaf(ka, s, kb * c));
        put(v, true, j, at(2, a));
        put(v, true, j + k_half, at(2, b));
    }
}

__global__ void __launch_bounds__(256)
vit_bias_kernel(const float* __restrict__ in, const float* __restrict__ bias, int cols, bool gelu, __nv_bfloat16* __restrict__ out) {
    const std::size_t off = static_cast<std::size_t>(blockIdx.x) * cols;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += 256) {
        float x = in[off + c] + bias[c];
        if (gelu) x = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
        out[off + c] = __float2bfloat16_rn(x);
    }
}

__global__ void __launch_bounds__(256)
vit_swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gu, int tokens, int inter,
                       __nv_bfloat16* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= tokens) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* gptr = gu + static_cast<std::size_t>(tok) * (2 * inter);
    const __nv_bfloat16* uptr = gptr + inter;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(tok) * inter;
    for (int i = tid; i < inter; i += 256) {
        const float g = __bfloat162float(gptr[i]);
        const float u = __bfloat162float(uptr[i]);
        dst[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * u);
    }
}

// F.unfold: for each channel its 9 patches; patches outside the picture are 0.
__global__ void __launch_bounds__(256)
vit_spatial_merge_3x3_kernel(const __nv_bfloat16* __restrict__ in, int grid_h, int grid_w,
                             int hidden, int llm_h, int llm_w, __nv_bfloat16* __restrict__ out) {
    const int out_tok = static_cast<int>(blockIdx.x);
    if (out_tok >= llm_h * llm_w) return;
    const int oy = out_tok / llm_w;
    const int ox = out_tok - oy * llm_w;
    __nv_bfloat16* dst = out + static_cast<std::size_t>(out_tok) * (9 * hidden);
    for (int sub = 0; sub < 9; ++sub) {
        const int iy = oy * 3 + sub / 3;
        const int ix = ox * 3 + sub % 3;
        const bool valid = (iy < grid_h && ix < grid_w);
        const __nv_bfloat16* src = in + (static_cast<std::size_t>(iy) * grid_w + ix) * hidden;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += 256) {
            dst[d * 9 + sub] = valid ? src[d] : __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ void __launch_bounds__(256)
vit_pack_image_tokens_kernel(const __nv_bfloat16* __restrict__ merged, int llm_h, int llm_w,
                             int llm_hidden, const __nv_bfloat16* __restrict__ img_start,
                             const __nv_bfloat16* __restrict__ img_newline,
                             const __nv_bfloat16* __restrict__ img_end,
                             __nv_bfloat16* __restrict__ out) {
    const int tok = static_cast<int>(blockIdx.x);
    const int total = llm_h * (llm_w + 1) + 2;
    if (tok >= total) return;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* src = nullptr;
    if (tok == 0) {
        src = img_start;
    } else if (tok == total - 1) {
        src = img_end;
    } else {
        const int inner = tok - 1;
        const int row_len = llm_w + 1;
        const int r = inner / row_len;
        const int c = inner - r * row_len;
        src = (c == llm_w) ? img_newline
                           : (merged + static_cast<std::size_t>(r * llm_w + c) * llm_hidden);
    }
    __nv_bfloat16* dst = out + static_cast<std::size_t>(tok) * llm_hidden;
    for (int d = tid; d < llm_hidden; d += 256) {
        dst[d] = src != nullptr ? src[d] : __float2bfloat16_rn(0.0f);
    }
}

}  // namespace

void patchify_rgb_gray_pad(const uint8_t* rgb_dev, int src_h, int src_w, int patch_size,
                           int grid_h, int grid_w, void* patches_bf16, Stream stream) {
    const int n_patches = grid_h * grid_w;
    SEPPIA_CHECK(n_patches > 0 && patch_size > 0, "deepseek::vk::patchify: invalid grid");
    patchify_rgb_gray_pad_kernel<<<static_cast<unsigned>(n_patches), 256, 0, stream>>>(
        rgb_dev, src_h, src_w, patch_size, grid_h, grid_w, static_cast<__nv_bfloat16*>(patches_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_qkv_split(const float* qkv_f32, const float* bias_f32, int first, int rows, int tokens, int grid_w, int seq_padded, float theta,
                   bool f16_tiles, void* q, void* k, void* v, Stream stream) {
    SEPPIA_CHECK(first >= 0 && rows > 0 && grid_w > 0 && first + rows <= tokens && tokens <= seq_padded && theta > 1.0f,
                 "deepseek::vk::vit_qkv_split: invalid shape");
    const int blocks = first + rows == tokens ? seq_padded - first : rows;
    const auto fn = f16_tiles ? vit_qkv_split_kernel<true> : vit_qkv_split_kernel<false>;
    fn<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        qkv_f32, bias_f32, first, tokens, grid_w, seq_padded, -2.0f * std::log(theta) / static_cast<float>(k_vit_head_dim / 2),
        static_cast<uint16_t*>(q), static_cast<uint16_t*>(k), static_cast<uint16_t*>(v));
    CUDA_CHECK(cudaGetLastError());
}

void vit_attention_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16, int tokens, int seq_padded, void* out_bf16,
                        Stream stream) {
    SEPPIA_CHECK(tokens > 0 && seq_padded >= tokens && seq_padded % k_vit_seq_align == 0,
                 "deepseek::vk::vit_attention: invalid shape");
    constexpr int k_rows = k_fa_warps * 16;
    const dim3 grid(static_cast<unsigned>((seq_padded + k_rows - 1) / k_rows), static_cast<unsigned>(k_vit_heads));
    vc::flash_attention_kernel<DeepSeekFaTraits, k_fa_warps><<<grid, k_fa_warps * 32, 0, stream>>>(
        static_cast<const uint16_t*>(q_bf16), static_cast<const uint16_t*>(k_bf16), static_cast<const uint16_t*>(v_bf16), tokens,
        seq_padded, static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_bias(const float* in_f32, const float* bias_f32, int rows, int cols, bool gelu, void* out_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "deepseek::vk::vit_bias: invalid shape");
    vit_bias_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(in_f32, bias_f32, cols, gelu,
                                                                     static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_swiglu_bf16(const void* gate_up_bf16, int tokens, int inter, void* out_bf16,
                     Stream stream) {
    SEPPIA_CHECK(tokens > 0 && inter > 0, "deepseek::vk::vit_swiglu: invalid shape");
    vit_swiglu_bf16_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(gate_up_bf16), tokens, inter,
        static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_spatial_merge_3x3(const void* in_bf16, int grid_h, int grid_w, int hidden,
                           void* out_bf16, Stream stream) {
    SEPPIA_CHECK(grid_h > 0 && grid_w > 0 && hidden > 0,
                 "deepseek::vk::vit_spatial_merge_3x3: invalid shape");
    const int llm_h = (grid_h + 2) / 3;
    const int llm_w = (grid_w + 2) / 3;
    vit_spatial_merge_3x3_kernel<<<static_cast<unsigned>(llm_h * llm_w), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in_bf16), grid_h, grid_w, hidden, llm_h, llm_w,
        static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void vit_pack_image_tokens(const void* merged_bf16, int llm_h, int llm_w, int llm_hidden,
                           const void* img_start_bf16, const void* img_newline_bf16,
                           const void* img_end_bf16, void* out_bf16, Stream stream) {
    const int total = llm_h * (llm_w + 1) + 2;
    vit_pack_image_tokens_kernel<<<static_cast<unsigned>(total), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(merged_bf16), llm_h, llm_w, llm_hidden,
        static_cast<const __nv_bfloat16*>(img_start_bf16),
        static_cast<const __nv_bfloat16*>(img_newline_bf16),
        static_cast<const __nv_bfloat16*>(img_end_bf16), static_cast<__nv_bfloat16*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::models::deepseek::vk
