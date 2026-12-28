#include "models/deepseek/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/os.h"
#include "image/image.h"
#include "kernels/blas/blas.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

using Names = std::initializer_list<std::string_view>;

// A tensor that is missing or has another size stops the start: with zeros in its place the answers would be nonsense.
void load_bf16(const checkpoint::Bundle& b, Names names, std::size_t count, std::byte* dst) {
    const auto vals = vision_host::read_f32(b, names, count, "deepseek::vision");
    auto* out = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < count; ++i) out[i] = __float2bfloat16_rn(vals[i]);
}

void load_f32(const checkpoint::Bundle& b, Names names, std::size_t count, std::byte* dst) {
    const auto vals = vision_host::read_f32(b, names, count, "deepseek::vision");
    std::memcpy(dst, vals.data(), count * sizeof(float));
}

}  // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg,
                             int llm_hidden, const gpu::Facts& facts, const gpu::Paths& paths,
                             Stream stream, bool allow_resident,
                             std::optional<vision_host::Layout> grant)
    : cfg_(vcfg), llm_hidden_(llm_hidden), facts_(facts), paths_(paths), stream_(stream) {
    checkpoint::Bundle bundle(path);
    SEPPIA_CHECK(vision_host::find_first(bundle, {"vision_model.patch_embed.proj.weight",
                                                  "vision_tower.patch_embed.weight",
                                                  "v.patch_embd.weight"}) != nullptr,
                 "deepseek::VisionEncoder: missing vision weights in " + os::path_utf8(path));
    SEPPIA_CHECK(has_known_heads(cfg_), "deepseek::VisionEncoder: unsupported vision heads");
    layout_ = plan_vision_weights(cfg_, llm_hidden_);
    const auto& [d, inter, patch_in, merge_in, llm_d] = layout_.dims;
    vision_host::verify_layout(layout_.footprint(), grant);
    std::byte* host = storage_.alloc_host(layout_.total_bytes, "deepseek_vision_unpinned", true);
    load_bf16(bundle, {"vision_model.patch_embed.proj.weight", "vision_tower.patch_embed.weight", "v.patch_embd.weight"},
              d * patch_in, host + layout_.prologue_off);
    load_f32(bundle, {"vision_model.patch_embed.proj.bias", "vision_tower.patch_embed.bias", "v.patch_embd.bias"}, d,
             host + layout_.prologue_off + layout_.patch_b);

    vision_host::run_parallel_load(
        cfg_.num_layers,
        [&](int l) {
            std::byte* lb =
                host + layout_.layers_off + static_cast<std::size_t>(l) * layout_.layer_stride_bytes;
            const std::string pfx = "vision_model.layers." + std::to_string(l) + ".";
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            const auto& off = layout_.layer_off;
            load_f32(bundle, {pfx + "norm1.weight", gp + "ln1.weight"}, d, lb + off.ln1_w);
            load_f32(bundle, {pfx + "norm2.weight", gp + "ln2.weight"}, d, lb + off.ln2_w);
            load_bf16(bundle, {pfx + "attn.qkv.weight", gp + "attn_qkv.weight"}, 3u * d * d, lb + off.wqkv);
            load_f32(bundle, {pfx + "attn.qkv.bias", gp + "attn_qkv.bias"}, 3u * d, lb + off.bqkv);
            load_bf16(bundle, {pfx + "attn.proj.weight", gp + "attn_out.weight"}, d * d, lb + off.wo);
            load_f32(bundle, {pfx + "attn.proj.bias", gp + "attn_out.bias"}, d, lb + off.bo);
            const std::string joined = pfx + "mlp.gate_up_proj.weight";
            if (bundle.contains(joined)) {
                load_bf16(bundle, {joined}, 2u * inter * d, lb + off.w_gate_up);
            } else {  // llama.cpp keeps the two halves apart
                load_bf16(bundle, {gp + "ffn_gate.weight"}, inter * d, lb + off.w_gate_up);
                load_bf16(bundle, {gp + "ffn_up.weight"}, inter * d, lb + off.w_gate_up + inter * d * sizeof(uint16_t));
            }
            load_bf16(bundle, {pfx + "mlp.down_proj.weight", gp + "ffn_down.weight"}, d * inter, lb + off.w_down);
        },
        [&] {
            std::byte* eb = host + layout_.epilogue_off;
            const auto& off = layout_.epi_off;
            load_f32(bundle, {"vision_model.post_norm.weight", "v.post_ln.weight"}, d, eb + off.post_ln_w);
            load_bf16(bundle, {"aligner.fc1.weight", "mm.1.weight"}, llm_d * merge_in, eb + off.aligner_fc1);
            load_f32(bundle, {"aligner.fc1.bias", "mm.1.bias"}, llm_d, eb + off.aligner_fc1_b);
            load_bf16(bundle, {"aligner.fc2.weight", "mm.2.weight"}, llm_d * llm_d, eb + off.aligner_fc2);
            load_f32(bundle, {"aligner.fc2.bias", "mm.2.bias"}, llm_d, eb + off.aligner_fc2_b);
            load_bf16(bundle, {"image_start", "aligner.image_start", "v.token_embd.img_start"}, llm_d, eb + off.img_start);
            load_bf16(bundle, {"image_newline", "aligner.image_newline", "v.image_newline"}, llm_d, eb + off.img_newline);
            load_bf16(bundle, {"image_end", "aligner.image_end", "v.token_embd.img_end"}, llm_d, eb + off.img_end);
        });

    has_weights_ = true;
    if (allow_resident) storage_.promote_resident(stream_);
}

std::size_t VisionEncoder::work_bytes(int height_px, int width_px) const {
    const auto stage = storage_.is_resident() ? vision_host::StagePlan{} : layout_.stage();
    return plan_vision_image(cfg_, llm_hidden_, stage, height_px, width_px).work_bytes;
}

std::vector<uint16_t> VisionEncoder::encode(const uint8_t* rgb, int height_px, int width_px, DeviceSpan work,
                                            const CancelToken& cancel) {
    SEPPIA_CHECK(rgb != nullptr, "deepseek::VisionEncoder::encode: null image");
    const auto stage_plan = storage_.is_resident() ? vision_host::StagePlan{} : layout_.stage();
    const auto plan = plan_vision_image(cfg_, llm_hidden_, stage_plan, height_px, width_px);
    const int d = cfg_.hidden_size;
    const int inter = cfg_.intermediate_size;
    const int patch_in = static_cast<int>(layout_.dims.patch_in);
    const int merge_in = static_cast<int>(layout_.dims.merge_in);
    const int n = plan.n_patches;

    cuda::DeviceBuffer own;
    auto* base = static_cast<std::byte*>(work.ptr);
    if (base == nullptr || work.row_bytes * work.rows < plan.work_bytes) {
        own = cuda::DeviceBuffer(plan.work_bytes);
        base = static_cast<std::byte*>(own.data());
    }
    // The weights come in on their own stream, which knows nothing of earlier work in this memory.
    cuda::sync_setup(stream_);
    struct Settle {  // both streams; declared after `own`, so before its memory goes away
        VisionEncoder& e;
        bool finished = false;
        ~Settle() {
            if (finished) return;
            e.streamer_.drain();
            (void)cudaStreamSynchronize(e.stream_);
        }
    } settle{*this};

    const auto at = [base](std::size_t offset) { return base + offset; };
    const auto bf16 = [&](std::size_t offset, std::size_t row, int cols) {
        return reinterpret_cast<__nv_bfloat16*>(at(offset)) + row * static_cast<std::size_t>(cols);
    };
    const vision_host::StageBuffer stage{stage_plan.total_bytes ? at(plan.stage) : nullptr, stage_plan.slot_stride_bytes,
                                         stage_plan.total_bytes};
    const auto gemm = [&](const void* x, int k, const std::byte* w, void* y, int cols, bool y_f32, int rows) {
        kernels::blas::bf16_gemm(x, k, w, k, y, cols, y_f32, rows, cols, k, at(plan.blas), vision_host::k_blas_ws_bytes, stream_,
                                 paths_.prefill_gemm, facts_.sms);
    };
    const auto f32_at = [](const std::byte* w, std::size_t offset) { return reinterpret_cast<const float*>(w + offset); };
    const auto in_chunks = [](int rows, int chunk, auto&& run) {
        for (int first = 0; first < rows; first += chunk) run(first, std::min(chunk, rows - first));
    };

    CUDA_CHECK(cudaMemcpyAsync(at(plan.rgb), rgb, static_cast<std::size_t>(height_px) * width_px * 3u, cudaMemcpyHostToDevice,
                               stream_));
    vk::patchify_rgb_gray_pad(reinterpret_cast<const uint8_t*>(at(plan.rgb)), height_px, width_px, cfg_.patch_size, plan.grid_h,
                              plan.grid_w, at(plan.patches), stream_);
    {
        const auto pro = streamer_.begin_prologue_and_layer0(storage_, stage, layout_.prologue_off, layout_.prologue_bytes,
                                                             layout_.layers_off, layout_.layer_stride_bytes, cfg_.num_layers, stream_);
        auto* part = reinterpret_cast<float*>(at(plan.first_chunk));
        in_chunks(n, plan.chunk_patches, [&](int first, int rows) {
            gemm(bf16(plan.patches, first, patch_in), patch_in, pro.data(), part, d, true, rows);
            vk::vit_bias(part, f32_at(pro.data(), layout_.patch_b), rows, d, false, bf16(plan.x, first, d), stream_);
        });
    }

    const auto norm = [&](const float* w) {
        kernels::norm::rms_norm(bf16(plan.x, 0, d), w, n, d, cfg_.rms_norm_eps, bf16(plan.xn, 0, d), stream_);
    };
    const auto add = [&] {
        kernels::norm::add_inplace(bf16(plan.x, 0, d), bf16(plan.xn, 0, d), static_cast<std::size_t>(n) * d, stream_);
    };
    const bool f16_tiles = vk::vit_wants_f16_tiles();
    const auto attend = f16_tiles ? vk::vit_attention_f16_tiles : vk::vit_attention_bf16;
    const auto& off = layout_.layer_off;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        if (l % 4 == 0) {  // the card must keep up, or a cancel would come after everything is queued
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            if (cancel.is_requested()) return {};
        }
        const auto layer = streamer_.acquire_layer(storage_, l, cfg_.num_layers, stage, layout_.layers_off, layout_.layer_stride_bytes,
                                                   stream_);
        const std::byte* w = layer.data();
        auto* part = reinterpret_cast<float*>(at(plan.layer_chunk));
        norm(f32_at(w, off.ln1_w));
        in_chunks(n, plan.chunk_patches, [&](int first, int rows) {
            gemm(bf16(plan.xn, first, d), d, w + off.wqkv, part, 3 * d, true, rows);
            vk::vit_qkv_split(part, f32_at(w, off.bqkv), first, rows, n, plan.grid_w, plan.seq_padded, cfg_.rope_theta, f16_tiles,
                              at(plan.q), at(plan.k), at(plan.v), stream_);
        });
        attend(at(plan.q), at(plan.k), at(plan.v), n, plan.seq_padded, at(plan.attention), stream_);
        in_chunks(n, plan.chunk_patches, [&](int first, int rows) {
            gemm(bf16(plan.attention, first, d), d, w + off.wo, part, d, true, rows);
            vk::vit_bias(part, f32_at(w, off.bo), rows, d, false, bf16(plan.xn, first, d), stream_);
        });
        add();

        norm(f32_at(w, off.ln2_w));
        in_chunks(n, plan.chunk_patches, [&](int first, int rows) {
            gemm(bf16(plan.xn, first, d), d, w + off.w_gate_up, at(plan.gate_up), 2 * inter, false, rows);
            vk::vit_swiglu_bf16(at(plan.gate_up), rows, inter, at(plan.activation), stream_);
            gemm(at(plan.activation), inter, w + off.w_down, bf16(plan.xn, first, d), d, false, rows);
        });
        add();
    }

    {
        const auto lease = streamer_.acquire_epilogue(storage_, stage, layout_.epilogue_off, layout_.epilogue_bytes, stream_);
        const std::byte* w = lease.data();
        const auto& epi = layout_.epi_off;
        auto* part = reinterpret_cast<float*>(at(plan.epi_chunk));
        norm(f32_at(w, epi.post_ln_w));
        vk::vit_spatial_merge_3x3(at(plan.xn), plan.grid_h, plan.grid_w, d, at(plan.x), stream_);
        in_chunks(plan.merged_tokens, plan.chunk_merged, [&](int first, int rows) {
            gemm(bf16(plan.x, first, merge_in), merge_in, w + epi.aligner_fc1, part, llm_hidden_, true, rows);
            vk::vit_bias(part, f32_at(w, epi.aligner_fc1_b), rows, llm_hidden_, true, bf16(plan.fc1, first, llm_hidden_), stream_);
        });
        in_chunks(plan.merged_tokens, plan.chunk_merged, [&](int first, int rows) {
            gemm(bf16(plan.fc1, first, llm_hidden_), llm_hidden_, w + epi.aligner_fc2, part, llm_hidden_, true, rows);
            vk::vit_bias(part, f32_at(w, epi.aligner_fc2_b), rows, llm_hidden_, false, bf16(plan.fc2, first, llm_hidden_), stream_);
        });
        vk::vit_pack_image_tokens(at(plan.fc2), plan.llm_h, plan.llm_w, llm_hidden_, w + epi.img_start, w + epi.img_newline,
                                  w + epi.img_end, at(plan.out), stream_);
    }
    std::vector<uint16_t> rows(plan.out_bytes / sizeof(uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(rows.data(), at(plan.out), plan.out_bytes, cudaMemcpyDeviceToHost, stream_));
    cuda::sync_setup(stream_);
    settle.finished = true;
    return rows;
}

}  // namespace seppia::models::deepseek
