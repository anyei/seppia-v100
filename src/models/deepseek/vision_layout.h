#pragma once

#include "models/common/vision/layout.h"
#include "models/deepseek/probe.h"

namespace seppia::models::deepseek {

struct VisionLayerLayout {
    std::size_t ln1_w = 0;
    std::size_t ln2_w = 0;
    std::size_t wqkv = 0;
    std::size_t bqkv = 0;
    std::size_t wo = 0;
    std::size_t bo = 0;
    std::size_t w_gate_up = 0;
    std::size_t w_down = 0;
};

struct VisionEpilogueLayout {
    std::size_t post_ln_w = 0;
    std::size_t aligner_fc1 = 0;
    std::size_t aligner_fc1_b = 0;
    std::size_t aligner_fc2 = 0;
    std::size_t aligner_fc2_b = 0;
    std::size_t img_start = 0;
    std::size_t img_newline = 0;
    std::size_t img_end = 0;
};

struct VisionLayout : vision_host::TowerLayout {
    vision_host::TowerDims dims{};
    std::size_t patch_b = 0;  // in the prologue
    VisionLayerLayout layer_off{};
    VisionEpilogueLayout epi_off{};
};

// The attention kernel is made for heads of this size.
inline bool has_known_heads(const VisionConfig& cfg) {
    return cfg.hidden_size == k_vit_hidden && cfg.num_heads == k_vit_heads && cfg.head_dim == k_vit_head_dim;
}

inline VisionLayout plan_vision_weights(const VisionConfig& cfg, int llm_hidden) {
    if (cfg.num_layers <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
        cfg.num_heads <= 0 || cfg.hidden_size % cfg.num_heads != 0 ||
        cfg.head_dim != cfg.hidden_size / cfg.num_heads || cfg.merge_size != k_vit_merge_size) {
        throw std::invalid_argument("deepseek: unsupported vision geometry");
    }
    VisionLayout out{};
    out.dims = vision_host::tower_dims(cfg.hidden_size, cfg.intermediate_size, cfg.patch_size,
                                       cfg.merge_size, llm_hidden);
    const auto& [d, inter, patch_in, merge_in, llm_d] = out.dims;
    Bump pro_b;
    (void)vision_host::alloc_off(pro_b, vision_host::product(vision_host::product(d, patch_in), 2));
    out.patch_b = vision_host::alloc_off(pro_b, d * sizeof(float));
    out.prologue_bytes = pro_b.used_bytes();

    Bump lay_b;
    out.layer_off.ln1_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.ln2_w = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.wqkv = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 6));
    out.layer_off.bqkv = vision_host::alloc_off(lay_b, 3 * d * sizeof(float));
    out.layer_off.wo = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, d), 2));
    out.layer_off.bo = vision_host::alloc_off(lay_b, d * sizeof(float));
    out.layer_off.w_gate_up = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(inter, d), 4));
    out.layer_off.w_down = vision_host::alloc_off(lay_b, vision_host::product(vision_host::product(d, inter), 2));
    out.layer_stride_bytes = lay_b.used_bytes();

    Bump ep_b;
    out.epi_off.post_ln_w = vision_host::alloc_off(ep_b, d * sizeof(float));
    out.epi_off.aligner_fc1 = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(llm_d, merge_in), 2));
    out.epi_off.aligner_fc1_b = vision_host::alloc_off(ep_b, llm_d * sizeof(float));
    out.epi_off.aligner_fc2 = vision_host::alloc_off(ep_b, vision_host::product(vision_host::product(llm_d, llm_d), 2));
    out.epi_off.aligner_fc2_b = vision_host::alloc_off(ep_b, llm_d * sizeof(float));
    out.epi_off.img_start = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epi_off.img_newline = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epi_off.img_end = vision_host::alloc_off(ep_b, llm_d * sizeof(uint16_t));
    out.epilogue_bytes = ep_b.used_bytes();
    out.finalize(cfg.num_layers);

    return out;
}

// Where the steps of one picture work. The parts are used at different times and share the memory behind `stage`:
//   first      two layers of weights | rgb, patches | chunk
//   layers     two layers of weights | q, k, v, attention | chunk      (the MLP works over q .. chunk)
//   projector  its weights (longer than two layers) | chunk, fc1, fc2, out
// blas, x and xn stay. The merged patches go to x, which is no longer needed then.
struct VisionImagePlan {
    int grid_h = 0;
    int grid_w = 0;
    int llm_h = 0;
    int llm_w = 0;
    int n_patches = 0;
    int seq_padded = 0;
    int merged_tokens = 0;
    int tokens = 0;
    int chunk_patches = 0;   // rows of a chunk in the layers
    int chunk_merged = 0;    // rows of a chunk in the projector
    std::size_t blas = 0;
    std::size_t x = 0;
    std::size_t xn = 0;
    std::size_t stage = 0;
    std::size_t rgb = 0;
    std::size_t patches = 0;
    std::size_t first_chunk = 0;
    std::size_t q = 0;
    std::size_t k = 0;
    std::size_t v = 0;
    std::size_t attention = 0;
    std::size_t layer_chunk = 0;
    std::size_t gate_up = 0;
    std::size_t activation = 0;
    std::size_t epi_chunk = 0;
    std::size_t fc1 = 0;
    std::size_t fc2 = 0;
    std::size_t out = 0;
    std::size_t out_bytes = 0;
    std::size_t work_bytes = 0;
};

inline VisionImagePlan plan_vision_image(const VisionConfig& cfg, int llm_hidden, const vision_host::StagePlan& stage, int height,
                                         int width) {
    namespace vh = vision_host;
    const auto rgb = vh::area(height, width, 3);
    const int patch = vh::dimension(cfg.patch_size);
    const int merge = vh::dimension(cfg.merge_size);
    const int d = cfg.hidden_size;
    const int inter = cfg.intermediate_size;
    VisionImagePlan p{};
    p.grid_h = 1 + (height - 1) / patch;
    p.grid_w = 1 + (width - 1) / patch;
    p.llm_h = 1 + (p.grid_h - 1) / merge;
    p.llm_w = 1 + (p.grid_w - 1) / merge;
    p.n_patches = vh::area(p.grid_h, p.grid_w);
    p.seq_padded = vh::dimension(vh::sum(p.n_patches, k_vit_seq_align - 1) / k_vit_seq_align * k_vit_seq_align);
    p.merged_tokens = vh::area(p.llm_h, p.llm_w);
    p.tokens = vh::dimension(vh::sum(vh::area(p.llm_h, p.llm_w + 1), 2));
    p.chunk_patches = std::min(p.n_patches, k_vit_chunk_patches);
    p.chunk_merged = std::min(p.merged_tokens, k_vit_chunk_patches / 4);
    p.out_bytes = vh::embedding_bytes(p.tokens, llm_hidden);

    Bump base = Bump::measure();
    p.blas = vh::alloc_off(base, vh::k_blas_ws_bytes);
    p.x = vh::alloc_off(base, vh::embedding_bytes(p.merged_tokens, vh::area(merge, merge, d)));  // never fewer rows than patches
    p.xn = vh::alloc_off(base, vh::embedding_bytes(p.n_patches, d));
    p.stage = base.used_bytes(vh::k_align_bytes);

    std::size_t end = p.stage;
    const auto part = [&](std::size_t weights, auto&& allocate) {
        Bump b = Bump::measure();
        (void)vh::alloc_off(b, p.stage);
        if (weights) (void)vh::alloc_off(b, weights);
        allocate([&](std::size_t bytes) { return vh::alloc_off(b, bytes); });
        end = std::max(end, b.used_bytes(vh::k_align_bytes));
    };
    const auto f32 = [](int rows, int cols) { return vh::product(vh::area(rows, cols), sizeof(float)); };
    const std::size_t slots = stage.total_bytes ? vh::product(2, stage.slot_stride_bytes) : 0;
    part(slots, [&](auto&& alloc) {
        p.rgb = alloc(rgb);
        p.patches = alloc(vh::embedding_bytes(p.n_patches, vh::area(patch, patch, 3)));
        p.first_chunk = alloc(f32(p.chunk_patches, d));
    });
    part(slots, [&](auto&& alloc) {
        const auto heads = vh::embedding_bytes(p.seq_padded, d);
        p.q = alloc(heads);
        p.k = alloc(heads);
        p.v = alloc(heads);
        p.attention = alloc(heads);
        p.layer_chunk = alloc(f32(p.chunk_patches, vh::area(3, d)));
    });
    part(slots, [&](auto&& alloc) {
        p.gate_up = alloc(vh::embedding_bytes(p.chunk_patches, vh::area(2, inter)));
        p.activation = alloc(vh::embedding_bytes(p.chunk_patches, inter));
    });
    part(stage.total_bytes, [&](auto&& alloc) {
        p.epi_chunk = alloc(f32(p.chunk_merged, llm_hidden));
        p.fc1 = alloc(vh::embedding_bytes(p.merged_tokens, llm_hidden));
        p.fc2 = alloc(vh::embedding_bytes(p.merged_tokens, llm_hidden));
        p.out = alloc(p.out_bytes);
    });
    p.work_bytes = end;
    return p;
}

}  // namespace seppia::models::deepseek
