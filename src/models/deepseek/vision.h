#pragma once

#include "core/memory.h"
#include "models/common/vision.h"
#include "models/common/vision/attention_sm70.h"
#include "models/deepseek/vision_layout.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/probe.h"
#include "seppia/gpu_facts.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace seppia::models::deepseek {

namespace vk {

void patchify_rgb_gray_pad(const uint8_t* rgb_dev, int src_h, int src_w, int patch_size,
                           int grid_h, int grid_w, void* patches_bf16, Stream stream);

// Place of a value in a head's matrix for vit_attention_f16_tiles.
SEPPIA_VISION_HD constexpr int vit_tile_index(int patch, int dim, bool is_v) { return vision::f16_tile_index<k_vit_head_dim>(patch, dim, is_v); }

// Rows first .. first + rows of a picture of `tokens` patches: bias, rotation by row and column of the patch, one matrix each for q, k and v:
// [16 heads][seq_padded][64] in bf16, or f16 tiles. The last call fills up to seq_padded with 0.
void vit_qkv_split(const float* qkv_f32, const float* bias_f32, int first, int rows, int tokens, int grid_w, int seq_padded, float theta,
                   bool f16_tiles, void* q, void* k, void* v, Stream stream);

// Every patch looks at every patch. out: [seq_padded][1024] in bf16; only the rows of patches count.
// Below sm_80 there are no bf16 tensor cores; there the f16 ones need the values in their own order.
bool vit_wants_f16_tiles();
void vit_attention_f16_tiles(const void* q, const void* k, const void* v, int tokens, int seq_padded, void* out_bf16, Stream stream);
void vit_attention_bf16(const void* q_bf16, const void* k_bf16, const void* v_bf16, int tokens, int seq_padded, void* out_bf16,
                        Stream stream);

void vit_bias(const float* in_f32, const float* bias_f32, int rows, int cols, bool gelu, void* out_bf16, Stream stream);

void vit_swiglu_bf16(const void* gate_up_bf16, int tokens, int inter, void* out_bf16,
                     Stream stream);

void vit_spatial_merge_3x3(const void* in_bf16, int grid_h, int grid_w, int hidden,
                           void* out_bf16, Stream stream);

void vit_pack_image_tokens(const void* merged_bf16, int llm_h, int llm_w, int llm_hidden,
                           const void* img_start_bf16, const void* img_newline_bf16,
                           const void* img_end_bf16, void* out_bf16, Stream stream);

}  // namespace vk

class VisionEncoder {
  public:
    VisionEncoder(const std::filesystem::path& path, const VisionConfig& vcfg, int llm_hidden,
                  const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
                  bool allow_resident = false,
                  std::optional<vision_host::Layout> grant = std::nullopt);
    ~VisionEncoder() noexcept = default;
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Card memory that encode() works in.
    std::size_t work_bytes(int height_px, int width_px) const;
    // The rows of the finished picture, in normal memory: [tokens][llm_hidden], bf16. `work` is card memory that nobody uses meanwhile; if it
    // is too small, encode() allocates its own. Cancelled: empty. On every way out nothing uses `work` any more.
    std::vector<uint16_t> encode(const uint8_t* rgb, int height_px, int width_px, DeviceSpan work = {}, const CancelToken& cancel = {});

    bool loaded() const noexcept { return has_weights_; }
    bool is_resident() const noexcept { return storage_.is_resident(); }
    const VisionConfig& config() const noexcept { return cfg_; }
    std::size_t host_bytes() const noexcept { return is_resident() ? 0 : layout_.total_bytes; }

  private:
    VisionConfig cfg_{};
    int llm_hidden_ = k_hidden_dim;
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    Stream stream_ = nullptr;
    vision_host::WeightStorage storage_;
    vision_host::LayerStreamer streamer_;
    VisionLayout layout_{};
    bool has_weights_ = false;
};

}  // namespace seppia::models::deepseek
