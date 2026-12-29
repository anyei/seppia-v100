#pragma once

#include "core/arena.h"
#include "core/memory.h"
#include "core/stream.h"
#include "kernels/attn/mla.h"
#include "models/common/pruned_head.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/load.h"
#include "nn/ctx.h"
#include "seppia/draft.h"
#include "seppia/gpu_facts.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <vector_types.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::deepseek {

inline constexpr int k_dspark_block_size = 5;
inline constexpr int k_dspark_max_draft = 4;
inline constexpr int k_dspark_markov_rank = 256;
// A word is guessed while the chance that it and all before it are right is at least this. A replay of 1,600 written words, a round of n words
// costing 34 / 46 / 57 / 70 / 85 ms: 41.7 words per second at 0.3, 42.4 at 0.4, 42.1 at 0.5 and 42.0 at 0.6; 41.6 with 0.6 for each word alone.
inline constexpr float k_dspark_least_chance = 0.45f;
inline constexpr int k_dspark_conf_in_dim = k_hidden_dim + k_dspark_markov_rank;
inline constexpr int k_dspark_history_rows = k_window_tokens;  // a draft looks back this far

struct DSparkWeights {
    int num_layers = k_mtp_layers;
    int hidden = k_hidden_dim;
    int vocab = k_vocab_size;
    int experts = k_mtp_experts;
    int active_experts = k_mtp_experts;
    int top_k = k_mtp_top_k;
    int head_dim = k_head_dim;
    int q_heads = k_q_heads;
    int q_lora_rank = k_q_lora_rank;
    int o_lora_rank = k_o_lora_rank;
    int o_groups = k_o_groups;
    int markov_rank = k_dspark_markov_rank;
    int hc_count = k_hc_count;
    float rms_eps = k_rms_norm_eps;
    float swiglu_limit = k_swiglu_limit;
    float routed_scaling_factor = k_routed_scaling_factor;

    weights::Dense main_proj{};
    const float* main_norm = nullptr;
    const float* final_norm = nullptr;
    weights::Dense markov_w1{};
    weights::Dense markov_w2{};
    const float* conf_proj = nullptr;
    int32_t noise_token = k_dspark_noise_token_id;
    int num_taps = 3;

    std::vector<LayerWeights> layers;
    std::vector<int32_t> active_expert_ids;
    std::vector<cuda::DeviceBuffer> gpu_bufs;
    uint64_t profile_hash = 0;
    uint64_t weights_hash = 0;
};

struct DSparkStepMeta {
    int32_t anchor_token = 0;
    int32_t pos = 0;
    int32_t n_out = k_dspark_max_draft;
    int32_t ring_slots = k_window_ring_slots;
    float temperature = 0.0f;
    uint64_t seed = 0;
};
static_assert(std::is_trivially_copyable_v<DSparkStepMeta>);

namespace dk {

void fill_block_tokens(const int32_t* anchor_dev, int32_t noise_token, int block_size,
                       int32_t* out_tokens_dev, Stream stream);

// The four steps of one guessed word. `chance`: where the chance is that all guesses up to this word are right; when that is below `least`
// the steps leave at once and their results mean nothing. Null: always done.
// 1. feature = w1[previous token], zeros if there is no such word.
void markov_feature(const int32_t* prev_tok_dev, const __nv_bfloat16* w1_bf16, int vocab, int rank, const float* chance, float least,
                    __nv_bfloat16* out_feat_bf16, Stream stream);
// 2. How sure the drafter is of this word, and out_chance[0] = that * out_chance[-1] (the first word: that alone). 0 behind an unwanted word.
// It looks at the word before, never at the word itself: only so may it decide whether the word is used without bending what is drawn.
void rate_guess(const __nv_bfloat16* state_bf16, const __nv_bfloat16* feat_bf16, const float* conf_w_f32, int hidden, int rank, bool is_first,
                float least, float* out_conf, float* out_chance, Stream stream);
// 3 and 4. logits += w2 * feature, then one word:
// temperature 0: the best one, the first of equals; else a draw from softmax(logits / temperature) over all words, so the
// logits as they stand afterwards are what head::verify_accept needs to accept or refuse it fairly.
// feature or w2 null: the logits stay as they are. block_best: pick_scratch_bytes.
void markov_pick(float* logits_f32, const __nv_bfloat16* feat_bf16, const __nv_bfloat16* w2_bf16, int vocab, int rank, float temperature,
                 uint64_t seed, int pos, const float* chance, float least, float2* block_best, int32_t* out_tok_dev, Stream stream);
constexpr std::size_t pick_scratch_bytes(int vocab) noexcept { return (static_cast<std::size_t>(vocab) + 255u) / 256u * 8u; }

void eval_conf_pre_norm(const __nv_bfloat16* hcout_pre_norm_bf16,
                        const __nv_bfloat16* markov_feat_bf16, const float* conf_w_f32,
                        int hidden, int markov_dim, int n_out, float* out_conf_f32, Stream stream);

void remap_expert_indices(const int32_t* local_idx, const int32_t* active_map, int count,
                          int32_t* global_idx, Stream stream);

}  // namespace dk

std::vector<int32_t> load_expert_profile(const std::filesystem::path& path, int max_experts,
                                         int max_active, uint64_t& out_hash);

std::unique_ptr<DSparkWeights> load_dspark_weights(const std::filesystem::path& weights_path,
                                                   const ModelConfig& cfg,
                                                   const draft::Settings& settings,
                                                   const gpu::Facts& facts, Stream stream);

// A drafter in a GGUF file of its own. Its experts are layers of the target's CPU pool (LoadedWeights::drafter_spill_index).
std::unique_ptr<DSparkWeights> load_dspark_gguf(const checkpoint::Bundle& bundle, const LoadedWeights& target, Stream stream);

// What the drafter needs from the runtime when its experts are in the target's CPU pool.
struct DSparkPool {
    SpillMoe* spill = nullptr;
    std::function<void()> begin;         // before the first launch of a draft
    std::function<void(int rows)> end;   // after the last one
};

class DeepSeekDSpark final : public draft::Drafter {
  public:
    DeepSeekDSpark(std::unique_ptr<DSparkWeights> weights, const draft::SharedWeights& shared,
                   const draft::Settings& settings, const gpu::Facts& facts,
                   const gpu::Paths& paths, Stream stream, DSparkPool pool = {});
    ~DeepSeekDSpark() noexcept override;

    DeepSeekDSpark(const DeepSeekDSpark&) = delete;
    DeepSeekDSpark& operator=(const DeepSeekDSpark&) = delete;

    draft::Kind kind() const noexcept override { return draft::Kind::dspark; }
    std::string_view display_name() const noexcept override { return "deepseek-dspark"; }
    bool has_taps() const noexcept override { return true; }
    std::span<const int> requested_tap_layers() const noexcept override { return tap_layers_; }
    int max_tokens() const noexcept override { return max_draft_tokens_; }
    uint64_t fingerprint_hash() const noexcept override { return fingerprint_; }
    draft::Proposal proposal_buffers() const noexcept override;

    void reset(Stream stream) override;
    void note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                     int start_token_pos, Stream stream) override;
    draft::Proposal propose(int32_t anchor_token, int token_pos, float temperature, uint64_t seed,
                            Stream stream) override;
    draft::Proposal advance(std::span<const int32_t> verified_tokens,
                            const int32_t* verified_tokens_dev,
                            const uint16_t* verified_taps_bf16_dev, int first_verified_pos,
                            float temperature, uint64_t seed, Stream stream) override;
    void finish_round(std::span<const int32_t> accepted_tokens, const int32_t* accepted_tokens_dev,
                      const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                      Stream stream) override;

    // Rows [from, to) of the history are in the rings.
    int history_from() const noexcept { return history_from_; }
    int history_to() const noexcept { return history_to_; }
    // All rows that a draft at this position looks at are there.
    bool can_draft_at(int pos) const noexcept {
        return pos > 0 && pos == history_to_ && history_from_ <= std::max(0, pos - k_dspark_history_rows);
    }
    void reset_slot(int32_t slot_id, Stream stream) override;
    void retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream stream) override;

    bool uses_mapped_meta() const noexcept { return static_cast<bool>(mapped_meta_); }
    const DSparkWeights& weights() const noexcept { return *weights_; }

    void save_checkpoint(Stream stream) override;
    void restore_checkpoint(Stream stream) override;
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override;
    std::vector<DeviceSpan> checkpoint_write_spans() override;
    std::span<const int32_t> context_tokens() const noexcept override { return ctx_tokens_; }
    bool adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream stream) override;

  private:
    void init_meta_storage();
    void upload_step_meta(const DSparkStepMeta& meta, Stream stream);
    // Taps of the tokens at pos0, pos0 + 1, ...: rows of num_taps * hidden values. The last ones that fit are kept.
    void add_history(const __nv_bfloat16* taps, int rows, int pos0, Stream stream);
    void emit_history(nn::Ctx& c, const __nv_bfloat16* taps, int rows, int pos0) const;
    void emit_block(nn::Ctx& c, int pos, int rows) const;
    void emit_rating(int row, float least, Stream stream) const;
    void emit_head(nn::Ctx& c, int pos, int rows, float temperature, uint64_t seed, float least) const;
    float least_chance() const noexcept { return settings_.min_confidence_explicit ? settings_.min_confidence : k_dspark_least_chance; }
    void forget_from(int pos) noexcept;
    const DSparkStepMeta* step_meta_dev() const noexcept {
        return static_cast<const DSparkStepMeta*>(mapped_meta_ ? mapped_meta_.device_ptr() : meta_dev_.data());
    }

    std::unique_ptr<DSparkWeights> weights_;
    draft::SharedWeights shared_{};
    draft::Settings settings_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    DSparkPool pool_{};
    int max_draft_tokens_ = k_dspark_max_draft;
    int ring_slots_ = k_window_ring_slots;
    uint64_t fingerprint_ = 0;
    std::array<int, 3> tap_layers_ = k_default_tap_layers;

    Stream main_stream_ = nullptr;
    std::vector<cuda::DeviceBuffer> window_rings_;
    int history_from_ = 0;
    int history_to_ = 0;
    bool is_restored_ = false;  // from a checkpoint; the engine then calls reset_slot once, which must leave it

    cuda::MappedHost mapped_meta_;
    cuda::PinnedHost pinned_meta_;
    DSparkStepMeta pageable_meta_{};
    cuda::DeviceBuffer meta_dev_;
    bool noted_unmapped_meta_ = false;

    cuda::Arena scratch_;
    cuda::DeviceBuffer hcout_pre_norm_dev_;
    cuda::DeviceBuffer hcout_post_norm_dev_;
    cuda::DeviceBuffer logits_dev_;
    cuda::DeviceBuffer prop_tokens_dev_;
    cuda::DeviceBuffer prop_conf_dev_;    // of each word alone
    cuda::DeviceBuffer prop_chance_dev_;  // of the word and all before it
    cuda::DeviceBuffer prop_count_dev_;
    cuda::DeviceBuffer markov_feat_dev_;

    cuda::PinnedHost host_out_;  // tokens, confidences, chances

    std::vector<int32_t> ctx_tokens_;
    std::vector<cuda::DeviceBuffer> ckpt_rings_;
    std::vector<int32_t> ckpt_ctx_tokens_;
    std::array<int, 2> ckpt_history_{};
};

}  // namespace seppia::models::deepseek
