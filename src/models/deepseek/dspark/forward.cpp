#include "models/deepseek/dspark.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/mla.h"
#include "kernels/blas/blas.h"
#include "kernels/blas/bf16_gemm_sm70.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"
#include "models/deepseek/engram.h"
#include "nn/ctx.h"
#include "nn/embedding.h"
#include "nn/head.h"
#include "nn/linear.h"
#include "nn/mla.h"
#include "nn/mlp.h"
#include "nn/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace seppia::models::deepseek {
namespace {

kernels::attn::mla::RopeSpec dspark_rope_spec() noexcept {
    return kernels::attn::mla::RopeSpec{
        .theta = k_rope_theta_local,
        .rotary_dim = k_rope_dim,
        .scale = 1.0f,
        .yarn_attn_scale = 1.0f,
        .yarn_beta_fast = k_yarn_beta_fast,
        .yarn_beta_slow = k_yarn_beta_slow,
        .orig_max_pos = 0,
    };
}


}  // namespace

void DeepSeekDSpark::upload_step_meta(const DSparkStepMeta& meta, Stream stream) {
    if (mapped_meta_) {
        std::memcpy(mapped_meta_.data(), &meta, sizeof(meta));
        return;
    }
    if (pinned_meta_) {
        std::memcpy(pinned_meta_.data(), &meta, sizeof(meta));
        CUDA_CHECK(cudaMemcpyAsync(meta_dev_.data(), pinned_meta_.data(), sizeof(meta),
                                   cudaMemcpyHostToDevice, stream));
    } else {
        pageable_meta_ = meta;
        CUDA_CHECK(cudaMemcpyAsync(meta_dev_.data(), &pageable_meta_, sizeof(meta),
                                   cudaMemcpyHostToDevice, stream));
    }
}

draft::Proposal DeepSeekDSpark::proposal_buffers() const noexcept {
    return draft::Proposal{
        .mode = draft::Mode::distribution,
        .tokens_dev = static_cast<const int32_t*>(prop_tokens_dev_.data()),
        .logits_dev = static_cast<const float*>(logits_dev_.data()),
        .confidences_dev = static_cast<const float*>(prop_conf_dev_.data()),
        .logits_stride_elems = weights_->vocab,
        .max_tokens = max_draft_tokens_,
        .host_count = max_draft_tokens_,
        .tree_spec_dev = nullptr,
    };
}

void DeepSeekDSpark::reset(Stream /*stream*/) {
    ctx_tokens_.clear();
    history_from_ = history_to_ = 0;
    is_restored_ = false;
}

void DeepSeekDSpark::reset_slot(int32_t slot_id, Stream stream) {
    if (slot_id != 0) return;
    if (is_restored_) {
        is_restored_ = false;
        return;
    }
    reset(stream);
}

void DeepSeekDSpark::retain_slot_prefix(int32_t slot_id, int prefix_tokens, Stream /*stream*/) {
    if (slot_id == 0) forget_from(prefix_tokens);
}

void DeepSeekDSpark::forget_from(int pos) noexcept {
    pos = std::max(pos, 0);
    history_to_ = std::min(history_to_, pos);
    history_from_ = std::min(history_from_, history_to_);
    if (static_cast<std::size_t>(pos) < ctx_tokens_.size()) ctx_tokens_.resize(static_cast<std::size_t>(pos));
}

void DeepSeekDSpark::add_history(const __nv_bfloat16* taps, int rows, int pos0, Stream stream) {
    if (rows <= 0) return;
    if (pos0 > history_to_) history_from_ = pos0;  // a gap: what was there before is of no use
    if (pos0 < history_to_) forget_from(pos0);
    const int skip = std::max(0, rows - k_dspark_history_rows);
    if (skip > 0) history_from_ = pos0 + skip;
    nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
    emit_history(c, taps + static_cast<std::size_t>(skip) * weights_->num_taps * weights_->hidden, rows - skip, pos0 + skip);
    history_to_ = pos0 + rows;
    history_from_ = std::max(history_from_, history_to_ - ring_slots_);
}

void DeepSeekDSpark::emit_history(nn::Ctx& c, const __nv_bfloat16* taps, int rows, int pos0) const {
    auto frame = c.scope();
    const bool live = !c.is_measuring();
    const int hidden = weights_->hidden, dim = weights_->head_dim;
    auto h = c.alloc<__nv_bfloat16>(rows, hidden);
    auto kv = c.alloc<__nv_bfloat16>(rows, dim);
    const nn::Linear fc{.w = weights_->main_proj, .facts = &facts_, .paths = &paths_};
    fc.forward(c, nn::Tensor<const __nv_bfloat16>{taps, rows, weights_->num_taps * hidden}, h);
    if (live) kernels::norm::rms_norm(h.data, weights_->main_norm, rows, hidden, weights_->rms_eps, h.data, c.stream);
    for (int l = 0; l < weights_->num_layers; ++l) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(l)];
        const nn::Linear wkv{.w = lw.wkv_a, .facts = &facts_, .paths = &paths_};
        wkv.forward(c, h, kv);
        if (!live) continue;
        kernels::norm::rms_norm(kv.data, lw.kv_norm, rows, dim, weights_->rms_eps, kv.data, c.stream);
        nn::DualLatentCacheView view{};
        view.window_ring = const_cast<void*>(window_rings_[static_cast<std::size_t>(l)].data());
        view.ring_slots = ring_slots_;
        view.kv_format = kernels::attn::mla::LatentKvFormat::fp16;
        nn::store_window_rows(c, kv, dspark_rope_spec(), dim, k_rope_dim, pos0, view);
    }
}

void DeepSeekDSpark::note_prompt(std::span<const int32_t> tokens, const uint16_t* taps_bf16_dev,
                                 int start_token_pos, Stream stream) {
    if (start_token_pos == 0) reset(stream);
    ctx_tokens_.insert(ctx_tokens_.end(), tokens.begin(), tokens.end());
    if (taps_bf16_dev == nullptr) return;  // no rows for these tokens: the next history begins behind a gap
    add_history(reinterpret_cast<const __nv_bfloat16*>(taps_bf16_dev), static_cast<int>(tokens.size()), start_token_pos, stream);
}

// One row per draft token wanted: the last token, then the noise token. Every row sees the last rows of the history and the block.
void DeepSeekDSpark::emit_block(nn::Ctx& c, int pos, int rows) const {
    auto frame = c.scope();
    const bool live = !c.is_measuring();
    const int hidden = weights_->hidden, hc = weights_->hc_count, top_k = weights_->top_k, experts = weights_->active_experts;
    const auto n_vals = static_cast<std::size_t>(rows) * hidden;

    auto toks = c.alloc<int32_t>(rows, 1);
    auto emb = c.alloc<__nv_bfloat16>(rows, hidden);
    auto x_a = c.alloc<__nv_bfloat16>(rows * hc, hidden);
    auto x_b = c.alloc<__nv_bfloat16>(rows * hc, hidden);
    auto pre_a = c.alloc<float>(rows, hc);
    auto pre_b = c.alloc<float>(rows, hc);
    auto post_mix = c.alloc<float>(rows, hc);
    auto comb_mix = c.alloc<float>(rows, hc * hc);
    auto mix_parts = c.alloc<float>(1, static_cast<int>(kernels::norm::mhc::mix_scratch_floats(rows, hc)));
    auto sub_in = c.alloc<__nv_bfloat16>(rows, hidden);
    auto norm_in = c.alloc<__nv_bfloat16>(rows, hidden);
    auto sub_out = c.alloc<__nv_bfloat16>(rows, hidden);

    if (live) dk::fill_block_tokens(&step_meta_dev()->anchor_token, weights_->noise_token, rows, toks.data, c.stream);
    nn::Embedding{.table = shared_.embed}.forward(c, toks.data, rows, emb);
    if (live) {
        ek::repeat_streams_bf16(emb.data, x_a.data, rows, hidden, hc, c.stream);
        ek::init_pre_mix_f32(pre_a.data, rows, hc, c.stream);
    }
    kernels::norm::mhc::Params mix{
        .hidden = hidden,
        .hc_count = hc,
        .sinkhorn_iters = k_hc_sinkhorn_iters,
        .rms_eps = k_mhc_rms_eps,
        .sinkhorn_eps = k_hc_eps,
    };

    for (int l = 0; l < weights_->num_layers; ++l) {
        const LayerWeights& lw = weights_->layers[static_cast<std::size_t>(l)];
        mix.fn_is_f32 = lw.is_hc_fn_f32;
        // Each half collapses with the pre-mix of the half before it.
        if (live) {
            kernels::norm::mhc::compute_mixes(x_a.data, rows, lw.hc_attn_fn.data, lw.hc_attn_scale, lw.hc_attn_bias, pre_b.data,
                                              post_mix.data, comb_mix.data, mix_parts.data, mix, c.stream);
            kernels::norm::mhc::pre_collapse(x_a.data, pre_a.data, rows, hidden, hc, sub_in.data, c.stream);
            kernels::norm::rms_norm(sub_in.data, lw.input_norm, rows, hidden, weights_->rms_eps, norm_in.data, c.stream);
        }

        nn::DualLatentAttention attn{};
        attn.wq_a = lw.wq_a;
        attn.wq_b = lw.wq_b;
        attn.wkv_a = lw.wkv_a;
        attn.wo_a = lw.wo_a;
        attn.wo_b = lw.wo_b;
        attn.q_norm_w = lw.q_norm;
        attn.kv_norm_w = lw.kv_norm;
        attn.attn_sink = lw.attn_sink;
        attn.facts = &facts_;
        attn.paths = &paths_;
        attn.rope = dspark_rope_spec();
        attn.hidden = hidden;
        attn.q_heads = weights_->q_heads;
        attn.head_dim = weights_->head_dim;
        attn.rope_dim = k_rope_dim;
        attn.q_lora_rank = weights_->q_lora_rank;
        attn.o_lora_rank = weights_->o_lora_rank;
        attn.o_groups = weights_->o_groups;
        attn.window_size = k_dspark_history_rows;
        attn.rms_eps = weights_->rms_eps;
        attn.is_kv_source = false;
        attn.is_index_source = false;
        attn.is_bidirectional_block = true;
        nn::DualLatentCacheView view{};
        view.window_ring = live ? const_cast<void*>(window_rings_[static_cast<std::size_t>(l)].data()) : nullptr;
        view.ring_slots = ring_slots_;
        view.kv_format = kernels::attn::mla::LatentKvFormat::fp16;
        attn.forward(c, norm_in, pos, nullptr, view, sub_out, nullptr, nullptr, true);

        if (live) {
            kernels::norm::mhc::post_expand(sub_out.data, x_a.data, post_mix.data, comb_mix.data, rows, hidden, hc, x_b.data, c.stream);
            kernels::norm::mhc::compute_mixes(x_b.data, rows, lw.hc_ffn_fn.data, lw.hc_ffn_scale, lw.hc_ffn_bias, pre_a.data,
                                              post_mix.data, comb_mix.data, mix_parts.data, mix, c.stream);
            kernels::norm::mhc::pre_collapse(x_b.data, pre_b.data, rows, hidden, hc, sub_in.data, c.stream);
            kernels::norm::rms_norm(sub_in.data, lw.post_attn_norm, rows, hidden, weights_->rms_eps, norm_in.data, c.stream);
        }

        {
            auto tmp = c.scope();
            nn::MoE moe{};
            moe.experts = lw.experts;
            moe.router_w = static_cast<const __nv_bfloat16*>(lw.router_w);
            moe.router_bias = lw.router_bias;
            moe.facts = &facts_;
            moe.paths = &paths_;
            moe.shape = kernels::moe::Shape{
                .hidden = hidden,
                .inter = k_moe_inter_dim,
                .experts = experts,
                .top_k = top_k,
                .softcap_act = false,
                .swiglu_limit = weights_->swiglu_limit,
            };
            moe.router_score = RouterScore::softplus_sqrt;
            moe.routed_scaling_factor = weights_->routed_scaling_factor;
            auto logits = c.alloc<float>(rows, experts);
            auto ids = c.alloc<int32_t>(rows, top_k);
            auto wts = c.alloc<float>(rows, top_k);
            auto out = c.alloc<float>(rows, hidden);
            if (live) {
                kernels::blas::bf16_rows_f32(norm_in.data, rows, lw.router_w, experts, hidden, logits.data, c.stream);
                kernels::moe::topk(logits.data, lw.router_bias, rows, ids.data, wts.data, nullptr, c.stream, moe.shape,
                                   moe.router_score, moe.routed_scaling_factor);
            }
            if (lw.spill_index >= 0) {
                const bool pdl = paths_.pdl == gpu::PdlMode::on && facts_.has_pdl;
                auto places = c.alloc<int32_t>(rows, top_k);
                if (live) {
                    pool_.spill->record_layer_ring(lw.spill_index, rows, ids.data, places.data,
                                                   reinterpret_cast<const uint16_t*>(norm_in.data), c.stream, pdl, true);
                }
                moe.decode_chunked(c, norm_in, places.data, wts.data, out.data, {});
                if (live) {
                    pool_.spill->record_layer_merge(lw.spill_index, rows, ids.data, wts.data, out.data, false, nullptr, 0, c.stream,
                                                    pdl);
                }
            } else {
                moe.decode(c, norm_in, ids.data, wts.data, nullptr, nullptr, out.data);
            }
            if (live) kernels::norm::f32_to_bf16(out.data, sub_out.data, n_vals, c.stream);
        }
        if (lw.shared_gate.data != nullptr) {
            nn::Mlp shared{};
            shared.fc1 = nn::Linear{.w = lw.shared_gate, .facts = &facts_, .paths = &paths_};
            shared.up = nn::Linear{.w = lw.shared_up, .facts = &facts_, .paths = &paths_};
            shared.fc2 = nn::Linear{.w = lw.shared_down, .facts = &facts_, .paths = &paths_};
            shared.act = nn::Activation::swiglu;
            shared.act_clamp = weights_->swiglu_limit;
            shared.add_to(c, norm_in, sub_out);
        }
        if (live) {
            kernels::norm::mhc::post_expand(sub_out.data, x_b.data, post_mix.data, comb_mix.data, rows, hidden, hc, x_a.data, c.stream);
        }
    }
    if (!live) return;
    auto* const state = static_cast<__nv_bfloat16*>(const_cast<void*>(hcout_pre_norm_dev_.data()));
    kernels::norm::mhc::pre_collapse(x_a.data, pre_a.data, rows, hidden, hc, state, c.stream);
    kernels::norm::rms_norm(state, weights_->final_norm, rows, hidden, weights_->rms_eps,
                            static_cast<__nv_bfloat16*>(const_cast<void*>(hcout_post_norm_dev_.data())), c.stream);
}

// How likely the word of this row is right. Needs the word before it, not the output head.
void DeepSeekDSpark::emit_rating(int row, float least, Stream stream) const {
    const auto r = static_cast<std::size_t>(row), rank = static_cast<std::size_t>(weights_->markov_rank);
    auto* const feat = static_cast<__nv_bfloat16*>(const_cast<void*>(markov_feat_dev_.data())) + r * rank;
    auto* const chance = static_cast<float*>(const_cast<void*>(prop_chance_dev_.data())) + r;
    const float* const before = row > 0 && weights_->conf_proj != nullptr ? chance - 1 : nullptr;
    if (weights_->markov_w1.data != nullptr && weights_->markov_w2.data != nullptr) {
        dk::markov_feature(row == 0 ? &step_meta_dev()->anchor_token : static_cast<const int32_t*>(prop_tokens_dev_.data()) + (r - 1),
                           static_cast<const __nv_bfloat16*>(weights_->markov_w1.data), weights_->vocab, weights_->markov_rank, before, least,
                           feat, stream);
    } else {
        CUDA_CHECK(cudaMemsetAsync(feat, 0, rank * sizeof(__nv_bfloat16), stream));
    }
    if (weights_->conf_proj == nullptr) return;
    dk::rate_guess(static_cast<const __nv_bfloat16*>(hcout_pre_norm_dev_.data()) + r * static_cast<std::size_t>(weights_->hidden), feat,
                   weights_->conf_proj, weights_->hidden, weights_->markov_rank, row == 0, least,
                   static_cast<float*>(const_cast<void*>(prop_conf_dev_.data())) + r, chance, stream);
}

// The words, one after the other. The first row has been rated already.
void DeepSeekDSpark::emit_head(nn::Ctx& c, int pos, int rows, float temperature, uint64_t seed, float least) const {
    auto frame = c.scope();
    const int vocab = weights_->vocab, hidden = weights_->hidden, rank = weights_->markov_rank;
    auto* const logits = static_cast<float*>(const_cast<void*>(logits_dev_.data()));
    const nn::LmHead head{.w = shared_.unembed, .facts = &facts_, .paths = &paths_};
    head.forward(c, nn::Tensor<const __nv_bfloat16>{static_cast<const __nv_bfloat16*>(hcout_post_norm_dev_.data()), rows, hidden},
                 nn::Tensor<float>{logits, rows, vocab});
    auto best = c.alloc_ws(dk::pick_scratch_bytes(vocab));
    if (c.is_measuring()) return;

    const bool has_markov = weights_->markov_w1.data != nullptr && weights_->markov_w2.data != nullptr;
    for (int row = 0; row < rows; ++row) {
        const auto r = static_cast<std::size_t>(row);
        if (row > 0) emit_rating(row, least, c.stream);
        dk::markov_pick(logits + r * vocab, has_markov ? static_cast<const __nv_bfloat16*>(markov_feat_dev_.data()) + r * rank : nullptr,
                        static_cast<const __nv_bfloat16*>(weights_->markov_w2.data), vocab, rank, temperature, seed, pos + row,
                        static_cast<const float*>(prop_chance_dev_.data()) + r, least, static_cast<float2*>(best.data),
                        static_cast<int32_t*>(const_cast<void*>(prop_tokens_dev_.data())) + r, c.stream);
    }
}

draft::Proposal DeepSeekDSpark::propose(int32_t anchor_token, int token_pos, float temperature,
                                        uint64_t seed, Stream stream) {
    draft::Proposal prop = proposal_buffers();
    prop.host_count = 0;
    if (!can_draft_at(token_pos)) return prop;  // part of the text before is unknown to the drafter

    const int rows = max_draft_tokens_;
    upload_step_meta(DSparkStepMeta{.anchor_token = anchor_token, .pos = token_pos, .n_out = rows, .ring_slots = ring_slots_,
                                    .temperature = temperature, .seed = seed},
                     stream);
    const bool in_pool = pool_.spill != nullptr && pool_.begin && pool_.end;
    if (in_pool) pool_.begin();
    {
        nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
        emit_block(c, token_pos, rows);
    }
    history_from_ = std::max(history_from_, token_pos + rows - ring_slots_);  // the draft's own rows took the place of the oldest
    if (in_pool) pool_.end(rows);

    const auto n = static_cast<std::size_t>(rows);
    auto* const host_tokens = reinterpret_cast<int32_t*>(host_out_.data());
    auto* const host_conf = reinterpret_cast<float*>(host_tokens + k_dspark_max_draft);
    auto* const host_chance = host_conf + k_dspark_max_draft;
    const bool is_logged = std::getenv("SEPPIA_ROUND_LOG") != nullptr;
    const float wanted = least_chance(), least = is_logged ? 0.0f : wanted;  // the log shows all words
    emit_rating(0, least, stream);
    CUDA_CHECK(cudaMemcpyAsync(host_chance, prop_chance_dev_.data(), sizeof(float), cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    if (!(host_chance[0] >= least)) {  // the usual end where the text is hard to guess: no output head, no words
        prop.max_tokens = 0;
        return prop;
    }
    {
        nn::Ctx c = nn::Ctx::over(scratch_.data(), scratch_.capacity_bytes(), stream);
        emit_head(c, token_pos, rows, temperature, seed, least);
    }
    CUDA_CHECK(cudaMemcpyAsync(host_tokens, prop_tokens_dev_.data(), n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_conf, prop_conf_dev_.data(), n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_chance, prop_chance_dev_.data(), n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    cuda::sync_download(stream);
    int keep = 0;
    while (keep < rows && host_chance[keep] >= wanted) ++keep;
    if (is_logged) {
        std::string line = "draft at " + std::to_string(token_pos) + " after " + std::to_string(anchor_token) + ":";
        for (int i = 0; i < rows; ++i) {
            std::array<char, 48> part{};
            std::snprintf(part.data(), part.size(), " %d (%.3f)", host_tokens[i], static_cast<double>(host_conf[i]));
            line += part.data();
        }
        std::fprintf(stderr, "%s, %d kept\n", line.c_str(), keep);
    }
    prop.host_count = keep;
    prop.max_tokens = keep;
    if (temperature <= 0.0f) {
        prop.mode = draft::Mode::greedy_only;
        prop.logits_dev = nullptr;
    }
    return prop;
}

draft::Proposal DeepSeekDSpark::advance(std::span<const int32_t> verified_tokens,
                                        const int32_t* /*verified_tokens_dev*/,
                                        const uint16_t* verified_taps_bf16_dev,
                                        int first_verified_pos, float temperature, uint64_t seed,
                                        Stream stream) {
    SEPPIA_CHECK(!verified_tokens.empty(), "deepseek::DeepSeekDSpark::advance: empty verified");
    SEPPIA_CHECK(first_verified_pos >= 1,
                 "deepseek::DeepSeekDSpark::advance: first_verified_pos must be >= 1");
    const int rows = static_cast<int>(verified_tokens.size()), from = first_verified_pos - 1;
    if (verified_taps_bf16_dev != nullptr) {
        add_history(reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev), rows, from, stream);
    }
    ctx_tokens_.insert(ctx_tokens_.end(), verified_tokens.begin(), verified_tokens.end());
    return propose(verified_tokens.back(), from + rows, temperature, seed, stream);
}

void DeepSeekDSpark::finish_round(std::span<const int32_t> accepted_tokens,
                                  const int32_t* /*accepted_tokens_dev*/,
                                  const uint16_t* verified_taps_bf16_dev, int first_accepted_pos,
                                  Stream stream) {
    if (first_accepted_pos < 1) return;
    // The first row is the token that the round began with, at the place before.
    if (verified_taps_bf16_dev != nullptr) {
        add_history(reinterpret_cast<const __nv_bfloat16*>(verified_taps_bf16_dev), static_cast<int>(accepted_tokens.size()) + 1,
                    first_accepted_pos - 1, stream);
    }
    ctx_tokens_.insert(ctx_tokens_.end(), accepted_tokens.begin(), accepted_tokens.end());
}

// About 2 MB on the card, beside the model's own parked state.
void DeepSeekDSpark::save_checkpoint(Stream stream) {
    ckpt_history_ = {history_from_, history_to_};
    ckpt_ctx_tokens_ = ctx_tokens_;
    if (ckpt_rings_.empty()) {
        for (const auto& r : window_rings_) ckpt_rings_.emplace_back(r.bytes());
    }
    for (std::size_t i = 0; i < window_rings_.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(ckpt_rings_[i].data(), window_rings_[i].data(), window_rings_[i].bytes(), cudaMemcpyDeviceToDevice, stream));
    }
}

void DeepSeekDSpark::restore_checkpoint(Stream stream) {
    if (ckpt_rings_.empty()) return reset(stream);
    history_from_ = ckpt_history_[0];
    history_to_ = ckpt_history_[1];
    ctx_tokens_ = ckpt_ctx_tokens_;
    for (std::size_t i = 0; i < window_rings_.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(window_rings_[i].data(), ckpt_rings_[i].data(), ckpt_rings_[i].bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    is_restored_ = true;
}

std::vector<ConstDeviceSpan> DeepSeekDSpark::checkpoint_read_spans() const {
    std::vector<ConstDeviceSpan> spans;
    for (const auto& r : window_rings_) spans.push_back({r.data(), r.bytes()});
    return spans;
}

std::vector<DeviceSpan> DeepSeekDSpark::checkpoint_write_spans() {
    std::vector<DeviceSpan> spans;
    for (auto& r : window_rings_) spans.push_back({r.data(), r.bytes()});
    return spans;
}

// The rings have just been filled from a saved state whose text was ctx_tokens long. It held its last rows, and perhaps rows of a
// draft behind them, so of the ring only the part that a draft looks at counts.
bool DeepSeekDSpark::adopt_checkpoint(std::span<const int32_t> ctx_tokens, Stream /*stream*/) {
    ctx_tokens_.assign(ctx_tokens.begin(), ctx_tokens.end());
    history_to_ = static_cast<int>(ctx_tokens.size());
    history_from_ = std::max(0, history_to_ - k_dspark_history_rows);
    return true;
}

}  // namespace seppia::models::deepseek
