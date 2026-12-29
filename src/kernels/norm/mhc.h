#pragma once

#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::norm::mhc {

struct Params {
    int hidden = 5120;
    int hc_count = 4;
    int sinkhorn_iters = 20;
    float rms_eps = 1e-20f;
    float sinkhorn_eps = 1e-6f;
    bool fn_is_f32 = false;  // the mixing matrix is f32 instead of bf16
};

static_assert(std::is_trivially_copyable_v<Params>);
static_assert(!std::is_polymorphic_v<Params>);

// Floats of scratch memory for compute_mixes.
constexpr std::size_t mix_scratch_floats(int tokens, int hc_count) noexcept {
    return static_cast<std::size_t>(tokens) * static_cast<std::size_t>((2 * hc_count + hc_count * hc_count + 1) * hc_count);
}

void compute_mixes(const void* x_bf16, int tokens, const void* hc_fn,
                   const float* hc_alpha_f32, const float* hc_bias_f32, float* pre_out_f32,
                   float* post_out_f32, float* comb_out_f32, float* scratch_f32, const Params& params, Stream stream);

void pre_collapse(const void* x_bf16, const float* pre_mix_f32, int tokens, int hidden,
                  int hc_count, void* out_bf16, Stream stream);

void post_expand(const void* sub_bf16, const void* res_bf16, const float* post_mix_f32,
                 const float* comb_f32, int tokens, int hidden, int hc_count, void* out_bf16,
                 Stream stream);

// post_expand, pre_collapse and rms_norm in one kernel, with the same bits: between two halves of a layer most of a small kernel's time is
// its start. If sub_f32 is given it is rounded first and sub_bf16 added to it (the experts' sum and the shared expert).
struct ExpandToNormArgs {
    const float* sub_f32 = nullptr;
    const void* sub_bf16 = nullptr;
    const void* res_bf16 = nullptr;
    const float* post_mix = nullptr;
    const float* comb = nullptr;
    const float* pre_mix = nullptr;  // of the half that follows
    const float* norm_w = nullptr;
    void* out_bf16 = nullptr;
    void* norm_out_bf16 = nullptr;
    float eps = 0.0f;
    int tokens = 0;
    int hidden = 0;
};
bool can_expand_to_norm(int tokens, int hidden, int hc_count) noexcept;
void expand_to_norm(const ExpandToNormArgs& args, Stream stream);

// pre_collapse of post_expand without its `sub` part: what the next half sees of the streams alone.
void pre_collapse_carried(const void* res_bf16, const float* comb_f32, const float* pre_mix_f32, int tokens, int hidden, int hc_count,
                          void* out_bf16, Stream stream);

void mean_streams(const void* x_bf16, int tokens, int hidden, int hc_count, void* out_bf16,
                  Stream stream);

}  // namespace seppia::kernels::norm::mhc
