#include "models/common/spill/host.h"
#include "models/common/spill/mxfp4_s16.h"
#include "models/common/spill/quant_rows.h"

#include "core/check.h"
#include "core/convert.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace seppia::models {
namespace {

using detail::k_mxfp4_block_bytes;
using detail::k_mxfp4_qk;
constexpr int k_spin_check_stride = 256;
constexpr int k_worker_spin_us = 4000;
constexpr int k_part_gate_rows = 16;  // rows per task when the experts are divided over CPU nodes
constexpr int k_part_down_rows = 64;
constexpr int k_batch_gate_rows = 96, k_batch_down_rows = 128;  // for many tokens per expert
constexpr int k_caller_spin_us = 2000;

constexpr std::array<float, 16> k_e2m1_f32 = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

struct AlignedBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    AlignedBuffer() noexcept = default;
    explicit AlignedBuffer(std::size_t n_bytes) {
        if (n_bytes > 0) {
            ptr = os::alloc_aligned(n_bytes, 64);
            bytes = n_bytes;
        }
    }
    ~AlignedBuffer() noexcept {
        if (ptr != nullptr) os::free_aligned(ptr);
    }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), bytes(std::exchange(other.bytes, 0)) {}
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) os::free_aligned(ptr);
            ptr = std::exchange(other.ptr, nullptr);
            bytes = std::exchange(other.bytes, 0);
        }
        return *this;
    }

    template <class T>
    T* as() noexcept {
        return static_cast<T*>(ptr);
    }
    template <class T>
    const T* as() const noexcept {
        return static_cast<const T*>(ptr);
    }
};

float round_bf16_host(float x) noexcept { return bf16_to_f32(f32_to_bf16(x)); }

struct alignas(64) ExpertEpochState {
    std::atomic<int> gu_left{0};
    std::atomic<int> parts_left{0};
    std::atomic<uint8_t> ready{0};
    int expert_id = -1;
    int pair_count = 0;
    int pair_indices[k_spill_max_decode_rows]{};
    int row_indices[k_spill_max_decode_rows]{};
};

struct alignas(64) WorkerScratch {
    AlignedBuffer x_bf16_buf;
    AlignedBuffer x_f32_buf;
    AlignedBuffer temp_gu_buf;
    AlignedBuffer temp_down_buf;
    AlignedBuffer fused_acc_buf;
};

void dispatch_matvec_bf16(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end,
                          int cols, const uint16_t* x_bf16, int nt, float* y_out,
                          int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_bf16) {
        detail::mxfp4_matvec_avx512_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                         y_stride);
    } else {
        detail::mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out,
                                         y_stride);
    }
}

void dispatch_matvec_f32(CpuMoeIsa isa, const uint8_t* w_base, int row_begin, int row_end, int cols,
                         const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    if (isa == CpuMoeIsa::avx512_vnni) {
        detail::mxfp4_matvec_avx512_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                        y_stride);
    } else if (isa == CpuMoeIsa::avx2) {
        detail::mxfp4_matvec_avx2(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
    } else {
        detail::mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out,
                                        y_stride);
    }
}

void eval_up_act_row_scalar(kernels::UpActMode mode, const float* gate, const float* up, int count,
                            float swiglu_limit, float act_clamp, float* dst) noexcept {
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(eval_up_act_host(mode, gate[c], 0.0f, swiglu_limit, act_clamp));
        }
    } else if (mode == kernels::UpActMode::gated_interleaved ||
               mode == kernels::UpActMode::gated_interleaved_softcap) {
        for (int c = 0; c < count; ++c) {
            dst[c] = round_bf16_host(
                eval_up_act_host(mode, gate[2 * c], gate[2 * c + 1], swiglu_limit, act_clamp));
        }
    } else {
        for (int c = 0; c < count; ++c) {
            dst[c] =
                round_bf16_host(eval_up_act_host(mode, gate[c], up[c], swiglu_limit, act_clamp));
        }
    }
}

}  // namespace

LayerLruState::LayerLruState(int experts, int slots, LruPolicyConfig cfg) {
    reset(experts, slots, cfg);
}

void LayerLruState::reset(int experts, int slots, LruPolicyConfig cfg) {
    SEPPIA_CHECK(experts >= 0 && slots >= 0, "LayerLruState::reset: negative count");
    experts_ = experts;
    capacity_slots_ = slots;
    live_slots_ = slots;
    cfg_ = cfg;
    stamp_clock_ = 0;
    tokens_seen_ = 0;
    next_use_decay_tokens_ =
        cfg_.use_half_life_tokens > 0 ? static_cast<uint64_t>(cfg_.use_half_life_tokens) : 0;
    next_victim_decay_tokens_ =
        cfg_.victim_half_life_tokens > 0 ? static_cast<uint64_t>(cfg_.victim_half_life_tokens) : 0;
    is_dirty_ = true;
    promo_in_flight_ = false;
    has_spec_snapshot_ = false;

    expert_to_slot_.assign(static_cast<std::size_t>(experts_), -1);
    slot_to_expert_.assign(static_cast<std::size_t>(capacity_slots_), -1);
    slot_state_.assign(static_cast<std::size_t>(capacity_slots_), SlotState::empty);
    slot_stamp_.assign(static_cast<std::size_t>(capacity_slots_), 0);
    slot_looks_.assign(static_cast<std::size_t>(capacity_slots_), 0);
    use_count_.assign(static_cast<std::size_t>(experts_), 0);
    scratch_in_window_.assign(static_cast<std::size_t>(experts_), 0);
}

void LayerLruState::seed_initial(int live_slots) {
    const int clamped = std::clamp(live_slots, 0, capacity_slots_);
    live_slots_ = clamped;
    const int n = std::min(live_slots_, experts_);
    std::vector<int32_t> initial(static_cast<std::size_t>(n));
    for (int s = 0; s < n; ++s) initial[static_cast<std::size_t>(s)] = s;
    seed_experts(initial);
}

void LayerLruState::seed_experts(std::span<const int32_t> experts) {
    std::fill(expert_to_slot_.begin(), expert_to_slot_.end(), -1);
    std::fill(slot_to_expert_.begin(), slot_to_expert_.end(), -1);
    std::fill(slot_state_.begin(), slot_state_.end(), SlotState::empty);
    std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0);
    std::fill(slot_looks_.begin(), slot_looks_.end(), 0);
    promo_in_flight_ = false;
    int slot = 0;
    for (int32_t e : experts) {
        if (slot >= live_slots_) break;
        if (e < 0 || e >= experts_) continue;
        const auto eu = static_cast<std::size_t>(e);
        if (expert_to_slot_[eu] >= 0) continue;
        const auto su = static_cast<std::size_t>(slot);
        expert_to_slot_[eu] = slot;
        slot_to_expert_[su] = e;
        slot_state_[su] = SlotState::resident;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] = 1;
        ++slot;
    }
    is_dirty_ = true;
}

void LayerLruState::warm_slot(int slot, int32_t expert) {
    if (slot < 0 || slot >= live_slots_ || expert < 0 || expert >= experts_) return;
    const auto su = static_cast<std::size_t>(slot);
    const auto eu = static_cast<std::size_t>(expert);
    if (expert_to_slot_[eu] == slot && slot_state_[su] == SlotState::resident) return;
    if (expert_to_slot_[eu] >= 0 || slot_state_[su] == SlotState::in_flight) return;
    if (promo_in_flight_) {
        for (int s = 0; s < live_slots_; ++s) {
            const auto idx = static_cast<std::size_t>(s);
            if (slot_state_[idx] == SlotState::in_flight && slot_to_expert_[idx] == expert) {
                return;
            }
        }
    }
    const int32_t old_e = slot_to_expert_[su];
    if (old_e >= 0 && old_e < experts_ && expert_to_slot_[static_cast<std::size_t>(old_e)] == slot) {
        expert_to_slot_[static_cast<std::size_t>(old_e)] = -1;
    }
    slot_to_expert_[su] = expert;
    expert_to_slot_[eu] = slot;
    slot_state_[su] = SlotState::resident;
    slot_stamp_[su] = ++stamp_clock_;
    slot_looks_[su] = std::max(1, std::min(cfg_.look_cap, use_count_[eu]));
    is_dirty_ = true;
}

void LayerLruState::resize_live_slots(int new_live_slots) {
    const int clamped = std::clamp(new_live_slots, 0, capacity_slots_);
    if (clamped < live_slots_) {
        for (int s = clamped; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            const int e = slot_to_expert_[su];
            if (e >= 0 && e < experts_ && expert_to_slot_[static_cast<std::size_t>(e)] == s) {
                expert_to_slot_[static_cast<std::size_t>(e)] = -1;
            }
            slot_to_expert_[su] = -1;
            slot_state_[su] = SlotState::empty;
            slot_stamp_[su] = 0;
            slot_looks_[su] = 0;
        }
        is_dirty_ = true;
    }
    live_slots_ = clamped;
    promo_in_flight_ = false;
    for (int s = 0; s < live_slots_; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::in_flight) {
            promo_in_flight_ = true;
            break;
        }
    }
}

void LayerLruState::begin_spec_window() {
    has_spec_snapshot_ = true;
    snap_stamp_clock_ = stamp_clock_;
    snap_tokens_seen_ = tokens_seen_;
    snap_next_use_decay_tokens_ = next_use_decay_tokens_;
    snap_next_victim_decay_tokens_ = next_victim_decay_tokens_;
    snap_slot_stamp_ = slot_stamp_;
    snap_slot_looks_ = slot_looks_;
    snap_use_count_ = use_count_;
}

void LayerLruState::advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                            bool allow_claims, int layer_id,
                                            std::vector<PromoClaim>* claims_out) {
    if (rows <= 0 || top_k <= 0 || experts_ <= 0) return;
    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= total_pairs, "LayerLruState: ids span smaller than rows * top_k");

    tokens_seen_ += static_cast<uint64_t>(rows);
    if (cfg_.use_half_life_tokens > 0 && next_use_decay_tokens_ > 0) {
        while (tokens_seen_ >= next_use_decay_tokens_) {
            for (int& c : use_count_) c >>= 1;
            next_use_decay_tokens_ += static_cast<uint64_t>(cfg_.use_half_life_tokens);
        }
    }
    if (cfg_.victim_half_life_tokens > 0 && next_victim_decay_tokens_ > 0) {
        while (tokens_seen_ >= next_victim_decay_tokens_) {
            for (int s = 0; s < live_slots_; ++s) {
                slot_looks_[static_cast<std::size_t>(s)] >>= 1;
            }
            next_victim_decay_tokens_ += static_cast<uint64_t>(cfg_.victim_half_life_tokens);
        }
    }

    std::fill(scratch_in_window_.begin(), scratch_in_window_.end(), 0);
    for (std::size_t i = 0; i < total_pairs; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && e < experts_) scratch_in_window_[static_cast<std::size_t>(e)] = 1;
    }

    const int max_claims =
        (cfg_.max_claims_per_row > 0)
            ? static_cast<int>(std::min<int64_t>(
                  static_cast<int64_t>(rows) * static_cast<int64_t>(cfg_.max_claims_per_row),
                  std::numeric_limits<int>::max()))
            : 0;
    int emitted = 0;

    for (std::size_t i = 0; i < total_pairs; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= experts_) continue;
        const auto eu = static_cast<std::size_t>(e);
        if (scratch_in_window_[eu] == 2) continue;
        scratch_in_window_[eu] = 2;

        use_count_[eu] = std::min(cfg_.look_cap, use_count_[eu] + 1);
        const int slot = expert_to_slot_[eu];
        if (slot >= 0 && slot < live_slots_) {
            const auto su = static_cast<std::size_t>(slot);
            slot_stamp_[su] = ++stamp_clock_;
            slot_looks_[su] = std::min(cfg_.look_cap, slot_looks_[su] + 1);
            continue;
        }

        if (!allow_claims || promo_in_flight_ || live_slots_ <= 0 || claims_out == nullptr) {
            continue;
        }
        if (emitted >= max_claims || use_count_[eu] < cfg_.admit_uses) continue;

        bool already_in_flight = false;
        for (int s = 0; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == e) {
                already_in_flight = true;
                break;
            }
        }
        if (already_in_flight) continue;

        int best_slot = -1;
        for (int s = 0; s < live_slots_; ++s) {
            const auto su = static_cast<std::size_t>(s);
            if (slot_state_[su] == SlotState::in_flight) continue;
            if (slot_state_[su] == SlotState::empty) {
                best_slot = s;
                break;
            }
            const int cur_e = slot_to_expert_[su];
            if (cur_e >= 0 && cur_e < experts_ &&
                scratch_in_window_[static_cast<std::size_t>(cur_e)] != 0) {
                continue;
            }
            if (best_slot < 0) {
                best_slot = s;
                continue;
            }
            const auto bu = static_cast<std::size_t>(best_slot);
            if (slot_looks_[su] < slot_looks_[bu] ||
                (slot_looks_[su] == slot_looks_[bu] && slot_stamp_[su] < slot_stamp_[bu])) {
                best_slot = s;
            }
        }
        if (best_slot < 0) continue;

        const auto bu = static_cast<std::size_t>(best_slot);
        if (slot_state_[bu] != SlotState::empty &&
            use_count_[eu] < slot_looks_[bu] + cfg_.admit_margin) {
            continue;
        }

        const int evicted = (slot_state_[bu] == SlotState::resident) ? slot_to_expert_[bu] : -1;
        if (evicted >= 0 && evicted < experts_) {
            expert_to_slot_[static_cast<std::size_t>(evicted)] = -1;
        }
        slot_to_expert_[bu] = e;
        slot_state_[bu] = SlotState::in_flight;
        slot_looks_[bu] = 0;
        slot_stamp_[bu] = ++stamp_clock_;
        is_dirty_ = true;
        ++emitted;
        claims_out->push_back(PromoClaim{
            .layer = layer_id,
            .new_expert = e,
            .evicted_expert = evicted,
            .dst_slot = best_slot,
        });
    }
    if (emitted > 0) promo_in_flight_ = true;
}

void LayerLruState::observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                                   std::vector<PromoClaim>& claims_out) {
    advance_decay_and_stamp(rows, top_k, ids, !promo_in_flight_, layer_id, &claims_out);
}

void LayerLruState::land_claim(const PromoClaim& claim) {
    if (claim.dst_slot < 0 || claim.dst_slot >= live_slots_ || claim.new_expert < 0 ||
        claim.new_expert >= experts_) {
        return;
    }
    const auto su = static_cast<std::size_t>(claim.dst_slot);
    if (slot_state_[su] == SlotState::in_flight && slot_to_expert_[su] == claim.new_expert) {
        slot_state_[su] = SlotState::resident;
        expert_to_slot_[static_cast<std::size_t>(claim.new_expert)] = claim.dst_slot;
        slot_stamp_[su] = ++stamp_clock_;
        slot_looks_[su] =
            std::max(1, std::min(cfg_.look_cap, use_count_[static_cast<std::size_t>(claim.new_expert)]));
        is_dirty_ = true;
    }
    promo_in_flight_ = false;
    for (int s = 0; s < live_slots_; ++s) {
        if (slot_state_[static_cast<std::size_t>(s)] == SlotState::in_flight) {
            promo_in_flight_ = true;
            break;
        }
    }
}

void LayerLruState::cancel_in_flight() {
    for (int s = 0; s < live_slots_; ++s) {
        const auto su = static_cast<std::size_t>(s);
        if (slot_state_[su] == SlotState::in_flight) {
            slot_state_[su] = SlotState::empty;
            slot_to_expert_[su] = -1;
            slot_looks_[su] = 0;
            is_dirty_ = true;
        }
    }
    promo_in_flight_ = false;
}

void LayerLruState::settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
                                    int layer_id, std::vector<PromoClaim>* claims_out) {
    if (has_spec_snapshot_) {
        stamp_clock_ = snap_stamp_clock_;
        tokens_seen_ = snap_tokens_seen_;
        next_use_decay_tokens_ = snap_next_use_decay_tokens_;
        next_victim_decay_tokens_ = snap_next_victim_decay_tokens_;
        slot_stamp_ = snap_slot_stamp_;
        slot_looks_ = snap_slot_looks_;
        use_count_ = snap_use_count_;
        has_spec_snapshot_ = false;
    }
    if (accepted_rows > 0 && top_k > 0) {
        const bool allow_claims = (claims_out != nullptr && !promo_in_flight_);
        advance_decay_and_stamp(accepted_rows, top_k, ids, allow_claims, layer_id, claims_out);
    }
}

SlotState LayerLruState::slot_state(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return SlotState::empty;
    return slot_state_[static_cast<std::size_t>(slot)];
}

int LayerLruState::slot_to_expert(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return -1;
    return slot_to_expert_[static_cast<std::size_t>(slot)];
}

uint64_t LayerLruState::slot_stamp(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return 0;
    return slot_stamp_[static_cast<std::size_t>(slot)];
}

int LayerLruState::slot_looks(int slot) const noexcept {
    if (slot < 0 || slot >= capacity_slots_) return 0;
    return slot_looks_[static_cast<std::size_t>(slot)];
}

int LayerLruState::use_count(int expert) const noexcept {
    if (expert < 0 || expert >= experts_) return 0;
    return use_count_[static_cast<std::size_t>(expert)];
}

void compute_pe128_scores(int experts, int tokens, int top_k, std::span<const int32_t> ids,
                          std::vector<float>& scores_out) {
    scores_out.assign(static_cast<std::size_t>(std::max(0, experts)), 0.0f);
    if (experts <= 0 || tokens <= 0 || top_k <= 0) return;
    const std::size_t need = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    SEPPIA_CHECK(ids.size() >= need, "compute_pe128_scores: ids span too small");
    for (int t = 0; t < tokens; ++t) {
        const float weight = std::exp2(-static_cast<float>(tokens - 1 - t) / 128.0f);
        const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = ids[row_off + static_cast<std::size_t>(k)];
            if (e >= 0 && e < experts) {
                scores_out[static_cast<std::size_t>(e)] += weight;
            }
        }
    }
}

std::vector<int32_t> rank_experts_pe128(std::span<const float> scores, int limit) {
    std::vector<int32_t> out;
    if (limit <= 0 || scores.empty()) return out;
    out.reserve(scores.size());
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] > 0.0f) out.push_back(static_cast<int32_t>(i));
    }
    const std::size_t keep = std::min(out.size(), static_cast<std::size_t>(limit));
    std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(keep), out.end(),
                      [&](int32_t a, int32_t b) {
                          const float sa = scores[static_cast<std::size_t>(a)];
                          const float sb = scores[static_cast<std::size_t>(b)];
                          if (sa != sb) return sa > sb;
                          return a < b;
                      });
    out.resize(keep);
    return out;
}

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept {
    ExpertPoolPlan plan{};
    const int usable = std::max(1, topo.usable_physical_cores);
    int n = std::max(1, usable - 1);
    if (n >= 16) --n;
    const bool is_hybrid = topo.perf_cores > 0 && topo.eff_cores > 0;
    if (is_hybrid) {
        const int hybrid_cap = std::max(1, topo.perf_cores - 1 + topo.eff_cores / 2);
        n = std::min(n, hybrid_cap);
    }
    if (topo.cgroup_cpu_quota > 0) {
        n = std::min(n, std::max(1, topo.cgroup_cpu_quota - 1));
    }
    n = std::clamp(n, 1, k_max_pool_workers);
    plan.worker_count = n;

    std::vector<const os::CpuL3Group*> selected_groups;
    const bool can_pin_numa = topo.numa_node_count > 1 && gpu_numa_node >= 0 &&
                              is_gpu_numa_allowed && gpu_numa_free_bytes >= host_expert_bytes;
    if (can_pin_numa) {
        int local_cores = 0;
        std::vector<const os::CpuL3Group*> local_groups;
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (g.numa_node == gpu_numa_node && !g.physical_cpu_ids.empty()) {
                local_groups.push_back(&g);
                local_cores += static_cast<int>(g.physical_cpu_ids.size());
            }
        }
        if (local_cores >= n) {
            plan.is_numa_pinned = true;
            plan.pinned_numa_node = gpu_numa_node;
            selected_groups = std::move(local_groups);
        }
    }

    if (selected_groups.empty() && !is_hybrid) {
        for (const os::CpuL3Group& g : topo.l3_groups) {
            if (!g.physical_cpu_ids.empty()) selected_groups.push_back(&g);
        }
    }

    if (selected_groups.size() >= 2u && !is_hybrid) {
        std::size_t min_l3 = std::numeric_limits<std::size_t>::max();
        std::size_t max_l3 = 0;
        int total_group_cores = 0;
        for (const os::CpuL3Group* g : selected_groups) {
            min_l3 = std::min(min_l3, g->l3_size_bytes);
            max_l3 = std::max(max_l3, g->l3_size_bytes);
            total_group_cores += static_cast<int>(g->physical_cpu_ids.size());
        }
        if (min_l3 > 0 && max_l3 > min_l3) {
            std::vector<const os::CpuL3Group*> large_groups;
            int large_cores = 0;
            for (const os::CpuL3Group* g : selected_groups) {
                if (g->l3_size_bytes == max_l3) {
                    large_groups.push_back(g);
                    large_cores += static_cast<int>(g->physical_cpu_ids.size());
                }
            }
            if (large_cores >= 4 && large_cores * 2 >= total_group_cores) {
                selected_groups = std::move(large_groups);
                n = std::clamp(std::min(n, large_cores), 1, k_max_pool_workers);
                plan.worker_count = n;
            }
        }
    }

    plan.worker_cpu_sets.resize(static_cast<std::size_t>(n));
    if (!selected_groups.empty()) {
        std::vector<std::size_t> cursor(selected_groups.size(), 0);
        for (int w = 0; w < n; ++w) {
            const std::size_t start_g = static_cast<std::size_t>(w) % selected_groups.size();
            for (std::size_t off = 0; off < selected_groups.size(); ++off) {
                const std::size_t gi = (start_g + off) % selected_groups.size();
                const auto& ids = selected_groups[gi]->physical_cpu_ids;
                if (cursor[gi] < ids.size()) {
                    plan.worker_cpu_sets[static_cast<std::size_t>(w)] = {ids[cursor[gi]++]};
                    break;
                }
            }
            if (plan.worker_cpu_sets[static_cast<std::size_t>(w)].empty()) {
                plan.worker_cpu_sets[static_cast<std::size_t>(w)] =
                    selected_groups[start_g]->physical_cpu_ids;
            }
        }
    }
    return plan;
}

int expert_row_begin(int rows, std::span<const double> part_end, int part) noexcept {
    if (part <= 0) return 0;
    if (static_cast<std::size_t>(part) >= part_end.size()) return rows;
    return static_cast<int>(rows * part_end[static_cast<std::size_t>(part) - 1u]) / 16 * 16;
}

ExpertPoolPlan plan_split_expert_pool(std::span<const std::vector<int>> part_cpus,
                                      std::span<const double> part_end, int caller_part) {
    SEPPIA_CHECK(!part_cpus.empty() && part_cpus.size() == part_end.size() && caller_part >= 0 &&
                     static_cast<std::size_t>(caller_part) < part_cpus.size(),
                 "plan_split_expert_pool: bad parts");
    ExpertPoolPlan plan{};
    plan.part_end.assign(part_end.begin(), part_end.end());
    for (std::size_t p = 0; p < part_cpus.size(); ++p) {
        const bool has_caller = p == static_cast<std::size_t>(caller_part);
        SEPPIA_CHECK(!part_cpus[p].empty(), "plan_split_expert_pool: a part has no core");
        if (has_caller) plan.caller_cpu_set = {part_cpus[p][0]};
        for (std::size_t i = has_caller ? 1 : 0; i < part_cpus[p].size(); ++i) {
            plan.worker_cpu_sets.push_back({part_cpus[p][i]});
            plan.worker_part.push_back(static_cast<int>(p));
        }
    }
    plan.worker_count = static_cast<int>(plan.worker_part.size());
    SEPPIA_CHECK(plan.worker_count >= 1 && plan.worker_count <= k_max_split_pool_workers,
                 "plan_split_expert_pool: too few or too many cores");
    plan.worker_part.push_back(caller_part);

    const os::CpuTopology topo = os::probe_cpu_topology();
    const auto cache_of = [&](int cpu) {
        const auto it = std::ranges::find_if(topo.l3_groups, [&](const os::CpuL3Group& g) { return std::ranges::find(g.physical_cpu_ids, cpu) != g.physical_cpu_ids.end(); });
        return static_cast<int>(it - topo.l3_groups.begin());
    };
    std::vector<std::pair<int, int>> seen;  // part and cache of each group
    for (int p = 0; p < static_cast<int>(part_cpus.size()); ++p) {
        for (const int cpu : part_cpus[static_cast<std::size_t>(p)]) {
            const std::pair key{p, cache_of(cpu)};
            if (std::ranges::find(seen, key) == seen.end()) seen.push_back(key);
        }
    }
    for (std::size_t w = 0; w < plan.worker_part.size(); ++w) {
        const int cpu = w < plan.worker_cpu_sets.size() ? plan.worker_cpu_sets[w][0] : plan.caller_cpu_set[0];
        plan.worker_group.push_back(static_cast<int>(std::ranges::find(seen, std::pair{plan.worker_part[w], cache_of(cpu)}) - seen.begin()));
    }
    return plan;
}

int compute_crossover_tokens(const CrossoverInput& in) noexcept {
    constexpr int k_min_cross = 32;
    constexpr int k_max_cross = 2048;
    if (in.pcie_h2d_gbps <= 0.0 || in.cpu_gflops <= 0.0 || in.experts <= 0 || in.top_k <= 0 ||
        in.hidden <= 0 || in.expert_slab_bytes == 0 || in.eff_bytes_per_weight <= 0.0) {
        return 64;
    }
    if (in.dram_gbps < 0.85 * in.pcie_h2d_gbps) return 64;
    const double alpha = std::clamp(in.hit_rate, 0.0, 1.0);
    const double hbm_term = (in.hbm_gbps > 0.0) ? ((1.0 - alpha) / in.hbm_gbps) : 0.0;
    const double num = (1.0 / in.pcie_h2d_gbps) + hbm_term;
    const double den = (2.0 / (in.eff_bytes_per_weight * in.cpu_gflops)) +
                       (6.0 * static_cast<double>(in.hidden)) /
                           (static_cast<double>(in.expert_slab_bytes) * in.pcie_h2d_gbps);
    if (den <= 0.0 || !std::isfinite(num / den)) return 64;
    const double m_cross = num / den;
    const double raw = (static_cast<double>(in.experts) / static_cast<double>(in.top_k)) * m_cross;
    if (!std::isfinite(raw)) return k_max_cross;
    return std::clamp(static_cast<int>(std::floor(raw)), k_min_cross, k_max_cross);
}

CpuMoeIsa select_cpu_moe_isa(const os::CpuFeatures& features, int rows) noexcept {
    (void)rows;
#if defined(__x86_64__) || defined(_M_X64)
    if (features.has_avx512f && features.has_avx512bw && features.has_avx512vl &&
        features.has_avx512dq) {
        if (features.has_avx512_bf16 && features.has_avx512_vbmi) {
            return CpuMoeIsa::avx512_bf16;
        }
        if (features.has_avx512_vnni) return CpuMoeIsa::avx512_vnni;
    }
    if (features.has_avx2 && features.has_fma) {
        return CpuMoeIsa::avx2;
    }
#else
    (void)features;
#endif
    return CpuMoeIsa::scalar;
}

std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx) noexcept {
    if (total_rows <= 0) return {0, 0};
    if (parts <= 1) return {0, total_rows};
    const int clamped_idx = std::clamp(part_idx, 0, parts - 1);
    const int tail_parts = std::max(1, parts / 4);
    const int head_parts = parts - tail_parts;
    const int64_t total_w = static_cast<int64_t>(2) * head_parts + tail_parts;
    const int64_t w0 = (clamped_idx <= head_parts)
                           ? (static_cast<int64_t>(2) * clamped_idx)
                           : (static_cast<int64_t>(2) * head_parts + (clamped_idx - head_parts));
    const int64_t w1 = w0 + ((clamped_idx < head_parts) ? 2 : 1);
    const int r0 = static_cast<int>((static_cast<int64_t>(total_rows) * w0) / total_w);
    const int r1 = (clamped_idx + 1 == parts)
                       ? total_rows
                       : static_cast<int>((static_cast<int64_t>(total_rows) * w1) / total_w);
    return {r0, r1};
}

void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept {
    for (int i = 0; i < cols; ++i) dst[i] = f32_to_bf16(src[i]);
}

float eval_up_act_host(kernels::UpActMode mode, float gate, float up, float swiglu_limit,
                       float act_clamp) noexcept {
    if (mode == kernels::UpActMode::nongated_sqrelu_tanh) {
        const float x = round_bf16_host(gate);
        if (x <= 0.0f) return 0.0f;
        const float t = act_clamp > 0.0f ? (act_clamp * std::tanh(x / act_clamp)) : x;
        const float r = t > 0.0f ? t : 0.0f;
        return std::isnan(gate) ? gate : (r * r);
    }
    const float g_bf = round_bf16_host(gate);
    const float u_bf = round_bf16_host(up);
    if (mode == kernels::UpActMode::gated_interleaved_softcap ||
        mode == kernels::UpActMode::gated_split_softcap) {
        const float sig = 1.0f / (1.0f + std::exp(-g_bf));
        return ((std::tanh(g_bf * 0.25f) * 4.0f) * sig) * (std::tanh(u_bf * 0.04f) * 25.0f);
    }
    const float g = swiglu_limit > 0.0f ? std::min(g_bf, swiglu_limit) : g_bf;
    const float u =
        swiglu_limit > 0.0f ? std::max(-swiglu_limit, std::min(u_bf, swiglu_limit)) : u_bf;
    const float sig = 1.0f / (1.0f + std::exp(-g));
    return (g * sig) * u;
}

void repack_mxfp4_row_to_col_g32(const uint8_t* src_row_major, uint8_t* dst_col_g32, int hidden,
                                 int inter) {
    SEPPIA_CHECK(src_row_major != nullptr && dst_col_g32 != nullptr && hidden > 0 && inter > 0 &&
                     (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "repack_mxfp4_row_to_col_g32: invalid dimensions or null pointer");
    const int n_groups = inter / k_mxfp4_qk;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* const dst_sc = dst_col_g32 + static_cast<std::size_t>(g) * group_bytes;
        uint8_t* const dst_cols = dst_sc + hidden;
        for (int j = 0; j < half_d; ++j) {
            const int d0 = 2 * j;
            const int d1 = d0 + 1;
            const uint8_t* const blk0 =
                src_row_major +
                (static_cast<std::size_t>(d0) * static_cast<std::size_t>(n_groups) +
                 static_cast<std::size_t>(g)) *
                    k_mxfp4_block_bytes;
            const uint8_t* const blk1 =
                src_row_major +
                (static_cast<std::size_t>(d1) * static_cast<std::size_t>(n_groups) +
                 static_cast<std::size_t>(g)) *
                    k_mxfp4_block_bytes;
            dst_sc[d0] = blk0[0];
            dst_sc[d1] = blk1[0];
            const uint8_t* const qs0 = blk0 + 1;
            const uint8_t* const qs1 = blk1 + 1;
            for (int m = 0; m < 16; ++m) {
                dst_cols[static_cast<std::size_t>(m) * half_d + j] =
                    static_cast<uint8_t>((qs0[m] & 0x0Fu) | ((qs1[m] & 0x0Fu) << 4));
                dst_cols[static_cast<std::size_t>(16 + m) * half_d + j] =
                    static_cast<uint8_t>((qs0[m] >> 4) | (qs1[m] & 0xF0u));
            }
        }
    }
}

void repack_mxfp4_even_odd_to_col_g32(const uint8_t* raw_u8, const uint8_t* raw_sc,
                                      uint8_t* dst_col_g32, int hidden, int inter) {
    SEPPIA_CHECK(raw_u8 != nullptr && raw_sc != nullptr && dst_col_g32 != nullptr && hidden > 0 &&
                     inter > 0 && (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "repack_mxfp4_even_odd_to_col_g32: invalid dimensions or null pointer");
    const int n_groups = inter / k_mxfp4_qk;
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* const dst_sc = dst_col_g32 + static_cast<std::size_t>(g) * group_bytes;
        uint8_t* const dst_cols = dst_sc + hidden;
        for (int j = 0; j < half_d; ++j) {
            const int d0 = 2 * j;
            const int d1 = d0 + 1;
            const std::size_t idx0 =
                static_cast<std::size_t>(d0) * static_cast<std::size_t>(n_groups) +
                static_cast<std::size_t>(g);
            const std::size_t idx1 =
                static_cast<std::size_t>(d1) * static_cast<std::size_t>(n_groups) +
                static_cast<std::size_t>(g);
            dst_sc[d0] = raw_sc[idx0];
            dst_sc[d1] = raw_sc[idx1];
            const uint8_t* const in0 = raw_u8 + idx0 * 16u;
            const uint8_t* const in1 = raw_u8 + idx1 * 16u;
            for (int b = 0; b < 16; ++b) {
                dst_cols[static_cast<std::size_t>(2 * b) * half_d + j] =
                    static_cast<uint8_t>((in0[b] & 0x0Fu) | ((in1[b] & 0x0Fu) << 4));
                dst_cols[static_cast<std::size_t>(2 * b + 1) * half_d + j] =
                    static_cast<uint8_t>((in0[b] >> 4) | (in1[b] & 0xF0u));
            }
        }
    }
}

void repack_mxfp4_experts_col_g32_inplace(uint8_t* base, int experts, int hidden, int inter,
                                          int threads) {
    SEPPIA_CHECK(base != nullptr && experts > 0 && hidden > 0 && inter > 0 &&
                     (hidden % 128) == 0 && (inter % k_mxfp4_qk) == 0,
                 "repack_mxfp4_experts_col_g32_inplace: invalid dimensions or null pointer");
    const std::size_t exp_bytes =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(inter / k_mxfp4_qk) *
        k_mxfp4_block_bytes;
    const int n_threads = std::clamp(threads, 1, std::min(experts, k_max_pool_workers));
    if (n_threads <= 1) {
        std::vector<uint8_t> scratch(exp_bytes);
        for (int e = 0; e < experts; ++e) {
            uint8_t* const ep = base + static_cast<std::size_t>(e) * exp_bytes;
            repack_mxfp4_row_to_col_g32(ep, scratch.data(), hidden, inter);
            std::memcpy(ep, scratch.data(), exp_bytes);
        }
        return;
    }
    std::mutex err_mu;
    std::exception_ptr err;
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) {
        const int beg = (experts * t) / n_threads;
        const int end = (experts * (t + 1)) / n_threads;
        if (beg >= end) continue;
        pool.emplace_back([&, beg, end]() {
            try {
                std::vector<uint8_t> scratch(exp_bytes);
                for (int e = beg; e < end; ++e) {
                    uint8_t* const ep = base + static_cast<std::size_t>(e) * exp_bytes;
                    repack_mxfp4_row_to_col_g32(ep, scratch.data(), hidden, inter);
                    std::memcpy(ep, scratch.data(), exp_bytes);
                }
            } catch (...) {
                std::lock_guard lk(err_mu);
                if (!err) err = std::current_exception();
            }
        });
    }
    for (std::thread& th : pool) th.join();
    if (err) std::rethrow_exception(err);
}

namespace detail {

void mxfp4_matvec_scalar_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = ue8m0_to_f32(blk[0]);
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const uint16_t* xt =
                        x_bf16 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * bf16_to_f32(xt[j]);
                        dot += k_e2m1_f32[byte >> 4] * bf16_to_f32(xt[j + 16]);
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

void mxfp4_matvec_scalar_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    const int nblocks = cols / k_mxfp4_qk;
    const std::size_t row_bytes = static_cast<std::size_t>(nblocks) * k_mxfp4_block_bytes;
    for (int t0 = 0; t0 < nt; t0 += k_spill_tile_nt) {
        const int sub_nt = std::min(k_spill_tile_nt, nt - t0);
        for (int r = row_begin; r < row_end; ++r) {
            const uint8_t* w_row = w_base + static_cast<std::size_t>(r) * row_bytes;
            float acc[k_spill_tile_nt]{};
            for (int b = 0; b < nblocks; ++b) {
                const uint8_t* blk = w_row + static_cast<std::size_t>(b) * k_mxfp4_block_bytes;
                const float sc = k_e8m0_lut[blk[0]];
                const uint8_t* qs = blk + 1;
                const int x_off = b * k_mxfp4_qk;
                for (int dt = 0; dt < sub_nt; ++dt) {
                    const float* xt = x_f32 + static_cast<std::size_t>(t0 + dt) * cols + x_off;
                    float dot = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t byte = qs[j];
                        dot += k_e2m1_f32[byte & 0x0Fu] * xt[j];
                        dot += k_e2m1_f32[byte >> 4] * xt[j + 16];
                    }
                    acc[dt] += dot * sc;
                }
            }
            const int local_r = r - row_begin;
            for (int dt = 0; dt < sub_nt; ++dt) {
                y_out[static_cast<std::size_t>(t0 + dt) * y_stride + local_r] = acc[dt];
            }
        }
    }
}

template <class MatvecFn>
void fused_sqrelu_mxfp4_col_g32_scalar_impl(const uint8_t* w2_e, int hidden, int g_begin,
                                            int g_end, float act_clamp, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride, MatvecFn&& matvec_fn) noexcept {
    const int half_d = hidden / 2;
    const std::size_t group_bytes = static_cast<std::size_t>(hidden) * k_mxfp4_block_bytes;
    float raw_g[k_spill_tile_nt][k_mxfp4_qk];
    float act_g[k_spill_tile_nt][k_mxfp4_qk];
    bool out_init[k_spill_tile_nt]{};

    for (int g = g_begin; g < g_end; ++g) {
        matvec_fn(g * k_mxfp4_qk, (g + 1) * k_mxfp4_qk, &raw_g[0][0]);

        uint32_t nz_mask_t[k_spill_tile_nt]{};
        uint32_t nz_mask_union = 0u;
        for (int t = 0; t < nt; ++t) {
            uint32_t m = 0u;
            for (int k = 0; k < k_mxfp4_qk; ++k) {
                const float a = round_bf16_host(eval_up_act_host(
                    kernels::UpActMode::nongated_sqrelu_tanh, raw_g[t][k], 0.0f, 0.0f, act_clamp));
                act_g[t][k] = a;
                if (a != 0.0f || std::isnan(a)) m |= (uint32_t{1} << static_cast<unsigned>(k));
            }
            nz_mask_t[t] = m;
            nz_mask_union |= m;
        }
        if (nz_mask_union == 0u) continue;

        const uint8_t* const grp_base = w2_e + static_cast<std::size_t>(g) * group_bytes;
        const uint8_t* const grp_scales = grp_base;
        const uint8_t* const grp_cols = grp_base + hidden;

        bool grp_init[k_spill_tile_nt]{};
        uint32_t mask = nz_mask_union;
        while (mask != 0u) {
            const int k = std::countr_zero(mask);
            mask &= (mask - 1u);
            const uint8_t* const col_k = grp_cols + static_cast<std::size_t>(k) * half_d;
            const uint32_t k_bit = uint32_t{1} << static_cast<unsigned>(k);
            for (int t = 0; t < nt; ++t) {
                if ((nz_mask_t[t] & k_bit) == 0u) continue;
                const float a = act_g[t][k];
                float* const ge = scratch.grp_even + static_cast<std::size_t>(t) * half_d;
                float* const go = scratch.grp_odd + static_cast<std::size_t>(t) * half_d;
                if (!grp_init[t]) {
                    for (int j = 0; j < half_d; ++j) {
                        const uint8_t byte = col_k[j];
                        ge[j] = a * static_cast<float>(k_mxfp4_s8_lut[byte & 0x0Fu]);
                        go[j] = a * static_cast<float>(k_mxfp4_s8_lut[byte >> 4]);
                    }
                    grp_init[t] = true;
                } else {
                    for (int j = 0; j < half_d; ++j) {
                        const uint8_t byte = col_k[j];
                        ge[j] += a * static_cast<float>(k_mxfp4_s8_lut[byte & 0x0Fu]);
                        go[j] += a * static_cast<float>(k_mxfp4_s8_lut[byte >> 4]);
                    }
                }
            }
        }

        for (int t = 0; t < nt; ++t) {
            if (!grp_init[t]) continue;
            const float* const ge = scratch.grp_even + static_cast<std::size_t>(t) * half_d;
            const float* const go = scratch.grp_odd + static_cast<std::size_t>(t) * half_d;
            float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
            float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
            if (!out_init[t]) {
                for (int j = 0; j < half_d; ++j) {
                    oe[j] = ge[j] * k_e8m0_half_lut[grp_scales[2 * j]];
                    oo[j] = go[j] * k_e8m0_half_lut[grp_scales[2 * j + 1]];
                }
                out_init[t] = true;
            } else {
                for (int j = 0; j < half_d; ++j) {
                    oe[j] += ge[j] * k_e8m0_half_lut[grp_scales[2 * j]];
                    oo[j] += go[j] * k_e8m0_half_lut[grp_scales[2 * j + 1]];
                }
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        float* const dst = out_f32 + static_cast<std::size_t>(t) * out_stride;
        if (!out_init[t]) {
            std::memset(dst, 0, static_cast<std::size_t>(hidden) * sizeof(float));
            continue;
        }
        const float* const oe = scratch.out_even + static_cast<std::size_t>(t) * half_d;
        const float* const oo = scratch.out_odd + static_cast<std::size_t>(t) * half_d;
        for (int j = 0; j < half_d; ++j) {
            dst[2 * j] = oe[j];
            dst[2 * j + 1] = oo[j];
        }
    }
}

void fused_sqrelu_mxfp4_col_g32_scalar(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                       int g_begin, int g_end, float act_clamp,
                                       const uint16_t* x_bf16, int nt,
                                       const FusedColG32Scratch& scratch, float* out_f32,
                                       int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_scalar_bf16(w1_e, r0, r1, hidden, x_bf16, nt, dst, k_mxfp4_qk);
        });
}

#if !defined(__x86_64__) && !defined(_M_X64)
void mxfp4_matvec_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols,
                       const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_rows_avx2(const uint8_t* w_base, int row_begin, int row_end, int cols, const float* const* x, int nt,
                     float* const* y) noexcept {
    for (int t = 0; t < nt; ++t) mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x[t], 1, y[t], row_end - row_begin);
}

void mxfp4_matvec_avx512_f32(const uint8_t* w_base, int row_begin, int row_end, int cols,
                             const float* x_f32, int nt, float* y_out, int y_stride) noexcept {
    mxfp4_matvec_scalar_f32(w_base, row_begin, row_end, cols, x_f32, nt, y_out, y_stride);
}

void mxfp4_matvec_avx512_bf16(const uint8_t* w_base, int row_begin, int row_end, int cols,
                              const uint16_t* x_bf16, int nt, float* y_out,
                              int y_stride) noexcept {
    mxfp4_matvec_scalar_bf16(w_base, row_begin, row_end, cols, x_bf16, nt, y_out, y_stride);
}

void eval_up_act_row_avx2(kernels::UpActMode mode, const float* gate, const float* up, int count,
                          float swiglu_limit, float act_clamp, float* dst) noexcept {
    eval_up_act_row_scalar(mode, gate, up, count, swiglu_limit, act_clamp, dst);
}

void fused_sqrelu_mxfp4_col_g32_avx2(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                     int g_begin, int g_end, float act_clamp, const float* x_f32,
                                     int nt, const FusedColG32Scratch& scratch, float* out_f32,
                                     int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar_impl(
        w2_e, hidden, g_begin, g_end, act_clamp, nt, scratch, out_f32, out_stride,
        [&](int r0, int r1, float* dst) noexcept {
            mxfp4_matvec_scalar_f32(w1_e, r0, r1, hidden, x_f32, nt, dst, k_mxfp4_qk);
        });
}

void fused_sqrelu_mxfp4_col_g32_avx512_f32(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                           int g_begin, int g_end, float act_clamp,
                                           const float* x_f32, int nt,
                                           const FusedColG32Scratch& scratch, float* out_f32,
                                           int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_avx2(w1_e, w2_e, hidden, g_begin, g_end, act_clamp, x_f32, nt,
                                    scratch, out_f32, out_stride);
}

void fused_sqrelu_mxfp4_col_g32_avx512_bf16(const uint8_t* w1_e, const uint8_t* w2_e, int hidden,
                                            int g_begin, int g_end, float act_clamp,
                                            const uint16_t* x_bf16, int nt,
                                            const FusedColG32Scratch& scratch, float* out_f32,
                                            int out_stride) noexcept {
    fused_sqrelu_mxfp4_col_g32_scalar(w1_e, w2_e, hidden, g_begin, g_end, act_clamp, x_bf16, nt,
                                      scratch, out_f32, out_stride);
}
#endif

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept {
    std::size_t off = 0;
    uint8_t sink = 0;
    while (ready.load(std::memory_order_acquire) == 0) {
        if (epoch_abort.load(std::memory_order_acquire) != 0) return false;
        if (ptr != nullptr && off < bytes) {
            const std::size_t end = std::min(bytes, off + std::size_t{4096});
            for (; off < end; off += 64) {
                sink ^= *static_cast<const volatile uint8_t*>(ptr + off);
            }
        } else {
            os::cpu_relax();
        }
    }
    (void)sink;
    return epoch_abort.load(std::memory_order_acquire) == 0;
}

}  // namespace detail

HostComputeProbe probe_host_compute(int worker_count) {
    const int n_workers = std::clamp(worker_count, 1, k_max_pool_workers);
    constexpr std::size_t k_dram_bytes = std::size_t{16} << 20;
    AlignedBuffer dram_buf(k_dram_bytes);
    auto* dram_u64 = dram_buf.as<uint64_t>();
    const std::size_t n_u64 = k_dram_bytes / sizeof(uint64_t);
    for (std::size_t i = 0; i < n_u64; ++i) dram_u64[i] = i * 0x9E3779B97F4A7C15ULL;

    std::atomic<uint64_t> sink{0};
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const std::size_t beg = (n_u64 * static_cast<std::size_t>(w)) / n_workers;
                const std::size_t end = (n_u64 * static_cast<std::size_t>(w + 1)) / n_workers;
                uint64_t acc = 0;
                for (std::size_t i = beg; i < end; i += 8) acc += dram_u64[i];
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (std::thread& th : threads) th.join();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double dram_s =
        std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());

    constexpr int k_probe_rows = 512;
    constexpr int k_probe_cols = 512;
    constexpr int k_probe_nt = 8;
    const int nblocks = k_probe_cols / k_mxfp4_qk;
    const std::size_t w_bytes =
        static_cast<std::size_t>(k_probe_rows) * nblocks * k_mxfp4_block_bytes;
    AlignedBuffer w_buf(w_bytes);
    auto* w_ptr = w_buf.as<uint8_t>();
    for (std::size_t i = 0; i < w_bytes; ++i) {
        w_ptr[i] = ((i % k_mxfp4_block_bytes) == 0) ? uint8_t{127} : uint8_t{0x35};
    }

    AlignedBuffer x_f32_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(float));
    AlignedBuffer x_bf16_buf(
        static_cast<std::size_t>(k_probe_nt) * k_probe_cols * sizeof(uint16_t));
    AlignedBuffer y_buf(static_cast<std::size_t>(k_probe_nt) * k_probe_rows * sizeof(float));
    for (int i = 0; i < k_probe_nt * k_probe_cols; ++i) {
        x_f32_buf.as<float>()[i] = 0.05f * static_cast<float>((i & 15) - 7);
    }
    for (int t = 0; t < k_probe_nt; ++t) {
        convert_row_bf16(x_f32_buf.as<float>() + static_cast<std::size_t>(t) * k_probe_cols,
                         k_probe_cols,
                         x_bf16_buf.as<uint16_t>() + static_cast<std::size_t>(t) * k_probe_cols);
    }

    const CpuMoeIsa isa = select_cpu_moe_isa(os::probe_cpu_features(), k_probe_nt);
    constexpr int k_iters = 4;
    const auto c0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(n_workers));
        for (int w = 0; w < n_workers; ++w) {
            threads.emplace_back([&, w]() {
                const int r0 = (k_probe_rows * w) / n_workers;
                const int r1 = (k_probe_rows * (w + 1)) / n_workers;
                if (r0 >= r1) return;
                for (int it = 0; it < k_iters; ++it) {
                    if (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar) {
                        dispatch_matvec_bf16(isa, w_ptr, r0, r1, k_probe_cols,
                                             x_bf16_buf.as<uint16_t>(), k_probe_nt,
                                             y_buf.as<float>() + r0, k_probe_rows);
                    } else {
                        dispatch_matvec_f32(isa, w_ptr, r0, r1, k_probe_cols,
                                            x_f32_buf.as<float>(), k_probe_nt,
                                            y_buf.as<float>() + r0, k_probe_rows);
                    }
                }
            });
        }
        for (std::thread& th : threads) th.join();
    }
    const auto c1 = std::chrono::steady_clock::now();
    const double compute_s =
        std::max(1e-6, std::chrono::duration<double>(c1 - c0).count());
    const double flops = 2.0 * static_cast<double>(k_probe_rows) *
                         static_cast<double>(k_probe_cols) * static_cast<double>(k_probe_nt) *
                         static_cast<double>(k_iters);
    HostComputeProbe out{};
    out.dram_gbps = (static_cast<double>(k_dram_bytes) / 1e9) / dram_s;
    out.cpu_gflops = (flops / 1e9) / compute_s;
    dram_buf = AlignedBuffer{};
    os::trim_heap();
    return out;
}

// How the rows of an expert are computed: GGUF formats times inputs in 8 bit, MXFP4 times inputs in 16 bit; unset: the float loops.
struct RowKind {
    detail::QuantRowSpec spec{};
    bool is_s16 = false;
    constexpr explicit operator bool() const noexcept { return static_cast<bool>(spec); }
};

RowKind row_kind(kernels::ExpertFormat f, bool can_s16) noexcept {
    if (f == kernels::ExpertFormat::mxfp4 && can_s16) return {{k_mxfp4_qk, k_mxfp4_block_bytes}, true};
    return {detail::quant_row_spec(f), false};
}

struct alignas(64) ExpertPool::Impl {
    int worker_count = 1;
    int max_hidden = 0;
    int max_inter = 0;
    int max_decode_rows = 0;
    int max_pairs = 0;
    os::CpuFeatures features{};
    std::optional<CpuMoeIsa> forced_isa;

    std::vector<std::thread> workers;
    std::vector<WorkerScratch> scratches;

    std::vector<ExpertEpochState> expert_states;
    AlignedBuffer x_bf16_all;
    AlignedBuffer act_f32_all;
    AlignedBuffer act_bf16_all;
    AlignedBuffer x_q8_all;    // the same rounded to 8 or 16 bit (RowKind); made at the first use
    AlignedBuffer act_q8_all;
    AlignedBuffer fused_partial_buf;

    struct EpochJob {
        kernels::Expert host_expert{};
        kernels::MoeShape shape{};
        std::size_t w13_stride_bytes = 0;
        std::size_t w2_stride_bytes = 0;
        int rows = 0;
        int n_missed = 0;
        int pg = 1;
        int pd = 1;
        int pf = 1;
        int total_tasks = 0;
        bool use_parts = false;
        CpuMoeIsa isa = CpuMoeIsa::scalar;
        bool use_avx2_act = false;
        bool use_fused_col_g32 = false;
        RowKind up_quant{};  // set: rows times rounded inputs
        RowKind down_quant{};
        const float* x_host = nullptr;
        float* out_host = nullptr;
    };

    struct alignas(64) WakeLine {
        std::atomic<uint64_t> generation{0};
        std::atomic<uint32_t> sleeping_workers{0};
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> ahead{0};  // number of the present guess, 0: none
    };

    // One group of threads: its next task of this layer, and of the guess (upper half: the guess's number).
    struct alignas(64) GroupLine {
        std::atomic<int> gate{0};
        std::atomic<int> down{0};
        std::atomic<uint64_t> ahead{0};
    };
    static constexpr int k_max_ahead = 16;
    // Written while late readers may still look: they check the number again after every piece, and all ids are valid.
    struct alignas(64) AheadSlot {
        std::atomic<const uint8_t*> w13{nullptr}, w2{nullptr};
        std::atomic<std::size_t> w13_stride{0}, w2_stride{0}, w13_row{0}, w2_row{0};
        std::atomic<int> hidden{0}, inter{0}, count{0};
        std::array<std::atomic<int>, k_max_ahead> ids{};
    };
    struct alignas(64) ReaderLine {
        std::atomic<bool> is_reading{false};
    };

    struct alignas(64) JobLine {
        EpochJob job{};
    };

    struct alignas(64) TicketLine {
        std::atomic<int> next_task{0};
    };

    struct alignas(64) DoneLine {
        std::atomic<int> remaining_workers{0};
        std::atomic<uint64_t> done_generation{0};
        std::atomic<bool> caller_sleeping{false};
        std::atomic<uint8_t> epoch_abort{0};
    };

    struct alignas(64) SleepSync {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
    };

    WakeLine wake_line{};
    JobLine job_line{};
    TicketLine ticket_line{};
    std::vector<double> part_end;
    std::vector<int> worker_part;
    std::vector<TicketLine> part_tickets;
    std::vector<int> worker_group;
    std::vector<int> part_group;  // first group of each part, then their number
    std::vector<GroupLine> groups;
    std::array<AheadSlot, 4> ahead_slots{};
    uint64_t ahead_count = 0;
    std::vector<ReaderLine> readers;
    DoneLine done_line{};
    SleepSync sleep_sync{};
    std::mutex err_mu;
    std::exception_ptr epoch_err;

    Impl(const ExpertPoolPlan& plan, int mh, int mi, int mr, int mk, std::optional<CpuMoeIsa> fisa)
        : worker_count(std::clamp(plan.worker_count, 1,
                                  plan.part_end.empty() ? k_max_pool_workers : k_max_split_pool_workers)),
          max_hidden(std::max(32, mh)),
          max_inter(std::max(32, mi)),
          max_decode_rows(std::clamp(mr, 1, k_spill_max_decode_rows)),
          max_pairs(std::max(1, max_decode_rows * std::max(1, mk))),
          features(os::probe_cpu_features()),
          forced_isa(fisa),
          scratches(static_cast<std::size_t>(worker_count + 1)),
          expert_states(static_cast<std::size_t>(max_pairs)),
          x_bf16_all(static_cast<std::size_t>(max_decode_rows) * max_hidden * sizeof(uint16_t)),
          act_f32_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(float)),
          act_bf16_all(static_cast<std::size_t>(max_pairs) * max_inter * sizeof(uint16_t)),
          fused_partial_buf(static_cast<std::size_t>(detail::k_max_fused_parts) *
                            static_cast<std::size_t>(max_pairs) *
                            static_cast<std::size_t>(max_hidden) * sizeof(float)),
          part_end(plan.part_end),
          worker_part(plan.worker_part),
          part_tickets(plan.part_end.size()),
          worker_group(plan.worker_group.empty() ? plan.worker_part : plan.worker_group),
          readers(static_cast<std::size_t>(worker_count)) {
        SEPPIA_CHECK(part_end.empty() || worker_part.size() == static_cast<std::size_t>(worker_count) + 1u,
                     "ExpertPool: every thread needs a part");
        if (!part_end.empty()) {
            SEPPIA_CHECK(worker_group.size() == worker_part.size(), "ExpertPool: every thread needs a group");
            const int n_groups = *std::ranges::max_element(worker_group) + 1;
            std::vector<int> part_of(static_cast<std::size_t>(n_groups), -1);
            for (std::size_t w = 0; w < worker_group.size(); ++w) {
                SEPPIA_CHECK(worker_group[w] >= 0, "ExpertPool: bad group");
                int& p = part_of[static_cast<std::size_t>(worker_group[w])];
                SEPPIA_CHECK(p < 0 || p == worker_part[w], "ExpertPool: a group lies in one part");
                p = worker_part[w];
            }
            SEPPIA_CHECK(part_of.front() == 0 && std::ranges::is_sorted(part_of) && std::ranges::all_of(part_of, [&](int p) { return p >= 0; }),
                         "ExpertPool: groups are numbered in the order of the parts");
            for (int p = 0; p <= part_count(); ++p) part_group.push_back(static_cast<int>(std::ranges::lower_bound(part_of, p) - part_of.begin()));
            groups = std::vector<GroupLine>(static_cast<std::size_t>(n_groups));
        }
        const int max_dim = std::max(max_hidden, max_inter);
        for (int w = 0; w <= worker_count; ++w) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(w)];
            ws.x_bf16_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_dim *
                                          sizeof(uint16_t));
            ws.x_f32_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * max_dim *
                                         sizeof(float));
            ws.temp_gu_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * 2u *
                                           max_inter * sizeof(float));
            ws.temp_down_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) *
                                             max_hidden * sizeof(float));
            ws.fused_acc_buf = AlignedBuffer(static_cast<std::size_t>(k_spill_tile_nt) * 2u *
                                             static_cast<std::size_t>(max_hidden) * sizeof(float));
        }

        workers.reserve(static_cast<std::size_t>(worker_count));
        for (int w = 0; w < worker_count; ++w) {
            std::vector<int> cpu_set;
            if (static_cast<std::size_t>(w) < plan.worker_cpu_sets.size()) {
                cpu_set = plan.worker_cpu_sets[static_cast<std::size_t>(w)];
            }
            workers.emplace_back([this, w, cpus = std::move(cpu_set)]() {
                if (!cpus.empty()) (void)os::pin_current_thread(cpus);
                worker_loop(w);
            });
        }
        os::trim_heap();
    }

    ~Impl() noexcept {
        {
            std::lock_guard lk(sleep_sync.mu);
            wake_line.stop.store(true, std::memory_order_seq_cst);
        }
        sleep_sync.cv_work.notify_all();
        for (std::thread& th : workers) {
            if (th.joinable()) th.join();
        }
    }

    CpuMoeIsa resolve_isa(int rows) const noexcept {
        return forced_isa.value_or(select_cpu_moe_isa(features, rows));
    }

    void apply_up_act_row(kernels::UpActMode act_mode, const float* gate, const float* up,
                          int count, float* dst) const noexcept {
        const EpochJob& job = job_line.job;
        if (job.use_avx2_act) {
            detail::eval_up_act_row_avx2(act_mode, gate, up, count, job.shape.swiglu_limit,
                                         job.shape.act_clamp, dst);
        } else {
            eval_up_act_row_scalar(act_mode, gate, up, count, job.shape.swiglu_limit,
                                   job.shape.act_clamp, dst);
        }
    }

    template <class T>
    static const T* gather_x_tile(const T* all_rows, T* tile_buf, const ExpertEpochState& st,
                                  int p0, int nt, int hidden) noexcept {
        const std::size_t hidden_u = static_cast<std::size_t>(hidden);
        if (nt == 1) return all_rows + static_cast<std::size_t>(st.row_indices[p0]) * hidden_u;
        for (int t = 0; t < nt; ++t) {
            std::memcpy(tile_buf + static_cast<std::size_t>(t) * hidden_u,
                        all_rows + static_cast<std::size_t>(st.row_indices[p0 + t]) * hidden_u,
                        hidden_u * sizeof(T));
        }
        return tile_buf;
    }

    static constexpr std::size_t input_stride(const RowKind& kind, int cols) noexcept {
        const std::size_t bytes = kind.is_s16 ? detail::s16_input_bytes(cols) : detail::rounded_input_bytes(kind.spec.block_cols, cols);
        return (bytes + 63u) & ~std::size_t{63};
    }
    void round_input(const RowKind& kind, const float* x, int cols, std::byte* dst) const noexcept {
        const bool avx2 = job_line.job.use_avx2_act;
        if (kind.is_s16) return (avx2 ? detail::round_input_s16_avx2 : detail::round_input_s16_plain)(x, cols, dst);
        (avx2 ? detail::round_input_avx2 : detail::round_input_plain)(kind.spec.block_cols, x, cols, dst);
    }
    void quant_rows(const RowKind& kind, kernels::ExpertFormat f, const uint8_t* w, int r0, int r1, int cols, const void* const* x, int nt,
                    float* const* y) const noexcept {
        const bool avx2 = job_line.job.use_avx2_act;
        if (kind.is_s16) return (avx2 ? detail::mxfp4_rows_s16_avx2 : detail::mxfp4_rows_s16_plain)(w, r0, r1, cols, x, nt, y);
        (avx2 ? detail::quant_rows_avx2 : detail::quant_rows_plain)(f, w, r0, r1, cols, x, nt, y);
    }

    // Values c0 to c1 of gate and up for every token of an expert, then the activation.
    void gate_up_quant(WorkerScratch& ws, const ExpertEpochState& st, const uint8_t* w13_e, int c0, int c1) noexcept {
        const EpochJob& job = job_line.job;
        const int n = c1 - c0, inter = job.shape.inter, hidden = job.shape.hidden;
        const std::size_t stride = input_stride(job.up_quant, hidden);
        const kernels::UpActMode mode = kernels::resolve_up_act_mode(job.host_expert.gate_up, job.shape);
        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            std::array<const void*, k_spill_tile_nt> x;
            std::array<float*, k_spill_tile_nt> gate, up;
            for (int t = 0; t < nt; ++t) {
                const auto i = static_cast<std::size_t>(t);
                x[i] = x_q8_all.as<std::byte>() + static_cast<std::size_t>(st.row_indices[p0 + t]) * stride;
                gate[i] = ws.temp_gu_buf.as<float>() + i * static_cast<std::size_t>(n);
                up[i] = ws.temp_gu_buf.as<float>() + static_cast<std::size_t>(k_spill_tile_nt + t) * n;
            }
            quant_rows(job.up_quant, job.host_expert.w13_format, w13_e, c0, c1, hidden, x.data(), nt, gate.data());
            quant_rows(job.up_quant, job.host_expert.w13_format, w13_e, inter + c0, inter + c1, hidden, x.data(), nt, up.data());
            for (int t = 0; t < nt; ++t) {
                const auto i = static_cast<std::size_t>(t);
                apply_up_act_row(mode, gate[i], up[i], n,
                                 act_f32_all.as<float>() + static_cast<std::size_t>(st.pair_indices[p0 + t]) * inter + c0);
            }
        }
    }

    // Rows r0 to r1 of the result, straight to its place.
    void down_quant_rows(const ExpertEpochState& st, const uint8_t* w2_e, int r0, int r1) noexcept {
        const EpochJob& job = job_line.job;
        const std::size_t stride = input_stride(job.down_quant, job.shape.inter);
        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            std::array<const void*, k_spill_tile_nt> a;
            std::array<float*, k_spill_tile_nt> y;
            for (int t = 0; t < nt; ++t) {
                const auto pid = static_cast<std::size_t>(st.pair_indices[p0 + t]), i = static_cast<std::size_t>(t);
                a[i] = act_q8_all.as<std::byte>() + pid * stride;
                y[i] = job.out_host + pid * job.shape.hidden + r0;
            }
            quant_rows(job.down_quant, job.host_expert.w2_format, w2_e, r0, r1, job.shape.inter, a.data(), nt, y.data());
        }
    }

    void run_gate_up_task(int worker_idx, int exp_slot, int c0, int c1) {
        const EpochJob& job = job_line.job;
        ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w13 != nullptr, "ExpertPool: null host w13 pointer");

        const int chunk_cols = c1 - c0;
        if (chunk_cols > 0) {
            WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
            const auto* w13_e = static_cast<const uint8_t*>(job.host_expert.w13) +
                                static_cast<std::size_t>(e) * job.w13_stride_bytes;
            const kernels::UpActMode act_mode =
                kernels::resolve_up_act_mode(job.host_expert.gate_up, job.shape);
            const bool is_bf16_path =
                (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);

            if (job.up_quant) gate_up_quant(ws, st, w13_e, c0, c1);
            for (int p0 = 0; !job.up_quant && p0 < st.pair_count; p0 += k_spill_tile_nt) {
                const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
                const uint16_t* x_bf16_ptr =
                    is_bf16_path ? gather_x_tile(x_bf16_all.as<uint16_t>(),
                                                 ws.x_bf16_buf.as<uint16_t>(), st, p0, nt,
                                                 job.shape.hidden)
                                 : nullptr;
                const float* x_f32_ptr =
                    is_bf16_path ? nullptr
                                 : gather_x_tile(job.x_host, ws.x_f32_buf.as<float>(), st, p0, nt,
                                                 job.shape.hidden);

                float* gu_tmp = ws.temp_gu_buf.as<float>();
                if (job.host_expert.gate_up == kernels::GateUpLayout::nongated) {
                    if (is_bf16_path) {
                        dispatch_matvec_bf16(job.isa, w13_e, c0, c1, job.shape.hidden, x_bf16_ptr,
                                             nt, gu_tmp, chunk_cols);
                    } else {
                        dispatch_matvec_f32(job.isa, w13_e, c0, c1, job.shape.hidden, x_f32_ptr, nt,
                                            gu_tmp, chunk_cols);
                    }
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* g_src = gu_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        apply_up_act_row(act_mode, g_src, nullptr, chunk_cols, dst);
                    }
                } else if (job.host_expert.gate_up == kernels::GateUpLayout::interleaved) {
                    const int gu_rows = 2 * chunk_cols;
                    if (is_bf16_path) {
                        dispatch_matvec_bf16(job.isa, w13_e, 2 * c0, 2 * c1, job.shape.hidden,
                                             x_bf16_ptr, nt, gu_tmp, gu_rows);
                    } else {
                        dispatch_matvec_f32(job.isa, w13_e, 2 * c0, 2 * c1, job.shape.hidden,
                                            x_f32_ptr, nt, gu_tmp, gu_rows);
                    }
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* src = gu_tmp + static_cast<std::size_t>(t) * gu_rows;
                        apply_up_act_row(act_mode, src, nullptr, chunk_cols, dst);
                    }
                } else {
                    float* g_tmp = gu_tmp;
                    float* u_tmp = gu_tmp + static_cast<std::size_t>(k_spill_tile_nt) * chunk_cols;
                    if (is_bf16_path) {
                        dispatch_matvec_bf16(job.isa, w13_e, c0, c1, job.shape.hidden, x_bf16_ptr,
                                             nt, g_tmp, chunk_cols);
                        dispatch_matvec_bf16(job.isa, w13_e, job.shape.inter + c0,
                                             job.shape.inter + c1, job.shape.hidden, x_bf16_ptr, nt,
                                             u_tmp, chunk_cols);
                    } else {
                        dispatch_matvec_f32(job.isa, w13_e, c0, c1, job.shape.hidden, x_f32_ptr, nt,
                                            g_tmp, chunk_cols);
                        dispatch_matvec_f32(job.isa, w13_e, job.shape.inter + c0,
                                            job.shape.inter + c1, job.shape.hidden, x_f32_ptr, nt,
                                            u_tmp, chunk_cols);
                    }
                    for (int t = 0; t < nt; ++t) {
                        float* dst = act_f32_all.as<float>() +
                                     static_cast<std::size_t>(st.pair_indices[p0 + t]) *
                                         job.shape.inter +
                                     c0;
                        const float* g_src = g_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        const float* u_src = u_tmp + static_cast<std::size_t>(t) * chunk_cols;
                        apply_up_act_row(act_mode, g_src, u_src, chunk_cols, dst);
                    }
                }
            }
        }

        if (st.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const bool is_bf16_path =
                (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
            if (job.down_quant) {
                const std::size_t stride = input_stride(job.down_quant, job.shape.inter);
                for (int p = 0; p < st.pair_count; ++p) {
                    const auto pid = static_cast<std::size_t>(st.pair_indices[p]);
                    round_input(job.down_quant, act_f32_all.as<float>() + pid * job.shape.inter, job.shape.inter,
                                act_q8_all.as<std::byte>() + pid * stride);
                }
            } else if (is_bf16_path) {
                for (int p = 0; p < st.pair_count; ++p) {
                    const int pid = st.pair_indices[p];
                    const float* src =
                        act_f32_all.as<float>() + static_cast<std::size_t>(pid) * job.shape.inter;
                    convert_row_bf16(src, job.shape.inter,
                                     act_bf16_all.as<uint16_t>() +
                                         static_cast<std::size_t>(pid) * job.shape.inter);
                }
            }
            st.ready.store(1, std::memory_order_release);
        }
    }

    void run_down_task(int worker_idx, int exp_slot, int r0, int r1) {
        const EpochJob& job = job_line.job;
        const ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w2 != nullptr, "ExpertPool: null host w2 pointer");

        const int chunk_rows = r1 - r0;
        if (chunk_rows <= 0) return;
        const std::size_t row_bytes = job.down_quant
                                          ? job.down_quant.spec.row_bytes(job.shape.inter)
                                          : static_cast<std::size_t>(job.shape.inter / k_mxfp4_qk) * k_mxfp4_block_bytes;
        const auto* w2_e = static_cast<const uint8_t*>(job.host_expert.w2) +
                           static_cast<std::size_t>(e) * job.w2_stride_bytes;
        const uint8_t* warm_ptr = w2_e + static_cast<std::size_t>(r0) * row_bytes;
        const std::size_t warm_bytes = static_cast<std::size_t>(chunk_rows) * row_bytes;

        if (!detail::warm_down_until_ready(warm_ptr, warm_bytes, st.ready, done_line.epoch_abort)) {
            return;
        }
        if (job.down_quant) return down_quant_rows(st, w2_e, r0, r1);

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        const bool is_bf16_path =
            (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
        float* d_tmp = ws.temp_down_buf.as<float>();

        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            if (nt == 1) {
                const int pid = st.pair_indices[p0];
                float* dst =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                if (is_bf16_path) {
                    const uint16_t* a_ptr = act_bf16_all.as<uint16_t>() +
                                            static_cast<std::size_t>(pid) * job.shape.inter;
                    dispatch_matvec_bf16(job.isa, w2_e, r0, r1, job.shape.inter, a_ptr, 1, dst,
                                         chunk_rows);
                } else {
                    const float* a_ptr = act_f32_all.as<float>() +
                                         static_cast<std::size_t>(pid) * job.shape.inter;
                    dispatch_matvec_f32(job.isa, w2_e, r0, r1, job.shape.inter, a_ptr, 1, dst,
                                        chunk_rows);
                }
                continue;
            }
            if (is_bf16_path) {
                auto* a_tile = ws.x_bf16_buf.as<uint16_t>();
                for (int t = 0; t < nt; ++t) {
                    const int pid = st.pair_indices[p0 + t];
                    std::memcpy(a_tile + static_cast<std::size_t>(t) * job.shape.inter,
                                act_bf16_all.as<uint16_t>() +
                                    static_cast<std::size_t>(pid) * job.shape.inter,
                                static_cast<std::size_t>(job.shape.inter) * sizeof(uint16_t));
                }
                dispatch_matvec_bf16(job.isa, w2_e, r0, r1, job.shape.inter, a_tile, nt, d_tmp,
                                     chunk_rows);
            } else {
                auto* a_tile = ws.x_f32_buf.as<float>();
                for (int t = 0; t < nt; ++t) {
                    const int pid = st.pair_indices[p0 + t];
                    std::memcpy(a_tile + static_cast<std::size_t>(t) * job.shape.inter,
                                act_f32_all.as<float>() +
                                    static_cast<std::size_t>(pid) * job.shape.inter,
                                static_cast<std::size_t>(job.shape.inter) * sizeof(float));
                }
                dispatch_matvec_f32(job.isa, w2_e, r0, r1, job.shape.inter, a_tile, nt, d_tmp,
                                    chunk_rows);
            }
            for (int t = 0; t < nt; ++t) {
                const int pid = st.pair_indices[p0 + t];
                float* dst =
                    job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden + r0;
                std::memcpy(dst, d_tmp + static_cast<std::size_t>(t) * chunk_rows,
                            static_cast<std::size_t>(chunk_rows) * sizeof(float));
            }
        }
    }

    void run_fused_col_g32_task(int worker_idx, int exp_slot, int part_idx) {
        const EpochJob& job = job_line.job;
        ExpertEpochState& st = expert_states[static_cast<std::size_t>(exp_slot)];
        const int e = st.expert_id;
        SEPPIA_CHECK(e >= 0 && e < job.shape.experts,
                     "ExpertPool: missed expert_id out of range");
        SEPPIA_CHECK(job.host_expert.w13 != nullptr && job.host_expert.w2 != nullptr,
                     "ExpertPool: null host expert weight pointer");

        const int total_groups = job.shape.inter / k_mxfp4_qk;
        const int g0 = (total_groups * part_idx) / job.pf;
        const int g1 = (total_groups * (part_idx + 1)) / job.pf;
        const auto* const w1_e = static_cast<const uint8_t*>(job.host_expert.w13) +
                                 static_cast<std::size_t>(e) * job.w13_stride_bytes;
        const auto* const w2_e = static_cast<const uint8_t*>(job.host_expert.w2) +
                                 static_cast<std::size_t>(e) * job.w2_stride_bytes;

        WorkerScratch& ws = scratches[static_cast<std::size_t>(worker_idx)];
        const std::size_t half_d = static_cast<std::size_t>(job.shape.hidden / 2);
        const std::size_t plane_floats = static_cast<std::size_t>(k_spill_tile_nt) * half_d;
        float* const acc_base = ws.fused_acc_buf.as<float>();
        const detail::FusedColG32Scratch fsc{
            .out_even = acc_base,
            .out_odd = acc_base + plane_floats,
            .grp_even = acc_base + 2u * plane_floats,
            .grp_odd = acc_base + 3u * plane_floats,
        };

        const bool is_bf16_path =
            (job.isa == CpuMoeIsa::avx512_bf16 || job.isa == CpuMoeIsa::scalar);
        const std::size_t part_base_pairs =
            static_cast<std::size_t>(part_idx) * static_cast<std::size_t>(max_pairs);

        for (int p0 = 0; p0 < st.pair_count; p0 += k_spill_tile_nt) {
            const int nt = std::min(k_spill_tile_nt, st.pair_count - p0);
            const uint16_t* x_bf16_ptr =
                is_bf16_path
                    ? gather_x_tile(x_bf16_all.as<uint16_t>(), ws.x_bf16_buf.as<uint16_t>(), st, p0,
                                    nt, job.shape.hidden)
                    : nullptr;
            const float* x_f32_ptr =
                is_bf16_path ? nullptr
                             : gather_x_tile(job.x_host, ws.x_f32_buf.as<float>(), st, p0, nt,
                                             job.shape.hidden);

            const bool direct_out = (job.pf == 1 && nt == 1);
            float* const dst_tile =
                direct_out ? (job.out_host +
                              static_cast<std::size_t>(st.pair_indices[p0]) * job.shape.hidden)
                           : ws.temp_down_buf.as<float>();

            if (job.isa == CpuMoeIsa::avx512_bf16) {
                detail::fused_sqrelu_mxfp4_col_g32_avx512_bf16(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_bf16_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else if (job.isa == CpuMoeIsa::avx512_vnni) {
                detail::fused_sqrelu_mxfp4_col_g32_avx512_f32(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_f32_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else if (job.isa == CpuMoeIsa::avx2) {
                detail::fused_sqrelu_mxfp4_col_g32_avx2(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_f32_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            } else {
                detail::fused_sqrelu_mxfp4_col_g32_scalar(
                    w1_e, w2_e, job.shape.hidden, g0, g1, job.shape.act_clamp, x_bf16_ptr, nt, fsc,
                    dst_tile, job.shape.hidden);
            }

            if (!direct_out) {
                for (int t = 0; t < nt; ++t) {
                    const int pid = st.pair_indices[p0 + t];
                    const float* const src = dst_tile + static_cast<std::size_t>(t) * job.shape.hidden;
                    float* const dst =
                        (job.pf == 1)
                            ? (job.out_host + static_cast<std::size_t>(pid) * job.shape.hidden)
                            : (fused_partial_buf.as<float>() +
                               (part_base_pairs + static_cast<std::size_t>(pid)) *
                                   static_cast<std::size_t>(job.shape.hidden));
                    std::memcpy(dst, src,
                                static_cast<std::size_t>(job.shape.hidden) * sizeof(float));
                }
            }
        }

        if (job.pf > 1 && st.parts_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const float* const partials = fused_partial_buf.as<float>();
            const std::size_t hidden_u = static_cast<std::size_t>(job.shape.hidden);
            for (int p = 0; p < st.pair_count; ++p) {
                const int pid = st.pair_indices[p];
                float* const out = job.out_host + static_cast<std::size_t>(pid) * hidden_u;
                const float* const first = partials + static_cast<std::size_t>(pid) * hidden_u;
                std::memcpy(out, first, hidden_u * sizeof(float));
                for (int part = 1; part < job.pf; ++part) {
                    const float* const add_src =
                        partials +
                        (static_cast<std::size_t>(part) * static_cast<std::size_t>(max_pairs) +
                         static_cast<std::size_t>(pid)) *
                            hidden_u;
                    for (int d = 0; d < job.shape.hidden; ++d) out[d] += add_src[d];
                }
            }
        }
    }

    int part_tasks(int rows, int chunk, int part) const noexcept {
        return (expert_row_begin(rows, part_end, part + 1) - expert_row_begin(rows, part_end, part) + chunk - 1) / chunk;
    }

    // A group's tasks of `n` of expert e: the same for every layer and every guess, so that rows read ahead are found in its cache.
    struct Share {
        int begin = 0, count = 0;
    };
    static constexpr Share group_share(int n, int group, int n_groups, int e) noexcept {
        const int at = (group + e) % n_groups, b = n * at / n_groups;
        return {b, n * (at + 1) / n_groups - b};
    }

    // run(expert slot, task) for the tasks of one group that nobody took yet; `n` tasks per expert in the whole part.
    template <class Run>
    void take_tasks(std::atomic<int>& next, int n, int group, int n_groups, Run&& run) {
        const int each = (n + n_groups - 1) / n_groups, total = job_line.job.n_missed * each;
        while (next.load(std::memory_order_relaxed) < total && done_line.epoch_abort.load(std::memory_order_acquire) == 0) {
            const int t = next.fetch_add(1, std::memory_order_relaxed);
            if (t >= total) return;
            const Share s = group_share(n, group, n_groups, expert_states[static_cast<std::size_t>(t / each)].expert_id);
            if (t % each < s.count) run(t / each, s.begin + t % each);
        }
    }

    static uint64_t read_lines(const uint8_t* p, std::size_t bytes) noexcept {
        uint64_t sum = *static_cast<const volatile uint8_t*>(p);
        const uint8_t* const end = p + bytes;
        for (p += 64 - (reinterpret_cast<std::uintptr_t>(p) & 63u); p < end; p += 64) sum += *static_cast<const volatile uint8_t*>(p);
        return sum;
    }

    // The group's rows of the guessed experts into the cache, by real loads (prefetch instructions are dropped when the RAM is busy).
    // Ends within a few microseconds when work or another guess comes.
    void read_ahead(int worker_idx, uint64_t number, uint64_t seen_gen) noexcept {
        std::atomic<bool>& is_reading = readers[static_cast<std::size_t>(worker_idx)].is_reading;
        is_reading.store(true, std::memory_order_seq_cst);
        const auto stopped = [&]() noexcept {
            return wake_line.ahead.load(std::memory_order_seq_cst) != number || wake_line.generation.load(std::memory_order_acquire) != seen_gen;
        };
        if (!stopped()) {
            const AheadSlot& slot = ahead_slots[number % ahead_slots.size()];
            constexpr auto relaxed = std::memory_order_relaxed;
            const uint8_t *const w13 = slot.w13.load(relaxed), *const w2 = slot.w2.load(relaxed);
            const std::size_t w13_stride = slot.w13_stride.load(relaxed), w2_stride = slot.w2_stride.load(relaxed);
            const std::size_t w13_row = slot.w13_row.load(relaxed), w2_row = slot.w2_row.load(relaxed);
            const int inter = slot.inter.load(relaxed), hidden = slot.hidden.load(relaxed), count = slot.count.load(relaxed);
            const int part = worker_part[static_cast<std::size_t>(worker_idx)], first = part_group[static_cast<std::size_t>(part)];
            const int n_groups = part_group[static_cast<std::size_t>(part) + 1u] - first, mine = worker_group[static_cast<std::size_t>(worker_idx)];
            const int c0 = expert_row_begin(inter, part_end, part), c1 = expert_row_begin(inter, part_end, part + 1);
            const int r0 = expert_row_begin(hidden, part_end, part), r1 = expert_row_begin(hidden, part_end, part + 1);
            const int gn = part_tasks(inter, k_part_gate_rows, part), dn = part_tasks(hidden, k_part_down_rows, part);
            const int gate_each = (gn + n_groups - 1) / n_groups, each = gate_each + (dn + n_groups - 1) / n_groups;
            std::atomic<uint64_t>& next = groups[static_cast<std::size_t>(mine)].ahead;
            const auto take = [&]() noexcept {
                const uint64_t tag = number << 32;
                for (uint64_t v = next.load(relaxed);;) {
                    if ((v ^ tag) >> 32 != 0) {
                        if (next.compare_exchange_weak(v, tag | 1u, relaxed)) return 0;
                    } else if (v = next.fetch_add(1, relaxed); (v ^ tag) >> 32 == 0) {
                        return static_cast<int>(v & 0xFFFFFFFFu);
                    }
                }
            };
            const auto read_rows = [&](const uint8_t* w, std::size_t row, int from, int end) noexcept {
                constexpr std::size_t k_piece = 8192;
                const uint8_t* const to = w + static_cast<std::size_t>(end) * row;
                for (const uint8_t* p = w + static_cast<std::size_t>(from) * row; p < to; p += k_piece) {
                    if (stopped()) return false;
                    (void)read_lines(p, std::min(k_piece, static_cast<std::size_t>(to - p)));
                }
                return true;
            };
            while (!stopped()) {
                const int t = take();
                if (t >= count * each) break;
                const int e = slot.ids[static_cast<std::size_t>(t / each)].load(relaxed), k = t % each;
                if (k < gate_each) {
                    const Share s = group_share(gn, mine - first, n_groups, e);
                    if (k >= s.count) continue;
                    const uint8_t* const w = w13 + static_cast<std::size_t>(e) * w13_stride;
                    const int b = c0 + (s.begin + k) * k_part_gate_rows, end = std::min(c1, b + k_part_gate_rows);
                    if (!read_rows(w, w13_row, b, end) || !read_rows(w, w13_row, inter + b, inter + end)) break;
                } else {
                    const Share s = group_share(dn, mine - first, n_groups, e);
                    if (k - gate_each >= s.count) continue;
                    const int b = r0 + (s.begin + k - gate_each) * k_part_down_rows;
                    if (!read_rows(w2 + static_cast<std::size_t>(e) * w2_stride, w2_row, b, std::min(r1, b + k_part_down_rows))) break;
                }
            }
        }
        is_reading.store(false, std::memory_order_release);
    }

    // Only the rows of the thread's own node: first gate and up of all experts, then down; its own group's tasks before those of others.
    // Down waits until every node has finished gate and up of that expert, and reads its own rows into the cache meanwhile.
    void execute_part(int worker_idx) {
        const EpochJob& job = job_line.job;
        const int part = worker_part[static_cast<std::size_t>(worker_idx)];
        const int c0 = expert_row_begin(job.shape.inter, part_end, part), c1 = expert_row_begin(job.shape.inter, part_end, part + 1);
        const int r0 = expert_row_begin(job.shape.hidden, part_end, part), r1 = expert_row_begin(job.shape.hidden, part_end, part + 1);
        const int gn = part_tasks(job.shape.inter, k_part_gate_rows, part);
        const int dn = part_tasks(job.shape.hidden, k_part_down_rows, part);
        const int first = part_group[static_cast<std::size_t>(part)], n_groups = part_group[static_cast<std::size_t>(part) + 1u] - first;
        const int mine = worker_group[static_cast<std::size_t>(worker_idx)] - first;
        for (int i = 0; i < n_groups; ++i) {
            const int g = (mine + i) % n_groups;
            take_tasks(groups[static_cast<std::size_t>(first + g)].gate, gn, g, n_groups, [&](int slot, int task) {
                const int b = c0 + task * k_part_gate_rows;
                run_gate_up_task(worker_idx, slot, b, std::min(c1, b + k_part_gate_rows));
            });
        }
        for (int i = 0; i < n_groups; ++i) {
            const int g = (mine + i) % n_groups;
            take_tasks(groups[static_cast<std::size_t>(first + g)].down, dn, g, n_groups, [&](int slot, int task) {
                const int b = r0 + task * k_part_down_rows;
                run_down_task(worker_idx, slot, b, std::min(r1, b + k_part_down_rows));
            });
        }
    }

    // By columns a node needs only its own rows of up and its own groups of down: nothing to wait for before the sums are added.
    void execute_columns_part(int worker_idx) {
        const EpochJob& job = job_line.job;
        const int part = worker_part[static_cast<std::size_t>(worker_idx)], parts = part_count();
        const int f0 = job.pf * part / parts, mine = job.pf * (part + 1) / parts - f0;
        std::atomic<int>& next = part_tickets[static_cast<std::size_t>(part)].next_task;
        for (;;) {
            if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
            const int task = next.fetch_add(1, std::memory_order_relaxed);
            if (task >= job.n_missed * mine) return;
            run_fused_col_g32_task(worker_idx, task / mine, f0 + task % mine);
        }
    }

    // One batch in rounds: inputs to f32 or 16 bit, a copy per node; gate, up and activation; those to 16 bit; down. Each node takes its own rows.
    enum class BatchRound : uint8_t { none, inputs, up, middle, down };  // middle: results of `up` to 16 bit
    struct BatchUnit {
        int expert = 0;
        int begin = 0;
        int count = 0;
    };
    static constexpr int k_unit_pairs = 128;  // one task reads its weight rows once for so many pairs

    int part_count() const noexcept { return std::max(1, static_cast<int>(part_end.size())); }
    int part_row(int rows, int part) const noexcept {
        return part_end.empty() ? (part > 0 ? rows : 0) : expert_row_begin(rows, part_end, part);
    }

    void execute_batch(int worker_idx) {
        const ExpertBatch& b = *batch;
        const int part = part_end.empty() ? 0 : worker_part[static_cast<std::size_t>(worker_idx)];
        std::atomic<int>& next = batch_tickets[static_cast<std::size_t>(part)].next_task;
        const int hidden = b.shape.hidden, inter = b.shape.inter;
        const RowKind s16 = row_kind(b.host_expert.w13_format, batch_s16);
        const std::size_t x_stride = batch_stride(hidden), act_stride = batch_stride(inter);
        std::byte* const x = batch_x[static_cast<std::size_t>(part)].as<std::byte>();
        const auto stopped = [&]() noexcept {
            return done_line.epoch_abort.load(std::memory_order_acquire) != 0 ||
                   (b.cancel != nullptr && b.cancel->load(std::memory_order_relaxed));
        };
        if (batch_round == BatchRound::inputs) {
            for (int r = next.fetch_add(8, std::memory_order_relaxed); r < b.rows && !stopped();
                 r = next.fetch_add(8, std::memory_order_relaxed)) {
                for (int q = r; q < std::min(b.rows, r + 8); ++q) {
                    const uint16_t* const from = b.x_bf16 + static_cast<std::size_t>(q) * hidden;
                    std::byte* const to = x + static_cast<std::size_t>(q) * x_stride;
                    float* const f = batch_s16 ? scratches[static_cast<std::size_t>(worker_idx)].x_f32_buf.as<float>() : reinterpret_cast<float*>(to);
                    for (int i = 0; i < hidden; ++i) f[i] = std::bit_cast<float>(static_cast<uint32_t>(from[i]) << 16);
                    if (batch_s16) round_input(s16, f, hidden, to);
                }
            }
            return;
        }
        if (batch_round == BatchRound::middle) {
            const int pairs = b.pair_begin.back();
            for (int p = batch_next.fetch_add(8, std::memory_order_relaxed); p < pairs && !stopped();
                 p = batch_next.fetch_add(8, std::memory_order_relaxed)) {
                for (int q = p; q < std::min(pairs, p + 8); ++q) {
                    round_input(s16, batch_act.as<float>() + static_cast<std::size_t>(q) * inter, inter,
                                batch_act_s16.as<std::byte>() + static_cast<std::size_t>(q) * act_stride);
                }
            }
            return;
        }
        const bool up = batch_round == BatchRound::up;
        const int rows = up ? inter : hidden, chunk = up ? k_batch_gate_rows : k_batch_down_rows;
        const int r0 = part_row(rows, part), r1 = part_row(rows, part + 1), chunks = (r1 - r0 + chunk - 1) / chunk;
        const kernels::UpActMode mode = kernels::resolve_up_act_mode(b.host_expert.gate_up, b.shape);
        const bool avx2 = job_line.job.use_avx2_act;
        const auto multiply = [&](const uint8_t* w, int from, int end, int cols, const void* const* v, int nt, float* const* y) noexcept {
            if (batch_s16) return quant_rows(s16, b.host_expert.w13_format, w, from, end, cols, v, nt, y);
            mxfp4_rows_scalar(w, from, end, cols, v, nt, y);
        };
        float* const act = batch_act.as<float>();
        constexpr int k_nt = 32;
        std::array<const void*, k_nt> in;
        std::array<float*, k_nt> to, to_up;
        thread_local std::array<float, 2 * k_nt * std::max(k_batch_gate_rows, k_batch_down_rows)> gu;
        const int tasks = chunks * static_cast<int>(batch_units.size());
        for (int task = next.fetch_add(1, std::memory_order_relaxed); task < tasks && !stopped();
             task = next.fetch_add(1, std::memory_order_relaxed)) {
            const BatchUnit& u = batch_units[static_cast<std::size_t>(task / chunks)];
            const int c0 = r0 + task % chunks * chunk, c1 = std::min(r1, c0 + chunk), n_rows = c1 - c0;
            const std::size_t e = static_cast<std::size_t>(u.expert);
            const uint8_t* const w = up ? static_cast<const uint8_t*>(b.host_expert.w13) + e * b.w13_stride_bytes
                                        : static_cast<const uint8_t*>(b.host_expert.w2) + e * b.w2_stride_bytes;
            for (int p = u.begin; p < u.begin + u.count; p += k_nt) {
                const int nt = std::min(k_nt, u.begin + u.count - p);
                for (int t = 0; t < nt; ++t) {
                    const auto pair = static_cast<std::size_t>(p + t), i = static_cast<std::size_t>(t);
                    in[i] = up ? static_cast<const void*>(x + static_cast<std::size_t>(b.pair_row[pair]) * x_stride)
                               : batch_s16 ? static_cast<const void*>(batch_act_s16.as<std::byte>() + pair * act_stride) : act + pair * inter;
                    to[i] = up ? gu.data() + i * n_rows : b.out + pair * hidden + c0;
                    to_up[i] = gu.data() + static_cast<std::size_t>(k_nt + t) * n_rows;
                }
                multiply(w, c0, c1, up ? hidden : inter, in.data(), nt, to.data());
                if (!up) continue;
                multiply(w, inter + c0, inter + c1, hidden, in.data(), nt, to_up.data());
                for (int t = 0; t < nt; ++t) {
                    const auto i = static_cast<std::size_t>(t);
                    float* const dst = act + (static_cast<std::size_t>(p) + i) * inter + c0;
                    if (avx2) {
                        detail::eval_up_act_row_avx2(mode, to[i], to_up[i], n_rows, b.shape.swiglu_limit, b.shape.act_clamp, dst);
                    } else {
                        eval_up_act_row_scalar(mode, to[i], to_up[i], n_rows, b.shape.swiglu_limit, b.shape.act_clamp, dst);
                    }
                }
            }
        }
    }

    static void mxfp4_rows_scalar(const uint8_t* w, int r0, int r1, int cols, const void* const* x, int nt,
                                  float* const* y) noexcept {
        for (int t = 0; t < nt; ++t) detail::mxfp4_matvec_scalar_f32(w, r0, r1, cols, static_cast<const float*>(x[t]), 1, y[t], r1 - r0);
    }

    const ExpertBatch* batch = nullptr;
    BatchRound batch_round = BatchRound::none;
    std::vector<BatchUnit> batch_units;
    std::vector<TicketLine> batch_tickets;
    std::vector<AlignedBuffer> batch_x;
    AlignedBuffer batch_act;
    AlignedBuffer batch_act_s16;
    bool batch_s16 = false;  // inputs in 16 bit; else f32 and the plain loop
    std::atomic<int> batch_next{0};
    std::size_t batch_stride(int cols) const noexcept {
        return batch_s16 ? input_stride({{k_mxfp4_qk, k_mxfp4_block_bytes}, true}, cols) : static_cast<std::size_t>(cols) * sizeof(float);
    }

    // The job in job_line on all threads, the caller included; returns when all are done.
    void run_epoch() {
        ticket_line.next_task.store(0, std::memory_order_relaxed);
        done_line.epoch_abort.store(0, std::memory_order_relaxed);
        epoch_err = nullptr;
        done_line.remaining_workers.store(worker_count, std::memory_order_relaxed);

        const uint64_t next_gen = wake_line.generation.load(std::memory_order_relaxed) + 1u;
        wake_line.generation.store(next_gen, std::memory_order_seq_cst);
        wake_line.ahead.store(0, std::memory_order_relaxed);  // nobody goes on with a guess after its layer
        if (wake_line.sleeping_workers.load(std::memory_order_seq_cst) != 0u) {
            {
                std::lock_guard lk(sleep_sync.mu);
            }
            sleep_sync.cv_work.notify_all();
        }

        try {
            execute_epoch(worker_count);
        } catch (...) {
            {
                std::lock_guard elk(err_mu);
                if (!epoch_err) epoch_err = std::current_exception();
            }
            done_line.epoch_abort.store(1, std::memory_order_release);
        }

        if (done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
            for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                os::cpu_relax();
                if (done_line.done_generation.load(std::memory_order_acquire) == next_gen) {
                    break;
                }
            }
            if (done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
                const auto deadline =
                    std::chrono::steady_clock::now() + std::chrono::microseconds(k_caller_spin_us);
                while (done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
                    for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                        os::cpu_relax();
                        if (done_line.done_generation.load(std::memory_order_acquire) ==
                            next_gen) {
                            break;
                        }
                    }
                    if (done_line.done_generation.load(std::memory_order_acquire) == next_gen) {
                        break;
                    }
                    if (std::chrono::steady_clock::now() >= deadline) break;
                }
            }
            if (done_line.done_generation.load(std::memory_order_acquire) != next_gen) {
                std::unique_lock lk(sleep_sync.mu);
                done_line.caller_sleeping.store(true, std::memory_order_seq_cst);
                sleep_sync.cv_done.wait(lk, [&] {
                    return done_line.done_generation.load(std::memory_order_seq_cst) == next_gen;
                });
                done_line.caller_sleeping.store(false, std::memory_order_release);
            }
        }
        if (epoch_err) std::rethrow_exception(epoch_err);
    }

    void execute_epoch(int worker_idx) {
        if (batch != nullptr) return execute_batch(worker_idx);
        const EpochJob& job = job_line.job;
        if (job.use_parts) return job.use_fused_col_g32 ? execute_columns_part(worker_idx) : execute_part(worker_idx);
        if (job.use_fused_col_g32) {
            for (;;) {
                if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
                const int task = ticket_line.next_task.fetch_add(1, std::memory_order_relaxed);
                if (task >= job.total_tasks) return;
                run_fused_col_g32_task(worker_idx, task / job.pf, task % job.pf);
            }
        }
        const int gu_total = job.n_missed * job.pg;
        for (;;) {
            if (done_line.epoch_abort.load(std::memory_order_acquire) != 0) return;
            const int task = ticket_line.next_task.fetch_add(1, std::memory_order_relaxed);
            if (task >= job.total_tasks) return;
            if (task < gu_total) {
                const auto [c0, c1] = partition_rows_quarter_tail(job.shape.inter, job.pg, task % job.pg);
                run_gate_up_task(worker_idx, task / job.pg, c0, c1);
            } else {
                const int d_task = task - gu_total;
                const auto [r0, r1] = partition_rows_quarter_tail(job.shape.hidden, job.pd, d_task % job.pd);
                run_down_task(worker_idx, d_task / job.pd, r0, r1);
            }
        }
    }

    void worker_loop(int worker_idx) {
        uint64_t seen_gen = 0, seen_ahead = 0;
        const auto look_ahead = [&] {
            const uint64_t number = wake_line.ahead.load(std::memory_order_acquire);
            if (number == seen_ahead) return;
            seen_ahead = number;
            if (number != 0) read_ahead(worker_idx, number, seen_gen);
        };
        for (;;) {
            uint64_t cur = wake_line.generation.load(std::memory_order_acquire);
            if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                    os::cpu_relax();
                    cur = wake_line.generation.load(std::memory_order_acquire);
                    if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) break;
                }
                if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                    const auto deadline = std::chrono::steady_clock::now() +
                                          std::chrono::microseconds(k_worker_spin_us);
                    while (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                        for (int sp = 0; sp < k_spin_check_stride; ++sp) {
                            look_ahead();
                            os::cpu_relax();
                            cur = wake_line.generation.load(std::memory_order_acquire);
                            if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) {
                                break;
                            }
                        }
                        if (cur != seen_gen || wake_line.stop.load(std::memory_order_acquire)) {
                            break;
                        }
                        if (std::chrono::steady_clock::now() >= deadline) break;
                    }
                }
            }
            if (cur == seen_gen && !wake_line.stop.load(std::memory_order_acquire)) {
                std::unique_lock lk(sleep_sync.mu);
                wake_line.sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                sleep_sync.cv_work.wait(lk, [&] {
                    return wake_line.generation.load(std::memory_order_seq_cst) != seen_gen ||
                           wake_line.stop.load(std::memory_order_seq_cst);
                });
                wake_line.sleeping_workers.fetch_sub(1, std::memory_order_acq_rel);
                cur = wake_line.generation.load(std::memory_order_acquire);
            }
            if (wake_line.stop.load(std::memory_order_acquire) && cur == seen_gen) return;
            seen_gen = cur;

            struct ActiveGuard {
                Impl* self;
                uint64_t gen;
                ~ActiveGuard() noexcept {
                    if (self->done_line.remaining_workers.fetch_sub(1, std::memory_order_acq_rel) ==
                        1) {
                        self->done_line.done_generation.store(gen, std::memory_order_seq_cst);
                        if (self->done_line.caller_sleeping.load(std::memory_order_seq_cst)) {
                            {
                                std::lock_guard lk(self->sleep_sync.mu);
                            }
                            self->sleep_sync.cv_done.notify_one();
                        }
                    }
                }
            } guard{this, cur};

            try {
                execute_epoch(worker_idx);
            } catch (...) {
                {
                    std::lock_guard elk(err_mu);
                    if (!epoch_err) epoch_err = std::current_exception();
                }
                done_line.epoch_abort.store(1, std::memory_order_release);
            }
        }
    }
};

bool can_compute_expert_rows(const kernels::Expert& ex, const kernels::MoeShape& shape) noexcept {
    if (ex.w13_layout != kernels::ExpertLayout::row_major) return false;
    if (ex.w13_format == kernels::ExpertFormat::mxfp4 && ex.w2_format == kernels::ExpertFormat::mxfp4) {
        return ex.w2_layout == kernels::ExpertLayout::row_major || ex.w2_layout == kernels::ExpertLayout::mxfp4_col_g32;
    }
    return ex.w2_layout == kernels::ExpertLayout::row_major && ex.gate_up == kernels::GateUpLayout::split &&
           detail::quant_row_spec(ex.w13_format).takes(shape.hidden) && detail::quant_row_spec(ex.w2_format).takes(shape.inter);
}

ExpertPool::ExpertPool(const ExpertPoolPlan& plan, int max_hidden, int max_inter,
                       int max_decode_rows, int max_top_k, std::optional<CpuMoeIsa> forced_isa)
    : impl_(std::make_unique<Impl>(plan, max_hidden, max_inter, max_decode_rows, max_top_k,
                                   forced_isa)) {}

ExpertPool::~ExpertPool() noexcept = default;

int ExpertPool::worker_count() const noexcept { return impl_->worker_count; }

CpuMoeIsa ExpertPool::active_isa(int rows) const noexcept { return impl_->resolve_isa(rows); }

void ExpertPool::run_layer(const kernels::Expert& host_expert, const kernels::MoeShape& shape,
                           std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                           std::span<const int32_t> ids_host, std::span<const float> x_host,
                           std::span<float> out_host) {
    if (rows <= 0) return;
    SEPPIA_CHECK(rows <= impl_->max_decode_rows, "ExpertPool::run_layer: rows exceeds capacity");
    SEPPIA_CHECK(shape.hidden > 0 && shape.hidden <= impl_->max_hidden &&
                     (shape.hidden % k_mxfp4_qk) == 0,
                 "ExpertPool::run_layer: invalid hidden dim");
    SEPPIA_CHECK(shape.inter > 0 && shape.inter <= impl_->max_inter &&
                     (shape.inter % k_mxfp4_qk) == 0,
                 "ExpertPool::run_layer: invalid inter dim");
    SEPPIA_CHECK(shape.top_k > 0 && rows * shape.top_k <= impl_->max_pairs,
                 "ExpertPool::run_layer: rows * top_k exceeds capacity");
    SEPPIA_CHECK(can_compute_expert_rows(host_expert, shape), "ExpertPool::run_layer: unsupported expert format or layout");
    const bool use_fused_col_g32 = host_expert.w2_layout == kernels::ExpertLayout::mxfp4_col_g32;
    if (use_fused_col_g32) {
        SEPPIA_CHECK(host_expert.gate_up == kernels::GateUpLayout::nongated &&
                         shape.act == kernels::MoeAct::squared_relu_tanh &&
                         (shape.hidden % 128) == 0,
                     "ExpertPool::run_layer: mxfp4_col_g32 requires nongated squared_relu_tanh and "
                     "hidden % 128 == 0");
    }
    SEPPIA_CHECK(kernels::is_supported_moe_act_layout(host_expert.gate_up, shape.act),
                 "ExpertPool::run_layer: unsupported gate_up/act combination");

    const std::size_t total_pairs =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(shape.top_k);
    SEPPIA_CHECK(ids_host.size() >= total_pairs, "ExpertPool::run_layer: ids_host too small");
    SEPPIA_CHECK(x_host.size() >= static_cast<std::size_t>(rows) * shape.hidden,
                 "ExpertPool::run_layer: x_host too small");
    SEPPIA_CHECK(out_host.size() >= total_pairs * shape.hidden,
                 "ExpertPool::run_layer: out_host too small");

    int n_missed = 0;
    std::array<uint8_t, k_spill_max_decode_rows> row_needed{};
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < shape.top_k; ++k) {
            const int pid = r * shape.top_k + k;
            const int32_t e = ids_host[static_cast<std::size_t>(pid)];
            if (e < 0) continue;
            row_needed[static_cast<std::size_t>(r)] = 1;
            int found = -1;
            for (int m = 0; m < n_missed; ++m) {
                if (impl_->expert_states[static_cast<std::size_t>(m)].expert_id == e) {
                    found = m;
                    break;
                }
            }
            if (found < 0) {
                found = n_missed++;
                ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(found)];
                st.expert_id = e;
                st.pair_count = 0;
            }
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(found)];
            SEPPIA_CHECK(st.pair_count < k_spill_max_decode_rows,
                         "ExpertPool::run_layer: expert pair count overflow");
            st.pair_indices[st.pair_count] = pid;
            st.row_indices[st.pair_count] = r;
            ++st.pair_count;
        }
    }
    if (n_missed == 0) return;

    const CpuMoeIsa isa = impl_->resolve_isa(rows);
    const bool can_s16 = isa == CpuMoeIsa::avx2 && host_expert.gate_up == kernels::GateUpLayout::split && !use_fused_col_g32;
    const RowKind up_quant = row_kind(host_expert.w13_format, can_s16), down_quant = row_kind(host_expert.w2_format, can_s16);
    const bool is_bf16_path = (isa == CpuMoeIsa::avx512_bf16 || isa == CpuMoeIsa::scalar);
    if (is_bf16_path && !up_quant) {
        for (int r = 0; r < rows; ++r) {
            if (row_needed[static_cast<std::size_t>(r)] == 0) continue;
            const float* src = x_host.data() + static_cast<std::size_t>(r) * shape.hidden;
            convert_row_bf16(src, shape.hidden,
                             impl_->x_bf16_all.as<uint16_t>() +
                                 static_cast<std::size_t>(r) * shape.hidden);
        }
    }

    const int active_threads = impl_->worker_count + 1;
    int pg = 1;
    int pd = 1;
    int pf = 1;
    int total_tasks = 0;
    if (use_fused_col_g32) {
        pf = detail::fused_parts(shape.inter / k_mxfp4_qk);
        for (Impl::TicketLine& t : impl_->part_tickets) t.next_task.store(0, std::memory_order_relaxed);
        for (int m = 0; m < n_missed; ++m) {
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(m)];
            st.parts_left.store(pf, std::memory_order_relaxed);
        }
        total_tasks = n_missed * pf;
    } else {
        pg = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1,
                        std::max(1, shape.inter / 16));
        pd = std::clamp(std::max(1, (active_threads * 2 + n_missed - 1) / n_missed), 1,
                        std::max(1, shape.hidden / 16));
        int gate_tasks = pg;
        if (!impl_->part_end.empty()) {
            gate_tasks = 0;
            for (std::size_t p = 0; p < impl_->part_end.size(); ++p) {
                gate_tasks += impl_->part_tasks(shape.inter, k_part_gate_rows, static_cast<int>(p));
            }
            for (Impl::GroupLine& g : impl_->groups) {
                g.gate.store(0, std::memory_order_relaxed);
                g.down.store(0, std::memory_order_relaxed);
            }
        }
        for (int m = 0; m < n_missed; ++m) {
            ExpertEpochState& st = impl_->expert_states[static_cast<std::size_t>(m)];
            st.gu_left.store(gate_tasks, std::memory_order_relaxed);
            st.ready.store(0, std::memory_order_relaxed);
        }
        total_tasks = n_missed * (pg + pd);
    }

    const bool use_avx2_act =
        (isa != CpuMoeIsa::scalar) && impl_->features.has_avx2 && impl_->features.has_fma;
    impl_->job_line.job = Impl::EpochJob{
        .host_expert = host_expert,
        .shape = shape,
        .w13_stride_bytes = w13_stride_bytes,
        .w2_stride_bytes = w2_stride_bytes,
        .rows = rows,
        .n_missed = n_missed,
        .pg = pg,
        .pd = pd,
        .pf = pf,
        .total_tasks = total_tasks,
        .use_parts = !impl_->part_end.empty(),
        .isa = isa,
        .use_avx2_act = use_avx2_act,
        .use_fused_col_g32 = use_fused_col_g32,
        .up_quant = up_quant,
        .down_quant = down_quant,
        .x_host = x_host.data(),
        .out_host = out_host.data(),
    };
    if (up_quant) {
        Impl& im = *impl_;
        const std::size_t x_stride = Impl::input_stride(up_quant, shape.hidden);
        const std::size_t x_bytes = static_cast<std::size_t>(im.max_decode_rows) * x_stride;
        const std::size_t act_bytes = static_cast<std::size_t>(im.max_pairs) * Impl::input_stride(down_quant, shape.inter);
        if (im.x_q8_all.bytes < x_bytes) im.x_q8_all = AlignedBuffer(x_bytes);
        if (im.act_q8_all.bytes < act_bytes) im.act_q8_all = AlignedBuffer(act_bytes);
        for (int r = 0; r < rows; ++r) {
            if (row_needed[static_cast<std::size_t>(r)] == 0) continue;
            im.round_input(up_quant, x_host.data() + static_cast<std::size_t>(r) * shape.hidden, shape.hidden,
                           im.x_q8_all.as<std::byte>() + static_cast<std::size_t>(r) * x_stride);
        }
    }
    impl_->run_epoch();
}

bool ExpertPool::can_read_ahead() const noexcept { return !impl_->part_end.empty(); }

void ExpertPool::read_ahead(const kernels::Expert& ex, const kernels::MoeShape& shape, std::size_t w13_stride_bytes,
                            std::size_t w2_stride_bytes, std::span<const int32_t> experts) noexcept {
    Impl& im = *impl_;
    if (!can_read_ahead() || ex.w13 == nullptr || ex.w2 == nullptr || ex.w2_layout != kernels::ExpertLayout::row_major ||
        ex.gate_up != kernels::GateUpLayout::split || !can_compute_expert_rows(ex, shape)) {
        return;
    }
    const uint64_t number = im.ahead_count + 1;  // taken only when published: else the ring comes round to a slot still being read
    Impl::AheadSlot& slot = im.ahead_slots[number % im.ahead_slots.size()];
    constexpr auto relaxed = std::memory_order_relaxed;
    int n = 0;
    for (const int32_t e : experts) {
        if (e < 0 || e >= shape.experts || n == Impl::k_max_ahead) continue;
        bool is_new = true;
        for (int i = 0; i < n; ++i) is_new = is_new && slot.ids[static_cast<std::size_t>(i)].load(relaxed) != e;
        if (is_new) slot.ids[static_cast<std::size_t>(n++)].store(e, relaxed);
    }
    if (n == 0) return;
    slot.w13.store(static_cast<const uint8_t*>(ex.w13), relaxed);
    slot.w2.store(static_cast<const uint8_t*>(ex.w2), relaxed);
    slot.w13_stride.store(w13_stride_bytes, relaxed);
    slot.w2_stride.store(w2_stride_bytes, relaxed);
    slot.w13_row.store(row_kind(ex.w13_format, true).spec.row_bytes(shape.hidden), relaxed);
    slot.w2_row.store(row_kind(ex.w2_format, true).spec.row_bytes(shape.inter), relaxed);
    slot.hidden.store(shape.hidden, relaxed);
    slot.inter.store(shape.inter, relaxed);
    slot.count.store(n, relaxed);
    im.ahead_count = number;
    im.wake_line.ahead.store(number, std::memory_order_seq_cst);
}

void ExpertPool::stop_reading_ahead() noexcept {
    impl_->wake_line.ahead.store(0, std::memory_order_seq_cst);
    for (Impl::ReaderLine& r : impl_->readers) {
        while (r.is_reading.load(std::memory_order_seq_cst)) os::cpu_relax();
    }
}

void ExpertPool::run_batch(const ExpertBatch& b) {
    if (b.rows <= 0 || b.experts.empty()) return;
    Impl& im = *impl_;
    const std::size_t n = b.experts.size();
    SEPPIA_CHECK(b.pair_begin.size() == n + 1u && b.pair_begin[0] == 0 &&
                     b.pair_row.size() >= static_cast<std::size_t>(b.pair_begin[n]) && b.x_bf16 != nullptr && b.out != nullptr,
                 "ExpertPool::run_batch: bad lists");
    SEPPIA_CHECK(b.shape.hidden > 0 && b.shape.hidden <= im.max_hidden && b.shape.hidden % k_mxfp4_qk == 0 &&
                     b.shape.inter > 0 && b.shape.inter <= im.max_inter && b.shape.inter % k_mxfp4_qk == 0,
                 "ExpertPool::run_batch: bad shape");
    const kernels::Expert& ex = b.host_expert;
    SEPPIA_CHECK(ex.w13 != nullptr && ex.w2 != nullptr && ex.w13_format == kernels::ExpertFormat::mxfp4 &&
                     ex.w2_format == kernels::ExpertFormat::mxfp4 && ex.gate_up == kernels::GateUpLayout::split &&
                     ex.w13_layout == kernels::ExpertLayout::row_major && ex.w2_layout == kernels::ExpertLayout::row_major &&
                     kernels::is_supported_moe_act_layout(ex.gate_up, b.shape.act),
                 "ExpertPool::run_batch: needs MXFP4 with gate and up apart, by rows");
    im.batch_units.clear();
    for (std::size_t i = 0; i < n; ++i) {
        const int e = b.experts[i], end = b.pair_begin[i + 1];
        SEPPIA_CHECK(e >= 0 && e < b.shape.experts && end >= b.pair_begin[i], "ExpertPool::run_batch: bad expert");
        for (int p = b.pair_begin[i]; p < end; p += Impl::k_unit_pairs) {
            im.batch_units.push_back({e, p, std::min(Impl::k_unit_pairs, end - p)});
        }
    }
    const auto pairs = static_cast<std::size_t>(b.pair_begin[n]);
    for (std::size_t p = 0; p < pairs; ++p) {
        SEPPIA_CHECK(b.pair_row[p] >= 0 && b.pair_row[p] < b.rows, "ExpertPool::run_batch: bad token");
    }
    const int parts = im.part_count();
    if (im.batch_tickets.empty()) im.batch_tickets = std::vector<Impl::TicketLine>(static_cast<std::size_t>(parts));
    const bool use_avx2 = im.forced_isa.value_or(CpuMoeIsa::avx2) != CpuMoeIsa::scalar && im.features.has_avx2 && im.features.has_fma;
    im.batch_s16 = use_avx2;
    const std::size_t x_bytes = static_cast<std::size_t>(b.rows) * im.batch_stride(b.shape.hidden);
    const std::size_t s16_bytes = use_avx2 ? pairs * im.batch_stride(b.shape.inter) : 0u;
    if (im.batch_act_s16.bytes < s16_bytes) im.batch_act_s16 = AlignedBuffer(s16_bytes);
    const std::size_t act_bytes = pairs * static_cast<std::size_t>(b.shape.inter) * sizeof(float);
    im.batch_x.resize(static_cast<std::size_t>(parts));
    for (AlignedBuffer& x : im.batch_x) {
        if (x.bytes < x_bytes) x = AlignedBuffer(x_bytes);
    }
    if (im.batch_act.bytes < act_bytes) im.batch_act = AlignedBuffer(act_bytes);
    im.job_line.job = Impl::EpochJob{};
    im.job_line.job.use_avx2_act = use_avx2;
    struct Done {
        Impl& im;
        ~Done() noexcept {
            im.batch = nullptr;
            im.batch_round = Impl::BatchRound::none;
        }
    } done{im};
    im.batch = &b;
    for (const auto round : {Impl::BatchRound::inputs, Impl::BatchRound::up, Impl::BatchRound::middle, Impl::BatchRound::down}) {
        if (round == Impl::BatchRound::middle && !im.batch_s16) continue;
        im.batch_round = round;
        im.batch_next.store(0, std::memory_order_relaxed);
        for (Impl::TicketLine& t : im.batch_tickets) t.next_task.store(0, std::memory_order_relaxed);
        im.run_epoch();
        if (b.cancel != nullptr && b.cancel->load(std::memory_order_relaxed)) return;
    }
}

}  // namespace seppia::models
