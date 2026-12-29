#include "core/convert.h"
#include "core/os.h"
#include "models/common/spill_moe.h"
#include "models/common/spill/host.h"
#include "models/common/spill/mxfp4_s16.h"
#include "models/common/spill/quant_rows.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <bit>
#include <utility>
#include <span>
#include <random>
#include <optional>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::models;

constexpr std::size_t k_mxfp4_block_bytes = 17;
constexpr std::array<double, 16> k_e2m1_f64 = {
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

struct SplitMix64 {
    uint64_t s = 0x123456789ABCDEF0ULL;
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
};

std::vector<uint8_t> make_mxfp4_matrix(SplitMix64& rng, int rows, int cols,
                                       bool extreme_ue8m0 = false) {
    const int nblocks = cols / 32;
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * nblocks * k_mxfp4_block_bytes);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            uint8_t* p =
                out.data() + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            uint8_t e = static_cast<uint8_t>(122 + (rng.next() % 9u));
            if (extreme_ue8m0 && ((r + b) % 5 == 0)) {
                e = ((r + b) & 1) ? uint8_t{0x00} : uint8_t{0x7E};
            }
            p[0] = e;
            for (int j = 0; j < 16; ++j) p[1 + j] = static_cast<uint8_t>(rng.next() & 0xFFu);
        }
    }
    return out;
}

std::vector<double> dequant_mxfp4_f64(const std::vector<uint8_t>& raw, int rows, int cols) {
    const int nblocks = cols / 32;
    std::vector<double> out(static_cast<std::size_t>(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const uint8_t* p =
                raw.data() + (static_cast<std::size_t>(r) * nblocks + b) * k_mxfp4_block_bytes;
            const double sc = static_cast<double>(ue8m0_to_f32(p[0]));
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = p[1 + j];
                out[static_cast<std::size_t>(r) * cols + b * 32 + j] =
                    k_e2m1_f64[byte & 0x0Fu] * sc;
                out[static_cast<std::size_t>(r) * cols + b * 32 + 16 + j] =
                    k_e2m1_f64[byte >> 4] * sc;
            }
        }
    }
    return out;
}

double rel_l2_f64(std::span<const float> got, std::span<const double> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double rel_l2_f32(std::span<const float> got, std::span<const float> ref) noexcept {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

void test_lru_in_flight_evict_before_land_and_accepted_only() {
    LruPolicyConfig cfg{};
    cfg.admit_uses = 2;
    cfg.admit_margin = 2;
    cfg.use_half_life_tokens = 128;
    cfg.victim_half_life_tokens = 256;
    cfg.max_claims_per_row = 128;
    cfg.look_cap = 15;

    LayerLruState lru(8, 2, cfg);
    lru.seed_initial(2);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[0], 0);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[1], 1);
    SEPPIA_TEST_EQ(lru.slot_state(0), SlotState::resident);
    SEPPIA_TEST_EQ(lru.slot_state(1), SlotState::resident);

    std::vector<PromoClaim> claims;
    const std::array<int32_t, 1> miss5{5};
    lru.observe_window(1, 1, miss5, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{0});
    lru.observe_window(1, 1, miss5, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{0});
    lru.observe_window(1, 1, miss5, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{1});

    const PromoClaim c = claims[0];
    SEPPIA_TEST_EQ(c.layer, 3);
    SEPPIA_TEST_EQ(c.new_expert, 5);
    SEPPIA_TEST_EQ(c.evicted_expert, 0);
    SEPPIA_TEST_EQ(c.dst_slot, 0);
    SEPPIA_TEST_CHECK(lru.has_promo_in_flight());
    SEPPIA_TEST_CHECK(lru.is_dirty());
    SEPPIA_TEST_EQ(lru.expert_to_slot()[0], -1);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[5], -1);
    SEPPIA_TEST_EQ(lru.slot_state(0), SlotState::in_flight);

    claims.clear();
    const std::array<int32_t, 1> miss6{6};
    for (int i = 0; i < 4; ++i) lru.observe_window(1, 1, miss6, 3, claims);
    SEPPIA_TEST_EQ(claims.size(), std::size_t{0});

    lru.clear_dirty();
    lru.land_claim(c);
    SEPPIA_TEST_CHECK(!lru.has_promo_in_flight());
    SEPPIA_TEST_CHECK(lru.is_dirty());
    SEPPIA_TEST_EQ(lru.slot_state(0), SlotState::resident);
    SEPPIA_TEST_EQ(lru.expert_to_slot()[5], 0);

    lru.begin_spec_window();
    const uint64_t stamp1_before = lru.slot_stamp(1);
    const int looks1_before = lru.slot_looks(1);
    const std::array<int32_t, 4> spec_ids{5, 1, 1, 1};
    claims.clear();
    lru.observe_window(4, 1, spec_ids, 3, claims);
    SEPPIA_TEST_CHECK(lru.slot_stamp(1) > stamp1_before);

    lru.settle_accepted(1, 1, spec_ids);
    SEPPIA_TEST_EQ(lru.slot_stamp(1), stamp1_before);
    SEPPIA_TEST_EQ(lru.slot_looks(1), looks1_before);

    LayerLruState cap_lru(16, 4, LruPolicyConfig{.admit_uses = 1, .admit_margin = 0, .max_claims_per_row = 1});
    std::vector<PromoClaim> cap_claims;
    const std::array<int32_t, 4> four_misses{4, 5, 6, 7};
    cap_lru.observe_window(1, 4, four_misses, 0, cap_claims);
    SEPPIA_TEST_EQ(cap_claims.size(), std::size_t{1});

    cap_lru.observe_window(0, 4, {}, 0, cap_claims);
    SEPPIA_TEST_EQ(cap_claims.size(), std::size_t{1});

    LayerLruState decay_lru(8, 2, LruPolicyConfig{.use_half_life_tokens = 4, .victim_half_life_tokens = 8});
    decay_lru.seed_initial(2);
    const std::array<int32_t, 1> hit0{0};
    for (int i = 0; i < 3; ++i) decay_lru.observe_window(1, 1, hit0, 0, cap_claims);
    const int use_before = decay_lru.use_count(0);
    SEPPIA_TEST_CHECK(use_before >= 3);
    const std::array<int32_t, 1> hit1{1};
    decay_lru.observe_window(1, 1, hit1, 0, cap_claims);
    SEPPIA_TEST_CHECK(decay_lru.use_count(0) < use_before);

    LayerLruState seed_lru(16, 4, LruPolicyConfig{.admit_uses = 2, .admit_margin = 0});
    const std::array<int32_t, 5> ranked{12, 13, 12, 14, 15};
    seed_lru.seed_experts(ranked);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(0), 12);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(1), 13);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(2), 14);
    SEPPIA_TEST_EQ(seed_lru.slot_to_expert(3), 15);
    SEPPIA_TEST_EQ(seed_lru.expert_to_slot()[12], 0);
    SEPPIA_TEST_EQ(seed_lru.expert_to_slot()[15], 3);
    SEPPIA_TEST_EQ(seed_lru.slot_state(0), SlotState::resident);

    std::vector<PromoClaim> settle_claims;
    const std::array<int32_t, 1> miss7{7};
    seed_lru.begin_spec_window();
    seed_lru.settle_accepted(1, 1, miss7, 0, &settle_claims);
    SEPPIA_TEST_EQ(seed_lru.use_count(7), 1);
    SEPPIA_TEST_EQ(settle_claims.size(), std::size_t{0});
    seed_lru.begin_spec_window();
    seed_lru.settle_accepted(1, 1, miss7, 0, &settle_claims);
    SEPPIA_TEST_EQ(seed_lru.use_count(7), 2);
    SEPPIA_TEST_EQ(settle_claims.size(), std::size_t{1});
    SEPPIA_TEST_EQ(settle_claims[0].new_expert, 7);

    LayerLruState warm_lru(16, 4);
    warm_lru.seed_initial(2);
    const std::array<int32_t, 1> bump0{0};
    std::vector<PromoClaim> warm_claims;
    for (int i = 0; i < 4; ++i) warm_lru.observe_window(1, 1, bump0, 0, warm_claims);
    const int looks0_before = warm_lru.slot_looks(0);
    warm_lru.resize_live_slots(4);
    warm_lru.clear_dirty();
    warm_lru.warm_slot(2, 9);
    SEPPIA_TEST_CHECK(warm_lru.is_dirty());
    SEPPIA_TEST_EQ(warm_lru.slot_to_expert(2), 9);
    SEPPIA_TEST_EQ(warm_lru.expert_to_slot()[9], 2);
    SEPPIA_TEST_EQ(warm_lru.slot_state(2), SlotState::resident);
    SEPPIA_TEST_EQ(warm_lru.slot_looks(0), looks0_before);
    warm_lru.warm_slot(1, 10);
    SEPPIA_TEST_EQ(warm_lru.expert_to_slot()[1], -1);
    SEPPIA_TEST_EQ(warm_lru.expert_to_slot()[10], 1);
    SEPPIA_TEST_EQ(warm_lru.slot_to_expert(1), 10);
    warm_lru.warm_slot(0, 12);
    SEPPIA_TEST_EQ(warm_lru.expert_to_slot()[0], -1);
    SEPPIA_TEST_EQ(warm_lru.expert_to_slot()[12], 0);
    SEPPIA_TEST_EQ(warm_lru.slot_looks(0), 1);
    warm_lru.warm_slot(3, 10);
    SEPPIA_TEST_EQ(warm_lru.slot_to_expert(3), -1);
    SEPPIA_TEST_EQ(warm_lru.expert_to_slot()[10], 1);
    warm_lru.warm_slot(-1, 11);
    warm_lru.warm_slot(3, 99);
    SEPPIA_TEST_EQ(warm_lru.slot_to_expert(3), -1);

    LayerLruState flight_lru(16, 2, LruPolicyConfig{.admit_uses = 1, .admit_margin = 0});
    flight_lru.seed_initial(1);
    flight_lru.resize_live_slots(2);
    std::vector<PromoClaim> flight_claims;
    const std::array<int32_t, 1> miss14{14};
    flight_lru.observe_window(1, 1, miss14, 0, flight_claims);
    SEPPIA_TEST_EQ(flight_claims.size(), std::size_t{1});
    SEPPIA_TEST_EQ(flight_claims[0].dst_slot, 1);
    SEPPIA_TEST_EQ(flight_lru.slot_state(1), SlotState::in_flight);
    flight_lru.warm_slot(1, 15);
    SEPPIA_TEST_EQ(flight_lru.slot_state(1), SlotState::in_flight);
    SEPPIA_TEST_EQ(flight_lru.slot_to_expert(1), 14);
    SEPPIA_TEST_CHECK(flight_lru.has_promo_in_flight());
    flight_lru.warm_slot(0, 14);
    SEPPIA_TEST_EQ(flight_lru.slot_to_expert(0), 0);
    SEPPIA_TEST_EQ(flight_lru.expert_to_slot()[14], -1);
}

void test_pe128_ranking() {
    std::vector<float> scores;
    compute_pe128_scores(16, 0, 2, {}, scores);
    SEPPIA_TEST_EQ(scores.size(), std::size_t{16});
    SEPPIA_TEST_CHECK(rank_experts_pe128(scores, 4).empty());

    std::vector<int32_t> ids(256 * 2, 0);
    for (int t = 0; t < 256; ++t) {
        ids[static_cast<std::size_t>(t) * 2 + 0] = (t < 128) ? 2 : 7;
        ids[static_cast<std::size_t>(t) * 2 + 1] = (t == 255) ? 5 : 4;
    }
    compute_pe128_scores(16, 256, 2, ids, scores);
    SEPPIA_TEST_CHECK(scores[7] > scores[2]);
    const auto ranked = rank_experts_pe128(scores, 4);
    SEPPIA_TEST_EQ(ranked.size(), std::size_t{4});
    SEPPIA_TEST_EQ(ranked[0], 4);
    SEPPIA_TEST_EQ(ranked[1], 7);

    const std::array<float, 4> tied{1.0f, 2.0f, 2.0f, 0.0f};
    const auto tie_rank = rank_experts_pe128(tied, 4);
    SEPPIA_TEST_EQ(tie_rank.size(), std::size_t{3});
    SEPPIA_TEST_EQ(tie_rank[0], 1);
    SEPPIA_TEST_EQ(tie_rank[1], 2);
    SEPPIA_TEST_EQ(tie_rank[2], 0);
}

void test_crossover_and_pool_plan() {
    const std::size_t slab_2048_512 = static_cast<std::size_t>(3) * 2048u * 512u * 17u / 32u;

    CrossoverInput rtx4090_avx512{};
    rtx4090_avx512.dram_gbps = 80.0;
    rtx4090_avx512.pcie_h2d_gbps = 24.0;
    rtx4090_avx512.hbm_gbps = 1008.0;
    rtx4090_avx512.cpu_gflops = 3200.0;
    rtx4090_avx512.experts = 512;
    rtx4090_avx512.top_k = 8;
    rtx4090_avx512.hidden = 2048;
    rtx4090_avx512.expert_slab_bytes = slab_2048_512;
    const int m_4090 = compute_crossover_tokens(rtx4090_avx512);
    SEPPIA_TEST_CHECK(m_4090 >= 1500 && m_4090 <= 2048);

    CrossoverInput rtx5090_avx2 = rtx4090_avx512;
    rtx5090_avx2.pcie_h2d_gbps = 52.0;
    rtx5090_avx2.hbm_gbps = 1792.0;
    rtx5090_avx2.cpu_gflops = 1000.0;
    const int m_5090 = compute_crossover_tokens(rtx5090_avx2);
    SEPPIA_TEST_CHECK(m_5090 >= 250 && m_5090 <= 400);

    CrossoverInput slow_ddr4 = rtx4090_avx512;
    slow_ddr4.dram_gbps = 15.0;
    SEPPIA_TEST_EQ(compute_crossover_tokens(slow_ddr4), 64);

    CrossoverInput coarse_moe = rtx4090_avx512;
    coarse_moe.experts = 32;
    coarse_moe.top_k = 8;
    const int m_coarse = compute_crossover_tokens(coarse_moe);
    SEPPIA_TEST_CHECK(m_coarse >= 32 && m_coarse < 300);

    os::CpuTopology i9_14900kf{};
    i9_14900kf.logical_cpus = 32;
    i9_14900kf.physical_cores = 24;
    i9_14900kf.perf_cores = 8;
    i9_14900kf.eff_cores = 16;
    i9_14900kf.usable_physical_cores = 24;
    i9_14900kf.numa_node_count = 1;
    const ExpertPoolPlan p_14900 = plan_expert_pool(i9_14900kf, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_14900.worker_count, 15);

    os::CpuTopology cgroup_topo = i9_14900kf;
    cgroup_topo.perf_cores = 0;
    cgroup_topo.eff_cores = 0;
    cgroup_topo.cgroup_cpu_quota = 6;
    const ExpertPoolPlan p_cg = plan_expert_pool(cgroup_topo, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_cg.worker_count, 5);

    os::CpuTopology huge_topo{};
    huge_topo.logical_cpus = 256;
    huge_topo.physical_cores = 128;
    huge_topo.usable_physical_cores = 128;
    const ExpertPoolPlan p_huge = plan_expert_pool(huge_topo, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_huge.worker_count, k_max_pool_workers);

    os::CpuTopology dual_sock{};
    dual_sock.logical_cpus = 64;
    dual_sock.physical_cores = 32;
    dual_sock.usable_physical_cores = 32;
    dual_sock.numa_node_count = 2;
    os::CpuL3Group n0_g0{.numa_node = 0, .physical_cpu_ids = {0, 1, 2, 3, 4, 5, 6, 7}};
    os::CpuL3Group n0_g1{.numa_node = 0, .physical_cpu_ids = {8, 9, 10, 11, 12, 13, 14, 15}};
    os::CpuL3Group n1_g0{.numa_node = 1, .physical_cpu_ids = {16, 17, 18, 19, 20, 21, 22, 23}};
    os::CpuL3Group n1_g1{.numa_node = 1, .physical_cpu_ids = {24, 25, 26, 27, 28, 29, 30, 31}};
    dual_sock.l3_groups = {n0_g0, n0_g1, n1_g0, n1_g1};

    const ExpertPoolPlan p_no_shrink =
        plan_expert_pool(dual_sock, 1, 10ULL << 30, 64ULL << 30, true);
    SEPPIA_TEST_EQ(p_no_shrink.worker_count, 30);
    SEPPIA_TEST_CHECK(!p_no_shrink.is_numa_pinned);

    dual_sock.usable_physical_cores = 16;
    const ExpertPoolPlan p_pin =
        plan_expert_pool(dual_sock, 1, 10ULL << 30, 64ULL << 30, true);
    SEPPIA_TEST_EQ(p_pin.worker_count, 15);
    SEPPIA_TEST_CHECK(p_pin.is_numa_pinned);
    SEPPIA_TEST_EQ(p_pin.pinned_numa_node, 1);
    for (const auto& cpus : p_pin.worker_cpu_sets) {
        SEPPIA_TEST_CHECK(!cpus.empty());
        SEPPIA_TEST_CHECK(cpus[0] >= 16 && cpus[0] < 32);
    }

    const ExpertPoolPlan p_low_ram =
        plan_expert_pool(dual_sock, 1, 80ULL << 30, 64ULL << 30, true);
    SEPPIA_TEST_CHECK(!p_low_ram.is_numa_pinned);

    const ExpertPoolPlan p_disallowed =
        plan_expert_pool(dual_sock, 1, 10ULL << 30, 64ULL << 30, false);
    SEPPIA_TEST_CHECK(!p_disallowed.is_numa_pinned);

    os::CpuTopology x3d_dual_ccd{};
    x3d_dual_ccd.logical_cpus = 32;
    x3d_dual_ccd.physical_cores = 16;
    x3d_dual_ccd.usable_physical_cores = 16;
    x3d_dual_ccd.numa_node_count = 1;
    x3d_dual_ccd.l3_groups = {
        os::CpuL3Group{.numa_node = 0,
                       .physical_cpu_ids = {0, 1, 2, 3, 4, 5, 6, 7},
                       .l3_size_bytes = std::size_t{96} << 20},
        os::CpuL3Group{.numa_node = 0,
                       .physical_cpu_ids = {8, 9, 10, 11, 12, 13, 14, 15},
                       .l3_size_bytes = std::size_t{32} << 20},
    };
    const ExpertPoolPlan p_x3d = plan_expert_pool(x3d_dual_ccd, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_x3d.worker_count, 8);
    for (const auto& cpus : p_x3d.worker_cpu_sets) {
        SEPPIA_TEST_EQ(cpus.size(), std::size_t{1});
        SEPPIA_TEST_CHECK(cpus[0] >= 0 && cpus[0] < 8);
    }

    os::CpuTopology uniform_dual_ccd = x3d_dual_ccd;
    uniform_dual_ccd.l3_groups[0].l3_size_bytes = std::size_t{32} << 20;
    const ExpertPoolPlan p_uniform = plan_expert_pool(uniform_dual_ccd, -1, 0, 0, false);
    SEPPIA_TEST_EQ(p_uniform.worker_count, 15);
    int ccd0_workers = 0;
    int ccd1_workers = 0;
    for (const auto& cpus : p_uniform.worker_cpu_sets) {
        SEPPIA_TEST_EQ(cpus.size(), std::size_t{1});
        if (cpus[0] < 8) ++ccd0_workers;
        else ++ccd1_workers;
    }
    SEPPIA_TEST_CHECK(ccd0_workers >= 7 && ccd1_workers >= 7);

    const os::CpuTopology live_topo = os::probe_cpu_topology();
    SEPPIA_TEST_CHECK(live_topo.logical_cpus >= 1);
    SEPPIA_TEST_CHECK(live_topo.usable_physical_cores >= 1);
    os::trim_heap();
}

void test_mxfp4_quant_and_isa_parity() {
    const os::CpuFeatures feats = os::probe_cpu_features();
    SplitMix64 rng{0xBEEF0042ULL};

    const std::array<std::pair<int, int>, 2> shapes{{{64, 96}, {73, 160}}};
    const std::array<int, 8> nts{1, 2, 3, 4, 5, 7, 8, 16};

    for (const auto& [rows, cols] : shapes) {
        for (bool extreme : {false, true}) {
            const auto w_raw = make_mxfp4_matrix(rng, rows, cols, extreme);
            const auto w_f64 = dequant_mxfp4_f64(w_raw, rows, cols);

            for (int nt : nts) {
                std::vector<float> x_f32(static_cast<std::size_t>(nt) * cols);
                std::vector<uint16_t> x_bf16(static_cast<std::size_t>(nt) * cols);
                for (float& v : x_f32) v = bf16_to_f32(f32_to_bf16(rng.uniform(-1.5f, 1.5f)));
                for (int t = 0; t < nt; ++t) {
                    convert_row_bf16(x_f32.data() + static_cast<std::size_t>(t) * cols, cols,
                                     x_bf16.data() + static_cast<std::size_t>(t) * cols);
                }

                std::vector<double> ref_f64(static_cast<std::size_t>(nt) * rows, 0.0);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < cols; ++c) {
                            acc += w_f64[static_cast<std::size_t>(r) * cols + c] *
                                   static_cast<double>(x_f32[static_cast<std::size_t>(t) * cols + c]);
                        }
                        ref_f64[static_cast<std::size_t>(t) * rows + r] = acc;
                    }
                }

                std::vector<float> y_scalar_bf16(static_cast<std::size_t>(nt) * rows, 0.0f);
                std::vector<float> y_scalar_f32(static_cast<std::size_t>(nt) * rows, 0.0f);
                detail::mxfp4_matvec_scalar_bf16(w_raw.data(), 0, rows, cols, x_bf16.data(), nt,
                                                 y_scalar_bf16.data(), rows);
                detail::mxfp4_matvec_scalar_f32(w_raw.data(), 0, rows, cols, x_f32.data(), nt,
                                                y_scalar_f32.data(), rows);
                SEPPIA_TEST_CHECK(rel_l2_f64(y_scalar_bf16, ref_f64) < 1e-5);
                SEPPIA_TEST_CHECK(rel_l2_f64(y_scalar_f32, ref_f64) < 1e-5);

                if (feats.has_avx2 && feats.has_fma) {
                    std::vector<float> y_avx2(static_cast<std::size_t>(nt) * rows, 0.0f);
                    detail::mxfp4_matvec_avx2(w_raw.data(), 0, rows, cols, x_f32.data(), nt,
                                              y_avx2.data(), rows);
                    SEPPIA_TEST_CHECK(rel_l2_f64(y_avx2, ref_f64) < 1e-5);
                    SEPPIA_TEST_CHECK(rel_l2_f32(y_avx2, y_scalar_f32) < 1e-5);
                }
                if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl &&
                    feats.has_avx512dq && feats.has_avx512_vnni) {
                    std::vector<float> y_avx512(static_cast<std::size_t>(nt) * rows, 0.0f);
                    detail::mxfp4_matvec_avx512_f32(w_raw.data(), 0, rows, cols, x_f32.data(), nt,
                                                    y_avx512.data(), rows);
                    SEPPIA_TEST_CHECK(rel_l2_f64(y_avx512, ref_f64) < 1e-5);
                    SEPPIA_TEST_CHECK(rel_l2_f32(y_avx512, y_scalar_f32) < 1e-5);
                }
                if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl &&
                    feats.has_avx512dq && feats.has_avx512_bf16 && feats.has_avx512_vbmi) {
                    std::vector<float> y_bf16(static_cast<std::size_t>(nt) * rows, 0.0f);
                    detail::mxfp4_matvec_avx512_bf16(w_raw.data(), 0, rows, cols, x_bf16.data(), nt,
                                                     y_bf16.data(), rows);
                    SEPPIA_TEST_CHECK(rel_l2_f64(y_bf16, ref_f64) < 2e-3);
                    SEPPIA_TEST_CHECK(rel_l2_f32(y_bf16, y_scalar_bf16) < 1e-3);
                }
            }
        }
    }

    std::vector<uint8_t> nan_blk(k_mxfp4_block_bytes, 0x11u);
    nan_blk[0] = 0xFFu;
    std::vector<float> x_one(32, 1.0f);
    std::vector<uint16_t> x_one_bf16(32);
    convert_row_bf16(x_one.data(), 32, x_one_bf16.data());
    float y_nan = 0.0f;
    detail::mxfp4_matvec_scalar_bf16(nan_blk.data(), 0, 1, 32, x_one_bf16.data(), 1, &y_nan, 1);
    SEPPIA_TEST_CHECK(std::isnan(y_nan));
    y_nan = 0.0f;
    detail::mxfp4_matvec_scalar_f32(nan_blk.data(), 0, 1, 32, x_one.data(), 1, &y_nan, 1);
    SEPPIA_TEST_CHECK(std::isnan(y_nan));
    if (feats.has_avx2 && feats.has_fma) {
        y_nan = 0.0f;
        detail::mxfp4_matvec_avx2(nan_blk.data(), 0, 1, 32, x_one.data(), 1, &y_nan, 1);
        SEPPIA_TEST_CHECK(std::isnan(y_nan));
    }
    if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl && feats.has_avx512dq &&
        feats.has_avx512_vnni) {
        y_nan = 0.0f;
        detail::mxfp4_matvec_avx512_f32(nan_blk.data(), 0, 1, 32, x_one.data(), 1, &y_nan, 1);
        SEPPIA_TEST_CHECK(std::isnan(y_nan));
    }
    if (feats.has_avx512f && feats.has_avx512bw && feats.has_avx512vl && feats.has_avx512dq &&
        feats.has_avx512_bf16 && feats.has_avx512_vbmi) {
        y_nan = 0.0f;
        detail::mxfp4_matvec_avx512_bf16(nan_blk.data(), 0, 1, 32, x_one_bf16.data(), 1, &y_nan, 1);
        SEPPIA_TEST_CHECK(std::isnan(y_nan));
    }

    SEPPIA_TEST_EQ(eval_up_act_host(kernels::UpActMode::nongated_sqrelu_tanh, -3.5f, 0.0f, 0.0f,
                                    10.0f),
                   0.0f);
    SEPPIA_TEST_EQ(
        eval_up_act_host(kernels::UpActMode::nongated_sqrelu_tanh, 0.0f, 0.0f, 0.0f, 10.0f), 0.0f);
    SEPPIA_TEST_CHECK(std::isnan(eval_up_act_host(
        kernels::UpActMode::nongated_sqrelu_tanh, std::numeric_limits<float>::quiet_NaN(), 0.0f,
        0.0f, 10.0f)));
    const float pos_sq =
        eval_up_act_host(kernels::UpActMode::nongated_sqrelu_tanh, 2.0f, 0.0f, 0.0f, 10.0f);
    const float ref_sq = (10.0f * std::tanh(2.0f / 10.0f)) * (10.0f * std::tanh(2.0f / 10.0f));
    SEPPIA_TEST_CHECK(std::fabs(pos_sq - ref_sq) < 1e-6f);

    if (feats.has_avx2 && feats.has_fma) {
        struct ActParityCase {
            kernels::UpActMode mode;
            float swiglu_limit;
            float act_clamp;
        };
        const std::array<ActParityCase, 6> act_cases{{
            {kernels::UpActMode::nongated_sqrelu_tanh, 0.0f, 16.0f},
            {kernels::UpActMode::nongated_sqrelu_tanh, 0.0f, 0.0f},
            {kernels::UpActMode::gated_interleaved, 0.0f, 0.0f},
            {kernels::UpActMode::gated_interleaved_softcap, 0.0f, 0.0f},
            {kernels::UpActMode::gated_split, 7.0f, 0.0f},
            {kernels::UpActMode::gated_split_softcap, 0.0f, 0.0f},
        }};
        for (int count : {1, 7, 8, 13, 67}) {
            std::vector<float> gate(static_cast<std::size_t>(2 * count));
            std::vector<float> up(static_cast<std::size_t>(count));
            for (int i = 0; i < 2 * count; ++i) gate[static_cast<std::size_t>(i)] = rng.uniform(-25.0f, 25.0f);
            for (int i = 0; i < count; ++i) up[static_cast<std::size_t>(i)] = rng.uniform(-25.0f, 25.0f);
            if (count >= 13) {
                gate[0] = -100.0f;
                gate[1] = -0.0f;
                gate[2] = 0.0f;
                gate[3] = 0.05f;
                gate[4] = 16.0f;
                gate[5] = 100.0f;
                gate[6] = -10.0f;
                gate[7] = -2.0f;
                for (int i = 8; i < 16 && i < 2 * count; ++i) gate[static_cast<std::size_t>(i)] = -1.0f;
            }
            std::vector<float> got(static_cast<std::size_t>(count), 0.0f);
            for (const ActParityCase& ac : act_cases) {
                const bool is_interleaved =
                    (ac.mode == kernels::UpActMode::gated_interleaved ||
                     ac.mode == kernels::UpActMode::gated_interleaved_softcap);
                const float* up_ptr =
                    (ac.mode == kernels::UpActMode::gated_split ||
                     ac.mode == kernels::UpActMode::gated_split_softcap)
                        ? up.data()
                        : nullptr;
                detail::eval_up_act_row_avx2(ac.mode, gate.data(), up_ptr, count, ac.swiglu_limit,
                                             ac.act_clamp, got.data());
                for (int i = 0; i < count; ++i) {
                    const float g = is_interleaved ? gate[static_cast<std::size_t>(2 * i)]
                                                   : gate[static_cast<std::size_t>(i)];
                    const float u = is_interleaved ? gate[static_cast<std::size_t>(2 * i + 1)]
                                                   : (up_ptr != nullptr ? up_ptr[i] : 0.0f);
                    const float ref = bf16_to_f32(f32_to_bf16(
                        eval_up_act_host(ac.mode, g, u, ac.swiglu_limit, ac.act_clamp)));
                    const float abs_diff = std::fabs(got[static_cast<std::size_t>(i)] - ref);
                    const float tol = std::max(1e-5f, std::fabs(ref) * 1e-4f);
                    SEPPIA_TEST_CHECK(abs_diff <= tol);
                }
            }
        }
        std::array<float, 8> nan_in{-1.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f,
                                    -3.0f, -4.0f, -5.0f, -6.0f};
        std::array<float, 8> nan_out{};
        detail::eval_up_act_row_avx2(kernels::UpActMode::nongated_sqrelu_tanh, nan_in.data(),
                                     nullptr, 8, 0.0f, 16.0f, nan_out.data());
        SEPPIA_TEST_CHECK(std::isnan(nan_out[2]));
        SEPPIA_TEST_EQ(nan_out[0], 0.0f);
        SEPPIA_TEST_EQ(nan_out[7], 0.0f);

        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::array<float, 8> ext_g{-1e30f, -inf, inf, qnan, -200.0f, 200.0f, -10.0f, 10.0f};
        std::array<float, 8> ext_u{1e20f, 1.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        std::array<float, 8> ext_out{};
        detail::eval_up_act_row_avx2(kernels::UpActMode::gated_split, ext_g.data(), ext_u.data(), 8,
                                     0.0f, 0.0f, ext_out.data());
        SEPPIA_TEST_EQ(ext_out[0], 0.0f);
        SEPPIA_TEST_CHECK(std::isnan(ext_out[1]));
        SEPPIA_TEST_CHECK(std::isinf(ext_out[2]) && ext_out[2] > 0.0f);
        SEPPIA_TEST_CHECK(std::isnan(ext_out[3]));
        SEPPIA_TEST_EQ(ext_out[4], 0.0f);
        SEPPIA_TEST_EQ(ext_out[5], 200.0f);
    }
}

void test_expert_pool_end_to_end_and_quarter_tail() {
    for (int parts : {1, 2, 4, 7, 8, 16}) {
        int prev_end = 0;
        for (int p = 0; p < parts; ++p) {
            const auto [r0, r1] = partition_rows_quarter_tail(257, parts, p);
            SEPPIA_TEST_EQ(r0, prev_end);
            SEPPIA_TEST_CHECK(r1 >= r0);
            prev_end = r1;
        }
        SEPPIA_TEST_EQ(prev_end, 257);
        if (parts >= 8) {
            const auto head = partition_rows_quarter_tail(256, parts, 0);
            const auto tail = partition_rows_quarter_tail(256, parts, parts - 1);
            SEPPIA_TEST_CHECK((head.second - head.first) > (tail.second - tail.first));
        }
    }

    SplitMix64 rng{0xCAFEF00DULL};
    const int hidden = 128;
    const int inter = 96;
    const int experts = 6;
    const int top_k = 3;

    struct ModeCase {
        kernels::GateUpLayout layout;
        kernels::MoeAct act;
        bool softcap;
        float swiglu_limit;
        float act_clamp;
    };
    const std::array<ModeCase, 5> cases{{
        {kernels::GateUpLayout::nongated, kernels::MoeAct::squared_relu_tanh, false, 0.0f, 10.0f},
        {kernels::GateUpLayout::interleaved, kernels::MoeAct::swiglu, false, 0.0f, 0.0f},
        {kernels::GateUpLayout::interleaved, kernels::MoeAct::swiglu, true, 0.0f, 0.0f},
        {kernels::GateUpLayout::split, kernels::MoeAct::swiglu, false, 7.0f, 0.0f},
        {kernels::GateUpLayout::split, kernels::MoeAct::swiglu, true, 0.0f, 0.0f},
    }};

    ExpertPoolPlan plan{};
    plan.worker_count = 4;
    ExpertPool pool(plan, hidden, inter, 16, top_k);

    for (const ModeCase& mc : cases) {
        const int w13_r = kernels::w13_rows(mc.layout, inter);
        const auto w13_raw = make_mxfp4_matrix(rng, experts * w13_r, hidden, false);
        const auto w2_raw = make_mxfp4_matrix(rng, experts * hidden, inter, false);
        const auto w13_f64 = dequant_mxfp4_f64(w13_raw, experts * w13_r, hidden);
        const auto w2_f64 = dequant_mxfp4_f64(w2_raw, experts * hidden, inter);

        kernels::Expert ex{};
        ex.w13 = w13_raw.data();
        ex.w2 = w2_raw.data();
        ex.w13_format = kernels::ExpertFormat::mxfp4;
        ex.w2_format = kernels::ExpertFormat::mxfp4;
        ex.gate_up = mc.layout;
        ex.w13_layout = kernels::ExpertLayout::row_major;
        ex.w2_layout = kernels::ExpertLayout::row_major;

        kernels::MoeShape shape{};
        shape.hidden = hidden;
        shape.inter = inter;
        shape.experts = experts;
        shape.top_k = top_k;
        shape.softcap_act = mc.softcap;
        shape.swiglu_limit = mc.swiglu_limit;
        shape.act = mc.act;
        shape.act_clamp = mc.act_clamp;

        const std::size_t w13_stride =
            static_cast<std::size_t>(w13_r) * (hidden / 32) * k_mxfp4_block_bytes;
        const std::size_t w2_stride =
            static_cast<std::size_t>(hidden) * (inter / 32) * k_mxfp4_block_bytes;

        for (int rows : {0, 1, 4, 16}) {
            std::vector<float> x_host(static_cast<std::size_t>(rows) * hidden);
            for (float& v : x_host) v = bf16_to_f32(f32_to_bf16(rng.uniform(-0.8f, 0.8f)));
            std::vector<int32_t> ids_host(static_cast<std::size_t>(rows) * top_k, -1);
            for (int r = 0; r < rows; ++r) {
                ids_host[static_cast<std::size_t>(r) * top_k + 0] = (r % 2 == 0) ? (r % experts) : -1;
                ids_host[static_cast<std::size_t>(r) * top_k + 1] = (r + 1) % experts;
                ids_host[static_cast<std::size_t>(r) * top_k + 2] = -1;
            }
            std::vector<float> out_host(static_cast<std::size_t>(rows) * top_k * hidden, -999.0f);
            pool.run_layer(ex, shape, w13_stride, w2_stride, rows, ids_host, x_host, out_host);

            const CpuMoeIsa used_isa = pool.active_isa(rows);
            (void)used_isa;
            constexpr double max_err = 3e-3;
            const kernels::UpActMode act_mode = kernels::resolve_up_act_mode(mc.layout, shape);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < top_k; ++k) {
                    const int pid = r * top_k + k;
                    const int e = ids_host[static_cast<std::size_t>(pid)];
                    float* got_p = out_host.data() + static_cast<std::size_t>(pid) * hidden;
                    if (e < 0) {
                        SEPPIA_TEST_EQ(got_p[0], -999.0f);
                        continue;
                    }
                    std::vector<double> act_ref(static_cast<std::size_t>(inter), 0.0);
                    for (int c = 0; c < inter; ++c) {
                        const int rg =
                            (mc.layout == kernels::GateUpLayout::interleaved) ? (2 * c) : c;
                        double g = 0.0;
                        for (int h = 0; h < hidden; ++h) {
                            g += w13_f64[(static_cast<std::size_t>(e) * w13_r + rg) * hidden + h] *
                                 static_cast<double>(x_host[static_cast<std::size_t>(r) * hidden + h]);
                        }
                        double u = 0.0;
                        if (mc.layout != kernels::GateUpLayout::nongated) {
                            const int ru = (mc.layout == kernels::GateUpLayout::interleaved)
                                               ? (2 * c + 1)
                                               : (inter + c);
                            for (int h = 0; h < hidden; ++h) {
                                u += w13_f64[(static_cast<std::size_t>(e) * w13_r + ru) * hidden +
                                             h] *
                                     static_cast<double>(
                                         x_host[static_cast<std::size_t>(r) * hidden + h]);
                            }
                        }
                        act_ref[static_cast<std::size_t>(c)] = static_cast<double>(
                            eval_up_act_host(act_mode, static_cast<float>(g), static_cast<float>(u),
                                             mc.swiglu_limit, mc.act_clamp));
                    }
                    std::vector<double> out_ref(static_cast<std::size_t>(hidden), 0.0);
                    for (int h = 0; h < hidden; ++h) {
                        double acc = 0.0;
                        for (int c = 0; c < inter; ++c) {
                            acc += w2_f64[(static_cast<std::size_t>(e) * hidden + h) * inter + c] *
                                   act_ref[static_cast<std::size_t>(c)];
                        }
                        out_ref[static_cast<std::size_t>(h)] = acc;
                    }
                    const double err = rel_l2_f64(std::span<const float>(got_p, hidden), out_ref);
                    SEPPIA_TEST_CHECK(err < max_err);
                }
            }
        }
    }
}

void test_expert_pool_worker_exception_and_tsan_stress() {
    SplitMix64 rng{0x99887766ULL};
    const int hidden = 64;
    const int inter = 64;
    const int experts = 4;
    const int top_k = 2;
    const auto w13_raw = make_mxfp4_matrix(rng, experts * 2 * inter, hidden, false);
    const auto w2_raw = make_mxfp4_matrix(rng, experts * hidden, inter, false);

    kernels::Expert ex{};
    ex.w13 = w13_raw.data();
    ex.w2 = w2_raw.data();
    ex.w13_format = kernels::ExpertFormat::mxfp4;
    ex.w2_format = kernels::ExpertFormat::mxfp4;
    ex.gate_up = kernels::GateUpLayout::interleaved;
    ex.w13_layout = kernels::ExpertLayout::row_major;
    ex.w2_layout = kernels::ExpertLayout::row_major;

    kernels::MoeShape shape{};
    shape.hidden = hidden;
    shape.inter = inter;
    shape.experts = experts;
    shape.top_k = top_k;
    shape.softcap_act = false;

    const std::size_t w13_stride =
        static_cast<std::size_t>(2 * inter) * (hidden / 32) * k_mxfp4_block_bytes;
    const std::size_t w2_stride =
        static_cast<std::size_t>(hidden) * (inter / 32) * k_mxfp4_block_bytes;

    std::vector<float> x_host(static_cast<std::size_t>(2) * hidden, 0.25f);
    std::vector<float> out_host(static_cast<std::size_t>(2) * top_k * hidden, 0.0f);

    for (int cycle = 0; cycle < 20; ++cycle) {
        ExpertPoolPlan plan{};
        plan.worker_count = (cycle % 4) + 2;
        ExpertPool pool(plan, hidden, inter, 8, top_k);

        const std::array<int32_t, 4> bad_ids{0, experts + 5, 1, -1};
        bool threw = false;
        try {
            pool.run_layer(ex, shape, w13_stride, w2_stride, 2, bad_ids, x_host, out_host);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        SEPPIA_TEST_CHECK(threw);

        const std::array<int32_t, 4> ok_ids{0, 1, 2, -1};
        pool.run_layer(ex, shape, w13_stride, w2_stride, 2, ok_ids, x_host, out_host);
        SEPPIA_TEST_CHECK(std::isfinite(out_host[0]));
    }

    {
        ExpertPoolPlan plan{};
        plan.worker_count = 4;
        ExpertPool pool(plan, hidden, inter, 4, top_k);
        const std::array<int32_t, 2> ok_ids{0, 1};
        for (int it = 0; it < 200; ++it) {
            pool.run_layer(ex, shape, w13_stride, w2_stride, 1, ok_ids, x_host, out_host);
        }
        for (int wake_cycle = 0; wake_cycle < 3; ++wake_cycle) {
            std::this_thread::sleep_for(std::chrono::milliseconds(6));
            for (int it = 0; it < 16; ++it) {
                pool.run_layer(ex, shape, w13_stride, w2_stride, 1, ok_ids, x_host, out_host);
            }
            SEPPIA_TEST_CHECK(std::isfinite(out_host[0]));
        }
    }

    {
        std::vector<std::thread> probers;
        probers.reserve(16);
        std::atomic<int> ok_count{0};
        for (int t = 0; t < 16; ++t) {
            probers.emplace_back([&]() {
                const os::CpuFeatures f = os::probe_cpu_features();
                const os::CpuTopology topo = os::probe_cpu_topology();
                const HostComputeProbe p = probe_host_compute(1);
                if (topo.usable_physical_cores >= 1 && p.dram_gbps > 0.0 && p.cpu_gflops > 0.0) {
                    (void)f;
                    ok_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (std::thread& th : probers) th.join();
        SEPPIA_TEST_EQ(ok_count.load(), 16);
    }
}

void test_prefill_span_plan_and_contiguous_runs() {
    constexpr std::size_t k_tok_bytes = 36u * 1024u;

    const PrefillSpanPlan zero_p = plan_prefill_span(0, 2048, k_tok_bytes, std::size_t{512} << 20);
    SEPPIA_TEST_EQ(zero_p.span_tokens, 0);
    SEPPIA_TEST_EQ(zero_p.chunks_per_span, 0);

    const PrefillSpanPlan single = plan_prefill_span(1500, 2048, k_tok_bytes, std::size_t{512} << 20);
    SEPPIA_TEST_EQ(single.chunk_tokens, 1500);
    SEPPIA_TEST_EQ(single.span_tokens, 1500);
    SEPPIA_TEST_EQ(single.chunks_per_span, 1);
    SEPPIA_TEST_EQ(single.state_bytes, std::size_t{0});

    const PrefillSpanPlan tight = plan_prefill_span(16384, 2048, k_tok_bytes, std::size_t{64} << 20);
    SEPPIA_TEST_EQ(tight.span_tokens, 2048);
    SEPPIA_TEST_EQ(tight.chunks_per_span, 1);
    SEPPIA_TEST_EQ(tight.state_bytes, std::size_t{0});

    const PrefillSpanPlan one_pass_16k =
        plan_prefill_span(16384, 2048, k_tok_bytes, std::size_t{600} << 20);
    SEPPIA_TEST_EQ(one_pass_16k.span_tokens, 16384);
    SEPPIA_TEST_EQ(one_pass_16k.chunks_per_span, 8);
    SEPPIA_TEST_EQ(one_pass_16k.state_bytes, std::size_t{16384} * k_tok_bytes);

    const PrefillSpanPlan two_pass_16k =
        plan_prefill_span(16384, 2048, k_tok_bytes, std::size_t{360} << 20);
    SEPPIA_TEST_EQ(two_pass_16k.span_tokens, 8192);
    SEPPIA_TEST_EQ(two_pass_16k.chunks_per_span, 4);
    SEPPIA_TEST_EQ(two_pass_16k.state_bytes, std::size_t{8192} * k_tok_bytes);

    const PrefillSpanPlan tail_single_pass =
        plan_prefill_span(2500, 2048, k_tok_bytes, std::size_t{100} << 20);
    SEPPIA_TEST_EQ(tail_single_pass.span_tokens, 2500);
    SEPPIA_TEST_EQ(tail_single_pass.chunks_per_span, 2);
    SEPPIA_TEST_EQ(tail_single_pass.state_bytes, std::size_t{2500} * k_tok_bytes);

    const PrefillSpanPlan three_pass_32k =
        plan_prefill_span(32768, 2048, k_tok_bytes, std::size_t{400} << 20);
    SEPPIA_TEST_EQ((32768 + three_pass_32k.span_tokens - 1) / three_pass_32k.span_tokens, 3);
    SEPPIA_TEST_CHECK(three_pass_32k.state_bytes <= (std::size_t{400} << 20));

    const PrefillSpanPlan balanced_single_chunk =
        plan_prefill_span(4096, 2048, k_tok_bytes, std::size_t{3000} * k_tok_bytes);
    SEPPIA_TEST_EQ(balanced_single_chunk.span_tokens, 2048);
    SEPPIA_TEST_EQ(balanced_single_chunk.chunks_per_span, 1);
    SEPPIA_TEST_EQ(balanced_single_chunk.state_bytes, std::size_t{0});

    std::vector<ContiguousRun> runs;
    for_each_contiguous_run({}, [&](const ContiguousRun& r) { runs.push_back(r); });
    SEPPIA_TEST_CHECK(runs.empty());

    const std::array<int32_t, 1> one_id{7};
    for_each_contiguous_run(one_id, [&](const ContiguousRun& r) { runs.push_back(r); });
    SEPPIA_TEST_EQ(runs.size(), std::size_t{1});
    SEPPIA_TEST_EQ(runs[0].dst_offset, std::size_t{0});
    SEPPIA_TEST_EQ(runs[0].src_offset, std::size_t{7});
    SEPPIA_TEST_EQ(runs[0].count, std::size_t{1});

    runs.clear();
    const std::array<int32_t, 9> mixed{2, 3, 4, 9, 12, 13, 20, 21, 22};
    for_each_contiguous_run(mixed, [&](const ContiguousRun& r) { runs.push_back(r); });
    SEPPIA_TEST_EQ(runs.size(), std::size_t{4});
    SEPPIA_TEST_EQ(runs[0].dst_offset, std::size_t{0});
    SEPPIA_TEST_EQ(runs[0].src_offset, std::size_t{2});
    SEPPIA_TEST_EQ(runs[0].count, std::size_t{3});
    SEPPIA_TEST_EQ(runs[1].dst_offset, std::size_t{3});
    SEPPIA_TEST_EQ(runs[1].src_offset, std::size_t{9});
    SEPPIA_TEST_EQ(runs[1].count, std::size_t{1});
    SEPPIA_TEST_EQ(runs[2].dst_offset, std::size_t{4});
    SEPPIA_TEST_EQ(runs[2].src_offset, std::size_t{12});
    SEPPIA_TEST_EQ(runs[2].count, std::size_t{2});
    SEPPIA_TEST_EQ(runs[3].dst_offset, std::size_t{6});
    SEPPIA_TEST_EQ(runs[3].src_offset, std::size_t{20});
    SEPPIA_TEST_EQ(runs[3].count, std::size_t{3});

    const PrefillSpanPlan borrow_32k_large_spill =
        plan_prefill_span_with_vmm_borrow(PrefillBorrowInput{
            .prompt_tokens = 32768,
            .chunk_tokens = 4096,
            .per_token_state_bytes = k_tok_bytes,
            .free_span_bytes = 0,
            .net_borrowable_vmm_bytes = std::size_t{8} << 30,
            .off_gpu_pass_bytes = std::size_t{30} << 30,
            .layer_count = 28,
        });
    SEPPIA_TEST_EQ(borrow_32k_large_spill.span_tokens, 32768);
    SEPPIA_TEST_EQ(borrow_32k_large_spill.chunks_per_span, 8);
    SEPPIA_TEST_EQ(borrow_32k_large_spill.state_bytes, std::size_t{32768} * k_tok_bytes);

    const PrefillSpanPlan borrow_64k_large_spill =
        plan_prefill_span_with_vmm_borrow(PrefillBorrowInput{
            .prompt_tokens = 65536,
            .chunk_tokens = 4096,
            .per_token_state_bytes = k_tok_bytes,
            .free_span_bytes = 0,
            .net_borrowable_vmm_bytes = std::size_t{8} << 30,
            .off_gpu_pass_bytes = std::size_t{30} << 30,
            .layer_count = 28,
        });
    SEPPIA_TEST_EQ(borrow_64k_large_spill.span_tokens, 65536);
    SEPPIA_TEST_EQ(borrow_64k_large_spill.chunks_per_span, 16);

    const PrefillSpanPlan borrow_tiny_spill =
        plan_prefill_span_with_vmm_borrow(PrefillBorrowInput{
            .prompt_tokens = 32768,
            .chunk_tokens = 4096,
            .per_token_state_bytes = k_tok_bytes,
            .free_span_bytes = 0,
            .net_borrowable_vmm_bytes = std::size_t{8} << 30,
            .off_gpu_pass_bytes = std::size_t{384} << 20,
            .layer_count = 28,
        });
    SEPPIA_TEST_CHECK(borrow_tiny_spill.span_tokens < 32768);
    SEPPIA_TEST_CHECK(borrow_tiny_spill.chunks_per_span >= 2);

    const PrefillSpanPlan borrow_capped =
        plan_prefill_span_with_vmm_borrow(PrefillBorrowInput{
            .prompt_tokens = 65536,
            .chunk_tokens = 4096,
            .per_token_state_bytes = k_tok_bytes,
            .free_span_bytes = std::size_t{256} << 20,
            .net_borrowable_vmm_bytes = std::size_t{1024} << 20,
            .off_gpu_pass_bytes = std::size_t{30} << 30,
            .layer_count = 28,
        });
    SEPPIA_TEST_CHECK(borrow_capped.state_bytes <= (std::size_t{1280} << 20));
    SEPPIA_TEST_EQ((65536 + borrow_capped.span_tokens - 1) / borrow_capped.span_tokens, 2);

    const PrefillSpanPlan borrow_no_vmm =
        plan_prefill_span_with_vmm_borrow(PrefillBorrowInput{
            .prompt_tokens = 16384,
            .chunk_tokens = 2048,
            .per_token_state_bytes = k_tok_bytes,
            .free_span_bytes = std::size_t{360} << 20,
            .net_borrowable_vmm_bytes = 0,
            .off_gpu_pass_bytes = std::size_t{30} << 30,
            .layer_count = 28,
        });
    SEPPIA_TEST_EQ(borrow_no_vmm.span_tokens, 8192);
    SEPPIA_TEST_EQ(borrow_no_vmm.chunks_per_span, 4);
}

void test_spilled_prefill_pcie_ladder_and_span_borrow_table() {
    SpillStats st{};
    SEPPIA_TEST_EQ(st.off_gpu_expert_bytes, std::size_t{0});
    SEPPIA_TEST_EQ(compute_spilled_prefill_split_tokens(0, 25.0), 0);

    constexpr std::size_t k_gib = std::size_t{1} << 30;
    const int s_2g = compute_spilled_prefill_split_tokens(2u * k_gib, 25.0);
    const int s_6g = compute_spilled_prefill_split_tokens(6u * k_gib, 25.0);
    const int s_14g = compute_spilled_prefill_split_tokens(14u * k_gib, 25.0);
    const int s_26g = compute_spilled_prefill_split_tokens(26u * k_gib, 25.0);
    const int s_36g_gen3 = compute_spilled_prefill_split_tokens(36u * k_gib, 12.0);
    SEPPIA_TEST_EQ(s_2g, 4096);
    SEPPIA_TEST_CHECK(s_6g >= s_2g && s_14g >= s_6g && s_26g >= s_14g && s_36g_gen3 >= s_26g);
    SEPPIA_TEST_CHECK(s_26g >= 32768);
    SEPPIA_TEST_EQ(s_36g_gen3, 65536);

    const int fast_pcie = compute_spilled_prefill_split_tokens(20u * k_gib, 50.0);
    const int slow_pcie = compute_spilled_prefill_split_tokens(20u * k_gib, 12.0);
    SEPPIA_TEST_CHECK(slow_pcie >= fast_pcie);

    for (double bad_bw : {0.0, -5.0, std::numeric_limits<double>::quiet_NaN(),
                          std::numeric_limits<double>::infinity()}) {
        const int fallback = compute_spilled_prefill_split_tokens(16u * k_gib, bad_bw);
        SEPPIA_TEST_CHECK(fallback >= 4096 && fallback <= 65536);
    }

    struct BudgetRow {
        std::size_t vram_gib;
        std::size_t mapped_gib;
        std::size_t lendable_gib;
        std::size_t off_gpu_gib;
        std::size_t expected_divisor;
    };
    constexpr std::array<BudgetRow, 6> k_rows = {{
        {8u, 4u, 3u, 40u, 4u},
        {16u, 10u, 8u, 34u, 4u},
        {24u, 16u, 12u, 28u, 4u},
        {24u, 16u, 12u, 16u, 8u},
        {32u, 24u, 20u, 20u, 8u},
        {32u, 24u, 20u, 28u, 4u},
    }};
    for (const BudgetRow& r : k_rows) {
        const std::size_t cap = prefill_span_borrow_cap_bytes(
            r.lendable_gib * k_gib, r.mapped_gib * k_gib, r.off_gpu_gib * k_gib);
        SEPPIA_TEST_EQ(cap, (r.lendable_gib * k_gib) / r.expected_divisor);
        SEPPIA_TEST_CHECK(cap <= r.lendable_gib * k_gib);
    }
    SEPPIA_TEST_EQ(prefill_span_borrow_cap_bytes(0, 16u * k_gib, 28u * k_gib), std::size_t{0});
    SEPPIA_TEST_EQ(prefill_span_borrow_cap_bytes(1u, 16u * k_gib, 28u * k_gib), std::size_t{0});
    SEPPIA_TEST_EQ(prefill_span_borrow_cap_bytes(8u, 100u, 100u), std::size_t{1});
    SEPPIA_TEST_EQ(prefill_span_borrow_cap_bytes(8u, 100u, 101u), std::size_t{2});
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    const std::size_t cap_max_off = prefill_span_borrow_cap_bytes(max_sz, 16u * k_gib, max_sz);
    SEPPIA_TEST_EQ(cap_max_off, max_sz / 4u);
    SEPPIA_TEST_CHECK(cap_max_off <= max_sz);
    const std::size_t cap_max_eq = prefill_span_borrow_cap_bytes(max_sz, max_sz, max_sz);
    SEPPIA_TEST_EQ(cap_max_eq, max_sz / 8u);
    SEPPIA_TEST_CHECK(cap_max_eq <= max_sz);
}

void test_crossover_pcie_noise_and_outlier_matrix() {
    const std::size_t slab = static_cast<std::size_t>(3) * 2048u * 512u * 17u / 32u;

    for (double pcie_gbps : {8.0, 12.0, 20.0, 24.0, 32.0, 52.0, 64.0}) {
        for (double dram_gbps : {60.0, 100.0, 200.0, 400.0}) {
            for (double hit_rate : {0.0, 0.25, 0.5, 0.75, 1.0}) {
                for (int experts : {32, 128, 256, 512}) {
                    for (double cpu_gflops : {600.0, 1600.0, 3200.0}) {
                        CrossoverInput in{};
                        in.dram_gbps = dram_gbps;
                        in.pcie_h2d_gbps = pcie_gbps;
                        in.hbm_gbps = 1008.0;
                        in.cpu_gflops = cpu_gflops;
                        in.hit_rate = hit_rate;
                        in.experts = experts;
                        in.top_k = 8;
                        in.hidden = 2048;
                        in.expert_slab_bytes = slab;
                        const int m = compute_crossover_tokens(in);
                        SEPPIA_TEST_CHECK(m >= 32 && m <= 2048);
                        if (dram_gbps >= 0.85 * pcie_gbps && experts >= 128 &&
                            cpu_gflops >= 1600.0 && pcie_gbps <= 32.0) {
                            SEPPIA_TEST_CHECK(m > 64);
                        }
                    }
                }
            }
        }
    }

    CrossoverInput base{};
    base.dram_gbps = 120.0;
    base.pcie_h2d_gbps = 24.0;
    base.hbm_gbps = 1008.0;
    base.cpu_gflops = 2400.0;
    base.hit_rate = 0.4;
    base.experts = 256;
    base.top_k = 8;
    base.hidden = 2048;
    base.expert_slab_bytes = slab;

    const int m_slow_pcie = compute_crossover_tokens(base);
    CrossoverInput fast_pcie = base;
    fast_pcie.pcie_h2d_gbps = 48.0;
    const int m_fast_pcie = compute_crossover_tokens(fast_pcie);
    SEPPIA_TEST_CHECK(m_slow_pcie >= m_fast_pcie);
    SEPPIA_TEST_CHECK(m_fast_pcie > 64);

    for (const double bad_val : {0.0, -10.0, std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
        CrossoverInput bad_pcie = base;
        bad_pcie.pcie_h2d_gbps = bad_val;
        const int mp = compute_crossover_tokens(bad_pcie);
        SEPPIA_TEST_CHECK(mp >= 32 && mp <= 2048);

        CrossoverInput bad_cpu = base;
        bad_cpu.cpu_gflops = bad_val;
        const int mc = compute_crossover_tokens(bad_cpu);
        SEPPIA_TEST_CHECK(mc >= 32 && mc <= 2048);

        CrossoverInput bad_dram = base;
        bad_dram.dram_gbps = bad_val;
        const int md = compute_crossover_tokens(bad_dram);
        SEPPIA_TEST_CHECK(md >= 32 && md <= 2048);
    }
}

void test_spill_decode_verify_wave_chunking() {
    using seppia::models::k_spill_max_decode_rows;
    using seppia::models::spill_decode_wave_rows;

    SEPPIA_TEST_EQ(k_spill_max_decode_rows, 32);
    SEPPIA_TEST_EQ(spill_decode_wave_rows(0, 0), 0);

    for (const int total : {1, 16, 32, 33, 48, 64, 80, 96, 112, 128}) {
        int covered = 0;
        int waves = 0;
        for (int off = 0; off < total; off += k_spill_max_decode_rows) {
            const int w = spill_decode_wave_rows(total, off);
            SEPPIA_TEST_CHECK(w > 0 && w <= k_spill_max_decode_rows);
            covered += w;
            ++waves;
        }
        SEPPIA_TEST_EQ(covered, total);
        SEPPIA_TEST_EQ(waves, (total + k_spill_max_decode_rows - 1) / k_spill_max_decode_rows);
        SEPPIA_TEST_EQ(spill_decode_wave_rows(total, total), 0);
        SEPPIA_TEST_EQ(spill_decode_wave_rows(total, -1), 0);
    }
}

// Reading ahead never changes a result: right, wrong, late, doubled and invalid guesses, groups of any size, with prompts' batches and
// stops in between; after stop_reading_ahead nobody touches the experts.
void test_read_ahead_changes_nothing() {
    constexpr int hidden = 640, inter = 320, experts = 40, top_k = 6;
    const std::size_t w13_bytes = 2u * inter * (hidden / 32 * 17), w2_bytes = static_cast<std::size_t>(hidden) * (inter / 32 * 17);
    const os::CpuFeatures cpu = os::probe_cpu_features();
    std::mt19937 rng(11);
    std::vector<uint8_t> w13(w13_bytes * experts), w2(w2_bytes * experts);
    for (auto* v : {&w13, &w2}) {
        for (std::size_t i = 0; i < v->size(); ++i) (*v)[i] = static_cast<uint8_t>(i % 17 == 0 ? 120 + rng() % 6 : rng());
    }
    kernels::MoeShape sh{};
    sh.hidden = hidden, sh.inter = inter, sh.experts = experts, sh.top_k = top_k, sh.act = kernels::MoeAct::swiglu, sh.swiglu_limit = 10.0f;
    const std::vector<std::vector<int>> groups = {{}, {0, 0, 1, 1, 2, 2, 3, 3}, {0, 1, 2, 3, 4, 4, 5, 4}, {0, 0, 0, 0, 1, 2, 2, 2}};
    for (const std::vector<int>& group : groups) {
        ExpertPoolPlan plan = plan_split_expert_pool(std::vector<std::vector<int>>(2, std::vector<int>(4, 0)), std::vector<double>{0.4, 1.0}, 1);
        plan.worker_cpu_sets.clear();
        plan.worker_group = group;
        ExpertPool pool(plan, hidden, inter, 8, top_k, cpu.has_avx2 && cpu.has_fma ? CpuMoeIsa::avx2 : CpuMoeIsa::scalar);
        SEPPIA_TEST_CHECK(pool.can_read_ahead());
        std::vector<float> x(8 * hidden), plain(8 * top_k * hidden), ahead(plain.size());
        std::normal_distribution<float> nd;
        for (int round = 0; round < 150; ++round) {
            auto copy13 = std::make_unique<std::vector<uint8_t>>(w13);
            auto copy2 = std::make_unique<std::vector<uint8_t>>(w2);
            kernels::Expert ex{};
            ex.w13 = copy13->data(), ex.w2 = copy2->data();
            ex.w13_format = ex.w2_format = kernels::ExpertFormat::mxfp4;
            ex.gate_up = kernels::GateUpLayout::split;
            const int rows = 1 + static_cast<int>(rng() % 5);
            std::vector<int32_t> ids(static_cast<std::size_t>(rows * top_k)), guess(20);
            for (auto& e : ids) e = rng() % 3 == 0 ? -1 : static_cast<int32_t>(rng() % experts);
            for (std::size_t i = 0; i < guess.size(); ++i) guess[i] = rng() % 2 != 0 ? ids[i % ids.size()] : static_cast<int32_t>(rng() % 60) - 10;
            for (float& v : x) v = nd(rng);
            const auto run = [&](std::vector<float>& out) {
                std::ranges::fill(out, 0.0f);
                pool.run_layer(ex, sh, w13_bytes, w2_bytes, rows, ids, x, out);
            };
            run(plain);
            for (int k = static_cast<int>(rng() % 7); k > 0; --k) pool.read_ahead(ex, sh, w13_bytes, w2_bytes, guess);
            if (round % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 200));
            run(ahead);
            SEPPIA_TEST_CHECK(std::memcmp(plain.data(), ahead.data(), plain.size() * sizeof(float)) == 0);
            pool.read_ahead(ex, sh, w13_bytes, w2_bytes, guess);
            if (round % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
            pool.stop_reading_ahead();
        }
    }
    ExpertPoolPlan bad = plan_split_expert_pool(std::vector<std::vector<int>>(2, std::vector<int>(4, 0)), std::vector<double>{0.5, 1.0}, 0);
    bad.worker_group = {0, 0, 0, 0, 0, 0, 0, 0};  // one group over two parts
    SEPPIA_TEST_THROWS(ExpertPool(bad, hidden, inter), std::runtime_error);
}

}  // namespace

void s16_rows(const uint8_t* w, int r0, int r1, int cols, const float* x, float* y) {
    std::vector<std::byte> in(detail::s16_input_bytes(cols));
    detail::round_input_s16_avx2(x, cols, in.data());
    const void* const from = in.data();
    detail::mxfp4_rows_s16_avx2(w, r0, r1, cols, &from, 1, &y);
}

// MXFP4 rows times inputs in 16 bit: both loops equal, near the exact product, the same bits alone, in a batch and at other cuts;
// NaN and infinity stay visible, tiny blocks count as zero, one large value costs only its own block.
void test_mxfp4_s16_rows() {
    const os::CpuFeatures cpu = os::probe_cpu_features();
    const bool avx2 = cpu.has_avx2 && cpu.has_fma;
    SplitMix64 rng;
    constexpr int rows = 37, nt = 35;
    for (const int cols : {32, 96, 288, 640, 2304, 5120}) {
        const auto w = make_mxfp4_matrix(rng, rows, cols, false);
        const auto exact = dequant_mxfp4_f64(w, rows, cols);
        std::vector<float> x(static_cast<std::size_t>(nt) * cols);
        for (float& v : x) v = rng.uniform(-3.0f, 3.0f) * (rng.next() % 400 == 0 ? 300.0f : 1.0f);
        if (cols > 32) std::fill_n(x.begin() + cols, 32, 0.0f);
        if (cols > 32) std::fill_n(x.begin() + 2 * cols, 32, 1e-36f);
        const std::size_t bytes = (detail::s16_input_bytes(cols) + 63u) & ~std::size_t{63};
        std::vector<std::byte> plain(bytes * nt), fast(bytes * nt);
        std::array<const void*, nt> from{};
        std::vector<float> y(static_cast<std::size_t>(nt) * rows), yp = y;
        std::array<float*, nt> to{}, top{};
        for (std::size_t t = 0; t < nt; ++t) {
            detail::round_input_s16_plain(&x[t * cols], cols, &plain[t * bytes]);
            if (avx2) detail::round_input_s16_avx2(&x[t * cols], cols, &fast[t * bytes]);
            from[t] = &plain[t * bytes], to[t] = &y[t * rows], top[t] = &yp[t * rows];
        }
        SEPPIA_TEST_CHECK(!avx2 || plain == fast);
        detail::mxfp4_rows_s16_plain(w.data(), 0, rows, cols, from.data(), nt, top.data());
        std::vector<double> ref;
        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < rows; ++r) {
                double sum = 0.0;
                for (int c = 0; c < cols; ++c) sum += exact[static_cast<std::size_t>(r) * cols + c] * static_cast<double>(x[static_cast<std::size_t>(t) * cols + c]);
                ref.push_back(sum);
            }
        }
        std::fprintf(stderr, "s16 rows, %d columns: relative error %.1e\n", cols, rel_l2_f64(yp, ref));
        SEPPIA_TEST_CHECK(rel_l2_f64(yp, ref) < 2e-4);  // the inputs come in bf16, whose own rounding is 2e-3
        if (!avx2) continue;
        detail::mxfp4_rows_s16_avx2(w.data(), 0, rows, cols, from.data(), nt, to.data());
        SEPPIA_TEST_CHECK(std::memcmp(y.data(), yp.data(), y.size() * sizeof(float)) == 0);
        for (std::size_t t = 0; t < nt; ++t) {
            for (int r0 = 0; r0 < rows; r0 += 7) {
                std::array<float, 7> one{};
                float* const at = one.data();
                const int n = std::min(7, rows - r0);
                detail::mxfp4_rows_s16_avx2(w.data(), r0, r0 + n, cols, &from[t], 1, &at);
                SEPPIA_TEST_CHECK(std::memcmp(at, to[t] + r0, static_cast<std::size_t>(n) * sizeof(float)) == 0);
            }
        }
        for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            x[5] = bad;
            detail::round_input_s16_plain(x.data(), cols, plain.data());
            detail::round_input_s16_avx2(x.data(), cols, fast.data());
            detail::mxfp4_rows_s16_avx2(w.data(), 0, rows, cols, from.data(), 1, to.data());
            detail::mxfp4_rows_s16_plain(w.data(), 0, rows, cols, from.data(), 1, top.data());
            for (int r = 0; r < rows; ++r) SEPPIA_TEST_CHECK(std::isnan(y[static_cast<std::size_t>(r)]) && std::isnan(yp[static_cast<std::size_t>(r)]));
        }
    }
    if (!avx2) return;
    std::vector<uint8_t> block(17, 0x11u);
    block[0] = 0xFFu;  // the exponent for NaN
    const std::vector<float> ones(32, 1.0f);
    float y = 0.0f;
    s16_rows(block.data(), 0, 1, 32, ones.data(), &y);
    SEPPIA_TEST_CHECK(std::isnan(y));
}

// Experts divided over CPU nodes: every number has the same bits as one whole expert computed for one token,
// whatever the split, the number of threads and the batch.
void test_expert_pool_parts_same_bits() {
    std::mt19937 rng(11);
    for (const auto& [hidden, inter] : {std::pair{160, 96}, std::pair{640, 288}, std::pair{64, 32}}) {
        constexpr int experts = 24, top_k = 6, max_rows = 32;
        const std::size_t half = static_cast<std::size_t>(inter) * static_cast<std::size_t>(hidden / 32 * 17);
        const std::size_t w2_bytes = static_cast<std::size_t>(hidden) * static_cast<std::size_t>(inter / 32 * 17);
        std::vector<uint8_t> w13(2 * half * experts), w2(w2_bytes * experts);
        for (auto* v : {&w13, &w2}) {
            for (std::size_t i = 0; i < v->size(); ++i) {
                (*v)[i] = static_cast<uint8_t>(i % 17 == 0 ? 120 + rng() % 6 : rng());
            }
        }
        kernels::Expert ex{};
        ex.w13 = w13.data();
        ex.w2 = w2.data();
        ex.w13_format = ex.w2_format = kernels::ExpertFormat::mxfp4;
        ex.gate_up = kernels::GateUpLayout::split;
        kernels::MoeShape sh{};
        sh.hidden = hidden;
        sh.inter = inter;
        sh.experts = experts;
        sh.top_k = top_k;
        sh.act = kernels::MoeAct::swiglu;
        sh.swiglu_limit = 10.0f;
        sh.softcap_act = hidden == 640;
        const kernels::UpActMode mode = kernels::resolve_up_act_mode(ex.gate_up, sh);
        const auto run = [&](const ExpertPoolPlan& plan, std::optional<CpuMoeIsa> isa, int rows,
                             std::span<const int32_t> ids, std::span<const float> x) {
            ExpertPool pool(plan, hidden, inter, max_rows, top_k, isa);
            std::vector<float> out(static_cast<std::size_t>(rows * top_k * hidden), -7.0f);
            for (int rep = 0; rep < 3; ++rep) pool.run_layer(ex, sh, 2 * half, w2_bytes, rows, ids, x, out);
            return out;
        };
        const auto direct = [&](bool avx2, int rows, std::span<const int32_t> ids, std::span<const float> x) {
            std::vector<float> out(static_cast<std::size_t>(rows * top_k * hidden), -7.0f);
            std::vector<float> g(static_cast<std::size_t>(inter)), u(g), a(g);
            std::vector<uint16_t> xb(static_cast<std::size_t>(hidden)), ab(static_cast<std::size_t>(inter));
            for (int p = 0; p < rows * top_k; ++p) {
                const int32_t e = ids[static_cast<std::size_t>(p)];
                if (e < 0) continue;
                const uint8_t* w = w13.data() + 2 * half * static_cast<std::size_t>(e);
                const uint8_t* d = w2.data() + w2_bytes * static_cast<std::size_t>(e);
                const float* in = x.data() + static_cast<std::ptrdiff_t>(p / top_k) * hidden;
                float* dst = out.data() + static_cast<std::ptrdiff_t>(p) * hidden;
                if (avx2) {
                    s16_rows(w, 0, inter, hidden, in, g.data());
                    s16_rows(w, inter, 2 * inter, hidden, in, u.data());
                    detail::eval_up_act_row_avx2(mode, g.data(), u.data(), inter,
                                                 sh.swiglu_limit, 0.0f, a.data());
                    s16_rows(d, 0, hidden, inter, a.data(), dst);
                } else {
                    convert_row_bf16(in, hidden, xb.data());
                    detail::mxfp4_matvec_scalar_bf16(w, 0, inter, hidden, xb.data(), 1, g.data(), inter);
                    detail::mxfp4_matvec_scalar_bf16(w, inter, 2 * inter, hidden, xb.data(), 1, u.data(), inter);
                    for (int c = 0; c < inter; ++c) {
                        const auto uc = static_cast<std::size_t>(c);
                        a[uc] = eval_up_act_host(mode, g[uc], u[uc], sh.swiglu_limit, 0.0f);
                    }
                    convert_row_bf16(a.data(), inter, ab.data());
                    detail::mxfp4_matvec_scalar_bf16(d, 0, hidden, inter, ab.data(), 1, dst, hidden);
                }
            }
            return out;
        };
        const os::CpuFeatures cpu = os::probe_cpu_features();
        for (const double first : {0.5, 0.3, 0.02, 1.0}) {  // 0.02: a node without rows of the smaller matrices
            const std::vector<std::vector<int>> cpus(2, std::vector<int>(4, 0));
            const std::vector<double> end{first, 1.0};
            ExpertPoolPlan two = plan_split_expert_pool(cpus, end, 1);
            SEPPIA_TEST_EQ(two.worker_count, 7);
            SEPPIA_TEST_EQ(two.worker_part.back(), 1);
            two.worker_cpu_sets.clear();  // the test machine may have one core
            for (const CpuMoeIsa isa : {CpuMoeIsa::avx2, CpuMoeIsa::scalar}) {
                if (isa == CpuMoeIsa::avx2 && !(cpu.has_avx2 && cpu.has_fma)) continue;
                for (const int rows : {1, 2, 9, 32}) {
                    std::vector<int32_t> ids(static_cast<std::size_t>(rows * top_k));
                    for (auto& e : ids) e = rng() % 3 == 0 ? -1 : static_cast<int32_t>(rng() % experts);
                    std::normal_distribution<float> nd;
                    std::vector<float> x(static_cast<std::size_t>(rows * hidden));
                    for (auto& v : x) v = nd(rng);
                    const auto a = direct(isa == CpuMoeIsa::avx2, rows, ids, x), b = run(two, isa, rows, ids, x);
                    std::size_t diff = 0, at = 0;
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]) && diff++ == 0) at = i;
                    }
                    if (diff != 0) {
                        std::fprintf(stderr, "hidden %d inter %d first %.2f isa %d rows %d: %zu of %zu differ, at %zu: %g and %g\n", hidden,
                                    inter, first, static_cast<int>(isa), rows, diff, a.size(), at, a[at], b[at]);
                    }
                    SEPPIA_TEST_EQ(diff, std::size_t{0});
                }
            }
        }
    }
    // run_batch: the same bits as run_layer for every pair, whatever the split.
    {
        constexpr int hidden = 640, inter = 288, experts = 24, rows = 300;
        const std::size_t half = static_cast<std::size_t>(inter) * (hidden / 32 * 17), w2_bytes = static_cast<std::size_t>(hidden) * (inter / 32 * 17);
        std::vector<uint8_t> w13(2 * half * experts), w2(w2_bytes * experts);
        for (auto* v : {&w13, &w2}) {
            for (std::size_t i = 0; i < v->size(); ++i) (*v)[i] = static_cast<uint8_t>(i % 17 == 0 ? 120 + rng() % 6 : rng());
        }
        ExpertBatch b{};
        b.host_expert.w13 = w13.data();
        b.host_expert.w2 = w2.data();
        b.host_expert.w13_format = b.host_expert.w2_format = kernels::ExpertFormat::mxfp4;
        b.host_expert.gate_up = kernels::GateUpLayout::split;
        b.shape.hidden = hidden;
        b.shape.inter = inter;
        b.shape.experts = experts;
        b.shape.top_k = 1;
        b.shape.act = kernels::MoeAct::swiglu;
        b.shape.swiglu_limit = 10.0f;
        b.w13_stride_bytes = 2 * half;
        b.w2_stride_bytes = w2_bytes;
        b.rows = rows;
        std::normal_distribution<float> nd;
        std::vector<uint16_t> xb(static_cast<std::size_t>(rows) * hidden);
        std::vector<float> xf(xb.size());
        for (std::size_t i = 0; i < xb.size(); ++i) {
            xb[i] = f32_to_bf16(nd(rng));
            xf[i] = bf16_to_f32(xb[i]);
        }
        b.x_bf16 = xb.data();
        std::vector<int32_t> list, begin{0}, row;
        for (const int count : {300, 131, 33, 32, 5, 4, 3, 2, 1, 0}) {
            list.push_back(static_cast<int32_t>(list.size() * 2 + 1));
            for (int i = 0; i < count; ++i) row.push_back(count == rows ? i : static_cast<int32_t>(rng() % rows));
            begin.push_back(static_cast<int32_t>(row.size()));
        }
        b.experts = list;
        b.pair_begin = begin;
        b.pair_row = row;
        const os::CpuFeatures cpu = os::probe_cpu_features();
        for (const CpuMoeIsa isa : {CpuMoeIsa::avx2, CpuMoeIsa::scalar}) {
            if (isa == CpuMoeIsa::avx2 && !(cpu.has_avx2 && cpu.has_fma)) continue;
            for (const double first : {0.5, 0.3, 1.0}) {
                ExpertPoolPlan plan = plan_split_expert_pool(std::vector<std::vector<int>>(2, std::vector<int>(4, 0)), std::vector<double>{first, 1.0}, 0);
                plan.worker_cpu_sets.clear();
                ExpertPool pool(plan, hidden, inter, 1, 1, isa);
                std::vector<float> out(row.size() * hidden, -7.0f), one(hidden);
                b.out = out.data();
                pool.run_batch(b);
                pool.run_batch(b);
                if (isa != CpuMoeIsa::avx2) continue;  // scalar run_layer goes over bf16
                for (std::size_t i = 0; i < list.size(); ++i) {
                    for (int p = begin[i]; p < begin[i + 1]; ++p) {
                        const auto at = static_cast<std::size_t>(p), r = static_cast<std::size_t>(row[at]);
                        pool.run_layer(b.host_expert, b.shape, 2 * half, w2_bytes, 1, std::span(&list[i], 1), std::span(xf).subspan(r * hidden, hidden), one);
                        SEPPIA_TEST_CHECK(std::memcmp(one.data(), out.data() + at * hidden, sizeof(float) * hidden) == 0);
                    }
                }
            }
        }
        ExpertPoolPlan plain{};
        plain.worker_count = 3;
        ExpertPool pool(plain, hidden, inter, 1, 1);
        std::vector<float> out(row.size() * hidden, -7.0f);
        b.out = out.data();
        pool.run_batch(b);
        SEPPIA_TEST_CHECK(std::ranges::none_of(out, [](float v) { return v == -7.0f; }));
        const std::atomic<bool> stop{true};
        b.cancel = &stop;
        pool.run_batch(b);
        b.cancel = nullptr;
        row[7] = rows;
        SEPPIA_TEST_THROWS(pool.run_batch(b), std::runtime_error);
    }
    SEPPIA_TEST_THROWS((void)plan_split_expert_pool(std::vector<std::vector<int>>{{0}}, std::vector<double>{1.0}, 0),
                       std::runtime_error);
}

// Rows of GGUF formats: random blocks with harmless scales.
std::vector<uint8_t> random_quant_rows(SplitMix64& rng, kernels::ExpertFormat f, int rows, int cols) {
    const detail::QuantRowSpec spec = detail::quant_row_spec(f);
    std::vector<uint8_t> out(static_cast<std::size_t>(rows) * spec.row_bytes(cols));
    for (uint8_t& b : out) b = static_cast<uint8_t>(rng.next());
    for (std::size_t at = 0; at < out.size(); at += spec.block_bytes) {
        const int halves = f == kernels::ExpertFormat::q8_0 ? 1 : 2;
        for (int i = 0; i < halves; ++i) {
            const uint16_t h = f32_to_f16(rng.uniform(-0.02f, 0.02f));
            std::memcpy(out.data() + at + 2 * i, &h, 2);
        }
        if (f != kernels::ExpertFormat::q8_0) continue;
        for (std::size_t i = 2; i < 34; ++i) out[at + i] = out[at + i] == 0x80 ? 0x81 : out[at + i];
    }
    return out;
}

// One row as numbers, written from the format's description and not from the code under test.
std::vector<double> decode_quant_row(kernels::ExpertFormat f, const uint8_t* w, int cols) {
    const auto half = [](const uint8_t* p) {
        uint16_t h;
        std::memcpy(&h, p, 2);
        return static_cast<double>(f16_to_f32(h));
    };
    std::vector<double> out;
    const detail::QuantRowSpec spec = detail::quant_row_spec(f);
    for (int b = 0; b < cols / spec.block_cols; ++b, w += spec.block_bytes) {
        for (int i = 0; i < spec.block_cols; ++i) {
            if (f == kernels::ExpertFormat::q8_0) {
                out.push_back(half(w) * static_cast<int8_t>(w[2 + i]));
            } else if (f == kernels::ExpertFormat::q5_1) {
                uint32_t fifth;
                std::memcpy(&fifth, w + 4, 4);
                const int low = i < 16 ? w[8 + i] % 16 : w[8 + i - 16] / 16;
                out.push_back(half(w) * (low + 16 * static_cast<int>(fifth >> i & 1u)) + half(w + 2));
            } else {
                const bool five = f == kernels::ExpertFormat::q5_k;
                const int part = i / 32, pair = i / 64;
                const uint8_t* const s = w + 4;
                const int scale = part < 4 ? s[part] % 64 : s[4 + part] % 16 + 16 * (s[part - 4] / 64);
                const int offset = part < 4 ? s[4 + part] % 64 : s[4 + part] / 16 + 16 * (s[part] / 64);
                const uint8_t* const low = w + (five ? 48 : 16) + 32 * pair;
                int q = part % 2 == 0 ? low[i % 32] % 16 : low[i % 32] / 16;
                if (five) q += 16 * (w[16 + i % 32] >> part & 1);
                out.push_back(half(w) * scale * q - half(w + 2) * offset);
            }
        }
    }
    return out;
}

constexpr std::array k_quant_formats{kernels::ExpertFormat::q4_k, kernels::ExpertFormat::q5_k, kernels::ExpertFormat::q5_1,
                                     kernels::ExpertFormat::q8_0};

void test_quant_rows_right_and_same_bits() {
    SplitMix64 rng;
    constexpr int rows = 37, nt = 5;
    for (const auto f : k_quant_formats) {
        const detail::QuantRowSpec spec = detail::quant_row_spec(f);
        for (const int cols : {spec.block_cols, 2560}) {
            const std::vector<uint8_t> w = random_quant_rows(rng, f, rows, cols);
            std::vector<float> x(static_cast<std::size_t>(nt) * cols);
            for (float& v : x) v = rng.uniform(-3.0f, 3.0f) * (rng.next() % 50 == 0 ? 20.0f : 1.0f);
            std::fill_n(x.begin() + cols, spec.block_cols, 0.0f);  // a block of zeros
            const std::size_t bytes = detail::rounded_input_bytes(spec.block_cols, cols);
            std::array<std::vector<std::byte>, 2> in{std::vector<std::byte>(bytes * nt), std::vector<std::byte>(bytes * nt)};
            std::array<const void*, nt> at{};
            for (int t = 0; t < nt; ++t) {
                const auto i = static_cast<std::size_t>(t);
                detail::round_input_plain(spec.block_cols, &x[i * cols], cols, &in[0][i * bytes]);
                detail::round_input_avx2(spec.block_cols, &x[i * cols], cols, &in[1][i * bytes]);
                at[i] = &in[1][i * bytes];
            }
            SEPPIA_TEST_CHECK(in[0] == in[1]);
            const auto rounded = [&](int t, int c) {
                const auto b = static_cast<std::size_t>(c / spec.block_cols), i = static_cast<std::size_t>(t);
                if (spec.block_cols == 256) {
                    const auto& r = reinterpret_cast<const detail::RoundedInput256*>(at[i])[b];
                    return std::pair{static_cast<double>(r.scale) * r.v[c % 256], std::fabs(static_cast<double>(r.scale))};
                }
                const auto& r = reinterpret_cast<const detail::RoundedInput32*>(at[i])[b];
                return std::pair{static_cast<double>(r.scale) * r.v[c % 32], static_cast<double>(r.scale)};
            };
            std::vector<double> ref;
            for (int t = 0; t < nt; ++t) {
                for (int c = 0; c < cols; ++c) {
                    const auto [value, step] = rounded(t, c);
                    SEPPIA_TEST_CHECK(std::fabs(value - x[static_cast<std::size_t>(t) * cols + c]) <= step * 0.5001 + 1e-9);
                }
                for (int r = 0; r < rows; ++r) {
                    const auto row = decode_quant_row(f, w.data() + static_cast<std::size_t>(r) * spec.row_bytes(cols), cols);
                    double sum = 0.0;
                    for (int c = 0; c < cols; ++c) sum += row[static_cast<std::size_t>(c)] * rounded(t, c).first;
                    ref.push_back(sum);
                }
            }
            std::vector<float> all(static_cast<std::size_t>(nt) * rows), plain = all;
            std::array<float*, nt> y{}, yp{};
            for (std::size_t t = 0; t < nt; ++t) {
                y[t] = &all[t * rows];
                yp[t] = &plain[t * rows];
            }
            detail::quant_rows_avx2(f, w.data(), 0, rows, cols, at.data(), nt, y.data());
            detail::quant_rows_plain(f, w.data(), 0, rows, cols, at.data(), nt, yp.data());
            SEPPIA_TEST_CHECK(rel_l2_f64(all, ref) < 1e-6);
            SEPPIA_TEST_CHECK(rel_l2_f64(plain, ref) < 1e-6);
            for (std::size_t t = 0; t < nt; ++t) {  // alone, and cut elsewhere
                for (int r0 = 0; r0 < rows; r0 += 11) {
                    std::array<float, 11> one{};
                    float* const to = one.data();
                    const int n = std::min(11, rows - r0);
                    detail::quant_rows_avx2(f, w.data(), r0, r0 + n, cols, &at[t], 1, &to);
                    SEPPIA_TEST_CHECK(std::memcmp(to, y[t] + r0, static_cast<std::size_t>(n) * sizeof(float)) == 0);
                }
            }
            x[3] = std::numeric_limits<float>::infinity();
            detail::round_input_plain(spec.block_cols, x.data(), cols, in[0].data());
            detail::round_input_avx2(spec.block_cols, x.data(), cols, in[1].data());
            detail::quant_rows_avx2(f, w.data(), 0, rows, cols, at.data(), 1, y.data());
            detail::quant_rows_plain(f, w.data(), 0, rows, cols, at.data(), 1, yp.data());
            SEPPIA_TEST_CHECK(std::isnan(all[0]) && std::isnan(plain[0]));
        }
    }
}

// The sizes of Qwen3.8-Flash-Next, every pair of formats: against the steps one by one, then the same bits alone, in a batch and
// with the rows divided over two nodes.
void test_expert_pool_quant_formats() {
    SplitMix64 rng;
    constexpr int hidden = 2560, inter = 640, experts = 5, top_k = 3, rows = 9;
    kernels::MoeShape shape{};
    shape.hidden = hidden, shape.inter = inter, shape.experts = experts, shape.top_k = top_k, shape.softcap_act = false;
    std::vector<float> x(static_cast<std::size_t>(rows) * hidden);
    for (float& v : x) v = rng.uniform(-1.0f, 1.0f);
    std::vector<int32_t> ids;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < top_k; ++k) ids.push_back(k == 2 && r % 3 == 0 ? -1 : (r * 2 + k) % experts);
    }
    const auto uneven = plan_split_expert_pool(std::vector<std::vector<int>>(2, std::vector<int>(4, 0)), std::vector<double>{0.3, 1.0}, 0);
    ExpertPoolPlan single{};
    single.worker_count = 3;
    for (const auto up : {kernels::ExpertFormat::q4_k, kernels::ExpertFormat::q5_k}) {
        for (const auto down : k_quant_formats) {
            const detail::QuantRowSpec us = detail::quant_row_spec(up), ds = detail::quant_row_spec(down);
            kernels::Expert ex{};
            ex.w13_format = up, ex.w2_format = down, ex.gate_up = kernels::GateUpLayout::split;
            if (!ds.takes(inter)) {
                SEPPIA_TEST_CHECK(!can_compute_expert_rows(ex, shape));  // 640 is no multiple of 256
                continue;
            }
            const std::size_t half = inter * us.row_bytes(hidden), w2_bytes = hidden * ds.row_bytes(inter);
            const auto w13 = random_quant_rows(rng, up, 2 * inter * experts, hidden);
            const auto w2 = random_quant_rows(rng, down, hidden * experts, inter);
            ex.w13 = w13.data(), ex.w2 = w2.data();
            SEPPIA_TEST_CHECK(can_compute_expert_rows(ex, shape));
            std::vector<float> want(ids.size() * hidden, 7.0f), first;
            for (std::size_t p = 0; p < ids.size(); ++p) {
                if (ids[p] < 0) continue;
                std::vector<std::byte> in(detail::rounded_input_bytes(us.block_cols, hidden)), mid(detail::rounded_input_bytes(ds.block_cols, inter));
                std::vector<float> gu(2 * inter), act(inter);
                detail::round_input_plain(us.block_cols, &x[p / top_k * hidden], hidden, in.data());
                const void* from = in.data();
                float* to = gu.data();
                detail::quant_rows_plain(up, w13.data() + static_cast<std::size_t>(ids[p]) * 2 * half, 0, 2 * inter, hidden, &from, 1, &to);
                detail::eval_up_act_row_avx2(kernels::resolve_up_act_mode(ex.gate_up, shape), gu.data(), gu.data() + inter, inter, 0.0f, 0.0f, act.data());
                detail::round_input_plain(ds.block_cols, act.data(), inter, mid.data());
                from = mid.data(), to = &want[p * hidden];
                detail::quant_rows_plain(down, w2.data() + static_cast<std::size_t>(ids[p]) * w2_bytes, 0, hidden, inter, &from, 1, &to);
            }
            for (const ExpertPoolPlan& plan : {single, uneven}) {
                ExpertPool pool(plan, hidden, inter, 32, top_k);
                std::vector<float> out(want.size(), 7.0f);
                pool.run_layer(ex, shape, 2 * half, w2_bytes, rows, ids, x, out);
                SEPPIA_TEST_CHECK(rel_l2_f32(out, want) < 2e-3);
                if (first.empty()) first = out;
                SEPPIA_TEST_CHECK(std::memcmp(out.data(), first.data(), out.size() * sizeof(float)) == 0);
                for (std::size_t r = 0; r < rows; ++r) {
                    std::vector<float> one(static_cast<std::size_t>(top_k) * hidden, 7.0f);
                    pool.run_layer(ex, shape, 2 * half, w2_bytes, 1, std::span(ids).subspan(r * top_k, top_k),
                                   std::span(x).subspan(r * hidden, hidden), one);
                    SEPPIA_TEST_CHECK(std::memcmp(one.data(), &first[r * one.size()], one.size() * sizeof(float)) == 0);
                }
            }
            ExpertPool scalar(single, hidden, inter, 32, top_k, CpuMoeIsa::scalar);
            std::vector<float> out(want.size(), 7.0f);
            scalar.run_layer(ex, shape, 2 * half, w2_bytes, rows, ids, x, out);
            SEPPIA_TEST_CHECK(rel_l2_f32(out, want) < 2e-3);
        }
    }
}

int main() {
    test_mxfp4_s16_rows();
    test_expert_pool_parts_same_bits();
    test_read_ahead_changes_nothing();
    test_quant_rows_right_and_same_bits();
    test_expert_pool_quant_formats();
    return seppia::test::run("spill_moe_host", [] {
        test_lru_in_flight_evict_before_land_and_accepted_only();
        test_pe128_ranking();
        test_crossover_and_pool_plan();
        test_crossover_pcie_noise_and_outlier_matrix();
        test_mxfp4_quant_and_isa_parity();
        test_expert_pool_end_to_end_and_quarter_tail();
        test_expert_pool_worker_exception_and_tsan_stress();
        test_prefill_span_plan_and_contiguous_runs();
        test_spilled_prefill_pcie_ladder_and_span_borrow_table();
        test_spill_decode_verify_wave_chunking();
    });
}
