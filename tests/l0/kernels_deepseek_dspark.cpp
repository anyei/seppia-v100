#include "l0_common.h"

#include "core/graph.h"
#include "kernels/attn/mla.h"
#include "kernels/norm/norm.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/dspark.h"
#include "models/deepseek/load.h"
#include "models/deepseek/small_copies.h"
#include "models/deepseek/state.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::models::deepseek;
using namespace seppia::test::l0;

namespace {

// Sizes that do not fill a block or a warp, against sums in fp64; and guesses that nobody wants any more.
void test_pick_sizes_and_stops(GpuContext& ctx) {
    Rng rng(7002ULL);
    const auto bf = [](DeviceArray<uint16_t>& a) { return reinterpret_cast<__nv_bfloat16*>(a.get()); };
    for (const int rank : {8, 128, 256, 264, 512}) {
        for (const int vocab : {31, 257, 1000, 5120}) {
            const auto v_z = static_cast<std::size_t>(vocab), r_z = static_cast<std::size_t>(rank);
            std::vector<uint16_t> w2(v_z * r_z), feat(r_z);
            std::vector<float> logits(v_z + 1);
            for (auto& x : w2) x = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
            for (auto& x : feat) x = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
            for (auto& x : logits) x = static_cast<float>(rng.normal());
            DeviceArray<uint16_t> w2_dev(w2), feat_dev(feat);
            DeviceArray<float> l_dev(logits), chance(std::vector<float>{0.5f});
            DeviceArray<uint8_t> best(dk::pick_scratch_bytes(vocab));
            DeviceArray<int32_t> tok(std::vector<int32_t>{-7});
            const auto pick = [&](float least) {
                dk::markov_pick(l_dev.get(), bf(feat_dev), bf(w2_dev), vocab, rank, 0.0f, 1, 3, chance.get(), least,
                                reinterpret_cast<float2*>(best.get()), tok.get(), ctx.stream.get());
                ctx.sync();
            };
            pick(0.51f);
            SEPPIA_TEST_CHECK(l_dev.download() == logits && tok.download()[0] == -7);
            pick(0.5f);
            const auto got = l_dev.download();
            std::size_t want = 0;
            for (std::size_t v = 0; v < v_z; ++v) {
                double dot = logits[v];
                for (std::size_t r = 0; r < r_z; ++r) dot += static_cast<double>(bf16_to_f32(w2[v * r_z + r])) * bf16_to_f32(feat[r]);
                SEPPIA_TEST_CHECK(std::abs(got[v] - dot) < 2e-5 * std::sqrt(static_cast<double>(rank)));
                if (got[v] > got[want]) want = v;
            }
            SEPPIA_TEST_CHECK(got[v_z] == logits[v_z]);  // nothing written behind the last word
            SEPPIA_TEST_EQ(tok.download()[0], static_cast<int32_t>(want));
        }
    }
    // Four words rated one after the other: the chances multiply, and behind the first small one all are 0.
    constexpr int hidden = 5120, rank = 256;
    std::vector<uint16_t> state(4u * hidden), feat(rank, 0);
    for (std::size_t i = 0; i < state.size(); ++i) state[i] = f32_to_bf16(i % hidden == 0 ? std::array{2.0f, 1.0f, -0.5f, 3.0f}[i / hidden] : 0.0f);
    std::vector<float> w(hidden + rank, 0.0f);
    w[0] = 1.0f;
    DeviceArray<uint16_t> state_dev(state), feat_dev(feat);
    DeviceArray<float> w_dev(w), conf(std::vector<float>(4, 9.0f)), chance(std::vector<float>(4, 9.0f));
    for (int r = 0; r < 4; ++r) {
        dk::rate_guess(bf(state_dev) + r * hidden, bf(feat_dev), w_dev.get(), hidden, rank, r == 0, 0.5f, conf.get() + r, chance.get() + r,
                       ctx.stream.get());
    }
    ctx.sync();
    const auto c = conf.download(), p = chance.download();
    const auto sure = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    SEPPIA_TEST_CHECK(std::abs(p[0] - sure(2.0)) < 1e-5 && std::abs(p[1] - sure(2.0) * sure(1.0)) < 1e-5);
    SEPPIA_TEST_CHECK(std::abs(c[2] - sure(-0.5)) < 1e-5 && std::abs(p[2] - sure(2.0) * sure(1.0) * sure(-0.5)) < 1e-5);
    SEPPIA_TEST_CHECK(c[3] == 0.0f && p[3] == 0.0f);
}

void test_markov_conf_and_gumbel(GpuContext& ctx, bool fast) {
    const int vocab = fast ? 1024 : 8192;
    const int hidden = fast ? 256 : 5120;
    const int rank = 256;
    const int n_out = 4;

    Rng rng(7001ULL);
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (auto& v : logits) v = static_cast<float>(rng.normal() * 1.5);
    std::vector<uint16_t> w1(static_cast<std::size_t>(vocab) * rank);
    std::vector<uint16_t> w2(static_cast<std::size_t>(vocab) * rank);
    for (auto& v : w1) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.05));
    for (auto& v : w2) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.05));

    const int32_t prev_tok = 42;
    DeviceArray<int32_t> prev_dev(std::vector<int32_t>{prev_tok});
    DeviceArray<float> logits_dev(logits);
    DeviceArray<uint16_t> w1_dev(w1);
    DeviceArray<uint16_t> w2_dev(w2);
    DeviceArray<uint16_t> feat_dev(static_cast<std::size_t>(rank));

    DeviceArray<uint8_t> best_dev(dk::pick_scratch_bytes(vocab));
    DeviceArray<int32_t> tok_dev(1u);
    const auto pick = [&](float* l, const int32_t* prev, float temperature) {
        auto* const feat = reinterpret_cast<__nv_bfloat16*>(feat_dev.get());
        dk::markov_feature(prev, reinterpret_cast<const __nv_bfloat16*>(w1_dev.get()), vocab, rank, nullptr, 0.0f, feat, ctx.stream.get());
        dk::markov_pick(l, feat, reinterpret_cast<const __nv_bfloat16*>(w2_dev.get()), vocab, rank, temperature, 9999ULL, 10, nullptr, 0.0f,
                        reinterpret_cast<float2*>(best_dev.get()), tok_dev.get(), ctx.stream.get());
        ctx.sync();
    };
    pick(logits_dev.get(), prev_dev.get(), 0.8f);
    ctx.sync();
    const auto got_logits = logits_dev.download();
    double max_m_err = 0.0;
    for (int v = 0; v < vocab; ++v) {
        double dot = 0.0;
        for (int r = 0; r < rank; ++r) {
            dot += static_cast<double>(bf16_to_f32(w2[static_cast<std::size_t>(v) * rank + r])) *
                   static_cast<double>(bf16_to_f32(w1[static_cast<std::size_t>(prev_tok) * rank + r]));
        }
        max_m_err = std::max(max_m_err, std::abs(static_cast<double>(got_logits[static_cast<std::size_t>(v)]) -
                                                 (static_cast<double>(logits[static_cast<std::size_t>(v)]) + dot)));
    }
    SEPPIA_TEST_CHECK(max_m_err < 1e-3);

    {   // Greedy: the same logits, and the first of the best words. Two equal ones in different blocks, a NaN in between.
        std::vector<float> l2 = logits;
        l2[5] = std::numeric_limits<float>::quiet_NaN();
        DeviceArray<float> l2_dev(l2);
        pick(l2_dev.get(), prev_dev.get(), 0.0f);
        const auto got2 = l2_dev.download();
        int want = 0;
        for (int v = 1; v < vocab; ++v) {
            if (v != 5) SEPPIA_TEST_CHECK(got2[static_cast<std::size_t>(v)] == got_logits[static_cast<std::size_t>(v)]);
            if (v != 5 && got_logits[static_cast<std::size_t>(v)] > got_logits[static_cast<std::size_t>(want)]) want = v;
        }
        SEPPIA_TEST_EQ(tok_dev.download()[0], want);

        std::vector<float> flat(static_cast<std::size_t>(vocab), -1.0f);
        std::vector<uint16_t> none(static_cast<std::size_t>(rank), 0);
        for (const int v : {300, 301, 700, vocab - 1}) flat[static_cast<std::size_t>(v)] = 2.0f;
        DeviceArray<float> flat_dev(flat);
        DeviceArray<int32_t> outside(std::vector<int32_t>{-1});  // no such word: a feature of zeros
        pick(flat_dev.get(), outside.get(), 0.0f);
        SEPPIA_TEST_EQ(tok_dev.download()[0], 300);
        SEPPIA_TEST_CHECK(feat_dev.download() == none);
    }

    std::vector<uint16_t> hcout_pre(static_cast<std::size_t>(n_out) * hidden);
    for (auto& v : hcout_pre) v = f32_to_bf16(static_cast<float>(rng.normal() * 3.5));
    std::vector<uint16_t> mfeat(static_cast<std::size_t>(n_out) * rank);
    for (auto& v : mfeat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.2));
    std::vector<float> conf_w(static_cast<std::size_t>(hidden + rank));
    for (auto& v : conf_w) v = static_cast<float>(rng.normal() * 0.08);
    std::vector<float> norm_w(static_cast<std::size_t>(hidden), 1.0f);

    DeviceArray<uint16_t> hpre_dev(hcout_pre);
    DeviceArray<uint16_t> hpost_dev(static_cast<std::size_t>(n_out) * hidden);
    DeviceArray<float> norm_w_dev(norm_w);
    DeviceArray<uint16_t> mfeat_dev(mfeat);
    DeviceArray<float> conf_w_dev(conf_w);
    DeviceArray<float> conf_pre_dev(static_cast<std::size_t>(n_out));
    DeviceArray<float> conf_post_dev(static_cast<std::size_t>(n_out));

    kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(hpre_dev.get()),
                            norm_w_dev.get(), n_out, hidden, 1e-6f,
                            reinterpret_cast<__nv_bfloat16*>(hpost_dev.get()), ctx.stream.get());
    dk::eval_conf_pre_norm(reinterpret_cast<const __nv_bfloat16*>(hpre_dev.get()),
                           reinterpret_cast<const __nv_bfloat16*>(mfeat_dev.get()),
                           conf_w_dev.get(), hidden, rank,
                           n_out, conf_pre_dev.get(), ctx.stream.get());
    dk::eval_conf_pre_norm(reinterpret_cast<const __nv_bfloat16*>(hpost_dev.get()),
                           reinterpret_cast<const __nv_bfloat16*>(mfeat_dev.get()),
                           conf_w_dev.get(), hidden, rank,
                           n_out, conf_post_dev.get(), ctx.stream.get());
    ctx.sync();

    const auto c_pre = conf_pre_dev.download();
    const auto c_post = conf_post_dev.download();
    double mut_diff = 0.0;
    for (int r = 0; r < n_out; ++r) {
        double dot = 0.0;
        for (int d = 0; d < hidden; ++d) {
            dot += static_cast<double>(bf16_to_f32(hcout_pre[static_cast<std::size_t>(r) * hidden + d])) *
                   static_cast<double>(conf_w[static_cast<std::size_t>(d)]);
        }
        for (int d = 0; d < rank; ++d) {
            dot += static_cast<double>(bf16_to_f32(mfeat[static_cast<std::size_t>(r) * rank + d])) *
                   static_cast<double>(conf_w[static_cast<std::size_t>(hidden + d)]);
        }
        const double ref = 1.0 / (1.0 + std::exp(-dot));
        SEPPIA_TEST_CHECK(std::abs(static_cast<double>(c_pre[static_cast<std::size_t>(r)]) - ref) < 5e-4);
        mut_diff += std::abs(c_pre[static_cast<std::size_t>(r)] - c_post[static_cast<std::size_t>(r)]);
    }
    SEPPIA_TEST_CHECK(mut_diff > 0.05);

    {   // Draws: every word as often as softmax(logits / temperature) says, also across blocks, and the logits stay.
        constexpr int v_n = 600, draws = 20000;
        constexpr float temp = 0.7f;
        std::vector<float> l(v_n);
        for (auto& x : l) x = static_cast<float>(rng.normal() * 1.5);
        l[3] = 5.0f; l[299] = 4.5f; l[599] = 4.0f;
        l[10] = std::numeric_limits<float>::quiet_NaN();
        l[11] = -std::numeric_limits<float>::infinity();
        std::vector<double> p(v_n, 0.0);
        double sum = 0.0;
        for (int v = 0; v < v_n; ++v) {
            if (v != 10) sum += p[static_cast<std::size_t>(v)] = std::exp(static_cast<double>(l[static_cast<std::size_t>(v)]) / temp);
        }
        DeviceArray<float> l_dev(l);
        DeviceArray<uint8_t> best_dev(dk::pick_scratch_bytes(v_n));
        DeviceArray<int32_t> tok_dev(static_cast<std::size_t>(draws));
        for (int d = 0; d < draws; ++d) {  // half of them differ in the seed, half in the place
            dk::markov_pick(l_dev.get(), nullptr, nullptr, v_n, 0, temp, d % 2 ? 77u : 1000u + d, d % 2 ? d : 5, nullptr, 0.0f,
                            reinterpret_cast<float2*>(best_dev.get()), tok_dev.get() + d, ctx.stream.get());
        }
        ctx.sync();
        std::vector<int> seen(v_n, 0);
        for (const int32_t t : tok_dev.download()) {
            SEPPIA_TEST_CHECK(t >= 0 && t < v_n);
            ++seen[static_cast<std::size_t>(t)];
        }
        SEPPIA_TEST_CHECK(seen[10] == 0 && seen[11] == 0);
        double chi = 0.0, rest_p = 0.0, rest_n = 0.0;
        int cells = 0;
        for (int v = 0; v < v_n; ++v) {
            const double want = p[static_cast<std::size_t>(v)] / sum * draws, got = seen[static_cast<std::size_t>(v)];
            if (want < 8.0) { rest_p += want; rest_n += got; continue; }
            chi += (got - want) * (got - want) / want;
            ++cells;
        }
        if (rest_p >= 8.0) { chi += (rest_n - rest_p) * (rest_n - rest_p) / rest_p; ++cells; }
        const double dof = cells - 1;
        std::printf("  draws: chi2 %.1f for %d cells\n", chi, cells);
        SEPPIA_TEST_CHECK(cells > 20 && chi < dof + 5.0 * std::sqrt(2.0 * dof));
        const auto after = l_dev.download();
        for (std::size_t v = 0; v < l.size(); ++v) SEPPIA_TEST_CHECK(after[v] == l[v] || (v == 10 && std::isnan(after[v])));
    }
}

// Saved and restored rows of many rings, over the end of a ring, more jobs than one launch takes; nothing else is touched.
void test_small_copies(GpuContext& ctx) {
    constexpr std::size_t k_layers = 70, k_slots = 12, k_cap = 8, k_start = 1000, k_n = 5;
    const auto stream = ctx.stream.get();
    for (const std::size_t row : {256u, 132u}) {  // words of 1,024 and 528 bytes
        std::vector<int32_t> ring_h(k_layers * k_slots * row);
        for (std::size_t i = 0; i < ring_h.size(); ++i) ring_h[i] = static_cast<int32_t>(i * 2654435761u);
        DeviceArray<int32_t> rings(ring_h), kept(std::vector<int32_t>(k_layers * k_cap * row, -1));
        const auto at = [&](std::size_t l, std::size_t i, std::size_t w) { return (l * k_slots + (k_start + i) % k_slots) * row + w; };
        const auto run = [&](bool restore, int first) {
            dk::SmallCopies jobs({.backup = reinterpret_cast<std::byte*>(kept.get()), .rows_per_layer = k_cap, .start_pos = k_start, .first = first, .last = k_n,
                                  .slots = k_slots, .row_bytes = static_cast<int>(row * 4), .restore = restore}, stream);
            for (std::size_t l = 0; l < k_layers; ++l) jobs.window(static_cast<int>(l), rings.get() + l * k_slots * row);
            jobs.flush();
            ctx.sync();
        };
        run(false, 0);
        const auto k = kept.download();
        CUDA_CHECK(cudaMemset(rings.get(), 0, ring_h.size() * 4));
        run(true, 2);
        const auto r = rings.download();
        bool is_saved = true, is_back = true;
        for (std::size_t l = 0; l < k_layers; ++l) {
            for (std::size_t w = 0; w < row; ++w) {
                for (std::size_t i = 0; i < k_cap; ++i) is_saved &= k[(l * k_cap + i) * row + w] == (i < k_n ? ring_h[at(l, i, w)] : -1);
                for (std::size_t i = 0; i < k_slots; ++i) is_back &= r[at(l, i, w)] == (i >= 2 && i < k_n ? ring_h[at(l, i, w)] : 0);
            }
        }
        SEPPIA_TEST_CHECK(is_saved);
        SEPPIA_TEST_CHECK(is_back);
    }
    std::vector<int32_t> from(30u * 700u);
    for (std::size_t i = 0; i < from.size(); ++i) from[i] = static_cast<int32_t>(i + 1);
    DeviceArray<int32_t> src(from), dst(std::vector<int32_t>(from.size(), 0)), one(std::vector<int32_t>(30, 0));
    dk::SmallCopies jobs({}, stream);
    for (std::size_t i = 0; i < 30; ++i) {
        jobs.copy(dst.get() + i * 700, src.get() + i * 700, (i == 3 ? 1u : 699u) * 4u);
        jobs.fill(one.get() + i, static_cast<int32_t>(i) + 5);
    }
    jobs.flush();
    ctx.sync();
    const auto d = dst.download(), f = one.download();
    bool is_right = true;
    for (std::size_t i = 0; i < 30; ++i) {
        is_right &= f[i] == static_cast<int32_t>(i) + 5;
        for (std::size_t w = 0; w < 700; ++w) is_right &= d[i * 700 + w] == (w < (i == 3 ? 1u : 699u) ? from[i * 700 + w] : 0);
    }
    SEPPIA_TEST_CHECK(is_right);
}

void test_compress_rollback_and_remap(GpuContext& ctx) {
    Rng rng(8002ULL);
    const int dim = 512;
    std::vector<float> gate_w(static_cast<std::size_t>(dim), 0.1f);
    std::vector<float> norm_w(static_cast<std::size_t>(dim), 1.0f);
    DeviceArray<float> gate_dev(gate_w);
    DeviceArray<float> norm_dev(norm_w);

    std::vector<uint16_t> seq_lat(10u * dim);
    for (auto& v : seq_lat) v = f32_to_bf16(static_cast<float>(rng.normal() * 0.3));
    DeviceArray<uint16_t> seq_dev(seq_lat);

    DeviceArray<float> st_kv_a(static_cast<std::size_t>(dim));
    DeviceArray<float> st_sc_a(1u);
    DeviceArray<int32_t> st_v_a(1u);
    DeviceArray<uint8_t> comp_a(8u * 288u);

    DeviceArray<float> st_kv_b(static_cast<std::size_t>(dim));
    DeviceArray<float> st_sc_b(1u);
    DeviceArray<int32_t> st_v_b(1u);
    DeviceArray<uint8_t> comp_b(8u * 288u);
    DeviceArray<uint16_t> scratch_out(8u * dim);
    DeviceArray<float> scratch_kv(static_cast<std::size_t>(dim));
    DeviceArray<float> scratch_sc(1u);
    DeviceArray<int32_t> scratch_v(1u);

    kernels::attn::mla::CompressState csa{st_kv_a.get(), st_sc_a.get(), st_v_a.get(), dim};
    kernels::attn::mla::CompressState csb{st_kv_b.get(), st_sc_b.get(), st_v_b.get(), dim};

    kernels::attn::mla::compress_window_commit(seq_dev.get(), 5, nullptr, 2, gate_dev.get(),
                                               norm_dev.get(), 1e-6f, csa, 0, nullptr, nullptr,
                                               comp_a.get(), nullptr, 64,
                                               kernels::attn::mla::LatentKvFormat::fp8_fp4,
                                               ctx.stream.get());

    kernels::attn::mla::compress_window(seq_dev.get(), 8, 2, gate_dev.get(), norm_dev.get(), 1e-6f,
                                        csb, scratch_out.get(), scratch_kv.get(), scratch_sc.get(),
                                        scratch_v.get(), ctx.stream.get());
    kernels::attn::mla::compress_window_commit(seq_dev.get(), 3, nullptr, 2, gate_dev.get(),
                                               norm_dev.get(), 1e-6f, csb, 0, nullptr, nullptr,
                                               comp_b.get(), nullptr, 64,
                                               kernels::attn::mla::LatentKvFormat::fp8_fp4,
                                               ctx.stream.get());
    kernels::attn::mla::compress_window_commit(
        seq_dev.get() + 3u * dim, 2, nullptr, 2, gate_dev.get(), norm_dev.get(), 1e-6f, csb, 1,
        nullptr, nullptr, comp_b.get(), nullptr, 64, kernels::attn::mla::LatentKvFormat::fp8_fp4,
        ctx.stream.get());
    ctx.sync();

    SEPPIA_TEST_CHECK(comp_a.download() == comp_b.download());
    SEPPIA_TEST_CHECK(st_v_a.download() == st_v_b.download());

    std::vector<int32_t> active_map(32);
    for (int i = 0; i < 32; ++i) active_map[static_cast<std::size_t>(i)] = i * 3 + 1;
    std::vector<int32_t> local_idx = {0, 5, 17, 31};
    DeviceArray<int32_t> map_dev(active_map);
    DeviceArray<int32_t> loc_dev(local_idx);
    DeviceArray<int32_t> glob_dev(4u);
    dk::remap_expert_indices(loc_dev.get(), map_dev.get(), 4, glob_dev.get(), ctx.stream.get());
    ctx.sync();
    const auto glob_h = glob_dev.download();
    for (int i = 0; i < 4; ++i) {
        SEPPIA_TEST_EQ(glob_h[static_cast<std::size_t>(i)],
                       active_map[static_cast<std::size_t>(local_idx[static_cast<std::size_t>(i)])]);
    }
}

void test_r6b_graph_key_source_mask() {
    GraphKey a{};
    a.width = 4;
    a.pos_mode = 1;
    a.kv_format = static_cast<int>(kv::Format::fp8);
    a.head_mode = 0;
    a.pruned_top_k = 0;
    a.source_mode_mask = 0x155u;
    a.record_taps = true;
    a.record_verify_history = false;

    GraphKey b = a;
    b.record_verify_history = true;
    SEPPIA_TEST_CHECK(!(a == b));

    GraphKey c = a;
    c.source_mode_mask = 0x154u;
    SEPPIA_TEST_CHECK(!(a == c));

    model::GraphCache<GraphKey, int> cache;
    cache.entries.emplace_back().key = a;
    cache.entries.emplace_back().key = b;
    cache.entries.emplace_back().key = c;
    SEPPIA_TEST_EQ(cache.find(a), &cache.entries[0]);
    SEPPIA_TEST_EQ(cache.find(b), &cache.entries[1]);
    SEPPIA_TEST_EQ(cache.find(c), &cache.entries[2]);
}

// Weights parked in RAM and brought back: a pointer into the middle of a buffer (scales behind their values) moves along.
void test_wake_moves_inner_pointers(GpuContext& ctx) {
    models::deepseek::LoadedWeights w;
    constexpr std::size_t bytes = 1u << 20;
    w.gpu_bufs.emplace_back(bytes);
    CUDA_CHECK(cudaMemset(w.gpu_bufs[0].data(), 1, bytes));
    CUDA_CHECK(cudaMemset(static_cast<uint8_t*>(w.gpu_bufs[0].data()) + 4096, 7, bytes - 4096));
    w.layers.resize(1);
    int32_t outside = 0;
    auto& d = w.layers[0].wq_a;
    d.data = w.gpu_bufs[0].data();
    d.scales = static_cast<const uint8_t*>(w.gpu_bufs[0].data()) + 4096;
    d.zeros = &outside;
    w.sleep_to_ram(ctx.stream.get());
    DeviceArray<uint8_t> in_the_way(bytes);  // so that the old place is taken
    w.wake_from_ram(ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(d.data == w.gpu_bufs[0].data() && d.zeros == &outside);
    SEPPIA_TEST_CHECK(static_cast<const uint8_t*>(d.scales) - static_cast<const uint8_t*>(d.data) == 4096);
    uint8_t v[2]{};
    CUDA_CHECK(cudaMemcpy(&v[0], d.data, 1, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&v[1], d.scales, 1, cudaMemcpyDeviceToHost));
    SEPPIA_TEST_CHECK(v[0] == 1 && v[1] == 7);
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
    }
    if (skip_without_gpu()) return 0;
    GpuContext ctx;
    VramScope vram;
    test_markov_conf_and_gumbel(ctx, fast);
    test_pick_sizes_and_stops(ctx);
    test_small_copies(ctx);
    test_compress_rollback_and_remap(ctx);
    test_r6b_graph_key_source_mask();
    test_wake_moves_inner_pointers(ctx);
    vram.check_clean("kernels_deepseek_dspark");
    std::printf("[PASS] kernels_deepseek_dspark\n");
    return 0;
}
