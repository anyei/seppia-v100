#include "l0_common.h"

#include "core/perf.h"
#include "gguf_writer.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/engram.h"
#include "models/deepseek/vision.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::models::deepseek;
using namespace seppia::test::l0;

namespace {

void test_engram_gate_and_image_mask(GpuContext& ctx, bool fast) {
    const int tokens = fast ? 3 : 6;
    const int hc = 4;
    const int hidden = fast ? 256 : 5120;
    const float eps = 1e-6f;

    Rng rng(5001ULL);
    std::vector<float> x_init(static_cast<std::size_t>(tokens) * hc * hidden);
    for (auto& v : x_init) v = static_cast<float>(rng.normal() * 0.5);

    std::vector<uint16_t> kv_bf(static_cast<std::size_t>(tokens) * (hc + 1) * hidden);
    std::vector<float> kv_f32(kv_bf.size());
    for (std::size_t i = 0; i < kv_bf.size(); ++i) {
        kv_bf[i] = f32_to_bf16(static_cast<float>(rng.normal() * 0.4));
        kv_f32[i] = bf16_to_f32(kv_bf[i]);
    }
    std::vector<float> wg(static_cast<std::size_t>(hc) * hidden);
    for (auto& v : wg) v = static_cast<float>(0.5 + 0.5 * rng.uniform());

    std::vector<uint8_t> img_mask(static_cast<std::size_t>(tokens), 0u);
    img_mask[1] = 1u;

    DeviceArray<float> x_dev(x_init);
    DeviceArray<uint16_t> kv_dev(kv_bf);
    DeviceArray<float> wg_dev(wg);
    DeviceArray<uint8_t> mask_dev(img_mask);

    ek::fuse_gate(x_dev.get(), kv_dev.get(), wg_dev.get(), mask_dev.get(), tokens, hc, hidden, eps,
                  ctx.stream.get());
    ctx.sync();
    const auto got = x_dev.download();

    double max_abs = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < hc; ++c) {
            const std::size_t x_off = (static_cast<std::size_t>(t) * hc + c) * hidden;
            if (img_mask[static_cast<std::size_t>(t)] != 0u) {
                for (int d = 0; d < hidden; ++d) {
                    SEPPIA_TEST_EQ(got[x_off + d], x_init[x_off + d]);
                }
                continue;
            }
            const std::size_t kv_stride = static_cast<std::size_t>(hc + 1) * hidden;
            const std::size_t k_off = static_cast<std::size_t>(t) * kv_stride +
                                      static_cast<std::size_t>(c) * hidden;
            const std::size_t v_off = static_cast<std::size_t>(t) * kv_stride +
                                      static_cast<std::size_t>(hc) * hidden;
            double sx = 0.0;
            double sk = 0.0;
            double sdot = 0.0;
            for (int d = 0; d < hidden; ++d) {
                const double xv = x_init[x_off + d];
                const double kv = kv_f32[k_off + d];
                const double wv = wg[static_cast<std::size_t>(c) * hidden + d];
                sx += xv * xv;
                sk += kv * kv;
                sdot += xv * wv * kv;
            }
            const double inv_h = 1.0 / static_cast<double>(hidden);
            const double rx = 1.0 / std::sqrt(sx * inv_h + eps);
            const double rk = 1.0 / std::sqrt(sk * inv_h + eps);
            const double dot_c = rx * rk * std::sqrt(inv_h) * sdot;
            const double ssqrt = std::copysign(std::sqrt(std::max(std::abs(dot_c), 1e-6)), dot_c);
            const double gate = 1.0 / (1.0 + std::exp(-ssqrt));
            for (int d = 0; d < hidden; ++d) {
                const double ref = x_init[x_off + d] + gate * kv_f32[v_off + d];
                max_abs = std::max(max_abs, std::abs(static_cast<double>(got[x_off + d]) - ref));
            }
        }
    }
    SEPPIA_TEST_CHECK(max_abs < 1e-4);

    {
        DeviceArray<float> x_null_f32(x_init);
        std::vector<uint16_t> x_bf_init(x_init.size());
        for (std::size_t i = 0; i < x_init.size(); ++i) x_bf_init[i] = f32_to_bf16(x_init[i]);
        DeviceArray<uint16_t> x_null_bf16(x_bf_init);
        ek::fuse_gate(x_null_f32.get(), kv_dev.get(), nullptr, mask_dev.get(), tokens, hc, hidden,
                      eps, ctx.stream.get());
        ek::fuse_gate_bf16(x_null_bf16.get(), kv_dev.get(), nullptr, mask_dev.get(), tokens, hc,
                           hidden, eps, ctx.stream.get());
        ctx.sync();
        const auto got_null_f32 = x_null_f32.download();
        const auto got_null_bf16 = x_null_bf16.download();
        double max_f32_err = 0.0;
        double max_bf16_err = 0.0;
        for (int t = 0; t < tokens; ++t) {
            for (int c = 0; c < hc; ++c) {
                const std::size_t x_off = (static_cast<std::size_t>(t) * hc + c) * hidden;
                if (img_mask[static_cast<std::size_t>(t)] != 0u) {
                    for (int d = 0; d < hidden; ++d) {
                        SEPPIA_TEST_EQ(got_null_f32[x_off + d], x_init[x_off + d]);
                        SEPPIA_TEST_EQ(got_null_bf16[x_off + d], x_bf_init[x_off + d]);
                    }
                    continue;
                }
                const std::size_t kv_stride = static_cast<std::size_t>(hc + 1) * hidden;
                const std::size_t k_off = static_cast<std::size_t>(t) * kv_stride +
                                          static_cast<std::size_t>(c) * hidden;
                const std::size_t v_off = static_cast<std::size_t>(t) * kv_stride +
                                          static_cast<std::size_t>(hc) * hidden;
                auto check_stream = [&](auto load_x, auto load_got, double& max_err) {
                    double sx = 0.0;
                    double sk = 0.0;
                    double sdot = 0.0;
                    for (int d = 0; d < hidden; ++d) {
                        const double xv = load_x(x_off + d);
                        const double kv = kv_f32[k_off + d];
                        sx += xv * xv;
                        sk += kv * kv;
                        sdot += xv * kv;
                    }
                    const double inv_h = 1.0 / static_cast<double>(hidden);
                    const double rx = 1.0 / std::sqrt(sx * inv_h + eps);
                    const double rk = 1.0 / std::sqrt(sk * inv_h + eps);
                    const double dot_c = rx * rk * std::sqrt(inv_h) * sdot;
                    const double ssqrt =
                        std::copysign(std::sqrt(std::max(std::abs(dot_c), 1e-6)), dot_c);
                    const double gate = 1.0 / (1.0 + std::exp(-ssqrt));
                    for (int d = 0; d < hidden; ++d) {
                        const double ref = load_x(x_off + d) + gate * kv_f32[v_off + d];
                        max_err = std::max(max_err, std::abs(load_got(x_off + d) - ref));
                    }
                };
                check_stream([&](std::size_t idx) { return static_cast<double>(x_init[idx]); },
                             [&](std::size_t idx) { return static_cast<double>(got_null_f32[idx]); },
                             max_f32_err);
                check_stream([&](std::size_t idx) { return static_cast<double>(bf16_to_f32(x_bf_init[idx])); },
                             [&](std::size_t idx) { return static_cast<double>(bf16_to_f32(got_null_bf16[idx])); },
                             max_bf16_err);
            }
        }
        SEPPIA_TEST_CHECK(max_f32_err < 1e-4);
        SEPPIA_TEST_CHECK(max_bf16_err < 2e-2);
    }

    {
        const int dq_tokens = 2;
        const int dq_heads = 2;
        const int dq_rows = dq_tokens * dq_heads;
        const int dq_dim = 64;
        const int blks_per_row = dq_dim / 32;
        std::vector<uint8_t> raw_mxfp4(static_cast<std::size_t>(dq_rows) * blks_per_row * 17u, 0u);
        std::vector<uint8_t> raw_fp8(static_cast<std::size_t>(dq_rows) * (dq_dim + blks_per_row), 0u);
        const uint8_t exps[4] = {0u, 127u, 130u, 125u};
        for (int r = 0; r < dq_rows; ++r) {
            uint8_t* frow = raw_fp8.data() + static_cast<std::size_t>(r) * (dq_dim + blks_per_row);
            for (int b = 0; b < blks_per_row; ++b) {
                const uint8_t e = exps[(r * blks_per_row + b) % 4];
                uint8_t* mp =
                    raw_mxfp4.data() + static_cast<std::size_t>(r * blks_per_row + b) * 17u;
                mp[0] = e;
                for (int i = 0; i < 16; ++i) {
                    mp[1 + i] = static_cast<uint8_t>((i & 0xFu) | (((i ^ 0xFu) & 0xFu) << 4));
                }
                for (int i = 0; i < 32; ++i) {
                    frow[b * 32 + i] = (i < 14) ? static_cast<uint8_t>(i < 7 ? (i + 1) : (0x80u | (i - 6)))
                                                : static_cast<uint8_t>(0x38u + (i % 8));
                }
                frow[dq_dim + b] = e;
            }
        }
        DeviceArray<uint8_t> d_mxfp4(raw_mxfp4), d_fp8(raw_fp8);
        DeviceArray<uint16_t> out_mxfp4(static_cast<std::size_t>(dq_rows) * dq_dim);
        DeviceArray<uint16_t> out_fp8(static_cast<std::size_t>(dq_rows) * dq_dim);
        ek::dequant_rows(d_mxfp4.get(), dq_tokens, dq_heads, dq_dim, weights::Storage::mxfp4,
                         out_mxfp4.get(), ctx.stream.get());
        ek::dequant_rows(d_fp8.get(), dq_tokens, dq_heads, dq_dim, weights::Storage::fp8_e8m0,
                         out_fp8.get(), ctx.stream.get());
        ctx.sync();
        const auto got_mx = out_mxfp4.download();
        const auto got_fp = out_fp8.download();
        for (int r = 0; r < dq_rows; ++r) {
            const uint8_t* frow =
                raw_fp8.data() + static_cast<std::size_t>(r) * (dq_dim + blks_per_row);
            for (int b = 0; b < blks_per_row; ++b) {
                const uint8_t e = exps[(r * blks_per_row + b) % 4];
                const float sc = seppia::ue8m0_to_f32(e);
                const uint8_t* mp =
                    raw_mxfp4.data() + static_cast<std::size_t>(r * blks_per_row + b) * 17u;
                for (int i = 0; i < 32; ++i) {
                    const uint8_t packed = mp[1 + (i & 15)];
                    const uint8_t nib = (i < 16) ? static_cast<uint8_t>(packed & 0xFu)
                                                 : static_cast<uint8_t>(packed >> 4);
                    const uint16_t ref_mx = f32_to_bf16(seppia::e2m1_nibble_to_f32(nib) * sc);
                    const uint16_t ref_fp = f32_to_bf16(seppia::fp8_e4m3_to_f32(frow[b * 32 + i]) * sc);
                    const std::size_t out_idx = static_cast<std::size_t>(r) * dq_dim + b * 32 + i;
                    SEPPIA_TEST_EQ(got_mx[out_idx], ref_mx);
                    SEPPIA_TEST_EQ(got_fp[out_idx], ref_fp);
                }
            }
        }
    }

    {  // Q8_0 rows: 8 blocks of (f16 scale, 32 x int8), every int8 value, scales from 0 to the largest f16
        const int tokens = 5, heads = 24, dim = 256, rows = tokens * heads;
        const uint16_t scales[6] = {0x0000u, 0x0001u, 0x1400u, 0x2E66u, 0x7BFFu, 0x9400u};
        std::vector<uint8_t> raw(static_cast<std::size_t>(rows) * 272u);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < 8; ++b) {
                uint8_t* bp = raw.data() + static_cast<std::size_t>(r) * 272u + b * 34;
                std::memcpy(bp, &scales[(r + b) % 6], 2);
                for (int i = 0; i < 32; ++i) bp[2 + i] = static_cast<uint8_t>(r * 7 + b * 32 + i);
            }
        }
        DeviceArray<uint8_t> d_raw(raw);
        DeviceArray<uint16_t> d_out(static_cast<std::size_t>(rows) * dim);
        ek::dequant_rows(d_raw.get(), tokens, heads, dim, weights::Storage::q8_0, d_out.get(),
                         ctx.stream.get());
        ctx.sync();
        const auto got = d_out.download();
        const float sv[6] = {0.0f, 0x1p-24f, 0x1p-10f, 0x1.998p-4f, 65504.0f, -0x1p-10f};
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < dim; ++i) {
                const auto q = static_cast<int8_t>(static_cast<uint8_t>(r * 7 + i));
                SEPPIA_TEST_EQ(got[static_cast<std::size_t>(r) * dim + i],
                               f32_to_bf16(static_cast<float>(q) * sv[(r + i / 32) % 6]));
            }
        }
    }
    {  // The shared expert's limit: silu(min(gate, 10)) * clamp(up, -10, 10); a NaN stays a NaN
        const float v[10] = {-300.0f, -10.5f, -10.0f, -1.5f, 0.0f, 0.75f, 10.0f, 10.5f, 4000.0f, NAN};
        std::vector<float> g, u;
        for (float a : v) for (float b : v) { g.push_back(a); u.push_back(b); }
        DeviceArray<float> dg(g), du(u), dout(g.size()), dfree(g.size());
        kernels::norm::swiglu_split(dg.get(), du.get(), dout.get(), g.size(), ctx.stream.get(), 10.0f);
        kernels::norm::swiglu_split(dg.get(), du.get(), dfree.get(), g.size(), ctx.stream.get());
        ctx.sync();
        const auto lim = dout.download();
        const auto free = dfree.download();
        for (std::size_t i = 0; i < g.size(); ++i) {
            if (std::isnan(g[i]) || std::isnan(u[i])) {
                SEPPIA_TEST_CHECK(std::isnan(lim[i]) && std::isnan(free[i]));
                continue;
            }
            const auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
            const double a = silu(std::min(double(g[i]), 10.0)) * std::clamp(double(u[i]), -10.0, 10.0);
            const double b = silu(g[i]) * double(u[i]);
            SEPPIA_TEST_CHECK(std::abs(lim[i] - a) <= 1e-5 * std::abs(a) + 1e-30);
            SEPPIA_TEST_CHECK(std::abs(free[i] - b) <= 1e-5 * std::abs(b) + 1e-30);
        }
    }

    EngramStageBuffer stage;
    stage.reserve(4096u);
    std::vector<uint8_t> raw(4096u, 0x3Cu);
    std::memcpy(stage.host_data(), raw.data(), raw.size());
    stage.upload_async(raw.size(), ctx.stream.get());
    ctx.sync();
}

void test_vit_2d_rope_aligner_and_geometry(GpuContext& ctx, int grid_h, int grid_w) {
    const int t1 = k_vision_grid.tokens(1, 1);
    SEPPIA_TEST_CHECK(t1 > 0 && t1 <= k_vision_grid.max_tokens);
    const int t2 = k_vision_grid.tokens(4096, 14);
    SEPPIA_TEST_CHECK(t2 > 0 && t2 <= k_vision_grid.max_tokens);
    const int t3 = k_vision_grid.tokens(14, 4096);
    SEPPIA_TEST_CHECK(t3 > 0 && t3 <= k_vision_grid.max_tokens);
    SEPPIA_TEST_EQ(k_vision_grid.tokens(0, 0), 0);

    // All against DeepSeek's vision.py in fp64.
    const int n = grid_h * grid_w;
    const int heads = k_vit_heads, hd = k_vit_head_dim, d = k_vit_hidden;
    const int padded = (n + k_vit_seq_align - 1) / k_vit_seq_align * k_vit_seq_align;
    Rng rng(6002ULL);
    const auto noise = [&](std::size_t count, double scale) {
        std::vector<float> v(count);
        for (auto& x : v) x = static_cast<float>(rng.normal() * scale);
        return v;
    };
    const auto near = [](uint16_t got, double want, double rel, double abs) {
        return std::abs(bf16_to_f32(got) - want) <= rel * std::abs(want) + abs;
    };
    const std::vector<float> qkv = noise(static_cast<std::size_t>(n) * 3 * d, 1.0), bias = noise(3 * d, 0.5);
    DeviceArray<float> qkv_dev(qkv), bias_dev(bias);
    const std::size_t part = static_cast<std::size_t>(padded) * d;
    DeviceArray<uint16_t> q_dev(part), k_dev(part), v_dev(part), out_dev(part);
    for (const bool tiles : {false, true}) {
        if (tiles && ctx.facts.cc_major >= 8) continue;
        const int first_rows = 33;  // in two calls, like a large picture
        vk::vit_qkv_split(qkv_dev.get(), bias_dev.get(), 0, first_rows, n, grid_w, padded, 10000.0f, tiles, q_dev.get(), k_dev.get(), v_dev.get(),
                          ctx.stream.get());
        vk::vit_qkv_split(qkv_dev.get() + static_cast<std::size_t>(first_rows) * 3 * d, bias_dev.get(), first_rows, n - first_rows, n, grid_w,
                          padded, 10000.0f, tiles, q_dev.get(), k_dev.get(), v_dev.get(), ctx.stream.get());
        (tiles ? vk::vit_attention_f16_tiles : vk::vit_attention_bf16)(q_dev.get(), k_dev.get(), v_dev.get(), n, padded, out_dev.get(), ctx.stream.get());
        ctx.sync();
        const std::vector<uint16_t> got[3] = {q_dev.download(), k_dev.download(), v_dev.download()};
        const auto out = out_dev.download();
        // Value of q, k, v (m = 0, 1, 2), whatever the order.
        const auto val = [&](int m, int head, int tok, int j) -> double {
            const std::size_t base = static_cast<std::size_t>(head) * padded * hd;
            return tiles ? f16_to_f32(got[m][base + vk::vit_tile_index(tok, j, m == 2)]) : bf16_to_f32(got[m][base + tok * hd + j]);
        };
        const auto close = [](double a, double b) { return std::abs(a - b) <= std::abs(b) / 256 + 1e-5; };
        for (int tok = 0; tok < n; ++tok) {
            for (int head = 0; head < heads; ++head) {
                for (int j = 0; j < hd / 2; ++j) {
                    const double pos = j < hd / 4 ? tok / grid_w : tok % grid_w;
                    const double angle = pos * std::pow(10000.0, -(j % (hd / 4)) * 2.0 / (hd / 2));
                    for (int m = 0; m < 3; ++m) {
                        const auto raw = [&](int col) {
                            const int c = m * d + head * hd + col;
                            return static_cast<double>(qkv[static_cast<std::size_t>(tok) * 3 * d + c]) + bias[c];
                        };
                        const double a = raw(j), b = raw(j + hd / 2);
                        const double wa = m == 2 ? a : a * std::cos(angle) - b * std::sin(angle);
                        const double wb = m == 2 ? b : a * std::sin(angle) + b * std::cos(angle);
                        SEPPIA_TEST_CHECK(close(val(m, head, tok, j), wa));
                        SEPPIA_TEST_CHECK(close(val(m, head, tok, j + hd / 2), wb));
                    }
                }
            }
        }
        double worst = 0.0;
        for (int head = 0; head < heads; ++head) {
            for (int tok = 0; tok < n; ++tok) {
                std::vector<double> score(n);
                double top = -1e300, sum = 0.0;
                for (int o = 0; o < n; ++o) {
                    for (int j = 0; j < hd; ++j) {
                        score[o] += val(0, head, tok, j) * val(1, head, o, j) / 8.0;
                    }
                    top = std::max(top, score[o]);
                }
                for (double& x : score) sum += x = std::exp(x - top);
                for (int j = 0; j < hd; ++j) {
                    double want = 0.0;
                    for (int o = 0; o < n; ++o) want += score[o] / sum * val(2, head, o, j);
                    // Beyond the rounding of the result itself.
                    const double off = std::abs(want - bf16_to_f32(out[static_cast<std::size_t>(tok) * d + head * hd + j]));
                    worst = std::max(worst, off - std::abs(want) / 256);
                }
            }
        }
        std::printf("vit attention, %s: worst error beyond rounding %.2e\n", tiles ? "f16 tiles" : "bf16", worst);
        SEPPIA_TEST_CHECK(worst < (tiles ? 2e-3 : 2e-2));  // values around 1; bf16 rounds the weights too
    }

    for (const bool gelu : {false, true}) {
        const int rows = 3, cols = 700;
        const std::vector<float> in = noise(rows * cols, 1.5), b = noise(cols, 0.5);
        DeviceArray<float> in_dev(in), b_dev(b);
        DeviceArray<uint16_t> o_dev(static_cast<std::size_t>(rows) * cols);
        vk::vit_bias(in_dev.get(), b_dev.get(), rows, cols, gelu, o_dev.get(), ctx.stream.get());
        ctx.sync();
        const auto o = o_dev.download();
        for (int i = 0; i < rows * cols; ++i) {
            const double x = static_cast<double>(in[i]) + b[i % cols];
            SEPPIA_TEST_CHECK(near(o[i], gelu ? 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))) : x, 1.0 / 256, 1e-6));
        }
    }

    // F.pad with zeros, then F.unfold: for each channel its 9 patches.
    const int vit_h = 300, llm_h = (grid_h + 2) / 3, llm_w = (grid_w + 2) / 3;
    std::vector<uint16_t> vit_out(static_cast<std::size_t>(n) * vit_h);
    for (std::size_t i = 0; i < vit_out.size(); ++i) vit_out[i] = static_cast<uint16_t>(i % 30000 + 1);
    DeviceArray<uint16_t> vit_dev(vit_out);
    DeviceArray<uint16_t> merged_dev(static_cast<std::size_t>(llm_h) * llm_w * 9 * vit_h);
    vk::vit_spatial_merge_3x3(vit_dev.get(), grid_h, grid_w, vit_h, merged_dev.get(), ctx.stream.get());
    ctx.sync();
    const auto merged = merged_dev.download();
    for (std::size_t i = 0; i < merged.size(); ++i) {
        const int sub = static_cast<int>(i % 9), c = static_cast<int>(i / 9 % vit_h), t = static_cast<int>(i / 9 / vit_h);
        const int y = t / llm_w * 3 + sub / 3, x = t % llm_w * 3 + sub % 3;
        const uint16_t want = y < grid_h && x < grid_w ? vit_out[(static_cast<std::size_t>(y) * grid_w + x) * vit_h + c] : uint16_t{0};
        SEPPIA_TEST_EQ(merged[i], want);
    }
}

void test_deepseek_vision_streaming_vs_resident_busy_stream(GpuContext& ctx, int iters) {
    test::TempDir tmp("ds_vision_stream_race_l0");
    const std::filesystem::path mmproj_path = tmp.child("deepseek-vit-2l.gguf");

    VisionConfig vcfg{};
    vcfg.num_layers = 2;
    vcfg.intermediate_size = 256;
    vcfg.patch_size = 14;
    vcfg.merge_size = 3;
    const int llm_hidden = 128;
    const int patch_in = 3 * vcfg.patch_size * vcfg.patch_size;
    const int merge_in = vcfg.merge_size * vcfg.merge_size * vcfg.hidden_size;

    {
        test::GgufWriter w;
        w.header(11 + vcfg.num_layers * 9, 2);
        w.kv_str("general.architecture", "clip");
        w.kv_str("clip.projector_type", "deepseek41v");
        uint64_t seed = 51902;
        const auto add_bias = [&](const std::string& name, int count) {
            std::vector<float> v(static_cast<std::size_t>(count));
            for (int i = 0; i < count; ++i) v[static_cast<std::size_t>(i)] = 0.01f * static_cast<float>(i % 17 - 8);
            w.add_f32_tensor(name, {static_cast<uint64_t>(count)}, v);
        };
        add_bias("v.patch_embd.bias", vcfg.hidden_size);
        add_bias("mm.1.bias", llm_hidden);
        add_bias("mm.2.bias", llm_hidden);
        w.add_det_bf16_tensor(
            "v.patch_embd.weight",
            {static_cast<uint64_t>(patch_in), static_cast<uint64_t>(vcfg.hidden_size)}, seed,
            0.15f);
        for (int l = 0; l < vcfg.num_layers; ++l) {
            const std::string gp = "v.blk." + std::to_string(l) + ".";
            const float ln_val = (l == 1) ? 50.0f : 1.0f;
            const float mat_scale = (l == 1) ? 4.0f : 0.12f;
            w.add_f32_tensor(gp + "ln1.weight", {static_cast<uint64_t>(vcfg.hidden_size)},
                             std::vector<float>(static_cast<std::size_t>(vcfg.hidden_size), ln_val));
            w.add_f32_tensor(gp + "ln2.weight", {static_cast<uint64_t>(vcfg.hidden_size)},
                             std::vector<float>(static_cast<std::size_t>(vcfg.hidden_size), ln_val));
            w.add_det_bf16_tensor(
                gp + "attn_qkv.weight",
                {static_cast<uint64_t>(vcfg.hidden_size),
                 static_cast<uint64_t>(3 * vcfg.hidden_size)},
                seed, mat_scale);
            w.add_det_bf16_tensor(
                gp + "attn_out.weight",
                {static_cast<uint64_t>(vcfg.hidden_size), static_cast<uint64_t>(vcfg.hidden_size)},
                seed, mat_scale);
            for (const char* half : {"ffn_gate.weight", "ffn_up.weight"}) {
                w.add_det_bf16_tensor(gp + half,
                                      {static_cast<uint64_t>(vcfg.hidden_size), static_cast<uint64_t>(vcfg.intermediate_size)}, seed,
                                      mat_scale);
            }
            add_bias(gp + "attn_qkv.bias", 3 * vcfg.hidden_size);
            add_bias(gp + "attn_out.bias", vcfg.hidden_size);
            w.add_det_bf16_tensor(
                gp + "ffn_down.weight",
                {static_cast<uint64_t>(vcfg.intermediate_size),
                 static_cast<uint64_t>(vcfg.hidden_size)},
                seed, mat_scale);
        }
        w.add_f32_tensor("v.post_ln.weight", {static_cast<uint64_t>(vcfg.hidden_size)},
                         std::vector<float>(static_cast<std::size_t>(vcfg.hidden_size), 1.0f));
        w.add_det_bf16_tensor("mm.1.weight",
                              {static_cast<uint64_t>(merge_in), static_cast<uint64_t>(llm_hidden)},
                              seed, 0.15f);
        w.add_det_bf16_tensor(
            "mm.2.weight",
            {static_cast<uint64_t>(llm_hidden), static_cast<uint64_t>(llm_hidden)}, seed, 0.2f);
        w.add_det_bf16_tensor("v.token_embd.img_start", {static_cast<uint64_t>(llm_hidden)}, seed, 0.1f);
        w.add_det_bf16_tensor("v.image_newline", {static_cast<uint64_t>(llm_hidden)}, seed, 0.1f);
        w.add_det_bf16_tensor("v.token_embd.img_end", {static_cast<uint64_t>(llm_hidden)}, seed, 0.1f);
        w.emit_tensors(32);
        w.write_to(mmproj_path);
    }

    {
        const checkpoint::Bundle file(mmproj_path);
        check_vision_tensors(file, vcfg, llm_hidden);
        VisionConfig other = vcfg;
        other.num_layers = 1;  // the file has more
        SEPPIA_TEST_THROWS(check_vision_tensors(file, other, llm_hidden), std::invalid_argument);
        other.num_layers = 3;  // the file has fewer
        SEPPIA_TEST_THROWS(check_vision_tensors(file, other, llm_hidden), std::invalid_argument);
        other = vcfg;
        other.intermediate_size = vcfg.intermediate_size * 2;
        SEPPIA_TEST_THROWS(check_vision_tensors(file, other, llm_hidden), std::invalid_argument);
    }
    gpu::Paths paths{};
    VisionEncoder enc_res(mmproj_path, vcfg, llm_hidden, ctx.facts, paths, ctx.stream.get(), true);
    VisionEncoder enc_stream(mmproj_path, vcfg, llm_hidden, ctx.facts, paths, ctx.stream.get(),
                             false);
    SEPPIA_TEST_CHECK(enc_res.is_resident());
    SEPPIA_TEST_CHECK(!enc_stream.is_resident());

    constexpr int k_img = 504;
    std::vector<uint8_t> rgb(static_cast<std::size_t>(k_img) * k_img * 3u);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
    }

    const std::vector<uint16_t> ref = enc_res.encode(rgb.data(), k_img, k_img);
    SEPPIA_TEST_EQ(ref.size(), static_cast<std::size_t>(12 * 13 + 2) * llm_hidden);
    int alive = 0;
    for (const uint16_t v : ref) {
        SEPPIA_TEST_CHECK(std::isfinite(bf16_to_f32(v)));
        alive += (v & 0x7FFF) != 0;
    }
    SEPPIA_TEST_CHECK(alive > static_cast<int>(ref.size()) / 2);
    cuda::DeviceBuffer work(enc_stream.work_bytes(k_img, k_img));
    const std::atomic<uint8_t> stop{1};
    SEPPIA_TEST_CHECK(enc_stream.encode(rgb.data(), k_img, k_img, DeviceSpan{work.data(), work.bytes()}, CancelToken{&stop}).empty());
    for (int iter = 0; iter < iters; ++iter) {
        // The memory is in use until just before, as the one of the long prompts is.
        CUDA_CHECK(cudaMemsetAsync(work.data(), 0xFF, work.bytes(), ctx.stream.get()));
        const DeviceSpan lent = iter % 2 == 0 ? DeviceSpan{work.data(), work.bytes()} : DeviceSpan{};
        const std::vector<uint16_t> got = enc_stream.encode(rgb.data(), k_img, k_img, lent);
        SEPPIA_TEST_EQ(got.size(), ref.size());
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) mismatches += got[i] != ref[i];
        if (mismatches > 0) std::fprintf(stderr, "deepseek streaming race iter=%d mismatches=%zu/%zu\n", iter, mismatches, ref.size());
        SEPPIA_TEST_EQ(mismatches, std::size_t{0});
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false;
    bool engram_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
        if (std::string_view(argv[i]) == "--engram") engram_only = true;
    }
    if (skip_without_gpu()) return 0;
    GpuContext ctx;
    test_deepseek_vision_streaming_vs_resident_busy_stream(ctx, 1);
    ctx.sync();
    VramScope vram;
    test_engram_gate_and_image_mask(ctx, fast);
    if (engram_only) {
        std::printf("[PASS] kernels_deepseek_engram_vision (Engram part)\n");
        return 0;
    }
    test_vit_2d_rope_aligner_and_geometry(ctx, 5, 14);   // 2 tiles of 64 patches, the last one not full
    test_vit_2d_rope_aligner_and_geometry(ctx, 11, 27);  // 5 tiles: three blocks per head, the last one half empty
    test_deepseek_vision_streaming_vs_resident_busy_stream(ctx, fast ? 1 : 4);
    ctx.sync();
    vram.check_clean("kernels_deepseek_engram_vision");
    std::printf("[PASS] kernels_deepseek_engram_vision\n");
    return 0;
}
