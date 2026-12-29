#include "l0_common.h"

#include "core/graph.h"
#include "kernels/norm/mhc.h"
#include "kernels/norm/norm.h"

#include "core/cuda_check.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

using namespace seppia;
using namespace seppia::kernels::norm;
using namespace seppia::test::l0;

namespace {

void ref_compute_mixes_f64(const std::vector<float>& x, int tokens, int hidden, int hc,
                           const std::vector<float>& fn, const std::vector<float>& alpha,
                           const std::vector<float>& bias, int sinkhorn_iters, double rms_eps,
                           double hc_eps, std::vector<double>& pre_out,
                           std::vector<double>& post_out, std::vector<double>& comb_out) {
    const int flat = hc * hidden;
    const int n_out = 2 * hc + hc * hc;
    pre_out.assign(static_cast<std::size_t>(tokens) * hc, 0.0);
    post_out.assign(static_cast<std::size_t>(tokens) * hc, 0.0);
    comb_out.assign(static_cast<std::size_t>(tokens) * hc * hc, 0.0);

    for (int t = 0; t < tokens; ++t) {
        const float* xt = x.data() + static_cast<std::size_t>(t) * flat;
        double ss = 0.0;
        for (int i = 0; i < flat; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const double rstd = 1.0 / std::sqrt(ss / static_cast<double>(flat) + rms_eps);

        std::vector<double> raw(static_cast<std::size_t>(n_out), 0.0);
        for (int o = 0; o < n_out; ++o) {
            double dot = 0.0;
            const float* wrow = fn.data() + static_cast<std::size_t>(o) * flat;
            for (int i = 0; i < flat; ++i) {
                dot += static_cast<double>(xt[i]) * static_cast<double>(wrow[i]);
            }
            const double sc = alpha.empty() ? 1.0 : static_cast<double>(alpha[o]);
            const double bs = bias.empty() ? 0.0 : static_cast<double>(bias[o]);
            raw[static_cast<std::size_t>(o)] = dot * rstd * sc + bs;
        }

        for (int c = 0; c < hc; ++c) {
            const double zp = raw[static_cast<std::size_t>(c)];
            const double zq = raw[static_cast<std::size_t>(hc + c)];
            pre_out[static_cast<std::size_t>(t) * hc + c] = 1.0 / (1.0 + std::exp(-zp)) + hc_eps;
            post_out[static_cast<std::size_t>(t) * hc + c] = 2.0 / (1.0 + std::exp(-zq));
        }

        std::vector<double> mat(static_cast<std::size_t>(hc * hc), 0.0);
        for (int r = 0; r < hc; ++r) {
            double rmax = -1e300;
            for (int c = 0; c < hc; ++c) {
                rmax = std::max(rmax, raw[static_cast<std::size_t>(2 * hc + r * hc + c)]);
            }
            double rsum = 0.0;
            for (int c = 0; c < hc; ++c) {
                double e = std::exp(raw[static_cast<std::size_t>(2 * hc + r * hc + c)] - rmax);
                mat[static_cast<std::size_t>(r * hc + c)] = e;
                rsum += e;
            }
            for (int c = 0; c < hc; ++c) {
                mat[static_cast<std::size_t>(r * hc + c)] =
                    mat[static_cast<std::size_t>(r * hc + c)] / rsum + hc_eps;
            }
        }
        for (int c = 0; c < hc; ++c) {
            double csum = 0.0;
            for (int r = 0; r < hc; ++r) csum += mat[static_cast<std::size_t>(r * hc + c)];
            for (int r = 0; r < hc; ++r) mat[static_cast<std::size_t>(r * hc + c)] /= (csum + hc_eps);
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int r = 0; r < hc; ++r) {
                double rsum = 0.0;
                for (int c = 0; c < hc; ++c) rsum += mat[static_cast<std::size_t>(r * hc + c)];
                for (int c = 0; c < hc; ++c) {
                    mat[static_cast<std::size_t>(r * hc + c)] /= (rsum + hc_eps);
                }
            }
            for (int c = 0; c < hc; ++c) {
                double csum = 0.0;
                for (int r = 0; r < hc; ++r) csum += mat[static_cast<std::size_t>(r * hc + c)];
                for (int r = 0; r < hc; ++r) {
                    mat[static_cast<std::size_t>(r * hc + c)] /= (csum + hc_eps);
                }
            }
        }
        for (int k = 0; k < hc * hc; ++k) {
            comb_out[static_cast<std::size_t>(t) * hc * hc + k] = mat[static_cast<std::size_t>(k)];
        }
    }
}

void test_mhc_oracles_and_mutations(GpuContext& ctx, bool fast) {
    const int hidden = fast ? 256 : 5120;
    const int hc = 4;
    const int tokens = fast ? 3 : 8;
    const int flat = hc * hidden;
    const int n_out = 2 * hc + hc * hc;

    Rng rng(20260701ULL);
    std::vector<uint16_t> x_bf(static_cast<std::size_t>(tokens) * flat);
    std::vector<float> x_f32(x_bf.size());
    for (std::size_t i = 0; i < x_bf.size(); ++i) {
        const float v = static_cast<float>(rng.normal() * 0.5);
        x_bf[i] = f32_to_bf16(v);
        x_f32[i] = bf16_to_f32(x_bf[i]);
    }

    std::vector<uint16_t> fn_bf(static_cast<std::size_t>(n_out) * flat);
    std::vector<float> fn_f32(fn_bf.size());
    const double fn_scale = 1.0 / std::sqrt(static_cast<double>(flat));
    for (std::size_t i = 0; i < fn_bf.size(); ++i) {
        const float v = static_cast<float>(rng.normal() * fn_scale);
        fn_bf[i] = f32_to_bf16(v);
        fn_f32[i] = bf16_to_f32(fn_bf[i]);
    }
    std::vector<float> alpha(static_cast<std::size_t>(n_out));
    std::vector<float> bias(static_cast<std::size_t>(n_out));
    for (int i = 0; i < n_out; ++i) {
        alpha[static_cast<std::size_t>(i)] = static_cast<float>(0.5 + 0.5 * rng.uniform());
        bias[static_cast<std::size_t>(i)] = static_cast<float>(rng.normal() * 0.3);
    }

    std::vector<double> ref_pre, ref_post, ref_comb;
    ref_compute_mixes_f64(x_f32, tokens, hidden, hc, fn_f32, alpha, bias, 20, 1e-20, 1e-6,
                          ref_pre, ref_post, ref_comb);

    DeviceArray<uint16_t> x_dev(x_bf);
    DeviceArray<uint16_t> fn_dev(fn_bf);
    DeviceArray<float> alpha_dev(alpha);
    DeviceArray<float> bias_dev(bias);
    DeviceArray<float> pre_dev(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> post_dev(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> comb_dev(static_cast<std::size_t>(tokens) * hc * hc);
    DeviceArray<float> parts_dev(mhc::mix_scratch_floats(tokens, hc));

    const mhc::Params p{
        .hidden = hidden,
        .hc_count = hc,
        .sinkhorn_iters = 20,
        .rms_eps = 1e-20f,
        .sinkhorn_eps = 1e-6f,
    };

    mhc::compute_mixes(x_dev.get(), tokens, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                       pre_dev.get(), post_dev.get(), comb_dev.get(), parts_dev.get(), p, ctx.stream.get());
    ctx.sync();

    const auto got_pre = pre_dev.download();
    const auto got_post = post_dev.download();
    const auto got_comb = comb_dev.download();

    double max_err = 0.0;
    for (std::size_t i = 0; i < got_pre.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(got_pre[i]) - ref_pre[i]));
        max_err = std::max(max_err, std::abs(static_cast<double>(got_post[i]) - ref_post[i]));
    }
    for (std::size_t i = 0; i < got_comb.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(got_comb[i]) - ref_comb[i]));
    }
    SEPPIA_TEST_CHECK(max_err < 1e-4);

    {
        // The same with a matrix that bf16 cannot hold. Its rounding shows, so the f32 kernel must be nearer.
        std::vector<float> fine(fn_f32.size());
        for (std::size_t i = 0; i < fine.size(); ++i) fine[i] = fn_f32[i] * (1.0f + 0.003f * static_cast<float>(rng.uniform()));
        std::vector<double> r_pre, r_post, r_comb;
        ref_compute_mixes_f64(x_f32, tokens, hidden, hc, fine, alpha, bias, 20, 1e-20, 1e-6, r_pre, r_post, r_comb);
        DeviceArray<float> fine_dev(fine), pre2(pre_dev.count()), post2(post_dev.count()), comb2(comb_dev.count());
        mhc::Params pf = p;
        pf.fn_is_f32 = true;
        mhc::compute_mixes(x_dev.get(), tokens, fine_dev.get(), alpha_dev.get(), bias_dev.get(), pre2.get(), post2.get(),
                           comb2.get(), parts_dev.get(), pf, ctx.stream.get());
        ctx.sync();
        const auto a = pre2.download(), b = post2.download(), d = comb2.download();
        double err = 0.0, coarse = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            err = std::max({err, std::abs(a[i] - r_pre[i]), std::abs(b[i] - r_post[i])});
            coarse = std::max({coarse, std::abs(got_pre[i] - r_pre[i]), std::abs(got_post[i] - r_post[i])});
        }
        for (std::size_t i = 0; i < d.size(); ++i) err = std::max(err, std::abs(d[i] - r_comb[i]));
        std::printf("mhc f32 matrix: error %.2e, with the bf16 matrix %.2e\n", err, coarse);
        SEPPIA_TEST_CHECK(err < 1e-5 && coarse > 4.0 * err);
    }

    {   // Alone or among many tokens: the same bits.
        const int many = 50;
        std::vector<uint16_t> xs;
        for (int t = 0; t < many; ++t) xs.insert(xs.end(), x_bf.begin() + (t % tokens) * flat, x_bf.begin() + (t % tokens + 1) * flat);
        DeviceArray<uint16_t> xs_dev(xs);
        DeviceArray<float> pre_m(many * hc), post_m(many * hc), comb_m(many * hc * hc), parts_m(mhc::mix_scratch_floats(many, hc));
        mhc::compute_mixes(xs_dev.get(), many, fn_dev.get(), alpha_dev.get(), bias_dev.get(), pre_m.get(), post_m.get(), comb_m.get(),
                           parts_m.get(), p, ctx.stream.get());
        ctx.sync();
        const auto a = pre_m.download(), b = post_m.download(), d = comb_m.download();
        DeviceArray<float> pre_1(hc), post_1(hc), comb_1(hc * hc);
        for (int t = 0; t < tokens; ++t) {
            mhc::compute_mixes(x_dev.get() + static_cast<std::size_t>(t) * flat, 1, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                               pre_1.get(), post_1.get(), comb_1.get(), parts_dev.get(), p, ctx.stream.get());
            ctx.sync();
            const auto a1 = pre_1.download(), b1 = post_1.download(), d1 = comb_1.download();
            for (int copy = t; copy < many; copy += tokens) {
                SEPPIA_TEST_CHECK(std::equal(a1.begin(), a1.end(), a.begin() + copy * hc));
                SEPPIA_TEST_CHECK(std::equal(b1.begin(), b1.end(), b.begin() + copy * hc));
                SEPPIA_TEST_CHECK(std::equal(d1.begin(), d1.end(), d.begin() + copy * hc * hc));
            }
        }
    }

    for (int t = 0; t < tokens; ++t) {
        for (int r = 0; r < hc; ++r) {
            double rsum = 0.0;
            double csum = 0.0;
            for (int c = 0; c < hc; ++c) {
                rsum += got_comb[static_cast<std::size_t>(t * hc * hc + r * hc + c)];
                csum += got_comb[static_cast<std::size_t>(t * hc * hc + c * hc + r)];
            }
            SEPPIA_TEST_CHECK(std::abs(rsum - 1.0) < 1e-5);
            SEPPIA_TEST_CHECK(std::abs(csum - 1.0) < 1e-5);
        }
    }

    DeviceArray<uint16_t> pre_col_dev(static_cast<std::size_t>(tokens) * hidden);
    mhc::pre_collapse(x_dev.get(), pre_dev.get(), tokens, hidden, hc, pre_col_dev.get(),
                      ctx.stream.get());

    DeviceArray<uint16_t> mean_dev(static_cast<std::size_t>(tokens) * hidden);
    mhc::mean_streams(x_dev.get(), tokens, hidden, hc, mean_dev.get(), ctx.stream.get());

    std::vector<uint16_t> sub_bf(static_cast<std::size_t>(tokens) * hidden);
    std::vector<float> sub_f32(sub_bf.size());
    for (std::size_t i = 0; i < sub_bf.size(); ++i) {
        const float v = static_cast<float>(rng.normal() * 0.25);
        sub_bf[i] = f32_to_bf16(v);
        sub_f32[i] = bf16_to_f32(sub_bf[i]);
    }
    DeviceArray<uint16_t> sub_dev(sub_bf);

    std::vector<float> asym_comb(static_cast<std::size_t>(tokens) * hc * hc, 0.0f);
    for (int t = 0; t < tokens; ++t) {
        const float m[16] = {
            0.05f, 0.70f, 0.15f, 0.10f,
            0.10f, 0.05f, 0.75f, 0.10f,
            0.15f, 0.10f, 0.05f, 0.70f,
            0.70f, 0.15f, 0.05f, 0.10f,
        };
        std::memcpy(asym_comb.data() + static_cast<std::size_t>(t) * 16, m, sizeof(m));
    }
    DeviceArray<float> asym_comb_dev(asym_comb);
    DeviceArray<uint16_t> post_out_dev(static_cast<std::size_t>(tokens) * flat);
    mhc::post_expand(sub_dev.get(), x_dev.get(), post_dev.get(), asym_comb_dev.get(), tokens,
                     hidden, hc, post_out_dev.get(), ctx.stream.get());
    ctx.sync();

    const auto got_post_out = post_out_dev.download();
    {   // One kernel for expand, collapse and norm: the same bits as one by one, with and without the experts' part to add.
        const std::size_t cells = static_cast<std::size_t>(tokens) * hidden;
        std::vector<float> f32(cells), weight(static_cast<std::size_t>(hidden));
        for (float& v : f32) v = static_cast<float>(rng.normal());
        for (float& v : weight) v = static_cast<float>(1.0 + 0.3 * rng.normal());
        DeviceArray<float> f32_dev(f32), weight_dev(weight);
        DeviceArray<uint16_t> sum_dev(cells), out_a(cells * hc), out_b(cells * hc), col(cells), norm_a(cells), norm_b(cells);
        const auto bf16 = [](DeviceArray<uint16_t>& a) { return reinterpret_cast<__nv_bfloat16*>(a.get()); };
        SEPPIA_TEST_CHECK(mhc::can_expand_to_norm(tokens, hidden, hc));
        for (const bool with_f32 : {false, true}) {
            uint16_t* sub = sub_dev.get();
            if (with_f32) {
                kernels::norm::f32_to_bf16(f32_dev.get(), bf16(sum_dev), cells, ctx.stream.get());
                kernels::norm::add_inplace(bf16(sum_dev), bf16(sub_dev), cells, ctx.stream.get());
                sub = sum_dev.get();
            }
            mhc::post_expand(sub, x_dev.get(), post_dev.get(), asym_comb_dev.get(), tokens, hidden, hc, out_a.get(), ctx.stream.get());
            mhc::pre_collapse(out_a.get(), pre_dev.get(), tokens, hidden, hc, col.get(), ctx.stream.get());
            kernels::norm::rms_norm(bf16(col), weight_dev.get(), tokens, hidden, 1e-6f, bf16(norm_a), ctx.stream.get());
            mhc::expand_to_norm({.sub_f32 = with_f32 ? f32_dev.get() : nullptr, .sub_bf16 = sub_dev.get(), .res_bf16 = x_dev.get(),
                                 .post_mix = post_dev.get(), .comb = asym_comb_dev.get(), .pre_mix = pre_dev.get(), .norm_w = weight_dev.get(),
                                 .out_bf16 = out_b.get(), .norm_out_bf16 = norm_b.get(), .eps = 1e-6f, .tokens = tokens, .hidden = hidden},
                                ctx.stream.get());
            ctx.sync();
            SEPPIA_TEST_CHECK(out_a.download() == out_b.download());
            SEPPIA_TEST_CHECK(norm_a.download() == norm_b.download());
        }
    }
    {   // What the next half sees of the streams alone: collapse(expand) without `sub`.
        DeviceArray<uint16_t> carried(static_cast<std::size_t>(tokens) * hidden);
        mhc::pre_collapse_carried(x_dev.get(), asym_comb_dev.get(), pre_dev.get(), tokens, hidden, hc, carried.get(), ctx.stream.get());
        ctx.sync();
        const auto got = carried.download();
        double err = 0.0, err_transposed = 0.0;
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < hidden; ++d) {
                double ref = 0.0, ref_t = 0.0;
                for (int r = 0; r < hc; ++r) {
                    const double x = x_f32[static_cast<std::size_t>((t * hc + r) * hidden + d)];
                    for (int c = 0; c < hc; ++c) {
                        const double pre = got_pre[static_cast<std::size_t>(t * hc + c)];
                        ref += pre * asym_comb[static_cast<std::size_t>(t * 16 + r * hc + c)] * x;
                        ref_t += pre * asym_comb[static_cast<std::size_t>(t * 16 + c * hc + r)] * x;
                    }
                }
                const double v = bf16_to_f32(got[static_cast<std::size_t>(t * hidden + d)]);
                err = std::max(err, std::abs(v - ref));
                err_transposed = std::max(err_transposed, std::abs(v - ref_t));
            }
        }
        std::printf("  carried: error %.2e, with swapped mixes %.2e\n", err, err_transposed);
        SEPPIA_TEST_CHECK(err < 2e-2);
        SEPPIA_TEST_CHECK(err_transposed > 5.0 * err);
    }
    double err_right = 0.0;
    double err_transposed = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < hidden; ++d) {
                double ref_rc = static_cast<double>(got_post[static_cast<std::size_t>(t * hc + c)]) *
                                static_cast<double>(sub_f32[static_cast<std::size_t>(t * hidden + d)]);
                double ref_cr = ref_rc;
                for (int r = 0; r < hc; ++r) {
                    const double rv =
                        static_cast<double>(x_f32[static_cast<std::size_t>((t * hc + r) * hidden + d)]);
                    ref_rc += static_cast<double>(asym_comb[static_cast<std::size_t>(t * 16 + r * hc + c)]) * rv;
                    ref_cr += static_cast<double>(asym_comb[static_cast<std::size_t>(t * 16 + c * hc + r)]) * rv;
                }
                const double got =
                    static_cast<double>(bf16_to_f32(got_post_out[static_cast<std::size_t>((t * hc + c) * hidden + d)]));
                err_right = std::max(err_right, std::abs(got - ref_rc));
                err_transposed = std::max(err_transposed, std::abs(got - ref_cr));
            }
        }
    }
    SEPPIA_TEST_CHECK(err_right < 0.05);
    SEPPIA_TEST_CHECK(err_transposed > 0.25);

    std::vector<float> init_pre = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> shifted_pre = {0.1f, 0.2f, 0.3f, 0.4f};
    DeviceArray<float> init_pre_dev(init_pre);
    DeviceArray<float> shifted_pre_dev(shifted_pre);
    DeviceArray<uint16_t> out_init_dev(static_cast<std::size_t>(hidden));
    DeviceArray<uint16_t> out_shift_dev(static_cast<std::size_t>(hidden));
    mhc::pre_collapse(x_dev.get(), init_pre_dev.get(), 1, hidden, hc, out_init_dev.get(),
                      ctx.stream.get());
    mhc::pre_collapse(x_dev.get(), shifted_pre_dev.get(), 1, hidden, hc, out_shift_dev.get(),
                      ctx.stream.get());
    ctx.sync();
    const auto v_init = out_init_dev.download();
    const auto v_shift = out_shift_dev.download();
    double diff_shift = 0.0;
    for (int d = 0; d < hidden; ++d) {
        diff_shift += std::abs(bf16_to_f32(v_init[static_cast<std::size_t>(d)]) -
                               bf16_to_f32(v_shift[static_cast<std::size_t>(d)]));
    }
    SEPPIA_TEST_CHECK(diff_shift > 1.0);

    mhc::compute_mixes(x_dev.get(), 0, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                       pre_dev.get(), post_dev.get(), comb_dev.get(), parts_dev.get(), p, ctx.stream.get());
    mhc::pre_collapse(x_dev.get(), pre_dev.get(), 0, hidden, hc, pre_col_dev.get(), ctx.stream.get());
    mhc::post_expand(sub_dev.get(), x_dev.get(), post_dev.get(), comb_dev.get(), 0, hidden, hc,
                     post_out_dev.get(), ctx.stream.get());
    mhc::mean_streams(x_dev.get(), 0, hidden, hc, mean_dev.get(), ctx.stream.get());
    ctx.sync();

    DeviceArray<float> pre_g(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> post_g(static_cast<std::size_t>(tokens) * hc);
    DeviceArray<float> comb_g(static_cast<std::size_t>(tokens) * hc * hc);
    cuda::Graph g;
    g.capture(ctx.stream.get(), [&]() {
        mhc::compute_mixes(x_dev.get(), tokens, fn_dev.get(), alpha_dev.get(), bias_dev.get(),
                           pre_g.get(), post_g.get(), comb_g.get(), parts_dev.get(), p, ctx.stream.get());
    });
    g.instantiate(ctx.stream.get());
    g.launch(ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(pre_g.download() == got_pre);
    SEPPIA_TEST_CHECK(post_g.download() == got_post);
    SEPPIA_TEST_CHECK(comb_g.download() == got_comb);
}

void time_mixes(GpuContext& ctx) {
    const int hidden = 5120, hc = 4, most = 256;
    DeviceArray<uint16_t> x(static_cast<std::size_t>(most) * hc * hidden);
    DeviceArray<float> fn(static_cast<std::size_t>(24) * hc * hidden), pre(most * hc), post(most * hc), comb(most * hc * hc);
    DeviceArray<float> parts(mhc::mix_scratch_floats(most, hc));
    CUDA_CHECK(cudaMemsetAsync(x.get(), 0x3c, x.count() * 2, ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(fn.get(), 0x3c, fn.count() * 4, ctx.stream.get()));
    mhc::Params p{};
    p.fn_is_f32 = true;
    for (const int n : {1, 2, 4, 8, 32, 256}) {
        double t0 = 0.0;
        for (int i = 0; i < 220; ++i) {
            if (i == 20) {
                ctx.sync();
                t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            }
            mhc::compute_mixes(x.get(), n, fn.get(), nullptr, nullptr, pre.get(), post.get(), comb.get(), parts.get(), p, ctx.stream.get());
        }
        ctx.sync();
        const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        std::printf("  %3d tokens: %.1f us\n", n, (t1 - t0) / 200 * 1e6);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool fast = false, is_timed = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--fast") fast = true;
        if (std::string_view(argv[i]) == "--time") is_timed = true;
    }
    if (skip_without_gpu()) return 0;
    GpuContext ctx;
    if (is_timed) {
        time_mixes(ctx);
        return 0;
    }
    VramScope vram;
    test_mhc_oracles_and_mutations(ctx, fast);
    vram.check_clean("kernels_mhc");
    std::printf("[PASS] kernels_mhc\n");
    return 0;
}
