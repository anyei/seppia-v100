#include "l0_common.h"
#include "l0_quant_helpers.h"

#include "kernels/dense/dense.h"
#include "kernels/dense/q8_gemm_sm70.h"
#include "kernels/moe/moe.h"
#include "nn/linear.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <vector>

// Q8_0 matrices on the V100's own tensor cores, against exact sums of the stored weights.
using namespace seppia;
using namespace seppia::test::l0;

namespace {

struct Matrix {
    std::vector<uint8_t> raw;
    std::vector<double> val;
};
Matrix make(Rng& rng, int rows, int cols) {
    Matrix m;
    const int blocks = cols / 32;
    const std::size_t elems = static_cast<std::size_t>(rows) * cols;  // first the values, then the scales
    m.raw.resize(elems / 32u * 34u);
    m.val.resize(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const std::size_t block = static_cast<std::size_t>(r) * blocks + b;
            const uint16_t d = f32_to_f16(static_cast<float>(std::exp2(rng.uniform(-14.0, -6.0))));
            std::memcpy(m.raw.data() + elems + block * 2, &d, 2);
            for (int i = 0; i < 32; ++i) {
                const int v = std::clamp(static_cast<int>(std::lround(rng.normal() * 40.0)), -128, 127);
                m.raw[block * 32 + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
                m.val[static_cast<std::size_t>(r) * cols + b * 32 + i] = static_cast<double>(f16_to_f32(d)) * v;
            }
        }
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return 0;
    const bool time = argc > 1 && std::string_view(argv[1]) == "--time";
    GpuContext ctx;
    gpu::Facts facts{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&facts.cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    Rng rng(99);
    struct Case { int m, n, k; };
    for (const Case& c : {Case{70, 128, 256}, Case{256, 640, 1536}, Case{33, 384, 2304}, Case{1, 128, 512},
                          Case{70, 224, 256}, Case{33, 392, 2304}, Case{5, 18528, 512}}) {
        const Matrix w = make(rng, c.n, c.k);
        std::vector<uint16_t> x(static_cast<std::size_t>(c.m) * c.k);
        for (int r = 0; r < c.m; ++r) {
            const double s = std::exp2(rng.uniform(-12.0, 12.0));
            for (int i = 0; i < c.k; ++i) x[static_cast<std::size_t>(r) * c.k + i] = f32_to_bf16(static_cast<float>(rng.normal() * s));
        }
        DeviceArray<uint8_t> w_dev(w.raw);
        DeviceArray<uint16_t> x_dev(x), f_dev(x.size()), y(static_cast<std::size_t>(c.m) * c.n), y1(static_cast<std::size_t>(c.n));
        DeviceArray<float> s_dev(static_cast<std::size_t>(c.m));
        weights::Dense d{};
        d.format = weights::DenseFormat::q8_0;
        d.data = w_dev.get();
        d.scales = w_dev.get() + static_cast<std::size_t>(c.n) * c.k;
        d.rows = c.n;
        d.cols = c.k;
        if (!kernels::dense::q8_gemm_sm70_supported(d, facts)) {
            std::printf("[SKIP] kernels_dense_q8_sm70: not for this card\n");
            return 0;
        }
        kernels::moe::quantize_f16(x_dev.get(), c.m, c.k, f_dev.get(), s_dev.get(), ctx.stream.get());
        kernels::dense::q8_gemm_sm70(f_dev.get(), s_dev.get(), c.m, d, y.get(), c.n, ctx.stream.get());
        kernels::dense::q8_gemm_sm70(f_dev.get() + static_cast<std::size_t>(c.m - 1) * c.k, s_dev.get() + c.m - 1, 1, d, y1.get(), c.n, ctx.stream.get());
        ctx.sync();
        const auto got = y.download(), alone = y1.download();
        double worst = 0.0;
        for (int r = 0; r < c.m; ++r) {
            double err = 0.0, all = 0.0;
            for (int j = 0; j < c.n; ++j) {
                double e = 0.0;
                for (int i = 0; i < c.k; ++i) e += w.val[static_cast<std::size_t>(j) * c.k + i] * bf16_to_f32(x[static_cast<std::size_t>(r) * c.k + i]);
                const double g = bf16_to_f32(got[static_cast<std::size_t>(r) * c.n + j]);
                err += (g - e) * (g - e);
                all += e * e;
            }
            worst = std::max(worst, std::sqrt(err / all));
        }
        const bool same = std::equal(alone.begin(), alone.end(), got.end() - c.n);
        std::printf("  %d rows, %d x %d: worst error of a row %.2e, alone same bits: %d\n", c.m, c.k, c.n, worst, same ? 1 : 0);
        SEPPIA_TEST_CHECK(worst < 3e-3);
        SEPPIA_TEST_CHECK(same);
    }
    // The same from tiles, all their formats. A row alone, in a part and in the whole has the same bits.
    using F = weights::DenseFormat;
    for (const F fmt : {F::q8_0, F::q3_k, F::q4_k, F::q5_k, F::q6_k, F::iq4_nl, F::iq4_xs}) {
        for (const Case& c : {Case{70, 128, 256}, Case{600, 640, 1280}, Case{33, 1408, 2304}}) {
            const DenseMat raw = make_dense(rng, c.n, c.k, fmt, 0.04);
            const weights::Dense rw = raw.desc();
            DeviceArray<uint8_t> tiles(kernels::dense::s8tc_matrix_bytes(fmt, c.n, c.k));
            kernels::dense::repack_to_s8tc(rw.data, fmt, c.n, c.k, tiles.get(), ctx.stream.get());
            weights::Dense d = rw;
            d.data = tiles.get();
            d.scales = nullptr;
            d.layout = weights::DenseLayout::s8tc_16x32;
            SEPPIA_TEST_CHECK(kernels::dense::q8_gemm_sm70_supported(d, facts));
            std::vector<float> x(static_cast<std::size_t>(c.m) * c.k);
            for (int r = 0; r < c.m; ++r) {
                const double s = std::exp2(rng.uniform(-12.0, 12.0));
                for (int i = 0; i < c.k; ++i) x[static_cast<std::size_t>(r) * c.k + i] = bf16_to_f32(f32_to_bf16(static_cast<float>(rng.normal() * s)));
            }
            DeviceArray<uint16_t> x_dev(to_bf16(x)), f_dev(x.size()), y(static_cast<std::size_t>(c.m) * c.n), part(static_cast<std::size_t>(c.m) * c.n);
            DeviceArray<float> s_dev(static_cast<std::size_t>(c.m));
            const auto run = [&](int first, int m, uint16_t* to) {
                kernels::moe::quantize_f16(x_dev.get() + static_cast<std::size_t>(first) * c.k, m, c.k, f_dev.get(), s_dev.get(), ctx.stream.get());
                kernels::dense::q8_gemm_sm70(f_dev.get(), s_dev.get(), m, d, to, c.n, ctx.stream.get());
            };
            run(0, c.m, y.get());
            for (int at = 0, m = 1; at < c.m; at += m, m = std::min(c.m - at, m * 3 + 1)) run(at, m, part.get() + static_cast<std::size_t>(at) * c.n);
            ctx.sync();
            const auto got = y.download();
            const bool same = got == part.download();
            double worst = 0.0;
            for (int r = 0; r < c.m; r += std::max(1, c.m / 20)) {
                double err = 0.0, all = 0.0;
                for (int j = 0; j < c.n; ++j) {
                    const double e = raw.dot(j, &x[static_cast<std::size_t>(r) * c.k]), g = bf16_to_f32(got[static_cast<std::size_t>(r) * c.n + j]);
                    err += (g - e) * (g - e);
                    all += e * e;
                }
                worst = std::max(worst, std::sqrt(err / all));
            }
            std::printf("  tiles %s, %d rows, %d x %d: worst error of a row %.2e, same bits in parts: %d\n", std::string(weights::name_of(fmt)).c_str(), c.m, c.k,
                        c.n, worst, same ? 1 : 0);
            SEPPIA_TEST_CHECK(worst < 3e-3);
            SEPPIA_TEST_CHECK(same);
        }
    }
    {  // Through nn::Linear: scratch as measured, int8 activations made for other matrices, a wider output, odd rows.
        const int m = 600, n = 640, k = 1280;
        const DenseMat raw = make_dense(rng, n, k, F::q4_k, 0.04);
        DeviceArray<uint8_t> tiles(kernels::dense::s8tc_matrix_bytes(F::q4_k, n, k));
        kernels::dense::repack_to_s8tc(raw.desc().data, F::q4_k, n, k, tiles.get(), ctx.stream.get());
        nn::Linear lin{};
        lin.w = raw.desc();
        lin.w.data = tiles.get();
        lin.w.scales = nullptr;
        lin.w.layout = weights::DenseLayout::s8tc_16x32;
        const gpu::Paths paths{};
        lin.facts = &facts;
        lin.paths = &paths;
        std::vector<uint16_t> x(static_cast<std::size_t>(m) * k);
        for (uint16_t& e : x) e = f32_to_bf16(static_cast<float>(rng.normal()));
        std::fill_n(x.begin() + 5 * k, k, uint16_t{0});
        x[static_cast<std::size_t>(9) * k + 3] = 0x7FC0u;  // not a number: the whole row must show it
        DeviceArray<uint16_t> x_dev(x), f_dev(x.size()), y(static_cast<std::size_t>(m) * (n + 8));
        DeviceArray<float> s_dev(static_cast<std::size_t>(m));
        y.zero();
        kernels::moe::quantize_f16(x_dev.get(), m, k, f_dev.get(), s_dev.get(), ctx.stream.get());
        kernels::dense::q8_gemm_sm70(f_dev.get(), s_dev.get(), m, lin.w, y.get(), n + 8, ctx.stream.get());
        ctx.sync();
        const auto wide = y.download();
        const nn::Tensor<const __nv_bfloat16> xt{reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, k};
        SEPPIA_TEST_CHECK(nn::pick_linear_path(lin.w, m, facts, paths) == nn::LinearPath::q8_tc);
        SEPPIA_TEST_CHECK(nn::pick_linear_path(lin.w, 33, facts, paths) == nn::LinearPath::q8_tc);
        SEPPIA_TEST_CHECK(nn::pick_linear_path(lin.w, 9, facts, paths) == nn::pick_linear_path(lin.w, 32, facts, paths));
        SEPPIA_TEST_CHECK(!nn::supports_fused_quant_act(lin.w, m, nn::QuantActKind::q8_tc, facts, paths));
        for (const bool foreign : {false, true}) {
            nn::QuantAct act{};
            act.kind = nn::QuantActKind::q8_tc;
            act.data = x_dev.get();  // must not be read
            act.scales = x_dev.get();
            act.rows = m;
            act.cols = k;
            nn::Ctx mc = nn::Ctx::measure();
            (void)lin(mc, {nullptr, m, k}, foreign ? &act : nullptr);
            DeviceArray<uint8_t> mem(mc.peak_bytes);
            nn::Ctx c = nn::Ctx::over(mem.get(), mc.peak_bytes, ctx.stream.get());
            const auto out = lin(c, xt, foreign ? &act : nullptr);
            std::vector<uint16_t> got(static_cast<std::size_t>(m) * n);
            ctx.sync();
            CUDA_CHECK(cudaMemcpy(got.data(), out.data, got.size() * 2, cudaMemcpyDeviceToHost));
            int differ = 0, bad = 0;
            for (int r = 0; r < m; ++r) {
                for (int j = 0; j < n + 8; ++j) {
                    const uint16_t e = wide[static_cast<std::size_t>(r) * (n + 8) + j];
                    if (j >= n) differ += e != 0;
                    else if (r == 9) bad += !std::isfinite(bf16_to_f32(e)) && !std::isfinite(bf16_to_f32(got[static_cast<std::size_t>(r) * n + j]));
                    else differ += e != got[static_cast<std::size_t>(r) * n + j] || (r == 5 && bf16_to_f32(e) != 0.0f);
                }
            }
            std::printf("  through nn::Linear, int8 activations of others: %d, differences %d, not finite %d of %d\n", foreign, differ, bad, n);
            SEPPIA_TEST_CHECK(differ == 0 && bad == n);
        }
    }
    if (time) {
        gpu::Paths paths{};
        for (const Case& c : {Case{1, 32768, 1280}, Case{1, 5120, 8192}, Case{1, 2304, 5120}, Case{1, 1280, 5120}}) {
            DeviceArray<uint8_t> w_dev(std::vector<uint8_t>(static_cast<std::size_t>(c.n) * (c.k / 32) * 34u, 0u));
            DeviceArray<uint16_t> x_dev(static_cast<std::size_t>(8) * c.k), y(static_cast<std::size_t>(8) * c.n);
            weights::Dense d{};
            d.format = weights::DenseFormat::q8_0;
            d.data = w_dev.get();
            d.scales = w_dev.get() + static_cast<std::size_t>(c.n) * c.k;
            d.rows = c.n;
            d.cols = c.k;
            std::printf("  one matrix of %d x %d, 1 to 8 tokens, us:", c.k, c.n);
            for (int m = 1; m <= 8; ++m) {
                double t0 = 0.0;
                for (int i = 0; i < 220; ++i) {
                    if (i == 20) {
                        ctx.sync();
                        t0 = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
                    }
                    kernels::dense::gemv_bf16(x_dev.get(), m, c.k, d, y.get(), facts, paths, ctx.stream.get());
                }
                ctx.sync();
                std::printf(" %.0f", (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0) / 200);
            }
            std::printf("\n");
        }
        for (const Case& c : {Case{256, 5120, 8192}, Case{256, 32768, 1536}, Case{256, 2304, 5120}, Case{256, 1536, 5120}, Case{256, 512, 5120}}) {
            DeviceArray<uint8_t> w_dev(std::vector<uint8_t>(static_cast<std::size_t>(c.n) * (c.k / 32) * 34u, 0u));
            DeviceArray<uint16_t> x_dev(static_cast<std::size_t>(c.m) * c.k), f_dev(static_cast<std::size_t>(c.m) * c.k), y(static_cast<std::size_t>(c.m) * c.n);
            DeviceArray<int8_t> i8(static_cast<std::size_t>(c.m) * c.k);
            DeviceArray<float> s_dev(static_cast<std::size_t>(c.m) * (c.k / 32));
            weights::Dense d{};
            d.format = weights::DenseFormat::q8_0;
            d.data = w_dev.get();
            d.scales = w_dev.get() + static_cast<std::size_t>(c.n) * c.k;
            d.rows = c.n;
            d.cols = c.k;
            const auto ms = [&](auto&& f) {
                f();
                ctx.sync();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 40; ++i) f();
                ctx.sync();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 40;
            };
            const double t = ms([&] {
                kernels::moe::quantize_f16(x_dev.get(), c.m, c.k, f_dev.get(), s_dev.get(), ctx.stream.get());
                kernels::dense::q8_gemm_sm70(f_dev.get(), s_dev.get(), c.m, d, y.get(), c.n, ctx.stream.get());
            });
            const double old = ms([&] {
                kernels::dense::quantize_act_q8_tc(x_dev.get(), c.m, c.k, i8.get(), s_dev.get(), ctx.stream.get());
                kernels::dense::q8_tc_gemm({.x_i8 = i8.get(), .x_d = s_dev.get(), .w = &d, .y_bf16 = y.get(), .ldy = c.n, .m = c.m}, facts, ctx.stream.get());
            });
            std::printf("  %d rows, %d x %d: %.3f ms (%.1f TMAC/s), emulated int8 %.3f ms\n", c.m, c.k, c.n, t, 1e-9 * c.m * c.n * c.k / t, old);
        }
    }
    std::printf("kernels_dense_q8_sm70: PASS\n");
    return 0;
}
