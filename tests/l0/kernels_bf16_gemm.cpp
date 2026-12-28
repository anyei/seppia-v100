#include "l0_quant_helpers.h"

#include "kernels/blas/blas.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;

namespace {

float bf16_value(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

// bf16_gemm against exact sums. Rows differ in size by many powers of two; some are zero, tiny, huge, or hold inf/nan.
// Rows below 2^-97 lose precision in the f16 path (the scale stops at 2^111); they only get a loose check.
bool run_case(std::mt19937& g, int m, int n, int k, bool y_f32) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> exponent(-20.0f, 20.0f);
    std::vector<uint16_t> x(static_cast<std::size_t>(m) * k), w(static_cast<std::size_t>(n) * k);
    for (int i = 0; i < m; ++i) {
        const int kind = i % 11;
        const float row = kind == 1 ? 0.0f : kind == 2 ? 1e-28f : kind == 6 ? 1e-36f : kind == 3 ? 1e35f : std::exp2f(exponent(g));
        for (int j = 0; j < k; ++j) {
            float v = normal(g) * row * (j % 97 == 5 ? 1e-4f : 1.0f);
            if (kind == 4 && j == k / 2) v = std::numeric_limits<float>::infinity();
            if (kind == 5 && j == k - 1) v = std::numeric_limits<float>::quiet_NaN();
            x[static_cast<std::size_t>(i) * k + j] = bf16_bits(v);
        }
    }
    for (int i = 0; i < n; ++i) {
        const float row = std::exp2f(exponent(g) * 0.1f);
        for (int j = 0; j < k; ++j) w[static_cast<std::size_t>(i) * k + j] = bf16_bits(normal(g) * row);
    }
    const std::size_t out_n = static_cast<std::size_t>(m) * n;
    DeviceArray<uint16_t> dx(x), dw(w);
    DeviceArray<uint32_t> dy(std::vector<uint32_t>(out_n, 0u));
    DeviceArray<uint8_t> ws(std::vector<uint8_t>(kernels::blas::k_default_workspace_bytes));
    kernels::blas::bf16_gemm(dx.get(), k, dw.get(), k, dy.get(), n, y_f32, m, n, k, ws.get(),
                             kernels::blas::k_default_workspace_bytes, nullptr);
    std::vector<uint32_t> raw(out_n);
    if (cudaMemcpy(raw.data(), dy.get(), out_n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    const auto got = [&](std::size_t i) {
        if (y_f32) {
            float f = 0.0f;
            std::memcpy(&f, &raw[i], 4);
            return f;
        }
        return bf16_value(reinterpret_cast<const uint16_t*>(raw.data())[i]);
    };
    double worst = 0.0, worst_tiny = 0.0;
    bool ok = true;
    for (int i = 0; i < m; i += (m > 300 ? 7 : 1)) {
        for (int j = 0; j < n; j += (j + 9 < n && n > 100 ? 9 : 1)) {
            const float y = got(static_cast<std::size_t>(i) * n + j);
            double sum = 0.0, sq = 0.0;
            for (int l = 0; l < k; ++l) {
                const double p = static_cast<double>(bf16_value(x[static_cast<std::size_t>(i) * k + l])) *
                                 bf16_value(w[static_cast<std::size_t>(j) * k + l]);
                sum += p;
                sq += p * p;
            }
            if (!std::isfinite(sum)) {
                ok &= !std::isfinite(y);
            } else {
                const double rounding = y_f32 ? 0.0 : std::fabs(sum) / 256.0;
                const double err = std::max(0.0, std::fabs(y - sum) - rounding);
                if (!std::isfinite(y) || (sq == 0.0 && y != 0.0f)) ok = false;
                double& bound = i % 11 == 6 ? worst_tiny : worst;
                if (sq > 0.0) bound = std::max(bound, err / std::sqrt(sq));
            }
        }
    }
    ok &= worst < 2e-5 && worst_tiny < 2e-2;
    std::printf("%s bf16_gemm m=%d n=%d k=%d %s worst=%.2e, tiny rows %.2e\n", ok ? "ok  " : "FAIL", m, n, k, y_f32 ? "f32" : "bf16",
                worst, worst_tiny);
    return ok;
}

}  // namespace

int main() {
    return seppia::test::run("kernels_bf16_gemm", [&] {
        GpuContext ctx;
        std::mt19937 g(20261225u);
        bool ok = true;
        for (bool f32 : {false, true}) {
            ok &= run_case(g, 128, 64, 64, f32);
            ok &= run_case(g, 129, 65, 72, f32);
            ok &= run_case(g, 300, 100, 24, f32);
            ok &= run_case(g, 61, 264, 1024, f32);
            ok &= run_case(g, 2048, 264, 512, f32);
            ok &= run_case(g, 520, 2048, 128, f32);
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
