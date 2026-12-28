#include "l0_common.h"
#include "l0_quant_helpers.h"

#include "kernels/moe/moe.h"
#include "nn/moe.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// MXFP4 experts on the V100's f16 tensor cores, against f64, and the same bits for a pair in any grouping.
namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;

double value(uint8_t scale, int code) {
    constexpr double k[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return std::ldexp((code & 8) != 0 ? -k[code & 7] : k[code & 7], scale - 127);
}
double weight(const uint8_t* row, int c) {
    const uint8_t* const b = row + c / 32 * 17;
    const uint8_t v = b[1 + c % 16];
    return value(b[0], c % 32 < 16 ? v & 15 : v >> 4);
}

struct Lists {
    std::vector<moe::TileDesc> tiles;
    std::vector<int32_t> token, dst;
};

bool run(const GpuContext& ctx, int hidden, int inter, int low, int high, bool time) {
    LockGen gen(0x33C0DEULL + static_cast<uint64_t>(hidden) * 7u + static_cast<uint64_t>(inter));
    const int experts = 6;
    const std::size_t row13 = static_cast<std::size_t>(hidden / 32) * 17, row2 = static_cast<std::size_t>(inter / 32) * 17;
    std::vector<uint8_t> w13(row13 * 2 * inter * experts), w2(row2 * hidden * experts);
    for (auto* w : {&w13, &w2}) {
        for (std::size_t i = 0; i < w->size(); ++i) {
            (*w)[i] = static_cast<uint8_t>(i % 17 == 0 ? low + static_cast<int>(gen.next() % static_cast<unsigned>(high - low + 1)) : gen.next());
        }
    }
    DeviceArray<uint8_t> d_w13(w13), d_w2(w2);
    kernels::Expert ex{};
    ex.w13 = d_w13.get();
    ex.w2 = d_w2.get();
    ex.w13_format = ex.w2_format = kernels::ExpertFormat::mxfp4;
    ex.gate_up = kernels::GateUpLayout::split;
    moe::Shape sh{};
    sh.hidden = hidden;
    sh.inter = inter;
    sh.experts = experts;
    sh.top_k = 2;
    sh.act = moe::MoeAct::swiglu;
    sh.swiglu_limit = 10.0f;
    const moe::LaunchPolicy pol = nn::moe_policy(ctx.facts, ctx.paths);
    if (!moe::wgemm_mx_sm70_supported(ex, pol, sh)) return pol.cc >= 80 || pol.cc < 70;

    const int rows = time ? 2048 : 140;
    auto xf = gen.vec_bf16(static_cast<std::size_t>(rows) * hidden, 0.05f / std::sqrt(static_cast<float>(hidden)) * std::ldexp(1.0f, 127 - high));
    std::vector<uint16_t> xb(xf.size());
    for (std::size_t i = 0; i < xf.size(); ++i) xb[i] = f32_to_bf16(xf[i]);
    DeviceArray<uint16_t> d_x(xb), d_xq(xb.size());
    DeviceArray<float> d_xs(static_cast<std::size_t>(rows));
    const auto stream = ctx.stream.get();
    moe::quantize_f16(d_x.get(), rows, hidden, d_xq.get(), d_xs.get(), stream);

    std::vector<uint16_t> act_got;
    const auto go = [&](const Lists& l) {
        const std::size_t pairs = l.token.size();
        DeviceArray<moe::TileDesc> tiles(l.tiles);
        DeviceArray<int32_t> token(l.token), dst(l.dst);
        DeviceArray<uint16_t> act(pairs * inter), actq(pairs * inter);
        DeviceArray<float> acts(pairs), out(pairs * hidden);
        act.poison_nan(stream);
        out.poison_nan(stream);
        moe::RouteWork w{};
        w.shape = sh;
        w.tiles = tiles.get();
        w.pair_token = token.get();
        w.pair_dst = dst.get();
        const int n = static_cast<int>(l.tiles.size());
        const auto all = [&] {
            moe::wgemm_gate_up_mx_sm70(ex, d_xq.get(), d_xs.get(), w, n, act.get(), pol, stream);
            moe::quantize_f16(act.get(), static_cast<int>(pairs), inter, actq.get(), acts.get(), stream);
            moe::wgemm_down_mx_sm70(ex, actq.get(), acts.get(), w, n, out.get(), pol, stream);
        };
        all();
        ctx.sync();
        if (time) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 10; ++i) all();
            ctx.sync();
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 10;
            std::printf("  %d x %d: %zu pairs in %d tiles, %.2f ms, %.0f thousand pairs/s\n", hidden, inter, pairs, n, s * 1e3, static_cast<double>(pairs) / s / 1e3);
        }
        act_got = act.download();
        return out.download();
    };

    if (time) {
        for (const int size : {8, 32, 64, 128}) {
            Lists l;
            for (int p = 0; p < 2048; ++p) {
                if (p % size == 0) l.tiles.push_back({(p / size) % experts, p, size, 0});
                l.token.push_back((p * 37) % rows);
                l.dst.push_back(p);
            }
            (void)go(l);
        }
        return true;
    }

    // Groups of every kind of size; the destinations in another order.
    Lists l;
    for (const int size : {1, 7, 8, 9, 64, 65, 130}) {
        l.tiles.push_back({static_cast<int32_t>(l.tiles.size()) % experts, static_cast<int32_t>(l.token.size()), size, 0});
        for (int i = 0; i < size; ++i) l.token.push_back(static_cast<int32_t>(gen.next() % static_cast<unsigned>(rows)));
    }
    const int pairs = static_cast<int>(l.token.size());
    for (int p = 0; p < pairs; ++p) l.dst.push_back((p * 5 + 3) % pairs);
    SEPPIA_TEST_CHECK(pairs % 5 != 0);
    const std::vector<float> got = go(l);
    const std::vector<uint16_t> got_act = act_got;

    double worst_act = 0.0, worst = 0.0;
    for (std::size_t t = 0; t < l.tiles.size(); ++t) {
        const auto& tile = l.tiles[t];
        const uint8_t* const g = w13.data() + row13 * 2 * inter * tile.expert;
        const uint8_t* const d = w2.data() + row2 * hidden * tile.expert;
        for (const int i : {0, tile.pairs / 2, tile.pairs - 1}) {
            const auto p = static_cast<std::size_t>(tile.pair_begin + i);
            const float* const x = xf.data() + static_cast<std::size_t>(l.token[p]) * hidden;
            double en = 0.0, sum = 0.0;
            std::vector<double> a(static_cast<std::size_t>(inter));
            for (int r = 0; r < inter; ++r) {
                double gate = 0.0, up = 0.0;
                for (int c = 0; c < hidden; ++c) {
                    gate += weight(g + row13 * r, c) * x[c];
                    up += weight(g + row13 * (inter + r), c) * x[c];
                }
                const double lim = sh.swiglu_limit;
                const double ref = silu_f64(std::min(gate, lim)) * std::clamp(up, -lim, lim);
                const double have = bf16_to_f32(got_act[p * inter + r]);
                a[static_cast<std::size_t>(r)] = have;  // the second product is checked by itself
                en += (have - ref) * (have - ref);
                sum += ref * ref;
            }
            worst_act = std::max(worst_act, std::sqrt(en / sum));
            en = sum = 0.0;
            for (int r = 0; r < hidden; ++r) {
                double y = 0.0;
                for (int c = 0; c < inter; ++c) y += weight(d + row2 * r, c) * a[static_cast<std::size_t>(c)];
                const double e = got[static_cast<std::size_t>(l.dst[p]) * hidden + r] - y;
                en += e * e;
                sum += y * y;
            }
            worst = std::max(worst, std::sqrt(en / sum));
        }
    }

    // Every pair by itself.
    Lists one = l;
    one.tiles.clear();
    for (const auto& t : l.tiles) {
        for (int i = 0; i < t.pairs; ++i) one.tiles.push_back({t.expert, t.pair_begin + i, 1, 0});
    }
    const std::vector<float> alone = go(one);
    const bool same = std::memcmp(alone.data(), got.data(), got.size() * sizeof(float)) == 0;
    std::printf("  %d x %d, exponents %d-%d: activation %.2e, result %.2e, alone %s\n", hidden, inter, low, high, worst_act, worst,
                same ? "same bits" : "DIFFERENT");
    // The activation is rounded to bf16 (2^-9 at most), and gate and up before it.
    return std::isfinite(worst_act) && worst_act < 6e-3 && worst < 2e-6 && same;
}

}  // namespace

int main(int argc, char** argv) {
    const bool time = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    return seppia::test::run("kernels_moe_mx_sm70", [&] {
        GpuContext ctx;
        if (time) {
            SEPPIA_TEST_CHECK(run(ctx, 5120, 2304, 119, 124, true));
            return;
        }
        SEPPIA_TEST_CHECK(run(ctx, 5120, 2304, 119, 124, false));
        SEPPIA_TEST_CHECK(run(ctx, 768, 256, 104, 128, false));
        SEPPIA_TEST_CHECK(run(ctx, 256, 512, 120, 120, false));
    });
}
