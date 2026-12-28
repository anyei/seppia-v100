#include "models/deepseek/host_experts.h"
#include "test_support.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace seppia;
using namespace seppia::models::deepseek;
using seppia::models::NodeRows;
namespace fs = std::filesystem;

namespace {

constexpr int k_layers = 2, k_experts = 5, k_inter = 96, k_hidden = 160;

HostExpertShape small_shape() {
    HostExpertShape s{};
    s.layers = k_layers;
    s.experts = k_experts;
    s.inter = k_inter;
    s.hidden = k_hidden;
    s.in_row = k_hidden / 32 * 17;
    s.down_row = k_inter / 32 * 17;
    return s;
}

NodeRows two_parts() {
    NodeRows r;
    r.nodes = {0, 0};
    r.cpus = {{}, {}};
    r.end = {0.5, 1.0};
    return r;
}

void test_row_split() {
    const NodeRows r = two_parts();
    SEPPIA_TEST_EQ(r.row_begin(2304, 0), 0);
    SEPPIA_TEST_EQ(r.row_begin(2304, 1), 1152);
    SEPPIA_TEST_EQ(r.row_begin(2304, 2), 2304);
    SEPPIA_TEST_EQ(r.row_begin(40, 1), 16);  // whole groups of 16
    os::CpuTopology topo{};
    topo.l3_groups = {{1, {4, 5}, 0}, {0, {0, 1}, 0}, {1, {6}, 0}};
    const NodeRows e = NodeRows::even(topo);
    SEPPIA_TEST_EQ(e.parts(), 2);
    SEPPIA_TEST_EQ(e.nodes[0], 1);
    SEPPIA_TEST_EQ(e.cpus[0].size(), std::size_t{3});
    SEPPIA_TEST_EQ(NodeRows::even(os::CpuTopology{}).parts(), 1);
}

void check_same(const HostExperts& got, const std::vector<std::byte>& file, const HostExpertShape& s,
                std::span<const HostExpertSource> src) {
    for (int l = 0; l < s.layers; ++l) {
        for (int e = 0; e < s.experts; ++e) {
            const auto ue = static_cast<std::size_t>(e);
            const std::byte* w13 = got.w13(l) + s.w13_bytes() * ue;
            const auto& o = src[static_cast<std::size_t>(l)].offset;
            SEPPIA_TEST_EQ(std::memcmp(w13, file.data() + o[0] + s.half_bytes() * ue, s.half_bytes()), 0);
            SEPPIA_TEST_EQ(std::memcmp(w13 + s.half_bytes(), file.data() + o[1] + s.half_bytes() * ue,
                                       s.half_bytes()), 0);
            SEPPIA_TEST_EQ(std::memcmp(got.w2(l) + s.w2_bytes() * ue, file.data() + o[2] + s.w2_bytes() * ue,
                                       s.w2_bytes()), 0);
        }
    }
}

// Every block's exponent is looked at once, also in a file that was kept by an engine that did not look.
void test_blocks_outside_f16() {
    test::TempDir tmp("seppia_host_experts_scan");
    HostExpertShape s = small_shape();
    s.is_mxfp4 = true;
    std::vector<HostExpertSource> src(k_layers);
    std::size_t at = 0;
    for (auto& l : src) {
        for (const std::size_t p : {0u, 1u, 2u}) {
            l.offset[p] = at;
            at += (p == 2 ? s.w2_bytes() : s.half_bytes()) * k_experts;
        }
    }
    std::vector<std::byte> raw(at, std::byte{0x35});
    for (std::size_t b = 0; b < at; b += 17) raw[b] = std::byte{static_cast<unsigned char>(104 + b / 17 % 25)};
    const fs::path file = tmp.path() / "m.bin", keep = tmp.path() / "keep.bin", done = fs::path(keep) += ".done";
    const auto count = [&](bool expect_kept) {
        std::ofstream(file, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(at));
        const os::MappedFile m(file);
        for (auto& l : src) l.file = {&m, &m, &m};
        const auto got = HostExperts::load(src, s, two_parts(), keep);
        SEPPIA_TEST_EQ(got->was_kept(), expect_kept);
        // The zero block below, wherever it is, gets an exponent the card can use.
        SEPPIA_TEST_CHECK(got->w13(0)[17 * 40] != std::byte{1});
        return got->blocks_outside_f16();
    };
    SEPPIA_TEST_EQ(count(false), 0);
    raw[17 * 40] = std::byte{1};
    for (std::size_t i = 1; i < 17; ++i) raw[17 * 40 + i] = std::byte{0x80};  // zeros with either sign
    raw[17 * 3] = std::byte{103};
    raw[src[1].offset[2] + 17 * 5] = std::byte{129};
    raw[at - 17] = std::byte{0};
    fs::remove(done);
    SEPPIA_TEST_EQ(count(false), 3);
    SEPPIA_TEST_EQ(count(true), 3);
    std::ifstream f(done, std::ios::binary);
    std::string key;
    std::getline(f, key);
    f.close();
    std::ofstream(done, std::ios::binary | std::ios::trunc) << key << "\n";
    SEPPIA_TEST_EQ(count(true), 3);
}

void test_load_and_keep() {
    test::TempDir tmp("seppia_host_experts");
    const HostExpertShape s = small_shape();
    // GGUF order: gate, down, up; starts that are not aligned; the last plane ends the file.
    std::vector<HostExpertSource> src(k_layers);
    std::size_t at = 1234;
    for (auto& l : src) {
        for (const std::size_t p : {0u, 2u, 1u}) {
            l.offset[p] = at;
            at += (p == 2 ? s.w2_bytes() : s.half_bytes()) * k_experts + (&l == &src.back() && p == 1 ? 0 : 32);
        }
    }
    std::vector<std::byte> raw(at);
    std::mt19937 g(7);
    for (auto& b : raw) b = static_cast<std::byte>(g());
    const fs::path file = tmp.path() / "m.bin", keep = tmp.path() / "keep.bin";
    const auto write = [&] {
        std::ofstream f(file, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    };
    write();
    const auto load = [&](const std::optional<fs::path>& k, bool expect_kept) {
        const os::MappedFile m(file);
        for (auto& l : src) l.file = {&m, &m, &m};
        const auto got = HostExperts::load(src, s, two_parts(), k);
        SEPPIA_TEST_EQ(got->was_kept(), expect_kept);
        check_same(*got, raw, s, src);
    };
    load({}, false);
    load(keep, false);
    load(keep, true);
    {  // only one user at a time
        const os::MappedFile m(file);
        for (auto& l : src) l.file = {&m, &m, &m};
        const auto held = HostExperts::load(src, s, two_parts(), keep);
        SEPPIA_TEST_THROWS((void)HostExperts::load(src, s, two_parts(), keep), std::runtime_error);
    }
    // Another model under the same name is read again.
    for (auto& b : raw) b = static_cast<std::byte>(g());
    write();
    load(keep, false);
    load(keep, true);
    // A fill that was cut short has no mark.
    fs::remove(fs::path(keep) += ".done");
    load(keep, false);
    // A plane that ends after the file.
    const os::MappedFile m(file);
    for (auto& l : src) l.file = {&m, &m, &m};
    src.back().offset[1] += 1;
    SEPPIA_TEST_THROWS((void)HostExperts::load(src, s, two_parts(), {}), std::exception);
}

}  // namespace

int main() {
    test_row_split();
    test_load_and_keep();
    test_blocks_outside_f16();
    return 0;
}
