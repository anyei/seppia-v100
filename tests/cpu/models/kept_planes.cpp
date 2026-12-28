#include "models/common/spill/kept_planes.h"
#include "test_support.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace seppia;
using seppia::models::KeptPlanes;
using seppia::models::PlaneSource;
namespace fs = std::filesystem;
using Content = KeptPlanes::Content;

int main() {
    test::TempDir tmp("seppia_kept_planes");
    constexpr int k_experts = 4;
    std::vector<std::byte> raw(40000);
    std::mt19937 g(3);
    for (auto& b : raw) b = static_cast<std::byte>(g());
    const fs::path file = tmp.path() / "m.bin", keep = tmp.path() / "keep";
    const auto write = [&] {
        std::ofstream(file, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    };
    write();
    const auto open = [&](const os::MappedFile& m) {
        const std::vector<PlaneSource> src{{&m, 100, 8000}, {&m, 9000, 12000}, {&m, 30000, 10000}};
        return KeptPlanes::open(keep, src, k_experts);
    };
    const auto letters = [](const KeptPlanes& k) {
        std::string s;
        for (std::size_t i = 0; i < k.planes(); ++i) s += static_cast<char>(k.content(i));
        return s;
    };
    {
        const os::MappedFile m(file);
        const auto k = open(m);
        SEPPIA_TEST_EQ(letters(*k), std::string("---"));
        SEPPIA_TEST_EQ(k->bytes(), std::size_t{8192 + 12288 + 12288});
        SEPPIA_TEST_EQ(k->empty_bytes(), std::size_t{30000});
        std::memcpy(k->plane(0), raw.data() + 100, 8000);
        k->set_content(0, Content::rows);
        std::memcpy(k->plane(2), raw.data() + 30000, 10000);
        k->set_content(2, Content::columns);
        bool is_second_refused = false;
        try {
            (void)open(m);
        } catch (const std::exception&) {
            is_second_refused = true;
        }
        SEPPIA_TEST_CHECK(is_second_refused);
    }
    {
        const os::MappedFile m(file);
        const auto k = open(m);  // the plane that was never finished is still empty
        SEPPIA_TEST_EQ(letters(*k), std::string("r-c"));
        SEPPIA_TEST_EQ(k->empty_bytes(), std::size_t{12000});
        SEPPIA_TEST_EQ(std::memcmp(k->plane(0), raw.data() + 100, 8000), 0);
        SEPPIA_TEST_EQ(std::memcmp(k->plane(2), raw.data() + 30000, 10000), 0);
        SEPPIA_TEST_THROWS(k->drop_pages(0), std::exception);
        const std::byte neighbour = k->plane(1)[0];
        k->set_content(0, Content::empty);
        k->plane(0)[5] = std::byte{7};
        k->plane(1)[0] = std::byte{9};
        k->drop_pages(0);
        SEPPIA_TEST_EQ(static_cast<int>(k->plane(0)[5]), 0);
        SEPPIA_TEST_EQ(static_cast<int>(k->plane(1)[0]), 9);  // the next plane is not touched
        k->plane(1)[0] = neighbour;
    }
    {
        const os::MappedFile m(file);
        SEPPIA_TEST_EQ(letters(*open(m)), std::string("--c"));
    }
    const auto is_refused = [&] {
        const os::MappedFile m(file);
        try {
            (void)open(m);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    const auto kept_size = fs::file_size(keep);
    raw[30000 + 2500 * 3 + 1250] ^= std::byte{1};  // another model of the same size: refused, and nothing is lost
    write();
    SEPPIA_TEST_CHECK(is_refused());
    SEPPIA_TEST_EQ(fs::file_size(keep), kept_size);
    raw[30000 + 2500 * 3 + 1250] ^= std::byte{1};
    write();
    {
        const os::MappedFile m(file);
        const auto k = open(m);
        SEPPIA_TEST_EQ(letters(*k), std::string("--c"));
        SEPPIA_TEST_EQ(std::memcmp(k->plane(2), raw.data() + 30000, 10000), 0);
        // Deleted and made anew while in use: the old one must not write the new one's state.
        fs::remove(keep);
        fs::remove(fs::path(keep) += ".state");
        const auto k2 = open(m);
        SEPPIA_TEST_THROWS(k->set_content(0, Content::rows), std::exception);
        SEPPIA_TEST_EQ(letters(*k2), std::string("---"));
    }
    fs::resize_file(keep, 4096);  // cut short by someone
    SEPPIA_TEST_CHECK(is_refused());
    fs::remove(keep);
    fs::remove(fs::path(keep) += ".state");
    std::ofstream(keep) << "some other file";
    SEPPIA_TEST_CHECK(is_refused());
    SEPPIA_TEST_EQ(fs::file_size(keep), std::uintmax_t{15});
    return 0;
}
