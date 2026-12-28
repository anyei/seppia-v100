#include "models/deepseek/host_experts.h"

#include "core/log.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace seppia::models::deepseek {
namespace {

constexpr std::size_t k_page = 4096;
constexpr int k_readers = 16;
constexpr std::size_t k_ram_floor = std::size_t{8} << 30;

uint64_t mix(uint64_t h, const void* data, std::size_t bytes) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

// Names what a kept file holds: shape, split, and for every plane its place, the size of its file and some of its bytes.
std::string content_key(std::span<const HostExpertSource> layers, const HostExpertShape& s,
                        const NodeRows& split) {
    uint64_t h = 14695981039346656037ULL;
    const std::array<uint64_t, 7> dims{1u /* layout version */, static_cast<uint64_t>(s.layers),
                                       static_cast<uint64_t>(s.experts), static_cast<uint64_t>(s.inter),
                                       static_cast<uint64_t>(s.hidden), s.in_row, s.down_row};
    h = mix(h, dims.data(), sizeof(dims));
    for (int p = 0; p < split.parts(); ++p) {
        const std::array<int, 3> v{split.nodes[static_cast<std::size_t>(p)], split.row_begin(s.inter, p),
                                   split.row_begin(s.hidden, p)};
        h = mix(h, v.data(), sizeof(v));
    }
    for (const HostExpertSource& src : layers) {
        for (std::size_t p = 0; p < 3; ++p) {
            const std::size_t slab = p == 2 ? s.w2_bytes() : s.half_bytes();
            const std::array<uint64_t, 2> v{src.offset[p], src.file[p]->size()};
            h = mix(h, v.data(), sizeof(v));
            for (const int e : {0, s.experts / 2, s.experts - 1}) {
                h = mix(h, src.file[p]->data() + src.offset[p] + slab * static_cast<std::size_t>(e) + slab / 2,
                        std::min<std::size_t>(64, slab / 2));
            }
        }
    }
    return "seppia-host-experts " + std::to_string(h) + "\n";
}

void read_plane_slab(const os::MappedFile& file, std::size_t offset, std::size_t bytes, std::byte* dst,
                     std::byte* bounce, std::size_t bounce_bytes) {
    const std::size_t align = file.direct_align_bytes();
    if (align == 0 || align > k_page) {
        std::memcpy(dst, file.data() + offset, bytes);
        file.advise_dontneed(offset, bytes);
        return;
    }
    const std::size_t begin = offset & ~(k_page - 1);
    const std::size_t want = math::align_up(offset + bytes - begin, k_page);
    SEPPIA_CHECK(want <= bounce_bytes, "deepseek: expert read buffer too small");
    file.read_direct(begin, bounce, want);
    std::memcpy(dst, bounce + (offset - begin), bytes);
}

}  // namespace

HostExperts::~HostExperts() noexcept {
#ifdef _WIN32
    os::free_aligned(base_);
#else
    if (base_ != nullptr) ::munmap(base_, bytes_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

void HostExperts::scan_blocks(const HostExpertShape& s) {
    constexpr std::size_t k_block = 17;
    constexpr unsigned k_low = 104, k_high = 128, k_plain = 119;
    std::atomic<int64_t> outside{0};
    std::atomic<int> job{0};
    const auto scan = [&](std::byte* at, std::size_t bytes) {
        int64_t n = 0;
        for (std::byte* b = at; b + k_block <= at + bytes; b += k_block) {
            if (std::to_integer<unsigned>(b[0]) - k_low <= k_high - k_low) continue;
            std::array<uint64_t, 2> v;
            std::memcpy(v.data(), b + 1, sizeof(v));
            if (((v[0] | v[1]) & 0x7777777777777777ULL) == 0) {
                b[0] = std::byte{k_plain};  // zeros, whatever the exponent
            } else {
                ++n;
            }
        }
        outside.fetch_add(n, std::memory_order_relaxed);
    };
    run_threads(std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 64), [&](int) {
        for (int j; (j = job.fetch_add(1)) < s.layers * s.experts;) {
            std::byte* const layer = base_ + layer_stride_ * static_cast<std::size_t>(j / s.experts);
            const auto e = static_cast<std::size_t>(j % s.experts);
            scan(layer + s.w13_bytes() * e, s.w13_bytes());
            scan(layer + w13_plane_ + s.w2_bytes() * e, s.w2_bytes());
        }
    });
    outside_ = outside.load();
}

std::shared_ptr<HostExperts> HostExperts::load(std::span<const HostExpertSource> layers,
                                               const HostExpertShape& s, const NodeRows& split,
                                               const std::optional<std::filesystem::path>& keep) {
    SEPPIA_CHECK(s.layers > 0 && static_cast<std::size_t>(s.layers) == layers.size() && s.experts > 0 &&
                     s.inter > 0 && s.hidden > 0 && s.in_row > 0 && s.down_row > 0 && split.parts() > 0,
                 "deepseek: invalid host expert shape");
    for (const HostExpertSource& src : layers) {
        for (std::size_t p = 0; p < 3; ++p) {
            const std::size_t plane =
                checked::mul(s.experts, p == 2 ? s.w2_bytes() : s.half_bytes());
            SEPPIA_CHECK(src.file[p] != nullptr && src.offset[p] <= src.file[p]->size() &&
                             plane <= src.file[p]->size() - src.offset[p],
                         "deepseek: expert plane outside its file");
        }
    }
    auto out = std::shared_ptr<HostExperts>(new HostExperts());
    out->w13_plane_ = checked::round_up(checked::mul(s.experts, s.w13_bytes()), k_page);
    out->layer_stride_ =
        checked::add(out->w13_plane_, checked::round_up(checked::mul(s.experts, s.w2_bytes()), k_page));
    out->bytes_ = checked::mul(s.layers, out->layer_stride_);

    std::string key, kept_scan;  // the second: what a kept file already says about its blocks
    std::filesystem::path done;
#ifdef _WIN32
    SEPPIA_CHECK(!keep, "deepseek: keeping experts between runs needs Linux");
    out->base_ = static_cast<std::byte*>(os::alloc_aligned(out->bytes_, k_page));
#else
    if (keep) {
        key = content_key(layers, s, split);
        done = *keep;
        done += ".done";
        out->fd_ = ::open(keep->c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (out->fd_ < 0) throw std::runtime_error("deepseek: cannot open " + keep->string());
        if (::flock(out->fd_, LOCK_EX | LOCK_NB) != 0) {
            throw std::runtime_error("deepseek: another engine uses " + keep->string());
        }
        std::ifstream f(done, std::ios::binary);
        const std::string have{std::istreambuf_iterator<char>(f), {}};
        const ::off_t size = ::lseek(out->fd_, 0, SEEK_END);
        out->was_kept_ = have.starts_with(key) && size == static_cast<::off_t>(out->bytes_);
        if (out->was_kept_) {
            kept_scan = have.substr(key.size());
        } else {
            std::error_code ec;
            std::filesystem::remove(done, ec);
            // Empty it first: pages that stand on the wrong node would stay there.
            if (::ftruncate(out->fd_, 0) != 0 ||
                ::ftruncate(out->fd_, static_cast<::off_t>(out->bytes_)) != 0) {
                throw std::runtime_error("deepseek: cannot size " + keep->string());
            }
        }
    }
    if (!out->was_kept_ && !os::has_ram_headroom(out->bytes_, k_ram_floor)) {
        throw std::runtime_error("deepseek: not enough free RAM for the experts (" +
                                 std::to_string(out->bytes_ >> 30) + " GiB needed)");
    }
    void* p = ::mmap(nullptr, out->bytes_, PROT_READ | PROT_WRITE,
                     keep ? MAP_SHARED : (MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE), out->fd_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("deepseek: cannot map RAM for the experts");
    out->base_ = static_cast<std::byte*>(p);
    // A 2 MiB page would straddle the parts of two nodes.
    (void)::madvise(p, out->bytes_, MADV_NOHUGEPAGE);
#endif
    std::byte* const base = out->base_;
    if (!out->was_kept_) {
        // A copy of the model in the file cache, left by another program, would push the experts to the wrong node.
        std::vector<const os::MappedFile*> files;
        for (const HostExpertSource& src : layers) {
            for (const os::MappedFile* f : src.file) {
                if (std::ranges::find(files, f) == files.end()) files.push_back(f);
            }
        }
        run_threads(static_cast<int>(files.size()),
                    [&](int i) { files[static_cast<std::size_t>(i)]->advise_dontneed(); });
    }

    const auto report = [&](int layers_done) {
        log::progress("load", "done=" + std::to_string(layers_done) + " total=" + std::to_string(s.layers) + " label=experts to RAM");
    };
    report(0);
    // For a kept file this only fills in the page table, so that no token waits for it.
    NodePages pages(split);
    for (int l = 0; l < s.layers; ++l) {
        for (int e = 0; e < s.experts; ++e) {
            const std::size_t w13 = out->layer_stride_ * l + s.w13_bytes() * e;
            pages.add_matrix(w13, s.inter, s.in_row);
            pages.add_matrix(w13 + s.half_bytes(), s.inter, s.in_row);
            pages.add_matrix(out->layer_stride_ * l + out->w13_plane_ + s.w2_bytes() * e, s.hidden, s.down_row);
        }
    }
    pages.touch(base, out->was_kept_);
    out->misplaced_ = split.parts() > 1 ? pages.misplaced(base) : 0.0;
    const auto finish = [&] {
        constexpr std::string_view k_word = "blocks outside f16: ";
        if (kept_scan.starts_with(k_word)) {
            out->outside_ = std::stoll(kept_scan.substr(k_word.size()));
            return;
        }
        if (s.is_mxfp4) out->scan_blocks(s);
        if (!keep) return;
        std::ofstream f(done, std::ios::binary | std::ios::trunc);
        f << key << k_word << out->outside_ << "\n";
        f.close();
        if (!f) throw std::runtime_error("deepseek: cannot write " + done.string());
    };
    if (out->was_kept_) {
        report(s.layers);
        finish();
        return out;
    }

    const std::size_t bounce_bytes =
        math::align_up(std::max(s.half_bytes(), s.w2_bytes()), k_page) + 2u * k_page;
    std::atomic<int64_t> job{0};
    const int64_t jobs = int64_t{3} * s.layers * s.experts;
    std::atomic<bool> stop{false};
    run_threads(k_readers, [&](int) {
        const std::unique_ptr<std::byte, void (*)(void*) noexcept> bounce(
            static_cast<std::byte*>(os::alloc_aligned(bounce_bytes, k_page)), &os::free_aligned);
        for (int64_t j; !stop.load(std::memory_order_relaxed) && (j = job.fetch_add(1)) < jobs;) {
            // In file order: layer, plane, expert.
            const int l = static_cast<int>(j / (3 * s.experts));
            const int plane = static_cast<int>(j / s.experts % 3);
            if (j % (3 * s.experts) == 0) report(l);
            const auto e = static_cast<std::size_t>(j % s.experts);
            const std::size_t slab = plane == 2 ? s.w2_bytes() : s.half_bytes();
            std::byte* dst = base + out->layer_stride_ * l +
                             (plane == 2 ? out->w13_plane_ + s.w2_bytes() * e
                                         : s.w13_bytes() * e + (plane == 1 ? s.half_bytes() : 0u));
            const HostExpertSource& src = layers[static_cast<std::size_t>(l)];
            try {
                read_plane_slab(*src.file[static_cast<std::size_t>(plane)],
                                src.offset[static_cast<std::size_t>(plane)] + slab * e, slab, dst,
                                bounce.get(), bounce_bytes);
            } catch (...) {
                stop = true;
                throw;
            }
        }
    });
    report(s.layers);
    finish();
    return out;
}

}  // namespace seppia::models::deepseek
