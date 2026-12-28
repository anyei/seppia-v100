#include "models/common/spill/kept_planes.h"

#include "core/check.h"
#include "core/checked.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace seppia::models {
namespace {

constexpr std::size_t k_page = 4096;

uint64_t mix(uint64_t h, const void* data, std::size_t bytes) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

// Names the content: for every plane its place, the size of its file and some of its bytes.
std::string content_key(std::span<const PlaneSource> planes, int experts) {
    uint64_t h = 14695981039346656037ULL;
    for (const PlaneSource& p : planes) {
        const std::array<uint64_t, 3> v{p.file->size(), p.offset, p.bytes};
        h = mix(h, v.data(), sizeof(v));
        const std::size_t slab = p.bytes / static_cast<std::size_t>(experts);
        for (const int e : {0, experts / 2, experts - 1}) {
            h = mix(h, p.file->data() + p.offset + slab * static_cast<std::size_t>(e) + slab / 2, std::min<std::size_t>(64, slab / 2));
        }
    }
    return "seppia-kept-planes 1 " + std::to_string(planes.size()) + " " + std::to_string(experts) + " " + std::to_string(h);
}

}  // namespace

KeptPlanes::~KeptPlanes() noexcept {
#ifndef _WIN32
    if (base_ != nullptr) ::munmap(base_, bytes_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

std::shared_ptr<KeptPlanes> KeptPlanes::open(const std::filesystem::path& path, std::span<const PlaneSource> planes, int experts) {
#ifdef _WIN32
    (void)path, (void)planes, (void)experts;
    throw std::runtime_error("SEPPIA_KEEP_EXPERTS needs Linux");
#else
    SEPPIA_CHECK(!planes.empty() && experts > 0, "kept experts: nothing to keep");
    auto out = std::shared_ptr<KeptPlanes>(new KeptPlanes());
    for (const PlaneSource& p : planes) {
        SEPPIA_CHECK(p.file != nullptr && p.bytes > 0 && p.bytes % static_cast<std::size_t>(experts) == 0 &&
                         p.offset <= p.file->size() && p.bytes <= p.file->size() - p.offset,
                     "kept experts: plane outside its file");
        out->starts_.push_back(out->bytes_);
        out->sizes_.push_back(p.bytes);
        out->bytes_ = checked::add(out->bytes_, checked::round_up(p.bytes, k_page));
    }
    out->key_ = content_key(planes, experts);
    out->path_ = path;
    out->state_path_ = path;
    out->state_path_ += ".state";
    out->fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (out->fd_ < 0) throw std::runtime_error("kept experts: cannot open " + path.string());
    if (::flock(out->fd_, LOCK_EX | LOCK_NB) != 0) {
        throw std::runtime_error("kept experts: another engine uses " + path.string());
    }
    std::string key, state;
    {
        std::ifstream f(out->state_path_, std::ios::binary);
        std::getline(f, key);
        std::getline(f, state);
    }
    const ::off_t size = ::lseek(out->fd_, 0, SEEK_END);
    const bool is_ours = key == out->key_ && size == static_cast<::off_t>(out->bytes_) && state.size() == planes.size() &&
                         state.find_first_not_of("-rc") == std::string::npos;
    if (!is_ours && (size > 0 || !key.empty())) {
        // Never emptied from here: it may be hours of reading, or no such file at all.
        throw std::runtime_error("kept experts: " + path.string() + " holds something else than this model's experts; delete it and " +
                                 out->state_path_.string() + ", or choose another name");
    }
    out->state_ = is_ours ? state : std::string(planes.size(), '-');
    // A RAM file system that runs full ends in a bus error, not in a message.
    struct ::statvfs fs{};
    if (::fstatvfs(out->fd_, &fs) == 0 && static_cast<std::size_t>(fs.f_bavail) * fs.f_frsize < out->empty_bytes()) {
        throw std::runtime_error("kept experts: no room for " + std::to_string(out->empty_bytes() >> 20) + " MiB in the file system of " + path.string());
    }
    if (!is_ours) {
        if (::ftruncate(out->fd_, static_cast<::off_t>(out->bytes_)) != 0) {
            throw std::runtime_error("kept experts: cannot size " + path.string());
        }
        out->write_state();
    }
    void* p = ::mmap(nullptr, out->bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, out->fd_, 0);
    if (p == MAP_FAILED) throw std::runtime_error("kept experts: cannot map " + path.string());
    out->base_ = static_cast<std::byte*>(p);
    return out;
#endif
}

std::size_t KeptPlanes::empty_bytes() const noexcept {
    std::size_t n = 0;
    for (std::size_t i = 0; i < state_.size(); ++i) n += state_[i] == '-' ? sizes_[i] : 0u;
    return n;
}

void KeptPlanes::set_content(std::size_t i, Content c) {
    state_.at(i) = static_cast<char>(c);
    write_state();
}

void KeptPlanes::drop_pages(std::size_t i) {
    SEPPIA_CHECK(content(i) == Content::empty, "KeptPlanes::drop_pages: the plane holds something");
#ifdef __linux__
    // To the end of the last page: the next plane starts on a page of its own. A file system that cannot do it keeps the pages; they are only slower.
    const std::size_t end = i + 1u < starts_.size() ? starts_[i + 1u] : bytes_;
    (void)::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<::off_t>(starts_[i]), static_cast<::off_t>(end - starts_[i]));
#endif
}

void KeptPlanes::write_state() const {
#ifndef _WIN32
    // Deleted while in use, and perhaps made anew by another engine: its state is not ours to write.
    struct ::stat here{}, there{};
    if (::fstat(fd_, &here) != 0 || ::stat(path_.c_str(), &there) != 0 || here.st_ino != there.st_ino || here.st_dev != there.st_dev) {
        throw std::runtime_error("kept experts: " + path_.string() + " was deleted or replaced during the start");
    }
#endif
    std::filesystem::path tmp = state_path_;
    tmp += ".new";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f << key_ << "\n" << state_ << "\n";
    f.close();
    if (!f) throw std::runtime_error("kept experts: cannot write " + tmp.string());
    std::filesystem::rename(tmp, state_path_);
}

}  // namespace seppia::models
