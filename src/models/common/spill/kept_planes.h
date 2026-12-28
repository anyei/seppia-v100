#pragma once

#include "core/os.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace seppia::models {

// One matrix of all experts of a layer, as it is in the model file.
struct PlaneSource {
    const os::MappedFile* file = nullptr;
    std::size_t offset = 0;
    std::size_t bytes = 0;
};

// Expert planes in a file of a RAM file system that outlives the process, so that the next start need not read the disk.
// Each plane starts on a page. What a plane holds is written next to it, in `<path>.state`; whoever writes to a plane sets it to
// `empty` first and to its new content afterwards, so that a start that is cut off leaves no plane that lies.
class KeptPlanes {
  public:
    enum class Content : char { empty = '-', rows = 'r' /* as in the model file */, columns = 'c' /* mxfp4_col_g32 */ };

    // Uses what is there if it was made from these planes; a new or empty file gets empty ones. Throws if the file holds anything else,
    // if another engine uses it, or if its file system has no room. Not noticed: a model file replaced by one of the same size that
    // differs only between the bytes that are compared (3 x 64 per plane).
    static std::shared_ptr<KeptPlanes> open(const std::filesystem::path& path, std::span<const PlaneSource> planes, int experts);
    ~KeptPlanes() noexcept;
    KeptPlanes(const KeptPlanes&) = delete;
    KeptPlanes& operator=(const KeptPlanes&) = delete;

    std::byte* base() const noexcept { return base_; }
    std::byte* plane(std::size_t i) const { return base_ + starts_.at(i); }
    std::size_t bytes() const noexcept { return bytes_; }
    std::size_t planes() const noexcept { return starts_.size(); }
    std::size_t empty_bytes() const noexcept;
    Content content(std::size_t i) const { return static_cast<Content>(state_.at(i)); }
    void set_content(std::size_t i, Content c);
    void drop_pages(std::size_t i);  // gives the RAM of an empty plane back, so that it can be placed anew

  private:
    KeptPlanes() = default;
    void write_state() const;

    std::filesystem::path path_;
    std::filesystem::path state_path_;
    std::string key_;
    std::string state_;  // one letter per plane
    std::vector<std::size_t> starts_;
    std::vector<std::size_t> sizes_;
    std::byte* base_ = nullptr;
    std::size_t bytes_ = 0;
    int fd_ = -1;
};

}  // namespace seppia::models
