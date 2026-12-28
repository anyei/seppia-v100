#pragma once

#include "core/os.h"
#include "models/common/spill/node_rows.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace seppia::models::deepseek {

// Where one layer's experts are in the model file: plane 0 gate, 1 up, 2 down, each `experts` slabs in a row.
struct HostExpertSource {
    std::array<const os::MappedFile*, 3> file{};
    std::array<std::size_t, 3> offset{};
};

struct HostExpertShape {
    int layers = 0;
    int experts = 0;
    int inter = 0;             // rows of gate and of up
    int hidden = 0;            // rows of down
    std::size_t in_row = 0;    // bytes of a gate or up row
    std::size_t down_row = 0;  // bytes of a down row
    bool is_mxfp4 = false;     // blocks of 17 bytes, the first an exponent

    std::size_t half_bytes() const noexcept { return static_cast<std::size_t>(inter) * in_row; }
    std::size_t w13_bytes() const noexcept { return 2u * half_bytes(); }
    std::size_t w2_bytes() const noexcept { return static_cast<std::size_t>(hidden) * down_row; }
};

// All experts in RAM, gate and up of an expert side by side: [layer][expert][gate rows | up rows], [layer][expert][down rows].
class HostExperts {
  public:
    // `keep`: a file in a RAM file system that outlives the process. If it holds these experts it is used as it is.
    static std::shared_ptr<HostExperts> load(std::span<const HostExpertSource> layers,
                                             const HostExpertShape& shape, const NodeRows& split,
                                             const std::optional<std::filesystem::path>& keep = {});
    ~HostExperts() noexcept;
    HostExperts(const HostExperts&) = delete;
    HostExperts& operator=(const HostExperts&) = delete;

    const std::byte* w13(int layer) const noexcept { return base_ + layer_stride_ * layer; }
    const std::byte* w2(int layer) const noexcept { return w13(layer) + w13_plane_; }
    std::size_t bytes() const noexcept { return bytes_; }
    bool was_kept() const noexcept { return was_kept_; }
    // MXFP4 blocks that the f16 kernel of the V100 cannot take exactly (exponent outside 104 to 128). Blocks of zeros never count.
    int64_t blocks_outside_f16() const noexcept { return outside_; }
    // Share of the memory that is not on its CPU's node; negative if the system does not say.
    double misplaced() const noexcept { return misplaced_; }

  private:
    HostExperts() = default;
    void scan_blocks(const HostExpertShape& s);
    std::byte* base_ = nullptr;
    std::size_t bytes_ = 0;
    std::size_t layer_stride_ = 0;
    std::size_t w13_plane_ = 0;
    int fd_ = -1;
    bool was_kept_ = false;
    double misplaced_ = 0.0;
    int64_t outside_ = 0;
};

}  // namespace seppia::models::deepseek
