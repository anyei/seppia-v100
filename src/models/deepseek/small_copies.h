#pragma once

#include "core/stream.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::deepseek::dk {

// Many small copies on the card, done by few kernels: a copy call costs about 7 us of the calling thread however small it is, and saving the
// windows of 40 layers before a drafted round took 212 of them (1.6 ms with an idle card). Sources and targets of one batch must not
// overlap. Everything a multiple of 4 bytes. Launches when the list is full and at flush(); without a flush() nothing is guaranteed.
class SmallCopies {
  public:
    static constexpr int k_max_rings = 64;
    static constexpr int k_max_copies = 24;
    static constexpr int k_max_fills = 24;

    // For `layers` rings: rows [first, last) of a pass that began at start_pos, between ring and backup.
    struct Windows {
        std::byte* backup = nullptr;  // layer l, row i at (l * rows_per_layer + i) * row_bytes
        int rows_per_layer = 0;
        int start_pos = 0;
        int first = 0;
        int last = 0;
        int slots = 0;
        int row_bytes = 0;
        bool restore = false;  // from the backup into the rings
    };
    struct List {
        Windows win;
        std::byte* rings[k_max_rings];
        int layer_of[k_max_rings];
        int n_rings;
        struct Copy {
            uint32_t* dst;
            const uint32_t* src;
            int words;
        } copies[k_max_copies];
        int n_copies;
        struct Fill {
            int32_t* dst;
            int32_t value;
        } fills[k_max_fills];
        int n_fills;
    };

    SmallCopies(const Windows& win, Stream stream) noexcept;
    void window(int layer, void* ring);
    void copy(void* dst, const void* src, std::size_t bytes);
    void fill(void* dst, int32_t value);
    void flush();

  private:
    List list_{};
    Stream stream_;
};

}  // namespace seppia::models::deepseek::dk
