#include "models/deepseek/small_copies.h"

#include "core/check.h"
#include "core/cuda_check.h"

#include <cuda_runtime.h>

namespace seppia::models::deepseek::dk {
namespace {

// One block per row, per copy, and one for all fills.
__global__ void __launch_bounds__(256) small_copies_kernel(SmallCopies::List l) {
    int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int rows = l.win.last - l.win.first;
    uint32_t* dst = nullptr;
    const uint32_t* src = nullptr;
    int words = 0;
    if (b < l.n_rings * rows) {
        const int r = b / rows, i = l.win.first + b % rows;
        auto* const ring = reinterpret_cast<uint32_t*>(l.rings[r] + static_cast<std::size_t>((l.win.start_pos + i) % l.win.slots) * l.win.row_bytes);
        auto* const kept = reinterpret_cast<uint32_t*>(
            l.win.backup + (static_cast<std::size_t>(l.layer_of[r]) * l.win.rows_per_layer + i) * l.win.row_bytes);
        dst = l.win.restore ? ring : kept;
        src = l.win.restore ? kept : ring;
        words = l.win.row_bytes / 4;
    } else if ((b -= l.n_rings * rows) < l.n_copies) {
        dst = l.copies[b].dst;
        src = l.copies[b].src;
        words = l.copies[b].words;
    } else if (tid < l.n_fills) {
        *l.fills[tid].dst = l.fills[tid].value;
    }
    for (int w = tid; w < words; w += 256) dst[w] = src[w];
}

}  // namespace

SmallCopies::SmallCopies(const Windows& win, Stream stream) noexcept : stream_(stream) { list_.win = win; }

void SmallCopies::window(int layer, void* ring) {
    SEPPIA_CHECK(list_.win.row_bytes > 0 && list_.win.row_bytes % 4 == 0 && list_.win.last - list_.win.first <= list_.win.slots,
                 "deepseek::SmallCopies: bad window");
    if (list_.win.last <= list_.win.first) return;
    if (list_.n_rings == k_max_rings) flush();
    list_.rings[list_.n_rings] = static_cast<std::byte*>(ring);
    list_.layer_of[list_.n_rings++] = layer;
}

void SmallCopies::copy(void* dst, const void* src, std::size_t bytes) {
    SEPPIA_CHECK(bytes % 4 == 0, "deepseek::SmallCopies: size");
    if (bytes == 0) return;
    if (list_.n_copies == k_max_copies) flush();
    list_.copies[list_.n_copies++] = {static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src), static_cast<int>(bytes / 4)};
}

void SmallCopies::fill(void* dst, int32_t value) {
    if (list_.n_fills == k_max_fills) flush();
    list_.fills[list_.n_fills++] = {static_cast<int32_t*>(dst), value};
}

void SmallCopies::flush() {
    const int rows = list_.n_rings > 0 ? list_.win.last - list_.win.first : 0;
    const int blocks = list_.n_rings * rows + list_.n_copies + (list_.n_fills > 0 ? 1 : 0);
    if (blocks == 0) return;
    small_copies_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream_>>>(list_);
    CUDA_CHECK(cudaGetLastError());
    list_.n_rings = list_.n_copies = list_.n_fills = 0;
}

}  // namespace seppia::models::deepseek::dk
