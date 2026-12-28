#pragma once

#include "kernels/moe/moe_host.h"

#include <algorithm>
#include <cstddef>

namespace seppia::models {

inline constexpr int k_span_bank = 4;            // experts per copy bank on the card
inline constexpr int k_span_piece_pairs = 2048;  // pairs per launch
inline constexpr int k_span_tile_pairs = 128;    // pairs per block of the kernel
// Pair results the card keeps per token of a span; pairs beyond that go to the CPUs. With 3 the card had to wait for them.
inline constexpr int k_span_card_pairs = 6;

// The one block of card memory for spans, cut in the same order for counting and for use.
struct SpanCuts {
    std::size_t at = 0;
    std::size_t operator()(std::size_t bytes) noexcept {
        const std::size_t here = at;
        at += (bytes + 255u) & ~std::size_t{255u};
        return here;
    }
};
struct SpanLayout {
    std::size_t x_f16, x_scale, results, act, act_f16, act_scale, tiles, token, same, where, bank[2], total;
    SpanLayout(std::size_t rows, std::size_t hidden, std::size_t inter, std::size_t top_k, std::size_t expert_bytes) noexcept {
        SpanCuts cut;
        const std::size_t card = rows * std::min<std::size_t>(top_k, k_span_card_pairs), piece = k_span_piece_pairs;
        x_f16 = cut(rows * hidden * 2u);
        x_scale = cut(rows * 4u);
        results = cut(card * hidden * 4u);
        act = cut(piece * inter * 2u);
        act_f16 = cut(piece * inter * 2u);
        act_scale = cut(piece * 4u);
        tiles = cut(max_tiles(rows, top_k) * sizeof(kernels::moe::TileDesc));
        token = cut(card * 4u);
        same = cut(piece * 4u);
        where = cut(rows * top_k * 4u);
        bank[0] = cut(k_span_bank * expert_bytes);
        bank[1] = cut(k_span_bank * expert_bytes);
        total = cut.at;
    }
    // One per started tile of an expert, and one more where a piece cuts it.
    static std::size_t max_tiles(std::size_t rows, std::size_t top_k) noexcept {
        const std::size_t card = rows * std::min<std::size_t>(top_k, k_span_card_pairs);
        return card / k_span_tile_pairs + card / k_span_piece_pairs + 2u * 4096u;
    }
};

}  // namespace seppia::models
