// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

namespace rng {

// A UINT64 tile stores the four faces in memory order. Each face row
// holds eight low/high pairs and starts on a NoC-aligned boundary.
constexpr uint32_t pairs_per_row = 8;
constexpr uint32_t face_rows_per_tile = 64;
constexpr uint32_t pairs_per_tile = pairs_per_row * face_rows_per_tile;

constexpr uint32_t rows_per_tile(uint32_t width) { return width <= pairs_per_row ? face_rows_per_tile : 1; }

// A tile covers several short output rows or a segment of one long row.
struct WideTile {
    uint32_t page, start, rows, columns;

    uint32_t base(uint32_t width) const { return page * width + start; }
    uint32_t stride(uint32_t width) const { return std::min(width, pairs_per_row); }
    uint32_t compute_rows() const { return columns <= pairs_per_row ? rows : 1 + (columns - 1) / pairs_per_row; }
};

inline WideTile wide_tile(uint32_t tile, uint32_t W, uint32_t H, uint32_t Wt) {
    const uint32_t rows = rows_per_tile(W);
    if (rows > 1) {
        const uint32_t page = tile * rows;
        return {page, 0, std::min(rows, H - page), W};
    }
    const uint32_t start = (tile % Wt) * pairs_per_tile;
    return {tile / Wt, start, 1, std::min(pairs_per_tile, W - start)};
}

}  // namespace rng
