// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "experimental/kernel_args.h"

namespace wide_int {

constexpr uint32_t lane_stride = get_arg(args::lane_stride);

// A tile holds several whole rows or a segment of one long row.
struct TileRuns {
    uint32_t row, rows, column, columns;

    uint32_t lanes() const { return (rows - 1) * lane_stride + columns; }

    // fn(row, first column, end column, first lane) for each row in the tile.
    template <typename Fn>
    void for_each_run(Fn&& fn) const {
        for (uint32_t r = 0; r < rows; ++r) {
            fn(row + r, column, column + columns, r * lane_stride);
        }
    }
};

inline TileRuns tile_runs(uint32_t t, uint32_t num_rows) {
    constexpr uint32_t wo = get_arg(args::wo);
    constexpr uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    constexpr uint32_t segs = get_arg(args::segs);
    if constexpr (segs == 1) {
        const uint32_t row = t * rows_per_tile;
        const uint32_t rows = num_rows - row < rows_per_tile ? num_rows - row : rows_per_tile;
        return {row, rows, 0, wo};
    } else {
        const uint32_t column = (t % segs) * lane_stride;
        return {t / segs, 1, column, wo - column < lane_stride ? wo - column : lane_stride};
    }
}

}  // namespace wide_int
