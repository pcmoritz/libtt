// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace wide_int {

// A tile holds several whole rows spaced lane_stride lanes apart, or a
// segment of one long row. The same geometry drives data movement and SFPU.
struct TileRuns {
    uint32_t row, rows, column, columns;
    uint32_t lanes(uint32_t lane_stride) const { return (rows - 1) * lane_stride + columns; }
};

template <uint32_t wo, uint32_t lane_stride, uint32_t rows_per_tile, uint32_t segs>
inline TileRuns tile_runs(uint32_t t, uint32_t num_rows) {
    if constexpr (segs == 1) {
        const uint32_t row = t * rows_per_tile;
        const uint32_t rows = num_rows - row < rows_per_tile ? num_rows - row : rows_per_tile;
        return {row, rows, 0, wo};
    } else {
        const uint32_t column = (t % segs) * lane_stride;
        return {t / segs, 1, column, wo - column < lane_stride ? wo - column : lane_stride};
    }
}

// fn(row, j0, j1, lane) for elements [j0, j1) of an output row, starting at lane.
template <uint32_t wo, uint32_t lane_stride, uint32_t rows_per_tile, uint32_t segs, typename Fn>
inline void for_each_run(uint32_t t, uint32_t num_rows, Fn&& fn) {
    const auto runs = tile_runs<wo, lane_stride, rows_per_tile, segs>(t, num_rows);
    for (uint32_t r = 0; r < runs.rows; ++r) {
        fn(runs.row + r, runs.column, runs.column + runs.columns, r * lane_stride);
    }
}

}  // namespace wide_int
