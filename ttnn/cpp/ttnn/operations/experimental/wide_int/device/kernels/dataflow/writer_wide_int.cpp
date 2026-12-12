// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int writer: stores tiles [first_tile, first_tile + num_tiles) of 64-bit result lanes (see
// wide_int_common.hpp) into the row-major output. A 64-bit output is copied page by page; any other dtype is
// converted lane by lane into a staging buffer laid out like the output pages, then written.

#include "wide_int_common.hpp"

using namespace wide_int;

void kernel_main() {
    constexpr auto op = static_cast<Op>(get_arg(args::op));
    constexpr bool is_signed = get_arg(args::is_signed) != 0;
    constexpr uint32_t eo = get_arg(args::eo);
    constexpr uint32_t bo = get_arg(args::bo);
    constexpr uint32_t pao = get_arg(args::pao);
    constexpr uint32_t wo = get_arg(args::wo);
    constexpr uint32_t lane_stride = get_arg(args::lane_stride);
    constexpr uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    constexpr uint32_t segs = get_arg(args::segs);
    // BitcastToFloat64 turns the lanes' float64 bits into float32 ones here.
    constexpr bool direct = (eo == DType::Int64 || eo == DType::UInt64) && op != Op::BitcastToFloat64;

    const uint32_t first_tile = get_arg(args::first_tile);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    if (num_tiles == 0) {
        return;
    }
    const uint32_t num_rows = get_arg(args::num_rows);

    Noc noc;
    DataflowBuffer out(dfb::out);
    const auto output = TensorAccessor(tensor::output);
#ifdef HAS_STAGE
    DataflowBuffer stage(dfb::stage);
    stage.reserve_back(1);
    const uint32_t stage_base = stage.get_write_ptr();
#endif

    for (uint32_t t = first_tile; t < first_tile + num_tiles; ++t) {
        out.wait_front(1);
        if constexpr (direct) {
            for_each_run<wo, lane_stride, rows_per_tile, segs>(
                t, num_rows, [&](uint32_t row, uint32_t j0, uint32_t, uint32_t lane) {
                    const uint32_t start = j0 * 8;
                    const uint32_t bytes = pao - start < lane_stride * 8 ? pao - start : lane_stride * 8;
                    noc.async_write(
                        out, output, bytes, {.offset_bytes = lane * 8}, {.page_id = row, .offset_bytes = start});
                });
        } else {
#ifdef HAS_STAGE
            const uint32_t lanes = out.get_read_ptr();
            for_each_run<wo, lane_stride, rows_per_tile, segs>(
                t, num_rows, [&](uint32_t row, uint32_t j0, uint32_t j1, uint32_t lane) {
                    // Row k of the tile goes to stage page k; a segment to the stage's start.
                    const uint32_t at = segs == 1 ? lane / lane_stride * pao : 0;
                    for (uint32_t j = j0; j < j1; ++j) {
                        volatile tt_l1_ptr uint32_t* w =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lanes + (lane + j - j0) * 8);
                        uint64_t v = static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32);
                        if constexpr (op == Op::BitcastToFloat64) {
                            v = float32_bits_of_float64(v);
                        }
                        store<eo, op == Op::BitcastToFloat64>(stage_base + at + (j - j0) * bo, v, is_signed);
                    }
                    const uint32_t start = j0 * bo;
                    uint32_t bytes = ((j1 - j0) * bo + 63) / 64 * 64;
                    if (bytes > pao - start) {
                        bytes = pao - start;
                    }
                    noc.async_write(
                        stage, output, bytes, {.offset_bytes = at}, {.page_id = row, .offset_bytes = start});
                });
#endif
        }
        // The lanes (or the stage) are reused once the writes have left L1.
        noc.async_writes_flushed();
        out.pop_front(1);
    }
    noc.async_write_barrier();
}
