// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int compute: per tile of 64-bit lanes (see dataflow/wide_int_common.hpp), unpacks the inputs into DEST tiles
// 0, 1 and 2 as Int32 tiles (32-bit DEST, unpacked straight to DEST so all 32 bits stay), runs the operation on the
// SFPU into tile 0 (wide_int_sfpu.h) and packs tile 0. (Copy and the float64 bitcasts run without it: the writer
// takes the reader's lanes.)

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/mul_int_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/wide_int/wide_int_op.hpp"
#include "wide_int_sfpu.h"

void kernel_main() {
    constexpr auto op = static_cast<ttnn::experimental::WideIntOp>(get_arg(args::op));
    constexpr bool is_signed = get_arg(args::is_signed) != 0;
    constexpr uint32_t wo = get_arg(args::wo);
    constexpr uint32_t lane_stride = get_arg(args::lane_stride);
    constexpr uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    constexpr uint32_t segs = get_arg(args::segs);
    const uint32_t first_tile = get_arg(args::first_tile);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t num_rows = get_arg(args::num_rows);

    DataflowBuffer in0(dfb::in0);
#ifdef HAS_IN1
    DataflowBuffer in1(dfb::in1);
#endif
#ifdef HAS_IN2
    DataflowBuffer in2(dfb::in2);
#endif
    DataflowBuffer out(dfb::out);

    compute_kernel_hw_startup(dfb::in0, dfb::out);
    MATH((SFPU_BINARY_INIT(mul_int32)));
    for (uint32_t t = first_tile; t < first_tile + num_tiles; ++t) {
        tile_regs_acquire();
        in0.wait_front(1);
        copy_init(dfb::in0);
        copy_tile(dfb::in0, 0, 0);
#ifdef HAS_IN1
        in1.wait_front(1);
        copy_init(dfb::in1);
        copy_tile(dfb::in1, 0, 1);
#endif
#ifdef HAS_IN2
        in2.wait_front(1);
        copy_init(dfb::in2);
        copy_tile(dfb::in2, 0, 2);
#endif
        // The lanes that hold elements (dataflow/wide_int_common.hpp's for_each_run), in groups of 32.
        uint32_t lanes;
        if constexpr (segs == 1) {
            const uint32_t r0 = t * rows_per_tile;
            const uint32_t rows = r0 + rows_per_tile < num_rows ? rows_per_tile : num_rows - r0;
            lanes = (rows - 1) * lane_stride + wo;
        } else {
            const uint32_t j0 = (t % segs) * lane_stride;
            lanes = wo - j0 < lane_stride ? wo - j0 : lane_stride;
        }
        MATH((ckernel::sfpu::wide_int_tile<op, is_signed>((lanes + 31) / 32)));
        tile_regs_commit();

        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, dfb::out);
        tile_regs_release();
        out.push_back(1);

        in0.pop_front(1);
#ifdef HAS_IN1
        in1.pop_front(1);
#endif
#ifdef HAS_IN2
        in2.pop_front(1);
#endif
    }
}
