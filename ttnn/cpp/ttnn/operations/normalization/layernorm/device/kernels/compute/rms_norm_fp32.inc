// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// FP32 RMSNorm helpers shared by the unsharded and sharded kernels.
// DEST tiles 0 and 1 hold the input and scratch space. Tile 2 holds the
// sum of squares and then the inverse RMS.

#pragma once

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/normalization/kernel_util/generic/bit.h"

namespace fp32_rms {

constexpr uint32_t data = 0;
constexpr uint32_t scratch = 1;
constexpr uint32_t stats = 2;

// Folded BF16 upcasts use SrcA for the input and direct-to-DEST unpacking
// for the FP32 statistics. Pure FP32 rows never need to switch formats.
ALWI void switch_source(uint32_t from, uint32_t to) {
    if constexpr (get_arg(args::bf16_input)) {
        reconfig_data_format_srca(from, to);
        copy_init(to);
    }
}

ALWI void accumulate_square(bool first) {
    // FP32 multiply and add share the same SFPU setup on Blackhole and Wormhole B0.
    mul_binary_tile_init();
    if (first) {
        mul_binary_tile(data, data, stats);
    } else {
        mul_binary_tile(data, data, scratch);
        add_binary_tile(stats, scratch, stats);
    }
}

ALWI void reduce_columns() {
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(stats);
}

ALWI void inverse_rms() {
    const auto reciprocal = norm::kernel_util::generic::bit_cast<uint32_t>(1.0f / get_arg(args::W));
    binop_with_scalar_tile_init();
    mul_unary_tile(stats, reciprocal, VectorMode::C);
    add_unary_tile(stats, get_arg(args::epsilon), VectorMode::C);
    rsqrt_tile_init();
    rsqrt_tile(stats, VectorMode::C);
}

ALWI void finish_tile(uint32_t dst, uint32_t output) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(dst, output);
    tile_regs_release();
}

ALWI void load_input_and_scale(uint32_t input, uint32_t index, uint32_t scale) {
    tile_regs_acquire();
    copy_tile(input, index, data);
    switch_source(input, scale);
    copy_tile(scale, 0, stats);
    switch_source(scale, input);
}

ALWI void normalize([[maybe_unused]] uint32_t index) {
#ifdef FUSE_GAMMA
    copy_tile(dfb::gamma, index, scratch);
#endif
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(data, stats);
#ifdef FUSE_GAMMA
    sfpu_mul_bcast_row_init();
    sfpu_mul_bcast_row(data, scratch);
#endif
    finish_tile(data, dfb::out);
}

}  // namespace fp32_rms
