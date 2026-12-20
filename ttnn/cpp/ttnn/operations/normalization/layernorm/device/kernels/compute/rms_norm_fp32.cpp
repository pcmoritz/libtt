// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// Unsharded FP32 RMSNorm. Each core masks padded columns, computes the
// inverse RMS for each row and applies it across all tiles in the row.

#include "rms_norm_fp32.inc"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/transpose_dest.h"
#include "ttnn/operations/normalization/kernel_util/generic/blocked_range.h"
#include "ttnn/operations/normalization/layernorm/device/kernels/layernorm_scaler_tiles.h"

namespace generic = norm::kernel_util::generic;

void kernel_main() {
    namespace rms = fp32_rms;
    constexpr auto W = get_arg(args::W);
    constexpr auto Wt = get_arg(args::Wt);
    constexpr auto tile_width = get_arg(args::tile_width);
    constexpr auto block_size = get_arg(args::block_size);
    constexpr bool streaming = get_arg(args::streaming);
    constexpr auto scaler_tiles = norm::layernorm::reduce_scaler_tile_count(W, tile_width);
    const auto rows = get_arg(args::NCHt);
    DataflowBuffer in(dfb::in), out(dfb::out), scale(dfb::ex2pe), scaler(dfb::scaler), eps(dfb::eps);
#ifdef FUSE_GAMMA
    DataflowBuffer gamma(dfb::gamma);
#endif
    compute_kernel_hw_startup(dfb::in, dfb::scaler, dfb::out);
    scaler.wait_front(scaler_tiles);
    eps.wait_front(1);
    for (uint32_t row = 0; row < rows; ++row) {
        // Accumulate squares by column in DEST across the width, then reduce once.
        // The large-tensor reader streams x twice. The compact reader keeps it in L1.
        tile_regs_acquire();
        copy_init(dfb::in);
        for (auto block : generic::blocks(Wt, block_size)) {
            const uint32_t offset = streaming ? 0 : block.start();
            in.wait_front(offset + block_size);
            for (auto i : block.local()) {
                copy_tile(dfb::in, offset + i, rms::data);
                if constexpr (W % tile_width != 0) {
                    if (block.start() + i == Wt - 1) {
                        // Zero padded columns in DEST, including any NaNs in the padding.
                        transpose_dest_init<true>();
                        transpose_dest<true>(rms::data);
                        fill_tile_init();
                        fill_rows_tile<W % tile_width, tile_width>(rms::data, 0.0f);
                        transpose_dest_init<true>();
                        transpose_dest<true>(rms::data);
                    }
                }
                rms::accumulate_square(block.start() + i == 0);
            }
            if constexpr (streaming) {
                in.pop_front(block_size);
            }
        }
        rms::reduce_columns();
        rms::inverse_rms();

        // A single tile still has x and its scale in DEST. Otherwise save the
        // FP32 column in L1 and reload it alongside each input tile.
        if constexpr (Wt > 1) {
            scale.reserve_back(1);
            rms::finish_tile(rms::stats, dfb::ex2pe);
            scale.push_back(1);
            scale.wait_front(1);
        }
        copy_init(dfb::in);
        for (auto block : generic::blocks(Wt, block_size)) {
            in.wait_front(block_size);
            const uint32_t gamma_offset = streaming ? 0 : block.start();
#ifdef FUSE_GAMMA
            gamma.wait_front(gamma_offset + block_size);
#endif
            out.reserve_back(block_size);
            for (auto i : block.local()) {
                if constexpr (Wt > 1) {
                    rms::load_input_and_scale(dfb::in, i, dfb::ex2pe);
                }
                rms::normalize(gamma_offset + i);
            }
            out.push_back(block_size);
            in.pop_front(block_size);
#ifdef FUSE_GAMMA
            if constexpr (streaming) {
                gamma.pop_front(block_size);
            }
#endif
        }
        if constexpr (Wt > 1) {
            scale.pop_front(1);
        }
    }
#ifdef FUSE_GAMMA
    if (!streaming && rows > 0) {
        gamma.pop_front(generic::blocks(Wt, block_size).total_with_remainder());
    }
#endif
    scaler.pop_front(scaler_tiles);
    eps.pop_front(1);
}
