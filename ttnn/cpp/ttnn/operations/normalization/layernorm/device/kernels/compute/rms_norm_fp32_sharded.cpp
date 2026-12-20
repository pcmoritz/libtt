// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// Sharded FP32 RMSNorm. Each core sums squares over its own columns.
// The reduction workers combine those sums before computing the inverse
// RMS that all shards of a row use for normalization.

#include "rms_norm_fp32.inc"

void kernel_main() {
    namespace rms = fp32_rms;
#ifndef IDLE_CORE
    constexpr auto width = get_arg(args::block_w);
    constexpr auto height = get_arg(args::block_h);
    constexpr auto tiles = width * height;
    constexpr bool streamed = get_arg(args::in0_streamed);
    DataflowBuffer in(dfb::in0), out(dfb::out), partial(dfb::ex_partial2), global(dfb::ex_global);
    DataflowBuffer scaler(dfb::scaler), eps(dfb::eps);
    compute_kernel_hw_startup(dfb::in0, dfb::out);
    copy_init(dfb::in0);
    if constexpr (streamed) {
        in.wait_front(tiles);
    }

    // Exchange unscaled sums. The existing reader gathers column 0 from each
    // shard, then multicasts the final inverse RMS to the whole group.
    partial.reserve_back(height);
    for (uint32_t row = 0; row < height; ++row) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < width; ++i) {
            copy_tile(dfb::in0, row * width + i, rms::data);
            rms::accumulate_square(i == 0);
        }
        rms::reduce_columns();
        rms::finish_tile(rms::stats, dfb::ex_partial2);
    }
    partial.push_back(height);

#ifdef IS_ALLGATHER_WORKER
    constexpr auto first = get_arg(args::num_blocks_first_stage);
#ifdef TWO_STAGE_REDUCE
    const bool final_stage = get_arg(args::is_second_stage_reader);
    constexpr auto extra = get_arg(args::num_blocks_second_stage) - 1;
    const auto result_id = final_stage ? dfb::ex2pe : dfb::ex2;
#else
    constexpr bool final_stage = true;
    constexpr uint32_t extra = 0;
    constexpr auto result_id = dfb::ex2pe;
#endif
    DataflowBuffer external(dfb::ex_external2), result(result_id), global_scaler(dfb::scaler_global);
    const uint32_t rows = get_arg(args::num_rows_per_all_to_all_worker);
    rms::switch_source(dfb::in0, dfb::ex_external2);
    for (uint32_t row = 0; row < rows; ++row) {
        result.reserve_back(1);
        tile_regs_acquire();
        add_binary_tile_init();
        for (uint32_t i = 0; i < first + (final_stage ? extra : 0); ++i) {
            external.wait_front(1);
            copy_tile(dfb::ex_external2, 0, i == 0 ? rms::stats : rms::data);
            if (i != 0) {
                add_binary_tile(rms::stats, rms::data, rms::stats, VectorMode::C);
            }
            external.pop_front(1);
        }
        if (final_stage) {
            rms::inverse_rms();
        } else {
            // Balance the reader's placeholder tiles on first-stage workers.
            external.wait_front(extra);
            external.pop_front(extra);
        }
        rms::finish_tile(rms::stats, result_id);
        result.push_back(1);
    }
    rms::switch_source(dfb::ex_external2, dfb::in0);
    global_scaler.wait_front(1);
    global_scaler.pop_front(1);
#endif

#ifdef FUSE_GAMMA
    DataflowBuffer gamma(dfb::gamma);
    gamma.wait_front(width);
#endif
    out.reserve_back(tiles);
    for (uint32_t row = 0; row < height; ++row) {
        global.wait_front(1);
        for (uint32_t i = 0; i < width; ++i) {
            rms::load_input_and_scale(dfb::in0, row * width + i, dfb::ex_global);
            rms::normalize(i);
        }
        global.pop_front(1);
    }
    out.push_back(tiles);
#ifdef OUT_SELF_LOOP
    out.wait_front(tiles);
    out.pop_front(tiles);
#endif
    if constexpr (streamed) {
        in.pop_front(tiles);
    }
#ifdef FUSE_GAMMA
    gamma.pop_front(width);
#endif
    scaler.wait_front(1);
    scaler.pop_front(1);
    eps.wait_front(1);
    eps.pop_front(1);
#endif
}
