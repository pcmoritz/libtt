// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// rows_scatter's put mode, an overwrite of whole rows after the table was
// copied to the output: writes each position's source row over its output row
// in place. Pages are spread over the DRAM banks in turn, so the S pages of a
// row (S a multiple of the bank count) sit in each bank as one block of
// S / num_banks consecutive aligned pages, in the source and the output alike:
// a row moves as num_banks block copies, in chunks of up to chunk_pages pages,
// rather than as S page copies (Qwen4's [9, 8192, 9] short-convolution state:
// 8192 pages of 18 bytes). This core copies units [first_unit, first_unit +
// num_units) of every row, unit u being chunk u / num_banks of bank
// u % num_banks's block, for the positions in order: a duplicate's last update
// wins, as in rows_scatter.

#include <array>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/experimental/indexed_rows/device/kernels/indexed_rows_common.hpp"

void kernel_main() {
    using namespace indexed_rows;
    constexpr uint32_t K = get_arg(args::num_components);
    constexpr bool index_unsigned = get_arg(args::index_unsigned) != 0;
    constexpr bool index_shared = get_arg(args::index_shared) != 0;
    constexpr uint32_t W = get_arg(args::window);
    constexpr uint32_t M = get_arg(args::positions);
    constexpr uint32_t N = get_arg(args::rows_per_batch);
    constexpr uint32_t S = get_arg(args::pages_per_row);
    constexpr uint32_t index_stride = get_arg(args::index_stride);  // words between components
    constexpr uint32_t index_batch = get_arg(args::index_batch);    // positions per chunk
    constexpr uint32_t batches = get_arg(args::batches);
    constexpr uint32_t num_banks = get_arg(args::num_banks);
    constexpr uint32_t aligned_page = get_arg(args::aligned_page);
    constexpr uint32_t chunk_pages = get_arg(args::chunk_pages);
    constexpr std::array<uint32_t, K> sizes{ROWS_SIZES};
    constexpr std::array<uint32_t, K> windows{ROWS_WINDOWS};
    constexpr std::array<uint32_t, K> strides{ROWS_STRIDES};
    constexpr uint32_t block_pages = S / num_banks;
    static_assert(S % num_banks == 0, "a row's pages fill every bank alike");

    const uint32_t first_unit = get_arg(args::first_unit);
    const uint32_t num_units = get_arg(args::num_units);

    DataflowBuffer index(dfb::index);
    DataflowBuffer chunk(dfb::chunk);
    const auto output = TensorAccessor(tensor::output);
    const auto indices = TensorAccessor(tensor::indices);
    const auto source = TensorAccessor(tensor::source);
    Noc noc;

    chunk.reserve_back(1);
    const uint32_t l1 = chunk.get_write_ptr();
    for (uint32_t b = 0; b < batches; ++b) {
        for (uint32_t m0 = 0; m0 < M; m0 += index_batch) {
            const uint32_t n = M - m0 < index_batch ? M - m0 : index_batch;
            const uint32_t index_l1 =
                stream_index(noc, index, indices, K, index_stride * sizeof(uint32_t), index_shared ? 0 : b, m0, n);
            for (uint32_t i = 0; i < n; ++i) {
                const auto* position = reinterpret_cast<const uint32_t*>(index_l1) + i;
                const Coords<K> coords = decode<K, index_unsigned>(position, index_stride, sizes, windows);
                if (coords.out_of_bounds) {
                    continue;  // StableHLO drops out-of-bounds updates
                }
                const uint32_t m = m0 + i;
                for (uint32_t j = 0; j < W; ++j) {
                    const uint32_t dst_base = (b * N + window_row<K, K>(coords, j, windows, strides)) * S;
                    const uint32_t src_base = ((b * M + m) * W + j) * S;
                    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
                        const uint32_t bank = u % num_banks;
                        const uint32_t p0 = (u / num_banks) * chunk_pages;
                        if (p0 >= block_pages) {
                            continue;
                        }
                        const uint32_t pages = block_pages - p0 < chunk_pages ? block_pages - p0 : chunk_pages;
                        const uint32_t first = bank + p0 * num_banks;
                        noc.async_read(
                            PrecomposedUnicastEndpoint{},
                            CoreLocalMem<uint32_t>(l1),
                            pages * aligned_page,
                            {.noc_addr = source.get_noc_addr(src_base + first, 0)},
                            {.offset_bytes = 0});
                        noc.async_read_barrier();
                        noc.async_write(
                            CoreLocalMem<uint32_t>(l1),
                            PrecomposedUnicastEndpoint{},
                            pages * aligned_page,
                            {.offset_bytes = 0},
                            {.noc_addr = output.get_noc_addr(dst_base + first, 0)});
                        noc.async_write_barrier();
                    }
                }
            }
            index.pop_front(1);
        }
    }
}
