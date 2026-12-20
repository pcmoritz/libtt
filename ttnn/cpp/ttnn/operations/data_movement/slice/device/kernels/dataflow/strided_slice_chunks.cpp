// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// Wide row-major slices use the N-D argument layout at every rank. The
// factory assigns chunks of output columns instead of whole rows.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/common/kernels/common.hpp"

void kernel_main() {
    constexpr uint32_t bytes = get_arg(args::compile_time_element_size);
    constexpr uint32_t cols = get_arg(args::chunk_cols);
    constexpr uint32_t alignment = get_arg(args::alignment);
    const uint32_t rank = get_arg(args::tensor_rank);
    const uint32_t first = get_arg(args::start_row_for_this_core);
    const uint32_t count = get_arg(args::num_rows_for_this_core);
    Noc noc;
#ifdef SLICE_READER
    // Five arrays of length rank: input and output sizes, starts, ends, steps.
    const auto src = TensorAccessor(tensor::src);
    DataflowBuffer buffer(dfb::out);
    const uint32_t width = get_vararg(2 * rank - 1);
    const uint32_t start = get_vararg(3 * rank - 1);
    const uint32_t step = get_vararg(5 * rank - 1);
#else
    const auto dst = TensorAccessor(tensor::dst);
    DataflowBuffer buffer(dfb::in);
    const uint32_t width = get_vararg(rank - 1);
#endif
    const uint32_t chunks = 1 + (width - 1) / cols;
    for (uint32_t i = first; i < first + count; ++i) {
        const uint32_t row = i / chunks;
        const uint32_t col = (i % chunks) * cols;
        const uint32_t n = std::min(width - col, cols);
        const uint32_t offset = col * bytes;
        const uint32_t dst_pad = offset % alignment;
#ifdef SLICE_READER
        uint32_t input_row = 0, stride = 1, index = row;
        for (int d = static_cast<int>(rank) - 2; d >= 0; --d) {
            const uint32_t size = get_vararg(rank + d);
            input_row += (get_vararg(2 * rank + d) + (index % size) * get_vararg(4 * rank + d)) * stride;
            stride *= get_vararg(d);
            index /= size;
        }

        // Read only the span needed, aligned down. Put the first sample at
        // or after its destination so we can compact in place in ascending order.
        const uint32_t begin = (start + col * step) * bytes;
        const uint32_t prefix = begin % alignment;
        const uint32_t shift = prefix < dst_pad ? alignment : 0;
        const uint32_t span = ((n - 1) * step + 1) * bytes;
        buffer.reserve_back(1);
        tt::data_movement::common::noc_async_read_sharded(
            noc, buffer.get_write_ptr() + shift, src, input_row, begin - prefix, span + prefix);
        noc.async_read_barrier();
        if (step != 1 || prefix != dst_pad) {
            auto lock = buffer.scoped_write_lock(1);
            using Word = tt::data_movement::common::ByteSizeAddressType<bytes>::type;
            auto data = lock.get_ptr<volatile Word>();
            constexpr uint32_t words = bytes / sizeof(Word);
            for (uint32_t j = 0; j < n; ++j) {
                for (uint32_t w = 0; w < words; ++w) {
                    data[dst_pad / sizeof(Word) + j * words + w] =
                        data[(shift + prefix) / sizeof(Word) + j * step * words + w];
                }
            }
        }
        buffer.push_back(1);
#else
        buffer.wait_front(1);
        tt::data_movement::common::noc_async_write_sharded(
            noc, buffer.get_read_ptr() + dst_pad, dst, row, offset, n * bytes);
        noc.async_writes_flushed();
        buffer.pop_front(1);
#endif
    }
#ifndef SLICE_READER
    noc.async_write_barrier();
#endif
}
