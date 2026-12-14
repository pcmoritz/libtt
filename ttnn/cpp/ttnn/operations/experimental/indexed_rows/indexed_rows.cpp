// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/indexed_rows/indexed_rows.hpp"

#include <tt-metalium/mesh/allocator.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/experimental/indexed_rows/device/indexed_rows_device_operation.hpp"

namespace ttnn::experimental {

ttnn::Tensor rows_gather(
    const ttnn::Tensor& table,
    const ttnn::Tensor& indices,
    const IndexedRowsSpec& spec,
    bool fill_out_of_bounds,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    using Op = prim::RowsGatherOperation;
    prim::IndexedRowsParams params{
        .sizes = spec.sizes,
        .windows = spec.windows,
        .column = spec.column,
        .fill_out_of_bounds = fill_out_of_bounds,
        .output_mem_config = memory_config.value_or(table.memory_config())};
    prim::IndexedRowsInputs inputs{.table = table, .indices = indices};
    // Nothing to gather: the kernels have no work to split.
    if (indices.logical_shape()[2] == 0 || table.logical_volume() == 0) {
        prim::validate_indexed_rows(params, inputs, /*scatter=*/false);
        return Op::create_output_tensors(params, inputs)[0];
    }
    return ttnn::device_operation::launch<Op>(params, inputs)[0];
}

ttnn::Tensor rows_scatter(
    const ttnn::Tensor& table,
    const ttnn::Tensor& indices,
    const ttnn::Tensor& source,
    const IndexedRowsSpec& spec,
    RowsReduce reduce,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    using Op = prim::RowsScatterOperation;
    prim::IndexedRowsParams params{
        .sizes = spec.sizes,
        .windows = spec.windows,
        .column = spec.column,
        .reduce = reduce,
        .output_mem_config = memory_config.value_or(table.memory_config())};
    prim::IndexedRowsInputs inputs{.table = table, .indices = indices, .source = source};
    if (table.logical_volume() == 0) {
        prim::validate_indexed_rows(params, inputs, /*scatter=*/true);
        return Op::create_output_tensors(params, inputs)[0];
    }
    // An overwrite of whole rows of short pages (Qwen4's [9, 8192, 9]
    // short-convolution state: 8192 pages of 18 bytes a row) copies the table
    // by DRAM bank regions (ttnn::copy) and then writes the updated rows over
    // the copy a bank block at a time, instead of streaming every page.
    const auto is_dram_rows = [](const ttnn::Tensor& t) {
        return t.layout() == Layout::ROW_MAJOR && t.buffer() != nullptr &&
               t.memory_config() == ttnn::DRAM_MEMORY_CONFIG;
    };
    if (reduce == RowsReduce::None && !spec.column && is_dram_rows(table) && is_dram_rows(source) &&
        params.output_mem_config == ttnn::DRAM_MEMORY_CONFIG && table.dtype() == source.dtype() &&
        table.buffer()->page_size() == source.buffer()->page_size() && table.buffer()->page_size() <= 256 &&
        table.buffer()->aligned_page_size() == source.buffer()->aligned_page_size()) {
        prim::validate_indexed_rows(params, inputs, /*scatter=*/true);
        const uint32_t num_banks = table.device()->allocator()->get_num_banks(tt::tt_metal::BufferType::DRAM);
        if (prim::indexed_rows_table(params, table).S % num_banks == 0) {
            ttnn::Tensor out = Op::create_output_tensors(params, inputs)[0];
            ttnn::copy(table, out);
            params.put_banks = true;
            prim::IndexedRowsInputs put{.table = out, .indices = indices, .source = source};
            return ttnn::device_operation::launch<Op>(params, put)[0];
        }
    }
    return ttnn::device_operation::launch<Op>(params, inputs)[0];
}

}  // namespace ttnn::experimental
