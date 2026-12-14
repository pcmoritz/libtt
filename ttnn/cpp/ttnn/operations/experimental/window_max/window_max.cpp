// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/window_max/window_max.hpp"

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include "ttnn/device.hpp"
#include "ttnn/device_operation.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental {
namespace {
struct WindowMaxInputs {
    std::vector<Tensor> tensors;
};

struct WindowMaxOperation {
    using operation_attributes_t = WindowMaxParams;
    using tensor_args_t = WindowMaxInputs;
    using spec_return_value_t = std::vector<TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;

    static void validate_on_program_cache_miss(const WindowMaxParams& p, const WindowMaxInputs& in) {
        const auto& t = in.tensors;
        const auto& x = t.front();
        const auto& shape = x.logical_shape();
        const uint32_t rank = shape.rank();

        TT_FATAL(p.memory_configs.size() == (t.size() == 4 ? 2 : 1), "Invalid window_max output count");
        TT_FATAL(shape.volume() <= UINT32_MAX && p.shape.volume() <= UINT32_MAX,
                 "window_max offsets must fit in 32 bits");
        TT_FATAL(rank > 0 && rank == p.shape.rank() && rank == p.sizes.size() && rank == p.strides.size() &&
                     rank == p.dilations.size() && rank == p.base_dilations.size() && rank == p.padding.size(),
                 "Inconsistent window_max ranks");
        for (uint32_t d = 0; d < rank; ++d) {
            TT_FATAL(shape[d] && p.shape[d] && p.sizes[d] > 0 && p.strides[d] > 0 && p.dilations[d] > 0 &&
                         p.base_dilations[d] > 0,
                     "Invalid window_max dimension {}", d);
        }
        TT_FATAL(x.dtype() == DataType::FLOAT32 || x.dtype() == DataType::INT32 || x.dtype() == DataType::UINT32,
                 "window_max expects 32-bit values, got {}", x.dtype());
        for (auto& tensor : t) {
            TT_FATAL(tensor.storage_type() == StorageType::DEVICE && tensor.buffer() != nullptr &&
                         tensor.device() == x.device() && tensor.layout() == Layout::TILE &&
                         tensor.tensor_spec().tile() == Tile() &&
                         tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
                     "window_max expects interleaved device tiles");
        }
        if (t.size() > 1) {
            const auto& init = t[t.size() / 2];
            TT_FATAL(init.logical_shape().volume() == 1 && init.dtype() == x.dtype(), "Invalid window_max initializer");
        }
        if (t.size() == 4) {
            TT_FATAL(t[1].logical_shape() == shape && t[1].dtype() == DataType::INT32 &&
                         t[3].logical_shape().volume() == 1 && t[3].dtype() == DataType::INT32,
                     "window_max needs matching int32 indices and scalar initializer");
        }
        for (auto& config : p.memory_configs)
            TT_FATAL(config.memory_layout() == TensorMemoryLayout::INTERLEAVED, "window_max needs interleaved outputs");
    }

    static spec_return_value_t compute_output_specs(const WindowMaxParams& p, const WindowMaxInputs& in) {
        spec_return_value_t specs;
        for (const auto& config : p.memory_configs) {
            DataType dtype = in.tensors.size() == 1 || !specs.empty() ? DataType::INT32 : in.tensors[0].dtype();
            specs.emplace_back(p.shape, TensorLayout(dtype, PageConfig(Layout::TILE), config));
        }
        return specs;
    }

    static tensor_return_value_t create_output_tensors(const WindowMaxParams& p, const WindowMaxInputs& in) {
        tensor_return_value_t outputs;
        for (auto& spec : compute_output_specs(p, in))
            outputs.push_back(create_device_tensor(spec, in.tensors[0].device()));
        return outputs;
    }

    static ProgramDescriptor create_descriptor(const WindowMaxParams& p, const WindowMaxInputs& in,
                                               tensor_return_value_t& outputs) {
        const auto& t = in.tensors;
        const auto& x = t[0].mesh_tensor();
        const auto& shape = x.logical_shape();
        const uint32_t rank = shape.rank();
        const bool paired = t.size() == 4;
        const uint32_t tiles = outputs[0].padded_shape().volume() / 1024;
        const auto grid = x.mutable_device().compute_with_storage_grid_size();
        const uint32_t count = std::min(tiles, static_cast<uint32_t>(grid.x * grid.y));
        const auto cores = num_cores_to_corerangeset(count, grid, true);
        const auto list = corerange_to_cores(cores, count, true);

        // Per input stream: a bounded tile cache, output tile and scalar init.
        constexpr uint32_t slots = 8;
        ProgramDescriptor program;
        program.cbs.push_back(CBDescriptor{
            .total_size = 2 * (slots + 2) * (paired ? 2u : 1u) * 4096,
            .core_ranges = cores,
            .format_descriptors = {
                {CBFormatDescriptor{.buffer_index = 0, .data_format = tt::DataFormat::UInt32, .page_size = 4096}}}});

        // Backward positions address one row per batch in rows_scatter.
        uint32_t span = shape.volume();
        for (uint32_t d = 0;
             d < rank && p.sizes[d] == 1 && p.strides[d] == 1 && !p.padding[d] && shape[d] == p.shape[d]; ++d)
            span /= shape[d];
        std::vector<uint32_t> args = {rank,
                                      static_cast<uint32_t>(t.size()),
                                      p.predicate,
                                      slots,
                                      span,
                                      x.dtype() == DataType::FLOAT32,
                                      x.dtype() == DataType::INT32};
        for (uint32_t d = 0; d < rank; ++d) {
            args.push_back(shape[d]);
            args.push_back(p.shape[d]);
            for (const auto* attr : {&p.sizes, &p.strides, &p.dilations, &p.base_dilations, &p.padding})
                args.push_back((*attr)[d]);
        }
        const auto& ids = t[paired ? 1 : 0].mesh_tensor();
        const auto& init = t[t.size() / 2].mesh_tensor();
        const auto& init_id = t.back().mesh_tensor();
        const auto& out = outputs[0].mesh_tensor();
        const auto& out_ids = outputs.back().mesh_tensor();
        for (auto* tensor : {&x, &ids, &init, &init_id, &out, &out_ids})
            TensorAccessorArgs(*tensor).append_to(args);
        // The two data movers own disjoint 16-row halves of each output tile.
        for (uint32_t half = 0; half < 2; ++half) {
            KernelDescriptor kernel{
                .kernel_source =
                    "ttnn/cpp/ttnn/operations/experimental/window_max/device/kernels/dataflow/window_max.cpp",
                .core_ranges = cores,
                .compile_time_args = args,
                .config = ReaderConfigDescriptor{}};
            if (half)
                kernel.config = WriterConfigDescriptor{};
            for (uint32_t c = 0; c < count; ++c) {
                uint32_t first = c * (tiles / count) + std::min(c, tiles % count);
                uint32_t num = tiles / count + (c < tiles % count);
                kernel.emplace_runtime_args(list[c], {first, num, x, ids, init, init_id, out, out_ids, half});
            }
            program.kernels.push_back(std::move(kernel));
        }
        return program;
    }
};
} // namespace

std::vector<Tensor> window_max(const std::vector<Tensor>& inputs, const WindowMaxParams& params) {
    TT_FATAL(inputs.size() == 1 || inputs.size() == 2 || inputs.size() == 4, "Invalid window_max input count");
    return device_operation::launch<WindowMaxOperation>(params, {.tensors = inputs});
}
} // namespace ttnn::experimental
