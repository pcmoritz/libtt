// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/wide_int/device/wide_int_device_operation.hpp"

#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

using tt::tt_metal::Layout;
using tt::tt_metal::TensorMemoryLayout;

WideIntOperation::program_factory_t WideIntOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return WideIntProgramFactory{};
}

void WideIntOperation::validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& in) {
    const auto& inputs = in.tensors;
    const auto& output = attrs.output_shape;
    const auto rank = output.rank();
    const auto arity = wide_int_num_inputs(attrs.op);
    TT_FATAL(arity != 0, "wide_int: invalid opcode {}", static_cast<uint32_t>(attrs.op));
    TT_FATAL(inputs.size() == arity, "wide_int: expected {} inputs, got {}", arity, inputs.size());
    TT_FATAL(attrs.views.size() == arity, "wide_int: expected a view per input");
    TT_FATAL(rank <= kWideIntMaxRank, "wide_int: rank {} exceeds {}", rank, kWideIntMaxRank);

    for (size_t n = 0; n < arity; ++n) {
        const auto& t = inputs[n];
        TT_FATAL(t.storage_type() == StorageType::DEVICE && t.buffer(), "wide_int: input {} must be on device", n);
        TT_FATAL(t.layout() == Layout::ROW_MAJOR, "wide_int: input {} must be row-major", n);
        TT_FATAL(
            t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "wide_int: input {} must be interleaved",
            n);
        (void)wide_int_dtype_code(t.dtype());
        const auto& view = attrs.views[n];
        TT_FATAL(
            view.strides.size() == rank || (rank == 0 && view.strides.size() == 1),
            "wide_int: a view needs one stride per output dimension");
        if (attrs.op != WideIntOp::UpdateSlice || n == 0) {
            TT_FATAL(
                wide_int_view_fits(t.logical_shape().volume(), view.offset, rank, output, view.strides),
                "wide_int: view {} exceeds its input",
                n);
        }
    }
    // UpdateSlice reads the update and starts densely.
    if (attrs.op == WideIntOp::UpdateSlice) {
        const auto& update = inputs[1].logical_shape();
        TT_FATAL(
            rank && update.rank() == rank && inputs[2].logical_shape().volume() == rank,
            "wide_int: invalid update rank");
        for (uint32_t k = 0; k < rank; ++k) {
            TT_FATAL(update[k] <= output[k], "wide_int: update exceeds output shape");
        }
    }
    (void)wide_int_dtype_code(attrs.output_dtype);
    TT_FATAL(
        attrs.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "wide_int: the output must be interleaved");
}

WideIntOperation::spec_return_value_t WideIntOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t&) {
    return tt::tt_metal::TensorSpec(
        attrs.output_shape,
        tt::tt_metal::TensorLayout(
            attrs.output_dtype, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), attrs.output_mem_config));
}

WideIntOperation::tensor_return_value_t WideIntOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& in) {
    return ttnn::create_device_tensor(compute_output_specs(attrs, in), in.tensors.front().device());
}

}  // namespace ttnn::experimental::prim
