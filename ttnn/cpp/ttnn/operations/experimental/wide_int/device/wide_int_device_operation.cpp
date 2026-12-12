// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/wide_int/device/wide_int_device_operation.hpp"

#include "ttnn/device_operation.hpp"

namespace ttnn::experimental::prim {

using tt::tt_metal::DataType;
using tt::tt_metal::Layout;

namespace {

uint32_t num_inputs(const WideIntInputs& in) { return 1 + in.b.has_value() + in.c.has_value(); }

void validate_input(const Tensor& t, const char* name) {
    TT_FATAL(
        t.storage_type() == ttnn::StorageType::DEVICE && t.buffer() != nullptr,
        "wide_int: input {} must be an allocated device tensor",
        name);
    TT_FATAL(t.layout() == Layout::ROW_MAJOR, "wide_int: input {} must be row-major, got {}", name, t.layout());
    TT_FATAL(
        t.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
        "wide_int: input {} must be interleaved",
        name);
    (void)wide_int_dtype_code(t.dtype());
}

}  // namespace

WideIntOperation::program_factory_t WideIntOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return WideIntProgramFactory{};
}

void WideIntOperation::validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& in) {
    const auto arity = wide_int_num_inputs(attrs.op);
    TT_FATAL(arity != 0, "wide_int: invalid opcode {}", static_cast<uint32_t>(attrs.op));
    TT_FATAL(
        num_inputs(in) == arity,
        "wide_int: op {} takes {} inputs, got {}",
        static_cast<uint32_t>(attrs.op),
        arity,
        num_inputs(in));
    TT_FATAL(!in.c.has_value() || in.b.has_value(), "wide_int: input c needs input b");
    TT_FATAL(attrs.views.size() == num_inputs(in), "wide_int: expected a view per input");
    const uint32_t rank = std::max<uint32_t>(attrs.output_shape.rank(), 1);
    TT_FATAL(rank <= kWideIntMaxRank, "wide_int: rank {} exceeds {}", rank, kWideIntMaxRank);
    validate_input(in.a, "a");
    if (in.b) {
        validate_input(*in.b, "b");
    }
    if (in.c) {
        validate_input(*in.c, "c");
    }
    if (attrs.op == WideIntOp::UpdateSlice) {
        const auto& shape = in.b->logical_shape();
        TT_FATAL(shape.rank() == attrs.output_shape.rank() && shape.rank() == rank &&
                     in.c->logical_shape().volume() == rank,
                 "wide_int: invalid update rank");
        for (uint32_t k = 0; k < rank; ++k) {
            TT_FATAL(shape[k] <= attrs.output_shape[k], "wide_int: update exceeds output shape");
        }
    }
    const Tensor* inputs[] = {&in.a, in.b ? &*in.b : nullptr, in.c ? &*in.c : nullptr};
    for (size_t n = 0; n < attrs.views.size(); ++n) {
        const auto& view = attrs.views[n];
        TT_FATAL(
            view.strides.size() == attrs.output_shape.rank() || (attrs.output_shape.rank() == 0 && view.strides.size() <= 1),
            "wide_int: a view needs one stride per output dimension");
        // UpdateSlice reads the update and starts densely, not through views.
        if (attrs.op != WideIntOp::UpdateSlice || n == 0) {
            TT_FATAL(
                wide_int_view_fits(
                    inputs[n]->logical_shape().volume(),
                    view.offset,
                    attrs.output_shape.rank(),
                    attrs.output_shape,
                    view.strides),
                "wide_int: view {} exceeds its input",
                n);
        }
    }
    (void)wide_int_dtype_code(attrs.output_dtype);
    TT_FATAL(
        attrs.output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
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
    return ttnn::create_device_tensor(compute_output_specs(attrs, in), in.a.device());
}

}  // namespace ttnn::experimental::prim
