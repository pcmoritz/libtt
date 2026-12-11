// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/wide_int/wide_int.hpp"

#include <algorithm>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/experimental/wide_int/device/wide_int_device_operation.hpp"

namespace ttnn::experimental {

ttnn::Tensor wide_int(
    WideIntOp op,
    const std::vector<ttnn::Tensor>& inputs,
    const std::vector<WideIntView>& views,
    const ttnn::Shape& output_shape,
    tt::tt_metal::DataType output_dtype,
    bool is_signed,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    using Op = prim::WideIntOperation;
    TT_FATAL(!inputs.empty() && inputs.size() <= 3, "wide_int: expected 1 to 3 inputs, got {}", inputs.size());
    TT_FATAL(views.size() == inputs.size(), "wide_int: expected a view per input");
    prim::WideIntInputs in{.a = inputs[0]};
    if (inputs.size() > 1) {
        in.b = inputs[1];
    }
    if (inputs.size() > 2) {
        in.c = inputs[2];
    }
    return ttnn::device_operation::launch<Op>(
        {.op = op,
         .views = views,
         .output_shape = output_shape,
         .output_dtype = output_dtype,
         .is_signed = is_signed,
         .output_mem_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG)},
        in);
}

WideIntView wide_int_broadcast_view(const ttnn::Shape& input_shape, const ttnn::Shape& output_shape) {
    const int out_rank = static_cast<int>(output_shape.rank());
    const int in_rank = static_cast<int>(input_shape.rank());
    TT_FATAL(in_rank <= out_rank, "wide_int: cannot broadcast {} to {}", input_shape, output_shape);
    WideIntView view{.offset = 0, .strides = std::vector<uint64_t>(out_rank, 0)};
    uint64_t stride = 1;
    for (int k = 1; k <= in_rank; ++k) {
        const uint32_t in_dim = input_shape[-k];
        const uint32_t out_dim = output_shape[-k];
        TT_FATAL(
            in_dim == out_dim || in_dim == 1, "wide_int: cannot broadcast {} to {}", input_shape, output_shape);
        view.strides[out_rank - k] = in_dim == 1 ? 0 : stride;
        stride *= in_dim;
    }
    return view;
}

ttnn::Tensor wide_int_eltwise(
    WideIntOp op,
    const std::vector<ttnn::Tensor>& inputs,
    tt::tt_metal::DataType output_dtype,
    bool is_signed,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    TT_FATAL(!inputs.empty(), "wide_int_eltwise: no inputs");
    // numpy broadcast of the input shapes
    size_t rank = 0;
    for (const auto& t : inputs) {
        rank = std::max<size_t>(rank, t.logical_shape().rank());
    }
    ttsl::SmallVector<uint32_t> dims(rank, 1);
    for (const auto& t : inputs) {
        const auto& s = t.logical_shape();
        for (size_t k = 1; k <= s.rank(); ++k) {
            const uint32_t d = s[-static_cast<int>(k)];
            uint32_t& o = dims[rank - k];
            TT_FATAL(o == 1 || d == 1 || o == d, "wide_int_eltwise: shapes do not broadcast");
            o = d == 1 ? o : d;
        }
    }
    const ttnn::Shape output_shape(dims);
    std::vector<WideIntView> views;
    for (const auto& t : inputs) {
        views.push_back(wide_int_broadcast_view(t.logical_shape(), output_shape));
    }
    return wide_int(op, inputs, views, output_shape, output_dtype, is_signed, memory_config);
}

}  // namespace ttnn::experimental
