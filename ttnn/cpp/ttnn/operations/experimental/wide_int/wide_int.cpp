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
    TT_FATAL(!inputs.empty(), "wide_int: no inputs");
    return ttnn::device_operation::launch<Op>(
        {.op = op,
         .views = views,
         .output_shape = output_shape,
         .output_dtype = output_dtype,
         .is_signed = is_signed,
         .output_mem_config = memory_config.value_or(ttnn::DRAM_MEMORY_CONFIG)},
        {.tensors = inputs});
}

ttnn::Tensor wide_int_eltwise(
    WideIntOp op,
    const std::vector<ttnn::Tensor>& inputs,
    tt::tt_metal::DataType output_dtype,
    bool is_signed,
    const std::optional<ttnn::MemoryConfig>& memory_config) {
    // Align trailing dimensions. Singleton and missing dimensions have zero stride.
    size_t rank = 0;
    for (const auto& t : inputs) {
        rank = std::max<size_t>(rank, t.logical_shape().rank());
    }
    ttsl::SmallVector<uint32_t> dims(rank, 1);
    std::vector<WideIntView> views;
    for (const auto& t : inputs) {
        const auto& shape = t.logical_shape();
        auto& strides = views.emplace_back().strides;
        strides.resize(rank);
        uint64_t stride = 1;
        for (size_t k = 1; k <= shape.rank(); ++k) {
            const uint32_t dim = shape[-static_cast<int>(k)];
            if (dim == 1) {
                continue;
            }
            auto& out = dims[rank - k];
            TT_FATAL(out == 1 || out == dim, "wide_int_eltwise: shapes do not broadcast");
            out = dim;
            strides[rank - k] = stride;
            stride *= dim;
        }
    }
    return wide_int(op, inputs, views, ttnn::Shape(dims), output_dtype, is_signed, memory_config);
}

}  // namespace ttnn::experimental
