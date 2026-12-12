// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/operations/experimental/wide_int/wide_int_op.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

// Which input element each output element reads: output element (i_0, ..., i_{R-1}) reads the input element with
// row-major index offset + sum_k i_k * strides[k]. A zero stride broadcasts.
// UpdateSlice uses a view for the base only. Its update and starts are dense.
struct WideIntView {
    uint64_t offset = 0;
    std::vector<uint64_t> strides;
};

// is_signed selects signed or unsigned 64-bit arithmetic and comparison; each input is read as its own dtype
// (sign- or zero-extended).
ttnn::Tensor wide_int(
    WideIntOp op,
    const std::vector<ttnn::Tensor>& inputs,
    const std::vector<WideIntView>& views,
    const ttnn::Shape& output_shape,
    tt::tt_metal::DataType output_dtype,
    bool is_signed,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt);

// The view of `input_shape` broadcast (numpy rules, aligned at the last dimension) to `output_shape`.
WideIntView wide_int_broadcast_view(const ttnn::Shape& input_shape, const ttnn::Shape& output_shape);

// wide_int with every input broadcast to the shape of their numpy broadcast.
ttnn::Tensor wide_int_eltwise(
    WideIntOp op,
    const std::vector<ttnn::Tensor>& inputs,
    tt::tt_metal::DataType output_dtype,
    bool is_signed,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt);

}  // namespace ttnn::experimental
