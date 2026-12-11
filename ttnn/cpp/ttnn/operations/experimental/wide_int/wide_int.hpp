// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

// Element-wise integer operations computed in 64 bits, on the data movement cores. Inputs and the output are
// row-major interleaved tensors of any integer dtype (INT64, UINT64, INT32, UINT32, UINT16, UINT8, INT8) or
// FLOAT32/BFLOAT16 (converted to and from 64-bit integers, truncating toward zero and saturating).
enum class WideIntOp : uint32_t {
    // One input. Copy converts dtypes and, through the input view, slices, reshapes, broadcasts and permutes.
    Copy = 0,
    Neg = 1,
    BitwiseNot = 2,
    Abs = 3,
    Sign = 4,  // -1, 0 or 1
    // Two inputs.
    Add = 10,
    Sub = 11,
    Mul = 12,
    Div = 13,  // truncating; x / 0 is -1 (all ones), INT64_MIN / -1 is INT64_MIN, as in XLA
    Rem = 14,  // truncating (sign of the dividend); x % 0 is x
    BitwiseAnd = 15,
    BitwiseOr = 16,
    BitwiseXor = 17,
    ShiftLeft = 18,             // shifts of 64 or more give 0
    ShiftRightArithmetic = 19,  // shifts of 64 or more give the sign
    ShiftRightLogical = 20,
    Min = 21,
    Max = 22,
    Eq = 30,  // comparisons write 1 or 0 in the output dtype
    Ne = 31,
    Lt = 32,
    Le = 33,
    Gt = 34,
    Ge = 35,
    // Three inputs: input 0 is the condition (non-zero selects input 1).
    Where = 40,
    Clamp = 41,  // clamp(min = input 0, input 1, max = input 2)
    // The device holds float64 as float32: the float64 with input bits, to a float output, and the float64 bits
    // of a float input.
    BitcastToFloat64 = 50,
    Float64Bits = 51,
};

// Which input element each output element reads: output element (i_0, ..., i_{R-1}) reads the input element with
// row-major index offset + sum_k i_k * strides[k], mod 2^32 (an offset may be negative, in two's complement, for a
// view that only Where's unselected elements would read outside the input). strides has one entry per output
// dimension; 0 broadcasts.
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
