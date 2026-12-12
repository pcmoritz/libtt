// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace ttnn::experimental {

// Element-wise integer operations computed in 64 bits, on the SFPU. Inputs and the output are
// row-major interleaved tensors of any integer dtype (INT64, UINT64, INT32, UINT32, UINT16, UINT8, INT8) or
// FLOAT32/BFLOAT16 (converted to and from 64-bit integers, truncating toward zero and saturating).
enum class WideIntOp : uint32_t {
    // One input. Copy converts dtypes and, through the input view, slices, reshapes, broadcasts and permutes.
    Copy = 0,
    Neg = 1,
    BitwiseNot = 2,
    Abs = 3,
    Sign = 4,  // -1, 0 or 1
    HighWord = 5,  // bits 32..63, zero-extended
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
    JoinWords = 23,  // low 32 bits of input 0 followed by low 32 bits of input 1
    Mod = 24,  // remainder with the sign of the divisor, zero for a zero divisor (JAX %)
    Eq = 30,  // comparisons write 1 or 0 in the output dtype
    Ne = 31,
    Lt = 32,
    Le = 33,
    Gt = 34,
    Ge = 35,
    // Three inputs.
    Where = 40,  // a nonzero input 0 selects input 1
    Clamp = 41,  // clamp(min = input 0, input 1, max = input 2)
    UpdateSlice = 42,  // copy input 0 with input 1 at the clamped start indices in input 2
    // The device holds float64 as float32: the float64 with input bits, to a float output, and the float64 bits
    // of a float input.
    BitcastToFloat64 = 50,
    Float64Bits = 51,
};

// Shared by the compiler, host validation and device kernels.
constexpr uint32_t kWideIntMaxRank = 8;
enum class WideIntDtype : uint32_t {
    Int64 = 0,
    UInt64 = 1,
    Int32 = 2,
    UInt32 = 3,
    UInt16 = 4,
    UInt8 = 5,
    Int8 = 6,
    Float32 = 7,
    BFloat16 = 8,
};

// Zero denotes an invalid opcode, including gaps between enum values.
constexpr uint32_t wide_int_num_inputs(WideIntOp op) {
    switch (op) {
        case WideIntOp::Copy:
        case WideIntOp::Neg:
        case WideIntOp::BitwiseNot:
        case WideIntOp::Abs:
        case WideIntOp::Sign:
        case WideIntOp::HighWord:
        case WideIntOp::BitcastToFloat64:
        case WideIntOp::Float64Bits: return 1;
        case WideIntOp::Add:
        case WideIntOp::Sub:
        case WideIntOp::Mul:
        case WideIntOp::Div:
        case WideIntOp::Rem:
        case WideIntOp::BitwiseAnd:
        case WideIntOp::BitwiseOr:
        case WideIntOp::BitwiseXor:
        case WideIntOp::ShiftLeft:
        case WideIntOp::ShiftRightArithmetic:
        case WideIntOp::ShiftRightLogical:
        case WideIntOp::Min:
        case WideIntOp::Max:
        case WideIntOp::JoinWords:
        case WideIntOp::Mod:
        case WideIntOp::Eq:
        case WideIntOp::Ne:
        case WideIntOp::Lt:
        case WideIntOp::Le:
        case WideIntOp::Gt:
        case WideIntOp::Ge: return 2;
        case WideIntOp::Where:
        case WideIntOp::Clamp:
        case WideIntOp::UpdateSlice: return 3;
    }
    return 0;
}

// Nonnegative views only. Subtract from the available range to avoid overflow
// in offset + sum((dim - 1) * stride). Empty outputs read no elements.
template <typename Shape, typename Strides>
bool wide_int_view_fits(uint64_t elements, uint64_t offset, uint32_t rank, const Shape& shape, const Strides& strides) {
    for (uint32_t k = 0; k < rank; ++k) {
        if (shape[k] == 0) {
            return true;
        }
    }
    if (offset >= elements) {
        return false;
    }
    uint64_t remaining = elements - 1 - offset;
    for (uint32_t k = 0; k < rank; ++k) {
        const uint64_t steps = shape[k] - 1;
        if (steps && static_cast<uint64_t>(strides[k]) > remaining / steps) {
            return false;
        }
        remaining -= steps * strides[k];
    }
    return true;
}

}  // namespace ttnn::experimental
