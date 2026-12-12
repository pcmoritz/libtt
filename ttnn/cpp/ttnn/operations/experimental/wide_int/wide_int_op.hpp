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

}  // namespace ttnn::experimental
