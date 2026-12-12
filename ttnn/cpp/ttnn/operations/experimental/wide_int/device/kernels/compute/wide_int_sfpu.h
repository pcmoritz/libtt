// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int's 64-bit integer operations on the SFPU. DEST tiles 0, 1 and 2 hold the inputs a, b and c as 64-bit
// lanes (see dataflow/wide_int_common.hpp): in each face, sfpi row 2d holds the low words and row 2d + 1 the high
// words of the same 32 lanes. The result goes to tile 0. Everything is branch-free: comparisons give 0/1 bits
// from the borrow of a subtraction, and selects use all-ones masks.

#pragma once

#ifdef TRISC_MATH
#include "ckernel_sfpu_mul_int32.h"  // mul_uint32_wrapping
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {
namespace wide_int_sfpu {

using Op = ttnn::experimental::WideIntOp;

using sfpi::vInt;
using sfpi::vUInt;

// sfpi rows of tiles 0, 1 and 2.
constexpr int kA = 0, kB = 32, kC = 64;

struct U64 {
    vUInt lo, hi;
};

template <int row>
sfpi_inline vUInt get() {
    return sfpi::dst_reg[row].mode<sfpi::DataLayout::U32>();
}

template <int row>
sfpi_inline void put(vUInt v) {
    sfpi::dst_reg[row].mode<sfpi::DataLayout::U32>() = v;
}

template <int slot>
sfpi_inline U64 ld() {
    return {get<slot>(), get<slot + 1>()};
}

template <int slot = kA>
sfpi_inline void st(const U64& v) {
    put<slot>(v.lo);
    put<slot + 1>(v.hi);
}

// Each bit of m selects the corresponding bit of x (1) or y (0).
sfpi_inline vUInt blend(vUInt m, vUInt x, vUInt y) { return y ^ ((x ^ y) & m); }

// The top bit of x - y (including a borrow in) gives the order when the top bits match.
// Otherwise the operand with the top bit set is larger unsigned, smaller signed.
template <bool is_signed = false>
sfpi_inline vUInt less(vUInt x, vUInt y, vUInt diff) {
    return blend(x ^ y, is_signed ? x : y, diff) >> 31;
}

sfpi_inline vUInt mask(vUInt bit) { return vUInt(0) - bit; }

sfpi_inline U64 select(vUInt m, const U64& x, const U64& y) {
    return {blend(m, x.lo, y.lo), blend(m, x.hi, y.hi)};
}

sfpi_inline U64 add(const U64& a, const U64& b) {
    const vUInt lo = a.lo + b.lo;
    // The sum wrapped if lo < a.lo. Their difference is b.lo.
    return {lo, a.hi + b.hi + less(lo, a.lo, b.lo)};
}

sfpi_inline U64 sub(const U64& a, const U64& b) {
    const vUInt lo = a.lo - b.lo;
    return {lo, a.hi - b.hi - less(a.lo, b.lo, lo)};
}

sfpi_inline U64 neg(const U64& a) { return sub({vUInt(0), vUInt(0)}, a); }

template <bool is_signed>
sfpi_inline vUInt less(const U64& a, const U64& b) {
    return less<is_signed>(a.hi, b.hi, sub(a, b).hi);
}

// 1 where x != 0.
sfpi_inline vUInt nonzero(vUInt x) { return (x | (vUInt(0) - x)) >> 31; }
sfpi_inline vUInt nonzero(const U64& a) { return nonzero(a.lo | a.hi); }

sfpi_inline vUInt mul23(vUInt a, vUInt b, sfpi::FractionalHalf half = sfpi::FractionalHalf::Low) {
    return sfpi::as<vUInt>(sfpi::fractional_mul(a, b, half));
}

// SFPMUL24 multiplies the low 23 bits. Accumulate the low words' product in base 2^23:
//   a.lo * b.lo = mul23(a.lo, b.lo) + 2^23 * middle + 2^46 * high.
// Add the two cross products at bit 32. Load the high words last to fit in eight registers.
sfpi_inline void mul() {
    const vUInt alo = get<kA>(), blo = get<kB>();
    vUInt hi;
    {
        const vUInt a1 = alo >> 23, b1 = blo >> 23;
        const vUInt middle = mul23(alo, blo, sfpi::FractionalHalf::High) + mul23(a1, blo) + mul23(alo, b1);
        const vUInt high =
            mul23(a1, blo, sfpi::FractionalHalf::High) + mul23(alo, b1, sfpi::FractionalHalf::High) + mul23(a1, b1);
        put<kA>((middle << 23) + mul23(alo, blo));
        hi = (middle >> 9) + (high << 14);
    }
    hi = hi + mul_uint32_wrapping(alo, get<kB + 1>());
    hi = hi + mul_uint32_wrapping(get<kA + 1>(), blo);
    put<kA + 1>(hi);
}

// Work in right-shift order. A left shift swaps the word roles and the shift directions.
template <Op op>
sfpi_inline U64 shift(const U64& a, const U64& b) {
    constexpr bool left = op == Op::ShiftLeft;
    const vUInt src = left ? a.lo : a.hi, dst = left ? a.hi : a.lo;
    const vInt n = vInt(b.lo & vUInt(31));
    const vInt step = left ? n : vInt(0) - n;
    // Split the shift by 32 - n into two shifts, each strictly smaller than 32.
    const vUInt cross = left ? sfpi::shft(src >> 1, n - vInt(31)) : sfpi::shft(src << 1, vInt(31) - n);
    constexpr bool arithmetic = op == Op::ShiftRightArithmetic;
    const vUInt fill = arithmetic ? mask(src >> 31) : vUInt(0);
    constexpr auto mode = arithmetic ? sfpi::ShiftMode::Arithmetic : sfpi::ShiftMode::Logical;
    const vUInt shifted = sfpi::shft(src, step, mode);
    // For 32-63 bits only src contributes. At 64 or more only the fill remains.
    const U64 small = {sfpi::shft(dst, step) | cross, shifted};
    const U64 large = {shifted, fill};
    const U64 result = select(mask((b.lo >> 5) & vUInt(1)), large, small);
    const vUInt big = mask(nonzero(b.hi | (b.lo >> 6)));
    const U64 out = arithmetic ? select(big, {fill, fill}, result) : U64{result.lo & ~big, result.hi & ~big};
    return left ? U64{out.hi, out.lo} : out;
}

// Consume one word of the dividend, most significant bit first. Each step shifts a bit
// into the remainder and puts a quotient bit in the vacated position of the word.
// Keep the word and remainder in registers. Reload the divisor from DEST to fit the eight registers.
template <int slot, bool quotient>
sfpi_inline void divide_word(U64& r) {
    vUInt word = get<slot>();
#pragma GCC unroll 0
    for (int i = 0; i < 32; ++i) {
        r.hi = (r.hi << 1) | (r.lo >> 31);
        r.lo = (r.lo << 1) | (word >> 31);
        const U64 b = ld<kB>();
        const U64 diff = sub(r, b);
        const vUInt borrow = less(r.hi, b.hi, diff.hi);
        r = select(mask(borrow), r, diff);
        word = word << 1;
        if constexpr (quotient) {
            word = word | (borrow ^ vUInt(1));
        }
    }
    if constexpr (quotient) {
        put<slot>(word);
    }
}

sfpi_inline U64 apply_sign(const U64& x, vUInt sign) { return select(mask(sign), neg(x), x); }

// Div truncates, Rem has the dividend's sign, Mod has the divisor's sign.
template <Op op, bool is_signed>
sfpi_inline void divide() {
    // Binary operations leave tile 2 free to hold the signs during division.
    constexpr int dividend_sign = kC, quotient_sign = kC + 1;
    if constexpr (is_signed) {
        const vUInt sa = get<kA + 1>() >> 31, sb = get<kB + 1>() >> 31;
        put<dividend_sign>(sa);
        put<quotient_sign>(sa ^ sb);
        st(apply_sign(ld<kA>(), sa));
        st<kB>(apply_sign(ld<kB>(), sb));
    }
    if constexpr (op == Op::Mod) {
        put<kB>(get<kB>() | (nonzero(ld<kB>()) ^ vUInt(1)));  // JAX replaces a zero divisor with one.
    }
    U64 r = {vUInt(0), vUInt(0)};
    divide_word<kA + 1, op == Op::Div>(r);
    divide_word<kA, op == Op::Div>(r);
    if constexpr (op == Op::Div && is_signed) {
        // Division by zero already produced all ones. Leave that quotient alone.
        st(apply_sign(ld<kA>(), get<quotient_sign>() & nonzero(ld<kB>())));
    } else if constexpr (op != Op::Div) {
        if constexpr (is_signed) {
            if constexpr (op == Op::Mod) {
                // For unlike signs, subtract |b| before applying the dividend sign.
                const vUInt adjust = mask(get<quotient_sign>() & nonzero(r));
                r = sub(r, {get<kB>() & adjust, get<kB + 1>() & adjust});
            }
            r = apply_sign(r, get<dividend_sign>());
        }
        st(r);
    }
}

template <bool is_signed>
sfpi_inline U64 minimum(const U64& a, const U64& b) {
    return select(mask(less<is_signed>(a, b)), a, b);
}

template <bool is_signed>
sfpi_inline U64 maximum(const U64& a, const U64& b) {
    return select(mask(less<is_signed>(a, b)), b, a);
}

// An unsupported opcode must fail at kernel build time.
[[gnu::error("wide_int: no SFPU code for this op")]] U64 unsupported_op();

// DEST reads are explicit instructions. Finish unary operations before loading the second input.
template <Op op, bool is_signed>
sfpi_inline U64 evaluate() {
    const U64 a = ld<kA>();
    switch (op) {
        case Op::Neg: return neg(a);
        case Op::BitwiseNot: return {~a.lo, ~a.hi};
        case Op::Abs: return is_signed ? apply_sign(a, a.hi >> 31) : a;
        case Op::Sign: {
            const vUInt m = is_signed ? mask(a.hi >> 31) : vUInt(0);
            return {m | nonzero(a), m};
        }
        default: break;
    }
    const U64 b = ld<kB>();
    switch (op) {
        case Op::Add: return add(a, b);
        case Op::Sub: return sub(a, b);
        case Op::BitwiseAnd: return {a.lo & b.lo, a.hi & b.hi};
        case Op::BitwiseOr: return {a.lo | b.lo, a.hi | b.hi};
        case Op::BitwiseXor: return {a.lo ^ b.lo, a.hi ^ b.hi};
        case Op::ShiftLeft:
        case Op::ShiftRightArithmetic:
        case Op::ShiftRightLogical: return shift<op>(a, b);
        case Op::Min: return minimum<is_signed>(a, b);
        case Op::Max: return maximum<is_signed>(a, b);
        case Op::Where: return select(mask(nonzero(a)), b, ld<kC>());
        case Op::Clamp: return minimum<is_signed>(maximum<is_signed>(a, b), ld<kC>());
        case Op::Ne:
        case Op::Eq: {
            const vUInt ne = nonzero((a.lo ^ b.lo) | (a.hi ^ b.hi));
            return {op == Op::Ne ? ne : ne ^ vUInt(1), vUInt(0)};
        }
        case Op::Lt: return {less<is_signed>(a, b), vUInt(0)};
        case Op::Gt: return {less<is_signed>(b, a), vUInt(0)};
        case Op::Le: return {less<is_signed>(b, a) ^ vUInt(1), vUInt(0)};
        case Op::Ge: return {less<is_signed>(a, b) ^ vUInt(1), vUInt(0)};
        default: return unsupported_op();
    }
}

// Process the live groups in a face and advance past any unused rows.
template <Op op, bool is_signed>
inline void pairs(uint32_t n) {
#pragma GCC unroll 0
    for (uint32_t d = 0; d < n; d++) {
        if constexpr (op == Op::Mul) {
            mul();
        } else if constexpr (op == Op::Div || op == Op::Rem || op == Op::Mod) {
            divide<op, is_signed>();
        } else if constexpr (op == Op::HighWord) {
            st({get<kA + 1>(), vUInt(0)});
        } else if constexpr (op == Op::JoinWords) {
            put<kA + 1>(get<kB>());  // The low word is already in place.
        } else {
            st(evaluate<op, is_signed>());
        }
        sfpi::dst_reg += 2;
    }
#pragma GCC unroll 0
    for (uint32_t d = n; d < 4; d++) {
        sfpi::dst_reg += 2;
    }
}

}  // namespace wide_int_sfpu

// The operation on the first `groups` 32-lane groups of a tile (lanes [0, 32 * groups)): the rest hold no
// elements, and a division costs the same for them.
template <wide_int_sfpu::Op op, bool is_signed>
inline void wide_int_tile(uint32_t groups) {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t face = 0; face < 4; ++face) {
        const uint32_t first = 4 * face;
        wide_int_sfpu::pairs<op, is_signed>(groups <= first ? 0 : (groups - first < 4 ? groups - first : 4));
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif
