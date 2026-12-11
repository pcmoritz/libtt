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

template <int slot>
sfpi_inline U64 ld() {
    return {sfpi::dst_reg[slot].mode<sfpi::DataLayout::U32>(), sfpi::dst_reg[slot + 1].mode<sfpi::DataLayout::U32>()};
}

sfpi_inline void st(const U64& v) {
    sfpi::dst_reg[kA].mode<sfpi::DataLayout::U32>() = v.lo;
    sfpi::dst_reg[kA + 1].mode<sfpi::DataLayout::U32>() = v.hi;
}

// The carry out of s = x + y (+ carry in), and the borrow out of d = x - y (- borrow in), as 0/1.
sfpi_inline vUInt carry(vUInt x, vUInt y, vUInt s) { return ((x & y) | ((x | y) & ~s)) >> 31; }
sfpi_inline vUInt borrow(vUInt x, vUInt y, vUInt d) { return ((~x & y) | ((~x | y) & d)) >> 31; }

// All ones where `bit` (0/1) is 1.
sfpi_inline vUInt mask(vUInt bit) { return vUInt(0) - bit; }

sfpi_inline U64 select(vUInt m, const U64& x, const U64& y) {
    return {(x.lo & m) | (y.lo & ~m), (x.hi & m) | (y.hi & ~m)};
}

sfpi_inline U64 add(const U64& a, const U64& b) {
    const vUInt lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + carry(a.lo, b.lo, lo)};
}

sfpi_inline U64 sub(const U64& a, const U64& b) {
    const vUInt lo = a.lo - b.lo;
    return {lo, a.hi - b.hi - borrow(a.lo, b.lo, lo)};
}

sfpi_inline U64 neg(const U64& a) { return sub({vUInt(0), vUInt(0)}, a); }

// 1 where a < b, as unsigned (or signed) 64-bit integers: the borrow out of a - b.
template <bool is_signed>
sfpi_inline vUInt less(const U64& a, const U64& b) {
    const vUInt lo = a.lo - b.lo;
    const vUInt in = borrow(a.lo, b.lo, lo);
    vUInt ah = a.hi, bh = b.hi;
    if constexpr (is_signed) {
        // Flipping the sign bits orders signed values as unsigned ones.
        ah = ah ^ vUInt(0x80000000u);
        bh = bh ^ vUInt(0x80000000u);
    }
    return borrow(ah, bh, ah - bh - in);
}

// 1 where x != 0.
sfpi_inline vUInt nonzero(vUInt x) { return (x | (vUInt(0) - x)) >> 31; }
sfpi_inline vUInt nonzero(const U64& a) { return nonzero(a.lo | a.hi); }

sfpi_inline vUInt mul_lo(vUInt a, vUInt b, sfpi::FractionalHalf half = sfpi::FractionalHalf::Low) {
    return sfpi::as<vUInt>(sfpi::fractional_mul(a, b, half));
}

// a * b modulo 2^64 into tile 0. With a = a1 * 2^23 + a0 (and b alike), SFPMUL24 multiplies the low 23 bits of its
// operands:
//   a.lo * b.lo = lo(a0 b0) + 2^23 M + 2^46 K,
//   M = hi(a0 b0) + lo(a1 b0) + lo(a0 b1), K = hi(a1 b0) + hi(a0 b1) + lo(a1 b1),
// so its low word is (M << 23) + lo(a0 b0) and its high word (M >> 9) + (K << 14); the cross products add their
// low words to the high word. The high words are loaded only when needed: eight registers hold no more.
sfpi_inline void mul() {
    const vUInt alo = sfpi::dst_reg[kA].mode<sfpi::DataLayout::U32>();
    const vUInt blo = sfpi::dst_reg[kB].mode<sfpi::DataLayout::U32>();
    vUInt hi;
    {
        const vUInt a1 = alo >> 23, b1 = blo >> 23;
        const vUInt M = mul_lo(alo, blo, sfpi::FractionalHalf::High) + mul_lo(a1, blo) + mul_lo(alo, b1);
        const vUInt K =
            mul_lo(a1, blo, sfpi::FractionalHalf::High) + mul_lo(alo, b1, sfpi::FractionalHalf::High) + mul_lo(a1, b1);
        sfpi::dst_reg[kA].mode<sfpi::DataLayout::U32>() = (M << 23) + mul_lo(alo, blo);
        hi = (M >> 9) + (K << 14);
    }
    hi = hi + mul_uint32_wrapping(alo, sfpi::dst_reg[kB + 1].mode<sfpi::DataLayout::U32>());
    hi = hi + mul_uint32_wrapping(sfpi::dst_reg[kA + 1].mode<sfpi::DataLayout::U32>(), blo);
    sfpi::dst_reg[kA + 1].mode<sfpi::DataLayout::U32>() = hi;
}

// Shifts by b (a 64-bit lane): 64 or more gives 0 (or the sign, arithmetic right).
template <Op op>
sfpi_inline U64 shift(const U64& a, const U64& b) {
    // n = b mod 32, and masks for b >= 32 and b >= 64.
    const vInt n = vInt(b.lo & vUInt(31));
    const vUInt ge32 = mask((b.lo >> 5) & vUInt(1));
    const vUInt big = mask(nonzero(b.hi | (b.lo >> 6)));
    const vInt back = n - vInt(31);  // -(31 - n): a right shift by 31 - n
    if constexpr (op == Op::ShiftLeft) {
        // Left: below 32, hi = hi << n | lo >> (32 - n); from 32, hi = lo << (n - 32).
        const vUInt lo_n = sfpi::shft(a.lo, n);
        const U64 small = {lo_n, sfpi::shft(a.hi, n) | sfpi::shft(a.lo >> 1, back)};
        const U64 r = select(ge32, U64{vUInt(0), lo_n}, small);
        return {r.lo & ~big, r.hi & ~big};
    } else {
        // Right: below 32, lo = lo >> n | hi << (32 - n); from 32, lo = hi >> (n - 32).
        const vInt neg_n = vInt(0) - n;
        vUInt fill = vUInt(0);  // what shifts in from the top
        vUInt hi_n;
        if constexpr (op == Op::ShiftRightArithmetic) {
            fill = sfpi::as<vUInt>(sfpi::shft(sfpi::as<vInt>(a.hi), -31));
            hi_n = sfpi::as<vUInt>(sfpi::shft(sfpi::as<vInt>(a.hi), neg_n));
        } else {
            hi_n = sfpi::shft(a.hi, neg_n);
        }
        const vInt up = vInt(0) - back;  // 31 - n, a left shift
        const U64 small = {sfpi::shft(a.lo, neg_n) | sfpi::shft(a.hi << 1, up), hi_n};
        const U64 r = select(ge32, U64{hi_n, fill}, small);
        return select(big, U64{fill, fill}, r);
    }
}

// a / b (Div) or a % b (Rem) into tile 0, truncating: shift-and-subtract long division of the magnitudes, 64 steps.
// x / 0 is all ones and x % 0 is x (as in XLA); INT64_MIN / -1 wraps to INT64_MIN. The remainder stays in registers;
// the dividend, which turns into the quotient as it shifts out of tile 0, and the divisor (tile 1) stay in DEST, and
// tile 3 keeps the signs (bit 0: the dividend's, bit 1: the quotient's).
constexpr int kD = 96;

template <int row>
sfpi_inline vUInt get() {
    return sfpi::dst_reg[row].mode<sfpi::DataLayout::U32>();
}

template <int row>
sfpi_inline void put(vUInt v) {
    sfpi::dst_reg[row].mode<sfpi::DataLayout::U32>() = v;
}

template <Op op, bool is_signed>
sfpi_inline void divide() {
    if constexpr (is_signed) {
        {
            const vUInt sa = get<kA + 1>() >> 31;
            put<kD + 1>(sa | ((sa ^ (get<kB + 1>() >> 31)) << 1));
        }
        {
            const U64 a = ld<kA>();
            st(select(mask(a.hi >> 31), neg(a), a));
        }
        {
            const U64 b = ld<kB>();
            const U64 m = select(mask(b.hi >> 31), neg(b), b);
            put<kB>(m.lo);
            put<kB + 1>(m.hi);
        }
    }
    if constexpr (op == Op::Mod) {
        // JAX replaces a zero divisor with one.
        put<kB>(get<kB>() | (nonzero(ld<kB>()) ^ vUInt(1)));
    }
    vUInt r_lo = vUInt(0), r_hi = vUInt(0);
#pragma GCC unroll 0
    for (int i = 0; i < 64; ++i) {
        // Before step i, r is bounded by the i-bit prefix already consumed (i <= 63).
        // Shifting in the next dividend bit always fits, even with a zero divisor.
        r_hi = (r_hi << 1) | (r_lo >> 31);
        {
            const vUInt n_hi = get<kA + 1>();
            r_lo = (r_lo << 1) | (n_hi >> 31);
            put<kA + 1>((n_hi << 1) | (get<kA>() >> 31));
        }
        // Subtract b where r >= b, reusing the low word's borrow.
        vUInt low_borrow, take;
        {
            const vUInt b_lo = get<kB>();
            low_borrow = borrow(r_lo, b_lo, r_lo - b_lo);
        }
        {
            const vUInt b_hi = get<kB + 1>();
            take = borrow(r_hi, b_hi, r_hi - b_hi - low_borrow) ^ vUInt(1);
        }
        const vUInt m = mask(take);
        r_lo = r_lo - (get<kB>() & m);
        r_hi = r_hi - ((get<kB + 1>() + low_borrow) & m);
        if constexpr (op != Op::Div) {
            put<kA>(get<kA>() << 1);
        } else {
            put<kA>((get<kA>() << 1) | take);
        }
    }
    if constexpr (op != Op::Div) {
        U64 r = {r_lo, r_hi};
        if constexpr (is_signed) {
            if constexpr (op == Op::Mod) {
                // Subtract |b| for unlike signs and a nonzero remainder, then apply a's sign.
                const vUInt adjust = mask((get<kD + 1>() >> 1) & nonzero(r));
                r = sub(r, {get<kB>() & adjust, get<kB + 1>() & adjust});
            }
            r = select(mask(get<kD + 1>() & vUInt(1)), neg(r), r);
        }
        st(r);
    } else if constexpr (is_signed) {
        // A zero divisor leaves an all-ones quotient, which the sign must not change.
        U64 q = ld<kA>();
        q = select(mask(get<kD + 1>() >> 1), neg(q), q);
        const vUInt zero = mask(nonzero(ld<kB>()) ^ vUInt(1));
        st({q.lo | zero, q.hi | zero});
    }
}

// The 64-bit operation `op` (ttnn::experimental::WideIntOp) on the first n (of 4) lane pairs of the current face of
// tiles 0, 1 and 2 into tile 0; ends at the face's last row.
template <Op op, bool is_signed>
inline void pairs(uint32_t n) {
#pragma GCC unroll 0
    for (uint32_t d = 0; d < n; d++) {
        if constexpr (op == Op::Neg) {
            st(neg(ld<kA>()));
        } else if constexpr (op == Op::BitwiseNot) {
            const U64 a = ld<kA>();
            st({~a.lo, ~a.hi});
        } else if constexpr (op == Op::Abs) {
            const U64 a = ld<kA>();
            if constexpr (is_signed) {
                st(select(mask(a.hi >> 31), neg(a), a));
            } else {
                st(a);
            }
        } else if constexpr (op == Op::Sign) {
            const U64 a = ld<kA>();
            if constexpr (is_signed) {
                const vUInt m = mask(a.hi >> 31);
                st({m | nonzero(a), m});
            } else {
                st({nonzero(a), vUInt(0)});
            }
        } else if constexpr (op == Op::HighWord) {
            st({get<kA + 1>(), vUInt(0)});
        } else if constexpr (op == Op::Add) {
            st(add(ld<kA>(), ld<kB>()));
        } else if constexpr (op == Op::Sub) {
            st(sub(ld<kA>(), ld<kB>()));
        } else if constexpr (op == Op::Mul) {
            mul();
        } else if constexpr (op == Op::Div || op == Op::Rem || op == Op::Mod) {
            divide<op, is_signed>();
        } else if constexpr (op == Op::BitwiseAnd) {
            const U64 a = ld<kA>(), b = ld<kB>();
            st({a.lo & b.lo, a.hi & b.hi});
        } else if constexpr (op == Op::BitwiseOr) {
            const U64 a = ld<kA>(), b = ld<kB>();
            st({a.lo | b.lo, a.hi | b.hi});
        } else if constexpr (op == Op::BitwiseXor) {
            const U64 a = ld<kA>(), b = ld<kB>();
            st({a.lo ^ b.lo, a.hi ^ b.hi});
        } else if constexpr (op >= Op::ShiftLeft && op <= Op::ShiftRightLogical) {
            st(shift<op>(ld<kA>(), ld<kB>()));
        } else if constexpr (op == Op::Min || op == Op::Max) {
            const U64 a = ld<kA>(), b = ld<kB>();
            // min: a < b ? a : b; max: b < a ? a : b.
            if constexpr (op == Op::Min) {
                st(select(mask(less<is_signed>(a, b)), a, b));
            } else {
                st(select(mask(less<is_signed>(b, a)), a, b));
            }
        } else if constexpr (op == Op::JoinWords) {
            // The low word is already in place.
            put<kA + 1>(get<kB>());
        } else if constexpr (op == Op::Eq || op == Op::Ne) {
            const U64 a = ld<kA>(), b = ld<kB>();
            const vUInt ne = nonzero((a.lo ^ b.lo) | (a.hi ^ b.hi));
            if constexpr (op == Op::Ne) {
                st({ne, vUInt(0)});
            } else {
                st({ne ^ vUInt(1), vUInt(0)});
            }
        } else if constexpr (op >= Op::Lt && op <= Op::Ge) {
            const U64 a = ld<kA>(), b = ld<kB>();
            // Lt: a < b, Le: !(b < a), Gt: b < a, Ge: !(a < b).
            if constexpr (op == Op::Lt) {
                st({less<is_signed>(a, b), vUInt(0)});
            } else if constexpr (op == Op::Le) {
                st({less<is_signed>(b, a) ^ vUInt(1), vUInt(0)});
            } else if constexpr (op == Op::Gt) {
                st({less<is_signed>(b, a), vUInt(0)});
            } else {
                st({less<is_signed>(a, b) ^ vUInt(1), vUInt(0)});
            }
        } else if constexpr (op == Op::Where) {
            const vUInt m = mask(nonzero(ld<kA>()));
            st(select(m, ld<kB>(), ld<kC>()));
        } else if constexpr (op == Op::Clamp) {
            // clamp(min = a, x = b, max = c) = min(max(x, min), max)
            U64 x = ld<kB>();
            {
                const U64 lo = ld<kA>();
                x = select(mask(less<is_signed>(x, lo)), lo, x);
            }
            const U64 hi = ld<kC>();
            st(select(mask(less<is_signed>(hi, x)), hi, x));
        } else {
            static_assert(static_cast<uint32_t>(op) == ~0u, "wide_int: no SFPU code for this op");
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
