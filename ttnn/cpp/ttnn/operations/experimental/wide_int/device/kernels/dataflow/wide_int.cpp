// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int: element-wise integer operations in 64 bits on a data movement core. This core computes output rows
// [first_row, first_row + num_rows) of the row-major output (rows of the last dimension). Output element
// (i_0, ..., i_{R-1}) reads element o_n + sum_k i_k * s_n_k of input n (row-major index into its own shape).
// Each input keeps one window of `window` bytes of one of its pages in L1 and rereads it when an element falls
// outside; the output row is written window by window.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

namespace {

constexpr uint32_t kInt64 = 0, kUInt64 = 1, kInt32 = 2, kUInt32 = 3, kUInt16 = 4, kUInt8 = 5, kInt8 = 6,
                   kFloat32 = 7, kBFloat16 = 8;

constexpr bool is_float(uint32_t code) { return code == kFloat32 || code == kBFloat16; }

float bits_to_float(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v{bits};
    return v.f;
}

uint32_t float_to_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v{f};
    return v.u;
}

// Float to a 64-bit integer: truncates toward zero, saturates, NaN is 0.
uint64_t float_to_int(float f, bool is_signed) {
    if (f != f) {
        return 0;
    }
    if (is_signed) {
        if (f >= 9.2233720368547758e18f) {
            return 0x7FFFFFFFFFFFFFFFull;
        }
        if (f <= -9.2233720368547758e18f) {
            return 0x8000000000000000ull;
        }
        return static_cast<uint64_t>(static_cast<int64_t>(f));
    }
    if (f <= 0.0f) {
        return 0;
    }
    if (f >= 1.8446744073709552e19f) {
        return ~0ull;
    }
    return static_cast<uint64_t>(f);
}

// Reads element `p` of dtype `code` as 64 bits: integers sign- or zero-extend by their own signedness; floats
// convert with the operation's signedness, or give their float32 bits when `raw`.
template <uint32_t code, bool raw = false>
uint64_t load(uint32_t addr, bool is_signed) {
    if constexpr (code == kInt64 || code == kUInt64) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        return static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32);
    } else if constexpr (code == kInt32) {
        return static_cast<uint64_t>(static_cast<int64_t>(*reinterpret_cast<volatile tt_l1_ptr int32_t*>(addr)));
    } else if constexpr (code == kUInt32) {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    } else if constexpr (code == kUInt16) {
        return *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
    } else if constexpr (code == kUInt8) {
        return *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(addr);
    } else if constexpr (code == kInt8) {
        return static_cast<uint64_t>(static_cast<int64_t>(*reinterpret_cast<volatile tt_l1_ptr int8_t*>(addr)));
    } else if constexpr (code == kFloat32) {
        const uint32_t bits = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        return raw ? bits : float_to_int(bits_to_float(bits), is_signed);
    } else {
        const uint32_t bits = static_cast<uint32_t>(*reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr)) << 16;
        return raw ? bits : float_to_int(bits_to_float(bits), is_signed);
    }
}

// Writes `value` as dtype `code`; to a float, `raw` writes `value`'s low word as float32 bits.
template <uint32_t code, bool raw = false>
void store(uint32_t addr, uint64_t value, bool is_signed) {
    if constexpr (code == kInt64 || code == kUInt64) {
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        w[0] = static_cast<uint32_t>(value);
        w[1] = static_cast<uint32_t>(value >> 32);
    } else if constexpr (code == kInt32 || code == kUInt32) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = static_cast<uint32_t>(value);
    } else if constexpr (code == kUInt16) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = static_cast<uint16_t>(value);
    } else if constexpr (code == kUInt8 || code == kInt8) {
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(addr) = static_cast<uint8_t>(value);
    } else {
        const float f = is_signed ? static_cast<float>(static_cast<int64_t>(value)) : static_cast<float>(value);
        uint32_t bits = raw ? static_cast<uint32_t>(value) : float_to_bits(f);
        if constexpr (code == kFloat32) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = bits;
        } else {
            // round to nearest even into bfloat16
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = static_cast<uint16_t>(bits >> 16);
        }
    }
}

// One input's cached window: `window` bytes of one page in its DFB entry.
template <typename Accessor>
struct Window {
    Accessor accessor;
    uint32_t base = 0;  // L1 address of the window
    uint32_t page = 0xFFFFFFFFu;
    uint32_t start = 0;  // byte offset of the window in its page
    uint32_t page_bytes = 0;
    uint32_t window = 0;
};

template <uint32_t code, bool raw = false, typename Accessor, typename Dfb>
uint64_t read(Noc& noc, Window<Accessor>& w, Dfb& dfb, uint32_t elems_per_page, uint32_t elem_bytes, uint32_t index,
              bool is_signed) {
    const uint32_t page = index / elems_per_page;
    const uint32_t byte = (index - page * elems_per_page) * elem_bytes;
    if (page != w.page || byte < w.start || byte >= w.start + w.window) {
        const uint32_t start = byte / w.window * w.window;
        const uint32_t remaining = w.page_bytes - start;
        const uint32_t bytes = remaining < w.window ? remaining : w.window;
        noc.async_read(w.accessor, dfb, bytes, {.page_id = page, .offset_bytes = start}, {.offset_bytes = 0});
        noc.async_read_barrier();
        w.page = page;
        w.start = start;
    }
    return load<code, raw>(w.base + (byte - w.start), is_signed);
}

template <uint32_t op>
uint64_t compute(uint64_t a, uint64_t b, uint64_t c, bool is_signed) {
    const int64_t sa = static_cast<int64_t>(a);
    const int64_t sb = static_cast<int64_t>(b);
    if constexpr (op == 0) {
        return a;
    } else if constexpr (op == 1) {
        return 0 - a;
    } else if constexpr (op == 2) {
        return ~a;
    } else if constexpr (op == 3) {
        return is_signed && sa < 0 ? 0 - a : a;
    } else if constexpr (op == 4) {
        if (a == 0) {
            return 0;
        }
        return is_signed && sa < 0 ? ~0ull : 1;
    } else if constexpr (op == 10) {
        return a + b;
    } else if constexpr (op == 11) {
        return a - b;
    } else if constexpr (op == 12) {
        return a * b;
    } else if constexpr (op == 13) {
        if (b == 0) {
            return ~0ull;
        }
        if (is_signed) {
            if (sa == static_cast<int64_t>(0x8000000000000000ull) && sb == -1) {
                return a;
            }
            return static_cast<uint64_t>(sa / sb);
        }
        return a / b;
    } else if constexpr (op == 14) {
        if (b == 0) {
            return a;
        }
        if (is_signed) {
            if (sb == -1) {
                return 0;
            }
            return static_cast<uint64_t>(sa % sb);
        }
        return a % b;
    } else if constexpr (op == 15) {
        return a & b;
    } else if constexpr (op == 16) {
        return a | b;
    } else if constexpr (op == 17) {
        return a ^ b;
    } else if constexpr (op == 18) {
        return b >= 64 ? 0 : a << b;
    } else if constexpr (op == 19) {
        return b >= 64 ? (sa < 0 ? ~0ull : 0) : static_cast<uint64_t>(sa >> b);
    } else if constexpr (op == 20) {
        return b >= 64 ? 0 : a >> b;
    } else if constexpr (op == 21) {
        return (is_signed ? sa < sb : a < b) ? a : b;
    } else if constexpr (op == 22) {
        return (is_signed ? sa > sb : a > b) ? a : b;
    } else if constexpr (op == 30) {
        return a == b;
    } else if constexpr (op == 31) {
        return a != b;
    } else if constexpr (op == 32) {
        return is_signed ? sa < sb : a < b;
    } else if constexpr (op == 33) {
        return is_signed ? sa <= sb : a <= b;
    } else if constexpr (op == 34) {
        return is_signed ? sa > sb : a > b;
    } else if constexpr (op == 35) {
        return is_signed ? sa >= sb : a >= b;
    } else if constexpr (op == 50) {
        // The float64 with bits `a`, as float32 bits (the device holds float64 as float32).
        double d;
        __builtin_memcpy(&d, &a, sizeof(d));
        return float_to_bits(static_cast<float>(d));
    } else if constexpr (op == 51) {
        // The bits of the float64 that float32 bits `a` hold.
        const double d = static_cast<double>(bits_to_float(static_cast<uint32_t>(a)));
        uint64_t bits;
        __builtin_memcpy(&bits, &d, sizeof(bits));
        return bits;
    } else if constexpr (op == 41) {
        // clamp(min = a, x = b, max = c) = min(max(x, min), max)
        const int64_t sc = static_cast<int64_t>(c);
        uint64_t x = (is_signed ? sb < sa : b < a) ? a : b;
        return (is_signed ? static_cast<int64_t>(x) > sc : x > c) ? c : x;
    } else {
        static_assert(op == 40, "unknown wide_int op");
        return a != 0 ? b : c;
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t op = get_arg(args::op);
    constexpr uint32_t nin = get_arg(args::nin);
    constexpr uint32_t R = get_arg(args::rank);
    constexpr bool is_signed = get_arg(args::is_signed) != 0;
    constexpr uint32_t window = get_arg(args::window);
    constexpr uint32_t eo = get_arg(args::eo);
    constexpr uint32_t bo = get_arg(args::bo);
    constexpr uint32_t wo = get_arg(args::wo);
    constexpr uint32_t pao = get_arg(args::pao);
    constexpr uint32_t e0 = get_arg(args::e0), e1 = get_arg(args::e1), e2 = get_arg(args::e2);
    constexpr uint32_t b0 = get_arg(args::b0), b1 = get_arg(args::b1), b2 = get_arg(args::b2);
    constexpr uint32_t w0 = get_arg(args::w0), w1 = get_arg(args::w1), w2 = get_arg(args::w2);
    constexpr uint32_t pa0 = get_arg(args::pa0), pa1 = get_arg(args::pa1), pa2 = get_arg(args::pa2);

    const uint32_t first_row = get_arg(args::first_row);
    const uint32_t num_rows = get_arg(args::num_rows);
    if (num_rows == 0) {
        return;
    }

    const uint32_t dims[8] = {get_arg(args::d0), get_arg(args::d1), get_arg(args::d2), get_arg(args::d3),
                              get_arg(args::d4), get_arg(args::d5), get_arg(args::d6), get_arg(args::d7)};
    const uint32_t offsets[3] = {get_arg(args::o0), get_arg(args::o1), get_arg(args::o2)};
    const uint32_t strides[3][8] = {
        {get_arg(args::s0_0), get_arg(args::s0_1), get_arg(args::s0_2), get_arg(args::s0_3), get_arg(args::s0_4),
         get_arg(args::s0_5), get_arg(args::s0_6), get_arg(args::s0_7)},
        {get_arg(args::s1_0), get_arg(args::s1_1), get_arg(args::s1_2), get_arg(args::s1_3), get_arg(args::s1_4),
         get_arg(args::s1_5), get_arg(args::s1_6), get_arg(args::s1_7)},
        {get_arg(args::s2_0), get_arg(args::s2_1), get_arg(args::s2_2), get_arg(args::s2_3), get_arg(args::s2_4),
         get_arg(args::s2_5), get_arg(args::s2_6), get_arg(args::s2_7)}};

    Noc noc;
#ifdef HAS_IN0
    DataflowBuffer in0(dfb::in0);
    in0.reserve_back(1);
    Window<decltype(TensorAccessor(tensor::a))> win0{
        TensorAccessor(tensor::a), in0.get_write_ptr(), 0xFFFFFFFFu, 0, pa0, window};
#endif
#ifdef HAS_IN1
    DataflowBuffer in1(dfb::in1);
    in1.reserve_back(1);
    Window<decltype(TensorAccessor(tensor::b))> win1{
        TensorAccessor(tensor::b), in1.get_write_ptr(), 0xFFFFFFFFu, 0, pa1, window};
#endif
#ifdef HAS_IN2
    DataflowBuffer in2(dfb::in2);
    in2.reserve_back(1);
    Window<decltype(TensorAccessor(tensor::c))> win2{
        TensorAccessor(tensor::c), in2.get_write_ptr(), 0xFFFFFFFFu, 0, pa2, window};
#endif
    DataflowBuffer out(dfb::out);
    out.reserve_back(1);
    const auto output = TensorAccessor(tensor::output);
    const uint32_t out_base = out.get_write_ptr();

    // The multi-index of the first row over the outer dimensions (all but the last).
    uint32_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    {
        uint32_t r = first_row;
        for (int k = static_cast<int>(R) - 2; k >= 0; --k) {
            idx[k] = r % dims[k];
            r /= dims[k];
        }
    }

    for (uint32_t row = first_row; row < first_row + num_rows; ++row) {
        // Element indices wrap at 2^32, so a view may start before its input (negative offset) as long as
        // the elements it reads are inside.
        uint32_t base[3] = {offsets[0], offsets[1], offsets[2]};
        for (uint32_t k = 0; k + 1 < R; ++k) {
            for (uint32_t n = 0; n < nin; ++n) {
                base[n] += idx[k] * strides[n][k];
            }
        }
        const uint32_t step0 = strides[0][R - 1], step1 = strides[1][R - 1], step2 = strides[2][R - 1];
        uint32_t out_start = 0;  // byte offset in the output page of the window being filled
        for (uint32_t j = 0; j < wo; ++j) {
            uint64_t a = 0, b = 0, c = 0;
#ifdef HAS_IN0
            // A condition reads as signed, so that a negative float is non-zero.
            a = read<e0, op == 51>(noc, win0, in0, w0, b0, base[0] + j * step0, is_signed || op == 40);
#endif
            // Where reads only the input it selects: the other one's view may point outside its input there
            // (dynamic_update_slice as a where).
#ifdef HAS_IN1
            if (op != 40 || a != 0) {
                b = read<e1>(noc, win1, in1, w1, b1, base[1] + j * step1, is_signed);
            }
#endif
#ifdef HAS_IN2
            if (op != 40 || a == 0) {
                c = read<e2>(noc, win2, in2, w2, b2, base[2] + j * step2, is_signed);
            }
#endif
            const uint64_t value = compute<op>(a, b, c, is_signed);
            const uint32_t byte = j * bo;
            if (byte >= out_start + window) {
                noc.async_write(out, output, window, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = out_start});
                noc.async_writes_flushed();
                out_start += window;
            }
            store<eo, op == 50>(out_base + (byte - out_start), value, is_signed);
        }
        // The last window of the row, rounded up within the (aligned) page.
        const uint32_t row_bytes = wo * bo;
        if (row_bytes > out_start) {
            const uint32_t remaining = pao - out_start;
            const uint32_t used = row_bytes - out_start;
            uint32_t bytes = (used + 63) / 64 * 64;
            if (bytes > remaining) {
                bytes = remaining;
            }
            noc.async_write(out, output, bytes, {.offset_bytes = 0}, {.page_id = row, .offset_bytes = out_start});
            noc.async_writes_flushed();
        }
        // Next row's outer multi-index.
        for (int k = static_cast<int>(R) - 2; k >= 0; --k) {
            if (++idx[k] < dims[k]) {
                break;
            }
            idx[k] = 0;
        }
    }
    noc.async_write_barrier();
}
