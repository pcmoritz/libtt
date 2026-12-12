// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int on the vector unit: the reader gathers each input into tiles of 64-bit lanes, the compute kernel works on
// the lanes with the SFPU and the writer stores the result lanes as the output dtype. A tile is an Int32 32x32 tile
// of 512 64-bit lanes, each lane's low word first, so a lane's two words land in the same SFPU lane of two
// adjacent DEST rows (even and odd columns). Reader and writer walk the same tiles (for_each_run).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

#include "ttnn/operations/experimental/wide_int/wide_int_op.hpp"

namespace wide_int {

using Op = ttnn::experimental::WideIntOp;

constexpr uint32_t kInt64 = 0, kUInt64 = 1, kInt32 = 2, kUInt32 = 3, kUInt16 = 4, kUInt8 = 5, kInt8 = 6, kFloat32 = 7,
                   kBFloat16 = 8;

inline float bits_to_float(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v{bits};
    return v.f;
}

inline uint32_t float_to_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v{f};
    return v.u;
}

// Float to a 64-bit integer: truncates toward zero, saturates, NaN is 0.
inline uint64_t float_to_int(float f, bool is_signed) {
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

// The device holds float64 as float32. The float32 bits of the float64 with bits `a` (BitcastToFloat64, in the
// writer), and the float64 bits of the float32 with bits `a` (Float64Bits, in the reader).
inline uint64_t float32_bits_of_float64(uint64_t a) {
    double d;
    __builtin_memcpy(&d, &a, sizeof(d));
    return float_to_bits(static_cast<float>(d));
}

inline uint64_t float64_bits_of_float32(uint64_t a) {
    const double d = static_cast<double>(bits_to_float(static_cast<uint32_t>(a)));
    uint64_t bits;
    __builtin_memcpy(&bits, &d, sizeof(bits));
    return bits;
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
    DataflowBuffer* buffer = nullptr;

    void init(DataflowBuffer& dfb, uint32_t bytes, uint32_t size) {
        dfb.reserve_back(1);
        buffer = &dfb;
        base = dfb.get_write_ptr();
        page_bytes = bytes;
        window = size;
    }
};

// Element `index` (row-major, into the input's shape) of an input with `elems_per_page` elements of
// `elem_bytes` per page, through its window.
template <uint32_t code, bool raw = false, typename Accessor>
uint64_t read(
    Noc& noc,
    Window<Accessor>& w,
    uint32_t elems_per_page,
    uint32_t elem_bytes,
    uint32_t index,
    bool is_signed) {
    const uint32_t page = index / elems_per_page;
    const uint32_t byte = (index - page * elems_per_page) * elem_bytes;
    if (page != w.page || byte < w.start || byte >= w.start + w.window) {
        const uint32_t start = byte / w.window * w.window;
        const uint32_t remaining = w.page_bytes - start;
        const uint32_t bytes = remaining < w.window ? remaining : w.window;
        noc.async_read(w.accessor, *w.buffer, bytes, {.page_id = page, .offset_bytes = start}, {.offset_bytes = 0});
        noc.async_read_barrier();
        w.page = page;
        w.start = start;
    }
    return load<code, raw>(w.base + (byte - w.start), is_signed);
}

// The runs of output elements that tile `t` holds: fn(row, j0, j1, lane) for elements [j0, j1) of output row `row`,
// the first of them in lane `lane`. A tile holds rows_per_tile rows spaced lane_stride lanes apart,
// or one segment of up to lane_stride lanes when the row spans several tiles.
template <uint32_t wo, uint32_t lane_stride, uint32_t rows_per_tile, uint32_t segs, typename Fn>
inline void for_each_run(uint32_t t, uint32_t num_rows, Fn&& fn) {
    if constexpr (segs == 1) {
        const uint32_t r0 = t * rows_per_tile;
        const uint32_t r1 = r0 + rows_per_tile < num_rows ? r0 + rows_per_tile : num_rows;
        for (uint32_t r = r0; r < r1; ++r) {
            fn(r, 0u, wo, (r - r0) * lane_stride);
        }
    } else {
        const uint32_t row = t / segs;
        const uint32_t j0 = (t - row * segs) * lane_stride;
        fn(row, j0, wo - j0 < lane_stride ? wo : j0 + lane_stride, 0u);
    }
}

// The multi-index of an output row over the outer dimensions (all but the last of rank R), kept up to date as the
// rows advance.
template <uint32_t R>
struct RowCursor {
    const uint32_t* dims;
    uint32_t row = 0xFFFFFFFFu;
    uint32_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    void go(uint32_t r) {
        if (r == row) {
            return;
        }
        if (row != 0xFFFFFFFFu && r == row + 1) {
            for (int k = static_cast<int>(R) - 2; k >= 0; --k) {
                if (++idx[k] < dims[k]) {
                    break;
                }
                idx[k] = 0;
            }
        } else {
            uint32_t q = r;
            for (int k = static_cast<int>(R) - 2; k >= 0; --k) {
                idx[k] = q % dims[k];
                q /= dims[k];
            }
        }
        row = r;
    }

    // The element of an input view that holds element 0 of the current row.
    uint32_t base(uint32_t offset, const uint32_t* strides) const {
        uint32_t b = offset;
        for (uint32_t k = 0; k + 1 < R; ++k) {
            b += idx[k] * strides[k];
        }
        return b;
    }
};

}  // namespace wide_int
