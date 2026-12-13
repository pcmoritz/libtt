// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t rank = get_compile_time_arg_val(0);
constexpr uint32_t inputs = get_compile_time_arg_val(1);
constexpr uint32_t predicate = get_compile_time_arg_val(2);
constexpr uint32_t slots = get_compile_time_arg_val(3);
constexpr uint32_t span = get_compile_time_arg_val(4);
constexpr bool floating = get_compile_time_arg_val(5);
constexpr bool is_signed = get_compile_time_arg_val(6);
constexpr bool paired = inputs == 4;
constexpr bool backward = inputs == 1;
constexpr uint32_t tile_bytes = 4096;
constexpr uint32_t stream_bytes = (slots + 2) * tile_bytes;

constexpr auto values_arg = TensorAccessorArgs<7 + 7 * rank>();
constexpr auto ids_arg = TensorAccessorArgs<values_arg.next_compile_time_args_offset()>();
constexpr auto init_arg = TensorAccessorArgs<ids_arg.next_compile_time_args_offset()>();
constexpr auto init_id_arg = TensorAccessorArgs<init_arg.next_compile_time_args_offset()>();
constexpr auto out_arg = TensorAccessorArgs<init_id_arg.next_compile_time_args_offset()>();
constexpr auto out_ids_arg = TensorAccessorArgs<out_arg.next_compile_time_args_offset()>();

constexpr uint32_t extent(int d, bool output) { return d < 0 ? 1 : kernel_compile_time_args[7 + d * 7 + output]; }

constexpr uint32_t width = extent(int(rank) - 1, false), height = extent(int(rank) - 2, false);
constexpr uint32_t out_w = extent(int(rank) - 1, true), out_h = extent(int(rank) - 2, true);

FORCE_INLINE uint32_t offset(uint32_t y, uint32_t x) {
    return (y & 16) * 32 + (x & 16) * 16 + (y & 15) * 16 + (x & 15);
}

// Iterate in logical order. Specialization folds away all the batch axes
// and makes the divisions by extents, strides and dilations constant.
template <uint32_t d, typename Visit>
FORCE_INLINE void scan(uint32_t output, uint32_t prefix, uint32_t row, Visit& visit) {
    constexpr uint32_t arg = 7 + d * 7;
    constexpr uint32_t size = get_compile_time_arg_val(arg + 2);
    constexpr uint32_t stride = get_compile_time_arg_val(arg + 3);
    constexpr uint32_t dilation = get_compile_time_arg_val(arg + 4);
    constexpr uint32_t base = get_compile_time_arg_val(arg + 5);
    constexpr uint32_t pad = get_compile_time_arg_val(arg + 6);
    constexpr uint32_t inner = []() {
        uint32_t n = 1;
        for (uint32_t i = d + 1; i < rank; ++i)
            n *= extent(i, true);
        return n;
    }();
    uint32_t first = output / inner % extent(d, true) * stride - pad;
    for (uint32_t i = 0; i < size; ++i) {
        uint32_t pos = first + i * dilation;
        if (pos % base != 0 || pos / base >= extent(d, false))
            continue;
        if constexpr (d + 1 == rank)
            visit(prefix, row, pos / base);
        else if constexpr (d + 2 == rank)
            scan<d + 1>(output, prefix, pos / base, visit);
        else
            scan<d + 1>(output, prefix * extent(d, false) + pos / base, row, visit);
    }
}

// Unsigned comparison keys. Zeroes compare equal and NaNs sort above +inf.
FORCE_INLINE uint32_t key(uint32_t bits) {
    if constexpr (!floating)
        return is_signed ? bits ^ 0x80000000u : bits;
    uint32_t k = bits >> 31 ? ~bits : bits | 0x80000000u;
    k += bits == 0x80000000u;
    return (bits & 0x7fffffffu) > 0x7f800000u ? 0xffffffffu : k;
}

struct Winner {
    uint32_t value, index, order;

    FORCE_INLINE void add(uint32_t bits, uint32_t id) {
        uint32_t other = key(bits);
        if constexpr (backward) {
            // select(lhs, rhs) = lhs >= rhs, including unordered comparisons.
            if (order < other || (floating && order == 0xffffffffu)) {
                value = bits;
                index = id;
                order = other;
            }
            return;
        }
        if constexpr (paired) {
            bool left_nan = floating && order == 0xffffffffu;
            bool right_nan = floating && other == 0xffffffffu;
            // Same six value relations and three index relations as indexPredicate.
            uint32_t relation = left_nan ? 3 + 2 * right_nan : right_nan ? 4 : (order >= other) + (order > other);
            uint32_t tie = (int32_t(index) >= int32_t(id)) + (int32_t(index) > int32_t(id));
            if (!(predicate & (1u << (3 * relation + tie))))
                index = id;
        }
        if (order < other || (floating && value == 0x80000000u && bits == 0)) {
            value = bits;
            order = other;
        }
    }
};

using Words = volatile tt_l1_ptr uint32_t*;
} // namespace

void kernel_main() {
    const uint32_t start = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const auto values = TensorAccessor(values_arg, get_arg_val<uint32_t>(2), tile_bytes);
    const auto ids = TensorAccessor(ids_arg, get_arg_val<uint32_t>(3), tile_bytes);
    const auto init = TensorAccessor(init_arg, get_arg_val<uint32_t>(4), tile_bytes);
    const auto init_id = TensorAccessor(init_id_arg, get_arg_val<uint32_t>(5), tile_bytes);
    const auto out = TensorAccessor(out_arg, get_arg_val<uint32_t>(6), tile_bytes);
    const auto out_ids = TensorAccessor(out_ids_arg, get_arg_val<uint32_t>(7), tile_bytes);

    // Each mover has its own cache, init and output buffers in the CB.
    const uint32_t half = get_arg_val<uint32_t>(8);
    const uint32_t cache = get_write_ptr(0) + half * (paired ? 2 : 1) * stream_bytes;
    const uint32_t result = cache + slots * tile_bytes;
    const uint32_t scalar = result + tile_bytes;
    uint32_t initial = 0, initial_id = 0;
    if constexpr (!backward) {
        noc_async_read(init.get_noc_addr(0), scalar, 64);
        if constexpr (paired)
            noc_async_read(init_id.get_noc_addr(0), scalar + stream_bytes, 64);
        noc_async_read_barrier();
        initial = *reinterpret_cast<Words>(scalar);
        if constexpr (paired)
            initial_id = *reinterpret_cast<Words>(scalar + stream_bytes);
    }

    uint32_t tags[slots];
    for (auto& tag : tags)
        tag = 0xffffffffu;
    constexpr uint32_t columns = (out_w + 31) / 32, rows = (out_h + 31) / 32;
    for (uint32_t page = start; page < start + count; ++page) {
        const uint32_t plane = page / (rows * columns);
        for (uint32_t r = 16 * half; r < 16 * (half + 1); ++r) {
            uint32_t y = page / columns % rows * 32 + r;
            for (uint32_t c = 0; c < 32; ++c) {
                uint32_t x = page % columns * 32 + c;
                Winner best{};
                bool seen = false;
                if (y < out_h && x < out_w) {
                    auto visit = [&](uint32_t batch, uint32_t iy, uint32_t ix) {
                        uint32_t tile = (batch * ((height + 31) / 32) + iy / 32) * ((width + 31) / 32) + ix / 32;
                        uint32_t slot = (tile ^ (tile >> 3)) % slots;
                        uint32_t address = cache + slot * tile_bytes;
                        if (tags[slot] != tile) {
                            noc_async_read(values.get_noc_addr(tile), address, tile_bytes);
                            if constexpr (paired)
                                noc_async_read(ids.get_noc_addr(tile), address + stream_bytes, tile_bytes);
                            noc_async_read_barrier();
                            tags[slot] = tile;
                        }
                        uint32_t lane = offset(iy, ix);
                        uint32_t bits = reinterpret_cast<Words>(address)[lane];
                        uint32_t id = paired ? reinterpret_cast<Words>(address + stream_bytes)[lane]
                                             : ((batch * height + iy) * width + ix) % span;
                        if (seen)
                            best.add(bits, id);
                        else
                            best = {bits, id, key(bits)};
                        seen = true;
                    };
                    scan<0>((plane * out_h + y) * out_w + x, 0, 0, visit);
                    if (seen && !backward)
                        best.add(initial, initial_id);
                    if (!seen)
                        best = {initial, backward ? 0xffffffffu : initial_id, 0};
                }
                reinterpret_cast<Words>(result)[offset(r, c)] = backward ? best.index : best.value;
                if constexpr (paired)
                    reinterpret_cast<Words>(result + stream_bytes)[offset(r, c)] = best.index;
            }
        }
        const uint32_t part = half * (tile_bytes / 2);
        noc_async_write(result + part, out.get_noc_addr(page) + part, tile_bytes / 2);
        if constexpr (paired)
            noc_async_write(result + stream_bytes + part, out_ids.get_noc_addr(page) + part, tile_bytes / 2);
        noc_async_write_barrier();
    }
}
