// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int reader: fills tiles [first_tile, first_tile + num_tiles) of 64-bit lanes for each input (see
// wide_int_common.hpp). Output element (i_0, ..., i_{R-1}) reads element o_n + sum_k i_k * s_n_k of input n
// (row-major index into its own shape). An input that is a 64-bit tensor of the output's shape, read as it is
// (fast_n), is copied page by page; any other is gathered element by element through a cached window of its pages
// and widened to 64 bits.

#include "wide_int_common.hpp"

using namespace wide_int;

namespace {

template <
    uint32_t n,
    bool fast,
    uint32_t code,
    bool raw,
    uint32_t elems_per_page,
    uint32_t elem_bytes,
    uint32_t page_bytes,
    uint32_t wo,
    uint32_t lane_stride,
    uint32_t rows_per_tile,
    uint32_t segs,
    uint32_t R,
    typename Accessor,
    typename Dfb,
    typename WinDfb,
    typename Select>
void fill(
    Noc& noc,
    const Accessor& accessor,
    Dfb& in,
    Window<Accessor>* win,
    WinDfb* win_dfb,
    RowCursor<R>& cursor,
    uint32_t offset,
    const uint32_t* strides,
    uint32_t t,
    uint32_t num_rows,
    bool is_signed,
    uint32_t lanes,
    Select&& selected) {
    for_each_run<wo, lane_stride, rows_per_tile, segs>(
        t, num_rows, [&](uint32_t row, uint32_t j0, uint32_t j1, uint32_t lane) {
            if constexpr (fast) {
                // The input's row `row` holds the same elements at the same bytes as the output's.
                const uint32_t start = j0 * 8;
                const uint32_t bytes = page_bytes - start < kTileBytes ? page_bytes - start : kTileBytes;
                noc.async_read(
                    accessor, in, bytes, {.page_id = row, .offset_bytes = start}, {.offset_bytes = lane * 8});
            } else {
                cursor.go(row);
                const uint32_t base = cursor.base(offset, strides);
                const uint32_t step = strides[R - 1];
                for (uint32_t j = j0; j < j1; ++j) {
                    const uint32_t l = lane + (j - j0);
                    if (!selected(l)) {
                        continue;
                    }
                    uint64_t v =
                        read<code, raw>(noc, *win, *win_dfb, elems_per_page, elem_bytes, base + j * step, is_signed);
                    if constexpr (raw) {
                        v = float64_bits_of_float32(v);
                    }
                    volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lanes + l * 8);
                    w[0] = static_cast<uint32_t>(v);
                    w[1] = static_cast<uint32_t>(v >> 32);
                }
            }
        });
}

}  // namespace

void kernel_main() {
    constexpr uint32_t op = get_arg(args::op);
    constexpr uint32_t R = get_arg(args::rank);
    constexpr bool is_signed = get_arg(args::is_signed) != 0;
    constexpr uint32_t window = get_arg(args::window);
    constexpr uint32_t wo = get_arg(args::wo);
    constexpr uint32_t lane_stride = get_arg(args::lane_stride);
    constexpr uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    constexpr uint32_t segs = get_arg(args::segs);
    constexpr uint32_t e0 = get_arg(args::e0), e1 = get_arg(args::e1), e2 = get_arg(args::e2);
    constexpr uint32_t b0 = get_arg(args::b0), b1 = get_arg(args::b1), b2 = get_arg(args::b2);
    constexpr uint32_t w0 = get_arg(args::w0), w1 = get_arg(args::w1), w2 = get_arg(args::w2);
    constexpr uint32_t pa0 = get_arg(args::pa0), pa1 = get_arg(args::pa1), pa2 = get_arg(args::pa2);
    constexpr bool fast0 = get_arg(args::fast0) != 0, fast1 = get_arg(args::fast1) != 0,
                   fast2 = get_arg(args::fast2) != 0;

    const uint32_t first_tile = get_arg(args::first_tile);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    if (num_tiles == 0) {
        return;
    }
    const uint32_t num_rows = get_arg(args::num_rows);
    const uint32_t dims[8] = {
        get_arg(args::d0),
        get_arg(args::d1),
        get_arg(args::d2),
        get_arg(args::d3),
        get_arg(args::d4),
        get_arg(args::d5),
        get_arg(args::d6),
        get_arg(args::d7)};
    const uint32_t offsets[3] = {get_arg(args::o0), get_arg(args::o1), get_arg(args::o2)};
    const uint32_t strides[3][8] = {
        {get_arg(args::s0_0),
         get_arg(args::s0_1),
         get_arg(args::s0_2),
         get_arg(args::s0_3),
         get_arg(args::s0_4),
         get_arg(args::s0_5),
         get_arg(args::s0_6),
         get_arg(args::s0_7)},
        {get_arg(args::s1_0),
         get_arg(args::s1_1),
         get_arg(args::s1_2),
         get_arg(args::s1_3),
         get_arg(args::s1_4),
         get_arg(args::s1_5),
         get_arg(args::s1_6),
         get_arg(args::s1_7)},
        {get_arg(args::s2_0),
         get_arg(args::s2_1),
         get_arg(args::s2_2),
         get_arg(args::s2_3),
         get_arg(args::s2_4),
         get_arg(args::s2_5),
         get_arg(args::s2_6),
         get_arg(args::s2_7)}};

    // A condition reads as signed, so that a negative float is non-zero; Float64Bits reads float bits.
    constexpr bool signed0 = is_signed || op == 40;
    constexpr bool raw0 = op == 51;

    Noc noc;
    RowCursor<R> cursor{dims};
    auto all = [](uint32_t) { return true; };

    auto acc0 = TensorAccessor(tensor::a);
    DataflowBuffer in0(dfb::in0);
#ifdef HAS_WIN0
    DataflowBuffer win_dfb0(dfb::win0);
    win_dfb0.reserve_back(1);
    Window<decltype(acc0)> win0{acc0, win_dfb0.get_write_ptr(), 0xFFFFFFFFu, 0, pa0, window};
    Window<decltype(acc0)>* win0_ptr = &win0;
    DataflowBuffer* win_dfb0_ptr = &win_dfb0;
#else
    Window<decltype(acc0)>* win0_ptr = nullptr;
    DataflowBuffer* win_dfb0_ptr = nullptr;
#endif
#ifdef HAS_IN1
    auto acc1 = TensorAccessor(tensor::b);
    DataflowBuffer in1(dfb::in1);
#ifdef HAS_WIN1
    DataflowBuffer win_dfb1(dfb::win1);
    win_dfb1.reserve_back(1);
    Window<decltype(acc1)> win1{acc1, win_dfb1.get_write_ptr(), 0xFFFFFFFFu, 0, pa1, window};
    Window<decltype(acc1)>* win1_ptr = &win1;
    DataflowBuffer* win_dfb1_ptr = &win_dfb1;
#else
    Window<decltype(acc1)>* win1_ptr = nullptr;
    DataflowBuffer* win_dfb1_ptr = nullptr;
#endif
#endif
#ifdef HAS_IN2
    auto acc2 = TensorAccessor(tensor::c);
    DataflowBuffer in2(dfb::in2);
#ifdef HAS_WIN2
    DataflowBuffer win_dfb2(dfb::win2);
    win_dfb2.reserve_back(1);
    Window<decltype(acc2)> win2{acc2, win_dfb2.get_write_ptr(), 0xFFFFFFFFu, 0, pa2, window};
    Window<decltype(acc2)>* win2_ptr = &win2;
    DataflowBuffer* win_dfb2_ptr = &win_dfb2;
#else
    Window<decltype(acc2)>* win2_ptr = nullptr;
    DataflowBuffer* win_dfb2_ptr = nullptr;
#endif
#endif

    for (uint32_t t = first_tile; t < first_tile + num_tiles; ++t) {
        in0.reserve_back(1);
        const uint32_t lanes0 = in0.get_write_ptr();
        fill<0, fast0, e0, raw0, w0, b0, pa0, wo, lane_stride, rows_per_tile, segs, R>(
            noc, acc0, in0, win0_ptr, win_dfb0_ptr, cursor, offsets[0], strides[0], t, num_rows, signed0, lanes0, all);
#ifdef HAS_IN1
        // Where reads only the input it selects: the other one's view may point outside its input there
        // (dynamic_update_slice as a where). So the conditions must have arrived first.
        if constexpr (op == 40) {
            noc.async_read_barrier();
        }
        auto cond = [&](uint32_t l) {
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lanes0 + l * 8);
            return (w[0] | w[1]) != 0;
        };
        in1.reserve_back(1);
        if constexpr (op == 40) {
            fill<1, fast1, e1, false, w1, b1, pa1, wo, lane_stride, rows_per_tile, segs, R>(
                noc,
                acc1,
                in1,
                win1_ptr,
                win_dfb1_ptr,
                cursor,
                offsets[1],
                strides[1],
                t,
                num_rows,
                is_signed,
                in1.get_write_ptr(),
                cond);
        } else {
            fill<1, fast1, e1, false, w1, b1, pa1, wo, lane_stride, rows_per_tile, segs, R>(
                noc,
                acc1,
                in1,
                win1_ptr,
                win_dfb1_ptr,
                cursor,
                offsets[1],
                strides[1],
                t,
                num_rows,
                is_signed,
                in1.get_write_ptr(),
                all);
        }
#endif
#ifdef HAS_IN2
        in2.reserve_back(1);
        if constexpr (op == 40) {
            fill<2, fast2, e2, false, w2, b2, pa2, wo, lane_stride, rows_per_tile, segs, R>(
                noc,
                acc2,
                in2,
                win2_ptr,
                win_dfb2_ptr,
                cursor,
                offsets[2],
                strides[2],
                t,
                num_rows,
                is_signed,
                in2.get_write_ptr(),
                [&](uint32_t l) { return !cond(l); });
        } else {
            fill<2, fast2, e2, false, w2, b2, pa2, wo, lane_stride, rows_per_tile, segs, R>(
                noc,
                acc2,
                in2,
                win2_ptr,
                win_dfb2_ptr,
                cursor,
                offsets[2],
                strides[2],
                t,
                num_rows,
                is_signed,
                in2.get_write_ptr(),
                all);
        }
#endif
        noc.async_read_barrier();
        in0.push_back(1);
#ifdef HAS_IN1
        in1.push_back(1);
#endif
#ifdef HAS_IN2
        in2.push_back(1);
#endif
    }
}
