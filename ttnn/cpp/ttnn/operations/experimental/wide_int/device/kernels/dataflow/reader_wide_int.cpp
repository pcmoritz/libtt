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
    typename Dfb>
void fill(
    Noc& noc,
    Window<Accessor>& win,
    Dfb& in,
    RowCursor<R>& cursor,
    uint32_t offset,
    const uint32_t* strides,
    uint32_t t,
    uint32_t num_rows,
    bool is_signed,
    uint32_t lanes) {
    for_each_run<wo, lane_stride, rows_per_tile, segs>(
        t, num_rows, [&](uint32_t row, uint32_t j0, uint32_t j1, uint32_t lane) {
            if constexpr (fast) {
                // The input's row `row` holds the same elements at the same bytes as the output's.
                const uint32_t start = j0 * 8;
                const uint32_t bytes = page_bytes - start < lane_stride * 8 ? page_bytes - start : lane_stride * 8;
                noc.async_read(
                    win.accessor, in, bytes, {.page_id = row, .offset_bytes = start}, {.offset_bytes = lane * 8});
            } else {
                cursor.go(row);
                const uint32_t base = cursor.base(offset, strides);
                const uint32_t step = strides[R - 1];
                for (uint32_t j = j0; j < j1; ++j) {
                    const uint32_t l = lane + (j - j0);
                    uint64_t v =
                        read<code, raw>(noc, win, elems_per_page, elem_bytes, base + j * step, is_signed);
                    if constexpr (raw) {
                        v = float64_bits_of_float32(v);
                    }
                    store<DType::UInt64>(lanes + l * 8, v, is_signed);
                }
            }
        });
}

}  // namespace

void kernel_main() {
    constexpr auto op = static_cast<Op>(get_arg(args::op));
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
    const uint32_t dims[] = {
        get_arg(args::d0),
        get_arg(args::d1),
        get_arg(args::d2),
        get_arg(args::d3),
        get_arg(args::d4),
        get_arg(args::d5),
        get_arg(args::d6),
        get_arg(args::d7)};
    const uint32_t offsets[3] = {get_arg(args::o0), get_arg(args::o1), get_arg(args::o2)};
    static_assert(sizeof(dims) / sizeof(dims[0]) == ttnn::experimental::kWideIntMaxRank);
    const uint32_t strides[3][ttnn::experimental::kWideIntMaxRank] = {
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
    constexpr bool signed0 = is_signed || op == Op::Where;
    constexpr bool raw0 = op == Op::Float64Bits;

    Noc noc;
    RowCursor<R> cursor{dims};

    auto acc0 = TensorAccessor(tensor::a);
    DataflowBuffer in0(dfb::in0);
    Window<decltype(acc0)> win0{acc0};
#ifdef HAS_WIN0
    DataflowBuffer win_dfb0(dfb::win0);
    win0.init(win_dfb0, pa0, window);
#endif
#if defined(HAS_IN1) || defined(UPDATE_SLICE)
    auto acc1 = TensorAccessor(tensor::b);
#ifdef HAS_IN1
    DataflowBuffer in1(dfb::in1);
#endif
    Window<decltype(acc1)> win1{acc1};
#ifdef HAS_WIN1
    DataflowBuffer win_dfb1(dfb::win1);
    win1.init(win_dfb1, pa1, window);
#endif
#endif
#if defined(HAS_IN2) || defined(UPDATE_SLICE)
    auto acc2 = TensorAccessor(tensor::c);
#ifdef HAS_IN2
    DataflowBuffer in2(dfb::in2);
#endif
    Window<decltype(acc2)> win2{acc2};
#ifdef HAS_WIN2
    DataflowBuffer win_dfb2(dfb::win2);
    win2.init(win_dfb2, pa2, window);
#endif
#endif

#ifdef UPDATE_SLICE
    const auto& extent = strides[2];
    uint32_t starts[R];
    for (uint32_t k = 0; k < R; ++k) {
        const uint64_t v = read<e2>(noc, win2, w2, b2, k, true);
        constexpr bool signed_index = e2 == DType::Int64 || e2 == DType::Int32 || e2 == DType::Int8;
        const uint32_t limit = dims[k] - extent[k];
        starts[k] = signed_index && (v >> 63) ? 0 : v > limit ? limit : static_cast<uint32_t>(v);
    }
#endif
    for (uint32_t t = first_tile; t < first_tile + num_tiles; ++t) {
        in0.reserve_back(1);
        const uint32_t lanes0 = in0.get_write_ptr();
        fill<fast0, e0, raw0, w0, b0, pa0, wo, lane_stride, rows_per_tile, segs, R>(
            noc, win0, in0, cursor, offsets[0], strides[0], t, num_rows, signed0, lanes0);
#ifdef HAS_IN1
        in1.reserve_back(1);
        fill<fast1, e1, false, w1, b1, pa1, wo, lane_stride, rows_per_tile, segs, R>(
            noc, win1, in1, cursor, offsets[1], strides[1], t, num_rows, is_signed, in1.get_write_ptr());
#endif
#ifdef HAS_IN2
        in2.reserve_back(1);
        fill<fast2, e2, false, w2, b2, pa2, wo, lane_stride, rows_per_tile, segs, R>(
            noc, win2, in2, cursor, offsets[2], strides[2], t, num_rows, is_signed, in2.get_write_ptr());
#endif
        noc.async_read_barrier();
#ifdef UPDATE_SLICE
        // The base is now in L1. Overwrite only the part of each row inside the update.
        for_each_run<wo, lane_stride, rows_per_tile, segs>(
            t, num_rows, [&](uint32_t row, uint32_t j0, uint32_t j1, uint32_t lane) {
                cursor.go(row);
                uint32_t src = 0;
                for (uint32_t k = 0; k + 1 < R; ++k) {
                    const uint32_t i = cursor.idx[k] - starts[k];
                    if (i >= extent[k]) {
                        return;
                    }
                    src = src * extent[k] + i;
                }
                const uint32_t col = starts[R - 1];
                for (uint32_t j = j0 > col ? j0 : col; j < j1 && j - col < w1; ++j) {
                    const uint64_t v = read<e1>(noc, win1, w1, b1, src * w1 + j - col, is_signed);
                    store<DType::UInt64>(lanes0 + (lane + j - j0) * 8, v, is_signed);
                }
            });
#endif
        in0.push_back(1);
#ifdef HAS_IN1
        in1.push_back(1);
#endif
#ifdef HAS_IN2
        in2.push_back(1);
#endif
    }
}
