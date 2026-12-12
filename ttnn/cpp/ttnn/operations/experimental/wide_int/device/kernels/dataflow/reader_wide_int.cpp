// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// wide_int reader: fills tiles [first_tile, first_tile + num_tiles) of 64-bit lanes for each input (see
// wide_int_common.hpp). Output element (i_0, ..., i_{R-1}) reads element o_n + sum_k i_k * s_n_k of input n
// (row-major index into its own shape). An input that is a 64-bit tensor of the output's shape, read as it is
// (fast[n]), is copied page by page; any other is gathered element by element through a cached window of its pages
// and widened to 64 bits.

#include "wide_int_common.hpp"

using namespace wide_int;

namespace {

template <uint32_t I, bool raw = false, uint32_t R, typename Accessor, typename Dfb>
void fill(Noc& noc, Window<Accessor>& win, Dfb& in, RowCursor<R>& cursor, const TileRuns& tile, bool is_signed) {
    constexpr auto code = static_cast<DType>(get_arg(args::dtypes)[I]);
    constexpr uint32_t elems_per_page = get_arg(args::widths)[I];
    constexpr uint32_t elem_bytes = get_arg(args::element_bytes)[I];
    constexpr uint32_t page_bytes = get_arg(args::page_bytes)[I];
    const auto offset = get_arg(args::offsets)[I];
    const auto strides = get_arg(args::strides).begin() + I * R;
    in.reserve_back(1);
    const uint32_t lanes = in.get_write_ptr();
    tile.for_each_run([&](uint32_t row, uint32_t j0, uint32_t j1, uint32_t lane) {
        if constexpr (get_arg(args::fast)[I]) {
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
                uint64_t v = read<code, raw>(noc, win, elems_per_page, elem_bytes, base + j * step, is_signed);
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
    constexpr bool is_signed = get_arg(args::is_signed) != 0;
    constexpr uint32_t window = get_arg(args::window);
    const uint32_t first_tile = get_arg(args::first_tile);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    if (num_tiles == 0) {
        return;
    }
    const uint32_t num_rows = get_arg(args::num_rows);
    const auto dims = get_arg(args::dims);
    constexpr uint32_t R = decltype(dims)::size();
    // A condition reads as signed, so that a negative float is non-zero; Float64Bits reads float bits.
    constexpr bool signed0 = is_signed || op == Op::Where;
    constexpr bool raw0 = op == Op::Float64Bits;

    Noc noc;
    RowCursor<R> cursor{dims.begin()};

    auto acc0 = TensorAccessor(tensor::a);
    DataflowBuffer in0(dfb::in0);
    Window<decltype(acc0)> win0{acc0};
#ifdef HAS_WIN0
    DataflowBuffer win_dfb0(dfb::win0);
    win0.init(win_dfb0, get_arg(args::page_bytes)[0], window);
#endif
#if defined(HAS_IN1) || defined(UPDATE_SLICE)
    auto acc1 = TensorAccessor(tensor::b);
#ifdef HAS_IN1
    DataflowBuffer in1(dfb::in1);
#endif
    Window<decltype(acc1)> win1{acc1};
#ifdef HAS_WIN1
    DataflowBuffer win_dfb1(dfb::win1);
    win1.init(win_dfb1, get_arg(args::page_bytes)[1], window);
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
    win2.init(win_dfb2, get_arg(args::page_bytes)[2], window);
#endif
#endif

#ifdef UPDATE_SLICE
    const auto extent = get_arg(args::extent);
    constexpr auto e1 = static_cast<DType>(get_arg(args::dtypes)[1]);
    constexpr auto e2 = static_cast<DType>(get_arg(args::dtypes)[2]);
    constexpr uint32_t w1 = get_arg(args::widths)[1], w2 = get_arg(args::widths)[2];
    constexpr uint32_t b1 = get_arg(args::element_bytes)[1], b2 = get_arg(args::element_bytes)[2];
    uint32_t starts[R];
    for (uint32_t k = 0; k < R; ++k) {
        const uint64_t v = read<e2>(noc, win2, w2, b2, k, true);
        constexpr bool signed_index = e2 == DType::Int64 || e2 == DType::Int32 || e2 == DType::Int8;
        const uint32_t limit = dims[k] - extent[k];
        starts[k] = signed_index && (v >> 63) ? 0 : v > limit ? limit : static_cast<uint32_t>(v);
    }
#endif
    for (uint32_t t = first_tile; t < first_tile + num_tiles; ++t) {
        const auto tile = tile_runs(t, num_rows);
        fill<0, raw0>(noc, win0, in0, cursor, tile, signed0);
#ifdef HAS_IN1
        fill<1>(noc, win1, in1, cursor, tile, is_signed);
#endif
#ifdef HAS_IN2
        fill<2>(noc, win2, in2, cursor, tile, is_signed);
#endif
        noc.async_read_barrier();
#ifdef UPDATE_SLICE
        // The base is now in L1. Overwrite only the part of each row inside the update.
        const uint32_t lanes0 = in0.get_write_ptr();
        tile.for_each_run([&](uint32_t row, uint32_t j0, uint32_t j1, uint32_t lane) {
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
