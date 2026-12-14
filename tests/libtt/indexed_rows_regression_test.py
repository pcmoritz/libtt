"""Gathers, scatters and dynamic updates lower to the indexed-rows kernels.

Every StableHLO gather, scatter, dynamic_slice (at computed starts) and
dynamic_update_slice compiles to ttir.rows_gather or ttir.rows_scatter: rows of
a [B, N, R] table moved by int32 index components. These tests cover the
shapes the lowering normalizes: token and sampler lookups, windows, batching
dims, multi-component indices, element types moved as bytes, every reduction,
and out-of-bounds handling.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

OPTIONS = {"optimization_level": "O1"}


def run(fn, *args, trace=False):
    device = jax.devices("tt")[0]
    options = dict(OPTIONS, enable_trace=str(trace).lower())
    compiled = jax.jit(fn, compiler_options=options)
    return np.asarray(compiled(*[jax.device_put(a, device) for a in args]))


def assert_equal(got, want):
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


# Trace capture copies its inputs with ttnn.copy, which has no path for tiled
# float16, so float16 is tested without trace.
@pytest.mark.parametrize(
    "dtype,trace",
    [(d, t) for d in (jnp.bfloat16, np.float32, np.int32, np.uint32, np.uint8) for t in (False, True)]
    + [(np.float16, False)],
)
def test_embedding_lookup(dtype, trace):
    # A token embedding: rows of a table by int32 ids, with ids past the end
    # clamped (JAX normalizes negative ids itself).
    rng = np.random.default_rng(1)
    if np.issubdtype(np.dtype(dtype), np.integer):
        table = rng.integers(0, 200, size=(50, 96)).astype(dtype)
    else:
        table = rng.normal(size=(50, 96)).astype(dtype)
    ids = np.array([[3, 49, 0, 7], [-1, 12, 60, 49]], np.int32)
    got = run(lambda t, i: jnp.take(t, i, axis=0, mode="clip"), table, ids, trace=trace)
    assert_equal(got, np.take(np.asarray(table), ids, axis=0, mode="clip"))


def test_cross_entropy_gather():
    # Sampler and loss lookups: one element per row, two index components.
    rng = np.random.default_rng(2)
    logprobs = rng.normal(size=(64, 300)).astype(np.float32)
    labels = rng.integers(0, 300, size=64).astype(np.int32)
    got = run(lambda x, l: x[jnp.arange(64)[:, None], l[:, None]][:, 0], logprobs, labels)
    assert_equal(got, logprobs[np.arange(64), labels])
    got = run(lambda x, l: x.at[jnp.arange(64), l].get(mode="clip"), logprobs, labels)
    assert_equal(got, logprobs[np.arange(64), labels])


def test_take_along_axis():
    # A batched gather along the last axis: router weights by expert ids.
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(40, 128)).astype(np.float32)
    ids = rng.integers(0, 128, size=(40, 8)).astype(np.int32)
    got = run(lambda x, i: jnp.take_along_axis(x, i, axis=1), logits, ids)
    assert_equal(got, np.take_along_axis(logits, ids, axis=1))


def test_gather_middle_axis_keeps_operand_order():
    # Indexing a middle axis: the leading axis is a table batch and the
    # trailing one the row, so the operand is not permuted.
    rng = np.random.default_rng(4)
    x = rng.normal(size=(3, 70, 33)).astype(np.float32)
    idx = np.array([69, 0, 5, 5, 71, -2], np.int32)
    got = run(lambda x, i: jnp.take(x, i, axis=1, mode="clip"), x, idx)
    assert_equal(got, np.take(x, idx, axis=1, mode="clip"))


def test_gather_window_and_static_slice():
    # x[idx, 2:5] indexes one axis and slices another: a two-component gather
    # whose second component is a constant with a window of 3.
    rng = np.random.default_rng(5)
    x = rng.normal(size=(20, 9)).astype(np.float32)
    idx = np.array([1, 19, 4, 4, 0], np.int32)
    got = run(lambda x, i: x[i, 2:5], x, idx)
    assert_equal(got, x[idx, 2:5])


def test_gather_window_along_indexed_axis():
    # Dynamic windows: lax.dynamic_slice in a vmap becomes a gather whose
    # indexed dimension keeps a window.
    rng = np.random.default_rng(6)
    x = rng.normal(size=(64, 8)).astype(np.float32)
    starts = np.array([0, 60, 17, 3], np.int32)

    def windows(x, starts):
        return jax.vmap(lambda s: jax.lax.dynamic_slice_in_dim(x, s, 4, axis=0))(starts)

    got = run(windows, x, starts)
    want = np.stack([x[min(s, 60) : min(s, 60) + 4] for s in starts])
    assert_equal(got, want)


def test_gather_with_batching_dims():
    # jnp.take_along_axis over two leading batch dims pairs operand and index
    # batching dims.
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 3, 50, 4)).astype(np.float32)
    idx = rng.integers(0, 50, size=(2, 3, 7, 4)).astype(np.int32)
    got = run(lambda x, i: jnp.take_along_axis(x, i, axis=2), x, idx)
    assert_equal(got, np.take_along_axis(x, idx, axis=2))


@pytest.mark.parametrize(
    "shape,columns",
    [
        ((1, 5, 4096), 1),
        # Size-1 axes between the batching axes, several columns per row.
        ((1, 2, 1, 5, 4096), 3),
    ],
)
def test_take_along_last_axis_with_unit_axes(tmp_path, shape, columns):
    # Speculative sampling's draft token probabilities: JAX makes a size-1
    # axis an offset dim rather than a batching dim. Size-1 dims move no data,
    # so the operand keeps its order and each position reads a column of its
    # row's page: no permute, no one-element rows.
    rng = np.random.default_rng(13)
    x = rng.normal(size=shape).astype(np.float32)
    idx = rng.integers(0, shape[-1], size=shape[:-1] + (columns,)).astype(np.int32)
    result, ir = _compile_ir(tmp_path, lambda x, i: jnp.take_along_axis(x, i, axis=-1), x, idx)
    assert_equal(result, np.take_along_axis(x, idx, axis=-1))
    gathers = [line for line in ir.splitlines() if '"ttnn.rows_gather"' in line]
    assert gathers and all("column = true" in line for line in gathers), gathers
    assert '"ttnn.permute"' not in ir


def test_gather_batching_without_index_components():
    # Nothing is indexed: the batching dim behind a size-1 dim must still be a
    # table batch, with the last dim as the row.
    x = np.arange(5, dtype=np.float32).reshape(1, 5)
    idx = np.zeros((5, 0), np.int32)
    numbers = jax.lax.GatherDimensionNumbers(
        offset_dims=(0,),
        collapsed_slice_dims=(),
        start_index_map=(),
        operand_batching_dims=(1,),
        start_indices_batching_dims=(0,),
    )
    got = run(lambda x, i: jax.lax.gather(x, i, numbers, slice_sizes=(1, 1)), x, idx)
    assert_equal(got, x)


def test_gather_bool_and_wide_rows():
    rng = np.random.default_rng(8)
    mask = rng.integers(0, 2, size=(16, 40)).astype(bool)
    idx = np.array([15, 1, 1, 0], np.int32)
    got = run(lambda m, i: m[i], mask, idx)
    assert_equal(got, mask[idx])
    # Rows wider than one 64 KiB transfer chunk.
    wide = rng.normal(size=(5, 40000)).astype(np.float32)
    got = run(lambda t, i: jnp.take(t, i, axis=0, mode="clip"), wide, idx)
    assert_equal(got, np.take(wide, idx, axis=0, mode="clip"))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, np.float32, np.float16, np.int32, np.uint32, np.uint8])
def test_scatter_set_drops_out_of_bounds(dtype):
    rng = np.random.default_rng(9)
    x = rng.integers(0, 100, size=(30, 12)).astype(dtype)
    v = rng.integers(0, 100, size=(5, 12)).astype(dtype)
    idx = np.array([2, 29, 31, 2, 7], np.int32)  # 31 is dropped; 2 twice
    got = run(lambda x, i, v: x.at[i].set(v), x, idx, v)
    want = np.array(x)
    for i, row in zip(idx, np.asarray(v)):
        if i < 30:
            want[i] = row
    assert_equal(got, want)



# uint32 ids past INT32_MAX: unsigned indices stay unsigned through the
# lowering (read as int32 they would be negative).
UNSIGNED_IDS = np.array([3, 49, 60, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32)


def test_gather_unsigned_indices_clamp_high():
    # They clamp to the last row, not the first: as a single index, with a
    # zero component (the slice of the unindexed last axis), and as one of two
    # concatenated components. (JAX's own indexing converts several index
    # arrays, or one next to a static start, to int32 first.)
    rng = np.random.default_rng(16)
    table = rng.normal(size=(50, 9)).astype(np.float32)
    cols = np.array([0, 8, 9, 0xFFFFFFFF, 2, 0x80000000], np.uint32)
    rows = np.minimum(UNSIGNED_IDS, 49)
    got = run(lambda t, i: jnp.take(t, i, axis=0, mode="clip"), table, UNSIGNED_IDS)
    assert_equal(got, table[rows])
    one = jax.lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,))
    got = run(lambda t, i: jax.lax.gather(t, i[:, None], one, (1, 3), mode="clip"), table, UNSIGNED_IDS)
    assert_equal(got, table[rows, :3])
    two = jax.lax.GatherDimensionNumbers(offset_dims=(), collapsed_slice_dims=(0, 1), start_index_map=(0, 1))
    got = run(lambda t, i, j: jax.lax.gather(t, jnp.stack([i, j], 1), two, (1, 1), mode="clip"),
              table, UNSIGNED_IDS, cols)
    assert_equal(got, table[rows, np.minimum(cols, 8)])


def test_scatter_unsigned_indices_drop_out_of_bounds():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(50, 9)).astype(np.float32)
    v = rng.normal(size=(len(UNSIGNED_IDS), 9)).astype(np.float32)
    got = run(lambda x, i, v: x.at[i].set(v), x, UNSIGNED_IDS, v)
    want = np.array(x)
    want[3], want[49] = v[0], v[1]
    assert_equal(got, want)

@pytest.mark.parametrize(
    "reduce,combine",
    [("add", np.add), ("multiply", np.multiply), ("max", np.maximum), ("min", np.minimum)],
)
@pytest.mark.parametrize("dtype", [np.float32, jnp.bfloat16, np.float16, np.int32])
def test_scatter_reductions(reduce, combine, dtype):
    rng = np.random.default_rng(10)
    x = rng.integers(1, 5, size=(16, 8)).astype(dtype)
    v = rng.integers(1, 5, size=(10, 8)).astype(dtype)
    idx = np.array([0, 3, 3, 15, 0, 7, 3, 1, 1, 1], np.int32)
    got = run(lambda x, i, v: getattr(x.at[i], reduce)(v), x, idx, v)
    want = np.array(x)
    for i, row in zip(idx, np.asarray(v)):
        want[i] = combine(want[i], row).astype(dtype)
    assert_equal(got, want)


def test_scatter_max_propagates_nan():
    x = np.zeros((4, 4), np.float32)
    v = np.full((2, 4), 1.0, np.float32)
    v[0, 1] = np.nan
    idx = np.array([2, 2], np.int32)
    got = run(lambda x, i, v: x.at[i].max(v), x, idx, v)
    want = np.zeros((4, 4), np.float32)
    want[2] = 1.0
    want[2, 1] = np.nan
    np.testing.assert_array_equal(got, want)


def test_scatter_two_components_sampler_pattern():
    # The sampler's top-p: zeros.at[row, col].set(values) with a column index
    # per element.
    rng = np.random.default_rng(11)
    probs = rng.random((8, 50)).astype(np.float32)
    cols = np.argsort(-probs, axis=1).astype(np.int32)
    rows = np.arange(8, dtype=np.int32)[:, None]
    got = run(lambda p, c: jnp.zeros_like(p).at[rows, c].set(jnp.sort(p, axis=1)[:, ::-1]), probs, cols)
    want = np.zeros_like(probs)
    want[rows, cols] = -np.sort(-probs, axis=1)
    assert_equal(got, want)


def test_scatter_subtract_and_apply():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(12, 6)).astype(np.float32)
    v = rng.normal(size=(3, 6)).astype(np.float32)
    idx = np.array([1, 5, 11], np.int32)
    got = run(lambda x, i, v: x.at[i].subtract(v), x, idx, v)
    want = np.array(x)
    want[idx] -= v
    assert_equal(got, want)
    got = run(lambda x, i: x.at[i].apply(jnp.negative), x, idx)
    want = np.array(x)
    want[idx] = -want[idx]
    assert_equal(got, want)
    # Duplicates apply the function once per position (two negations cancel).
    dup = np.array([1, 5, 1, 11, 1], np.int32)
    got = run(lambda x, i: x.at[i].apply(jnp.negative), x, dup)
    want = np.array(x)
    want[[5, 11, 1]] = -want[[5, 11, 1]]
    assert_equal(got, want)


def test_scatter_apply_many_positions():
    # Beyond the unrolling limit an apply needs unique_indices (one gather,
    # apply and scatter); without it the compiler refuses rather than apply the
    # function once to each destination.
    rng = np.random.default_rng(14)
    x = rng.normal(size=(2000, 4)).astype(np.float32)
    idx = rng.permutation(2000)[:1500].astype(np.int32)
    got = run(lambda x, i: x.at[i].apply(jnp.negative, unique_indices=True), x, idx)
    want = np.array(x)
    want[idx] = -want[idx]
    assert_equal(got, want)
    with pytest.raises(Exception, match="unique_indices"):
        run(lambda x, i: x.at[i].apply(jnp.negative), x, idx)


def test_scatter_middle_axis():
    # Writing columns: the indexed axis is in the middle, with a batch before
    # and a row after it.
    rng = np.random.default_rng(13)
    x = rng.normal(size=(3, 40, 5)).astype(np.float32)
    v = rng.normal(size=(3, 4, 5)).astype(np.float32)
    idx = np.array([39, 0, 20, 20], np.int32)
    got = run(lambda x, i, v: x.at[:, i].set(v), x, idx, v)
    want = np.array(x)
    for k, i in enumerate(idx):
        want[:, i] = v[:, k]
    assert_equal(got, want)


def test_gather_in_while_loop_body_from_shared_input():
    # jnp.searchsorted's scan becomes a ttcore.while_loop whose body gathers
    # from the sorted array, so the body reads that argument row-major. The
    # same input also feeds an elementwise op through a tiling conversion; row
    # major propagation then bypassed that conversion and put a tiled one in
    # front of the loop, handing the body a tiled table.
    cu = np.array([0, 5, 12], np.int32)
    t = np.arange(16, dtype=np.int32)

    def fn(cu, t):
        seq = jnp.searchsorted(cu, t, side="right") - 1
        return seq, (cu[1:] - cu[:-1]).astype(jnp.float32) * 0.5

    device = jax.devices("tt")[0]
    seq, lengths = jax.jit(fn, compiler_options=OPTIONS)(*[jax.device_put(a, device) for a in (cu, t)])
    assert_equal(seq, np.searchsorted(cu, t, side="right") - 1)
    assert_equal(lengths, (cu[1:] - cu[:-1]).astype(np.float32) * 0.5)


def test_while_loop_body_reading_a_shared_input_tiled():
    # The opposite: the loop body reads the input in elementwise ops, so its
    # argument is tiled, and the conversion in front of the loop must survive
    # row-major propagation.
    cu = np.array([0, 5, 12], np.int32)

    def fn(cu):
        def body(i, acc):
            return acc + (cu * (i + 1)).astype(jnp.float32)

        out = jax.lax.fori_loop(0, 3, body, jnp.zeros(cu.shape, jnp.float32))
        return out, (cu[1:] - cu[:-1]).astype(jnp.float32)

    device = jax.devices("tt")[0]
    out, lengths = jax.jit(fn, compiler_options=OPTIONS)(jax.device_put(cu, device))
    assert_equal(out, (cu * 6).astype(np.float32))
    assert_equal(lengths, (cu[1:] - cu[:-1]).astype(np.float32))


def test_gather_in_case_branch_from_shared_input():
    # The same for a ttcore.case, whose branches gather from the input and so
    # read it row-major. Its selector, an integer input too, is not a branch
    # argument: row-major propagation used to stop the compile there.
    cu = np.array([0, 5, 12], np.int32)
    t = np.arange(16, dtype=np.int32)

    def fn(i, cu, t):
        branches = [lambda cu, t: jnp.take(cu, t % 3).astype(jnp.float32),
                    lambda cu, t: jnp.take(cu, (t + 1) % 3).astype(jnp.float32)]
        return jax.lax.switch(i, branches, cu, t), (cu[1:] - cu[:-1]).astype(jnp.float32)

    device = jax.devices("tt")[0]
    compiled = jax.jit(fn, compiler_options=OPTIONS)
    for i in (0, 1):
        out, lengths = compiled(*[jax.device_put(a, device) for a in (np.int32(i), cu, t)])
        assert_equal(out, np.take(cu, (t + i) % 3).astype(np.float32))
        assert_equal(lengths, (cu[1:] - cu[:-1]).astype(np.float32))


def test_case_branch_reading_a_shared_input_tiled():
    # The opposite: the branches read the input in elementwise ops, so its
    # argument is tiled, and the conversion in front of the case must survive.
    cu = np.array([0, 5, 12], np.int32)

    def fn(i, cu):
        branches = [lambda cu: (cu * 2).astype(jnp.float32), lambda cu: (cu * 3).astype(jnp.float32)]
        return jax.lax.switch(i, branches, cu), (cu[1:] - cu[:-1]).astype(jnp.float32)

    device = jax.devices("tt")[0]
    compiled = jax.jit(fn, compiler_options=OPTIONS)
    for i in (0, 1):
        out, lengths = compiled(*[jax.device_put(a, device) for a in (np.int32(i), cu)])
        assert_equal(out, (cu * (i + 2)).astype(np.float32))
        assert_equal(lengths, (cu[1:] - cu[:-1]).astype(np.float32))


@pytest.mark.parametrize("trace", [False, True])
def test_dynamic_update_slice_cache(trace):
    # A KV-cache style write: one position in the batch and sequence dims,
    # full head dims before and after, without permuting the cache.
    rng = np.random.default_rng(14)
    cache = rng.normal(size=(2, 4, 16, 8)).astype(jnp.bfloat16)
    update = rng.normal(size=(2, 1, 1, 8)).astype(jnp.bfloat16)

    def write(cache, update, b, s):
        return jax.lax.dynamic_update_slice(cache, update, (0, b, s, 0))

    for b, s in ((1, 5), (3, 15), (0, 0), (9, 40)):
        got = run(write, cache, update, np.int32(b), np.int32(s), trace=trace)
        want = np.array(cache)
        bb, ss = min(b, 3), min(s, 15)
        want[:, bb, ss] = update[:, 0, 0]
        assert_equal(got, want)



def test_dynamic_update_slice_unsigned_starts():
    # Unsigned starts past INT32_MAX clamp to the last position that fits.
    rng = np.random.default_rng(18)
    cache = rng.normal(size=(4, 16, 8)).astype(np.float32)
    update = rng.normal(size=(1, 1, 8)).astype(np.float32)

    def write(cache, update, b, s):
        return jax.lax.dynamic_update_slice(cache, update, (b, s, np.uint32(0)))

    for b, s in ((1, 5), (0xFFFFFFFF, 0x80000000), (2, 0x7FFFFFFF)):
        got = run(write, cache, update, np.uint32(b), np.uint32(s))
        want = np.array(cache)
        want[min(b, 3), min(s, 15)] = update[0, 0]
        assert_equal(got, want)


def test_dynamic_update_slice_unsigned_constant_start():
    # A rank-1 update at a constant start on 32-element boundaries of a buffer
    # ttir-physical-layouts folds is slices and a concat: an unsigned start
    # past INT32_MAX clamps high there too.
    buffer = np.arange(1 << 20, dtype=np.float32)
    update = -np.arange(1, 33, dtype=np.float32)
    for start in (0xFFFFFFFF, 0x80000000, 64):
        got = run(lambda b, u: jax.lax.dynamic_update_slice(b, u, (np.uint32(start),)), buffer, update)
        want = buffer.copy()
        want[min(start, (1 << 20) - 32) :][:32] = update
        assert_equal(got, want)

@pytest.mark.parametrize("shape,window", [((1, 993280), 248320), ((4, 70000), 40000)])
def test_dynamic_update_slice_wide_columns(shape, window):
    # A window of columns wider than the kernels' 64 KiB chunks, as torch_tpu
    # writes a divided [248320] logits row back into the flattened [4, 248320]
    # logits: the source streams in pieces.
    rng = np.random.default_rng(21)
    table = rng.normal(size=shape).astype(np.float32)
    update = rng.normal(size=(1, window)).astype(np.float32)

    def write(table, update, row, column):
        return jax.lax.dynamic_update_slice(table, update, (row, column))

    for row, column in ((0, 0), (shape[0] - 1, shape[1] - window), (0, 1000)):
        got = run(write, table, update, np.int32(row), np.int32(column))
        want = np.array(table)
        want[row, column : column + window] = update[0]
        assert_equal(got, want)


@pytest.mark.parametrize("trace", [False, True])
def test_dynamic_slice(trace):
    # Slices at computed starts, clamped so the window lies in the operand:
    # an element of a vector of sequence offsets (as SGLang-TorchTPU's hybrid
    # models read one per layer), rows of a matrix, a window of columns, and a
    # middle dimension of a bf16 tensor.
    rng = np.random.default_rng(19)
    offsets = np.array([0, 7, 9, 30, 41], np.int32)
    matrix = rng.normal(size=(8, 48)).astype(np.float32)
    cache = rng.normal(size=(2, 6, 32)).astype(jnp.bfloat16)

    def read(offsets, matrix, cache, i, j):
        return (
            jax.lax.dynamic_slice(offsets, (i,), (1,)),
            jax.lax.dynamic_slice(matrix, (i, 0), (2, 48)),
            jax.lax.dynamic_slice(matrix, (i, j), (3, 5)),
            jax.lax.dynamic_slice(cache, (0, i, 0), (2, 1, 32)),
        )

    def window(x, starts, sizes):
        # JAX wraps negative starts once, then the slice clamps them.
        starts = [min(max(s + d if s < 0 else s, 0), d - w) for s, d, w in zip(starts, x.shape, sizes)]
        return x[tuple(slice(s, s + w) for s, w in zip(starts, sizes))]

    device = jax.devices("tt")[0]
    compiled = jax.jit(read, compiler_options=dict(OPTIONS, enable_trace=str(trace).lower()))
    for i, j in ((0, 0), (3, 17), (4, 43), (9, 60), (-2, -5)):
        got = compiled(*[jax.device_put(a, device) for a in (offsets, matrix, cache, np.int32(i), np.int32(j))])
        want = (
            window(offsets, (i,), (1,)),
            window(matrix, (i, 0), (2, 48)),
            window(matrix, (i, j), (3, 5)),
            window(cache, (0, i, 0), (2, 1, 32)),
        )
        for g, w in zip(got, want):
            assert_equal(g, w)


def test_dynamic_slice_unsigned_starts():
    # Unsigned starts past INT32_MAX clamp to the last window that fits.
    x = np.arange(64, dtype=np.int32).reshape(4, 16)
    for i, j in ((1, 5), (0xFFFFFFFF, 0x80000000), (2, 0x7FFFFFFF)):
        got = run(lambda x, i, j: jax.lax.dynamic_slice(x, (i, j), (2, 4)), x, np.uint32(i), np.uint32(j))
        a, b = min(i, 2), min(j, 12)
        assert_equal(got, x[a : a + 2, b : b + 4])


def test_state_pool_update():
    # sglang's recurrent state pool: states.at[slots].set(new_states).
    rng = np.random.default_rng(15)
    pool = rng.normal(size=(32, 4, 64)).astype(np.float32)
    new = rng.normal(size=(3, 4, 64)).astype(np.float32)
    slots = np.array([31, 2, 2], np.int32)
    got = run(lambda p, s, n: p.at[s].set(n), pool, slots, new)
    want = np.array(pool)
    want[31] = new[0]
    want[2] = new[2]
    assert_equal(got, want)


def test_empty_updates():
    # Folds to the operand. (An empty gather result still crashes the layout
    # optimizer on a zero-volume tensor type, as it did before this lowering.)
    x = np.arange(20, dtype=np.float32).reshape(4, 5)
    idx = np.zeros((0,), np.int32)
    assert_equal(run(lambda x, i: x.at[i].set(jnp.zeros((0, 5), jnp.float32)), x, idx), x)


def _compile_ir(tmp_path, fn, *args, trace=False):
    # The TTNN IR the plugin exports for a program.
    device = jax.devices("tt")[0]
    options = dict(
        OPTIONS,
        enable_trace=str(trace).lower(),
        export_path=str(tmp_path),
        export_model_name="routing",
        export_tensors="false",
    )
    compiled = jax.jit(fn, compiler_options=options)
    result = jax.tree.map(np.asarray, compiled(*[jax.device_put(a, device) for a in args]))
    (ir,) = (tmp_path / "irs").glob("ttnn_runtime_routing_*.mlir")
    return result, ir.read_text()


@pytest.mark.parametrize(
    "name,fn,args",
    [
        (
            "embedding",
            lambda t, i: jnp.take(t, i, axis=0, mode="clip"),
            (np.ones((40, 64), jnp.bfloat16), np.array([3, 7], np.int32)),
        ),
        (
            "flip",
            lambda x: jnp.flip(x, axis=0),
            (np.arange(96, dtype=np.float32).reshape(12, 8),),
        ),
        (
            "flip_int",
            lambda x: jnp.flip(x, axis=1),
            (np.arange(96, dtype=np.int32).reshape(12, 8),),
        ),
        (
            "scatter",
            lambda x, i, v: x.at[i].set(v),
            (np.zeros((16, 8), np.float32), np.array([1, 5], np.int32), np.ones((2, 8), np.float32)),
        ),
        (
            "dynamic_slice",
            lambda x, i: jax.lax.dynamic_slice(x, (i,), (1,)),
            (np.array([0, 3, 8], np.int32), np.int32(1)),
        ),
        (
            "dynamic_update_slice",
            lambda x, u: jax.lax.dynamic_update_slice(x, u, (2, 0)),
            (np.zeros((16, 8), np.float32), np.ones((1, 8), np.float32)),
        ),
        (
            "max_pool_grad",
            lambda x: jax.grad(lambda x: jnp.sum(jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")))(x),
            (np.random.default_rng(0).normal(size=(1, 8, 8, 4)).astype(np.float32),),
        ),
    ],
)
def test_indexed_moves_run_on_rows_kernels(tmp_path, name, fn, args):
    # Nothing is routed through ttnn.embedding, ttnn.gather or ttnn.scatter,
    # whose kernels are not built: every indexed move is a rows op.
    result, ir = _compile_ir(tmp_path, fn, *args)
    # Nor through ttnn.slice_dynamic, whose bounds the runtime reads on the
    # host, which ends a trace.
    for op in ('"ttnn.embedding"', '"ttnn.gather"', '"ttnn.scatter"', '"ttnn.embedding_backward"', '"ttnn.slice_dynamic"'):
        assert op not in ir, (name, op)
    assert '"ttnn.rows_gather"' in ir or '"ttnn.rows_scatter"' in ir, name
    cpu = jax.devices("cpu")[0]
    want = np.asarray(jax.jit(fn)(*[jax.device_put(a, cpu) for a in args]))
    assert_equal(result, want)


def test_column_scatter_result_is_tilized_in_its_reshaped_shape(tmp_path):
    # The cross-entropy gradient, softmax minus one-hot: one update per row,
    # scattered as a column into the row's page, then used by tiled ops. The
    # scatter runs on [N, 1, M] row-major pages. Tilizing that result before
    # reshaping it to [N, M] would pad every row's page to 32 rows, 32 times
    # the tensor's size: a [2048, 151936] float32 gradient asked for 39.8 GB.
    rng = np.random.default_rng(31)
    probs = rng.uniform(size=(64, 4096)).astype(np.float32)
    labels = rng.integers(0, 4096, size=64).astype(np.int32)

    def fn(p, l):
        grad = jax.vmap(lambda row, label: row.at[label].add(-1.0))(p, l)
        return grad * 0.5

    result, ir = _compile_ir(tmp_path, fn, probs, labels)
    want = probs.copy()
    want[np.arange(64), labels] -= 1.0
    np.testing.assert_allclose(result, want * 0.5, rtol=1e-6)
    scatters = [line for line in ir.splitlines() if '"ttnn.rows_scatter"' in line]
    assert scatters and all("column = true" in line for line in scatters), scatters
    assert not [line for line in ir.splitlines() if '"ttnn.to_layout"' in line and "64x1x4096" in line]


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.uint32, np.uint8])
def test_returned_column_scatter_is_tilized_in_its_reshaped_shape(tmp_path, dtype, trace):
    # As above, for a column scatter the program returns, as torch_tpu's eager
    # scatter_add_ is: the return's to_layout tilizes the [N, M] tensor on the
    # device, for every data type (uint8 too, so a trace can hold it), and the
    # scatter's [N, 1, M] result stays row-major.
    rng = np.random.default_rng(32)
    table = rng.integers(0, 100, size=(64, 4096)).astype(dtype)
    labels = rng.integers(0, 4096, size=64).astype(np.int32)
    values = rng.integers(0, 100, size=64).astype(dtype)

    def fn(t, l, v):
        return jax.vmap(lambda row, label, value: row.at[label].set(value))(t, l, v)

    result, ir = _compile_ir(tmp_path, fn, table, labels, values, trace=trace)
    want = table.copy()
    want[np.arange(64), labels] = values
    assert_equal(result, want)
    scatters = [line for line in ir.splitlines() if '"ttnn.rows_scatter"' in line]
    assert scatters and all("column = true" in line for line in scatters), scatters
    assert not [line for line in ir.splitlines() if '"ttnn.to_layout"' in line and "64x1x4096" in line]


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, np.float32, np.int32])
@pytest.mark.parametrize("rows", [8192, 1680])
def test_scatter_whole_rows_of_short_pages(dtype, trace, rows):
    # Whole rows of short pages, Qwen4's per-layer-embedding short-convolution
    # state: [9, 8192, 9] slots, a row of 8192 pages of 9 elements each, one
    # slot overwritten per request. The table is copied by DRAM bank regions
    # and each slot written over the copy a bank block at a time (1680 rows
    # fill 7, 8, 12 or 16 banks alike). Positions apply in order: a repeated
    # slot keeps its last row, and an out-of-bounds one is dropped.
    rng = np.random.default_rng(41)
    table = rng.integers(-100, 100, size=(9, rows, 9)).astype(dtype)
    slots = np.array([3, 7, 3, 12], dtype=np.int32)
    updates = rng.integers(-100, 100, size=(4, rows, 9)).astype(dtype)
    got = run(lambda t, s, u: t.at[s].set(u, mode="drop"), table, slots, updates, trace=trace)
    want = table.copy()
    for slot, update in zip(slots, updates):
        if slot < 9:
            want[slot] = update
    assert_equal(got, want)


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, np.float32, np.int32])
def test_scatter_of_a_sliced_row_stays_row_major(tmp_path, dtype, trace):
    # A sliding window per slot, Qwen4's short-convolution state: the slot's
    # row with a new column appended is read in full, and the row without its
    # oldest column is written back. The slice of the row-major row feeds only
    # the scatter, so it is not tilized.
    rng = np.random.default_rng(42)
    state = rng.integers(-100, 100, size=(9, 512, 9)).astype(dtype)
    new = rng.integers(-100, 100, size=(1, 512)).astype(dtype)
    slot = np.array([5], dtype=np.int32)

    def fn(state, new, slot):
        window = jnp.concatenate([state[slot], new[:, :, None]], axis=2)
        return window.sum(axis=2), state.at[slot].set(window[:, :, 1:])

    (total, result), ir = _compile_ir(tmp_path, fn, state, new, slot, trace=trace)
    window = np.concatenate([state[slot], new[:, :, None]], axis=2)
    want = state.copy()
    want[slot] = window[:, :, 1:]
    assert_equal(result, want)
    assert_equal(total, window.astype(np.float32).sum(axis=2).astype(dtype))
    slices = [line for line in ir.splitlines() if '"ttnn.slice_static"' in line and "1x512x9x" in line]
    assert slices
    assert not [line for line in ir.splitlines() if '"ttnn.to_layout"' in line and "1x512x9x" in line]
