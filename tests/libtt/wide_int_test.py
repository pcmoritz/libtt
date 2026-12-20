"""64-bit integers that need all 64 bits are exact on device (stablehlo-wide-integers, ttnn INT64 and
ttnn::experimental::wide_int); the int64 values that fit in 32 bits keep working as before.

Qwen4's N-gram hash multiplies token ids by 63-bit constants, XORs the products and takes the remainder by
table sizes near 1e7: every id was wrong when int64 values were stored in 32 bits on device.
"""

import operator

import jax
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import hlo
from jax.extend.core import Primitive
from jax.interpreters import mlir
import jax.numpy as jnp
import numpy as np
import pytest


def run(f, *args):
    with jax.enable_x64(True):
        dev = jax.devices("tt")[0]
        return jax.tree.map(np.asarray, jax.jit(f)(*(jax.device_put(a, dev) for a in args)))


def reference(f, *args):
    with np.errstate(over="ignore"):
        return f(*args)


def assert_same(got, want):
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


TOKENS = np.random.default_rng(0).integers(0, 248320, size=(257, 3), dtype=np.int64)
MULTIPLIERS = np.array([33350356283905, 20916434706183, 4120394562887], dtype=np.int64)
SIZES = np.array([10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189], dtype=np.int64)


def ngram_mix(t, m):
    return (t[:, 0] * m[0]) ^ (t[:, 1] * m[1]) ^ (t[:, 2] * m[2])


def ngram_hash(t, m, s):
    return ngram_mix(t, m)[:, None] % s[None, :]


@pytest.mark.parametrize("level", ["O0", "O1"])
@pytest.mark.parametrize("dtype", [np.int64, np.int32])
def test_ngram_hash(level, dtype, tmp_path):
    def hash_ids(t, m, s):
        return ngram_hash(t, m, s).astype(dtype)

    args = TOKENS, MULTIPLIERS, SIZES
    with jax.enable_x64(True):
        f = jax.jit(hash_ids, compiler_options={"optimization_level": level, "export_path": str(tmp_path)})
        result = f(*jax.device_put(args, jax.devices("tt")[0]))
        result.copy_to_host_async()
        assert_same(np.asarray(result), reference(hash_ids, *args))

    # Three multiplies, two XORs and one modulo even for a 32-bit index.
    # Only the int32 output may need tiling.
    (ir,) = (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")
    program = ir.read_text()
    assert program.count('"ttnn.wide_int"') == 6
    assert program.count('"ttnn.to_layout"') <= (1 if dtype == np.int32 else 0)
    assert '"ttnn.from_device"' not in program


def test_ngram_hash_with_strided_inputs():
    # Expose the full slice/reshape/broadcast chain to the wide integer pass.
    # The multiplications read distinct columns and scalar multipliers.
    def f(t, m, s):
        mix = ngram_mix(t, m)
        shape = (t.shape[0], s.size)
        return jax.lax.rem(jnp.broadcast_to(mix[:, None], shape), jnp.broadcast_to(s, shape))

    assert_same(run(f, TOKENS, MULTIPLIERS, SIZES), reference(ngram_hash, TOKENS, MULTIPLIERS, SIZES))


def test_ngram_hash_with_constant_multipliers():
    def f(t, s):
        return ngram_hash(t, jnp.asarray(MULTIPLIERS), s)

    assert_same(run(f, TOKENS, SIZES), reference(ngram_hash, TOKENS, MULTIPLIERS, SIZES))


BIG = np.random.default_rng(1).integers(-(1 << 62), 1 << 62, size=(4, 33), dtype=np.int64)
BIG[0, :8] = [0, 1, -1, np.iinfo(np.int64).min, np.iinfo(np.int64).max, 1 << 32, -(1 << 32), 0xFFFFFFFF]
SMALL = np.random.default_rng(2).integers(1, 1 << 20, size=(4, 33), dtype=np.int64)


def test_uint64_loop_with_capture():
    def f(x, mask, remaining):
        def body(state):
            n, v = state
            return n >> 16, (v >> 1) ^ mask

        return jax.lax.while_loop(lambda state: state[0] != 0, body, (remaining, x))[1]

    x = BIG.view(np.uint64)
    mask = np.flip(x, axis=1).copy()
    # Only the high word is set initially. Narrowing it would skip all three iterations.
    expected = x
    for _ in range(3):
        expected = (expected >> 1) ^ mask
    assert_same(run(f, x, mask, np.uint64(1 << 32)), expected)
    assert_same(run(f, x, mask, np.uint64(0)), x)


# lax.cond emits stablehlo.case. Emit stablehlo.if directly to exercise its
# opposite branch order with the same captured operands.
_if = Primitive("test_uint64_if")
_if.def_abstract_eval(lambda pred, x, mask: x)


def _lower_if(ctx, pred, x, mask):
    op = hlo.IfOp([x.type], pred)
    with ir.InsertionPoint(op.true_branch.blocks.append()):
        hlo.ReturnOp([hlo.XorOp(x, mask).result])
    with ir.InsertionPoint(op.false_branch.blocks.append()):
        hlo.ReturnOp([hlo.AddOp(x, mask).result])
    return op.results


mlir.register_lowering(_if, _lower_if)


@pytest.mark.parametrize("use_if", [False, True], ids=["case", "if"])
def test_uint64_cond_with_capture(use_if):
    def f(pred, x, mask):
        if use_if:
            return _if.bind(pred, x, mask)
        return jax.lax.cond(pred, lambda v: v ^ mask, lambda v: v + mask, x)

    x = BIG.view(np.uint64)
    mask = np.flip(x, axis=1).copy()
    for pred in (False, True):
        assert_same(run(f, np.bool_(pred), x, mask), x ^ mask if pred else x + mask)


def test_uint64_population_count():
    x = BIG.view(np.uint64)
    expected = np.bitwise_count(x).astype(np.uint64)
    assert_same(run(jax.lax.population_count, x), expected)


@pytest.mark.parametrize("index", [np.uint8(128), np.uint16(2**15), np.uint32(2**31), np.uint64(2**63), np.int64(2**32)])
@pytest.mark.parametrize("constant", [True, False])
def test_uint64_update_slice_clamps_before_narrowing(index, constant):
    x = BIG.view(np.uint64)
    update = x[:2, :3].copy()
    want = x.copy()
    want[1:3, -3:] = update

    def f(a, u, i=index):
        return jax.lax.dynamic_update_slice(a, u, (type(index)(1), i))

    got = run(f, x, update) if constant else run(f, x, update, index)
    assert_same(got, want)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: a ^ b,
        lambda a, b: a & b,
        lambda a, b: a < b,
        lambda a, b: a == b,
        lambda a, b: jnp.maximum(a, b) if isinstance(a, jax.Array) else np.maximum(a, b),
        lambda a, b: a // b,
        lambda a, b: a % b,
        lambda a, b: a >> (b % 64),
        lambda a, b: (a.T * 3)[::2] - b[:, ::2].T[:17],
        lambda a, b: (jnp if isinstance(a, jax.Array) else np).sign(a) * b,
        lambda a, b: jax.lax.clamp(-b, a >> 40, b) if isinstance(a, jax.Array) else np.clip(a >> 40, -b, b),
    ],
    ids=["add", "sub", "mul", "xor", "and", "lt", "eq", "max", "floordiv", "mod", "shift", "views", "sign", "clamp"],
)
def test_elementwise(f):
    assert_same(run(f, BIG, SMALL), reference(f, BIG, SMALL))


@pytest.mark.parametrize("dtype", [np.int64, np.int32])
def test_signed_modulo(dtype):
    # Include both divisor signs, division by zero, exact multiples and INT64_MIN % -1.
    values = np.array([0, 1, -1, 6, -6, 1 << 44, -(1 << 44), np.iinfo(np.int64).min, np.iinfo(np.int64).max])
    with np.errstate(divide="ignore", over="ignore"):
        expected = values[:, None] % values[None, :]
    assert_same(run(lambda x, y: (x[:, None] % y[None, :]).astype(dtype), values, values), expected.astype(dtype))


def test_different_broadcasts_are_not_modulo():
    # The divisor varies by column, but its sign here varies by row.
    x = np.array([[-5, 7, 1 << 45], [5, -7, -11], [15, 8, -13]], dtype=np.int64)
    y = np.array([3, -2, 0], dtype=np.int64)

    def f(a, b):
        d = jnp.where(b == 0, 1, b)
        r = jax.lax.rem(a, jnp.broadcast_to(d, a.shape))
        return jnp.where(((r < 0) != (d < 0)[:, None]) & (r != 0), r + d, r)

    d = np.where(y == 0, 1, y)
    r = np.fmod(x, d)
    assert_same(run(f, x, y), np.where(((r < 0) != (d < 0)[:, None]) & (r != 0), r + d, r))


def test_rank9_transpose():
    x = np.arange(2**9, dtype=np.int64).reshape((2,) * 9) << 34
    assert_same(run(lambda a: a.T, x), x.T)


def test_segmented_rows():
    # Several cores write one row. Exercise both direct and staged writes, including the last partial segment.
    x = np.random.default_rng(3).integers(-(1 << 61), 1 << 61, size=(3, 513), dtype=np.int64)

    def f(a):
        y = a * 3
        return y, y.astype(np.int32), y.astype(np.uint8), y < 0

    for got, want in zip(run(f, x), f(x)):
        assert_same(got, want)


def test_conversions():
    def f(a):
        return a.astype(jnp.float32), (a >> 40).astype(jnp.int32), a.astype(jnp.int32)

    got = run(lambda a: f(a), BIG)
    with np.errstate(over="ignore"):
        want = (BIG.astype(np.float32), (BIG >> 40).astype(np.int32), BIG.astype(np.int32))
    for g, w in zip(got, want):
        assert_same(np.asarray(g), w)


@pytest.mark.parametrize("bitcast", [False, True], ids=["convert", "bitcast"])
@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
def test_change_signedness(dtype, bitcast):
    values = BIG.view(np.int64 if dtype == np.uint64 else np.uint64)

    def f(a):
        return jax.lax.bitcast_convert_type(a, dtype) if bitcast else a.astype(dtype)

    assert_same(run(f, values), values.view(dtype))


def test_join_signed_words():
    # The low word's sign bit must not overwrite the high word.
    words = np.array([[-1, 0], [-2147483648, 123], [1, -1], [2, -2147483648]], np.int32)
    got = run(lambda a: jax.lax.bitcast_convert_type(a, jnp.uint64), words)
    assert_same(got, words.view(np.uint64).reshape(-1))


def test_wide_constants():
    def f(a):
        return a * np.int64(0x123456789A) + np.int64(1 << 40)

    assert_same(run(f, SMALL), reference(f, SMALL))


NARROW_CONSTANTS = np.array([0x123456789A, -0x123456789A, 0x12FFFFFFFF, -(1 << 63), (1 << 63) - 1], np.int64)


@pytest.mark.parametrize("constant", [*NARROW_CONSTANTS, pytest.param(NARROW_CONSTANTS, id="tensor")])
@pytest.mark.parametrize("op", [operator.mul, operator.add, operator.xor])
def test_narrow_constants_wrap(constant, op):
    # The broadcast constant stays narrow: only the result's low word is used.
    values = np.array([-123, -1, 0, 1, 123], dtype=np.int64)

    def f(a):
        return op(a, constant).astype(np.int32)

    assert_same(run(f, values), reference(f, values))


@pytest.mark.parametrize("minimum", [True, False])
def test_shared_reduction_identity(minimum):
    values = np.array([1, 2, 123], dtype=np.int64) * (1 if minimum else -1)
    identity = np.int64(np.iinfo(np.int64).max if minimum else np.iinfo(np.int64).min)

    def f(a):
        c = jnp.asarray(identity)
        reduced = jax.lax.reduce(a, c, jax.lax.min if minimum else jax.lax.max, (0,))
        return reduced, (a * c).astype(jnp.int32)

    reduced, product = run(f, values)
    assert_same(reduced, values.min() if minimum else values.max())
    assert_same(product, (values * identity).astype(np.int32))


def test_narrow_int64_keeps_working():
    # Positions and indices: values that fit in 32 bits through the 32-bit kernels.
    p = np.arange(64, dtype=np.int64).reshape(4, 16)

    def f(p):
        return (
            jnp.cumsum(p, axis=1) + 1,
            jnp.argmax(p, axis=1),
            p[jnp.arange(4), 3],
            jnp.sum(p * 3, axis=1) - p[:, 0],
            jnp.sort(-p, axis=1),
        )

    got = run(f, p)
    want = (
        np.cumsum(p, axis=1) + 1,
        np.argmax(p, axis=1),
        p[np.arange(4), 3],
        np.sum(p * 3, axis=1) - p[:, 0],
        np.sort(-p, axis=1),
    )
    for g, w in zip(got, want):
        np.testing.assert_array_equal(np.asarray(g), w)


@pytest.mark.parametrize(
    "f",
    [
        lambda a, b: (jnp if isinstance(a, jax.Array) else np).pad(a, ((1, 0), (0, 2)), constant_values=np.iinfo(np.int64).min),
        lambda a, b: (jnp if isinstance(a, jax.Array) else np).concatenate([a * 3, b], axis=1),
        lambda a, b: a[::-1, ::-1] + 1,
        lambda a, b: a[b[0] % 4] * 5,
        lambda a, b: jax.lax.dynamic_update_slice(a, b[:2, :3] << 40, (b[0, 0] % 2, b[0, 1] % 30))
        if isinstance(a, jax.Array)
        else _dus(a, b[:2, :3] << 40, b[0, 0] % 2, b[0, 1] % 30),
        lambda a, b: jax.lax.dynamic_slice(a * 7, (b[0, 0] % 2, b[0, 1] % 30), (2, 3))
        if isinstance(a, jax.Array)
        else (a * 7)[b[0, 0] % 2 : b[0, 0] % 2 + 2, b[0, 1] % 30 : b[0, 1] % 30 + 3],
    ],
    ids=["pad", "concatenate", "reverse", "gather", "dynamic_update_slice", "dynamic_slice"],
)
def test_data_movement(f):
    assert_same(run(f, BIG, SMALL), reference(f, BIG, SMALL))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_scatter_set(dtype):
    x = BIG.astype(dtype)
    idx = np.array([1, 3], np.int32)
    want = x.copy()
    want[idx] = x[:2]
    assert_same(run(lambda a, i: a.at[i].set(a[:2]), x, idx), want)


@pytest.mark.parametrize("minimum", [True, False])
@pytest.mark.parametrize("start", [0, 1])
def test_scatter_extrema(minimum, start, tmp_path):
    # Empty bags keep the identity, even when it is also used to mask updates.
    identity = np.iinfo(np.int64).max if minimum else np.iinfo(np.int64).min
    rows = np.array([1, 1, 2], np.int64)
    updates = np.array(
        [[2**32, -1, 2**31 - 1], [1, -(2**32), 2**31], [identity, 2**40, -2**40]], np.int64
    )[:, start:]

    def f(i, x):
        dest = jnp.full((3, 3), identity, dtype=jnp.int64).at[i, start:]
        values = dest.min(x) if minimum else dest.max(x)
        return values, jnp.where(values == identity, 0, values)

    expected = np.full((3, 3), identity, np.int64)
    (np.minimum if minimum else np.maximum).at(expected, (rows, slice(start, None)), updates)
    with jax.enable_x64(True):
        compiled = jax.jit(f, compiler_options={"export_path": str(tmp_path)})
        values, masked = compiled(*jax.device_put((rows, updates), jax.devices("tt")[0]))
    assert_same(values, expected)
    assert_same(masked, np.where(expected == identity, 0, expected))
    assert_same(run(lambda i, x: f(i, x)[0].astype(jnp.int32), rows, updates), expected.astype(np.int32))

    (ir,) = (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")
    program = ir.read_text()
    assert '"ttnn.rows_scatter"' in program
    assert '"ttnn.from_device"' not in program


SCATTER_ROWS, SCATTER_COLUMNS = np.array([1, 3, 1]), np.array([4, 0, 4])


@pytest.mark.parametrize(
    "key",
    [SCATTER_ROWS, (SCATTER_ROWS, slice(1, 3)), (slice(None), SCATTER_COLUMNS), (SCATTER_ROWS, SCATTER_COLUMNS)],
    ids=["rows", "partial_rows", "columns", "elements"],
)
@pytest.mark.parametrize("minimum", [True, False], ids=["min", "max"])
@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_scatter_min_max(dtype, minimum, key):
    # torch_tpu's embedding bags scatter into the identity, then replace what is left of it with 0.
    identity = dtype(np.iinfo(dtype).max if minimum else np.iinfo(dtype).min)
    x = np.full((4, 5), identity)
    x[3] = BIG[3, :5].view(dtype)
    updates = BIG.view(dtype).flat[: x[key].size].reshape(x[key].shape)

    def scatter(a, u):
        return a.at[key].min(u) if minimum else a.at[key].max(u)

    def f(a, u):
        y, bags = scatter(a, u), scatter(jnp.full(a.shape, identity), u)
        return y, y.astype(jnp.int32), jnp.where(bags == identity, 0, bags)

    def reference(a):
        (np.minimum if minimum else np.maximum).at(a, key, updates)
        return a

    want, bags = reference(x.copy()), reference(np.full(x.shape, identity))
    got = run(f, x, updates)
    for g, w in zip(got, (want, want.astype(np.int32), np.where(bags == identity, dtype(0), bags))):
        assert_same(g, w)


def test_scatter_min_scalar():
    x, update = np.array(1 << 40, np.int64), np.array(-(1 << 40), np.int64)
    assert_same(run(lambda a, u: a.at[()].min(u), x, update), update)


@pytest.mark.parametrize("index_dtype", [np.int64, np.uint64])
def test_scatter_min_permutes(index_dtype):
    # A batch dimension in the middle and leading update windows: both are permuted to whole rows and back.
    x = BIG[:, :30].reshape(4, 2, 15)
    updates = BIG.flat[40:130].reshape(15, 2, 3)
    rows = np.array([[1, 3, 1], [0, 2, 0]], index_dtype)
    dims = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(0,),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,),
        operand_batching_dims=(1,),
        scatter_indices_batching_dims=(0,),
    )
    want = x.copy()
    for batch in range(2):
        np.minimum.at(want[:, batch], rows[batch], updates[:, batch].T)
    assert_same(run(lambda a, i, u: jax.lax.scatter_min(a, i[..., None], u, dims), x, rows, updates), want)


def _dus(a, u, i, j):
    out = a.copy()
    out[i : i + u.shape[0], j : j + u.shape[1]] = u
    return out


def test_float64_bitcasts():
    # float64 random numbers bitcast uint64 bits; the device holds float64 as float32.
    bits = np.array([0x3FF0000000000000, 0x4000000000000000, 0xC00921FB54442D18, 0x3FB999999999999A], np.uint64)
    as_float = bits.view(np.float64)
    np.testing.assert_allclose(run(lambda b: jax.lax.bitcast_convert_type(b, jnp.float64), bits), as_float, rtol=1e-7)
    back = run(lambda b: jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(b, jnp.float64), jnp.uint64), bits)
    np.testing.assert_array_equal(back, as_float.astype(np.float32).astype(np.float64).view(np.uint64))
    with jax.enable_x64(True):
        u = jax.jit(lambda k: jax.random.uniform(k, (64,), jnp.float64))(jax.random.key(0))
    assert u.dtype == jnp.float64 and np.all((np.asarray(u) >= 0) & (np.asarray(u) < 1))


@pytest.mark.parametrize("spec", [("x", None), (None, None)], ids=["row_split", "replicated"])
def test_wide_values_cross_shard_maps(spec):
    # Multi-chip graphs run in a shard_map: wide arguments (a model's multiplier buffers), results and values
    # inside it keep all 64 bits.
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    devices = jax.devices("tt")
    if len(devices) < 2:
        pytest.skip("needs at least two devices")
    mesh = Mesh(np.array(devices[: 2 * (len(devices) // 2)]), ("x",))
    with jax.enable_x64(True):
        put = lambda a, s: jax.device_put(a, NamedSharding(mesh, PartitionSpec(*s)))  # noqa: E731
        tokens = TOKENS[:256]
        got = jax.jit(ngram_hash)(put(tokens, spec), put(MULTIPLIERS, (None,)), put(SIZES, (None,)))
        assert_same(np.asarray(got), reference(ngram_hash, tokens, MULTIPLIERS, SIZES))
        big = BIG[:, :32].reshape(8, 16)
        got = jax.jit(lambda a: a * 3 + (a >> 20))(put(big, spec))
        assert_same(np.asarray(got), reference(lambda a: a * 3 + (a >> 20), big))
