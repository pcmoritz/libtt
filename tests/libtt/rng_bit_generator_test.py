"""stablehlo.rng_bit_generator draws Threefry-2x32-20 (DEFAULT/THREE_FRY)
or Philox-4x32-10 (PHILOX) words from native uint64 state. The references
below specify libtt's key/counter mapping.
The second state element advances once per nonempty call, modulo 2^64.
Narrow outputs keep the low bits; uint64 outputs use the first two words of each counter.
"""

import jax
from jax import core
from jax._src.lib.mlir.dialects import hlo
from jax.extend.core import Primitive
from jax.interpreters import mlir
from jax.sharding import NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np
import pytest

M32 = 0xFFFFFFFF
M64 = 0xFFFFFFFFFFFFFFFF
ALGORITHMS = {
    "DEFAULT": jax.lax.RandomAlgorithm.RNG_DEFAULT,
    "THREE_FRY": jax.lax.RandomAlgorithm.RNG_THREE_FRY,
    "PHILOX": jax.lax.RandomAlgorithm.RNG_PHILOX,
}


def bits(state, shape, dtype, algorithm="DEFAULT"):
    with jax.enable_x64(True):
        new_state, values = jax.jit(
            lambda state: jax.lax.rng_bit_generator(
                state, shape, dtype, algorithm=ALGORITHMS[algorithm]
            )
        )(jnp.asarray(state, dtype=jnp.uint64))
    return np.asarray(new_state), np.asarray(values)


# stablehlo.rng_bit_generator with any state and output types, which JAX's
# lax.rng_bit_generator doesn't allow.
rng_bit_generator_p = Primitive("test_rng_bit_generator")
rng_bit_generator_p.multiple_results = True
rng_bit_generator_p.def_abstract_eval(
    lambda state, *, shape, dtype, algorithm: (
        core.ShapedArray(state.shape, state.dtype),
        core.ShapedArray(shape, dtype),
    )
)
mlir.register_lowering(
    rng_bit_generator_p,
    lambda ctx, state, *, shape, dtype, algorithm: hlo.RngBitGeneratorOp(
        *(mlir.aval_to_ir_type(ctx.module_context, aval) for aval in ctx.avals_out),
        hlo.RngAlgorithmAttr.get(algorithm),
        state,
    ).results,
)


def raw_bits(state, shape, dtype, algorithm):
    with jax.enable_x64(True):
        new_state, values = jax.jit(
            lambda state: rng_bit_generator_p.bind(
                state, shape=shape, dtype=np.dtype(dtype), algorithm=algorithm
            )
        )(jnp.asarray(state))
    return np.asarray(new_state), np.asarray(values)


def state(*words):
    return np.array(words, dtype=np.uint64)


def threefry2x32(key, counters):
    """Threefry-2x32 with 20 rounds, as in JAX."""
    ks = [np.uint32(key[0]), np.uint32(key[1])]
    ks.append(ks[0] ^ ks[1] ^ np.uint32(0x1BD11BDA))
    x0 = np.asarray(counters[0], np.uint32) + ks[0]
    x1 = np.asarray(counters[1], np.uint32) + ks[1]
    for i in range(5):
        for r in ((13, 15, 26, 6), (17, 29, 16, 24))[i % 2]:
            x0 = x0 + x1
            x1 = ((x1 << np.uint32(r)) | (x1 >> np.uint32(32 - r))) ^ x0
        x0 = x0 + ks[(i + 1) % 3]
        x1 = x1 + ks[(i + 2) % 3] + np.uint32(i + 1)
    return [x0, x1]


def philox4x32(key, counters):
    """Philox-4x32 with 10 rounds, as Random123's philox4x32_10."""
    k0, k1 = key
    x = [np.asarray(c, np.uint32) for c in counters]
    for r in range(10):
        if r:
            k0, k1 = (k0 + 0x9E3779B9) & M32, (k1 + 0xBB67AE85) & M32
        p0 = x[0].astype(np.uint64) * np.uint64(0xD2511F53)
        p1 = x[2].astype(np.uint64) * np.uint64(0xCD9E8D57)
        hi0, lo0 = (p0 >> np.uint64(32)).astype(np.uint32), p0.astype(np.uint32)
        hi1, lo1 = (p1 >> np.uint64(32)).astype(np.uint32), p1.astype(np.uint32)
        x = [hi1 ^ x[1] ^ np.uint32(k0), lo1, hi0 ^ x[3] ^ np.uint32(k1), lo0]
    return x


def counter_words(algorithm, state, elements):
    """The 32-bit words that libtt draws from a state, in row-major order."""
    seed, offset = map(int, state)
    i, n = np.arange(elements), elements
    if algorithm == "PHILOX":
        return philox4x32(
            (seed & M32, seed >> 32), [i, np.full(n, offset & M32), np.zeros(n), np.full(n, offset >> 32)]
        )
    key = threefry2x32((seed & M32, seed >> 32), [offset >> 32, 0x1BD11BDA])
    return threefry2x32(key, [i, np.full(n, offset & M32)])


def expected(algorithm, state, elements, dtype=np.uint32):
    low, high = counter_words(algorithm, state, elements)[:2]
    if dtype == np.uint64:
        return low.astype(np.uint64) | (high.astype(np.uint64) << 32)
    return low.astype(dtype, copy=False)


def advanced(old, elements):
    new = old.copy()
    new[1] = (int(old[1]) + bool(elements)) & M64
    return new


# Random123's known-answer vectors.
@pytest.mark.parametrize(
    "generator, key, counters, words",
    [
        (threefry2x32, (0, 0), (0, 0), (0x6B200159, 0x99BA4EFE)),
        (threefry2x32, (M32, M32), (M32, M32), (0x1CB996FC, 0xBB002BE7)),
        (threefry2x32, (0x13198A2E, 0x03707344), (0x243F6A88, 0x85A308D3), (0xC4923A9C, 0x483DF7A0)),
        (philox4x32, (0, 0), (0, 0, 0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
        (philox4x32, (M32, M32), (M32,) * 4, (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)),
        (
            philox4x32,
            (0xA4093822, 0x299F31D0),
            (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
            (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
        ),
    ],
)
def test_references_match_known_answers(generator, key, counters, words):
    got = generator(key, [np.array([c], np.uint32) for c in counters])
    assert tuple(int(w[0]) for w in got) == words


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_bits_match_reference(algorithm, dtype):
    old = state(0xDEADBEEF, 3)
    new, values = bits(old, (5, 7), dtype, algorithm)
    np.testing.assert_array_equal(values, expected(algorithm, old, 35, dtype).reshape(5, 7))
    assert values.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(new, advanced(old, 35))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("shape", [(), (1,), (3, 5, 7), (2, 1, 33)])
@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_shapes(algorithm, shape, dtype):
    old = state(0xDEADBEEF, 3)
    elements = int(np.prod(shape))
    new, values = bits(old, shape, dtype, algorithm)
    assert values.shape == shape
    np.testing.assert_array_equal(values, expected(algorithm, old, elements, dtype).reshape(shape))
    np.testing.assert_array_equal(new, advanced(old, elements))


def test_scalar_uint64_stays_on_device(tmp_path):
    # Reshaping a one-element vector to a scalar used to tilize it on the host.
    with jax.enable_x64(True):
        draw = jax.jit(
            lambda s: jax.lax.rng_bit_generator(s, (), np.uint64),
            compiler_options={"export_path": str(tmp_path)},
        )
        _, value = draw(jax.device_put(state(7, 1), jax.devices("tt")[0]))
        assert value.shape == () and value.dtype == np.uint64
    (ir,) = (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")
    assert '"ttnn.from_device"' not in ir.read_text()


@pytest.mark.parametrize("algorithm", ["THREE_FRY", "PHILOX"])
def test_uint64_prefix(algorithm):
    """Draw size and row boundaries must not change either word of a counter."""
    old = state(0xCDA0128987654321, M64)
    shape = (2, 3, 513)
    new, values = bits(old, shape, np.uint64, algorithm)
    np.testing.assert_array_equal(values.ravel(), expected(algorithm, old, values.size, np.uint64))
    np.testing.assert_array_equal(new, advanced(old, values.size))
    _, low = bits(old, shape, np.uint32, algorithm)
    np.testing.assert_array_equal(values.astype(np.uint32), low)
    for smaller in [(129, 1), (65, 7), (65, 8), (65, 9), (5, 511), (5, 512)]:
        _, prefix = bits(old, smaller, np.uint64, algorithm)
        np.testing.assert_array_equal(prefix.ravel(), values.ravel()[:prefix.size])


@pytest.mark.parametrize("size, trace", [(100_000, True), (1 << 20, False), (1 << 20, True)])
def test_large_uint64_vector(size, trace):
    # Two 800 KB rows exceed L1 during trace output copies. At 2**20
    # elements the compiler also tries to fold vectors to reduce tile padding.
    old = state(7, M32)
    with jax.enable_x64(True):
        draw = jax.jit(
            lambda s: jax.lax.rng_bit_generator(s, (size,), np.uint64),
            compiler_options={"optimization_level": "O1", "enable_trace": str(trace).lower()},
        )
        new, first = draw(jnp.asarray(old))
        _, second = draw(new)
        # Fetch both after the replay, which must leave the first result alone.
        np.testing.assert_array_equal(np.asarray(first), expected("DEFAULT", old, size, np.uint64))
        np.testing.assert_array_equal(np.asarray(second), expected("DEFAULT", advanced(old, size), size, np.uint64))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_large_output(algorithm):
    """16M elements, as torch.rand(4096, 4096) draws."""
    old = state(7, 1)
    new, values = bits(old, (4096, 4096), np.uint32, algorithm)
    np.testing.assert_array_equal(values.ravel(), expected(algorithm, old, 4096 * 4096))
    np.testing.assert_array_equal(new, advanced(old, 4096 * 4096))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_three_word_states_are_errors(algorithm):
    # A third word has no room in the key or counter: Philox XORed its high
    # word into the key, so [42, 0, 2**32] drew the stream of [42 + 2**32, 0, 0],
    # and Threefry ignored it.
    with pytest.raises(jax.errors.JaxRuntimeError, match="needs a state of two unsigned 64-bit integers"):
        raw_bits(state(42, 0, 2**32), (4,), np.uint32, algorithm)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_consecutive_calls_use_other_counters(algorithm):
    """Each call's state is the last call's output state, so the counters'
    second words differ, whatever the sizes."""
    current, drawn = state(11, 0), []
    for elements in (1, 3, 35, 2, 64):
        new, values = bits(current, (elements,), np.uint32, algorithm)
        np.testing.assert_array_equal(values, expected(algorithm, current, elements))
        np.testing.assert_array_equal(new, advanced(current, elements))
        current = new
        drawn.append(values)
    drawn = np.concatenate(drawn)
    assert len(np.unique(drawn)) == len(drawn)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32])
def test_same_state_gives_same_bits(algorithm, dtype):
    _, first = bits(state(42, 0), (64, 128), dtype, algorithm)
    _, second = bits(state(42, 0), (64, 128), dtype, algorithm)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_other_states_give_other_bits(algorithm):
    _, base = bits(state(1, 0), (32, 32), np.uint32, algorithm)
    _, other_seed = bits(state(2, 0), (32, 32), np.uint32, algorithm)
    _, other_offset = bits(state(1, 1), (32, 32), np.uint32, algorithm)
    for other in (other_seed, other_offset):
        assert np.mean(base == other) < 0.01


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_high_state_words_affect_bits(algorithm):
    _, base = bits(state(5, 1), (64,), np.uint32, algorithm)
    for other in (state(5 + 2**32, 1), state(5, 1 + 2**32)):
        new, values = bits(other, (64,), np.uint32, algorithm)
        np.testing.assert_array_equal(values, expected(algorithm, other, 64))
        np.testing.assert_array_equal(new, advanced(other, 64))
        assert not np.array_equal(values, base)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_counter_high_word_does_not_alias_another_seed(algorithm):
    # XORing the counter high word into the seed makes these streams identical.
    _, carried = bits(state(42, 2**32), (64,), np.uint32, algorithm)
    _, neighboring_seed = bits(state(43, 0), (64,), np.uint32, algorithm)
    assert not np.array_equal(carried, neighboring_seed)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_counter_wraps(algorithm):
    old = state(5, M32)
    new, values = bits(old, (35,), np.uint32, algorithm)
    np.testing.assert_array_equal(new, state(5, 2**32))
    np.testing.assert_array_equal(values, expected(algorithm, old, 35))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_bits_are_balanced(algorithm, dtype):
    """Each random bit is set half the time."""
    width = np.iinfo(dtype).bits
    _, values = bits(state(3, 5), (256, 256), dtype, algorithm)
    values = values.astype(np.uint64).ravel()
    ones = np.array([np.mean((values >> np.uint64(b)) & np.uint64(1)) for b in range(width)])
    # 65536 samples per bit: the standard deviation of the mean is 0.002.
    np.testing.assert_allclose(ones, 0.5, atol=0.01)
    # About as many distinct values as random draws give.
    distinct = 2.0**width * -np.expm1(values.size * np.log1p(-(2.0**-width)))
    assert len(np.unique(values)) > 0.95 * distinct


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_sharded_output_matches_unsharded(algorithm, dtype):
    """Each device draws the whole output and keeps its shard, as XLA does by
    default. Drawing only the shard repeated the first shard on every device:
    a device sees its shard's local element indices."""
    devices = jax.devices("tt")
    if len(devices) < 2:
        pytest.skip("needs at least two devices")
    mesh = jax.make_mesh((len(devices),), ("x",), devices=devices)
    replicated = NamedSharding(mesh, P())
    old = state(0xDEADBEEF, 3)
    shape = (32 * len(devices), 40)
    with jax.enable_x64(True):
        draw = jax.jit(
            lambda s: jax.lax.rng_bit_generator(s, shape, dtype, algorithm=ALGORITHMS[algorithm]),
            out_shardings=(replicated, NamedSharding(mesh, P("x"))),
        )
        new, values = draw(jax.device_put(jnp.asarray(old), replicated))
        new, values = np.asarray(new), np.asarray(values)
    np.testing.assert_array_equal(values.ravel(), expected(algorithm, old, values.size, dtype))
    np.testing.assert_array_equal(new, advanced(old, values.size))


@pytest.mark.parametrize("to_sharded", [True, False])
def test_uint64_reshards(to_sharded):
    """Shardy's collectives and reshard composites move uint64 values as
    low/high pairs: slicing a replicated value didn't compile, and gathering
    shards lost the high words."""
    devices = jax.devices("tt")
    if len(devices) < 2:
        pytest.skip("needs at least two devices")
    mesh = jax.make_mesh((len(devices),), ("x",), devices=devices)
    replicated, rows = NamedSharding(mesh, P()), NamedSharding(mesh, P("x"))
    source, target = (replicated, rows) if to_sharded else (rows, replicated)
    x = (np.arange(32 * len(devices) * 8, dtype=np.uint64) * (2**32 + 7)).reshape(-1, 8)
    with jax.enable_x64(True):
        doubled = jax.jit(lambda a: a + a, in_shardings=source, out_shardings=target)(jax.device_put(x, source))
        np.testing.assert_array_equal(np.asarray(doubled), x + x)


def test_empty_output_keeps_the_state():
    new, values = bits(state(1, 2), (0, 3), np.uint32)
    assert values.shape == (0, 3)
    np.testing.assert_array_equal(new, state(1, 2))


@pytest.mark.parametrize(
    "old, dtype, message",
    [
        (state(1, 2), np.float32, "generates unsigned integers of up to 64 bits, not 'f32'"),
        (state(1, 2), np.int32, "generates unsigned integers of up to 64 bits, not 'i32'"),
        (state(1), np.uint32, "needs a state of two unsigned 64-bit integers"),
        (np.array([1, 2], np.uint32), np.uint32, "needs a state of two unsigned 64-bit integers"),
    ],
)
def test_unsupported_types_are_errors(old, dtype, message):
    with pytest.raises(jax.errors.JaxRuntimeError, match=message):
        raw_bits(old, (4,), dtype, "DEFAULT")


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_full_counter_wraps(algorithm):
    old = state(5 + 2**32, M64)
    new, values = bits(old, (35,), np.uint32, algorithm)
    np.testing.assert_array_equal(new, state(int(old[0]), 0))
    np.testing.assert_array_equal(values, expected(algorithm, old, 35))


def test_uint64_state_buffers_and_addition():
    a = np.array([0, M32, 2**32, M64, 2**63, 2**63 - 1], np.uint64)
    b = np.array([M64, 1, M32, 1, 2**63, 2**63 + 1], np.uint64)
    with jax.enable_x64(True):
        x = jax.device_put(a)
        np.testing.assert_array_equal(np.asarray(x), a)
        np.testing.assert_array_equal(np.asarray(jax.jit(lambda x, y: x + y)(x, b)), a + b)
        np.testing.assert_array_equal(np.asarray(jax.jit(lambda: jnp.asarray(a))()), a)
        # Both halves must survive reordering and selecting a new seed.
        updated = jax.jit(lambda x: jax.lax.dynamic_update_slice(x, jnp.array([M64], jnp.uint64), (0,)))(x)
        want = a.copy()
        want[0] = M64
        np.testing.assert_array_equal(np.asarray(updated), want)


@pytest.mark.parametrize("dtype", [np.float32, np.uint64])
def test_dynamic_update_slice_with_uint64_indices(dtype):
    # uint64 indices become low/high pairs too. Only uint64 data gains the
    # pair dimension and its zero start index: float32 data got three indices
    # for its two dimensions, which aborted the compiler.
    x = (np.arange(32, dtype=np.uint64) * (2**32 + 3)).astype(dtype).reshape(4, 8)
    update = np.full((2, 3), 7, dtype)
    want = x.copy()
    want[1:3, 2:5] = update
    with jax.enable_x64(True):
        update_slice = jax.jit(lambda x, u, i, j: jax.lax.dynamic_update_slice(x, u, (i, j)))
        np.testing.assert_array_equal(np.asarray(update_slice(x, update, np.uint64(1), np.uint64(2))), want)


def test_uint64_strided_buffers_and_bitcasts():
    values = (np.arange(6 * 19, dtype=np.uint64) * (2**32 + 7)).reshape(6, 19)[::2].T
    with jax.enable_x64(True):
        x = jax.device_put(values, jax.devices("tt")[0])
        np.testing.assert_array_equal(np.asarray(x), values)
        np.testing.assert_array_equal(np.asarray(jax.jit(lambda a: a + a)(x)), values + values)
        words = jax.jit(lambda a: jax.lax.bitcast_convert_type(a, jnp.uint32))(x)
        expected_words = np.ascontiguousarray(values).view(np.uint32).reshape(*values.shape, 2)
        np.testing.assert_array_equal(np.asarray(words), expected_words)
        restored = jax.jit(lambda a: jax.lax.bitcast_convert_type(a, jnp.uint64))(words)
        np.testing.assert_array_equal(np.asarray(restored), values)


@pytest.mark.parametrize("impl", ["threefry2x32", "unsafe_rbg"])
def test_split_in_loop(impl):
    # The loop carries uint32 words, but splitting the key uses a uint64
    # counter (Threefry) or bitcasts the words to uint64 (RBG).
    def split(_, key):
        return jax.random.split(key)[0]

    key = jax.random.key(13, impl=impl)
    expected = key
    for i in range(3):
        expected = split(i, expected)
    actual = jax.lax.fori_loop(0, 3, split, key)
    np.testing.assert_array_equal(jax.random.key_data(actual), jax.random.key_data(expected))


def test_jax_rbg_key_bitcasts():
    # JAX stores RBG state as u32[4], bitcasting to/from u64[2]. Its initial
    # state duplicates the key words: high seed and counter bits must not cancel.
    draw = jax.jit(lambda k: jax.random.bits(k, shape=(64,), dtype=jnp.uint32))
    first = np.asarray(draw(jax.random.key(42, impl="rbg")))
    again = np.asarray(draw(jax.random.key(42, impl="rbg")))
    other = np.asarray(draw(jax.random.key(43, impl="rbg")))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
