"""Upstream's D2M elementwise fusion (the enable_create_d2m_subgraphs compile
option: TTNN elementwise chains outlined into D2M subgraphs and compiled to
generated kernels), opt-in, on libtt's tt-metal. Each case runs through D2M
(a ttnn.generic in the compiled program) and matches NumPy; the comments name
what failed before tt_mlir_d2m_elementwise.patch."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

F32, BF16 = jnp.float32, jnp.bfloat16


def run_d2m(f, args, tmp_path, trace=False):
    """Results of f on the TT device with D2M fusion on, and the number of
    D2M programs (ttnn.generic) in the compiled program."""
    run = jax.jit(
        f,
        compiler_options={
            "enable_create_d2m_subgraphs": "true",
            "enable_trace": str(trace).lower(),
            "export_path": str(tmp_path),
            "export_model_name": "d2m",
            "export_tensors": "false",
        },
    )
    device = jax.devices("tt")[0]
    on_device = [jax.device_put(a, device) for a in args]
    out = run(*on_device)
    if trace:
        out = run(*on_device)
    generics = sum(ir.read_text().count('"ttnn.generic"') for ir in (tmp_path / "irs").glob("ttnn_runtime_d2m_*.mlir"))
    return [np.asarray(o, np.float64) for o in jax.tree.leaves(out)], generics


def check(got, want, rtol):
    for g, w in zip(got, jax.tree.leaves(want)):
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, w, rtol=0, atol=rtol * np.max(np.abs(w)))


def inputs(shape, dtype=BF16, count=3, seed=0):
    rng = np.random.default_rng(seed)
    return [jnp.asarray(rng.uniform(-2, 2, shape), F32).astype(dtype) for _ in range(count)]


def as_f64(args):
    return [np.asarray(a, np.float64) for a in args]


BF16_TOL, F32_TOL = 2e-2, 1e-5

UNARY = {
    "exp": (jnp.exp, np.exp),
    "neg": (jnp.negative, np.negative),
    "abs": (jnp.abs, np.abs),
    "tanh": (jnp.tanh, np.tanh),
}


# TTNN fuses a unary op into the binary op after it (its input or output
# activations); the D2M subgraph's TTNN -> TTIR conversion dropped them:
# exp(x) * y + z computed x * y + z.
@pytest.mark.parametrize("unary", UNARY)
@pytest.mark.parametrize("dtype", [BF16, F32])
def test_fused_activations(unary, dtype, tmp_path):
    jf, nf = UNARY[unary]
    args = inputs((64, 256), dtype)
    got, generics = run_d2m(lambda x, y, z: (jf(x) * y + z, jf(x * y) + z), args, tmp_path)
    assert generics >= 1
    x, y, z = as_f64(args)
    check(got, (nf(x) * y + z, nf(x * y) + z), BF16_TOL if dtype == BF16 else F32_TOL)


# An activation D2M cannot rebuild (relu6) keeps its binary op on TTNN; D2M
# took it and failed to legalize ttnn.multiply.
def test_activation_without_ttir_op(tmp_path):
    args = inputs((64, 256))
    got, _ = run_d2m(lambda x, y, z: jax.nn.relu6(x * 4) * y + z, args, tmp_path)
    x, y, z = as_f64(args)
    check(got, [np.clip(x * 4, 0, 6) * y + z], BF16_TOL)


# FP32 chains computed in a 16-bit DST (BF16 precision, 5e-3).
def test_float32_chain(tmp_path):
    args = inputs((64, 256), F32)
    got, generics = run_d2m(lambda x, y, z: (x * y + z, jnp.exp(x) * y + z), args, tmp_path)
    assert generics >= 1
    x, y, z = as_f64(args)
    check(got, (x * y + z, np.exp(x) * y + z), F32_TOL)


# BF16 <-> FP32 typecasts ran libtt's tt-metal typecasts, which expect TTNN's
# raw UInt16 tiles: infinities.
def test_bfloat16_float32_casts(tmp_path):
    args = inputs((64, 256))
    got, generics = run_d2m(
        lambda x, y, z: ((x.astype(F32) * y.astype(F32)).astype(BF16) + z, (x * y + z).astype(F32) * 2),
        args,
        tmp_path,
    )
    assert generics >= 1
    x, y, z = as_f64(args)
    check(got, (x * y + z, (x * y + z) * 2), BF16_TOL)


# 32-bit integer binaries with an operand in DST (a broadcast constant) took
# the FPU path, which reads CBs: (a + b) * 3 gave 3.
def test_int32(tmp_path):
    rng = np.random.default_rng(1)
    a, b = (jnp.asarray(rng.integers(-1000, 1000, (64, 256)), jnp.int32) for _ in range(2))
    got, generics = run_d2m(lambda a, b: ((a + b) * 3, jnp.maximum(a + b, a - b) * b[:, :1] - 7), [a, b], tmp_path)
    assert generics >= 1
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    np.testing.assert_array_equal(got[0], (a + b) * 3)
    np.testing.assert_array_equal(got[1], np.maximum(a + b, a - b) * b[:, :1] - 7)


# A generic reading one value twice (t * t) crashed the generic fusion pass.
def test_repeated_operands(tmp_path):
    args = inputs((64, 256))
    got, generics = run_d2m(
        lambda x, y, z: ((lambda t: t * t + x)(x * y + z), jnp.tanh(x) * jnp.tanh(x) * y, (lambda t: (t + t) * z)(x * y)),
        args,
        tmp_path,
    )
    assert generics >= 1
    x, y, z = as_f64(args)
    check(got, ((x * y + z) ** 2 + x, np.tanh(x) ** 2 * y, 2 * x * y * z), BF16_TOL)


# Broadcast operands use tt-metal's unary_bcast_init(icb), which no longer
# starts the hardware (the kernels did not compile).
@pytest.mark.parametrize("dtype", [BF16, F32])
@pytest.mark.parametrize("operand", [(1, 256), (64, 1), (1, 1)])
def test_broadcasts(dtype, operand, tmp_path):
    x, z = inputs((64, 256), dtype, count=2)
    (w,) = inputs(operand, dtype, count=1, seed=2)
    got, generics = run_d2m(lambda x, w, z: x * w + z, [x, w, z], tmp_path)
    assert generics >= 1
    x, w, z = as_f64([x, w, z])
    check(got, [x * w + z], BF16_TOL if dtype == BF16 else F32_TOL)


# D2M reads a broadcast operand through the collapsed grid of tile rows: an
# operand of one tile row, or of the result's tile rows, runs in D2M; others
# came out wrong ([3, 1, 128] against [3, 64, 128]: relative error 1.3) and
# stay on TTNN.
@pytest.mark.parametrize(
    "operand, result, d2m",
    [
        ((2, 4, 1, 128), (2, 4, 8, 128), True),
        ((1, 1, 8, 128), (2, 4, 8, 128), True),
        ((1, 1, 128), (3, 64, 128), True),
        ((2, 1, 8, 128), (2, 4, 8, 128), False),
        ((3, 1, 128), (3, 64, 128), False),
        ((1, 64, 128), (3, 64, 128), False),
    ],
)
def test_broadcast_layouts(operand, result, d2m, tmp_path):
    x, z = inputs(result, count=2)
    (w,) = inputs(operand, count=1, seed=2)
    got, generics = run_d2m(lambda x, w, z: x * w + z, [x, w, z], tmp_path)
    assert (generics >= 1) == d2m
    x, w, z = as_f64([x, w, z])
    check(got, [x * w + z], BF16_TOL)


def weight(w):
    """Marks w as a weight, prepared once (const-eval) rather than per call."""
    return jax.ffi.ffi_call("tt.weight_dtype_override", jax.ShapeDtypeStruct(w.shape, w.dtype))(
        w, **{"ttcore.weight_dtype": "bf16"}
    )


# Const-eval results are cached under a hash of the const-eval function, which
# left out the D2M kernels it calls: two programs preparing the same weights
# with exp and with tanh shared one result (the second got exp's).
def test_const_eval_kernels(tmp_path):
    x = inputs((32, 256), count=1)[0]
    p, q, r = inputs((256, 256), seed=1)
    for i, (jf, nf) in enumerate([(jnp.exp, np.exp), (jnp.tanh, np.tanh)]):
        got, generics = run_d2m(
            lambda x, p, q, r: x @ (jf(weight(p)) * weight(q) + weight(r)), [x, p, q, r], tmp_path / str(i)
        )
        assert generics >= 1
        xd, pd, qd, rd = as_f64([x, p, q, r])
        check(got, [xd @ (nf(pd) * qd + rd)], 3e-2)


# FPU binaries and the kernel profiler header use tt-metal's current API (no
# kernel compiled before).
@pytest.mark.parametrize("shape", [(32, 32), (1024, 1024), (3, 7, 96)])
@pytest.mark.parametrize("trace", [False, True])
def test_shapes(shape, trace, tmp_path):
    args = inputs(shape)
    got, generics = run_d2m(lambda x, y, z: jnp.tanh(x) * y + z, args, tmp_path, trace=trace)
    assert generics >= 1
    x, y, z = as_f64(args)
    check(got, [np.tanh(x) * y + z], BF16_TOL)


# A binary op whose two operands both come from earlier ops of the generic (a
# column and a row broadcast, which read their tiles straight from the CBs)
# left the DST allocator with no loaded input to fold into: an outer sum of
# int32 positions crashed the compiler (Qwen4-35B-A3B's prefill masks). A
# broadcast as operand 0 with a loaded operand 1 folded into operand 1's slot.
def test_operands_from_earlier_ops(tmp_path):
    rng = np.random.default_rng(3)
    a, b, c = (jnp.asarray(rng.integers(-1000, 1000, (64, 256)), jnp.int32) for _ in range(3))
    got, generics = run_d2m(
        lambda a, b, c: (jnp.minimum(jnp.maximum(a[:, :1] + b[:1, :] - c, 0), 700), b[:1, :] - a),
        [a, b, c],
        tmp_path,
    )
    assert generics >= 1
    a, b, c = (np.asarray(t, np.int64) for t in (a, b, c))
    np.testing.assert_array_equal(got[0], np.minimum(np.maximum(a[:, :1] + b[:1, :] - c, 0), 700))
    np.testing.assert_array_equal(got[1], b[:1, :] - a)
    x, y, z = inputs((64, 256))
    got, generics = run_d2m(lambda x, y, z: (x[:, :1] * y[:1, :] + z, y[:1, :] - x * z), [x, y, z], tmp_path / "bf16")
    assert generics >= 1
    x, y, z = as_f64([x, y, z])
    check(got, (x[:, :1] * y[:1, :] + z, y[:1, :] - x * z), BF16_TOL)


# An f32 binary op with a broadcast operand runs on the SFPU with three DST
# slices per tile (the broadcast tile, the other input, the result). D2M sized
# its chunks for two (half of f32's 4 logical tiles): chunks of 2 tiles put the
# result past the DST half, and shards of 4 or more tiles per core came out
# wrong: every 4th row of x * rsqrt(v + eps) for 32 rows (Qwen4-35B-A3B's
# grouped norm with two or more requests), and columns 96.. of (1 + w) * 2.
@pytest.mark.parametrize("rows", [4, 32, 64])
def test_float32_broadcast_chunks(rows, tmp_path):
    rng = np.random.default_rng(rows)
    x = jnp.asarray(rng.uniform(-2, 2, (rows, 4, 2048)), F32).astype(BF16)
    v = jnp.asarray(rng.uniform(0.5, 2, (rows, 4, 1)), F32).astype(BF16)
    w = jnp.asarray(rng.uniform(-2, 2, (2048,)), F32).astype(BF16)
    xd, vd, wd = as_f64([x, v, w])
    f32 = lambda a: a.astype(F32)  # noqa: E731
    cases = {
        "norm": (
            lambda x, v: (f32(x) * jax.lax.rsqrt(f32(v) + 1e-6)).astype(BF16),
            [x, v],
            xd / np.sqrt(vd + 1e-6),
        ),
        "weight": (lambda w: ((1 + f32(w)) * 2).astype(BF16), [w], (1 + wd) * 2),
        "both": (
            lambda x, v, w: (f32(x) * jax.lax.rsqrt(f32(v) + 1e-6) * (1 + f32(w))).astype(BF16),
            [x, v, w],
            xd / np.sqrt(vd + 1e-6) * (1 + wd),
        ),
    }
    for name, (f, args, want) in cases.items():
        got, generics = run_d2m(f, args, tmp_path / name)
        assert generics >= 1, name
        check(got, [want], BF16_TOL)


# D2M's PredicateTypeAlignment cast a binary op's operands to its result type
# when they differed: f32 >= f32 -> bf16 compared at bf16 precision (values
# 0.2% apart came out equal) and si32 != si32 -> bf16 compared token ids and
# positions above 256 inexactly. They now compute in the operands' type.
def test_comparison_operand_types(tmp_path):
    rng = np.random.default_rng(5)
    x = rng.uniform(0.5, 2, (4, 16, 1)).astype(np.float32)
    s = np.full((1, 1, 1), 1.5, np.float32)
    y = (x * s * (1 + rng.choice([-1, 1], (4, 16, 16)) * 2e-3)).astype(np.float32)
    a = rng.integers(100000, 200000, (4, 8)).astype(np.int32)
    b = (a + rng.integers(-2, 3, (4, 8))).astype(np.int32)
    one = np.ones((1, 1), np.int32)
    cases = {
        "ge": (lambda x, s, y: (y >= x * s).astype(BF16), [x, s, y], y >= x * s),
        "gt": (lambda x, s, y: (y > x * s).astype(BF16), [x, s, y], y > x * s),
        "ne": (lambda a, c, b: (a * c != b).astype(BF16), [a, one, b], a != b),
        "gt_int": (lambda a, c, b: (a * c > b).astype(BF16), [a, one, b], a > b),
    }
    for name, (f, args, want) in cases.items():
        got, generics = run_d2m(f, [jnp.asarray(v) for v in args], tmp_path / name)
        assert generics >= 1, name
        np.testing.assert_array_equal(got[0], want.astype(np.float64), err_msg=name)


# PyTorch computes BF16 activations in FP32 (bf16 -> f32 -> sigmoid -> bf16).
# The BF16 <-> FP32 typecasts now fuse with the ops around them: the fused
# kernel computes in a 32-bit DST and spills f32 and bf16 intermediates to
# scratch buffers of their own types.
@pytest.mark.parametrize("rows", [1, 2, 32])
def test_typecast_chains(rows, tmp_path):
    rng = np.random.default_rng(rows)
    x = jnp.asarray(rng.uniform(-4, 4, (rows, 4, 2048)), F32).astype(BF16)
    y = jnp.asarray(rng.uniform(-2, 2, (rows, 4, 2048)), F32).astype(BF16)
    d = jnp.asarray(rng.uniform(-8, 8, (rows, 256)), F32).astype(BF16)
    w = jnp.asarray(rng.uniform(-2, 2, (rows, 4, 1)), F32).astype(BF16)
    xd, yd, dd, wd = as_f64([x, y, d, w])
    f32 = lambda a: a.astype(F32)  # noqa: E731
    sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    cases = {
        "sigmoid_mul": (lambda x, y: jax.nn.sigmoid(f32(x)).astype(BF16) * y, [x, y], sig(xd) * yd),
        "silu_div": (lambda d: jax.nn.silu(f32(d / 4)).astype(BF16), [d], dd / 4 * sig(dd / 4)),
        "gate_inject": (
            lambda x, y, w: x + y * (2 * jax.nn.sigmoid(f32(w / 4)).astype(BF16)),
            [x, y, w],
            xd + yd * 2 * sig(wd / 4),
        ),
    }
    for name, (f, args, want) in cases.items():
        got, generics = run_d2m(f, args, tmp_path / name)
        # TTNN folds silu_div into one divide with a silu activation.
        assert generics >= (name != "silu_div"), name
        check(got, [want], BF16_TOL)


# Decode rows: one tile row of [T, 4, 2048] or [T, 8192] spreads over a
# virtual grid of cores (it took the 8 cores of one grid row). Qwen4's
# hyper-connection kernels, broadcasts along either axis included.
@pytest.mark.parametrize("t", [1, 4])
def test_decode_rows(t, tmp_path):
    rng = np.random.default_rng(t)
    r, up, normed = (jnp.asarray(rng.uniform(-2, 2, (t, 4, 2048)), BF16) for _ in range(3))
    out = jnp.asarray(rng.uniform(-2, 2, (t, 2048)), BF16)
    w = jnp.asarray(rng.uniform(-2, 2, (t, 4)), BF16)
    flat = jnp.asarray(rng.uniform(-2, 2, (t, 8192)), F32)
    scale = jnp.asarray(rng.uniform(-2, 2, (8192,)), BF16)

    def f(r, up, normed, out, w, flat, scale):
        gate = jax.nn.sigmoid(up.astype(F32)).astype(BF16) * normed
        inject = 2 * jax.nn.sigmoid(w.astype(F32) / 4).astype(BF16)
        combined = r + out[:, None, :] * inject[:, :, None]
        scaled = (flat * (1.0 + scale.astype(F32))).astype(BF16)
        return gate, combined, scaled

    got, generics = run_d2m(f, [r, up, normed, out, w, flat, scale], tmp_path)
    assert generics >= 2
    r, up, normed, out, w, flat, scale = as_f64([r, up, normed, out, w, flat, scale])
    sig = lambda x: 1 / (1 + np.exp(-x))
    check(
        got,
        (sig(up) * normed, r + out[:, None, :] * (2 * sig(w / 4))[:, :, None], flat * (1 + scale)),
        BF16_TOL,
    )


# Select chains: where between float values fuses with the compares that
# feed it (PyTorch's FP4 rounding of Qwen4's K/V: one compare and where per
# step of the E2M1 grid, then a sum).
def test_where_chains(tmp_path):
    x = jnp.asarray(np.random.default_rng(5).uniform(-7, 7, (1, 16, 16)), F32)

    def f(x):
        m = jnp.abs(x) * 0.5
        q = sum(jnp.where(m > t, 0.5, 0.0) for t in (0.25, 1.25, 2.5)) + sum(
            jnp.where(m >= t, 0.5, 0.0) for t in (0.75, 1.75, 3.5)
        )
        # A broadcast predicate (it stays on TTNN).
        return q * jnp.sign(x), jnp.where(x > 0, x * 2, x - 1), jnp.where(x[:, :, :1] > 0, 1.0, x * 3)

    got, generics = run_d2m(f, [x], tmp_path)
    assert generics >= 1
    (x,) = as_f64([x])
    m = np.abs(x) * 0.5
    q = sum(np.where(m > t, 0.5, 0.0) for t in (0.25, 1.25, 2.5)) + sum(np.where(m >= t, 0.5, 0.0) for t in (0.75, 1.75, 3.5))
    np.testing.assert_array_equal(got[0], q * np.sign(x))
    check(got[1:], (np.where(x > 0, x * 2, x - 1), np.where(x[:, :, :1] > 0, 1.0, x * 3)), F32_TOL)


# The uniform floats a sampler draws: random bits & 0x7FFFFF | 0x3F800000.
# uint32 circular buffers had a Float16 format: the kernel returned zeros with a
# 32-bit DST and the input bits with a 16-bit one, and Qwen4's sampled decode
# picked invalid tokens.
def test_uint32_bit_patterns(tmp_path):
    # Every 16-bit word in both halves, Float16 and BFloat16 NaNs, infinities
    # and denormals included.
    words = np.arange(2**16, dtype=np.uint32).reshape(32, 2048)
    bits = np.concatenate([(words[:16] << 16) | words[16:], (words[16:] << 16) | words[:16]])

    got, generics = run_d2m(
        lambda b: (b & jnp.uint32(0x7FFFFF)) | jnp.uint32(0x3F800000), [jnp.asarray(bits)], tmp_path
    )
    assert generics >= 1
    np.testing.assert_array_equal(got[0], ((bits & 0x7FFFFF) | 0x3F800000).astype(np.float64))


# D2M runs the TTIR multi-device annotation over the lowered TTNN program; it
# retyped presharded arguments that already had a TTNN layout, and the
# program's function signature no longer matched (every multi-chip program
# with D2M on failed to compile, D2M subgraphs or not).
def test_multi_chip_program(tmp_path):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    devices = jax.devices("tt")
    if len(devices) < 2:
        pytest.skip("needs at least two devices")
    mesh = Mesh(np.array(devices[: 2 * (len(devices) // 2)]), ("x",))
    x, y, z = inputs((64 * mesh.size, 256))

    def f(x, y, z):
        return jax.shard_map(
            lambda x, y, z: jax.lax.psum(x * y + z, "x") * 2 - z, mesh=mesh, in_specs=P("x"), out_specs=P("x")
        )(x, y, z)

    run = jax.jit(
        f,
        compiler_options={
            "enable_create_d2m_subgraphs": "true",
            "export_path": str(tmp_path),
            "export_model_name": "d2m",
            "export_tensors": "false",
        },
    )
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("x")))  # noqa: E731
    got = np.asarray(run(put(x), put(y), put(z)), np.float64)
    xd, yd, zd = as_f64([x, y, z])
    s = (xd * yd + zd).reshape(mesh.size, 64, 256).sum(axis=0)
    want = np.concatenate([s * 2 - zd[i * 64 : (i + 1) * 64] for i in range(mesh.size)])
    check([got], [want], 4 * BF16_TOL)
