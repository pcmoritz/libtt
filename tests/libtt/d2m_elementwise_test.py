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
