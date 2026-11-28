"""Check the residual add and RMSNorm of a decode step, compiled together by D2M."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax


@pytest.mark.parametrize("trace", [False, True])
@pytest.mark.parametrize(
    "rows,width,weight_dtype",
    [
        # Qwen3.8-27B and Qwen3.5-9B hidden sizes, with the model's FP32 weight.
        (1, 5120, jnp.float32),
        (1, 4096, jnp.float32),
        # Several rows, around the SFPU iteration boundaries (four rows of a
        # face per two iterations, eight iterations per face), rows in the
        # lower faces of the tile, and all rows.
        (2, 5120, jnp.float32),
        (3, 5120, jnp.float32),
        (4, 5120, jnp.float32),
        (5, 5120, jnp.float32),
        (15, 5120, jnp.float32),
        (16, 5120, jnp.float32),
        (17, 5120, jnp.float32),
        (32, 5120, jnp.float32),
        # 65 tiles over 32 cores: one core has three tiles, the rest two.
        (2, 2080, jnp.float32),
        (17, 2080, jnp.float32),
        # One core, fewer cores than a row of the grid, fewer tiles than the
        # 32 cores, and a width that is not their multiple.
        (1, 32, jnp.float32),
        (1, 160, jnp.float32),
        (1, 512, jnp.float32),
        (1, 1120, jnp.float32),
        (1, 5120, jnp.bfloat16),
    ],
)
def test_rms_norm_residual(trace, rows, width, weight_dtype, tmp_path):
    eps = 1e-6

    def layer(x, r, w):
        # The residual stream pattern of a decoder layer, with the arithmetic
        # of sglang-jax's RMSNorm: statistics in FP32, the output in BF16.
        h = x + r
        hf = h.astype(jnp.float32)
        var = jnp.mean(hf * hf, axis=-1, keepdims=True)
        n = (hf * (lax.rsqrt(var + eps) * w.reshape(1, -1))).astype(jnp.bfloat16)
        return n, h

    run = jax.jit(
        layer,
        compiler_options={
            "optimization_level": "O1",
            "enable_trace": str(trace).lower(),
            "export_path": str(tmp_path),
        },
    )
    device = jax.devices("tt")[0]
    rng = np.random.default_rng(3)
    for _ in range(3):
        x = (rng.normal(0, 1, (rows, width))).astype(jnp.bfloat16)
        r = (rng.normal(0, 1, (rows, width))).astype(jnp.bfloat16)
        w = (rng.uniform(0.5, 1.5, (width,))).astype(weight_dtype)
        actual_norm, actual_sum = run(*(jax.device_put(v, device) for v in (x, r, w)))

        expected_sum = (x.astype(np.float32) + r.astype(np.float32)).astype(jnp.bfloat16)
        hf = expected_sum.astype(np.float32)
        var = np.mean(hf * hf, axis=-1, keepdims=True)
        expected_norm = hf / np.sqrt(var + eps) * w.astype(np.float32)
        # The program adds in FP32 and rounds to nearest even, as NumPy does.
        _assert_same_bits(actual_sum, expected_sum)
        np.testing.assert_allclose(
            np.asarray(actual_norm).astype(np.float32), expected_norm, atol=1e-2, rtol=1e-2
        )

    # A numerical pass alone could also come from the separate add and norm.
    assert _fused([path.read_text() for path in (tmp_path / "irs").glob("ttnn*.mlir")]), (
        "the add and the norm were not fused"
    )


def _fused(irs, add=True):
    """D2M compiled the norm (and, with `add`, the residual add) into one
    program: a ttnn.generic and no TTNN norm (or add) left."""
    return any(
        '"ttnn.generic"' in ir and '"ttnn.rms_norm"' not in ir and not (add and '"ttnn.add"' in ir) for ir in irs
    )


def _assert_same_bits(actual, expected):
    np.testing.assert_array_equal(np.asarray(actual).view(np.uint16), np.asarray(expected).view(np.uint16))


def _reference(x, r, w, eps=1e-6):
    expected_sum = (x.astype(np.float32) + r.astype(np.float32)).astype(jnp.bfloat16)
    hf = expected_sum.astype(np.float32)
    var = np.mean(hf * hf, axis=-1, keepdims=True)
    return hf / np.sqrt(var + eps) * w.astype(np.float32), expected_sum


def test_rms_norm_residual_with_an_earlier_consumer_of_the_sum(tmp_path):
    """Another use of the sum that precedes the norm must still see the fused
    op's sum: the fused op takes the add's place, where the weight is
    already defined."""
    eps = 1e-6

    def layer(x, r, w):
        h = x + r
        other = jax.nn.relu(h)
        hf = h.astype(jnp.float32)
        var = jnp.mean(hf * hf, axis=-1, keepdims=True)
        n = (hf * (lax.rsqrt(var + eps) * w.reshape(1, -1))).astype(jnp.bfloat16)
        return other, n, h

    run = jax.jit(layer, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    device = jax.devices("tt")[0]
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, (1, 5120)).astype(jnp.bfloat16)
    r = rng.normal(0, 1, (1, 5120)).astype(jnp.bfloat16)
    w = rng.uniform(0.5, 1.5, (5120,)).astype(jnp.float32)
    other, n, h = run(*(jax.device_put(v, device) for v in (x, r, w)))
    expected_norm, expected_sum = _reference(x, r, w)
    _assert_same_bits(h, expected_sum)
    np.testing.assert_allclose(
        np.asarray(other).astype(np.float32), np.maximum(expected_sum.astype(np.float32), 0), rtol=2**-7, atol=0
    )
    np.testing.assert_allclose(np.asarray(n).astype(np.float32), expected_norm, atol=1e-2, rtol=1e-2)
    irs = [path.read_text() for path in (tmp_path / "irs").glob("ttnn*.mlir")]
    assert irs and _fused(irs), "the add and the norm were not fused"


def test_rms_norm_residual_leaves_wide_rows_unfused(tmp_path):
    """Beyond the width whose per-core buffers fit L1, the add and the norm
    stay separate. Compiled only: the separate programs do not fit L1 at this
    width either, so the point is that the fusion declines."""
    eps = 1e-6
    width = 98304

    def layer(x, r, w):
        h = x + r
        hf = h.astype(jnp.float32)
        var = jnp.mean(hf * hf, axis=-1, keepdims=True)
        return (hf * (lax.rsqrt(var + eps) * w.reshape(1, -1))).astype(jnp.bfloat16), h

    run = jax.jit(layer, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    row = jax.ShapeDtypeStruct((1, width), jnp.bfloat16)
    run.lower(row, row, jax.ShapeDtypeStruct((width,), jnp.float32)).compile()
    irs = [path.read_text() for path in (tmp_path / "irs").glob("ttnn*.mlir")]
    assert irs, "no IR was exported"
    assert any("ttnn.rms_norm" in ir for ir in irs), "no norm in the IR"
    assert not _fused(irs, add=False), "a row too wide for L1 was fused"


def test_rms_norm_residual_with_the_weight_cast_after_the_add(tmp_path):
    """The model's norm casts a BF16 weight to FP32 after the add; the fused
    op then takes the norm's place, where the cast is already defined."""
    eps = 1e-6

    def layer(x, r, w):
        h = x + r
        hf = h.astype(jnp.float32)
        var = jnp.mean(hf * hf, axis=-1, keepdims=True)
        hf = hf * lax.rsqrt(var + eps)
        hf = hf * jnp.asarray(w, jnp.float32)
        return hf.astype(jnp.bfloat16), h

    run = jax.jit(layer, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    device = jax.devices("tt")[0]
    rng = np.random.default_rng(6)
    x = rng.normal(0, 1, (1, 5120)).astype(jnp.bfloat16)
    r = rng.normal(0, 1, (1, 5120)).astype(jnp.bfloat16)
    w = rng.uniform(0.5, 1.5, (5120,)).astype(jnp.bfloat16)
    n, h = run(*(jax.device_put(v, device) for v in (x, r, w)))
    expected_norm, expected_sum = _reference(x, r, w)
    _assert_same_bits(h, expected_sum)
    np.testing.assert_allclose(np.asarray(n).astype(np.float32), expected_norm, atol=1e-2, rtol=1e-2)
    irs = [path.read_text() for path in (tmp_path / "irs").glob("ttnn*.mlir")]
    assert irs and _fused(irs), "the add and the norm were not fused"


@pytest.mark.parametrize("rows", [1, 4])
def test_rms_norm_residual_of_an_fp32_residual_add(rows, tmp_path):
    """PyTorch models (SGLang's fused add + RMSNorm) add the residual in FP32,
    keep it narrowed to BF16 and normalize the FP32 sum. The fused op's sum,
    rounded to nearest even, is that narrowed residual bit for bit, even with
    operands far apart in magnitude."""
    eps = 1e-6
    width = 4096

    def layer(x, r, w):
        s = x.astype(jnp.float32) + r.astype(jnp.float32)
        var = jnp.sum(jnp.power(s, 2), axis=-1, keepdims=True) / width
        n = s * lax.rsqrt(var + eps) * w.astype(jnp.float32)
        return n.astype(jnp.bfloat16), s.astype(jnp.bfloat16)

    run = jax.jit(layer, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    device = jax.devices("tt")[0]
    rng = np.random.default_rng(7)
    x = (rng.normal(0, 1, (rows, width)) * 2.0 ** rng.integers(-12, 12, (rows, width))).astype(jnp.bfloat16)
    r = rng.normal(0, 3, (rows, width)).astype(jnp.bfloat16)
    w = rng.uniform(0.5, 1.5, (width,)).astype(jnp.bfloat16)
    n, h = run(*(jax.device_put(v, device) for v in (x, r, w)))
    expected_norm, expected_sum = _reference(x, r, w)
    _assert_same_bits(h, expected_sum)
    np.testing.assert_allclose(np.asarray(n).astype(np.float32), expected_norm, atol=2e-2, rtol=1e-2)
    irs = [path.read_text() for path in (tmp_path / "irs").glob("ttnn*.mlir")]
    assert irs and _fused(irs), "the add and the norm were not fused"


@pytest.mark.parametrize("rows", [1, 4])
def test_rms_norm_residual_with_a_zero_centered_weight(rows, tmp_path):
    """Zero-centered norm weights (Qwen3.5, Gemma) scale by 1 + weight, which
    PyTorch models compute in FP32 on every call. The fused op adds the offset
    to the BF16 weight itself, bit for bit like the separate FP32 add."""
    eps = 1e-6
    width = 5120

    # SGLang's GemmaRMSNorm.forward_native with a residual.
    def layer(x, r, w, offset):
        s = x + r
        h = s.astype(jnp.float32)
        var = jnp.mean(h * h, axis=-1, keepdims=True)
        n = h * lax.rsqrt(var + eps) * (w.astype(jnp.float32) + offset)
        return n.astype(jnp.bfloat16), s

    folded_path = tmp_path / "folded"
    folded = jax.jit(
        lambda x, r, w: layer(x, r, w, 1.0),
        compiler_options={"optimization_level": "O1", "export_path": str(folded_path)},
    )
    # An offset the program takes as an input stays a separate add.
    separate = jax.jit(layer, compiler_options={"optimization_level": "O1"})
    device = jax.devices("tt")[0]
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, (rows, width)).astype(jnp.bfloat16)
    r = rng.normal(0, 3, (rows, width)).astype(jnp.bfloat16)
    w = rng.normal(0, 0.1, (width,)).astype(jnp.bfloat16)
    args = [jax.device_put(v, device) for v in (x, r, w)]
    n, h = folded(*args)
    n_separate, h_separate = separate(*args, jax.device_put(np.ones(1, np.float32), device))
    _assert_same_bits(n, np.asarray(n_separate))
    _assert_same_bits(h, np.asarray(h_separate))
    expected_norm, _ = _reference(x, r, (w.astype(np.float32) + 1).astype(np.float32))
    np.testing.assert_allclose(np.asarray(n).astype(np.float32), expected_norm, atol=2e-2, rtol=1e-2)
    irs = [path.read_text() for path in (folded_path / "irs").glob("ttnn*.mlir")]
    # (The weight's offset, here an argument's, is a TTNN add; a parameter's
    # runs in const-eval.)
    assert irs and _fused(irs, add=False), "the add and the norm were not fused"
