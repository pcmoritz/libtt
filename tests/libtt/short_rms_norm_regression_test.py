"""Check FP32 RMSNorm on single-tile, multi-tile, streamed and sharded rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax


def rms_norm(x, w):
    xf = x.astype(jnp.float32)
    rms = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-5)
    return (xf * rms * w).astype(x.dtype)


@pytest.mark.parametrize("level", ["O0", "O1"])
@pytest.mark.parametrize(
    "dtype,width",
    [
        (np.float32, 4),
        (np.float32, 8),
        (np.float32, 16),
        (np.float32, 17),
        (np.float32, 31),
        (np.float32, 32),
        (np.float32, 33),
        (np.float32, 64),
        (np.float32, 129),
        (np.float32, 512),
        (np.float32, 1024),
        (np.float32, 4096),
        (np.float32, 5120),
        (np.float32, 8193),
        (np.float16, 4),
        (np.float16, 64),
    ],
)
def test_rms_norm_precision(level, dtype, width, tmp_path):
    x = (np.arange(4 * width).reshape(4, width) / 10).astype(dtype)
    w = (np.arange(width) / width + 0.5).astype(dtype)
    options = {"optimization_level": level, "export_path": str(tmp_path)}
    run = jax.jit(rms_norm, compiler_options=options)
    out = run(*jax.device_put((x, w), jax.devices("tt")[0]))
    xf = x.astype(np.float32)
    expected = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-5) * w
    assert out.dtype == dtype
    np.testing.assert_allclose(np.asarray(out), expected.astype(dtype), rtol=1e-5, atol=1e-5)
    (ir,) = [p.read_text() for p in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert '"ttnn.from_device"' not in ir
    if dtype == np.float32:
        assert '"ttnn.rms_norm"' in ir
        assert "xbf16" not in ir  # A fused norm can still narrow the weight.


@pytest.mark.parametrize("shape", [(8193, 19), (8193, 97), (64, 4096), (65, 8193)])
def test_rms_norm_without_weight(shape, tmp_path):
    # Exercise the partial tile mask, scale reuse and an epsilon-dominated row.
    x = np.random.default_rng(0).normal(size=shape).astype(np.float32)
    x[0] = x[0] * 1e-4 - 0.25
    eps = 1.2345e-5

    def norm(v):
        v = v + 0.25  # Padding can be nonzero after an elementwise operation.
        return v * lax.rsqrt(jnp.mean(v * v, axis=-1, keepdims=True) + eps)

    run = jax.jit(norm, compiler_options={"export_path": str(tmp_path)})
    out = run(jax.device_put(x, jax.devices("tt")[0]))
    x = x + 0.25
    expected = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5, atol=1e-5)
    (ir,) = [p.read_text() for p in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert '"ttnn.rms_norm"' in ir
    assert '"ttnn.from_device"' not in ir


def test_bf16_rms_norm_still_fuses(tmp_path):
    x = np.arange(32, dtype=np.float32).reshape(4, 8).astype(jnp.bfloat16)
    w = np.ones(8, dtype=np.float32)
    run = jax.jit(rms_norm, compiler_options={"export_path": str(tmp_path)})
    run(*jax.device_put((x, w), jax.devices("tt")[0])).block_until_ready()
    (ir,) = [p.read_text() for p in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert '"ttnn.rms_norm"' in ir
