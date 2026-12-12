"""Preserve FP32 RMSNorm arithmetic on short rows and promoted FP16 inputs."""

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
    [(np.float32, 4), (np.float32, 8), (np.float32, 31), (np.float16, 4), (np.float16, 64)],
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


@pytest.mark.parametrize("dtype,width", [(jnp.bfloat16, 8), (np.float32, 32)])
def test_rms_norm_still_fuses(dtype, width, tmp_path):
    x = np.arange(4 * width, dtype=np.float32).reshape(4, width).astype(dtype)
    w = np.ones(width, dtype=np.float32)
    run = jax.jit(rms_norm, compiler_options={"export_path": str(tmp_path)})
    run(*jax.device_put((x, w), jax.devices("tt")[0])).block_until_ready()
    (ir,) = [p.read_text() for p in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert '"ttnn.rms_norm"' in ir
