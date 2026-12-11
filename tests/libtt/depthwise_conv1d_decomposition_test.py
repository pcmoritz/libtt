"""Small depthwise 1D convolutions run as shifted windows times the taps.

TTNN runs a 1D convolution as a 2D one, which for a depthwise convolution over
thousands of channels found no L1 configuration ("DRAM Auto slice could not
find valid slice configuration"): Qwen4-35B-A3B's per-layer-embedding short
convolutions, 4096 channels, 4 taps at dilation 3, over 73 positions. A
depthwise convolution with at most 8 taps at stride 1 is now a sum of the
input's shifted windows times the taps, accumulated in f32, so it matches a
float64 reference closely.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax


def conv(x, w, dilation, padding):
    return lax.conv_general_dilated(
        x, w, (1,), [padding], rhs_dilation=(dilation,), feature_group_count=x.shape[1]
    )


@pytest.mark.parametrize("dtype", [np.float32, jnp.bfloat16])
@pytest.mark.parametrize(
    "batch,channels,length,taps,dilation,padding",
    [
        (4, 4096, 73, 4, 3, (0, 0)),  # Qwen4-35B-A3B's PLE short convolution.
        (1, 4096, 4, 4, 1, (0, 0)),  # A decode step's window: one output position.
        (2, 96, 40, 3, 1, (2, 0)),  # Causal padding on the left.
        (1, 64, 17, 8, 2, (1, 3)),  # The most taps taken, padding on both sides.
    ],
)
def test_small_depthwise_conv1d(dtype, batch, channels, length, taps, dilation, padding):
    rng = np.random.default_rng(channels + taps)
    x = rng.standard_normal((batch, channels, length)).astype(dtype)
    w = rng.standard_normal((channels, 1, taps)).astype(dtype)
    tt = jax.devices("tt")[0]
    got = jax.jit(lambda a, b: conv(a, b, dilation, padding))(jax.device_put(x, tt), jax.device_put(w, tt))
    want = jax.jit(lambda a, b: conv(a, b, dilation, padding), device=jax.devices("cpu")[0])(
        x.astype(np.float64) if dtype == np.float32 else x.astype(np.float32),
        w.astype(np.float64) if dtype == np.float32 else w.astype(np.float32),
    )
    got = np.asarray(got, np.float64)
    want = np.asarray(want, np.float64)
    assert got.shape == want.shape
    # f32 accumulation: f32 operands match to f32 rounding; bf16 results round once at the end.
    tol = 1e-5 if dtype == np.float32 else 1e-2
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol * (np.max(np.abs(want)) + 1))
