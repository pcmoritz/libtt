"""pow(x, y) with a runtime exponent, which torch_tpu passes for a Python one
(x ** 2 is pow(x, y) with y a program argument), runs tt-metal's SFPU pow
kernel, 2 ** (y * log2(x)). It gave NaN for pow(x, 2) with x within a few ulps
of 2 ** -63.5, whose square is 2 ** -127, just below the smallest normal
float32, and +inf for pow(NaN, 2): the kernel read a NaN base as 2 ** 128.
Results below the normal range are now 0, as the device flushes them
elsewhere, and a NaN base gives NaN (pow(NaN, 0) = 1, as in numpy)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

DTYPES = pytest.mark.parametrize("dtype", [np.float32, jnp.bfloat16], ids=["f32", "bf16"])


def device_pow(x, y):
    device = jax.devices("tt")[0]
    return np.asarray(jax.jit(lambda a, b: a**b)(jax.device_put(x, device), jax.device_put(y, device)))


def test_square_just_below_the_normal_range_is_zero():
    # Every float32 within 300 ulps of 2 ** -63.5, of either sign: each square
    # is below 2 ** -126.
    x = np.float32(2.0**-63.5) * (1 + np.arange(-300, 301) * 2.0**-23)
    x = np.concatenate([x, -x]).astype(np.float32)
    np.testing.assert_array_equal(device_pow(x, np.float32(2)), np.zeros_like(x))


@DTYPES
@pytest.mark.parametrize("exponent", [2, 3])
def test_integer_powers_across_the_exponent_range(dtype, exponent):
    x = np.exp2(np.arange(-150 * 64, 20 * 64 + 1) / 64.0)
    x = np.concatenate([x, -x]).astype(dtype)
    got = device_pow(x, np.array(exponent, dtype)).astype(np.float64)
    expected = np.power(x.astype(np.float64), exponent).astype(dtype).astype(np.float64)
    assert not np.isnan(got).any()
    # The device flushes results below the normal range to 0.
    expected[np.abs(expected) < jnp.finfo(dtype).tiny] = 0
    rtol = 2e-6 if dtype == np.float32 else 2e-2
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=0)


@DTYPES
def test_nan_base(dtype):
    # Not -0.0: in bfloat16, a -0.0 exponent gives +inf for any base.
    exponents = [np.nan, np.inf, -np.inf, 0.0, 1.0, -1.0, 2.0, -2.0, 0.5, 3.0]
    x = np.array([np.nan, -np.nan] * len(exponents), dtype)
    y = np.repeat(np.array(exponents, dtype), 2)
    got = device_pow(x, y).astype(np.float32)
    expected = np.power(x.astype(np.float32), y.astype(np.float32))
    np.testing.assert_array_equal(got, expected, err_msg=f"pow(NaN, {y.astype(np.float32)})")


def test_infinite_base():
    exponents = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0]
    x = np.array([np.inf, -np.inf] * len(exponents), np.float32)
    y = np.repeat(np.array(exponents, np.float32), 2)
    got = device_pow(x, y)
    expected = np.power(x, y)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(np.signbit(got[expected == 0]), np.signbit(expected[expected == 0]))
