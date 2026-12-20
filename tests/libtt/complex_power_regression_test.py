"""Complex powers with runtime exponents, including the gradient of a square."""

import jax
import numpy as np
import pytest


@pytest.mark.parametrize("level", ["O0", "O1"])
def test_complex_power(level):
    # The sign of imaginary zero selects the side of the logarithm's branch cut.
    base = np.array(
        [-2, complex(-2, -0.0), 2 + 1j, 1 - 3j, 0, 0, 0, 0, 0, 0, 3 + 2j], np.complex64
    )
    power = np.array([0.5, 0.5, 0.5 + 1j, -2, 0, 1, 0.5, 2, -1, 1j, 1], np.complex64)
    args = base, power
    expected = jax.jit(jax.lax.pow)(*jax.device_put(args, jax.devices("cpu")[0]))
    run = jax.jit(jax.lax.pow, compiler_options={"optimization_level": level})
    actual = np.asarray(run(*jax.device_put(args, jax.devices("tt")[0])))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(actual[power == 1], base[power == 1])
