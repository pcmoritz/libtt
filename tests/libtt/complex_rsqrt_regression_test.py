"""Complex rsqrt preserves the branch cut and avoids overflow in the radius."""

import jax
import numpy as np
import pytest


@pytest.mark.parametrize("level", ["O0", "O1"])
def test_complex_rsqrt(level):
    values = np.array(
        [
            1, -4, complex(-4, -0.0), 1j, -1j, 3 + 4j, -3 + 4j, 3 - 4j, -3 - 4j,
            1e-30 - 1e-30j, 1e30 + 1e30j, 3e38 + 2e38j,
            0, complex(-0.0, -0.0), np.inf, -np.inf, complex(2, np.inf),
            complex(np.inf, np.nan), complex(np.nan, np.inf), np.nan,
        ],
        np.complex64,
    )
    expected = np.asarray(jax.jit(jax.lax.rsqrt)(jax.device_put(values, jax.devices("cpu")[0])))
    run = jax.jit(jax.lax.rsqrt, compiler_options={"optimization_level": level})
    actual = np.asarray(run(jax.device_put(values, jax.devices("tt")[0])))
    # Compare components separately so inf+nanj cannot match nan+nanj at zero.
    np.testing.assert_allclose(actual.real, expected.real, rtol=3e-6, atol=0)
    np.testing.assert_allclose(actual.imag, expected.imag, rtol=3e-6, atol=0)
