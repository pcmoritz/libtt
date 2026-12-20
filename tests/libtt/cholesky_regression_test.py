"""Real Cholesky uses only the requested triangle, independently for each matrix."""

import jax
import numpy as np
import pytest


@pytest.mark.parametrize("level", ["O0", "O1"])
@pytest.mark.parametrize("shape", [(1, 1), (2, 3, 5, 5), (32, 32)])
def test_cholesky_lower_triangle(level, shape):
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    a = x @ x.swapaxes(-1, -2) + np.eye(shape[-1], dtype=np.float32)
    expected = np.linalg.cholesky(a.astype(np.float64))
    a = np.where(np.tri(shape[-1], dtype=bool), a, np.nan)
    factor = jax.jit(
        lambda a: jax.lax.linalg.cholesky(a, symmetrize_input=False),
        compiler_options={"optimization_level": level},
    )
    np.testing.assert_allclose(factor(a), expected, rtol=2e-5, atol=2e-6)
