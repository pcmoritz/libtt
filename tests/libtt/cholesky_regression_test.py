"""Real Cholesky uses only the requested triangle, independently for each matrix."""

import jax
import numpy as np
import pytest


def _factor(a, level):
    factor = jax.jit(
        lambda a: jax.lax.linalg.cholesky(a, symmetrize_input=False),
        compiler_options={"optimization_level": level},
    )
    poisoned = np.where(np.tri(a.shape[-1], dtype=bool), a, np.nan)
    return np.asarray(factor(poisoned), dtype=np.float64)


@pytest.mark.parametrize("level", ["O0", "O1"])
@pytest.mark.parametrize("shape", [(1, 1), (2, 3, 5, 5), (32, 32)])
def test_cholesky_lower_triangle(level, shape):
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    a = x @ x.swapaxes(-1, -2) + np.eye(shape[-1], dtype=np.float32)
    expected = np.linalg.cholesky(a.astype(np.float64))
    np.testing.assert_allclose(_factor(a, level), expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("level", ["O0", "O1"])
def test_cholesky_large(level):
    x = np.random.default_rng(0).standard_normal((200, 200)).astype(np.float32)
    a = x @ x.T + np.eye(200, dtype=np.float32)
    lower = _factor(a, level)
    # Check backward error in float64 after the 200 successive FP32 updates.
    assert np.all(np.diag(lower) > 0)
    np.testing.assert_array_equal(lower, np.tril(lower))
    assert np.linalg.norm(lower @ lower.T - a) / np.linalg.norm(a) < 1e-6
