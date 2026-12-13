"""Indexed max windows and overlapping gradients run directly on device."""

import jax
from jax import lax
import numpy as np
import pytest


def runtime_ir(tmp_path):
    return "\n".join(path.read_text() for path in (tmp_path / "irs").glob("ttnn_runtime_*.mlir"))


def test_max_window_explicit_indices(tmp_path):
    # Adaptive pooling supplies gathered indices. They need not be monotonic
    # or equal to the positions in the input tensor.
    x = np.full((2, 67), -2, dtype=np.float32)
    x[0, 31:34] = 5
    x[1, 31:34] = np.nan
    indices = np.tile(np.arange(67, dtype=np.int32)[::-1], (2, 1))

    def pool(values, ids):
        def combine(lhs, rhs):
            a, i = lhs
            b, j = rhs
            take = (a > b) | ((a == b) & (i < j)) | ((a != a) & ((b == b) | (i < j)))
            return lax.max(a, b), lax.select(take, i, j)

        return lax.reduce_window(
            (values, ids), (np.float32(-np.inf), np.int32(2**31 - 1)),
            combine, (1, 3), (1, 1), "VALID",
        )

    run = jax.jit(pool, compiler_options={"export_path": str(tmp_path)})
    values, ids = run(*jax.device_put((x, indices), jax.devices("tt")[0]))
    windows = np.lib.stride_tricks.sliding_window_view(x, 3, axis=1)
    maximum = windows.max(axis=-1)
    # Reverse the window to choose the smallest supplied index on ties.
    expected_ids = indices[:, 2:] + np.argmax(windows[..., ::-1], axis=-1)
    np.testing.assert_array_equal(values, maximum)
    np.testing.assert_array_equal(ids, expected_ids)
    ir = runtime_ir(tmp_path)
    assert '"ttnn.window_max"' in ir
    assert '"ttnn.slice"' not in ir


@pytest.mark.parametrize("shape", [(2, 3, 35), (2, 3, 4, 5, 7)])
def test_max_window_gradient(shape, tmp_path):
    rank = len(shape) - 2
    x = np.random.default_rng(42).normal(size=shape).astype(np.float32)

    def loss(a):
        y = lax.reduce_window(a, np.float32(-np.inf), lax.max,
                              (1, 1) + (3,) * rank, (1,) * len(shape), "SAME")
        # Give overlapping windows different gradients.
        return (y * lax.stop_gradient(a)).sum()

    grad = jax.grad(loss)
    expected = jax.jit(grad)(jax.device_put(x, jax.devices("cpu")[0]))
    run = jax.jit(grad, compiler_options={"export_path": str(tmp_path)})
    actual = run(jax.device_put(x, jax.devices("tt")[0]))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    ir = runtime_ir(tmp_path)
    assert '"ttnn.window_max"' in ir
    assert '"ttnn.rows_scatter"' in ir
