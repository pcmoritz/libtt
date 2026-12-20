"""Scalar updates on a transposed view need no physical permutations."""

import jax
import numpy as np
import pytest


@pytest.mark.parametrize("perm", [(1, 0), (2, 0, 1)])
def test_scalar_minus_transposed_view(perm, tmp_path):
    shape = (64, 96) if len(perm) == 2 else (3, 64, 96)
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    inverse = tuple(np.argsort(perm))

    def update(a, scalar):
        return (scalar - a.transpose(perm)).transpose(inverse)

    run = jax.jit(update, compiler_options={"export_path": str(tmp_path)})
    np.testing.assert_array_equal(np.asarray(run(x, np.float32(5))), 5 - x)
    (ir,) = (tmp_path / "irs").glob("ttnn_runtime_*.mlir")
    assert '"ttnn.permute"' not in ir.read_text()


def test_non_inverse_transposes():
    x = np.arange(32**3, dtype=np.float32).reshape((32, 32, 32))

    def update(a, scalar):
        return (a.transpose(1, 2, 0) + scalar).transpose(1, 2, 0)

    np.testing.assert_array_equal(np.asarray(jax.jit(update)(x, np.float32(5))), update(x, 5))
