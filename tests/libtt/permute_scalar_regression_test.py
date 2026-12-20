"""Permutations around a scalar update should compose or cancel."""

import jax
import numpy as np
import pytest


def _check_update(update, shape, tmp_path, expected_permutes):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    run = jax.jit(update, compiler_options={"export_path": str(tmp_path)})
    np.testing.assert_array_equal(np.asarray(run(x, np.float32(5))), update(x, 5))
    (ir,) = (tmp_path / "irs").glob("ttnn_runtime_*.mlir")
    assert ir.read_text().count('"ttnn.permute"') == expected_permutes


@pytest.mark.parametrize("perm", [(1, 0), (2, 0, 1)])
def test_scalar_minus_transposed_view(perm, tmp_path):
    shape = (64, 96) if len(perm) == 2 else (3, 64, 96)
    inverse = tuple(np.argsort(perm))

    def update(a, scalar):
        return (scalar - a.transpose(perm)).transpose(inverse)

    _check_update(update, shape, tmp_path, expected_permutes=0)


@pytest.mark.parametrize("shape", [(32, 32, 32), (32, 64, 96)])
def test_non_inverse_transposes(shape, tmp_path):
    def update(a, scalar):
        return (a.transpose(1, 2, 0) + scalar).transpose(1, 2, 0)

    _check_update(update, shape, tmp_path, expected_permutes=1)
