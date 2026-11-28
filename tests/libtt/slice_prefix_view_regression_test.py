"""Prefixes of a one-tile-row tensor ending inside a tile, reduced while the
tensor is still used: ops fill a tensor's padding in place (reductions,
reshapes), so a slice that were a view of its input would zero the input's
columns past it (jax's shape_poly_test test_constraints_eq_mod_0)."""

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import pytest


@pytest.mark.parametrize(
    "dtype, shape, ends, reduce",
    [
        (jnp.int32, (16,), (4, 8, 12), jnp.sum),
        (jnp.float32, (16,), (4, 8, 12), jnp.sum),
        (jnp.bfloat16, (1, 4120), (100, 4000, 4096), jnp.max),
    ],
)
def test_reduced_prefixes_leave_their_input(dtype, shape, ends, reduce):
    # Reductions in the input's own dtype: a cast first would pad its own result.
    def run(x):
        parts = [reduce(lax.slice(x, (0,) * x.ndim, x.shape[:-1] + (end,))) for end in ends]
        return parts + [reduce(x), x * 2]

    rng = np.random.default_rng(0)
    x = rng.integers(-8, 8, size=shape).astype(dtype)
    if reduce is jnp.max:
        x[..., -1] = 9  # the largest value last: a zeroed tail changes the whole max
    device_x = jax.device_put(x, jax.devices("tt")[0])
    as_f32 = x.astype(np.float32)
    np_reduce = np.max if reduce is jnp.max else np.sum
    expected = [np_reduce(as_f32[..., :end]) for end in ends] + [np_reduce(as_f32)]
    for _ in range(2):  # the second call reads the input the first one left
        *parts, doubled = jax.jit(run)(device_x)
        np.testing.assert_array_equal([np.float32(np.asarray(p)) for p in parts], np.asarray(expected))
        np.testing.assert_array_equal(np.asarray(doubled).astype(np.float32), as_f32 * 2)
