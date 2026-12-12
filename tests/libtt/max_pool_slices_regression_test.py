"""Max pooling with TorchTPU's finite init and tie-breaking index reducer."""

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import pytest


def check_on_device(fn, *inputs):
    run = jax.jit(fn)

    def evaluate(device):
        return run(*jax.device_put(inputs, jax.devices(device)[0]))

    actual = evaluate("tt")
    expected = evaluate("cpu")
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16, np.int32, np.int16, np.uint8])
@pytest.mark.parametrize("spatial", [(8,), (7, 8), (4, 5, 6)])
def test_padded_max_pool(dtype, spatial):
    shape = (1, 2, *spatial)
    rank = len(spatial)
    # Negative inputs expose zero padding. Non-round values expose bf16 rounding.
    rng = np.random.default_rng(42)
    if jnp.issubdtype(dtype, jnp.floating):
        x = rng.uniform(-1000, -1, shape).astype(dtype)
        start = np.array(jnp.finfo(dtype).min, dtype)
    else:
        info = np.iinfo(dtype)
        x = rng.integers(info.min, 0 if info.min else info.max, shape, dtype=dtype)
        start = dtype(info.min)

    def pool(x):
        return lax.reduce_window(
            x, start, lax.max, (1, 1) + (3,) * rank, (1, 1) + (2,) * rank,
            ((0, 0), (0, 0)) + ((1, 1),) * (rank - 1) + ((1, 2),),
        )

    check_on_device(pool, x)


@pytest.mark.parametrize("dtype", [np.float32, jnp.bfloat16])
@pytest.mark.parametrize("finite", [False, True])
def test_max_pool_infinite_inputs(dtype, finite):
    x = np.array([[[-np.inf, -np.inf, -3.1255, -4, -8]]], dtype)
    start = np.array(jnp.finfo(dtype).min if finite else -np.inf, dtype)

    def pool(x):
        return lax.reduce_window(
            x, start, lax.max, (1, 1, 3), (1, 1, 2), ((0, 0), (0, 0), (1, 1))
        )

    check_on_device(pool, x)


def max_with_index(a, b):
    (x, i), (y, j) = a, b
    take_x = (x > y) | ((x == y) & (i < j))
    take_x |= jnp.isnan(x) & (~jnp.isnan(y) | (i < j))
    return jnp.maximum(x, y), jnp.where(take_x, i, j)


@pytest.mark.parametrize("kind", ["window", "adaptive"])
def test_max_pool_with_indices(kind):
    # The first maximum in memory need not have the smallest index.
    x = np.array([[4, 2, 4, 1, 4], [np.nan, 8, np.nan, 3, 2], [-5] * 5], np.float32)
    indices = np.arange(x.size, dtype=np.int32)[::-1].reshape(x.shape).copy()
    init = (np.float32(-4), np.int32(99))

    def pool(x, indices):
        if kind == "adaptive":
            return lax.reduce((x, indices), init, max_with_index, (1,))
        return lax.reduce_window(
            (x, indices), init, max_with_index, (1, 3), (1, 2),
            ((0, 0), (2, 2)), window_dilation=(1, 2),
        )

    check_on_device(pool, x, indices)


@pytest.mark.parametrize("spatial", [(8,), (6, 8), (4, 6, 6)])
@pytest.mark.parametrize("dtype", [np.float32, np.float16, jnp.bfloat16])
def test_max_pool_gradient(spatial, dtype):
    rank = len(spatial)
    x = np.random.default_rng(11).integers(-9, 0, (1, 2, *spatial)).astype(dtype)
    # A real -inf must win a tie against padding. Repeated maxima exercise
    # row-major tie breaking, and overlapping windows must accumulate updates.
    x[0, 0] = -np.inf
    x[0, 1].flat[:3] = [-1, -1, -2]

    def loss(x):
        pooled = lax.reduce_window(
            x, np.array(-np.inf, dtype), lax.max, (1, 1) + (3,) * rank,
            (1, 1) + (2,) * rank, ((0, 0), (0, 0)) + ((1, 2),) * rank,
        )
        return pooled.sum()

    # Only real inputs participate. JAX CPU materializes padding and can
    # discard a gradient on an all -inf window, unlike PyTorch max pooling.
    expected = np.zeros_like(x)
    for channel in range(x.shape[1]):
        for pos in np.ndindex(*(n // 2 + 1 for n in spatial)):
            window = tuple(slice(max(0, 2 * i - 1), 2 * i + 2) for i in pos)
            view = (0, channel, *window)
            expected[view].flat[np.argmax(x[view])] += 1

    actual = jax.jit(jax.grad(loss))(jax.device_put(x, jax.devices("tt")[0]))
    np.testing.assert_array_equal(np.asarray(actual), expected)
