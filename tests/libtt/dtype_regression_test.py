"""Conversions must preserve explicit truncation and floating-point special values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("part", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(), (33, 5)])
def test_uint32_bitcast_parts(part, shape):
    patterns = np.array([0x89ABCDEF, 0, 0xFFFFFFFF, 0x80000001], np.uint32)
    words = np.resize(patterns, shape)
    parts = words.ravel().view(part).reshape(*shape, 4 // np.dtype(part).itemsize)
    split = jax.jit(lambda x: jax.lax.bitcast_convert_type(x, part))
    join = jax.jit(lambda x: jax.lax.bitcast_convert_type(x, np.uint32))
    np.testing.assert_array_equal(split(words), parts)
    np.testing.assert_array_equal(join(parts), words)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("integer", [np.int32, np.uint32])
def test_float_integer_roundtrip(dtype, integer):
    values = np.array([0.1, 0.9, 1.1, 1.9, 2.5, 47.75], dtype=dtype)
    if integer == np.int32:
        values = np.concatenate((values, -values))
    device_values = jax.device_put(values, jax.devices("tt")[0])
    actual = jax.jit(lambda x: x.astype(integer).astype(dtype))(device_values)
    np.testing.assert_array_equal(
        np.asarray(actual), values.astype(integer).astype(dtype)
    )


@pytest.mark.parametrize("shape", [(0,), (0, 4), (8,), (2, 4), (33, 33)])
def test_bfloat16_layout_roundtrip(shape):
    values = np.array(
        [0.0, -0.0, 1.0, -2.0, np.nan, np.inf, -np.inf, 3.0], dtype=jnp.bfloat16
    )
    values = np.resize(values, shape)
    device_values = jax.device_put(values, jax.devices("tt")[0])
    actual = jax.jit(lambda x: x)(device_values)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint16), values.view(np.uint16)
    )


@pytest.mark.parametrize("source", [np.int32, np.uint32])
def test_integer_narrowing_to_uint16_wraps(source):
    values = np.array(
        [0, 1, -1, -2, -32768, -65535, -65536, -65537, 65535, 65536, 70000,
         2**31 - 1, -(2**31)],
        dtype=np.int64,
    ).astype(source)
    device_values = jax.device_put(values, jax.devices("tt")[0])
    actual = jax.jit(lambda x: x.astype(np.uint16))(device_values)
    np.testing.assert_array_equal(np.asarray(actual), values.astype(np.uint16))


# A bool computed by an earlier program converts like one from the host.
@pytest.mark.parametrize("dtype", [np.float16, np.float32, jnp.bfloat16])
def test_device_bool_conversion(dtype):
    values = np.array([0.0, -1.0, 0.5, 0.0, 2.0], dtype=np.float32)
    predicate = jax.jit(lambda x: x != 0)(jax.device_put(values, jax.devices("tt")[0]))
    actual = jax.jit(lambda p: p.astype(dtype))(predicate)
    np.testing.assert_array_equal(np.asarray(actual), (values != 0).astype(dtype))
