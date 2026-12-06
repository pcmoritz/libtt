"""jax.nn.dot_product_attention runs without padded size-1 rows, and errors carry their cause.

With one query head per key head, dot_product_attention computes in shapes
like [B, N, T, 1, S]. TTNN pads a size-1 second-to-last dim to a whole tile, so
such a tensor takes 32 times the memory and time of its [B, N, T, S] view; a
training step at S = 512 ran out of device memory. A runtime failure such as
that one reaches Python with its message rather than a bare status code.
"""

import functools
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

B, T, N, H = 2, 128, 4, 64


def attention(q, k, v):
    return jax.nn.dot_product_attention(q, k, v, is_causal=True)


def attention_grads(q, k, v):
    loss = lambda *args: jnp.sum(attention(*args).astype(jnp.float32))
    return jax.grad(loss, argnums=(0, 1, 2))(q, k, v)


def padded_rows(ir):
    """The tensors of the main function whose second-to-last dim is 1 in more than one row of tiles."""
    main = ir[ir.index("func.func public @main") :]
    shapes = []
    for dims in re.findall(r"tensor<((?:[0-9]+x)+)[a-z]", main):
        dims = [int(d) for d in dims.rstrip("x").split("x")]
        if len(dims) >= 3 and dims[-2] == 1 and np.prod(dims[:-2]) > 1:
            shapes.append(dims)
    return shapes


@pytest.mark.parametrize("fn", [attention, attention_grads], ids=["forward", "backward"])
def test_dot_product_attention_has_no_padded_rows(fn, tmp_path):
    rng = np.random.default_rng(0)
    q, k, v = [(rng.standard_normal((B, T, N, H), np.float32) * 0.5).astype(jnp.bfloat16) for _ in range(3)]
    run = jax.jit(fn, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    device = jax.devices("tt")[0]
    actual = run(*(jax.device_put(x, device) for x in (q, k, v)))

    (ir,) = [path.read_text() for path in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert padded_rows(ir) == []

    cpu = jax.devices("cpu")[0]
    want = jax.jit(fn, device=cpu)(*(jax.device_put(x.astype(np.float32), cpu) for x in (q, k, v)))
    for a, w in zip(jax.tree.leaves(actual), jax.tree.leaves(want)):
        a, w = np.asarray(a, np.float32), np.asarray(w, np.float32)
        np.testing.assert_allclose(a, w, atol=0.02 * np.abs(w).max())


def test_out_of_memory_error_has_its_message():
    # Nine FP32 results of 4 GiB each, more than a device's DRAM: the error is
    # RESOURCE_EXHAUSTED, says the program failed while running, and keeps
    # tt-metal's message.
    run = jax.jit(lambda x: [jnp.exp(jnp.broadcast_to(x + i, (16, 8192, 8192))) for i in range(9)])
    x = jax.device_put(np.float32(0.5), jax.devices("tt")[0])
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=r"^RESOURCE_EXHAUSTED: executing the program on the device failed: (?s:.)*Out of Memory",
    ):
        jax.block_until_ready(run(x))


def fill_device_memory(device):
    """Fills the device's DRAM until less than 64 MiB is left, and returns the
    arrays that hold it."""
    x = jax.device_put(np.float32(0.5), device)
    held = []
    # 1 GiB, 64 MiB and 4 MiB of float32 at a time.
    for rows in (32768, 2048, 128):
        fill = jax.jit(functools.partial(jnp.broadcast_to, shape=(rows, 8192)))
        with pytest.raises(Exception, match="^RESOURCE_EXHAUSTED"):
            while True:
                held.append(jax.block_until_ready(fill(x)))
    return held


def test_reading_a_result_back_without_device_memory_raises():
    # Reading a tiled result back untilizes it on the device, which takes
    # device memory of its own. With DRAM full, the read is RESOURCE_EXHAUSTED
    # rather than an exception thrown through the PJRT C API, and the result is
    # intact once memory is freed.
    device = jax.devices("tt")[0]
    a = jax.device_put(np.ones((4096, 4096), np.float32), device)
    result = jax.block_until_ready(jax.jit(lambda a: a @ a)(a))
    held = fill_device_memory(device)
    with pytest.raises(jax.errors.JaxRuntimeError, match=r"^RESOURCE_EXHAUSTED: (?s:.)*Out of Memory"):
        np.asarray(result)
    del held
    # JAX keeps the failed read's error on the array, so a copy is read.
    np.testing.assert_array_equal(np.asarray(result * 1), 4096)


def test_copying_a_result_without_device_memory_raises():
    # On one chip a copy on the device goes through the host, which untilizes
    # the tiled source on the device first (on several chips it is a copy on
    # the device). With DRAM full, either takes device memory the device does
    # not have: the copy is RESOURCE_EXHAUSTED rather than an exception that
    # ends the process, and the source is intact once memory is freed.
    device = jax.devices("tt")[0]
    a = jax.device_put(np.ones((4096, 4096), np.float32), device)
    result = jax.block_until_ready(jax.jit(lambda a: a @ a)(a))
    held = fill_device_memory(device)
    with pytest.raises(jax.errors.JaxRuntimeError, match=r"^RESOURCE_EXHAUSTED: (?s:.)*Out of Memory"):
        jax.device_put(result, device, may_alias=False)
    del held
    np.testing.assert_array_equal(np.asarray(jax.device_put(result, device, may_alias=False)), 4096)
    np.testing.assert_array_equal(np.asarray(result), 4096)
