"""Cancel inverse transposes around scalar updates and preserve attention fusion."""

import jax
import jax.numpy as jnp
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


@pytest.mark.parametrize("shape", [(32, 32, 32), (32, 64, 96)])
def test_non_inverse_transposes(shape):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    def update(a, scalar):
        return (a.transpose(1, 2, 0) + scalar).transpose(1, 2, 0)

    np.testing.assert_array_equal(np.asarray(jax.jit(update)(x, np.float32(5))), update(x, 5))


def test_runtime_key_scale_preserves_sdpa(tmp_path):
    def attention(q, k, v, scale):
        k = k.transpose(0, 2, 1, 3) * scale
        scores = q @ k.swapaxes(-1, -2)
        return jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(v.dtype) @ v

    # A batch of two keeps the matmuls rank four. SDPA needs the last-two-axis
    # swap on K to stay separate from the head split across the runtime scale.
    rng = np.random.default_rng(0)
    shapes = [(2, 4, 128, 64), (2, 128, 4, 64), (2, 4, 128, 64)]
    q, k, v = [rng.standard_normal(shape).astype(jnp.bfloat16) for shape in shapes]
    run = jax.jit(attention, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    out = run(q, k, v, np.asarray(0.125, jnp.bfloat16))
    assert np.isfinite(np.asarray(out)).all()
    (ir,) = (tmp_path / "irs").glob("ttnn_runtime_*.mlir")
    assert '"ttnn.scaled_dot_product_attention"' in ir.read_text()
