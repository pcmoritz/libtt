"""Glimmer's attention gate rounds the FP32 sigmoid before the BF16 multiply."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _gate(x):
    return jax.lax.logistic(x.astype(jnp.float32)).astype(jnp.bfloat16)


def _ir(path):
    (program,) = (path / "irs").glob("ttnn_[0-9]*.mlir")
    return program.read_text()


@pytest.mark.parametrize("rows,width", [(1, 1024), (2, 1024), (4, 1024), (32, 2048)])
@pytest.mark.parametrize("gate_first", [True, False])
def test_decode_sigmoid_gate(rows, width, gate_first, tmp_path):
    def apply(g, x):
        return _gate(g) * x if gate_first else x * _gate(g)

    device = jax.devices("tt")[0]
    run = jax.jit(apply, compiler_options={"enable_trace": "true", "export_path": str(tmp_path)})
    # Compile the gate separately so the reference cannot fuse across the rounding point.
    gate = jax.jit(_gate)
    rng = np.random.default_rng(97)
    for replay in range(2):
        shape = (rows, width)
        if rows == 32 and replay == 0:
            # Every BF16 input, including the rounding-sensitive 0x3e69.
            values = np.arange(65536, dtype=np.uint16).reshape(shape).view(jnp.bfloat16)
            other = np.ones(shape, dtype=jnp.bfloat16)
        else:
            values = rng.normal(0, 4, size=shape).astype(jnp.bfloat16)
            other = rng.normal(size=shape).astype(jnp.bfloat16)
            # These products hit BF16 ties that change if the multiply is promoted too.
            values[0, :2] = [-7.6875, -1.875]
            other[0, :2] = [-0.96875, 0.453125]
        g, x = jax.device_put(values, device), jax.device_put(other, device)
        rounded = gate(g)
        expected = rounded * x if gate_first else x * rounded
        np.testing.assert_array_equal(
            np.asarray(run(g, x)).view(np.uint16), np.asarray(expected).view(np.uint16)
        )

    if device.device_kind.lower().startswith("blackhole"):
        ir = _ir(tmp_path)
        assert '"ttnn.sigmoid"' not in ir
        assert '"ttnn.typecast"' not in ir
        assert any('"ttnn.multiply"' in line and "op_type = sigmoid" in line for line in ir.splitlines())


@pytest.mark.parametrize("case", ["shared", "broadcast", "prefill", "partial_tile", "fp32"])
def test_decode_sigmoid_gate_fallback(case, tmp_path):
    def apply(g, x):
        rounded = _gate(g)
        product = rounded * x
        return (product, rounded) if case == "shared" else product

    shape = (64 if case == "prefill" else 1, 1000 if case == "partial_tile" else 1024)
    device = jax.devices("tt")[0]
    g = jax.device_put(np.ones(shape, dtype=np.float32 if case == "fp32" else jnp.bfloat16), device)
    x = jax.device_put(np.ones((1, 1) if case == "broadcast" else shape, dtype=jnp.bfloat16), device)
    run = jax.jit(apply, compiler_options={"export_path": str(tmp_path)})
    jax.block_until_ready(run(g, x))
    assert '"ttnn.sigmoid"' in _ir(tmp_path)
