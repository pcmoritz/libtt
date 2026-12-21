"""A promoted sigmoid rounds to BF16 before its consuming binary operation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _gate(x):
    return jax.lax.logistic(x.astype(jnp.float32)).astype(jnp.bfloat16)


def _ir(path):
    (program,) = (path / "irs").glob("ttnn_[0-9]*.mlir")
    return program.read_text()


@pytest.mark.parametrize("shape", [(1, 1024), (2, 1024), (4, 1024), (64, 1024), (1, 6, 1000)])
@pytest.mark.parametrize("gate_first", [True, False])
def test_promoted_sigmoid_gate(shape, gate_first, tmp_path):
    def apply(g, x):
        return _gate(g) * x if gate_first else x * _gate(g)

    device = jax.devices("tt")[0]
    run = jax.jit(apply, compiler_options={"enable_trace": "true", "export_path": str(tmp_path)})
    # Compile separately so the reference cannot fuse across the rounding point.
    gate = jax.jit(_gate)
    rng = np.random.default_rng(97)
    for replay in range(2):
        if np.prod(shape) == 65536 and replay == 0:
            # Every BF16 input, including the rounding-sensitive 0x3e69.
            values = np.arange(65536, dtype=np.uint16).reshape(shape).view(jnp.bfloat16)
            other = np.ones(shape, dtype=jnp.bfloat16)
        else:
            values = rng.normal(0, 4, size=shape).astype(jnp.bfloat16)
            other = rng.normal(size=shape).astype(jnp.bfloat16)
            # These products hit BF16 ties that change if the multiply is promoted too.
            values.flat[:2] = [-7.6875, -1.875]
            other.flat[:2] = [-0.96875, 0.453125]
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


@pytest.mark.parametrize("case", ["shared", "fp32", "broadcast"])
def test_promoted_sigmoid_add(case, tmp_path):
    def tail(gate, x):
        summed = jnp.tanh(x + gate)
        return (summed, gate) if case == "shared" else (summed,)

    device = jax.devices("tt")[0]
    rng = np.random.default_rng(84)
    dtype = np.float32 if case == "fp32" else jnp.bfloat16
    g = jax.device_put(rng.normal(size=(1, 1024)).astype(dtype), device)
    x = jax.device_put(rng.normal(size=(4, 1024)).astype(jnp.bfloat16), device)
    run = jax.jit(lambda g, x: tail(_gate(g), x), compiler_options={"export_path": str(tmp_path)})
    expected = jax.jit(tail)(jax.jit(_gate)(g), x)
    for a, b in zip(run(g, x), expected, strict=True):
        np.testing.assert_array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))

    ir = _ir(tmp_path)
    if case == "broadcast" and device.device_kind.lower().startswith("blackhole"):
        assert any('"ttnn.add"' in line and "op_type = sigmoid" in line for line in ir.splitlines())
    else:
        assert '"ttnn.sigmoid"' in ir
