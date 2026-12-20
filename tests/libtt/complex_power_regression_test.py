"""Complex powers, including the runtime exponent used in the gradient of a square."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize("level", ["O0", "O1"])
def test_complex_power(level):
    # The sign of imaginary zero selects the side of the logarithm's branch cut.
    base = np.array(
        [-2, complex(-2, -0.0), 2 + 1j, 1 - 3j, 0, 0, 0, 0, 0, 0, 3 + 2j], np.complex64
    )
    power = np.array([0.5, 0.5, 0.5 + 1j, -2, 0, 1, 0.5, 2, -1, 1j, 1], np.complex64)
    args = base, power
    expected = jax.jit(jax.lax.pow)(*jax.device_put(args, jax.devices("cpu")[0]))
    run = jax.jit(jax.lax.pow, compiler_options={"optimization_level": level})
    actual = np.asarray(run(*jax.device_put(args, jax.devices("tt")[0])))
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(actual[power == 1], base[power == 1])


@pytest.mark.parametrize("level", ["O0", "O1"])
def test_complex_power_special_values(level):
    # Check the components separately so an infinite real part can't hide a NaN.
    base = np.array([np.inf, np.inf, np.inf, np.inf, 1e20, 0, 1, np.nan], np.complex64)
    power = np.array([2, 0.5, -2, -0.5, 2, 1 + 2j, np.nan, 0], np.complex64)
    run = jax.jit(jax.lax.pow, compiler_options={"optimization_level": level})
    actual = np.asarray(run(*jax.device_put((base, power), jax.devices("tt")[0])))
    np.testing.assert_array_equal(actual.real, [np.inf, np.inf, 0, 0, np.inf, 0, 1, 1])
    np.testing.assert_array_equal(actual.imag, 0)


@pytest.mark.parametrize("constant", [False, True])
def test_complex_power_real_exponent(tmp_path, constant):
    def power(z, w):
        exponent = jnp.full_like(z, 0.5) if constant else w.astype(z.dtype)
        return jax.lax.pow(z, exponent)

    base = np.array([np.inf, 0, -4, 3 + 4j], np.complex64)
    exponent = np.array([0.5, -1, 0.5, 1], np.float32)
    run = jax.jit(power, compiler_options={"optimization_level": "O1", "export_path": str(tmp_path)})
    actual = np.asarray(run(*jax.device_put((base, exponent), jax.devices("tt")[0])))
    expected = [np.inf, 0, 2j, 2 + 1j] if constant else [np.inf, complex(np.nan, np.nan), 2j, 3 + 4j]
    np.testing.assert_allclose(actual.real, np.real(expected), atol=2e-6)
    np.testing.assert_allclose(actual.imag, np.imag(expected), atol=2e-6)

    # Log and exp can also be fused into the input activations of a multiply.
    (ir,) = [path.read_text() for path in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    for op in ("log", "exp"):
        assert f'"ttnn.{op}"' not in ir and f"op_type = {op}>" not in ir, ir


def test_complex_power_accuracy():
    # Large |log(z)| amplifies rounding error in exp(w * log(z)).
    rng = np.random.default_rng(77)
    radius = 10.0 ** rng.uniform(-6, 6, 4096)
    angle = rng.uniform(-np.pi, np.pi, radius.shape)
    base = (radius * np.exp(1j * angle)).astype(np.complex64)
    power = rng.uniform(-6, 6, radius.shape).astype(np.complex64)
    expected = base.astype(np.complex128) ** power.astype(np.complex128)
    actual = jax.jit(jax.lax.pow)(*jax.device_put((base, power), jax.devices("tt")[0]))
    np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=0)
