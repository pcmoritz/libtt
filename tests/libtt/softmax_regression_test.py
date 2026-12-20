"""An FP32 jax.nn.softmax over the last dim runs as one numerically stable TTNN
softmax, and every FP32 softmax uses the exact exp.

JAX subtracts the row maximum first, as maximum(-inf, max(x)) reduced without
keeping the dim and reshaped back. tt-mlir folds that into
softmax(numericStable=true) instead of running the max reduction and the
subtraction as programs of their own, and asks for the exact exp and FP32 sums
on FP32 inputs at every optimization level. TTNN subtracts the row maximum of an
FP32 input in FP32 and masks the padding of a row that does not fill its last
tile the same way. Logits around a thousand overflow a softmax that does not
subtract the maximum, and lose their low bits where the subtraction runs at the
matrix unit's 19 bits. BF16 softmax (JAX sums its exponentials in FP32) and
rows longer than 1024, for which the decomposition is faster
(wide_softmax_regression_test.py), keep JAX's ops; a softmax over another dim
keeps JAX's subtraction.
"""

import jax
import numpy as np
import pytest


def reference(x, axis):
    x = x.astype(np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


@pytest.mark.parametrize("dtype", [np.float32, "bfloat16"])
@pytest.mark.parametrize("offset", [0.0, 1000.0])
@pytest.mark.parametrize(
    "shape,axis",
    [
        ((1, 128), -1),  # a mixture-of-experts router's probabilities
        ((5, 128), -1),  # up to 16 rows in a tile: the exp skips the bottom faces
        ((16, 70), -1),
        ((33, 70), -1),  # rows that do not fill their last tile
        ((3, 8), -1),  # a padded row in one tile, such as a router's top 8 renormalized
        ((160, 4, 288), -1),  # nine tiles per row leave the next row halfway through the six-tile output buffer
        ((2, 289), -1),  # padded rows streamed through the input buffer in several blocks
        ((2, 1023), -1),
        ((2, 1024), -1),  # the longest fused row
        ((2, 4096), -1),  # unfused
        ((2, 8192), -1),
        ((2, 3, 40), -1),
        ((40, 6), 0),
    ],
)
def test_softmax_is_one_accurate_stable_program(dtype, offset, shape, axis, tmp_path):
    rng = np.random.default_rng(len(shape) * 100 + shape[-1])
    x = (rng.standard_normal(shape) * 4 + offset).astype(np.float32).astype(dtype)
    run = jax.jit(lambda a: jax.nn.softmax(a, axis=axis), compiler_options={"export_path": str(tmp_path)})
    got = np.asarray(run(jax.device_put(x, jax.devices("tt")[0]))).astype(np.float64)
    want = reference(np.asarray(x), axis)
    if dtype == np.float32:
        # Even with an accurate exp, 19-bit normalization loses about 1e-3.
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    else:
        np.testing.assert_allclose(got, want, rtol=6e-2, atol=4e-3)

    if dtype != np.float32 or shape[-1] > 1024:
        return
    irs = [path.read_text() for path in (tmp_path / "irs").glob("ttnn_[0-9]*.mlir")]
    assert irs, "no IR was exported"
    ir = "\n".join(irs)
    assert "math_approx_mode = false" in ir, "the FP32 softmax uses the approximate exp"
    if axis == -1:
        assert "numericStable = true" in ir, "the softmax was not made numerically stable"
        assert '"ttnn.max"' not in ir and '"ttnn.subtract"' not in ir, "the max subtraction was left over"


def test_softmax_of_a_large_constant_row():
    """A max rounded to 19 bits can sit far below a large row: here 2**20 against
    2**20 + 256, so x - max would be 256 and its exp overflow. The softmax of a
    constant row is uniform."""
    x = np.full((2, 128), 2.0**20 + 256, dtype=np.float32)
    got = np.asarray(jax.jit(jax.nn.softmax)(jax.device_put(x, jax.devices("tt")[0])))
    np.testing.assert_allclose(got, np.full_like(x, 1 / 128), rtol=1e-2)


@pytest.mark.parametrize("width", [16, 33])
def test_softmax_ignores_nonfinite_padding(width):
    # Dividing two zero-padded tensors leaves 0/0 in the last tile's unused columns.
    x = np.linspace(-2, 2, 4 * width, dtype=np.float32).reshape(4, width)
    y = np.full_like(x, 2.0)
    device = jax.devices("tt")[0]
    run = jax.jit(lambda a, b: jax.nn.softmax(a / b))
    got = np.asarray(run(jax.device_put(x, device), jax.device_put(y, device)))
    np.testing.assert_allclose(got, reference(x / y, -1), rtol=1e-5, atol=1e-7)
