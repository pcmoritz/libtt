"""Tuple keys break ties left to right. Only the final permutation moves payloads."""

import jax
from jax import lax
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import hlo
from jax.extend.core import Primitive
from jax.interpreters import mlir
import numpy as np
import pytest


@pytest.mark.parametrize("dtype", [np.int32, np.uint32])
def test_mixed_keys(dtype):
    # Signed zeros tie, NaNs of either sign tie after +inf, and the second
    # column includes neighbours indistinguishable after conversion to FP32.
    x = np.array([0., np.nan, -np.inf, -0., -np.nan, np.inf, 0., 0., np.nan], np.float32)
    # The high bit puts this key before 8 for signed keys and after it for unsigned.
    high = -3 if dtype == np.int32 else 2**32 - 3
    y = np.array([2**30 + 1, 8, 0, 2**30, high, 1, 2**30, 2**30, 8], dtype)
    z = np.array([1, 0, 0, 1, 1, 1, 0, 0, 1], bool)
    ids = np.arange(x.size, dtype=np.int32)
    result = jax.jit(lambda *args: lax.sort(args, num_keys=3))(
        *(jax.device_put(v, jax.devices("tt")[0]) for v in (x, y, z, ids))
    )
    order = np.lexsort((z, y, x))
    for got, values in zip(result, (x, y, z, ids)):
        np.testing.assert_array_equal(got, values[order])


# lax.sort only emits ascending comparators. Exercise a descending primary
# key with both the AND and OR operands commuted in the StableHLO region.
_sort = Primitive("test_tuple_sort")
_sort.multiple_results = True
_sort.def_abstract_eval(lambda x, y, **_: (x, y))


def _lower(ctx, x, y, *, by_sum):
    op = hlo.SortOp([x.type, y.type], [x, y], dimension=mlir.i64_attr(0))
    tx, ty = (ir.RankedTensorType.get([], v.type.element_type) for v in (x, y))
    block = op.comparator.blocks.append(tx, tx, ty, ty)

    def compare(a, b, direction, kind=None):
        return hlo.CompareOp(a, b, hlo.ComparisonDirectionAttr.get(direction), compare_type=kind).result

    with ir.InsertionPoint(block):
        a, b, c, d = block.arguments
        if by_sum:
            pred = compare(hlo.add(a, c), hlo.add(b, d), "LT")
        else:
            kind = None
            if ctx.avals_in[0].dtype == np.float32:
                # JAX canonicalizes both signed zeros and both signs of NaN.
                zero = mlir.ir_constant(np.float32(0))
                nan = mlir.ir_constant(np.float32(np.nan))

                def canonical(v):
                    return hlo.select(compare(v, v, "NE"), nan, hlo.select(compare(v, zero, "EQ"), zero, v))

                a, b = canonical(a), canonical(b)
                kind = hlo.ComparisonTypeAttr.get("TOTALORDER")
            tie = hlo.and_(compare(c, d, "LT"), compare(a, b, "EQ", kind))
            pred = hlo.or_(tie, compare(a, b, "GT", kind))
        hlo.ReturnOp([pred])
    return op.results


mlir.register_lowering(_sort, _lower)


@pytest.mark.parametrize("x", [
    np.array([1, 2, 1, 2, 1], np.int32),
    np.array([0., -np.inf, np.nan, 1., -0., -np.nan, np.inf, 1.], np.float32),
])
def test_mixed_directions(x):
    y = np.arange(x.size, dtype=np.int32)[::-1].copy()
    fn = jax.jit(lambda a, b: _sort.bind(a, b, by_sum=False))
    a, b = fn(*(jax.device_put(v, jax.devices("tt")[0]) for v in (x, y)))
    # Descending TOTALORDER places canonical NaNs first, ahead of +inf.
    order = np.lexsort((y, -x, ~np.isnan(x)))
    np.testing.assert_array_equal(a, x[order])
    np.testing.assert_array_equal(b, y[order])


def test_unsupported_comparator():
    x = jax.device_put(np.arange(5, dtype=np.int32), jax.devices("tt")[0])
    with pytest.raises(RuntimeError, match="unsupported sort comparator"):
        jax.jit(lambda a, b: _sort.bind(a, b, by_sum=True))(x, x)
