// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// StableHLO tuple sorts on TTNN's single-key sort. Compose stable permutations
// from the least significant key to the most significant, then move each
// payload once. The same operation handles the two halves of an integer key.

#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttmlir/Dialect/TTIR/Utils/Utils.h"
#include "ttmlir/Utils.h"

#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/ADT/STLExtras.h"

#include <limits>

namespace mlir::tt {
namespace {
namespace hlo = mlir::stablehlo;
using Dir = hlo::ComparisonDirection;

bool compare(Value value, Dir dir, Value lhs, Value rhs) {
  auto cmp = value.getDefiningOp<hlo::CompareOp>();
  return cmp && cmp.getComparisonDirection() == dir && cmp.getLhs() == lhs &&
         cmp.getRhs() == rhs;
}

// JAX uses TOTALORDER after mapping both zeros to +0 and all NaNs to +NaN.
// These are exactly the ties and NaN placement of the device sort.
bool canonicalFloat(Value value, Value arg) {
  auto nan = value.getDefiningOp<hlo::SelectOp>();
  if (!nan || !compare(nan.getPred(), Dir::NE, arg, arg) ||
      !matchPattern(nan.getOnTrue(), m_NaNFloat())) {
    return false;
  }
  auto zero = nan.getOnFalse().getDefiningOp<hlo::SelectOp>();
  return zero && zero.getOnFalse() == arg &&
         matchPattern(zero.getOnTrue(), m_AnyZeroFloat()) &&
         compare(zero.getPred(), Dir::EQ, arg, zero.getOnTrue());
}

// Match either order of a commutative operation and return the other operand.
template <typename Op, typename Predicate>
Value other(Value value, Predicate matches) {
  auto op = value.getDefiningOp<Op>();
  if (op && matches(op.getLhs())) {
    return op.getRhs();
  }
  return op && matches(op.getRhs()) ? op.getLhs() : Value();
}

bool matchesKey(Value value, Dir dir, Value lhs, Value rhs) {
  if (auto cmp = value.getDefiningOp<hlo::CompareOp>()) {
    if (cmp.getComparisonDirection() != dir) {
      return false;
    }
    Type type = getElementTypeOrSelf(lhs);
    if (isa<FloatType>(type)) {
      return cmp.getCompareType() == hlo::ComparisonType::TOTALORDER &&
             canonicalFloat(cmp.getLhs(), lhs) &&
             canonicalFloat(cmp.getRhs(), rhs);
    }
    return cmp.getLhs() == lhs && cmp.getRhs() == rhs &&
           !(type.isInteger(1) &&
             cmp.getCompareType() == hlo::ComparisonType::SIGNED);
  }

  // TorchTPU orders NaNs last and treats two NaNs as equal.
  //   x < y || (!isnan(x) && isnan(y)), x == y || (isnan(x) && isnan(y)).
  if (!isa<FloatType>(getElementTypeOrSelf(lhs)) || dir == Dir::GT) {
    return false;
  }
  Value extra = other<hlo::OrOp>(
      value, [&](Value v) { return compare(v, dir, lhs, rhs); });
  if (!extra) {
    return false;
  }
  Value test = other<hlo::AndOp>(
      extra, [&](Value v) { return compare(v, Dir::NE, rhs, rhs); });
  if (!test) {
    return false;
  }
  if (dir == Dir::LT) {
    auto negate = test.getDefiningOp<hlo::NotOp>();
    return negate && compare(negate.getOperand(), Dir::NE, lhs, lhs);
  }
  return compare(test, Dir::NE, lhs, lhs);
}

// A key compares less/greater, deferring to the next key on equality.
// Operands following the last key are payloads.
FailureOr<SmallVector<bool>> sortDirections(hlo::SortOp op) {
  Block &block = op.getComparator().front();
  Value result = block.getTerminator()->getOperand(0);
  if (llvm::all_of(block.getArguments().drop_front(2),
                   [](BlockArgument arg) { return arg.use_empty(); })) {
    // Preserve the existing single-key lowering, including the non-strict
    // comparisons TorchTPU uses to compact unique's boolean flags.
    for (auto cmp : block.getOps<hlo::CompareOp>()) {
      Dir dir = cmp.getComparisonDirection();
      if (dir == Dir::LT || dir == Dir::GT) {
        return SmallVector<bool>{dir == Dir::GT};
      }
    }
    for (Dir dir : {Dir::LE, Dir::GE}) {
      if (compare(result, dir, block.getArgument(0), block.getArgument(1))) {
        return SmallVector<bool>{dir == Dir::GE};
      }
    }
    return failure();
  }

  SmallVector<bool> directions;
  for (unsigned i = 0; i < op.getInputs().size(); ++i) {
    Value lhs = block.getArgument(2 * i), rhs = block.getArgument(2 * i + 1);
    auto equal = [&](Value v) { return matchesKey(v, Dir::EQ, lhs, rhs); };
    auto ordered = [&](Value v) {
      return matchesKey(v, Dir::LT, lhs, rhs) ||
             matchesKey(v, Dir::GT, lhs, rhs);
    };
    Value key = result, next;
    if (auto sel = result.getDefiningOp<hlo::SelectOp>()) {
      if (!equal(sel.getPred())) {
        return failure();
      }
      key = sel.getOnFalse();
      next = sel.getOnTrue();
    } else if (!ordered(result)) {
      // JAX emits less || (equal && next).
      Value both = other<hlo::OrOp>(result, ordered);
      if (!both) {
        return failure();
      }
      next = other<hlo::AndOp>(both, equal);
      if (!next) {
        return failure();
      }
      auto either = result.getDefiningOp<hlo::OrOp>();
      key = either.getLhs() == both ? either.getRhs() : either.getLhs();
    }
    bool descending = matchesKey(key, Dir::GT, lhs, rhs);
    if (!descending && !matchesKey(key, Dir::LT, lhs, rhs)) {
      return failure();
    }
    directions.push_back(descending);
    if (!next) {
      return directions;
    }
    result = next;
  }
  return failure();
}

// Keep the StableHLO type for the key domain even if conversion has already
// widened a narrow integer or normalized a predicate.
struct Key {
  Value rows;
  Type element;
  bool descending;
};

Value gather(OpBuilder &b, Location loc, Value rows, Value order) {
  return b.create<ttir::GatherOp>(loc, rows.getType(), rows, order,
                                  b.getI32IntegerAttr(1));
}

// A device predicate need not be 0 or 1. Normalize each bit before packing
// the most significant column first, with no rounding in FP32.
Value packBits(OpBuilder &b, Location loc, ArrayRef<Key> bits,
               RankedTensorType f32) {
  Value zero = b.create<ttir::FullOp>(loc, f32, b.getF32FloatAttr(0));
  Value one = b.create<ttir::FullOp>(loc, f32, b.getF32FloatAttr(1));
  auto bit = [&](Key key) -> Value {
    return b.create<ttir::WhereOp>(loc, f32, key.rows, one, zero);
  };
  Value packed = bit(bits.front());
  for (Key key : bits.drop_front()) {
    packed = b.create<ttir::AddOp>(loc, f32, packed, packed);
    packed = b.create<ttir::AddOp>(loc, f32, packed, bit(key));
  }
  return packed;
}

Value sortRows(OpBuilder &b, Location loc, ArrayRef<Key> keys,
               Type indexElement) {
  auto shape = cast<RankedTensorType>(keys.front().rows.getType()).getShape();
  auto indexType = RankedTensorType::get(shape, indexElement);
  auto f32 = RankedTensorType::get(shape, b.getF32Type());
  Value order;
  auto pass = [&](Value column, bool descending) {
    if (order) {
      column = gather(b, loc, column, order);
    }
    auto sort =
        b.create<ttir::SortOp>(loc, TypeRange{column.getType(), indexType},
                               column, b.getSI32IntegerAttr(1),
                               b.getBoolAttr(descending), b.getBoolAttr(true));
    Value next = sort.getIndices();
    order = order ? gather(b, loc, order, next) : next;
  };

  while (!keys.empty()) {
    auto [rows, element, descending] = keys.back();
    if (element.isInteger(1)) {
      // Only equal directions share a digit. Each group fits exactly in FP32.
      unsigned count = 0;
      for (Key k :
           llvm::reverse(keys.take_back(std::numeric_limits<float>::digits))) {
        if (!k.element.isInteger(1) || k.descending != descending) {
          break;
        }
        ++count;
      }
      pass(packBits(b, loc, keys.take_back(count), f32), descending);
      keys = keys.drop_back(count);
      continue;
    }
    keys = keys.drop_back();
    auto integer = dyn_cast<IntegerType>(element);
    if (!integer) {
      pass(rows, descending);
      continue;
    }
    if (integer.getWidth() < 32) {
      pass(b.create<ttir::TypecastOp>(loc, f32, rows), descending);
      continue;
    }

    // TTNN has no int32 sort. Both 16-bit halves are exact in FP32.
    // The low half is unsigned and the high half carries the sign.
    auto full = [&](int32_t n) -> Value {
      return b.create<ttir::FullOp>(loc, rows.getType(),
                                    b.getI32IntegerAttr(n));
    };
    Value low =
        b.create<ttir::BitwiseAndOp>(loc, rows.getType(), rows, full(0xffff));
    Value high =
        integer.isUnsigned()
            ? b.create<ttir::LogicalRightShiftOp>(loc, rows.getType(), rows,
                                                  full(16))
                  .getResult()
            : b.create<ttir::RightShiftOp>(loc, rows.getType(), rows, full(16))
                  .getResult();
    pass(b.create<ttir::TypecastOp>(loc, f32, low), descending);
    pass(b.create<ttir::TypecastOp>(loc, f32, high), descending);
  }
  return order;
}

class SortConversion : public OpConversionPattern<hlo::SortOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  LogicalResult matchAndRewrite(hlo::SortOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &b) const override {
    auto dirs = sortDirections(op);
    if (failed(dirs)) {
      return op.emitOpError("unsupported sort comparator");
    }

    Location loc = op.getLoc();
    int64_t axis = op.getDimension();
    auto inputs = adaptor.getInputs();
    auto type = cast<RankedTensorType>(inputs.front().getType());
    if (!type.hasStaticShape()) {
      return b.notifyMatchFailure(op, "expected a static sort shape");
    }
    if (!type.getNumElements()) {
      b.replaceOp(op, inputs);
      return success();
    }
    auto element = [&](unsigned i) {
      return getElementTypeOrSelf(op.getInputs()[i]);
    };
    auto positions = [&](unsigned i) {
      auto pos = op.getInputs()[i].getDefiningOp<hlo::IotaOp>();
      return pos && pos.getIotaDimension() == op.getDimension() &&
             (element(i).isInteger(32) || element(i).isInteger(64));
    };
    // A final ascending position is implicit in a stable sort. An opaque
    // loop input still sorts correctly as an ordinary least significant key.
    bool tuple = dirs->size() > 1;
    bool stable = op.getIsStable() || tuple;
    if (tuple && !dirs->back() && positions(dirs->size() - 1)) {
      dirs->pop_back();
    }

    // Keep a single native sort in the original layout for argsort and TopK.
    // Signed 8/16-bit inputs use int32 storage but are exact as FP32 keys.
    auto intType = dyn_cast<IntegerType>(element(0));
    bool argsort = inputs.size() == 2 && positions(1);
    Type indexElement =
        argsort ? getElementTypeOrSelf(inputs[1]) : b.getI32Type();
    Value sorted, indices;
    if (dirs->size() == 1 && (!intType || intType.getWidth() < 32) &&
        !(tuple && element(0).isInteger(1))) {
      Value keys = inputs.front();
      bool widen = intType && !intType.isUnsigned() &&
                   (intType.getWidth() == 8 || intType.getWidth() == 16);
      if (widen) {
        keys =
            b.create<ttir::TypecastOp>(loc, type.clone(b.getF32Type()), keys);
      }
      auto indexType = type.clone(indexElement);
      auto sort = b.create<ttir::SortOp>(
          loc, TypeRange{keys.getType(), indexType}, keys,
          b.getSI32IntegerAttr(axis), b.getBoolAttr(dirs->front()),
          b.getBoolAttr(stable));
      if (element(0).isInteger(1)) {
        sort->setAttr("ttir.boolean_sort_keys", b.getUnitAttr());
      }
      sorted = sort.getValues();
      if (widen) {
        sorted = b.create<ttir::TypecastOp>(loc, type, sorted);
      }
      indices = sort.getIndices();
      if (inputs.size() == 1) {
        b.replaceOp(op, sorted);
        return success();
      }
      if (argsort) {
        b.replaceOp(op, ValueRange{sorted, indices});
        return success();
      }
    }

    // Gather on the last axis of rank-2 tensors, including for rank > 4.
    auto shape = type.getShape();
    int64_t width = shape[axis];
    SmallVector<int64_t> perm;
    for (int64_t i = 0; i < type.getRank(); ++i) {
      if (i != axis) {
        perm.push_back(i);
      }
    }
    perm.push_back(axis);
    auto inv = ttmlir::utils::inversePermutation(perm);
    auto permShape = ttmlir::utils::applyPermutation(shape, perm);
    SmallVector<int64_t> rows{type.getNumElements() / width, width};
    auto toRows = [&](Value value) -> Value {
      auto t = RankedTensorType::get(permShape, getElementTypeOrSelf(value));
      Value v = b.create<ttir::PermuteOp>(loc, t, value, perm);
      return ttir::utils::createReshapeOp(b, loc, v, rows);
    };
    auto fromRows = [&](Value value, Type resultType) -> Value {
      Value v = ttir::utils::createReshapeOp(b, loc, value, permShape);
      return b.create<ttir::PermuteOp>(loc, resultType, v, inv);
    };
    Value order;
    if (indices) {
      order = toRows(indices);
    } else {
      SmallVector<Key> keys;
      for (auto [i, descending] : llvm::enumerate(*dirs)) {
        keys.push_back({toRows(inputs[i]), element(i), descending});
      }
      order = sortRows(b, loc, keys, indexElement);
    }

    SmallVector<Value> results;
    for (auto [i, input] : llvm::enumerate(inputs)) {
      if (i == 0 && sorted) {
        results.push_back(sorted);
      } else {
        Value value =
            positions(i) && getElementTypeOrSelf(input) == indexElement
                ? order
                : gather(b, loc, toRows(input), order);
        results.push_back(fromRows(value, input.getType()));
      }
    }
    b.replaceOp(op, results);
    return success();
  }
};
} // namespace

void populateSortToTTIRPatterns(MLIRContext *ctx, RewritePatternSet &patterns,
                                TypeConverter &typeConverter) {
  patterns.add<SortConversion>(typeConverter, ctx);
}
} // namespace mlir::tt
