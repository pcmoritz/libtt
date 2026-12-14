// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttmlir/Dialect/TTIR/Utils/Utils.h"

#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <limits>
#include <optional>
#include <type_traits>

namespace mlir::tt {
namespace {
namespace hlo = mlir::stablehlo;
using Direction = hlo::ComparisonDirection;

// Encode the reducer's index choice, including ties and unordered comparisons.
// Six possible value relations (LT, EQ, GT, left/right/both NaN) times three
// index relations. And/or then operate on all 18 cases at once.
std::optional<uint32_t> indexPredicate(Block &body, Value condition) {
  DenseMap<Value, uint32_t> masks;
  for (Operation &node : body.without_terminator()) {
    if (isa<hlo::MaxOp, hlo::SelectOp>(node))
      continue;
    if (node.getNumOperands() != 2 || node.getNumResults() != 1)
      return std::nullopt;
    Value a = node.getOperand(0), b = node.getOperand(1);
    uint32_t &mask = masks[node.getResult(0)];
    if (auto cmp = dyn_cast<hlo::CompareOp>(node)) {
      auto x = dyn_cast<BlockArgument>(a), y = dyn_cast<BlockArgument>(b);
      if (!x || !y || x.getOwner() != &body || y.getOwner() != &body ||
          x.getArgNumber() % 2 != y.getArgNumber() % 2)
        return std::nullopt;
      for (int i = 0; i < 18; ++i) {
        int v = i / 3;
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        double args[] = {v == 3 || v == 5 ? nan : double(v - 1),
                         double(i % 3 - 1), v >= 4 ? nan : 0., 0.};
        double l = args[x.getArgNumber()], r = args[y.getArgNumber()];
        bool take = false;
        switch (cmp.getComparisonDirection()) {
        case Direction::LT:
          take = l < r;
          break;
        case Direction::LE:
          take = l <= r;
          break;
        case Direction::GT:
          take = l > r;
          break;
        case Direction::GE:
          take = l >= r;
          break;
        case Direction::EQ:
          take = l == r;
          break;
        case Direction::NE:
          take = l != r;
          break;
        }
        mask |= uint32_t(take) << i;
      }
    } else if (isa<hlo::AndOp, hlo::OrOp>(node) && masks.contains(a) &&
               masks.contains(b)) {
      mask = isa<hlo::AndOp>(node) ? masks[a] & masks[b] : masks[a] | masks[b];
    } else {
      return std::nullopt;
    }
  }
  if (!masks.contains(condition))
    return std::nullopt;
  return masks[condition];
}

struct Window {
  SmallVector<int32_t> sizes, strides, dilation, base, padding;

  explicit Window(int64_t rank)
      : sizes(rank, 1), strides(rank, 1), dilation(rank, 1), base(rank, 1),
        padding(rank, 0) {}

  template <typename Op> void read(Op op) {
    auto stridesAttr = op.getWindowStridesAttr();
    auto pad = op.getPaddingAttr();
    auto dims = op.getWindowDimensionsAttr();
    for (size_t d = 0; d < sizes.size(); ++d) {
      if (dims)
        sizes[d] = dims[d];
      if (stridesAttr)
        strides[d] = stridesAttr[d];
      if (pad)
        padding[d] = pad.template getValues<int64_t>()[2 * d];
    }
  }

  ttir::WindowMaxOp create(PatternRewriter &rewriter, Location loc,
                           TypeRange results, ValueRange inputs,
                           uint32_t predicate = 0) const {
    return rewriter.create<ttir::WindowMaxOp>(loc, results, inputs, sizes,
                                              strides, dilation, base, padding,
                                              predicate);
  }
};

// Compare 32-bit words on device. Widening before the reduction is exact for
// narrow integer and floating point input types.
Value widen(PatternRewriter &rewriter, Location loc, Value v) {
  auto type = cast<RankedTensorType>(v.getType());
  Type elem = type.getElementType();
  if (elem.getIntOrFloatBitWidth() >= 32)
    return v;
  Type wide = isa<FloatType>(elem) ? Type(rewriter.getF32Type())
                                   : Type(rewriter.getI32Type());
  return hlo::ConvertOp::create(rewriter, loc,
                                type.cloneWith(std::nullopt, wide), v);
}

template <typename Op>
LogicalResult lowerMaxPool(Op op, PatternRewriter &rewriter) {
  auto type = cast<RankedTensorType>(op.getInputs()[0].getType());
  auto result = cast<RankedTensorType>(op.getResult(0).getType());
  if (!type.hasStaticShape() || !type.getNumElements() ||
      !result.hasStaticShape() || !result.getNumElements())
    return failure();
  Block &body = op.getBody().front();
  auto ret = cast<hlo::ReturnOp>(body.getTerminator());
  unsigned n = ret.getNumOperands();
  auto max = ret.getOperand(0).getDefiningOp<hlo::MaxOp>();
  if (!max || max.getLhs() != body.getArgument(0) ||
      max.getRhs() != body.getArgument(n) || n > 2)
    return failure();
  uint32_t predicate = 0;
  if (n == 2) {
    auto index = ret.getOperand(1).getDefiningOp<hlo::SelectOp>();
    if (!index || index.getOnTrue() != body.getArgument(1) ||
        index.getOnFalse() != body.getArgument(3))
      return failure();
    auto mask = indexPredicate(body, index.getPred());
    if (!mask)
      return failure();
    predicate = *mask;
  }

  Window window(type.getRank());
  SmallVector<int64_t> shape(result.getShape());
  if constexpr (std::is_same_v<Op, hlo::ReduceOp>) {
    // Irregular adaptive pooling reduces gathered candidates on one axis.
    if (n != 2 || op.getDimensions().size() != 1)
      return failure();
    int64_t d = op.getDimensions()[0];
    window.sizes[d] = type.getDimSize(d);
    shape.insert(shape.begin() + d, 1);
  } else {
    window.read(op);
    if (auto attr = op.getWindowDilationsAttr())
      window.dilation.assign(attr.asArrayRef().begin(),
                             attr.asArrayRef().end());
    if (auto attr = op.getBaseDilationsAttr())
      window.base.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
  }

  Location loc = op.getLoc();
  SmallVector<Value> inputs(op.getInputs());
  llvm::append_range(inputs, op.getInitValues());
  inputs[0] = widen(rewriter, loc, inputs[0]);
  inputs[n] = widen(rewriter, loc, inputs[n]);
  SmallVector<Type> types;
  for (Value input : ArrayRef<Value>(inputs).take_front(n))
    types.push_back(cast<RankedTensorType>(input.getType()).clone(shape));
  auto pool = window.create(rewriter, loc, types, inputs, predicate);
  SmallVector<Value> outputs(pool.getOutputs());
  if (inputs[0].getType() != type)
    outputs[0] =
        hlo::ConvertOp::create(rewriter, loc, type.clone(shape), outputs[0]);
  if constexpr (std::is_same_v<Op, hlo::ReduceOp>) {
    for (auto [v, output] : llvm::zip(outputs, op.getResults()))
      v = hlo::ReshapeOp::create(rewriter, loc, output.getType(), v);
  }
  rewriter.replaceOp(op, outputs);
  return success();
}

LogicalResult lowerGradient(hlo::SelectAndScatterOp op,
                            PatternRewriter &rewriter) {
  Block &select = op.getSelect().front(), &scatter = op.getScatter().front();
  auto cmp =
      select.getTerminator()->getOperand(0).getDefiningOp<hlo::CompareOp>();
  auto add = scatter.getTerminator()->getOperand(0).getDefiningOp<hlo::AddOp>();
  if (!cmp || cmp.getComparisonDirection() != Direction::GE ||
      cmp.getLhs() != select.getArgument(0) ||
      cmp.getRhs() != select.getArgument(1) || !add ||
      add.getLhs() != scatter.getArgument(0) ||
      add.getRhs() != scatter.getArgument(1))
    return failure();

  auto type = cast<RankedTensorType>(op.getOperand().getType());
  auto source = cast<RankedTensorType>(op.getSource().getType());
  if (!type.hasStaticShape() || !type.getNumElements() ||
      !source.hasStaticShape() || !source.getNumElements())
    return failure();
  Location loc = op.getLoc();
  Window window(type.getRank());
  window.read(op);
  Value input = widen(rewriter, loc, op.getOperand());
  auto indexType = source.cloneWith(std::nullopt, rewriter.getI32Type());
  Value indices = window.create(rewriter, loc, indexType, input).getResult(0);

  // Keep independent leading dimensions as batches. RowsScatter adds all
  // contributions to each input in order, including overlapping windows.
  int64_t batches = 1;
  for (int64_t d = 0;
       d < type.getRank() && window.sizes[d] == 1 && window.strides[d] == 1 &&
       !window.padding[d] && type.getDimSize(d) == source.getDimSize(d);
       ++d)
    batches *= type.getDimSize(d);
  int64_t n = type.getNumElements() / batches,
          m = source.getNumElements() / batches;
  Value initial =
      hlo::BroadcastInDimOp::create(rewriter, loc, type.clone({batches, 1, n}),
                                    op.getInitValue(), ArrayRef<int64_t>{});
  Value positions =
      ttir::utils::createReshapeOp(rewriter, loc, indices, {batches, 1, m});
  Value updates =
      ttir::utils::createReshapeOp(rewriter, loc, op.getSource(), {batches, m});
  Value grad = rewriter.create<ttir::RowsScatterOp>(
      loc, initial.getType(), initial, positions, updates,
      rewriter.getDenseI64ArrayAttr({n}), rewriter.getDenseI64ArrayAttr({1}),
      rewriter.getBoolAttr(true),
      ttcore::ReduceTypeAttr::get(rewriter.getContext(),
                                  ttcore::ReduceType::Sum));
  rewriter.replaceOp(
      op, ttir::utils::createReshapeOp(rewriter, loc, grad, type.getShape()));
  return success();
}
} // namespace

void populateIndexedPoolingPatterns(RewritePatternSet &patterns) {
  // Keep native pooling, cumulative reductions and argmax where applicable.
  patterns.add(lowerMaxPool<hlo::ReduceWindowOp>, /*benefit=*/0);
  patterns.add(lowerMaxPool<hlo::ReduceOp>, /*benefit=*/0);
  patterns.add(lowerGradient, /*benefit=*/2);
}
} // namespace mlir::tt
