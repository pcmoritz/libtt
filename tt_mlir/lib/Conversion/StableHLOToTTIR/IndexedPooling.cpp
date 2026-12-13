// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace mlir::tt {
namespace {
namespace hlo = mlir::stablehlo;

// TorchTPU pools (value, flat spatial index) pairs. Regular windows use
// reduce_window. Irregular adaptive windows gather candidates and reduce
// one dimension. Apply the original combiner to slices so NaNs, ties and
// the original indices are handled identically in both cases.
bool isMaxPool(Block &body) {
  auto ret = cast<hlo::ReturnOp>(body.getTerminator());
  unsigned n = ret.getNumOperands();
  auto max = ret.getOperand(0).getDefiningOp<hlo::MaxOp>();
  if (!max || max.getLhs() != body.getArgument(0) ||
      max.getRhs() != body.getArgument(n))
    return false;
  if (n == 1)
    return body.getOperations().size() == 2;
  auto index = ret.getOperand(1).getDefiningOp<hlo::SelectOp>();
  if (n != 2 || !index || index.getOnTrue() != body.getArgument(1) ||
      index.getOnFalse() != body.getArgument(3))
    return false;
  for (Operation &node : body.without_terminator()) {
    if (!isa<hlo::CompareOp, hlo::AndOp, hlo::OrOp, hlo::MaxOp, hlo::SelectOp>(
            node) ||
        llvm::any_of(node.getOperands(),
                     [&](Value v) { return v.getParentBlock() != &body; }))
      return false;
  }
  return true;
}

// Lift the scalar reducer to the current slice shape.
SmallVector<Value> combine(PatternRewriter &rewriter, Block &body,
                           SmallVector<Value> lhs, ArrayRef<Value> rhs) {
  IRMapping map;
  auto shape = cast<RankedTensorType>(lhs.front().getType()).getShape();
  llvm::append_range(lhs, rhs);
  map.map(body.getArguments(), lhs);
  for (Operation &node : body.without_terminator()) {
    Value value = rewriter.clone(node, map)->getResult(0);
    value.setType(cast<RankedTensorType>(value.getType()).clone(shape));
  }
  return llvm::map_to_vector(body.getTerminator()->getOperands(),
                             [&](Value v) { return map.lookup(v); });
}

template <typename Op> struct MaxPool : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    Block &body = op.getBody().front();
    auto type = cast<RankedTensorType>(op.getInputs()[0].getType());
    auto result = cast<RankedTensorType>(op.getResult(0).getType());
    if (!type.hasStaticShape() || !type.getNumElements() ||
        !result.hasStaticShape() || !result.getNumElements() ||
        !isMaxPool(body))
      return failure();

    Location loc = op.getLoc();
    int64_t rank = type.getRank();
    SmallVector<Value> inputs(op.getInputs());
    SmallVector<int64_t> window(rank, 1), strides(rank, 1), dilation(rank, 1);
    if constexpr (std::is_same_v<Op, hlo::ReduceWindowOp>) {
      window = SmallVector<int64_t>(op.getWindowDimensions());
      if (auto attr = op.getWindowStridesAttr())
        strides = SmallVector<int64_t>(attr.asArrayRef());
      if (auto attr = op.getWindowDilationsAttr())
        dilation = SmallVector<int64_t>(attr.asArrayRef());
      SmallVector<int64_t> low(rank), high(rank), interior(rank);
      if (auto pad = op.getPaddingAttr()) {
        auto values = pad.template getValues<int64_t>();
        for (int64_t d = 0; d < rank; ++d) {
          low[d] = values[2 * d];
          high[d] = values[2 * d + 1];
        }
      }
      if (auto base = op.getBaseDilationsAttr())
        for (int64_t d = 0; d < rank; ++d)
          interior[d] = base[d] - 1;
      if (op.getPaddingAttr() || op.getBaseDilationsAttr())
        for (auto [input, init] : llvm::zip(inputs, op.getInitValues()))
          input = hlo::PadOp::create(rewriter, loc, input, init, low, high,
                                     interior);
    } else {
      if (inputs.size() != 2 || op.getDimensions().size() != 1)
        return failure();
      int64_t d = op.getDimensions()[0];
      window[d] = type.getDimSize(d);
    }

    // Double the span of each partial maximum in input order. The last
    // pair can overlap because comparing a pair with itself is a no-op.
    for (int64_t d = rank - 1; d >= 0; --d) {
      if (window[d] == 1 && strides[d] == 1)
        continue;
      int64_t span = 1;
      do {
        int64_t delta = std::min(span, window[d] - span);
        span += delta;
        int64_t shift = delta * dilation[d];
        auto shape =
            cast<RankedTensorType>(inputs.front().getType()).getShape();
        auto slice = [&](int64_t offset) {
          SmallVector<int64_t> start(rank), limit(shape), step(rank, 1);
          start[d] = offset;
          limit[d] -= shift - offset;
          if (span == window[d])
            step[d] = strides[d];
          auto result = inputs;
          for (Value &input : result)
            input =
                hlo::SliceOp::create(rewriter, loc, input, start, limit, step);
          return result;
        };
        inputs =
            shift ? combine(rewriter, body, slice(0), slice(shift)) : slice(0);
      } while (span < window[d]);
    }

    SmallVector<Value> init;
    for (auto [input, scalar] : llvm::zip(inputs, op.getInitValues()))
      init.push_back(hlo::BroadcastInDimOp::create(
          rewriter, loc, input.getType(), scalar, ArrayRef<int64_t>{}));
    inputs = combine(rewriter, body, inputs, init);
    if constexpr (std::is_same_v<Op, hlo::ReduceOp>)
      for (auto [input, result] : llvm::zip(inputs, op.getResults()))
        input = hlo::ReshapeOp::create(rewriter, loc, result.getType(), input);
    rewriter.replaceOp(op, inputs);
    return success();
  }
};
} // namespace

void populateIndexedPoolingPatterns(MLIRContext *ctx,
                                    RewritePatternSet &patterns) {
  // Prefer native pooling, cumulative reductions and argmax when available.
  patterns.add<MaxPool<hlo::ReduceWindowOp>, MaxPool<hlo::ReduceOp>>(
      ctx, /*benefit=*/0);
}
} // namespace mlir::tt
