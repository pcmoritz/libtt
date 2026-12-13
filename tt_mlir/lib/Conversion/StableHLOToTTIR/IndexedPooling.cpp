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

// Double the span of each partial maximum in input order. The last two
// spans can overlap because comparing a pair with itself is a no-op.
void poolAxis(PatternRewriter &rewriter, Block &body,
              SmallVector<Value> &inputs, int64_t d, int64_t width,
              int64_t stride = 1, int64_t dilation = 1) {
  if (width == 1 && stride == 1)
    return;
  Location loc = body.getParentOp()->getLoc();
  int64_t span = 1;
  do {
    int64_t delta = std::min(span, width - span);
    span += delta;
    int64_t shift = delta * dilation;
    auto shape = cast<RankedTensorType>(inputs.front().getType()).getShape();
    auto slice = [&](int64_t offset) {
      SmallVector<int64_t> start(shape.size()), limit(shape),
          step(shape.size(), 1);
      start[d] = offset;
      limit[d] = shape[d] - shift + offset;
      if (span == width)
        step[d] = stride;
      auto values = inputs;
      for (Value &v : values)
        v = hlo::SliceOp::create(rewriter, loc, v, start, limit, step);
      return values;
    };
    inputs = shift ? combine(rewriter, body, slice(0), slice(shift)) : slice(0);
  } while (span < width);
}

template <typename Op>
LogicalResult lowerMaxPool(Op op, PatternRewriter &rewriter) {
  Block &body = op.getBody().front();
  auto type = cast<RankedTensorType>(op.getInputs()[0].getType());
  auto result = cast<RankedTensorType>(op.getResult(0).getType());
  if (!type.hasStaticShape() || !type.getNumElements() ||
      !result.hasStaticShape() || !result.getNumElements() || !isMaxPool(body))
    return failure();

  Location loc = op.getLoc();
  SmallVector<Value> inputs(op.getInputs());
  if constexpr (std::is_same_v<Op, hlo::ReduceOp>) {
    if (inputs.size() != 2 || op.getDimensions().size() != 1)
      return failure();
    int64_t d = op.getDimensions()[0];
    poolAxis(rewriter, body, inputs, d, type.getDimSize(d));
    for (auto [input, output] : llvm::zip(inputs, op.getResults()))
      input = hlo::ReshapeOp::create(rewriter, loc, output.getType(), input);
  } else {
    int64_t rank = type.getRank();
    auto pad = op.getPaddingAttr();
    auto base = op.getBaseDilationsAttr();
    if (pad || base) {
      SmallVector<int64_t> low(rank), high(rank), interior(rank);
      if (pad) {
        auto p = pad.template getValues<int64_t>();
        for (int64_t d = 0; d < rank; ++d) {
          low[d] = p[2 * d];
          high[d] = p[2 * d + 1];
        }
      }
      if (base)
        for (int64_t d = 0; d < rank; ++d)
          interior[d] = base[d] - 1;
      for (auto [input, init] : llvm::zip(inputs, op.getInitValues()))
        input =
            hlo::PadOp::create(rewriter, loc, input, init, low, high, interior);
    }
    auto strides = op.getWindowStridesAttr();
    auto dilation = op.getWindowDilationsAttr();
    for (int64_t d = rank - 1; d >= 0; --d)
      poolAxis(rewriter, body, inputs, d, op.getWindowDimensions()[d],
               strides ? strides[d] : 1, dilation ? dilation[d] : 1);
  }

  SmallVector<Value> init;
  for (auto [input, scalar] : llvm::zip(inputs, op.getInitValues()))
    init.push_back(hlo::BroadcastInDimOp::create(rewriter, loc, input.getType(),
                                                 scalar, ArrayRef<int64_t>{}));
  rewriter.replaceOp(op, combine(rewriter, body, inputs, init));
  return success();
}
} // namespace

void populateIndexedPoolingPatterns(RewritePatternSet &patterns) {
  // Prefer native pooling, cumulative reductions and argmax when available.
  patterns.add(lowerMaxPool<hlo::ReduceWindowOp>, /*benefit=*/0);
  patterns.add(lowerMaxPool<hlo::ReduceOp>, /*benefit=*/0);
}
} // namespace mlir::tt
