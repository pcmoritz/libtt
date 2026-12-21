// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTIR/Transforms/Fusing/WideRowsInFullTiles.h"

#include "ttmlir/Dialect/TTIR/IR/TTIROpsInterfaces.h"
#include "ttmlir/Dialect/TTIR/Utils/Utils.h"
#include "ttmlir/PhysicalLayouts.h"

#include "mlir/Dialect/Traits.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::tt::ttir::fusing {

namespace {

constexpr int64_t kTileWidth = 32;
// At most half a tile of rows, at least a vocabulary of columns: the shapes
// whose tiles are mostly padding, as in the 16-row tile kernels of
// top_half_tiles.patch.
constexpr int64_t kMaxRows = 16;
constexpr int64_t kMinColumns = 32768;

RankedTensorType typeOf(Value value) {
  return mlir::cast<RankedTensorType>(value.getType());
}

// [..., B, V] -> [..., B, V / C, C] for the wide few-row shapes, or nullopt.
// C is the widest multiple of 32 up to 1024 that divides V into at least 32
// rows: the reduction over C then runs on many tile rows at once, and the
// one over V / C on few tiles (a [1, 151936] row is [1, 1187, 128]; a
// [1, 248320] row [1, 485, 512]).
std::optional<SmallVector<int64_t>> fullTilesView(ArrayRef<int64_t> shape) {
  if (shape.empty()) {
    return std::nullopt;
  }
  int64_t columns = shape.back();
  int64_t rows = shape.size() >= 2 ? shape[shape.size() - 2] : 1;
  if (rows > kMaxRows || columns < kMinColumns) {
    return std::nullopt;
  }
  for (int64_t width = 1024; width >= kTileWidth; width /= 2) {
    if (columns % width == 0 && columns / width >= kTileWidth) {
      SmallVector<int64_t> view(shape.drop_back());
      view.push_back(columns / width);
      view.push_back(width);
      return view;
    }
  }
  return std::nullopt;
}

// The view of an operand of an elementwise op whose result `shape` takes the
// view `view`: an operand of the result's shape takes `view`, one broadcast
// along the last dim [..., 1, 1], one broadcast along others its own dims
// with the last split as in `view`, and a scalar stays ones. nullopt when the
// operand broadcasts otherwise.
std::optional<SmallVector<int64_t>> operandView(RankedTensorType operandType,
                                                ArrayRef<int64_t> shape,
                                                ArrayRef<int64_t> view) {
  if (operandType.getNumElements() == 1) {
    return SmallVector<int64_t>(view.size(), 1);
  }
  ArrayRef<int64_t> operandShape = operandType.getShape();
  if (operandShape.size() != shape.size()) {
    return std::nullopt;
  }
  for (auto [operandDim, dim] :
       llvm::zip_equal(operandShape.drop_back(), shape.drop_back())) {
    if (operandDim != dim && operandDim != 1) {
      return std::nullopt;
    }
  }
  SmallVector<int64_t> result(operandShape.drop_back());
  if (operandShape.back() == shape.back()) {
    result.append(view.take_back(2).begin(), view.take_back(2).end());
  } else if (operandShape.back() == 1) {
    result.append({1, 1});
  } else {
    return std::nullopt;
  }
  return result;
}

} // namespace

template <typename ReductionOp>
mlir::LogicalResult ReduceWideRowsInFullTiles<ReductionOp>::matchAndRewrite(
    ReductionOp op, mlir::PatternRewriter &rewriter) const {
  RankedTensorType inputType = typeOf(op.getInput());
  int64_t rank = inputType.getRank();
  std::optional<ArrayAttr> dims = op.getDimArg();
  if (!dims || dims->size() != 1) {
    return mlir::failure();
  }
  int64_t dim = mlir::cast<IntegerAttr>((*dims)[0]).getInt();
  if (dim < 0) {
    dim += rank;
  }
  std::optional<SmallVector<int64_t>> view =
      fullTilesView(inputType.getShape());
  if (dim != rank - 1 || !view) {
    return mlir::failure();
  }

  // Flat BF16 buffers already live in [N / 32, 32]. TTNN can sum them
  // height first with FP32 partials and pack just the scalar to BF16.
  if (rank == 1 && mlir::isa<SumOp>(op.getOperation()) && !op.getKeepDim() &&
      inputType.getElementType().isF32() && op->hasOneUse() &&
      ttmlir::physical_layouts::enabled()) {
    auto widen = op.getInput().template getDefiningOp<TypecastOp>();
    auto narrow = mlir::dyn_cast<TypecastOp>(*op->getUsers().begin());
    auto folded = ttmlir::physical_layouts::compactShape(inputType.getShape());
    if (folded && widen && narrow && widen->hasOneUse() &&
        typeOf(widen.getInput()).getElementType().isBF16() &&
        typeOf(narrow.getResult()).getElementType().isBF16()) {
      Value input = utils::createReshapeOp(rewriter, op.getLoc(),
                                           widen.getInput(), *folded);
      rewriter.replaceOpWithNewOp<SumOp>(
          narrow, narrow.getType(), input, rewriter.getBoolAttr(false),
          rewriter.getI32ArrayAttr({0, 1}));
      rewriter.eraseOp(op);
      return mlir::success();
    }
  }

  // One reduction over both dims of the view: TTNN reduces C on the view's
  // tile rows in parallel and then V / C (measured faster than two
  // reductions, as tt_mlir_wide_row_reduction.patch splits them in groups of
  // 32, which then applies to neither).
  Value input =
      utils::createReshapeOp(rewriter, op.getLoc(), op.getInput(), *view);
  bool keepDim = op.getKeepDim();
  SmallVector<int64_t> reducedShape(view->begin(), view->end() - 2);
  if (keepDim) {
    reducedShape.append({1, 1});
  }
  RankedTensorType resultType = typeOf(op.getResult());
  auto reduced = rewriter.create<ReductionOp>(
      op.getLoc(),
      RankedTensorType::get(reducedShape, resultType.getElementType(),
                            resultType.getEncoding()),
      input, rewriter.getBoolAttr(keepDim),
      rewriter.getI32ArrayAttr({static_cast<int32_t>(rank - 1),
                                static_cast<int32_t>(rank)}));
  Value result = reduced.getResult();
  if (keepDim) {
    result = utils::createReshapeOp(rewriter, op.getLoc(), result,
                                    resultType.getShape());
  }
  rewriter.replaceOp(op, result);
  return mlir::success();
}

template class ReduceWideRowsInFullTiles<SumOp>;
template class ReduceWideRowsInFullTiles<MaxOp>;
template class ReduceWideRowsInFullTiles<MinOp>;

mlir::LogicalResult HoistWideRowsViewThroughElementwise::matchAndRewrite(
    ReshapeOp op, mlir::PatternRewriter &rewriter) const {
  Operation *producer = op.getInput().getDefiningOp();
  if (!producer || producer->getNumResults() != 1 ||
      !mlir::isa<ElementwiseUnary, ElementwiseBinary, ElementwiseTernary>(
          producer)) {
    return mlir::failure();
  }
  RankedTensorType type = typeOf(op.getInput());
  std::optional<SmallVector<int64_t>> view = fullTilesView(type.getShape());
  if (!view || typeOf(op.getResult()).getShape() != ArrayRef<int64_t>(*view)) {
    return mlir::failure();
  }
  // Every user takes the view, so the op in the original shape goes away.
  for (Operation *user : producer->getUsers()) {
    auto reshape = mlir::dyn_cast<ReshapeOp>(user);
    if (!reshape || reshape.getType() != op.getType()) {
      return mlir::failure();
    }
  }

  // Each operand and its shape in the view, if they broadcast to the whole
  // view. A broadcast operand (a cutoff per row, broadcast over the
  // vocabulary) can broadcast its input in the view instead: materialized, it
  // would be as wide as the vocabulary.
  using ViewOperands = SmallVector<std::pair<Value, SmallVector<int64_t>>>;
  auto viewOperands =
      [&](bool throughBroadcasts) -> std::optional<ViewOperands> {
    ViewOperands operands;
    SmallVector<int64_t> shape;
    for (Value operand : producer->getOperands()) {
      std::optional<SmallVector<int64_t>> operandShape;
      auto broadcast = operand.getDefiningOp<BroadcastOp>();
      if (throughBroadcasts && broadcast) {
        operandShape =
            operandView(typeOf(broadcast.getInput()), type.getShape(), *view);
        if (operandShape) {
          operand = broadcast.getInput();
        }
      }
      if (!operandShape) {
        operandShape = operandView(typeOf(operand), type.getShape(), *view);
      }
      SmallVector<int64_t> previous = shape;
      if (!operandShape ||
          !OpTrait::util::getBroadcastedShape(previous, *operandShape, shape)) {
        return std::nullopt;
      }
      operands.emplace_back(operand, std::move(*operandShape));
    }
    if (shape != ArrayRef<int64_t>(*view)) {
      return std::nullopt;
    }
    return operands;
  };
  // When the inputs alone don't broadcast to the view (every operand a
  // broadcast, say), the operands keep their broadcasts.
  std::optional<ViewOperands> viewed = viewOperands(true);
  if (!viewed) {
    viewed = viewOperands(false);
  }
  if (!viewed) {
    return mlir::failure();
  }

  // At the op, where its operands are defined.
  rewriter.setInsertionPoint(producer);
  SmallVector<Value> operands;
  for (auto &[operand, shape] : *viewed) {
    operands.push_back(
        utils::createReshapeOp(rewriter, producer->getLoc(), operand, shape));
  }
  Operation *viewedOp = rewriter.create(
      producer->getLoc(),
      rewriter.getStringAttr(producer->getName().getStringRef()), operands,
      TypeRange{RankedTensorType::get(*view, type.getElementType(),
                                      type.getEncoding())},
      producer->getAttrs());
  for (Operation *user : llvm::make_early_inc_range(producer->getUsers())) {
    rewriter.replaceOp(user, viewedOp->getResult(0));
  }
  return mlir::success();
}

} // namespace mlir::tt::ttir::fusing
