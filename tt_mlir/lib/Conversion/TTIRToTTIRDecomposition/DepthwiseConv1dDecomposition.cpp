// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// Small depthwise 1D convolutions - one filter per channel, at most kMaxTaps
// taps, stride 1 - as a sum of the input's shifted windows times the filter's
// taps, accumulated in f32. TTNN runs ttir.conv1d as a 2D convolution, which
// for a depthwise convolution over thousands of channels finds no L1
// configuration ("DRAM Auto slice could not find valid slice configuration"):
// Qwen4's per-layer-embedding short convolutions, 4096 channels and 4 taps.
// A few elementwise ops over the window are also all the work there is.

#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <optional>

namespace mlir::tt {
namespace {

constexpr int64_t kMaxTaps = 8;

std::optional<SmallVector<int32_t>> intValues(Attribute attr) {
  if (auto value = mlir::dyn_cast<IntegerAttr>(attr)) {
    return SmallVector<int32_t>{static_cast<int32_t>(value.getInt())};
  }
  if (auto values = mlir::dyn_cast<DenseI32ArrayAttr>(attr)) {
    return SmallVector<int32_t>(values.asArrayRef());
  }
  return std::nullopt;
}

struct DepthwiseShape {
  int64_t taps;
  int64_t dilation;
  int64_t padLow;
  int64_t padHigh;
};

std::optional<DepthwiseShape> smallDepthwise(ttir::Conv1dOp op) {
  auto inputType = mlir::cast<RankedTensorType>(op.getInput().getType());
  auto weightType = mlir::cast<RankedTensorType>(op.getWeight().getType());
  auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
  if (inputType.getRank() != 3 || weightType.getRank() != 3 ||
      resultType.getRank() != 3 ||
      !mlir::isa<FloatType>(inputType.getElementType()) ||
      !mlir::isa<FloatType>(resultType.getElementType())) {
    return std::nullopt;
  }
  const int64_t channels = inputType.getDimSize(op.getChannelDim());
  if (op.getGroups() != channels || weightType.getDimSize(0) != channels ||
      weightType.getDimSize(1) != 1 || weightType.getDimSize(2) > kMaxTaps ||
      resultType.getDimSize(op.getChannelDim()) != channels ||
      resultType.getDimSize(op.getBatchDim()) !=
          inputType.getDimSize(op.getBatchDim())) {
    return std::nullopt;
  }
  auto stride = intValues(op.getStride());
  auto dilation = intValues(op.getDilation());
  auto padding = intValues(op.getPadding());
  if (!stride || stride->size() != 1 || (*stride)[0] != 1 || !dilation ||
      dilation->size() != 1 || (*dilation)[0] < 1 || !padding ||
      padding->empty() || padding->size() > 2) {
    return std::nullopt;
  }
  const int64_t low = (*padding)[0];
  const int64_t high = padding->size() == 2 ? (*padding)[1] : low;
  const int64_t taps = weightType.getDimSize(2);
  const int64_t outLength = inputType.getDimSize(op.getLengthDim()) + low +
                            high - (*dilation)[0] * (taps - 1);
  if (low < 0 || high < 0 || outLength < 1 ||
      resultType.getDimSize(op.getLengthDim()) != outLength) {
    return std::nullopt;
  }
  return DepthwiseShape{taps, (*dilation)[0], low, high};
}

class SmallDepthwiseConv1dPattern
    : public OpConversionPattern<ttir::Conv1dOp> {
public:
  using OpConversionPattern<ttir::Conv1dOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ttir::Conv1dOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    const auto shape = smallDepthwise(op);
    if (!shape) {
      return rewriter.notifyMatchFailure(op, "not a small depthwise conv1d");
    }
    const Location loc = op.getLoc();
    const int64_t lengthDim = op.getLengthDim();
    const int64_t channelDim = op.getChannelDim();
    auto resultType = mlir::cast<RankedTensorType>(op.getResult().getType());
    const Type f32 = rewriter.getF32Type();

    auto toF32 = [&](Value value) -> Value {
      auto type = mlir::cast<RankedTensorType>(value.getType());
      if (type.getElementType().isF32()) {
        return value;
      }
      return rewriter.create<ttir::TypecastOp>(loc, type.clone(f32), value);
    };
    auto slice = [&](Value value, ArrayRef<int32_t> begins,
                     ArrayRef<int32_t> ends) -> Value {
      auto type = mlir::cast<RankedTensorType>(value.getType());
      SmallVector<int64_t> sliceShape;
      for (auto [begin, end] : llvm::zip_equal(begins, ends)) {
        sliceShape.push_back(end - begin);
      }
      SmallVector<int32_t> steps(begins.size(), 1);
      return rewriter.create<ttir::SliceStaticOp>(
          loc, type.clone(sliceShape), value, rewriter.getI32ArrayAttr(begins),
          rewriter.getI32ArrayAttr(ends), rewriter.getI32ArrayAttr(steps));
    };

    Value input = toF32(adaptor.getInput());
    if (shape->padLow != 0 || shape->padHigh != 0) {
      auto type = mlir::cast<RankedTensorType>(input.getType());
      SmallVector<int32_t> padding(2 * type.getRank(), 0);
      padding[2 * lengthDim] = static_cast<int32_t>(shape->padLow);
      padding[2 * lengthDim + 1] = static_cast<int32_t>(shape->padHigh);
      SmallVector<int64_t> paddedShape(type.getShape());
      paddedShape[lengthDim] += shape->padLow + shape->padHigh;
      input = rewriter.create<ttir::PadOp>(
          loc, type.clone(paddedShape), input,
          rewriter.getDenseI32ArrayAttr(padding), rewriter.getF32FloatAttr(0.0));
    }
    auto inputType = mlir::cast<RankedTensorType>(input.getType());
    const int64_t channels = inputType.getDimSize(channelDim);
    const int64_t outLength = resultType.getDimSize(lengthDim);

    // The taps as rows, [taps, channels]: a tap is then a row of the weight.
    // Taken from the [channels, 1, taps] weight, a tap is a column, which a
    // slice gathers element by element from every tile row and a reshape to
    // the channels' dimension reorders element by element again: ~1.4 ms per
    // Qwen4 decode step for one 8192-channel, 4-tap convolution, against one
    // transpose here. The weight is a runtime input, so this runs every call.
    Value weight = adaptor.getWeight();
    auto weightType = mlir::cast<RankedTensorType>(weight.getType());
    weight = rewriter.create<ttir::ReshapeOp>(
        loc, weightType.clone({channels, shape->taps}), weight,
        rewriter.getI32ArrayAttr({static_cast<int32_t>(channels),
                                  static_cast<int32_t>(shape->taps)}));
    weight = rewriter.create<ttir::PermuteOp>(
        loc, weightType.clone({shape->taps, channels}), weight,
        SmallVector<int64_t>{1, 0});
    weight = toF32(weight);

    // A tap broadcasts over everything but the channels.
    SmallVector<int64_t> tapShape(3, 1);
    tapShape[channelDim] = channels;
    auto tapType = RankedTensorType::get(tapShape, f32);

    Value sum;
    for (int64_t k = 0; k < shape->taps; ++k) {
      SmallVector<int32_t> begins(3, 0);
      SmallVector<int32_t> ends = llvm::to_vector_of<int32_t>(inputType.getShape());
      begins[lengthDim] = static_cast<int32_t>(k * shape->dilation);
      ends[lengthDim] = static_cast<int32_t>(k * shape->dilation + outLength);
      Value window = slice(input, begins, ends);

      Value tap = slice(weight, {static_cast<int32_t>(k), 0},
                        {static_cast<int32_t>(k + 1),
                         static_cast<int32_t>(channels)});
      tap = rewriter.create<ttir::ReshapeOp>(
          loc, tapType, tap,
          rewriter.getI32ArrayAttr(llvm::to_vector_of<int32_t>(tapShape)));

      auto windowType = mlir::cast<RankedTensorType>(window.getType());
      Value term =
          rewriter.create<ttir::MultiplyOp>(loc, windowType, window, tap);
      sum = sum ? rewriter.create<ttir::AddOp>(loc, windowType, sum, term)
                      .getResult()
                : term;
    }
    if (Value bias = adaptor.getBias()) {
      auto sumType = mlir::cast<RankedTensorType>(sum.getType());
      sum = rewriter.create<ttir::AddOp>(loc, sumType, sum, toF32(bias));
    }
    if (resultType.getElementType() != f32) {
      sum = rewriter.create<ttir::TypecastOp>(loc, resultType, sum);
    }
    rewriter.replaceOp(op, sum);
    return success();
  }
};

} // namespace

bool isSmallDepthwiseConv1d(ttir::Conv1dOp op) {
  return smallDepthwise(op).has_value();
}

void populateDepthwiseConv1dDecompositionPatterns(
    MLIRContext *ctx, RewritePatternSet &patterns,
    TypeConverter &typeConverter) {
  patterns.add<SmallDepthwiseConv1dPattern>(typeConverter, ctx);
}

} // namespace mlir::tt
