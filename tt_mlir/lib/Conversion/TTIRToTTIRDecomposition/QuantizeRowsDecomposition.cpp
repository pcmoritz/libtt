// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// ttir.quantize_rows (SGLang-TorchTPU's per-row float8 quantization) runs only
// in D2M programs: TTNNCreateD2MSubgraphs outlines every ttnn.quantize_rows,
// after a norm or alone, and D2M computes it split over cores along the rows
// (d2m_fusion::quantizeRowsChunks). One D2M cannot split becomes here the
// TTIR ops of its definition, the ops SGLang's FP8 linears ran before:
//
//   scale = max(float(amax(|x|)) / fp8_max, min_scale)
//   codes = float8(float(x) / scale)

#include "ttmlir/D2MFusion.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"
#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

#include <cstdint>

namespace mlir::tt {
namespace {

class QuantizeRowsDecompositionPattern
    : public OpConversionPattern<ttir::QuantizeRowsOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  LogicalResult
  matchAndRewrite(ttir::QuantizeRowsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value x = adaptor.getInput();
    auto inType = mlir::cast<RankedTensorType>(x.getType());
    const int64_t rank = inType.getRank();
    Type f32 = rewriter.getF32Type();
    SmallVector<int64_t> rowShape(inType.getShape());
    rowShape.back() = 1;
    auto rowType = RankedTensorType::get(rowShape, inType.getElementType());
    auto rowF32 = RankedTensorType::get(rowShape, f32);
    auto scalar = [&](float value) -> Value {
      return rewriter.create<ttir::FullOp>(
          loc, RankedTensorType::get(SmallVector<int64_t>(rank, 1), f32),
          rewriter.getF32FloatAttr(value));
    };
    auto asF32 = [&](Value v) -> Value {
      auto t = mlir::cast<RankedTensorType>(v.getType());
      if (t.getElementType().isF32()) {
        return v;
      }
      return rewriter.create<ttir::TypecastOp>(
          loc, RankedTensorType::get(t.getShape(), f32), v);
    };
    const float fp8Max =
        op.getFloat8Type() == ttcore::DataType::Float8E5M2 ? 57344.0f : 448.0f;
    Value magnitude = rewriter.create<ttir::AbsOp>(loc, inType, x);
    Value amax = rewriter.create<ttir::MaxOp>(
        loc, rowType, magnitude, /*keep_dim=*/true,
        rewriter.getI32ArrayAttr({static_cast<int32_t>(rank - 1)}));
    Value scale = rewriter.create<ttir::DivOp>(loc, rowF32, asF32(amax),
                                               scalar(fp8Max));
    scale = rewriter.create<ttir::MaximumOp>(
        loc, rowF32, scale, scalar(op.getMinScale().convertToFloat()));
    Value quotient = rewriter.create<ttir::DivOp>(
        loc, RankedTensorType::get(inType.getShape(), f32), asF32(x), scale);
    Value codes = rewriter.create<ttir::TypecastOp>(
        loc, op.getOutput().getType(), quotient);
    auto scaleType = op.getScale().getType();
    if (scaleType.getShape() != rowF32.getShape()) {
      scale = rewriter.create<ttir::ReshapeOp>(
          loc, scaleType, scale,
          rewriter.getI32ArrayAttr(
              llvm::to_vector_of<int32_t>(scaleType.getShape())));
    }
    rewriter.replaceOp(op, ValueRange{codes, scale});
    return success();
  }
};

} // namespace

void populateQuantizeRowsDecompositionPatterns(MLIRContext *ctx,
                                               RewritePatternSet &patterns,
                                               TypeConverter &typeConverter,
                                               ConversionTarget &target) {
  target.addDynamicallyLegalOp<ttir::QuantizeRowsOp>(
      [](ttir::QuantizeRowsOp op) {
        return d2m_fusion::quantizeRowsChunks(op, op.getInput().getType())
            .has_value();
      });
  patterns.add<QuantizeRowsDecompositionPattern>(typeConverter, ctx);
}

} // namespace mlir::tt
