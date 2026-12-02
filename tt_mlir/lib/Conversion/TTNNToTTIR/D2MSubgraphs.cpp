// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

// libtt's TTNN->TTIR conversion of D2M subgraphs (see ttmlir/D2MFusion.h):
// gated RMS norms decomposed into their FP32 primitives, identical
// subgraphs deduplicated.

#include "ttmlir/D2MFusion.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "ttmlir/Dialect/TTCore/IR/TTCoreOpsTypes.h"
#include "ttmlir/Dialect/TTCore/IR/Utils.h"
#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOpsAttrs.h"
#include "ttmlir/Support/IRHasher.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::tt::d2m_fusion {

namespace {

// t with a new shape and element type (its TTNN layout rebuilt for them).
RankedTensorType retype(RankedTensorType t, ArrayRef<int64_t> shape,
                        Type element) {
  Attribute encoding = t.getEncoding();
  if (auto layout = mlir::dyn_cast_if_present<ttnn::TTNNLayoutAttr>(encoding)) {
    encoding = ttnn::TTNNLayoutAttr::Builder(layout, shape)
                   .setElementType(element)
                   .setLayout(layout.getLayout())
                   .build();
  }
  return RankedTensorType::get(shape, element, encoding);
}

// ttnn.rms_norm_gated (which only D2M runs) as its FP32 primitives:
// x * rsqrt(sum(x * x) / D + eps) * weight * silu(gate), the result narrowed
// by the last multiply (as TTNN's own kernels compute it).
class GatedNormDecomposition
    : public OpConversionPattern<ttnn::RMSNormGatedOp> {
  using OpConversionPattern::OpConversionPattern;

public:
  LogicalResult
  matchAndRewrite(ttnn::RMSNormGatedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    auto outType = mlir::cast<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    Type f32 = rw.getF32Type();
    auto asF32 = [&](Value v) -> Value {
      auto t = mlir::cast<RankedTensorType>(v.getType());
      if (t.getElementType().isF32()) {
        return v;
      }
      return rw.create<ttir::TypecastOp>(loc, retype(t, t.getShape(), f32), v);
    };
    // A reshape that keeps every tile in place (lowered to a view).
    auto reinterpret = [&](Value v, ArrayRef<int64_t> shape) -> Value {
      auto t = mlir::cast<RankedTensorType>(v.getType());
      if (t.getShape() == shape) {
        return v;
      }
      auto r = rw.create<ttir::ReshapeOp>(
          loc, retype(t, shape, t.getElementType()), v,
          rw.getI32ArrayAttr(llvm::to_vector_of<int32_t>(shape)));
      r->setAttr("libtt.tile_reinterpret", rw.getUnitAttr());
      return r;
    };
    auto inT = mlir::cast<RankedTensorType>(adaptor.getInput().getType());
    const int64_t width = inT.getShape().back();
    // The weight [1, D].
    Value weight = adaptor.getWeight();
    const int64_t group =
        mlir::cast<RankedTensorType>(weight.getType()).getNumElements();
    Value x = adaptor.getInput();
    Value z = adaptor.getGate();
    // Heads [T, H * D] (D the weight's width), the gate from column
    // gate_offset of [T, N]: the norm of blocks [B, H, R, D] (B = ceil(T / 32)
    // tile rows of R = 32 rows, the last one's padding rows computed too, or
    // one of T rows), the same tiles in the same order as [T, H * D] (tile
    // (b, h * D / 32 + x) is block (b, h)'s x-th): tile reinterpretations,
    // no head moves.
    SmallVector<int64_t> shape(inT.getShape());
    if (group != width) {
      const int64_t T = inT.getDimSize(0);
      const int64_t B = T <= 32 ? 1 : (T + 31) / 32, R = T <= 32 ? T : 32;
      auto zt = mlir::cast<RankedTensorType>(z.getType());
      if (zt.getShape().back() != width) {
        const auto offset = static_cast<int32_t>(op.getGateOffset());
        auto cols = rw.create<ttir::SliceStaticOp>(
            loc, retype(zt, {T, width}, zt.getElementType()), z,
            rw.getI32ArrayAttr({0, offset}),
            rw.getI32ArrayAttr({static_cast<int32_t>(T),
                                offset + static_cast<int32_t>(width)}),
            rw.getI32ArrayAttr({1, 1}));
        cols->setAttr("libtt.tile_slice", rw.getUnitAttr());
        z = cols;
      }
      shape = {B, width / group, R, group};
      x = reinterpret(x, shape);
      z = reinterpret(z, shape);
    }
    const int64_t r = shape.size();
    // (The casts after the reinterpretations: one merged generic.) Where
    // RowMerge spreads the rows over cores, the sum of squares stays on whole
    // rows and the epilogue spreads: each gets its own cast of x.
    int64_t rows = (shape[r - 2] + 31) / 32;
    for (int64_t d = 0; d < r - 2; ++d) {
      rows *= shape[d];
    }
    ArrayRef<int64_t> grid;
    if (ttcore::DeviceAttr device = ttcore::lookupDevice(op)) {
      grid = device.getWorkerGrid().getShape();
    }
    const bool spread =
        rowMergeLayout(rows, (shape[r - 1] + 31) / 32, /*transcendental=*/true,
                       grid)
            .spread;
    Value xIn = x;
    x = asF32(xIn);
    z = asF32(z);
    // The weight as one row [1, ..., 1, D] (the same tiles).
    SmallVector<int64_t> wShape(r, 1);
    wShape.back() = group;
    Value w = asF32(reinterpret(weight, wShape));
    auto t = mlir::cast<RankedTensorType>(x.getType());
    SmallVector<int64_t> rowShape(shape);
    rowShape.back() = 1;
    auto rowType = retype(t, rowShape, f32);
    auto scalar = [&](float value) -> Value {
      return rw.create<ttir::FullOp>(
          loc, RankedTensorType::get(SmallVector<int64_t>(r, 1), f32),
          SmallVector<int32_t>(r, 1), rw.getF32FloatAttr(value));
    };
    // (The sum's cast right before its use: the members' order sets the
    // kernels' operand order.)
    Value xSum = spread ? asF32(xIn) : x;
    Value sum = rw.create<ttir::SumOp>(
        loc, rowType, rw.create<ttir::MultiplyOp>(loc, t, xSum, xSum),
        /*keep_dim=*/true, rw.getI32ArrayAttr({static_cast<int32_t>(r - 1)}));
    Value mean = rw.create<ttir::MultiplyOp>(
        loc, rowType, sum, scalar(1.0f / static_cast<float>(group)));
    Value rstd = rw.create<ttir::RsqrtOp>(
        loc, rowType,
        rw.create<ttir::AddOp>(loc, rowType, mean,
                               scalar(op.getEpsilon().convertToFloat())));
    Value weighted = rw.create<ttir::MultiplyOp>(
        loc, t, rw.create<ttir::MultiplyOp>(loc, t, x, rstd), w);
    Value y = rw.create<ttir::MultiplyOp>(loc, t, weighted,
                                          rw.create<ttir::SiluOp>(loc, t, z));
    if (!outType.getElementType().isF32()) {
      // (Conservative: a later widening must not fold the rounding away.)
      y = rw.create<ttir::TypecastOp>(
          loc, retype(outType, shape, outType.getElementType()), y,
          /*conservative_folding=*/true);
    }
    rw.replaceOp(op, reinterpret(y, outType.getShape()));
    return success();
  }
};

// The most rows any value of the subgraph has in a tile row (its
// second-to-last dim). At most 16 (decode), the SFPU chains of its kernels
// compute only those rows (D2MToTTKernel); the padding rows of the results
// are left unspecified.
void annotateTileRows(func::FuncOp f) {
  int64_t rows = 1;
  auto visit = [&](Value v) {
    auto t = mlir::dyn_cast<RankedTensorType>(v.getType());
    if (t && t.getRank() >= 2) {
      rows = std::max(rows, t.getDimSize(t.getRank() - 2));
    }
  };
  for (Value arg : f.getArguments()) {
    visit(arg);
  }
  f.walk([&](Operation *op) { llvm::for_each(op->getResults(), visit); });
  if (rows <= 16) {
    f->setAttr("libtt.tile_rows",
               IntegerAttr::get(IntegerType::get(f.getContext(), 64), rows));
  }
}

// A model repeats each subgraph per layer; identical ones are compiled once,
// every dispatch calling the first copy (TTNNCollapseD2M clones the body per
// dispatch).
void dedupeSubgraphs(ModuleOp moduleOp) {
  llvm::StringMap<func::FuncOp> canonical;
  llvm::DenseMap<Operation *, func::FuncOp> target;
  SmallVector<func::FuncOp> duplicates;
  moduleOp.walk([&](ttnn::D2MSubgraphOp dispatchOp) {
    func::FuncOp func = dispatchOp.getD2MMainFunc();
    if (!func || func.getBody().empty()) {
      return;
    }
    auto it = target.find(func.getOperation());
    if (it == target.end()) {
      // (The hash ignores the function's name; locations are not printed.)
      auto [cit, inserted] = canonical.try_emplace(hashFuncOp(func), func);
      it = target.try_emplace(func.getOperation(), cit->second).first;
      if (!inserted) {
        duplicates.push_back(func);
      }
    }
    if (it->second != func) {
      dispatchOp.setD2mFuncAttr(
          FlatSymbolRefAttr::get(it->second.getSymNameAttr()));
    }
  });
  for (func::FuncOp func : duplicates) {
    func.erase();
  }
}

} // namespace

void populateD2MSubgraphPatterns(MLIRContext *ctx, RewritePatternSet &patterns,
                                 TypeConverter &typeConverter) {
  patterns.add<GatedNormDecomposition>(typeConverter, ctx);
}

void finishD2MSubgraphs(ModuleOp module, ArrayRef<func::FuncOp> d2mSubgraphs) {
  for (func::FuncOp f : d2mSubgraphs) {
    annotateTileRows(f);
  }
  dedupeSubgraphs(module);
}

} // namespace mlir::tt::d2m_fusion
