// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0
//
// stablehlo-wide-integers: 64-bit integers that need all 64 bits.
//
// TT-MLIR stores (signless) 64-bit integers in 32 bits on device. That is exact
// for the indices, positions and token ids that make up nearly all int64
// tensors, but not for values that exceed 32 bits, such as a hash that
// multiplies token ids by 63-bit constants and takes a remainder.
//
// This pass finds the 64-bit values whose results depend on bits above 32 and
// computes them with ttir.wide_int (ttnn::experimental::wide_int, exact 64-bit
// arithmetic on device) on explicitly signed si64 tensors, which the rest of
// the compiler and the runtime keep at 64 bits (ttnn INT64). Every other i64
// value stays signless and is narrowed to 32 bits as before.
//
// A value needs 64 bits when
//  - a consumer uses its bits above 32 (demand analysis, backward): compares,
//    divisions, remainders, right shifts, min/max, conversions to floats and
//    the entry function's results use all bits; add, subtract, multiply,
//    bitwise ops, left shifts and data movement pass on what their results
//    need, and conversions to 32 bits or fewer use only the low 32 bits;
//  - and it may not fit in 32 bits (range analysis, forward): constants,
//    conversions from 32-bit integers, iotas, and bitwise ops, min/max,
//    selects, data movement and remainders of values that fit, fit too.
// Ops that produce such values, or consume them, run as ttir.wide_int when
// wide_int implements them (element-wise arithmetic, bitwise ops, shifts,
// compares, select, converts, reshape, broadcast_in_dim, transpose, slice);
// narrow consumers get the low 32 bits through a ttir.wide_int copy. Entry
// function arguments and results that need 64 bits become si64.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>

#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::tt::stablehlo {
namespace {

namespace shlo = ::mlir::stablehlo;

// ttnn::experimental::WideIntOp
enum Opcode : int32_t {
  kCopy = 0,
  kNeg = 1,
  kBitwiseNot = 2,
  kAbs = 3,
  kSign = 4,
  kAdd = 10,
  kSub = 11,
  kMul = 12,
  kDiv = 13,
  kRem = 14,
  kAnd = 15,
  kOr = 16,
  kXor = 17,
  kShl = 18,
  kSar = 19,
  kShr = 20,
  kMin = 21,
  kMax = 22,
  kEq = 30,
  kNe = 31,
  kLt = 32,
  kLe = 33,
  kGt = 34,
  kGe = 35,
  kWhere = 40,
  kClamp = 41,
  kBitcastToFloat64 = 50,
  kFloat64Bits = 51,
};

constexpr int64_t kMaxRank = 8;

enum Demand : uint8_t { kNone = 0, kLow = 1, kAll = 2 };

bool isNarrowI64(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor) {
    return false;
  }
  auto intType = dyn_cast<IntegerType>(tensor.getElementType());
  return intType && intType.getWidth() == 64 && intType.isSignless();
}

RankedTensorType toWide(Type type) {
  auto tensor = cast<RankedTensorType>(type);
  return RankedTensorType::get(
      tensor.getShape(),
      IntegerType::get(type.getContext(), 64, IntegerType::Signed),
      tensor.getEncoding());
}

// Element types wide_int reads and writes (after TT-MLIR's normalization).
bool kernelType(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() || tensor.getRank() > kMaxRank) {
    return false;
  }
  Type element = tensor.getElementType();
  if (auto intType = dyn_cast<IntegerType>(element)) {
    return intType.getWidth() == 1 || intType.getWidth() == 8 ||
           intType.getWidth() == 16 || intType.getWidth() == 32 ||
           intType.getWidth() == 64;
  }
  return element.isF32() || element.isBF16() || element.isF64();
}

// A tensor of 64-bit integers after this pass: signed (wide) or unsigned.
bool is64BitInteger(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor) {
    return false;
  }
  auto intType = dyn_cast<IntegerType>(tensor.getElementType());
  return intType && intType.getWidth() == 64 && !intType.isSignless();
}

bool fitsInt32(const APInt &value) {
  return value.getSignificantBits() <= 32;
}

bool isEntry(func::FuncOp func) { return !func.isPrivate(); }

// shard_map bodies (sdy.manual_computation): their block arguments are the
// op's operands and their sdy.return operands its results, shard by shard.
bool isManualComputation(Operation *op) {
  return op && op->getName().getStringRef() == "sdy.manual_computation";
}

bool isManualReturn(Operation *op) {
  return op && op->getName().getStringRef() == "sdy.return" &&
         isManualComputation(op->getParentOp());
}

Block &manualBody(Operation *op) { return op->getRegion(0).front(); }

SmallVector<int64_t> contiguousStrides(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size(), 1);
  for (int64_t k = static_cast<int64_t>(shape.size()) - 2; k >= 0; --k) {
    strides[k] = strides[k + 1] * shape[k + 1];
  }
  return strides;
}

std::optional<int32_t> binaryOpcode(Operation *op) {
  if (isa<shlo::AddOp>(op)) {
    return kAdd;
  }
  if (isa<shlo::SubtractOp>(op)) {
    return kSub;
  }
  if (isa<shlo::MulOp>(op)) {
    return kMul;
  }
  if (isa<shlo::DivOp>(op)) {
    return kDiv;
  }
  if (isa<shlo::RemOp>(op)) {
    return kRem;
  }
  if (isa<shlo::AndOp>(op)) {
    return kAnd;
  }
  if (isa<shlo::OrOp>(op)) {
    return kOr;
  }
  if (isa<shlo::XorOp>(op)) {
    return kXor;
  }
  if (isa<shlo::ShiftLeftOp>(op)) {
    return kShl;
  }
  if (isa<shlo::ShiftRightArithmeticOp>(op)) {
    return kSar;
  }
  if (isa<shlo::ShiftRightLogicalOp>(op)) {
    return kShr;
  }
  if (isa<shlo::MinOp>(op)) {
    return kMin;
  }
  if (isa<shlo::MaxOp>(op)) {
    return kMax;
  }
  if (auto compare = dyn_cast<shlo::CompareOp>(op)) {
    switch (compare.getComparisonDirection()) {
    case shlo::ComparisonDirection::EQ:
      return kEq;
    case shlo::ComparisonDirection::NE:
      return kNe;
    case shlo::ComparisonDirection::LT:
      return kLt;
    case shlo::ComparisonDirection::LE:
      return kLe;
    case shlo::ComparisonDirection::GT:
      return kGt;
    case shlo::ComparisonDirection::GE:
      return kGe;
    }
  }
  return std::nullopt;
}

std::optional<int32_t> unaryOpcode(Operation *op) {
  if (isa<shlo::NegOp>(op)) {
    return kNeg;
  }
  if (isa<shlo::NotOp>(op)) {
    return kBitwiseNot;
  }
  if (isa<shlo::AbsOp>(op)) {
    return kAbs;
  }
  if (isa<shlo::SignOp>(op)) {
    return kSign;
  }
  return std::nullopt;
}

bool isView(Operation *op) {
  return isa<shlo::ReshapeOp, shlo::BroadcastInDimOp, shlo::TransposeOp,
             shlo::SliceOp>(op);
}

// What the op needs of operand `index`'s bits, given what its results need.
Demand operandDemand(Operation *op, unsigned index, Demand resultDemand) {
  if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::AndOp, shlo::OrOp,
          shlo::XorOp, shlo::NotOp, shlo::NegOp>(op)) {
    return resultDemand;
  }
  if (isa<shlo::ShiftLeftOp>(op)) {
    return index == 0 ? resultDemand
                      : (resultDemand == kNone ? kNone : kAll);
  }
  if (isa<shlo::ReshapeOp, shlo::BroadcastInDimOp, shlo::TransposeOp,
          shlo::SliceOp, shlo::ReverseOp, shlo::ConcatenateOp, shlo::PadOp,
          shlo::SelectOp>(op)) {
    return resultDemand;
  }
  if (isa<shlo::DynamicSliceOp, shlo::GatherOp>(op)) {
    return index == 0 ? resultDemand : kLow;
  }
  if (isa<shlo::DynamicUpdateSliceOp>(op)) {
    return index <= 1 ? resultDemand : kLow;
  }
  if (auto convert = dyn_cast<shlo::ConvertOp>(op)) {
    auto resultType = cast<RankedTensorType>(convert.getType());
    if (auto intType = dyn_cast<IntegerType>(resultType.getElementType())) {
      if (intType.getWidth() == 64) {
        return resultDemand;
      }
      if (intType.getWidth() > 1) {
        return kLow;
      }
    }
    return kAll;
  }
  return kAll;
}

Value elementwise(OpBuilder &builder, Location loc, Type resultType,
                  ValueRange inputs, int32_t opcode, bool isSigned);

// Data movement that runs on the low and the high 32-bit words of 64-bit
// values: how many leading operands are data (the rest are indices).
std::optional<unsigned> halvesDataOperands(Operation *op) {
  if (op->getNumResults() != 1 || op->getNumRegions() != 0) {
    return std::nullopt;
  }
  if (isa<shlo::DynamicUpdateSliceOp, shlo::PadOp>(op)) {
    return 2;
  }
  if (isa<shlo::DynamicSliceOp, shlo::GatherOp, shlo::ReverseOp>(op)) {
    return 1;
  }
  if (isa<shlo::ConcatenateOp>(op)) {
    return op->getNumOperands();
  }
  return std::nullopt;
}

class WideIntegers {
public:
  explicit WideIntegers(func::FuncOp func) : func(func) {}

  void run() {
    func.walk([&](Operation *op) {
      if (op != func.getOperation() && inScope(op)) {
        ops.push_back(op);
      }
    });
    computeDemand();
    computeFits();
    chooseWide();
    if (wide.empty()) {
      return;
    }
    rewrite();
  }

private:
  // Ops directly in the function, or in a shard_map body. The bodies of
  // reduce, sort, scatter, while and the like keep their types: their
  // legalization reads the body's ops, and their block arguments and yields
  // must keep matching the op's operands and results.
  bool inScope(Operation *op) const {
    for (Operation *parent = op->getParentOp();
         parent && parent != func.getOperation();
         parent = parent->getParentOp()) {
      if (parent->getName().getStringRef() != "sdy.manual_computation") {
        return false;
      }
    }
    return true;
  }

  Demand demandOf(Value v) const {
    auto it = demand.find(v);
    return it == demand.end() ? kNone : it->second;
  }

  void computeDemand() {
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation *op : llvm::reverse(ops)) {
        Demand resultDemand = kNone;
        for (Value result : op->getResults()) {
          resultDemand = std::max(resultDemand, demandOf(result));
        }
        for (OpOperand &operand : op->getOpOperands()) {
          Value v = operand.get();
          if (!isNarrowI64(v.getType())) {
            continue;
          }
          Demand d;
          if (isa<func::ReturnOp>(op)) {
            d = kAll;
          } else if (isManualComputation(op)) {
            d = demandOf(
                manualBody(op).getArgument(operand.getOperandNumber()));
          } else if (isManualReturn(op)) {
            d = demandOf(
                op->getParentOp()->getResult(operand.getOperandNumber()));
          } else {
            d = operandDemand(op, operand.getOperandNumber(), resultDemand);
            // An op wide_int can't compute gets the low 32 bits of a wide
            // operand anyway (scatter and gather indices, sort keys, dots,
            // custom calls): it needs no more of them.
            if (!capable(op)) {
              d = std::min(d, kLow);
            }
          }
          Demand &current = demand[v];
          if (d > current) {
            current = d;
            changed = true;
          }
        }
      }
    }
  }

  bool fitsOf(Value v) const {
    auto it = fits.find(v);
    return it != fits.end() && it->second;
  }

  bool computeFitsOf(Operation *op) {
    auto allFit = [&](ValueRange values) {
      for (Value v : values) {
        if (isNarrowI64(v.getType()) && !fitsOf(v)) {
          return false;
        }
      }
      return true;
    };
    if (auto constant = dyn_cast<shlo::ConstantOp>(op)) {
      auto attr = dyn_cast<DenseIntElementsAttr>(constant.getValue());
      if (!attr) {
        return false;
      }
      for (const APInt &value : attr.getValues<APInt>()) {
        if (!fitsInt32(value)) {
          return false;
        }
      }
      return true;
    }
    if (auto convert = dyn_cast<shlo::ConvertOp>(op)) {
      auto inType =
          cast<RankedTensorType>(convert.getOperand().getType()).getElementType();
      if (auto intType = dyn_cast<IntegerType>(inType)) {
        if (intType.getWidth() == 64) {
          return fitsOf(convert.getOperand());
        }
        return intType.getWidth() == 1 || !intType.isUnsigned() ||
               intType.getWidth() <= 16;
      }
      return false;
    }
    if (auto iota = dyn_cast<shlo::IotaOp>(op)) {
      auto type = cast<RankedTensorType>(iota.getType());
      return type.getDimSize(iota.getIotaDimension()) <=
             std::numeric_limits<int32_t>::max();
    }
    if (isa<shlo::ReshapeOp, shlo::BroadcastInDimOp, shlo::TransposeOp,
            shlo::SliceOp, shlo::ReverseOp, shlo::DynamicSliceOp,
            shlo::GatherOp>(op)) {
      return allFit(op->getOperands().take_front(1));
    }
    if (isa<shlo::ConcatenateOp, shlo::PadOp, shlo::AndOp, shlo::OrOp,
            shlo::XorOp, shlo::NotOp, shlo::MinOp, shlo::MaxOp,
            shlo::ClampOp>(op)) {
      return allFit(op->getOperands());
    }
    if (isa<shlo::DynamicUpdateSliceOp>(op)) {
      return allFit(op->getOperands().take_front(2));
    }
    if (isa<shlo::SelectOp>(op)) {
      return allFit(op->getOperands().drop_front(1));
    }
    if (isa<shlo::ShiftRightArithmeticOp>(op)) {
      return allFit(op->getOperands().take_front(1));
    }
    if (isa<shlo::RemOp>(op)) {
      Value dividend = op->getOperand(0);
      Value divisor = op->getOperand(1);
      return fitsOf(dividend) || fitsOf(divisor);
    }
    if (isa<shlo::SignOp>(op)) {
      return true;
    }
    return false;
  }

  void computeFits() {
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation *op : ops) {
        if (isManualComputation(op)) {
          auto pass = [&](Value from, Value to) {
            if (!isNarrowI64(to.getType())) {
              return;
            }
            const bool f = fitsOf(from);
            auto it = fits.find(to);
            if (it == fits.end() || it->second != f) {
              fits[to] = f;
              changed = true;
            }
          };
          Block &body = manualBody(op);
          for (unsigned i = 0; i < op->getNumOperands(); ++i) {
            pass(op->getOperand(i), body.getArgument(i));
          }
          for (unsigned j = 0; j < op->getNumResults(); ++j) {
            pass(body.getTerminator()->getOperand(j), op->getResult(j));
          }
          continue;
        }
        bool any = false;
        for (Value result : op->getResults()) {
          any |= isNarrowI64(result.getType());
        }
        if (!any) {
          continue;
        }
        const bool f = computeFitsOf(op);
        for (Value result : op->getResults()) {
          if (!isNarrowI64(result.getType())) {
            continue;
          }
          auto it = fits.find(result);
          if (it == fits.end() || it->second != f) {
            fits[result] = f;
            changed = true;
          }
        }
      }
    }
  }

  // Whether wide_int computes `op` (its operand and result types allowing).
  bool capable(Operation *op) const {
    for (Type type : op->getOperandTypes()) {
      if (!kernelType(type)) {
        return false;
      }
    }
    for (Type type : op->getResultTypes()) {
      if (!kernelType(type)) {
        return false;
      }
    }
    if (op->getNumResults() != 1) {
      return false;
    }
    if (binaryOpcode(op) || unaryOpcode(op) || isView(op) ||
        isa<shlo::SelectOp, shlo::ClampOp, shlo::ConvertOp>(op) ||
        halvesDataOperands(op)) {
      return true;
    }
    return false;
  }

  bool producesWide(Value v) const {
    if (!isNarrowI64(v.getType()) || demandOf(v) != kAll || fitsOf(v)) {
      return false;
    }
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Operation *owner = arg.getOwner()->getParentOp();
      if (isManualComputation(owner) && inScope(owner)) {
        return producesWide(owner->getOperand(arg.getArgNumber()));
      }
      return owner == func.getOperation() && isEntry(func);
    }
    Operation *def = v.getDefiningOp();
    if (isManualComputation(def)) {
      return producesWide(manualBody(def).getTerminator()->getOperand(
          cast<OpResult>(v).getResultNumber()));
    }
    if (auto constant = dyn_cast<shlo::ConstantOp>(def)) {
      return isa<DenseIntElementsAttr>(constant.getValue());
    }
    return capable(def);
  }

  void chooseWide() {
    for (BlockArgument arg : func.getArguments()) {
      if (producesWide(arg)) {
        wideValues.insert(arg);
      }
    }
    for (Operation *op : ops) {
      if (isManualComputation(op)) {
        for (BlockArgument arg : manualBody(op).getArguments()) {
          if (producesWide(arg)) {
            wideValues.insert(arg);
            carriers.push_back(arg);
          }
        }
        for (Value result : op->getResults()) {
          if (producesWide(result)) {
            carriers.push_back(result);
          }
        }
      }
    }
    for (Operation *op : ops) {
      for (Value result : op->getResults()) {
        if (producesWide(result)) {
          wideValues.insert(result);
        }
      }
    }
    for (Operation *op : ops) {
      if (isa<shlo::ConstantOp>(op)) {
        if (wideValues.contains(op->getResult(0))) {
          wide.insert(op);
        }
        continue;
      }
      if (!capable(op)) {
        continue;
      }
      bool touches = false;
      for (Value v : op->getOperands()) {
        touches |= wideValues.contains(v);
      }
      for (Value v : op->getResults()) {
        touches |= wideValues.contains(v);
      }
      if (touches) {
        wide.insert(op);
      }
    }
  }

  // The low 32 bits of wide value `v` for a narrow consumer, once per value.
  Value narrowOf(Value v, Value wideValue, Type narrowType) {
    auto it = narrowed.find(v);
    if (it != narrowed.end()) {
      return it->second;
    }
    OpBuilder builder(func.getContext());
    builder.setInsertionPointAfterValue(wideValue);
    auto shape = cast<RankedTensorType>(narrowType).getShape();
    SmallVector<int64_t> offsets = {0};
    SmallVector<int64_t> strides = contiguousStrides(shape);
    Value result = builder.create<ttir::WideIntOp>(
        wideValue.getLoc(), narrowType, ValueRange{wideValue}, kCopy,
        /*is_signed=*/true, offsets, strides);
    narrowed[v] = result;
    return result;
  }

  // The view strides (per output dim) and offset of operand `index` of `op`.
  void view(Operation *op, unsigned index, int64_t &offset,
            SmallVector<int64_t> &strides) {
    auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
    auto operandType =
        cast<RankedTensorType>(op->getOperand(index).getType());
    ArrayRef<int64_t> outShape = resultType.getShape();
    SmallVector<int64_t> inStrides = contiguousStrides(operandType.getShape());
    offset = 0;
    strides.assign(outShape.size(), 0);
    if (operandType.getRank() == 0) {
      return;  // a scalar operand (select's predicate) broadcasts
    }
    if (isa<shlo::ReshapeOp>(op)) {
      strides = contiguousStrides(outShape);
    } else if (auto broadcast = dyn_cast<shlo::BroadcastInDimOp>(op)) {
      for (auto [inDim, outDim] :
           llvm::enumerate(broadcast.getBroadcastDimensions())) {
        if (operandType.getDimSize(inDim) == outShape[outDim]) {
          strides[outDim] = inStrides[inDim];
        }
      }
    } else if (auto transpose = dyn_cast<shlo::TransposeOp>(op)) {
      for (auto [outDim, inDim] : llvm::enumerate(transpose.getPermutation())) {
        strides[outDim] = inStrides[inDim];
      }
    } else if (auto slice = dyn_cast<shlo::SliceOp>(op)) {
      for (size_t k = 0; k < outShape.size(); ++k) {
        offset += slice.getStartIndices()[k] * inStrides[k];
        strides[k] = slice.getStrides()[k] * inStrides[k];
      }
    } else {
      strides = contiguousStrides(outShape);
    }
  }

  // Data movement on wide values: the op runs on the low words (ui32) and on
  // the high words (i32), which wide_int joins again; index operands and a
  // narrow result take the low 32 bits.
  void rewriteHalves(Operation *op, unsigned dataOperands) {
    OpBuilder builder(op);
    Location loc = op->getLoc();
    MLIRContext *ctx = op->getContext();
    Value oldResult = op->getResult(0);
    auto lowOf = [&](Value v) {
      auto it = wideOf.find(v);
      return it == wideOf.end() ? v : narrowOf(v, it->second, v.getType());
    };
    if (!wideValues.contains(oldResult)) {
      Operation *clone = builder.clone(*op);
      for (OpOperand &operand : clone->getOpOperands()) {
        operand.set(lowOf(operand.get()));
      }
      oldResult.replaceAllUsesWith(clone->getResult(0));
      return;
    }
    auto u32 = IntegerType::get(ctx, 32, IntegerType::Unsigned);
    auto i32 = IntegerType::get(ctx, 32);
    Value thirtyTwo = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(RankedTensorType::get({}, i32),
                                    APInt(32, 32)));
    SmallVector<Value> lo, hi;
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      Value v = op->getOperand(i);
      if (i >= dataOperands || !isNarrowI64(v.getType())) {
        Value low = isNarrowI64(v.getType()) ? lowOf(v) : v;
        lo.push_back(low);
        hi.push_back(low);
        continue;
      }
      auto it = wideOf.find(v);
      Value full = it == wideOf.end() ? v : it->second;
      lo.push_back(elementwise(builder, loc, withElementType(v, u32), {full},
                               kCopy, /*isSigned=*/true));
      hi.push_back(elementwise(builder, loc, withElementType(v, i32),
                               {full, thirtyTwo}, kSar, /*isSigned=*/true));
    }
    auto onHalf = [&](ArrayRef<Value> operands, Type element) {
      Operation *clone = builder.clone(*op);
      clone->setOperands(operands);
      clone->getResult(0).setType(withElementType(oldResult, element));
      return clone->getResult(0);
    };
    Value loResult = onHalf(lo, u32);
    Value hiResult = onHalf(hi, i32);
    Type wideType = toWide(oldResult.getType());
    Value high = elementwise(builder, loc, wideType, {hiResult, thirtyTwo},
                             kShl, /*isSigned=*/true);
    wideOf[oldResult] = elementwise(builder, loc, wideType, {high, loResult},
                                    kOr, /*isSigned=*/true);
  }

  static RankedTensorType withElementType(Value v, Type element) {
    auto tensor = cast<RankedTensorType>(v.getType());
    return RankedTensorType::get(tensor.getShape(), element,
                                 tensor.getEncoding());
  }

  void rewriteOp(Operation *op) {
    if (auto data = halvesDataOperands(op)) {
      rewriteHalves(op, *data);
      return;
    }
    OpBuilder builder(op);
    Location loc = op->getLoc();
    Value oldResult = op->getResult(0);
    const bool resultWide = wideValues.contains(oldResult);
    Type resultType =
        resultWide ? Type(toWide(oldResult.getType())) : oldResult.getType();
    Value newResult;
    if (auto constant = dyn_cast<shlo::ConstantOp>(op)) {
      // (hi << 32) | lo from 32-bit constants: a splat 64-bit constant would
      // become a ttnn.full, which has no 64-bit kernel.
      auto attr = cast<DenseIntElementsAttr>(constant.getValue());
      auto type = cast<RankedTensorType>(oldResult.getType());
      SmallVector<APInt> hi, lo;
      for (const APInt &value : attr.getValues<APInt>()) {
        hi.push_back(value.extractBits(32, 32));
        lo.push_back(value.extractBits(32, 0));
      }
      auto hiType = RankedTensorType::get(type.getShape(), builder.getI32Type());
      auto loType = RankedTensorType::get(
          type.getShape(),
          IntegerType::get(op->getContext(), 32, IntegerType::Unsigned));
      Value hiValue = builder.create<shlo::ConstantOp>(
          loc, DenseElementsAttr::get(hiType, hi));
      Value loValue = builder.create<shlo::ConstantOp>(
          loc, DenseElementsAttr::get(loType, lo));
      Value shift = builder.create<shlo::ConstantOp>(
          loc, DenseElementsAttr::get(hiType, APInt(32, 32)));
      SmallVector<int64_t> identity = contiguousStrides(type.getShape());
      SmallVector<int64_t> twoStrides(identity);
      twoStrides.append(identity.begin(), identity.end());
      SmallVector<int64_t> zeros = {0, 0};
      Value high = builder.create<ttir::WideIntOp>(
          loc, resultType, ValueRange{hiValue, shift}, kShl,
          /*is_signed=*/true, zeros, twoStrides);
      newResult = builder.create<ttir::WideIntOp>(
          loc, resultType, ValueRange{high, loValue}, kOr,
          /*is_signed=*/true, zeros, twoStrides);
    } else {
      int32_t opcode = kCopy;
      bool isSigned = true;
      if (auto code = binaryOpcode(op)) {
        opcode = *code;
        if (auto compare = dyn_cast<shlo::CompareOp>(op)) {
          isSigned = compare.getCompareType() !=
                     shlo::ComparisonType::UNSIGNED;
        }
      } else if (auto code = unaryOpcode(op)) {
        opcode = *code;
      } else if (isa<shlo::SelectOp>(op)) {
        opcode = kWhere;
      } else if (isa<shlo::ClampOp>(op)) {
        opcode = kClamp;
      }
      SmallVector<Value> inputs;
      SmallVector<int64_t> offsets;
      SmallVector<int64_t> strides;
      for (unsigned i = 0; i < op->getNumOperands(); ++i) {
        Value operand = op->getOperand(i);
        auto it = wideOf.find(operand);
        inputs.push_back(it != wideOf.end() ? it->second : operand);
        int64_t offset = 0;
        SmallVector<int64_t> s;
        view(op, i, offset, s);
        offsets.push_back(offset);
        strides.append(s.begin(), s.end());
      }
      newResult = builder.create<ttir::WideIntOp>(
          loc, resultType, inputs, opcode, isSigned, offsets, strides);
    }
    if (resultWide) {
      wideOf[oldResult] = newResult;
    } else {
      oldResult.replaceAllUsesWith(newResult);
    }
  }

  // Whether `use` takes a wide value as it is: the entry function's return,
  // and shard_map operands and results that are wide on the other side.
  bool takesWide(OpOperand &use) const {
    Operation *user = use.getOwner();
    if (isa<func::ReturnOp>(user) &&
        user->getParentOp() == func.getOperation() && isEntry(func)) {
      return true;
    }
    if (isManualComputation(user)) {
      return wideValues.contains(
          manualBody(user).getArgument(use.getOperandNumber()));
    }
    if (isManualReturn(user)) {
      return wideValues.contains(
          user->getParentOp()->getResult(use.getOperandNumber()));
    }
    return false;
  }

  // Retypes `v` (an entry or shard_map argument, or a shard_map result) to
  // si64; its narrow consumers get the low 32 bits.
  void retype(Value v) {
    Type narrowType = v.getType();
    v.setType(toWide(narrowType));
    SmallVector<OpOperand *> narrowUses;
    for (OpOperand &use : v.getUses()) {
      if (isa<ttir::WideIntOp, ttir::ConstantOp>(use.getOwner()) ||
          takesWide(use)) {
        continue;
      }
      narrowUses.push_back(&use);
    }
    if (narrowUses.empty()) {
      return;
    }
    OpBuilder builder(func.getContext());
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      builder.setInsertionPointToStart(arg.getOwner());
    } else {
      builder.setInsertionPointAfterValue(v);
    }
    auto shape = cast<RankedTensorType>(narrowType).getShape();
    SmallVector<int64_t> offsets = {0};
    Value narrow = builder.create<ttir::WideIntOp>(
        v.getLoc(), narrowType, ValueRange{v}, kCopy,
        /*is_signed=*/true, offsets, contiguousStrides(shape));
    for (OpOperand *use : narrowUses) {
      use->set(narrow);
    }
  }

  void rewrite() {
    // Entry arguments that need 64 bits become si64, and so do the shard_map
    // arguments and results that carry wide values.
    for (BlockArgument arg : func.getArguments()) {
      if (wideValues.contains(arg)) {
        wideOf[arg] = arg;
      }
    }
    for (Value carrier : carriers) {
      wideOf[carrier] = carrier;
    }
    for (Operation *op : ops) {
      if (wide.contains(op)) {
        rewriteOp(op);
      }
    }
    // Uses of wide values: wide ops were rebuilt on the si64 values; the entry
    // function's return takes them as they are; every other consumer gets the
    // low 32 bits.
    for (auto &[oldValue, wideValue] : wideOf) {
      Type narrowType = oldValue.getType();
      for (OpOperand &use : llvm::make_early_inc_range(oldValue.getUses())) {
        Operation *user = use.getOwner();
        if (wide.contains(user)) {
          continue;
        }
        if (takesWide(use)) {
          use.set(wideValue);
          continue;
        }
        if (wideValue == oldValue) {
          continue;  // an argument or carrier: retyped below, narrowed then
        }
        use.set(narrowOf(oldValue, wideValue, narrowType));
      }
    }
    for (Operation *op : llvm::reverse(ops)) {
      if (wide.contains(op)) {
        op->dropAllUses();
        op->erase();
      }
    }
    // Retype the arguments and carriers, then give their narrow consumers the
    // low 32 bits.
    for (BlockArgument arg : func.getArguments()) {
      if (wideValues.contains(arg)) {
        retype(arg);
      }
    }
    for (Value carrier : carriers) {
      retype(carrier);
    }
    // The entry function's signature follows its arguments and results.
    SmallVector<Type> argTypes(func.getBody().front().getArgumentTypes());
    SmallVector<Type> resultTypes(func.getFunctionType().getResults());
    func.walk([&](func::ReturnOp ret) {
      if (ret->getParentOp() == func.getOperation()) {
        resultTypes.assign(ret.getOperandTypes().begin(),
                           ret.getOperandTypes().end());
      }
    });
    func.setFunctionType(
        FunctionType::get(func.getContext(), argTypes, resultTypes));
  }

  mutable func::FuncOp func;
  SmallVector<Operation *> ops;
  llvm::DenseMap<Value, Demand> demand;
  llvm::DenseMap<Value, bool> fits;
  // shard_map arguments and results that carry wide values (retyped in place).
  SmallVector<Value> carriers;
  llvm::DenseSet<Value> wideValues;
  llvm::DenseSet<Operation *> wide;
  llvm::DenseMap<Value, Value> wideOf;
  llvm::DenseMap<Value, Value> narrowed;
};

//===----------------------------------------------------------------------===//
// uint64: ttnn UINT64 natively (pcmoritz/libtt#414).
//===----------------------------------------------------------------------===//

bool isU64(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor) {
    return false;
  }
  auto intType = dyn_cast<IntegerType>(tensor.getElementType());
  return intType && intType.getWidth() == 64 && intType.isUnsigned();
}

RankedTensorType withElement(Type type, Type element) {
  auto tensor = cast<RankedTensorType>(type);
  return RankedTensorType::get(tensor.getShape(), element, tensor.getEncoding());
}

Type u32Type(MLIRContext *ctx) {
  return IntegerType::get(ctx, 32, IntegerType::Unsigned);
}

// A wide_int op whose inputs all read the identity view of the result's shape.
Value elementwise(OpBuilder &builder, Location loc, Type resultType,
                  ValueRange inputs, int32_t opcode, bool isSigned) {
  auto shape = cast<RankedTensorType>(resultType).getShape();
  SmallVector<int64_t> identity = contiguousStrides(shape);
  SmallVector<int64_t> offsets;
  SmallVector<int64_t> strides;
  for (Value input : inputs) {
    offsets.push_back(0);
    if (cast<RankedTensorType>(input.getType()).getRank() == 0) {
      strides.append(identity.size(), 0);
    } else {
      strides.append(identity.begin(), identity.end());
    }
  }
  return builder.create<ttir::WideIntOp>(loc, resultType, inputs, opcode,
                                         isSigned, offsets, strides);
}

class UInt64Lowering {
public:
  explicit UInt64Lowering(func::FuncOp func) : func(func) {}

  void run() {
    // Ops in the function or a shard_map body: region bodies (sort
    // comparators, reductions) follow their op's types.
    SmallVector<Operation *> ops;
    func.walk([&](Operation *op) {
      if (!op->getDialect() ||
          op->getDialect()->getNamespace() !=
              shlo::StablehloDialect::getDialectNamespace()) {
        return;
      }
      for (Operation *parent = op->getParentOp();
           parent && parent != func.getOperation();
           parent = parent->getParentOp()) {
        if (!isManualComputation(parent)) {
          return;
        }
      }
      ops.push_back(op);
    });
    for (Operation *op : ops) {
      bool touches = false;
      for (Type type : op->getOperandTypes()) {
        touches |= isU64(type);
      }
      for (Type type : op->getResultTypes()) {
        touches |= isU64(type);
      }
      if (auto rng = dyn_cast<shlo::RngBitGeneratorOp>(op)) {
        lowerRng(rng);
        continue;
      }
      if (!touches) {
        continue;
      }
      if (auto constant = dyn_cast<shlo::ConstantOp>(op)) {
        lowerConstant(constant);
      } else if (auto dus = dyn_cast<shlo::DynamicUpdateSliceOp>(op);
                 dus && lowerDynamicUpdateSlice(dus)) {
      } else if (auto bitcast = dyn_cast<shlo::BitcastConvertOp>(op);
                 bitcast && lowerBitcast(bitcast)) {
      } else if (capableUnsigned(op)) {
        lowerElementwise(op);
      } else if (auto composite = dyn_cast<shlo::CompositeOp>(op)) {
        lowerComposite(composite);
      } else if (!lowerHalves(op)) {
        lowerLowWord(op);
      }
    }
  }

private:
  bool capableUnsigned(Operation *op) {
    if (op->getNumResults() != 1) {
      return false;
    }
    for (Type type : op->getOperandTypes()) {
      if (!kernelType(type)) {
        return false;
      }
    }
    if (!kernelType(op->getResult(0).getType())) {
      return false;
    }
    return binaryOpcode(op) || unaryOpcode(op) || isView(op) ||
           isa<shlo::SelectOp, shlo::ClampOp, shlo::ConvertOp>(op);
  }

  void lowerConstant(shlo::ConstantOp op) {
    auto attr = dyn_cast<DenseIntElementsAttr>(op.getValue());
    if (!attr) {
      return;
    }
    OpBuilder builder(op);
    Location loc = op.getLoc();
    auto type = cast<RankedTensorType>(op.getType());
    SmallVector<APInt> hi, lo;
    for (const APInt &value : attr.getValues<APInt>()) {
      hi.push_back(value.extractBits(32, 32));
      lo.push_back(value.extractBits(32, 0));
    }
    auto halfType = withElement(type, u32Type(op.getContext()));
    Value hiValue = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(halfType, hi));
    Value loValue = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(halfType, lo));
    Value shift = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(halfType, APInt(32, 32)));
    Value high = elementwise(builder, loc, type, {hiValue, shift}, kShl,
                             /*isSigned=*/false);
    Value wide = elementwise(builder, loc, type, {high, loValue}, kOr,
                             /*isSigned=*/false);
    op.getResult().replaceAllUsesWith(wide);
    op.erase();
  }

  void lowerRng(shlo::RngBitGeneratorOp op) {
    auto stateType = cast<RankedTensorType>(op.getInitialState().getType());
    auto outType = cast<RankedTensorType>(op.getOutput().getType());
    auto elementType = dyn_cast<IntegerType>(outType.getElementType());
    if (!stateType.hasStaticShape() || !outType.hasStaticShape()) {
      op.emitOpError("with a dynamic shape isn't supported");
      return;
    }
    // Two words fill the key and the counter beside the element index. A
    // third word could only change the bits by aliasing another state.
    if (!isU64(stateType) || stateType.getRank() != 1 ||
        stateType.getDimSize(0) != 2) {
      op.emitOpError("needs a state of two unsigned 64-bit integers");
      return;
    }
    if (!elementType || !elementType.isUnsigned() ||
        elementType.getWidth() > 64) {
      op.emitOpError("generates unsigned integers of up to 64 bits, not ")
          << outType.getElementType();
      return;
    }
    if (outType.getNumElements() >= (int64_t{1} << 32)) {
      op.emitOpError("generates fewer than 2^32 elements");
      return;
    }
    OpBuilder builder(op);
    Location loc = op.getLoc();
    Value state = op.getInitialState();
    Value bits;
    if (outType.getNumElements() == 0) {
      bits = builder.create<shlo::ConstantOp>(
          loc, DenseElementsAttr::get(outType, ArrayRef<APInt>{}));
    } else {
      SmallVector<int64_t> shape(outType.getShape());
      if (shape.empty()) {
        shape.push_back(1);
      }
      auto bitsType = RankedTensorType::get(shape, u32Type(op.getContext()));
      auto rng = builder.create<ttir::RngBitGeneratorOp>(
          loc, stateType, bitsType, state,
          builder.getBoolAttr(op.getRngAlgorithm() ==
                              shlo::RngAlgorithm::PHILOX));
      state = rng.getOutputState();
      bits = rng.getOutput();
      if (outType.getRank() == 0) {
        bits = builder.create<shlo::ReshapeOp>(
            loc, RankedTensorType::get({}, u32Type(op.getContext())), bits);
      }
      if (elementType.getWidth() == 64) {
        bits = elementwise(builder, loc, outType, {bits}, kCopy,
                           /*isSigned=*/false);
      } else if (elementType.getWidth() < 32) {
        bits = builder.create<shlo::ConvertOp>(loc, outType, bits);
      }
    }
    op.getOutputState().replaceAllUsesWith(state);
    op.getOutput().replaceAllUsesWith(bits);
    op.erase();
  }

  // With constant start indices: a where of the update's window, whose view
  // of the update starts before it (negative offset) outside the window.
  bool lowerDynamicUpdateSlice(shlo::DynamicUpdateSliceOp op) {
    auto type = cast<RankedTensorType>(op.getType());
    auto updateType = cast<RankedTensorType>(op.getUpdate().getType());
    if (!isU64(type) || !type.hasStaticShape() || type.getRank() > kMaxRank) {
      return false;
    }
    SmallVector<int64_t> starts;
    for (Value index : op.getStartIndices()) {
      DenseIntElementsAttr attr;
      if (!matchPattern(index, m_Constant(&attr))) {
        return false;
      }
      // Clamped like stablehlo.dynamic_update_slice.
      int64_t start = (*attr.getValues<APInt>().begin()).getSExtValue();
      const int64_t dim = starts.size();
      start = std::clamp<int64_t>(start, 0,
                                  type.getDimSize(dim) -
                                      updateType.getDimSize(dim));
      starts.push_back(start);
    }
    OpBuilder builder(op);
    Location loc = op.getLoc();
    ArrayRef<int64_t> shape = type.getShape();
    SmallVector<int64_t> outStrides = contiguousStrides(shape);
    SmallVector<int64_t> updateStrides =
        contiguousStrides(updateType.getShape());
    // The window mask.
    SmallVector<bool> mask(type.getNumElements(), false);
    for (int64_t i = 0; i < type.getNumElements(); ++i) {
      bool inside = true;
      for (size_t k = 0; k < shape.size(); ++k) {
        const int64_t coord = i / outStrides[k] % shape[k];
        inside &= coord >= starts[k] &&
                  coord < starts[k] + updateType.getDimSize(k);
      }
      mask[i] = inside;
    }
    auto maskType = withElement(type, builder.getI1Type());
    Value maskValue = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(maskType, mask));
    int64_t updateOffset = 0;
    for (size_t k = 0; k < shape.size(); ++k) {
      updateOffset -= starts[k] * updateStrides[k];
    }
    SmallVector<int64_t> offsets = {0, updateOffset, 0};
    SmallVector<int64_t> strides(outStrides);
    strides.append(updateStrides.begin(), updateStrides.end());
    strides.append(outStrides.begin(), outStrides.end());
    Value result = builder.create<ttir::WideIntOp>(
        loc, type, ValueRange{maskValue, op.getUpdate(), op.getOperand()},
        kWhere, /*is_signed=*/false, offsets, strides);
    op.getResult().replaceAllUsesWith(result);
    op.erase();
    return true;
  }

  // uint64 [..] <-> uint32 [.., 2] (low word first), as the bytes lie.
  bool lowerBitcast(shlo::BitcastConvertOp op) {
    auto inType = cast<RankedTensorType>(op.getOperand().getType());
    auto outType = cast<RankedTensorType>(op.getType());
    auto isU32 = [](RankedTensorType t) {
      auto i = dyn_cast<IntegerType>(t.getElementType());
      return i && i.getWidth() == 32;
    };
    OpBuilder builder(op);
    Location loc = op.getLoc();
    if (isU64(inType) && isU32(outType) &&
        outType.getRank() == inType.getRank() + 1 &&
        outType.getShape().back() == 2) {
      auto halfType = withElement(inType, outType.getElementType());
      Value lo = elementwise(builder, loc, halfType, {op.getOperand()}, kCopy,
                             /*isSigned=*/false);
      Value thirtyTwo = builder.create<shlo::ConstantOp>(
          loc, DenseElementsAttr::get(withElement(inType, u32Type(op.getContext())),
                                      APInt(32, 32)));
      Value hi = elementwise(builder, loc, halfType, {op.getOperand(), thirtyTwo},
                             kShr, /*isSigned=*/false);
      SmallVector<int64_t> columnShape(inType.getShape());
      columnShape.push_back(1);
      auto columnType = RankedTensorType::get(columnShape, outType.getElementType());
      Value loColumn = builder.create<shlo::ReshapeOp>(loc, columnType, lo);
      Value hiColumn = builder.create<shlo::ReshapeOp>(loc, columnType, hi);
      Value result = builder.create<shlo::ConcatenateOp>(
          loc, outType, ValueRange{loColumn, hiColumn}, inType.getRank());
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      return true;
    }
    // uint64 <-> int64 and float64 (which the device holds as float32), shape
    // for shape.
    if (inType.getShape() == outType.getShape() &&
        (isU64(inType) || isU64(outType))) {
      Type other = isU64(inType) ? outType.getElementType()
                                 : inType.getElementType();
      auto otherInt = dyn_cast<IntegerType>(other);
      int32_t opcode;
      bool isSigned = false;
      if (other.isF64()) {
        opcode = isU64(inType) ? kBitcastToFloat64 : kFloat64Bits;
      } else if (otherInt && otherInt.getWidth() == 64) {
        opcode = kCopy;
        isSigned = !isU64(inType);  // int64 holds 32 bits on device
      } else {
        return false;
      }
      Value result = elementwise(builder, loc, outType, {op.getOperand()},
                                 opcode, isSigned);
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      return true;
    }
    if (isU32(inType) && isU64(outType) &&
        inType.getRank() == outType.getRank() + 1 &&
        inType.getShape().back() == 2) {
      SmallVector<int64_t> pairStrides = contiguousStrides(outType.getShape());
      for (int64_t &stride : pairStrides) {
        stride *= 2;
      }
      SmallVector<int64_t> twoViews(pairStrides);
      twoViews.append(pairStrides.begin(), pairStrides.end());
      SmallVector<int64_t> identity = contiguousStrides(outType.getShape());
      Value thirtyTwo = builder.create<shlo::ConstantOp>(
          loc, DenseElementsAttr::get(withElement(outType, u32Type(op.getContext())),
                                      APInt(32, 32)));
      SmallVector<int64_t> shlStrides(pairStrides);
      shlStrides.append(identity.begin(), identity.end());
      Value high = builder.create<ttir::WideIntOp>(
          loc, outType, ValueRange{op.getOperand(), thirtyTwo}, kShl,
          /*is_signed=*/false, SmallVector<int64_t>{1, 0}, shlStrides);
      SmallVector<int64_t> orStrides(identity);
      orStrides.append(pairStrides.begin(), pairStrides.end());
      Value result = builder.create<ttir::WideIntOp>(
          loc, outType, ValueRange{high, op.getOperand()}, kOr,
          /*is_signed=*/false, SmallVector<int64_t>{0, 0}, orStrides);
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      return true;
    }
    return false;
  }

  // An element-wise op or view: wide_int, unsigned.
  void lowerElementwise(Operation *op) {
    OpBuilder builder(op);
    int32_t opcode = kCopy;
    if (auto code = binaryOpcode(op)) {
      opcode = *code;
    } else if (auto code = unaryOpcode(op)) {
      opcode = *code;
    } else if (isa<shlo::SelectOp>(op)) {
      opcode = kWhere;
    } else if (isa<shlo::ClampOp>(op)) {
      opcode = kClamp;
    }
    bool isSigned = false;
    if (auto compare = dyn_cast<shlo::CompareOp>(op)) {
      isSigned = compare.getCompareType() == shlo::ComparisonType::SIGNED;
    }
    auto resultType = cast<RankedTensorType>(op->getResult(0).getType());
    ArrayRef<int64_t> outShape = resultType.getShape();
    SmallVector<int64_t> offsets;
    SmallVector<int64_t> strides;
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      auto operandType = cast<RankedTensorType>(op->getOperand(i).getType());
      SmallVector<int64_t> inStrides = contiguousStrides(operandType.getShape());
      SmallVector<int64_t> s(outShape.size(), 0);
      int64_t offset = 0;
      if (operandType.getRank() == 0) {
        // broadcast scalar
      } else if (isa<shlo::ReshapeOp>(op)) {
        s = contiguousStrides(outShape);
      } else if (auto broadcast = dyn_cast<shlo::BroadcastInDimOp>(op)) {
        for (auto [inDim, outDim] :
             llvm::enumerate(broadcast.getBroadcastDimensions())) {
          if (operandType.getDimSize(inDim) == outShape[outDim]) {
            s[outDim] = inStrides[inDim];
          }
        }
      } else if (auto transpose = dyn_cast<shlo::TransposeOp>(op)) {
        for (auto [outDim, inDim] : llvm::enumerate(transpose.getPermutation())) {
          s[outDim] = inStrides[inDim];
        }
      } else if (auto slice = dyn_cast<shlo::SliceOp>(op)) {
        for (size_t k = 0; k < outShape.size(); ++k) {
          offset += slice.getStartIndices()[k] * inStrides[k];
          s[k] = slice.getStrides()[k] * inStrides[k];
        }
      } else {
        s = contiguousStrides(outShape);
      }
      offsets.push_back(offset);
      strides.append(s.begin(), s.end());
    }
    Value result = builder.create<ttir::WideIntOp>(
        op->getLoc(), resultType, op->getOperands(), opcode, isSigned, offsets,
        strides);
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
  }

  // Any other op runs on the low words, as before: uint64 operands narrow to
  // uint32 and uint64 results widen back (zero-extended).
  // Data movement on uint64 (dynamic slices and updates, gathers,
  // concatenation, padding, reversal) runs on the low and the high words,
  // which wide_int joins again. Index operands take their low words.
  bool lowerHalves(Operation *op) {
    if (op->getNumResults() != 1 || op->getNumRegions() != 0 ||
        !isU64(op->getResult(0).getType())) {
      return false;
    }
    unsigned dataOperands = 0;
    if (isa<shlo::DynamicUpdateSliceOp, shlo::PadOp>(op)) {
      dataOperands = 2;
    } else if (isa<shlo::DynamicSliceOp, shlo::GatherOp, shlo::ReverseOp>(
                   op)) {
      dataOperands = 1;
    } else if (isa<shlo::ConcatenateOp, shlo::AllGatherOp, shlo::AllToAllOp,
                   shlo::CollectivePermuteOp>(op)) {
      dataOperands = op->getNumOperands();
    } else {
      return false;
    }
    for (unsigned i = 0; i < dataOperands; ++i) {
      if (!isU64(op->getOperand(i).getType())) {
        return false;
      }
    }
    OpBuilder builder(op);
    Location loc = op->getLoc();
    MLIRContext *ctx = op->getContext();
    Value thirtyTwo = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(RankedTensorType::get({}, u32Type(ctx)),
                                    APInt(32, 32)));
    SmallVector<Value> lo, hi;
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      Value v = op->getOperand(i);
      if (!isU64(v.getType())) {
        lo.push_back(v);
        hi.push_back(v);
        continue;
      }
      Type half = withElement(v.getType(), u32Type(ctx));
      Value low = elementwise(builder, loc, half, {v}, kCopy,
                              /*isSigned=*/false);
      lo.push_back(low);
      hi.push_back(i < dataOperands
                       ? elementwise(builder, loc, half, {v, thirtyTwo}, kShr,
                                     /*isSigned=*/false)
                       : low);
    }
    Type wideType = op->getResult(0).getType();
    Type halfType = withElement(wideType, u32Type(ctx));
    auto onHalf = [&](ArrayRef<Value> operands) {
      Operation *clone = builder.clone(*op);
      clone->setOperands(operands);
      clone->getResult(0).setType(halfType);
      return clone->getResult(0);
    };
    Value loResult = onHalf(lo);
    Value hiResult = onHalf(hi);
    Value high = elementwise(builder, loc, wideType, {hiResult, thirtyTwo},
                             kShl, /*isSigned=*/false);
    Value result = elementwise(builder, loc, wideType, {high, loResult}, kOr,
                               /*isSigned=*/false);
    op->getResult(0).replaceAllUsesWith(result);
    op->erase();
    return true;
  }

  // Shardy's composites (all_slice, all_gather, reshard) only move data: they
  // run on the low and the high words, with a 32-bit copy of their
  // decomposition. Other composites on uint64 keep their types.
  void lowerComposite(shlo::CompositeOp op) {
    auto decomposition = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        op, op.getDecompositionAttr());
    if (!op.getName().starts_with("sdy.") || !decomposition ||
        op->getNumResults() != op->getNumOperands()) {
      op->emitWarning("libtt: uint64 composite keeps its types");
      return;
    }
    bool constants = false;
    decomposition.walk([&](shlo::ConstantOp constant) {
      constants |= isU64(constant.getType());
    });
    if (constants) {
      op->emitWarning("libtt: uint64 composite keeps its types");
      return;
    }
    MLIRContext *ctx = op->getContext();
    Type u32 = u32Type(ctx);
    // The 32-bit decomposition, once per decomposition.
    std::string name = (decomposition.getSymName() + "_libtt_u32").str();
    auto module = op->getParentOfType<ModuleOp>();
    auto half = module.lookupSymbol<func::FuncOp>(name);
    if (!half) {
      OpBuilder moduleBuilder(decomposition);
      moduleBuilder.setInsertionPointAfter(decomposition);
      half = cast<func::FuncOp>(moduleBuilder.clone(*decomposition));
      half.setSymName(name);
      half.walk([&](Block *block) {
        for (BlockArgument arg : block->getArguments()) {
          if (isU64(arg.getType())) {
            arg.setType(withElement(arg.getType(), u32));
          }
        }
      });
      half.walk([&](Operation *inner) {
        for (OpResult result : inner->getResults()) {
          if (isU64(result.getType())) {
            result.setType(withElement(result.getType(), u32));
          }
        }
      });
      SmallVector<Type> results;
      for (Type t : half.getFunctionType().getResults()) {
        results.push_back(isU64(t) ? withElement(t, u32) : t);
      }
      half.setFunctionType(FunctionType::get(
          ctx, half.getBody().front().getArgumentTypes(), results));
    }
    OpBuilder builder(op);
    Location loc = op.getLoc();
    Value thirtyTwo = builder.create<shlo::ConstantOp>(
        loc, DenseElementsAttr::get(RankedTensorType::get({}, u32),
                                    APInt(32, 32)));
    SmallVector<Value> lo, hi;
    for (Value v : op->getOperands()) {
      if (!isU64(v.getType())) {
        lo.push_back(v);
        hi.push_back(v);
        continue;
      }
      Type halfType = withElement(v.getType(), u32);
      lo.push_back(elementwise(builder, loc, halfType, {v}, kCopy,
                               /*isSigned=*/false));
      hi.push_back(elementwise(builder, loc, halfType, {v, thirtyTwo}, kShr,
                               /*isSigned=*/false));
    }
    auto onHalf = [&](ArrayRef<Value> operands) {
      auto clone = cast<shlo::CompositeOp>(builder.clone(*op));
      clone->setOperands(operands);
      clone.setDecomposition(name);
      for (OpResult result : clone->getResults()) {
        if (isU64(result.getType())) {
          result.setType(withElement(result.getType(), u32));
        }
      }
      return clone;
    };
    Operation *loOp = onHalf(lo);
    Operation *hiOp = onHalf(hi);
    for (unsigned j = 0; j < op->getNumResults(); ++j) {
      Value result = op->getResult(j);
      if (!isU64(result.getType())) {
        result.replaceAllUsesWith(loOp->getResult(j));
        continue;
      }
      Value high = elementwise(builder, loc, result.getType(),
                               {hiOp->getResult(j), thirtyTwo}, kShl,
                               /*isSigned=*/false);
      result.replaceAllUsesWith(elementwise(builder, loc, result.getType(),
                                            {high, loOp->getResult(j)}, kOr,
                                            /*isSigned=*/false));
    }
    op->erase();
  }

  // Any other op on uint64 gets the low words, and its uint64 results are
  // their zero extension. The bodies of ops with regions (sort comparators,
  // reductions) take the 32-bit types with them.
  void lowerLowWord(Operation *op) {
    if (op->getNumRegions() != 0) {
      bool constants = false;
      for (Region &region : op->getRegions()) {
        region.walk([&](shlo::ConstantOp constant) {
          constants |= isU64(constant.getType());
        });
      }
      if (constants) {
        op->emitWarning("libtt: uint64 operation with uint64 constants in "
                        "its regions keeps its types");
        return;
      }
      Type u32 = u32Type(op->getContext());
      for (Region &region : op->getRegions()) {
        region.walk([&](Block *block) {
          for (BlockArgument arg : block->getArguments()) {
            if (isU64(arg.getType())) {
              arg.setType(withElement(arg.getType(), u32));
            }
          }
        });
        region.walk([&](Operation *inner) {
          for (OpResult result : inner->getResults()) {
            if (isU64(result.getType())) {
              result.setType(withElement(result.getType(), u32));
            }
          }
        });
      }
    }
    OpBuilder builder(op);
    for (OpOperand &operand : op->getOpOperands()) {
      Type type = operand.get().getType();
      if (!isU64(type)) {
        continue;
      }
      Value narrow = elementwise(builder, op->getLoc(),
                                 withElement(type, u32Type(op->getContext())),
                                 {operand.get()}, kCopy, /*isSigned=*/false);
      operand.set(narrow);
    }
    builder.setInsertionPointAfter(op);
    for (OpResult result : op->getResults()) {
      Type type = result.getType();
      if (!isU64(type)) {
        continue;
      }
      result.setType(withElement(type, u32Type(op->getContext())));
      Value wide = elementwise(builder, op->getLoc(), type, {result}, kCopy,
                               /*isSigned=*/false);
      result.replaceAllUsesExcept(wide, wide.getDefiningOp());
    }
  }

  func::FuncOp func;
};

class StableHLOWideIntegersPass
    : public PassWrapper<StableHLOWideIntegersPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StableHLOWideIntegersPass)

  StringRef getArgument() const final { return "stablehlo-wide-integers"; }
  StringRef getDescription() const final {
    return "Exact 64-bit integers (ttir.wide_int) where values need them.";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ttir::TTIRDialect, func::FuncDialect,
                    shlo::StablehloDialect>();
  }

  void runOnOperation() override {
    // LIBTT_WIDE_INTEGERS=0 keeps every signless 64-bit integer at 32 bits on
    // device (uint64 stays native: its RNG state needs all 64 bits).
    const char *value = std::getenv("LIBTT_WIDE_INTEGERS");
    const bool wideSigned = !(value && std::string(value) == "0");
    SmallVector<func::FuncOp> funcs;
    getOperation().walk([&](func::FuncOp func) {
      if (!func.isExternal()) {
        funcs.push_back(func);
      }
    });
    // Shardy's composite decompositions follow their composites (a 32-bit
    // copy for the uint64 ones) rather than being lowered on their own.
    llvm::DenseSet<StringRef> decompositions;
    getOperation().walk([&](shlo::CompositeOp composite) {
      if (composite.getName().starts_with("sdy.")) {
        decompositions.insert(composite.getDecomposition());
      }
    });
    for (func::FuncOp func : funcs) {
      if (decompositions.contains(func.getSymName())) {
        continue;
      }
      if (wideSigned) {
        WideIntegers(func).run();
      }
      UInt64Lowering(func).run();
    }
    // LIBTT_WIDE_INTEGERS_REPORT=1 prints, per function, the ops that run on
    // 64-bit integers (each a wide_int program) and its 64-bit arguments and
    // results, to find them on hot paths.
    const char *report = std::getenv("LIBTT_WIDE_INTEGERS_REPORT");
    if (report && std::string(report) == "1") {
      for (func::FuncOp func : funcs) {
        unsigned wideArgs = 0;
        unsigned wideResults = 0;
        for (Type t : func.getArgumentTypes()) {
          wideArgs += is64BitInteger(t);
        }
        for (Type t : func.getResultTypes()) {
          wideResults += is64BitInteger(t);
        }
        std::map<std::pair<int32_t, bool>, unsigned> counts;
        unsigned total = 0;
        func.walk([&](ttir::WideIntOp op) {
          ++counts[{static_cast<int32_t>(op.getOpcode()), op.getIsSigned()}];
          ++total;
        });
        if (total == 0 && wideArgs == 0 && wideResults == 0) {
          continue;
        }
        llvm::errs() << "libtt wide integers: @" << func.getSymName() << ": "
                     << total << " wide_int ops (";
        bool first = true;
        for (auto &[key, n] : counts) {
          llvm::errs() << (first ? "" : ", ") << "op " << key.first
                       << (key.second ? "" : "u") << " x" << n;
          first = false;
        }
        llvm::errs() << "), " << wideArgs << " 64-bit args, " << wideResults
                     << " 64-bit results\n";
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createStableHLOWideIntegersPass() {
  return std::make_unique<StableHLOWideIntegersPass>();
}

} // namespace mlir::tt::stablehlo
