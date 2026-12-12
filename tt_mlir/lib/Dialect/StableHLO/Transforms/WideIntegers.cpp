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

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttnn/operations/experimental/wide_int/wide_int_op.hpp"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::tt::stablehlo {
namespace {

namespace shlo = ::mlir::stablehlo;

using Opcode = ::ttnn::experimental::WideIntOp;

using ::ttnn::experimental::kWideIntMaxRank;

enum Demand : uint8_t { kNone = 0, kLow = 1, kAll = 2 };

bool isNarrowI64(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.getElementType().isSignlessInteger(64);
}

bool isU64(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && tensor.getElementType().isUnsignedInteger(64);
}

RankedTensorType withElement(Type type, Type element) {
  auto tensor = cast<RankedTensorType>(type);
  return RankedTensorType::get(tensor.getShape(), element,
                               tensor.getEncoding());
}

RankedTensorType toWide(Type type) {
  return withElement(
      type, IntegerType::get(type.getContext(), 64, IntegerType::Signed));
}

// Element types wide_int reads and writes (after TT-MLIR's normalization).
bool kernelType(Type type) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  if (!tensor || !tensor.hasStaticShape() ||
      tensor.getRank() > kWideIntMaxRank) {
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
  return tensor && (tensor.getElementType().isSignedInteger(64) ||
                    tensor.getElementType().isUnsignedInteger(64));
}

bool fitsInt32(const APInt &value) { return value.getSignificantBits() <= 32; }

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

bool isView(Operation *op) {
  return isa<shlo::ReshapeOp, shlo::BroadcastInDimOp, shlo::TransposeOp,
             shlo::SliceOp>(op);
}

Type u32Type(MLIRContext *ctx) {
  return IntegerType::get(ctx, 32, IntegerType::Unsigned);
}

// A wide_int op whose inputs all read the identity view of the result's shape.
Value elementwise(OpBuilder &builder, Location loc, Type resultType,
                  ValueRange inputs, Opcode opcode, bool isSigned) {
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
  return builder.create<ttir::WideIntOp>(loc, resultType, inputs,
                                         static_cast<int32_t>(opcode), isSigned,
                                         offsets, strides);
}

// A single opcode table for both the demand analysis and the two lowerings.
std::optional<Opcode> elementwiseOpcode(Operation *op) {
  if (op->getNumResults() != 1 || !kernelType(op->getResult(0).getType()) ||
      !llvm::all_of(op->getOperandTypes(), kernelType)) {
    return std::nullopt;
  }
  if (isView(op) || isa<shlo::ConvertOp>(op)) {
    return Opcode::Copy;
  }
  if (auto bitcast = dyn_cast<shlo::BitcastConvertOp>(op)) {
    // Changing just the signedness preserves every bit.
    Type in = bitcast.getOperand().getType();
    Type out = bitcast.getType();
    if ((isNarrowI64(in) && isU64(out)) || (isU64(in) && isNarrowI64(out))) {
      return Opcode::Copy;
    }
  }
  if (auto compare = dyn_cast<shlo::CompareOp>(op)) {
    switch (compare.getComparisonDirection()) {
    case shlo::ComparisonDirection::EQ:
      return Opcode::Eq;
    case shlo::ComparisonDirection::NE:
      return Opcode::Ne;
    case shlo::ComparisonDirection::LT:
      return Opcode::Lt;
    case shlo::ComparisonDirection::LE:
      return Opcode::Le;
    case shlo::ComparisonDirection::GT:
      return Opcode::Gt;
    case shlo::ComparisonDirection::GE:
      return Opcode::Ge;
    }
  }
  return llvm::TypeSwitch<Operation *, std::optional<Opcode>>(op)
      .Case<shlo::NegOp>([](auto) { return Opcode::Neg; })
      .Case<shlo::NotOp>([](auto) { return Opcode::BitwiseNot; })
      .Case<shlo::AbsOp>([](auto) { return Opcode::Abs; })
      .Case<shlo::SignOp>([](auto) { return Opcode::Sign; })
      .Case<shlo::AddOp>([](auto) { return Opcode::Add; })
      .Case<shlo::SubtractOp>([](auto) { return Opcode::Sub; })
      .Case<shlo::MulOp>([](auto) { return Opcode::Mul; })
      .Case<shlo::DivOp>([](auto) { return Opcode::Div; })
      .Case<shlo::RemOp>([](auto) { return Opcode::Rem; })
      .Case<shlo::AndOp>([](auto) { return Opcode::BitwiseAnd; })
      .Case<shlo::OrOp>([](auto) { return Opcode::BitwiseOr; })
      .Case<shlo::XorOp>([](auto) { return Opcode::BitwiseXor; })
      .Case<shlo::ShiftLeftOp>([](auto) { return Opcode::ShiftLeft; })
      .Case<shlo::ShiftRightArithmeticOp>(
          [](auto) { return Opcode::ShiftRightArithmetic; })
      .Case<shlo::ShiftRightLogicalOp>(
          [](auto) { return Opcode::ShiftRightLogical; })
      .Case<shlo::MinOp>([](auto) { return Opcode::Min; })
      .Case<shlo::MaxOp>([](auto) { return Opcode::Max; })
      .Case<shlo::SelectOp>([](auto) { return Opcode::Where; })
      .Case<shlo::ClampOp>([](auto) { return Opcode::Clamp; })
      .Default(std::optional<Opcode>{});
}

Value lowerElementwise(Operation *op, Type resultType, ValueRange inputs,
                       Opcode opcode, bool isSigned) {
  OpBuilder builder(op);
  if (auto compare = dyn_cast<shlo::CompareOp>(op)) {
    if (compare.getCompareType() == shlo::ComparisonType::UNSIGNED) {
      isSigned = false;
    } else if (compare.getCompareType() == shlo::ComparisonType::SIGNED) {
      isSigned = true;
    }
  }
  if (!isa<shlo::BroadcastInDimOp, shlo::TransposeOp, shlo::SliceOp>(op)) {
    // Reshapes also read the input in contiguous order.
    return elementwise(builder, op->getLoc(), resultType, inputs, opcode,
                       isSigned);
  }
  auto input = cast<RankedTensorType>(inputs.front().getType());
  auto shape = cast<RankedTensorType>(resultType).getShape();
  auto inStrides = contiguousStrides(input.getShape());
  SmallVector<int64_t> strides(shape.size(), 0);
  int64_t offset = 0;
  if (auto broadcast = dyn_cast<shlo::BroadcastInDimOp>(op)) {
    for (auto [inDim, outDim] :
         llvm::enumerate(broadcast.getBroadcastDimensions())) {
      if (input.getDimSize(inDim) == shape[outDim]) {
        strides[outDim] = inStrides[inDim];
      }
    }
  } else if (auto transpose = dyn_cast<shlo::TransposeOp>(op)) {
    for (auto [outDim, inDim] : llvm::enumerate(transpose.getPermutation())) {
      strides[outDim] = inStrides[inDim];
    }
  } else {
    auto slice = cast<shlo::SliceOp>(op);
    for (size_t k = 0; k < shape.size(); ++k) {
      offset += slice.getStartIndices()[k] * inStrides[k];
      strides[k] = slice.getStrides()[k] * inStrides[k];
    }
  }
  return builder.create<ttir::WideIntOp>(op->getLoc(), resultType, inputs,
                                         static_cast<int32_t>(opcode), isSigned,
                                         ArrayRef<int64_t>{offset}, strides);
}

// JAX integer % protects a zero divisor, takes a truncating remainder,
// then adds the divisor if the nonzero remainder has the wrong sign.
// Recognize the entire expression, including a broadcast of the divisor.
// A plain stablehlo.remainder has different semantics and stays a Rem.
Value tryLowerModulo(shlo::SelectOp select, Type resultType) {
  auto rem = select.getOnFalse().getDefiningOp<shlo::RemOp>();
  auto add = select.getOnTrue().getDefiningOp<shlo::AddOp>();
  auto both = select.getPred().getDefiningOp<shlo::AndOp>();
  if (!rem || !add || !both || add.getLhs() != rem.getResult()) {
    return {};
  }

  using Dir = shlo::ComparisonDirection;
  auto stripBroadcast = [](Value value) -> Value {
    if (auto b = value.getDefiningOp<shlo::BroadcastInDimOp>()) {
      return b.getOperand();
    }
    return value;
  };
  auto comparesToZero = [&](Value pred, Value x, Dir dir) {
    auto cmp = pred.getDefiningOp<shlo::CompareOp>();
    return cmp && cmp.getComparisonDirection() == dir && cmp.getLhs() == x &&
           (dir != Dir::LT ||
            cmp.getCompareType() == shlo::ComparisonType::SIGNED) &&
           matchPattern(stripBroadcast(cmp.getRhs()), m_Zero());
  };
  // Leave a shared remainder alone to avoid computing the division twice.
  // Its four uses here are two comparisons, the addition and the select.
  auto signs = both.getLhs().getDefiningOp<shlo::CompareOp>();
  if (!signs || signs.getComparisonDirection() != Dir::NE ||
      !comparesToZero(both.getRhs(), rem, Dir::NE) ||
      !comparesToZero(signs.getLhs(), rem, Dir::LT) ||
      !rem.getResult().hasNUses(4)) {
    return {};
  }

  // The add, remainder and sign test must all use the same divisor
  // with the same broadcast dimensions.
  auto broadcast = rem.getRhs().getDefiningOp<shlo::BroadcastInDimOp>();
  auto sameBroadcast = [&](Value value) -> Value {
    if (!broadcast) {
      return value;
    }
    auto b = value.getDefiningOp<shlo::BroadcastInDimOp>();
    if (!b ||
        b.getBroadcastDimensions() != broadcast.getBroadcastDimensions()) {
      return {};
    }
    return b.getOperand();
  };
  Value divisor = stripBroadcast(rem.getRhs());
  Value sign = sameBroadcast(signs.getRhs());
  auto guard = divisor.getDefiningOp<shlo::SelectOp>();
  if (!guard || !sign || sameBroadcast(add.getRhs()) != divisor ||
      !comparesToZero(sign, divisor, Dir::LT) ||
      !comparesToZero(guard.getPred(), guard.getOnFalse(), Dir::EQ) ||
      !matchPattern(stripBroadcast(guard.getOnTrue()), m_One())) {
    return {};
  }

  Value rhs = guard.getOnFalse();
  // elementwise already broadcasts a scalar with zero strides.
  if (broadcast && !broadcast.getBroadcastDimensions().empty()) {
    rhs = lowerElementwise(broadcast, toWide(broadcast.getType()), {rhs},
                           Opcode::Copy, true);
  }
  OpBuilder builder(select);
  return elementwise(builder, select.getLoc(), resultType, {rem.getLhs(), rhs},
                     Opcode::Mod, true);
}

// A splat would become a ttnn.full, which has no 64-bit kernel. Split the
// constant into 32-bit words. mapValues keeps splats compact on the host.
Value lowerConstant(shlo::ConstantOp op, Type resultType, bool isSigned) {
  OpBuilder builder(op);
  auto attr = cast<DenseIntElementsAttr>(op.getValue());
  Type u32 = u32Type(op.getContext());
  auto word = [&](Type type, unsigned offset) -> Value {
    return builder.create<shlo::ConstantOp>(
        op.getLoc(), attr.mapValues(type, [=](const APInt &v) {
          return v.extractBits(32, offset);
        }));
  };
  Value lo = word(u32, 0);
  Value hi = word(isSigned ? builder.getI32Type() : u32, 32);
  return elementwise(builder, op.getLoc(), resultType, {lo, hi},
                     Opcode::JoinWords, isSigned);
}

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
  if (isa<shlo::ConcatenateOp>(op) ||
      (isU64(op->getResult(0).getType()) &&
       isa<shlo::AllGatherOp, shlo::AllToAllOp, shlo::CollectivePermuteOp>(
           op))) {
    return op->getNumOperands();
  }
  return std::nullopt;
}

// What the op needs of operand `index`'s bits, given what its results need.
Demand operandDemand(Operation *op, unsigned index, Demand resultDemand) {
  if (isa<shlo::AddOp, shlo::SubtractOp, shlo::MulOp, shlo::AndOp, shlo::OrOp,
          shlo::XorOp, shlo::NotOp, shlo::NegOp>(op)) {
    return resultDemand;
  }
  if (isa<shlo::ShiftLeftOp>(op)) {
    return index == 0 ? resultDemand : (resultDemand == kNone ? kNone : kAll);
  }
  if (isView(op) || isa<shlo::SelectOp>(op)) {
    return resultDemand;
  }
  if (auto data = halvesDataOperands(op)) {
    return index < *data ? resultDemand : kLow;
  }
  if (auto convert = dyn_cast<shlo::ConvertOp>(op)) {
    auto resultType = cast<RankedTensorType>(convert.getType());
    if (auto intType = dyn_cast<IntegerType>(resultType.getElementType())) {
      if (intType.getWidth() == 64) {
        // Demand tracks only signless values. A ui64 result is always wide.
        return intType.isUnsigned() ? kAll : resultDemand;
      }
      if (intType.getWidth() > 1) {
        return kLow;
      }
    }
    return kAll;
  }
  return kAll;
}

// Run the same data movement on each word, with identical indices. The
// high word of a narrow signed input comes from its sign extension.
Value moveHalves(Operation *op, Type resultType, ValueRange inputs,
                 unsigned dataOperands) {
  OpBuilder builder(op);
  Location loc = op->getLoc();
  const bool isSigned = !isU64(resultType);
  Type u32 = u32Type(op->getContext());
  Type highType = isSigned ? builder.getI32Type() : u32;
  SmallVector<Value> lo, hi;
  for (auto [i, v] : llvm::enumerate(inputs)) {
    if (i >= dataOperands && !isU64(v.getType())) {
      lo.push_back(v);
      hi.push_back(v);
      continue;
    }
    Value low = elementwise(builder, loc, withElement(v.getType(), u32), {v},
                            Opcode::Copy, isSigned);
    lo.push_back(low);
    hi.push_back(i < dataOperands
                     ? elementwise(builder, loc,
                                   withElement(v.getType(), highType), {v},
                                   Opcode::HighWord, isSigned)
                     : low);
  }
  auto onHalf = [&](ArrayRef<Value> operands, Type element) {
    Operation *clone = builder.clone(*op);
    clone->setOperands(operands);
    clone->getResult(0).setType(withElement(resultType, element));
    return clone->getResult(0);
  };
  Value loResult = onHalf(lo, u32);
  Value hiResult = onHalf(hi, highType);
  return elementwise(builder, loc, resultType, {loResult, hiResult},
                     Opcode::JoinWords, isSigned);
}

// Walk straight-line StableHLO in definition order. A shard_map's operands
// precede its body and its results are defined at sdy.return. Other regions
// (sort comparators, reductions, loops) keep their parent op's narrow types.
template <typename Fn>
void walkInScope(func::FuncOp func, Fn visit) {
  func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == func.getOperation()) {
      return WalkResult::advance();
    }
    const bool descend = isManualComputation(op);
    visit(op);
    return descend ? WalkResult::advance() : WalkResult::skip();
  });
}

// Pack the start indices before either integer lowering, so the index vector
// itself can use all 64 bits. The reader clamps the starts on the device.
void lowerUpdateSlice(Operation *op) {
  auto slice = dyn_cast<shlo::DynamicUpdateSliceOp>(op);
  if (!slice || !isU64(slice.getType()) || !kernelType(slice.getType())) {
    return;
  }
  IRRewriter rewriter(op);
  Value update = slice.getUpdate();
  if (update.getType() == slice.getType()) {
    rewriter.replaceOp(op, update);
    return;
  }
  if (cast<RankedTensorType>(update.getType()).getNumElements() == 0) {
    rewriter.replaceOp(op, slice.getOperand());
    return;
  }
  Location loc = op->getLoc();
  auto starts = slice.getStartIndices();
  Value indices = starts.front();
  if (starts.size() > 1) {
    auto type = cast<RankedTensorType>(indices.getType());
    SmallVector<Value> columns;
    for (Value start : starts) {
      columns.push_back(
          rewriter.createOrFold<shlo::ReshapeOp>(loc, type.clone({1}), start));
    }
    indices = rewriter.createOrFold<shlo::ConcatenateOp>(
        loc, type.clone({static_cast<int64_t>(starts.size())}), columns, 0);
  }
  rewriter.replaceOp(op, elementwise(rewriter, loc, slice.getType(),
                                     {slice.getOperand(), update, indices},
                                     Opcode::UpdateSlice, /*isSigned=*/false));
}

class WideIntegers {
public:
  explicit WideIntegers(func::FuncOp func) : func(func) {}

  void run() {
    walkInScope(func, [&](Operation *op) {
      if (llvm::any_of(op->getOperandTypes(), isNarrowI64) ||
          llvm::any_of(op->getResultTypes(), isNarrowI64)) {
        ops.push_back(op);
      }
    });
    computeDemand();
    chooseWide();
    if (!wideValues.empty()) {
      rewrite();
    }
  }

private:
  // Each operand crossing a shard_map boundary feeds the corresponding
  // block argument on entry or the corresponding op result on return.
  static Value forwardedTo(OpOperand &operand) {
    Operation *op = operand.getOwner();
    if (isManualComputation(op)) {
      return manualBody(op).getArgument(operand.getOperandNumber());
    }
    if (isManualReturn(op)) {
      return op->getParentOp()->getResult(operand.getOperandNumber());
    }
    return {};
  }

  void computeDemand() {
    for (Operation *op : llvm::reverse(ops)) {
      const bool supported = capable(op);
      const Demand resultDemand =
          supported ? demand.lookup(op->getResult(0)) : kNone;
      for (OpOperand &operand : op->getOpOperands()) {
        Value v = operand.get();
        if (!isNarrowI64(v.getType())) {
          continue;
        }
        // Unsupported ops (scatter indices, sort keys, dots, custom calls)
        // always take the low word.
        Demand d = kLow;
        if (isa<func::ReturnOp, ttir::WideIntOp>(op)) {
          d = kAll;
        } else if (Value to = forwardedTo(operand)) {
          d = demand.lookup(to);
        } else if (supported) {
          d = operandDemand(op, operand.getOperandNumber(), resultDemand);
        }
        demand[v] = std::max(demand.lookup(v), d);
      }
    }
  }

  bool computeFitsOf(Operation *op) const {
    auto allFit = [&](ValueRange values) {
      for (Value v : values) {
        if (isNarrowI64(v.getType()) && !fits.contains(v)) {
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
      return attr.isSplat() ? fitsInt32(attr.getSplatValue<APInt>())
                            : llvm::all_of(attr.getValues<APInt>(), fitsInt32);
    }
    if (auto convert = dyn_cast<shlo::ConvertOp>(op)) {
      auto inType = cast<RankedTensorType>(convert.getOperand().getType())
                        .getElementType();
      if (auto intType = dyn_cast<IntegerType>(inType)) {
        if (intType.getWidth() == 64) {
          return fits.contains(convert.getOperand());
        }
        return !intType.isUnsigned() || intType.getWidth() <= 16;
      }
      return false;
    }
    if (auto iota = dyn_cast<shlo::IotaOp>(op)) {
      auto type = cast<RankedTensorType>(iota.getType());
      return type.getDimSize(iota.getIotaDimension()) <=
             std::numeric_limits<int32_t>::max();
    }
    if (isView(op) || isa<shlo::ShiftRightArithmeticOp>(op)) {
      return allFit(op->getOperands().take_front(1));
    }
    if (auto data = halvesDataOperands(op)) {
      return allFit(op->getOperands().take_front(*data));
    }
    if (isa<shlo::AndOp, shlo::OrOp, shlo::XorOp, shlo::NotOp, shlo::MinOp,
            shlo::MaxOp, shlo::ClampOp>(op)) {
      return allFit(op->getOperands());
    }
    if (isa<shlo::SelectOp>(op)) {
      return allFit(op->getOperands().drop_front(1));
    }
    if (isa<shlo::RemOp>(op)) {
      Value dividend = op->getOperand(0);
      Value divisor = op->getOperand(1);
      return fits.contains(dividend) || fits.contains(divisor);
    }
    if (isa<shlo::SignOp>(op)) {
      return true;
    }
    return false;
  }

  // Whether wide_int computes `op` (its operand and result types allowing).
  bool capable(Operation *op) const {
    return elementwiseOpcode(op) ||
           (halvesDataOperands(op) && kernelType(op->getResult(0).getType()) &&
            llvm::all_of(op->getOperandTypes(), kernelType));
  }

  // Normalization saturates i64 constants so reduction min/max identities
  // remain identities in i32. Only wrap constants used by low-word arithmetic;
  // follow data movement too, so a broadcast or select cannot hide a reduction
  // identity. A scalar arithmetic constant is usually broadcast first.
  bool hasOnlyWrappingUsers(Value value) const {
    SmallVector<Value> pending{value};
    llvm::DenseSet<Value> visited;
    while (!pending.empty()) {
      Value v = pending.pop_back_val();
      if (!visited.insert(v).second) {
        continue;
      }
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        auto data = halvesDataOperands(user);
        if (isView(user) || isa<shlo::SelectOp>(user) ||
            (isa<shlo::ConvertOp>(user) &&
             isNarrowI64(user->getResult(0).getType())) ||
            (data && use.getOperandNumber() < *data)) {
          pending.push_back(user->getResult(0));
        } else if (data || !capable(user) ||
                   operandDemand(user, use.getOperandNumber(), kLow) != kLow) {
          return false;
        }
      }
    }
    return true;
  }

  // With demand known, a single forward pass suffices for both the range
  // analysis and the choice of wide values. A shard_map only forwards a
  // wide value if its receiving side also needs all the bits.
  void chooseWide() {
    if (isEntry(func)) {
      for (BlockArgument arg : func.getArguments()) {
        if (demand.lookup(arg) == kAll) {
          wideValues.insert(arg);
          carriers.push_back(arg);
        }
      }
    }
    for (Operation *op : ops) {
      if (isManualComputation(op) || isManualReturn(op)) {
        for (OpOperand &operand : op->getOpOperands()) {
          Value to = forwardedTo(operand);
          if (fits.contains(operand.get())) {
            fits.insert(to);
          } else if (wideValues.contains(operand.get()) &&
                     demand.lookup(to) == kAll) {
            wideValues.insert(to);
            carriers.push_back(to);
          }
        }
        continue;
      }
      if (op->getNumResults() != 1) {
        continue;
      }
      Value result = op->getResult(0);
      if (isNarrowI64(result.getType()) && computeFitsOf(op)) {
        fits.insert(result);
      }
      const bool needsWide =
          demand.lookup(result) == kAll && !fits.contains(result);
      if (auto constant = dyn_cast<shlo::ConstantOp>(op)) {
        auto attr = dyn_cast<DenseIntElementsAttr>(constant.getValue());
        if (needsWide && attr) {
          wideValues.insert(result);
          wide.insert(op);
        } else if (attr && demand.lookup(result) == kLow &&
                   !fits.contains(result) && hasOnlyWrappingUsers(result)) {
          constant.setValueAttr(
              attr.mapValues(attr.getElementType(), [](const APInt &v) {
                return v.trunc(32).sext(64);
              }));
        }
        continue;
      }
      if (!capable(op)) {
        continue;
      }
      if (needsWide) {
        wideValues.insert(result);
        wide.insert(op);
      } else if (!halvesDataOperands(op) &&
                 llvm::any_of(op->getOperands(), [&](Value v) {
                   return wideValues.contains(v);
                 })) {
        // E.g. a comparison or remainder can read all 64 bits but produce
        // a narrow result. Narrow data movement just takes the low words.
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
    Value result = elementwise(builder, wideValue.getLoc(), narrowType,
                               {wideValue}, Opcode::Copy, /*isSigned=*/true);
    narrowed[v] = result;
    return result;
  }

  Type resultTypeFor(Value result) const {
    return wideValues.contains(result) ? Type(toWide(result.getType()))
                                       : result.getType();
  }

  void rewriteOp(Operation *op) {
    Value oldResult = op->getResult(0);
    Type resultType = resultTypeFor(oldResult);
    Value newResult;
    if (auto constant = dyn_cast<shlo::ConstantOp>(op)) {
      newResult = lowerConstant(constant, resultType, /*isSigned=*/true);
    } else {
      auto data = halvesDataOperands(op);
      SmallVector<Value> inputs;
      for (auto [i, v] : llvm::enumerate(op->getOperands())) {
        auto it = wideOf.find(v);
        if (it == wideOf.end()) {
          inputs.push_back(v);
        } else if (data && i >= *data) {
          inputs.push_back(narrowOf(v, it->second, v.getType()));
        } else {
          inputs.push_back(it->second);
        }
      }
      newResult = data ? moveHalves(op, resultType, inputs, *data)
                       : lowerElementwise(op, resultType, inputs,
                                          *elementwiseOpcode(op), true);
    }
    replaceResult(oldResult, newResult);
  }

  void replaceResult(Value oldResult, Value newResult) {
    if (wideValues.contains(oldResult)) {
      wideOf[oldResult] = newResult;
    } else {
      oldResult.replaceAllUsesWith(newResult);
    }
  }

  bool takesWide(OpOperand &use) {
    Operation *user = use.getOwner();
    if (isa<func::ReturnOp>(user)) {
      return user->getParentOp() == func.getOperation() && isEntry(func);
    }
    if (Value to = forwardedTo(use)) {
      return wideValues.contains(to);
    }
    return isa<ttir::WideIntOp>(user);
  }

  void rewrite() {
    // Match before rewriting the individual comparisons. The new kernel's
    // operands are updated along with the other wide users below.
    bool fused = false;
    for (Operation *op : ops) {
      auto select = dyn_cast<shlo::SelectOp>(op);
      // An index may need only the low word of a 64-bit remainder.
      if (!select || (!wide.contains(op) &&
                      !wide.contains(select.getOnFalse().getDefiningOp()))) {
        continue;
      }
      Value result = select.getResult();
      if (Value mod = tryLowerModulo(select, resultTypeFor(result))) {
        fused = true;
        replaceResult(result, mod);
        wide.erase(op);
      }
    }

    // Entry arguments that need 64 bits become si64, and so do the shard_map
    // arguments and results that carry wide values.
    for (Value carrier : carriers) {
      wideOf[carrier] = carrier;
    }
    for (Operation *op : ops) {
      if (wide.contains(op)) {
        rewriteOp(op);
      }
    }
    // Retype carriers in place. Rebuilt ops and wide returns keep all the
    // bits. Each other consumer shares a single low-word copy per value.
    for (auto &[oldValue, wideValue] : wideOf) {
      Type narrowType = oldValue.getType();
      if (oldValue == wideValue) {
        oldValue.setType(toWide(narrowType));
      }
      for (OpOperand &use : llvm::make_early_inc_range(oldValue.getUses())) {
        if (!wide.contains(use.getOwner())) {
          use.set(takesWide(use) ? wideValue
                                 : narrowOf(oldValue, wideValue, narrowType));
        }
      }
    }
    for (Operation *op : llvm::reverse(ops)) {
      if (wide.contains(op)) {
        op->erase();
      }
    }
    if (fused) {
      // Drop the old comparisons and broadcasts before folding input views.
      IRRewriter rewriter(func.getContext());
      (void)runRegionDCE(rewriter, func->getRegions());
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

  func::FuncOp func;
  SmallVector<Operation *> ops;
  llvm::DenseMap<Value, Demand> demand;
  llvm::DenseSet<Value> fits;
  // Entry arguments, shard_map arguments and results retyped in place.
  SmallVector<Value> carriers;
  llvm::DenseSet<Value> wideValues;
  llvm::DenseSet<Operation *> wide;
  llvm::DenseMap<Value, Value> wideOf;
  llvm::DenseMap<Value, Value> narrowed;
};

//===----------------------------------------------------------------------===//
// uint64: ttnn UINT64 natively (pcmoritz/libtt#414).
//===----------------------------------------------------------------------===//

class UInt64Lowering {
public:
  explicit UInt64Lowering(func::FuncOp func) : func(func) {}

  void run() {
    SmallVector<Operation *> ops;
    walkInScope(func, [&](Operation *op) {
      if (isa_and_nonnull<shlo::StablehloDialect>(op->getDialect()) &&
          (llvm::any_of(op->getOperandTypes(), isU64) ||
           llvm::any_of(op->getResultTypes(), isU64) ||
           isa<shlo::RngBitGeneratorOp>(op))) {
        ops.push_back(op);
      }
    });
    for (Operation *op : ops) {
      if (auto rng = dyn_cast<shlo::RngBitGeneratorOp>(op)) {
        lowerRng(rng);
        continue;
      }
      if (auto constant = dyn_cast<shlo::ConstantOp>(op)) {
        if (isa<DenseIntElementsAttr>(constant.getValue())) {
          Value result = lowerConstant(constant, constant.getType(),
                                       /*isSigned=*/false);
          constant.getResult().replaceAllUsesWith(result);
          constant.erase();
        }
      } else if (auto bitcast = dyn_cast<shlo::BitcastConvertOp>(op);
                 bitcast && lowerBitcast(bitcast)) {
      } else if (auto opcode = elementwiseOpcode(op)) {
        Value result = lowerElementwise(op, op->getResult(0).getType(),
                                        op->getOperands(), *opcode,
                                        /*isSigned=*/false);
        op->getResult(0).replaceAllUsesWith(result);
        op->erase();
      } else if (auto composite = dyn_cast<shlo::CompositeOp>(op)) {
        lowerComposite(composite);
      } else if (auto data = halvesDataOperands(op);
                 data && isU64(op->getResult(0).getType()) &&
                 llvm::all_of(op->getOperands().take_front(*data),
                              [](Value v) { return isU64(v.getType()); })) {
        Value result = moveHalves(op, op->getResult(0).getType(),
                                  op->getOperands(), *data);
        op->getResult(0).replaceAllUsesWith(result);
        op->erase();
      } else {
        lowerLowWord(op);
      }
    }
  }

private:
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
        bits = elementwise(builder, loc, outType, {bits}, Opcode::Copy,
                           /*isSigned=*/false);
      } else if (elementType.getWidth() < 32) {
        bits = builder.create<shlo::ConvertOp>(loc, outType, bits);
      }
    }
    op.getOutputState().replaceAllUsesWith(state);
    op.getOutput().replaceAllUsesWith(bits);
    op.erase();
  }

  // Bitcasts that change the element width or interpret float64 bits.
  bool lowerBitcast(shlo::BitcastConvertOp op) {
    auto inType = cast<RankedTensorType>(op.getOperand().getType());
    auto outType = cast<RankedTensorType>(op.getType());

    OpBuilder builder(op);
    Location loc = op.getLoc();
    if (isU64(inType) && outType.getElementType().isInteger(32) &&
        outType.getRank() == inType.getRank() + 1 &&
        outType.getShape().back() == 2) {
      auto halfType = withElement(inType, outType.getElementType());
      Value lo =
          elementwise(builder, loc, halfType, {op.getOperand()}, Opcode::Copy,
                      /*isSigned=*/false);
      Value hi = elementwise(builder, loc, halfType, {op.getOperand()},
                             Opcode::HighWord, /*isSigned=*/false);
      SmallVector<int64_t> columnShape(inType.getShape());
      columnShape.push_back(1);
      auto columnType =
          RankedTensorType::get(columnShape, outType.getElementType());
      Value loColumn = builder.create<shlo::ReshapeOp>(loc, columnType, lo);
      Value hiColumn = builder.create<shlo::ReshapeOp>(loc, columnType, hi);
      Value result = builder.create<shlo::ConcatenateOp>(
          loc, outType, ValueRange{loColumn, hiColumn}, inType.getRank());
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      return true;
    }
    // uint64 <-> float64 (which the device holds as float32), shape for shape.
    // Integer signedness changes are handled by elementwiseOpcode.
    if (inType.getShape() == outType.getShape() &&
        (isU64(inType) || isU64(outType))) {
      Type other =
          isU64(inType) ? outType.getElementType() : inType.getElementType();
      Opcode opcode;
      if (other.isF64()) {
        opcode = isU64(inType) ? Opcode::BitcastToFloat64 : Opcode::Float64Bits;
      } else {
        return false;
      }
      Value result = elementwise(builder, loc, outType, {op.getOperand()},
                                 opcode, /*isSigned=*/false);
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      return true;
    }
    if (inType.getElementType().isInteger(32) && isU64(outType) &&
        inType.getRank() == outType.getRank() + 1 &&
        inType.getShape().back() == 2) {
      auto strides = contiguousStrides(outType.getShape());
      for (int64_t &stride : strides) {
        stride *= 2;
      }
      SmallVector<int64_t> views(strides);
      views.append(strides);
      Value result = builder.create<ttir::WideIntOp>(
          loc, outType, ValueRange{op.getOperand(), op.getOperand()},
          static_cast<int32_t>(Opcode::JoinWords), /*is_signed=*/false,
          ArrayRef<int64_t>{0, 1}, views);
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      return true;
    }
    return false;
  }

  static void narrowRegion(Region &region, Type u32) {
    auto narrow = [&](Value v) {
      if (isU64(v.getType())) {
        v.setType(withElement(v.getType(), u32));
      }
    };
    region.walk(
        [&](Block *block) { llvm::for_each(block->getArguments(), narrow); });
    region.walk(
        [&](Operation *inner) { llvm::for_each(inner->getResults(), narrow); });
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
      narrowRegion(half.getBody(), u32);
      SmallVector<Type> results;
      for (Type t : half.getFunctionType().getResults()) {
        results.push_back(isU64(t) ? withElement(t, u32) : t);
      }
      half.setFunctionType(FunctionType::get(
          ctx, half.getBody().front().getArgumentTypes(), results));
    }
    OpBuilder builder(op);
    Location loc = op.getLoc();
    SmallVector<Value> lo, hi;
    for (Value v : op->getOperands()) {
      if (!isU64(v.getType())) {
        lo.push_back(v);
        hi.push_back(v);
        continue;
      }
      Type halfType = withElement(v.getType(), u32);
      lo.push_back(elementwise(builder, loc, halfType, {v}, Opcode::Copy,
                               /*isSigned=*/false));
      hi.push_back(elementwise(builder, loc, halfType, {v}, Opcode::HighWord,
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
      result.replaceAllUsesWith(
          elementwise(builder, loc, result.getType(),
                      {loOp->getResult(j), hiOp->getResult(j)},
                      Opcode::JoinWords, /*isSigned=*/false));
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
        narrowRegion(region, u32);
      }
    }
    OpBuilder builder(op);
    for (OpOperand &operand : op->getOpOperands()) {
      Type type = operand.get().getType();
      if (!isU64(type)) {
        continue;
      }
      Value narrow = elementwise(
          builder, op->getLoc(), withElement(type, u32Type(op->getContext())),
          {operand.get()}, Opcode::Copy, /*isSigned=*/false);
      operand.set(narrow);
    }
    builder.setInsertionPointAfter(op);
    for (OpResult result : op->getResults()) {
      Type type = result.getType();
      if (!isU64(type)) {
        continue;
      }
      result.setType(withElement(type, u32Type(op->getContext())));
      Value wide =
          elementwise(builder, op->getLoc(), type, {result}, Opcode::Copy,
                      /*isSigned=*/false);
      result.replaceAllUsesExcept(wide, wide.getDefiningOp());
    }
  }

  func::FuncOp func;
};

// A wide_int reader already understands strided inputs. Fold single-use
// views into the reader, keeping type conversions explicit.
void foldViews(func::FuncOp func) {
  func.walk([](ttir::WideIntOp view) {
    if (view.getOpcode() != static_cast<uint32_t>(Opcode::Copy) ||
        !view->hasOneUse()) {
      return;
    }
    Value source = view.getInputs().front();
    auto type = cast<RankedTensorType>(view.getType());
    if (cast<RankedTensorType>(source.getType()).getElementType() !=
        type.getElementType()) {
      return;
    }
    OpOperand &use = *view->use_begin();
    auto user = dyn_cast<ttir::WideIntOp>(use.getOwner());
    unsigned i = use.getOperandNumber();
    if (!user || user.getOffsets()[i] != 0 ||
        (i > 0 &&
         user.getOpcode() == static_cast<uint32_t>(Opcode::UpdateSlice))) {
      return;
    }
    auto shape = cast<RankedTensorType>(user.getType()).getShape();
    SmallVector<int64_t> strides(user.getStrides());
    auto read = llvm::MutableArrayRef<int64_t>(strides).slice(i * shape.size(),
                                                              shape.size());
    if (shape == type.getShape() &&
        llvm::equal(read, contiguousStrides(shape))) {
      // An identity read can take any view as it is.
      llvm::copy(view.getStrides(), read.begin());
    } else {
      // Scalars and vectors (including [N,1] slices of a column) have a
      // single step in flat storage, even across reshapes and broadcasts.
      std::optional<int64_t> step;
      for (auto [dim, stride] : llvm::zip(type.getShape(), view.getStrides())) {
        if (dim != 1) {
          if (step) {
            return;
          }
          step = stride;
        }
      }
      for (int64_t &stride : read) {
        if (llvm::MulOverflow(stride, step.value_or(0), stride) ||
            !llvm::isUInt<32>(stride)) {
          return;
        }
      }
    }
    SmallVector<int64_t> offsets(user.getOffsets());
    offsets[i] = view.getOffsets().front();
    user.setOffsets(offsets);
    user.setStrides(strides);
    use.set(source);
    view.erase();
  });
}

class StableHLOWideIntegersPass
    : public PassWrapper<StableHLOWideIntegersPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StableHLOWideIntegersPass)

  StringRef getArgument() const final { return "stablehlo-wide-integers"; }
  StringRef getDescription() const final {
    return "Exact 64-bit integers (ttir.wide_int) where values need them.";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<ttir::TTIRDialect, func::FuncDialect, shlo::StablehloDialect>();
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
      walkInScope(func, lowerUpdateSlice);
      if (wideSigned) {
        WideIntegers(func).run();
      }
      UInt64Lowering(func).run();
      foldViews(func);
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
