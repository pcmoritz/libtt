// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

// libtt's kernel-level D2M rewrites (D2MToTTKernel runs them on each compute
// kernel with FP32 DST, see ttmlir/D2MFusion.h): runs of elementwise SFPU
// tile ops fused into one pass of SFPI ops each (fuseSFPUChains).

#include "ttmlir/D2MFusion.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/EmitC/IR/EmitC.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "ttmlir/Dialect/SFPI/IR/SFPIOps.h"
#include "ttmlir/Dialect/TTCore/IR/TTCore.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOps.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOpsTypes.h"
#include <map>

using namespace mlir;
using namespace mlir::tt;

namespace mlir::tt::d2m_fusion {

namespace {
// Fuse runs of elementwise SFPU tile ops into one pass over DST.
//
// tt-metal's SFPU LLKs each make a full pass over DST (load, op, store for
// every row of the tile); a chain of N ops is N passes. A run of supported
// ops between other kernel calls (copies, broadcasts, packs, control flow)
// becomes one ttkernel.invoke_sfpi region of SFPI ops that loads each DST
// tile once per row, applies the whole chain in SFPU registers and stores
// each written tile once. Only for FP32 DST (32-bit CBs), where the per-op
// LLKs compute and store in FP32 too.
class SFPUChainEmitter {
public:
  // Whether `op` can be part of a chain.
  static bool isChainOp(Operation *op) {
    if (auto m = dyn_cast<ttkernel::TypecastTileOp>(op)) {
      // FP32 -> BF16 in DST only: rounded to nearest even and kept as FP32
      // bits (tt-metal's typecast writes raw UInt16 that D2M's BF16 pack
      // misreads).
      return m.getInDtype() == ttcore::DataType::Float32 &&
             m.getOutDtype() == ttcore::DataType::BFloat16;
    }
    return isa<ttkernel::MulBinaryTilesOp, ttkernel::AddBinaryTilesOp,
               ttkernel::MulUnaryTileOp, ttkernel::AddUnaryTileOp,
               ttkernel::RsqrtTileOp, ttkernel::SiluTileOp,
               ttkernel::FillTileOp>(op) ||
           conditionalFill(op);
  }

  // Adds a chain op (isChainOp). A conditional fill's constants made inside
  // its if move before it.
  void add(Operation *op) {
    if (auto guarded = conditionalFill(op)) {
      for (Value v : guarded->second->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (def && op->isAncestor(def)) {
          def->moveBefore(op);
        }
      }
      fills[op] = *guarded;
    }
    ops.push_back(op);
  }

  // scf.if (cond) { fill_tile_init; fill_tile(k, v) } with no else, whose
  // index and value are visible outside the if (or constants).
  static std::optional<std::pair<Value, ttkernel::FillTileOp>>
  conditionalFill(Operation *op) {
    auto ifOp = dyn_cast<scf::IfOp>(op);
    if (!ifOp || ifOp->getNumResults() != 0 || !ifOp.getElseRegion().empty()) {
      return std::nullopt;
    }
    ttkernel::FillTileOp fill;
    for (Operation &inner : ifOp.getThenRegion().front()) {
      if (auto f = dyn_cast<ttkernel::FillTileOp>(inner)) {
        if (fill) {
          return std::nullopt;
        }
        fill = f;
      } else if (!isa<ttkernel::FillTileInitOp, scf::YieldOp>(inner) &&
                 !(isPure(&inner) && inner.getNumRegions() == 0)) {
        return std::nullopt;
      }
    }
    if (!fill) {
      return std::nullopt;
    }
    for (Value v : fill->getOperands()) {
      Operation *def = v.getDefiningOp();
      if (def && ifOp->isAncestor(def) &&
          !def->hasTrait<OpTrait::ConstantLike>()) {
        return std::nullopt;
      }
    }
    return std::make_pair(ifOp.getCondition(), fill);
  }

  static bool isInit(Operation *op) {
    return isa<ttkernel::MulBinaryTilesInitOp, ttkernel::AddBinaryTilesInitOp,
               ttkernel::BinopWithScalarTileInitOp, ttkernel::RsqrtTileInitOp,
               ttkernel::FillTileInitOp, ttkernel::SiluTileInitOp,
               ttkernel::TypecastTileInitOp>(op);
  }

  int getNumOps() const { return ops.size(); }
  // libtt.tile_rows: every value of the kernel has at most this many rows
  // in each tile row (1..16, decode); only those rows are computed.
  int64_t tileRows = 0;

  // Emits the chain before `before`: one pass per DST vector (four rows'
  // even or odd columns).
  void emit(Operation *before) {
    OpBuilder b(before);
    Location loc = before->getLoc();
    auto region = b.create<ttkernel::InvokeSFPIOp>(loc);
    region->setAttr("libtt.sfpu_helpers", b.getUnitAttr());
    b.createBlock(&region.getRegion());
    auto call = [&](StringRef callee, ArrayRef<Attribute> args = {}) {
      b.create<emitc::CallOpaqueOp>(
          loc, TypeRange{}, callee, ValueRange{},
          args.empty() ? ArrayAttr() : b.getArrayAttr(args), ArrayAttr());
    };
    if (tileRows > 0) {
      // FP32 DST lane layout: vector d (0..7) of face f is dst_reg offset
      // 8 * f + d of a tile and holds rows 4 * (d / 2) .. + 3, the even
      // (d even) or odd columns of the face (faces 0, 1: rows 0..15, columns
      // 0..15 and 16..31; faces 2, 3: rows 16..31). R <= 16 rows: vectors
      // d < 2 * ceil(R / 4) of faces 0 and 1.
      const int vectors = 2 * ((tileRows + 3) / 4);
      for (int f : {0, 1}) {
        for (int d = 0; d < vectors; ++d) {
          buildPass(b, loc, 8 * f + d);
        }
      }
    } else {
      // Every vector of every face: dst_reg advances one vector per pass and
      // to the next face after eight.
      auto loop = [&](int64_t n) {
        Value lb = b.create<arith::ConstantIndexOp>(loc, 0);
        Value ub = b.create<arith::ConstantIndexOp>(loc, n);
        Value step = b.create<arith::ConstantIndexOp>(loc, 1);
        auto forOp = b.create<scf::ForOp>(loc, lb, ub, step);
        b.setInsertionPoint(forOp.getBody()->getTerminator());
        return forOp;
      };
      scf::ForOp faces = loop(4);
      loop(8);
      buildPass(b, loc, 0);
      call("__builtin_rvtt_ttincrwc",
           {b.getI32IntegerAttr(0), b.getI32IntegerAttr(2),
            b.getI32IntegerAttr(0), b.getI32IntegerAttr(0)});
      b.setInsertionPoint(faces.getBody()->getTerminator());
      call("_llk_math_eltwise_sfpu_inc_dst_face_addr_");
    }
  }

private:
  // A DST index's slot: equal constants share one.
  int slot(Value idx) {
    const int next = slotValues.size();
    std::optional<int64_t> c = getConstantIntValue(idx);
    int k = c ? constSlots.try_emplace(*c, next).first->second
              : valueSlots.try_emplace(idx, next).first->second;
    if (k == next) {
      slotValues.push_back(idx);
    }
    return k;
  }

  // dst_reg[slot * 32 + off]'s address (two DST rows per vector).
  Value address(OpBuilder &b, Location loc, int k, int off) {
    Value idx = slotValues[k];
    Type t = idx.getType();
    auto constant = [&](int64_t v) -> Value {
      return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(t, v));
    };
    if (std::optional<int64_t> c = getConstantIntValue(idx)) {
      return constant(*c * 64 + off * 2);
    }
    Value base = b.create<arith::MulIOp>(loc, idx, constant(64));
    return off ? b.create<arith::AddIOp>(loc, base, constant(off * 2)) : base;
  }

  // One pass of the chain over vector `off` of each tile: each slot loaded
  // once, written slots stored at the end.
  void buildPass(OpBuilder &b, Location loc, int off) {
    Type vec = VectorType::get({4, 8}, b.getF32Type());
    std::map<int, Value> current;
    llvm::DenseSet<int> written;
    auto read = [&](Value idx) {
      int k = slot(idx);
      Value &v = current[k];
      if (!v) {
        v = b.create<sfpi::LoadOp>(loc, vec, address(b, loc, k, off),
                                   sfpi::LOAD_MOD0::FMT_SRCB,
                                   sfpi::LOAD_ADDR_MODE::NOINC);
      }
      return v;
    };
    auto write = [&](Value idx, Value v) {
      int k = slot(idx);
      current[k] = v;
      written.insert(k);
    };
    // libtt_sfpu helpers (SFPUHelpers.cpp).
    auto helper = [&](StringRef name, Value x) -> Value {
      return b.create<sfpi::CallOp>(loc, vec, name, x).getResult(0);
    };
    auto bits = [&](Value imm) -> Value {
      return b.create<sfpi::XLoadIOp>(loc, vec, imm, sfpi::XLOADI_MOD0::FLOAT);
    };
    auto splat = [&](Value f) {
      return bits(
          b.create<sfpi::CallOp>(loc, b.getI32Type(), "float_to_bits", f)
              .getResult(0));
    };
    auto mul = [&](Value x, Value y) -> Value {
      return b.create<sfpi::MulOp>(loc, vec, x, y, sfpi::MAD_MOD1::OFFSET_NONE);
    };
    auto add = [&](Value x, Value y) -> Value {
      return b.create<sfpi::AddOp>(loc, vec, x, y,
                                   sfpi::ADD_MOD1::ARG_LREG_DST);
    };
    for (Operation *op : ops) {
      if (auto m = dyn_cast<ttkernel::MulBinaryTilesOp>(op)) {
        Value x = read(m.getDst0Index());
        write(m.getOdstIndex(), mul(x, read(m.getDst1Index())));
      } else if (auto m = dyn_cast<ttkernel::AddBinaryTilesOp>(op)) {
        Value x = read(m.getDst0Index());
        write(m.getOdstIndex(), add(x, read(m.getDst1Index())));
      } else if (auto m = dyn_cast<ttkernel::MulUnaryTileOp>(op)) {
        Value x = read(m.getDst0Index());
        write(m.getDst0Index(), mul(x, bits(m.getParam())));
      } else if (auto m = dyn_cast<ttkernel::AddUnaryTileOp>(op)) {
        Value x = read(m.getDst0Index());
        write(m.getDst0Index(), add(x, bits(m.getParam())));
      } else if (auto m = dyn_cast<ttkernel::TypecastTileOp>(op)) {
        write(m.getDst0Index(),
              helper("libtt_sfpu::rne_bf16", read(m.getDst0Index())));
      } else if (auto m = dyn_cast<ttkernel::RsqrtTileOp>(op)) {
        write(m.getTileIndex(),
              helper("libtt_sfpu::rsqrt", read(m.getTileIndex())));
      } else if (isa<ttkernel::SiluTileOp>(op)) {
        write(op->getOperand(0),
              helper("libtt_sfpu::silu", read(op->getOperand(0))));
      } else if (auto m = dyn_cast<ttkernel::FillTileOp>(op)) {
        write(m.getDstIndex(), splat(m.getValue()));
      } else {
        // if (cond) fill(k, v): the slice keeps its value unless cond (a
        // reduction's first-iteration seed).
        auto [cond, fill] = fills.lookup(op);
        Value x = read(fill.getDstIndex());
        auto ifOp = b.create<scf::IfOp>(loc, TypeRange{vec}, cond,
                                        /*withElseRegion=*/true);
        OpBuilder::InsertionGuard guard(b);
        b.setInsertionPointToStart(ifOp.thenBlock());
        b.create<scf::YieldOp>(loc, splat(fill.getValue()));
        b.setInsertionPointToStart(ifOp.elseBlock());
        b.create<scf::YieldOp>(loc, x);
        write(fill.getDstIndex(), ifOp.getResult(0));
      }
    }
    for (auto [k, v] : current) {
      if (written.contains(k)) {
        b.create<sfpi::StoreOp>(loc, v, address(b, loc, k, off),
                                sfpi::STORE_MOD0::FMT_SRCB,
                                sfpi::STORE_ADDR_MODE::NOINC);
      }
    }
  }

  SmallVector<Operation *> ops;
  llvm::DenseMap<Operation *, std::pair<Value, ttkernel::FillTileOp>> fills;
  SmallVector<Value> slotValues;
  llvm::DenseMap<int64_t, int> constSlots;
  llvm::DenseMap<Value, int> valueSlots;
};

// Whether a compute kernel uses FP32 DST (32-bit CBs).
bool usesFp32Dst(func::FuncOp funcOp) {
  bool fp32 = false;
  auto visit = [&](Type t) {
    if (auto cb = dyn_cast<ttkernel::CBType>(t)) {
      if (auto tile = dyn_cast<ttcore::TileType>(cb.getElementType())) {
        fp32 |= ttcore::getNumberOfBits(tile.getDataType()) == 32;
      }
    }
  };
  funcOp.walk([&](Operation *op) {
    for (Type t : op->getResultTypes()) {
      visit(t);
    }
  });
  for (Type t : funcOp.getArgumentTypes()) {
    visit(t);
  }
  return fp32;
}

} // namespace

void fuseSFPUChains(func::FuncOp funcOp) {
  if (!usesFp32Dst(funcOp)) {
    return;
  }
  SmallVector<Block *> blocks;
  funcOp.walk([&](Block *b) { blocks.push_back(b); });
  int64_t tileRows = 0;
  if (auto rows = funcOp->getAttrOfType<IntegerAttr>("libtt.tile_rows")) {
    tileRows = rows.getInt();
  }
  // FP32 row sums on the rows that exist (their tile-op calls cover whole
  // tiles).
  if (tileRows > 0) {
    SmallVector<Operation *> calls;
    funcOp.walk([&](Operation *op) {
      auto reduce = dyn_cast<ttkernel::SFPUReduceTileOp>(op);
      if (reduce && reduce.getReduceType() == ttkernel::ReduceType::Sum &&
          reduce.getDataFormat() == ttcore::DataType::Float32 &&
          reduce.getReduceDim() == ttkernel::ReduceDim::Row) {
        calls.push_back(op);
      }
    });
    for (Operation *op : calls) {
      OpBuilder b(op);
      Location loc = op->getLoc();
      auto region = b.create<ttkernel::InvokeSFPIOp>(loc);
      region->setAttr("libtt.sfpu_helpers", b.getUnitAttr());
      b.createBlock(&region.getRegion());
      Value rows =
          b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(tileRows));
      b.create<sfpi::CallOp>(
          loc, TypeRange{}, "libtt_sfpu::row_sum",
          ValueRange{cast<ttkernel::SFPUReduceTileOp>(op).getDstIndex(), rows});
      op->erase();
    }
    // Their inits, when no SFPU reduce is left.
    SmallVector<Operation *> inits;
    bool reduces = false;
    funcOp.walk([&](Operation *op) {
      if (isa<ttkernel::SFPUReduceInitOp>(op)) {
        inits.push_back(op);
      }
      reduces |= isa<ttkernel::SFPUReduceTileOp>(op);
    });
    for (Operation *init : reduces ? SmallVector<Operation *>{} : inits) {
      init->erase();
    }
  }
  for (Block *block : blocks) {
    SmallVector<Operation *> run;
    auto flush = [&]() {
      if (run.empty()) {
        return;
      }
      SFPUChainEmitter emitter;
      emitter.tileRows = tileRows;
      Operation *last = nullptr;
      for (Operation *op : run) {
        if (!SFPUChainEmitter::isInit(op)) {
          emitter.add(op);
          last = op;
        }
      }
      // A lone op is fused on decode rows, and a lone FP32 -> BF16 typecast
      // always (tt-metal's typecast writes raw UInt16, see isChainOp).
      if (last && (emitter.getNumOps() >= 2 ||
                   (emitter.getNumOps() == 1 &&
                    (tileRows > 0 || isa<ttkernel::TypecastTileOp>(last))))) {
        emitter.emit(last->getNextNode());
        // Inits after the last fused op belong to whatever follows.
        for (Operation *op : run) {
          if (op == last || op->isBeforeInBlock(last)) {
            op->erase();
          }
        }
      }
      run.clear();
    };
    for (Operation &op : llvm::make_early_inc_range(*block)) {
      if (SFPUChainEmitter::isInit(&op) || SFPUChainEmitter::isChainOp(&op)) {
        run.push_back(&op);
        continue;
      }
      if (isPure(&op) && op.getNumRegions() == 0) {
        continue;
      }
      // CB bookkeeping does not touch DST: a chain may span it.
      if (isa<ttkernel::CBPopFrontOp, ttkernel::CBWaitFrontOp,
              ttkernel::CBReserveBackOp, ttkernel::CBPushBackOp>(op)) {
        continue;
      }
      flush();
    }
    flush();
  }
}
} // namespace mlir::tt::d2m_fusion
