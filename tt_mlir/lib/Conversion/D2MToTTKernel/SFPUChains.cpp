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
  // DST tiles (constant indices) the chain writes that nothing reads after
  // it: their stores are left out.
  llvm::DenseSet<int64_t> dead;
  // Every op of the chain is libtt.row_bcast (mergeDstSections): its tiles
  // hold each row's value in all of its columns, so one vector per band of
  // four rows is computed and stored to the band's four vectors.
  bool rowBcast = false;
  // The constant DST tiles the chain's ops write.
  SmallVector<int64_t> writtenTiles() const {
    SmallVector<int64_t> r;
    for (Operation *op : ops) {
      Value idx;
      if (auto m = dyn_cast<ttkernel::MulBinaryTilesOp>(op)) {
        idx = m.getOdstIndex();
      } else if (auto m = dyn_cast<ttkernel::AddBinaryTilesOp>(op)) {
        idx = m.getOdstIndex();
      } else if (auto f = fills.lookup(op).second) {
        idx = f.getDstIndex();
      } else if (auto m = dyn_cast<ttkernel::FillTileOp>(op)) {
        idx = m.getDstIndex();
      } else {
        idx = op->getOperand(0);
      }
      if (std::optional<int64_t> c = getConstantIntValue(idx)) {
        r.push_back(*c);
      }
    }
    return r;
  }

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
    if (rowBcast) {
      // Band k (rows 4k .. 4k + 3): the even and odd vectors of faces 0 and
      // 1 (k < 4) or 2 and 3; the rows that exist only.
      const int rows = tileRows > 0 ? tileRows : 32;
      for (int k = 0; 4 * k < rows; ++k) {
        const int v = (k < 4 ? 0 : 16) + 2 * (k % 4);
        buildPass(b, loc, v, {v, v + 1, v + 8, v + 9});
      }
    } else if (tileRows > 0) {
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
  // once, written slots stored at the end (to vector `off`, or to each of
  // `stores`).
  void buildPass(OpBuilder &b, Location loc, int off,
                 ArrayRef<int> stores = {}) {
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
      std::optional<int64_t> tile = getConstantIntValue(slotValues[k]);
      if (!written.contains(k) || (tile && dead.contains(*tile))) {
        continue;
      }
      for (int to : stores.empty() ? ArrayRef<int>(off) : stores) {
        b.create<sfpi::StoreOp>(loc, v, address(b, loc, k, to),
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

// How `op` (and the ops in its regions) uses DST tile `tile`: it may read
// it, it overwrites it whole first (copies, broadcasts, fills), or neither.
// Unknown uses and non-constant indices read.
enum class TileUse { None, Write, Read };
TileUse tileUse(Operation *op, int64_t tile) {
  if (op->getNumRegions()) {
    bool read = false;
    op->walk([&](Operation *inner) {
      if (inner == op) {
        return;
      }
      if (auto load = dyn_cast<sfpi::LoadOp>(inner)) {
        std::optional<int64_t> a = getConstantIntValue(load->getOperand(0));
        read |= !a || *a / 64 == tile;
      } else if (auto call = dyn_cast<sfpi::CallOp>(inner)) {
        for (Value v : call->getOperands()) {
          if (v.getType().isIndex()) {
            std::optional<int64_t> c = getConstantIntValue(v);
            read |= !c || *c == tile;
          }
        }
      } else if (inner->getDialect() &&
                 inner->getDialect()->getNamespace() == "sfpi") {
        // Stores and arithmetic: no read of a DST tile.
      } else if (auto operands = dstTileOperands(inner)) {
        for (OpOperand *o : *operands) {
          std::optional<int64_t> c = getConstantIntValue(o->get());
          read |= !c || *c == tile;
        }
      } else {
        read = true;
      }
    });
    return read ? TileUse::Read : TileUse::None;
  }
  std::optional<SmallVector<OpOperand *>> operands = dstTileOperands(op);
  if (!operands) {
    return TileUse::Read;
  }
  bool named = false;
  for (OpOperand *o : *operands) {
    std::optional<int64_t> c = getConstantIntValue(o->get());
    if (!c) {
      return TileUse::Read;
    }
    named |= *c == tile;
  }
  if (!named) {
    return TileUse::None;
  }
  return isa<ttkernel::CopyTileOp, ttkernel::UnaryBcastTileOp,
             ttkernel::FillTileOp>(op)
             ? TileUse::Write
             : TileUse::Read;
}

// Whether DST tile `tile` may be read after `op` (in program order, around
// enclosing loops' next iterations and out of them) before being overwritten.
bool readAfter(Operation *op, int64_t tile) {
  for (Operation *cur = op;;) {
    for (Operation *o = cur->getNextNode(); o; o = o->getNextNode()) {
      TileUse use = tileUse(o, tile);
      if (use == TileUse::Read) {
        return true;
      }
      if (use == TileUse::Write) {
        return false;
      }
    }
    Operation *parent = cur->getParentOp();
    if (!parent || isa<func::FuncOp>(parent)) {
      return false;
    }
    if (isa<scf::ForOp>(parent)) {
      // The next iteration: from the body's start, overwritten before `cur`
      // or (conservatively) read.
      TileUse use = TileUse::None;
      for (Operation &o : *cur->getBlock()) {
        if (&o == cur || use != TileUse::None) {
          break;
        }
        use = tileUse(&o, tile);
      }
      if (use != TileUse::Write) {
        return true;
      }
    } else if (!isa<scf::IfOp, ttkernel::InvokeSFPIOp>(parent)) {
      return true;
    }
    cur = parent;
  }
}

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
  mergeDstSections(funcOp);
  SmallVector<Block *> blocks;
  funcOp.walk([&](Block *b) { blocks.push_back(b); });
  int64_t tileRows = 0;
  if (auto rows = funcOp->getAttrOfType<IntegerAttr>("libtt.tile_rows")) {
    tileRows = rows.getInt();
  }
  for (Block *block : blocks) {
    SmallVector<Operation *> run;
    auto flush = [&]() {
      if (run.empty()) {
        return;
      }
      SFPUChainEmitter emitter;
      emitter.tileRows = tileRows;
      emitter.rowBcast = true;
      Operation *last = nullptr;
      for (Operation *op : run) {
        if (!SFPUChainEmitter::isInit(op)) {
          emitter.add(op);
          emitter.rowBcast &= op->hasAttr("libtt.row_bcast");
          last = op;
        }
      }
      // A lone op is fused on decode rows, and a lone FP32 -> BF16 typecast
      // always (tt-metal's typecast writes raw UInt16, see isChainOp).
      if (last && (emitter.getNumOps() >= 2 ||
                   (emitter.getNumOps() == 1 &&
                    (tileRows > 0 || emitter.rowBcast ||
                     isa<ttkernel::TypecastTileOp>(last))))) {
        for (int64_t tile : emitter.writtenTiles()) {
          if (!readAfter(last, tile)) {
            emitter.dead.insert(tile);
          }
        }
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
