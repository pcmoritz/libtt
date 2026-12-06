// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

// libtt's DST section merging (fuseSFPUChains runs it first on each compute
// kernel with FP32 DST, see ttmlir/D2MFusion.h).
//
// D2M lowers each linalg op of a compute region to its own DST section
// (tile_regs_acquire .. its packs): its operands are copied from CBs into
// DST, it computes, and its result is packed to a CB, which the next section
// copies back. A merged row group (RowMerge) has four: a weight's FP32 copy,
// the row reduction, the per-row scalar epilogue (mean, rsqrt) and the
// elementwise epilogue, each value passing through L1. Here
//  - FP32 row sums become libtt_sfpu::row_sum, which leaves each row's sum in
//    every column of the row (a row-broadcast tile);
//  - a section (or a loop of one section) that only copies CB tiles into DST
//    and packs them, widening or as is, is dropped: its consumers read the
//    source CB;
//  - a section whose packed tiles are all read by the next section only by
//    copies (or column broadcasts of row-broadcast tiles) merges with it: the
//    next section reads the values in DST, its other DST tiles moved past the
//    first's, while all fit in FP32 DST (eight tiles, full sync); two loops of
//    equal bounds, a section each, fuse when their sections merge.
// Elementwise ops of row-broadcast tiles get libtt.row_bcast, for
// fuseSFPUChains to compute one vector per four rows.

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
#include "ttmlir/Dialect/TTKernel/IR/TTKernel.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOps.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernelTraits.h"
#include "ttmlir/Dialect/TTKernel/IR/TTKernelOpsTypes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"

#include <functional>

#define DEBUG_TYPE "libtt-dst-sections"

using namespace mlir;
using namespace mlir::tt;

namespace mlir::tt::d2m_fusion {

namespace {

constexpr int64_t kFp32DstTiles = 8;

} // namespace

std::optional<SmallVector<OpOperand *>> dstTileOperands(Operation *op) {
  SmallVector<OpOperand *> r;
  if (auto m = dyn_cast<ttkernel::CopyTileOp>(op)) {
    r.push_back(&m.getTileIndexDstMutable());
  } else if (auto m = dyn_cast<ttkernel::UnaryBcastTileOp>(op)) {
    r.push_back(&m.getDstTileIndexMutable());
  } else if (auto m = dyn_cast<ttkernel::PackTileOp>(op)) {
    r.push_back(&m.getDstIndexMutable());
  } else if (isa<ttkernel::MulBinaryTilesOp, ttkernel::AddBinaryTilesOp,
                 ttkernel::SubBinaryTilesOp>(op)) {
    for (OpOperand &o : op->getOpOperands()) {
      r.push_back(&o);
    }
  } else if (isa<ttkernel::MulUnaryTileOp, ttkernel::AddUnaryTileOp,
                 ttkernel::TypecastTileOp, ttkernel::RsqrtTileOp,
                 ttkernel::SiluTileOp, ttkernel::FillTileOp,
                 ttkernel::SFPUReduceTileOp>(op)) {
    r.push_back(&op->getOpOperand(0));
  } else if (auto call = dyn_cast<sfpi::CallOp>(op)) {
    if (call.getCallee() != "libtt_sfpu::row_sum") {
      return std::nullopt;
    }
    r.push_back(&op->getOpOperand(0));
  } else if (isa<ttkernel::InvokeSFPIOp>(op)) {
    // Its ops are visited on their own.
  } else if (op->getDialect() &&
             op->getDialect()->getNamespace() ==
                 ttkernel::TTKernelDialect::getDialectNamespace()) {
    // Other TTKernel ops: none may compute on or move DST tiles (inits,
    // reconfigurations, CB and DST synchronization, arguments).
    StringRef name = op->getName().stripDialect();
    bool free = name.ends_with("_init") || name.ends_with("_uninit") ||
                isa<ttkernel::TileRegsAcquireOp, ttkernel::TileRegsCommitOp,
                    ttkernel::TileRegsWaitOp, ttkernel::TileRegsReleaseOp,
                    ttkernel::PackReconfigDataFormatOp,
                    ttkernel::ReconfigDataFormatSrcAOp,
                    ttkernel::ReconfigDataFormatSrcBOp,
                    ttkernel::UnpackStallOnPackOp>(op);
    if (!free && (op->hasTrait<ttkernel::TTKernelFPUOpTrait>() ||
                  op->hasTrait<ttkernel::TTKernelSFPUOpTrait>() ||
                  name.contains("tile") || name.starts_with("pack") ||
                  name.contains("dst"))) {
      return std::nullopt;
    }
  } else if (!isa<scf::ForOp, scf::IfOp, scf::YieldOp, emitc::CallOpaqueOp,
                  func::FuncOp, func::ReturnOp>(op) &&
             !(isPure(op) && op->getNumRegions() == 0) &&
             !(op->getDialect() &&
               op->getDialect()->getNamespace() == "sfpi")) {
    return std::nullopt;
  }
  return r;
}

namespace {

// Whether every DST operand in `op` and its regions is a known constant;
// collects the operands.
bool constantDstOperands(Operation *root, SmallVectorImpl<OpOperand *> &all) {
  bool ok = true;
  root->walk([&](Operation *op) {
    auto operands = dstTileOperands(op);
    if (!operands) {
      ok = false;
      return WalkResult::interrupt();
    }
    for (OpOperand *o : *operands) {
      if (!getConstantIntValue(o->get())) {
        ok = false;
        return WalkResult::interrupt();
      }
      all.push_back(o);
    }
    return WalkResult::advance();
  });
  return ok;
}

int64_t constant(OpOperand *o) { return *getConstantIntValue(o->get()); }

// A DST section as D2MToTTKernel leaves it (TTKernelControlDstSection adds
// tile_regs_commit / wait / release around its packs later): a
// tile_regs_acquire, its compute ops and its packs, up to the op holding the
// last pack before the block's next acquire.
struct Section {
  Operation *acquire = nullptr, *last = nullptr;

  // The ops from the acquire to the last, inclusive.
  SmallVector<Operation *> ops() const {
    SmallVector<Operation *> r;
    for (Operation *op = acquire;; op = op->getNextNode()) {
      r.push_back(op);
      if (op == last) {
        return r;
      }
    }
  }
  bool contains(Operation *op) const {
    Operation *top = acquire->getBlock()->findAncestorOpInBlock(*op);
    return top && !top->isBeforeInBlock(acquire) &&
           !last->isBeforeInBlock(top);
  }
};

SmallVector<Section> sections(Block &block) {
  SmallVector<Section> r;
  Section s;
  auto close = [&]() {
    if (s.acquire && s.last) {
      r.push_back(s);
    }
    s = Section{};
  };
  for (Operation &op : block) {
    if (isa<ttkernel::TileRegsAcquireOp>(op)) {
      close();
      s.acquire = &op;
    } else if (s.acquire) {
      // An op holding sections of its own (a loop) ends this one.
      bool packs = false, acquires = false;
      op.walk([&](Operation *inner) {
        packs |= isa<ttkernel::PackTileOp>(inner);
        acquires |= isa<ttkernel::TileRegsAcquireOp>(inner);
      });
      if (acquires) {
        close();
      } else if (packs) {
        s.last = &op;
      }
    }
  }
  close();
  return r;
}

int64_t cbBits(Value cb) {
  auto tile = dyn_cast<ttcore::TileType>(
      cast<ttkernel::CBType>(cb.getType()).getElementType());
  return tile ? ttcore::getNumberOfBits(tile.getDataType()) : 0;
}

// Loads of a CB tile into DST: copies and broadcasts, with their inits,
// uninits and unpacker reconfigurations.
bool isLoadOp(Operation *op) {
  return isa<ttkernel::CopyTileOp, ttkernel::UnaryBcastTileOp,
             ttkernel::CopyTileInitOp, ttkernel::UnaryBcastInitOp,
             ttkernel::UnaryBcastUninitOp, ttkernel::ReconfigDataFormatSrcAOp,
             ttkernel::ReconfigDataFormatSrcBOp>(op);
}

bool isCBSync(Operation *op) {
  return isa<ttkernel::CBWaitFrontOp, ttkernel::CBPopFrontOp,
             ttkernel::CBReserveBackOp, ttkernel::CBPushBackOp>(op);
}

// Ops between two sections that a merge may move into the merged section.
bool isGlue(Operation &op) {
  return isCBSync(&op) || isa<ttkernel::UnpackStallOnPackOp>(op) ||
         (isPure(&op) && op.getNumRegions() == 0);
}

class SectionMerger {
public:
  explicit SectionMerger(func::FuncOp f) : func(f) {}

  void run() {
    rowSums();
    if (!allDstOperandsKnown()) {
      return;
    }
    // Each rewrite may erase blocks (a loop's): look again after each.
    auto repeat = [&](auto rewrite) {
      bool changed = true;
      while (changed) {
        changed = false;
        for (Block *block : blocks()) {
          if (rewrite(*block)) {
            changed = true;
            break;
          }
        }
      }
    };
    repeat([&](Block &b) { return forwardCopy(b); });
    repeat([&](Block &b) { return mergeAdjacent(b) || fuseLoops(b); });
    markRowBroadcastOps();
  }

private:
  SmallVector<Block *> blocks() {
    SmallVector<Block *> r;
    func.walk([&](Block *b) { r.push_back(b); });
    return r;
  }

  bool allDstOperandsKnown() {
    bool ok = true;
    func.walk([&](Operation *op) {
      if (!dstTileOperands(op)) {
        LLVM_DEBUG(llvm::dbgs() << "unknown DST use: " << op->getName()
                                << "\n");
        ok = false;
      }
    });
    return ok;
  }

  // FP32 row sums (sfpu_reduce SUM ROW) as libtt_sfpu::row_sum on the rows
  // that exist (libtt.tile_rows, else all 32): each row's sum in all of its
  // columns.
  void rowSums() {
    int64_t rows = 32;
    if (auto r = func->getAttrOfType<IntegerAttr>("libtt.tile_rows")) {
      rows = r.getInt();
    }
    SmallVector<ttkernel::SFPUReduceTileOp> reduces;
    func.walk([&](ttkernel::SFPUReduceTileOp op) {
      if (op.getReduceType() == ttkernel::ReduceType::Sum &&
          op.getDataFormat() == ttcore::DataType::Float32 &&
          op.getReduceDim() == ttkernel::ReduceDim::Row) {
        reduces.push_back(op);
      }
    });
    for (ttkernel::SFPUReduceTileOp op : reduces) {
      std::optional<int64_t> tile = getConstantIntValue(op.getDstIndex());
      Operation *loop = tile ? lastIterationOnly(op) : nullptr;
      OpBuilder b(op);
      if (loop) {
        // After the loop: the reduction's last step, nothing else in it.
        b.setInsertionPointAfter(loop);
      }
      Location loc = op.getLoc();
      Value index = loop ? b.create<arith::ConstantIndexOp>(loc, *tile)
                         : op.getDstIndex();
      auto region = b.create<ttkernel::InvokeSFPIOp>(loc);
      region->setAttr("libtt.sfpu_helpers", b.getUnitAttr());
      b.createBlock(&region.getRegion());
      Value n = b.create<arith::ConstantOp>(loc, b.getI32IntegerAttr(rows));
      b.create<sfpi::CallOp>(loc, TypeRange{}, "libtt_sfpu::row_sum",
                             ValueRange{index, n});
      if (loop) {
        op->getParentOp()->erase();
      } else {
        op.erase();
      }
    }
    bool left = false;
    SmallVector<Operation *> inits;
    func.walk([&](Operation *op) {
      left |= isa<ttkernel::SFPUReduceTileOp>(op);
      if (isa<ttkernel::SFPUReduceInitOp>(op)) {
        inits.push_back(op);
      }
    });
    for (Operation *init : left ? SmallVector<Operation *>{} : inits) {
      init->erase();
    }
  }

  // The scf.for whose last iteration alone runs `op`: `op` is in an scf.if
  // (iv == last), the loop body's last op, with nothing but `op` and inits in
  // it; constant bounds, step 1.
  static Operation *lastIterationOnly(Operation *op) {
    auto ifOp = dyn_cast<scf::IfOp>(op->getParentOp());
    if (!ifOp || !ifOp.getElseRegion().empty() || ifOp->getNumResults()) {
      return nullptr;
    }
    for (Operation &inner : ifOp.getThenRegion().front()) {
      if (&inner != op && !isa<ttkernel::SFPUReduceInitOp, scf::YieldOp>(inner)) {
        return nullptr;
      }
    }
    auto forOp = dyn_cast<scf::ForOp>(ifOp->getParentOp());
    if (!forOp || ifOp->getNextNode() != forOp.getBody()->getTerminator()) {
      return nullptr;
    }
    std::optional<int64_t> lb = getConstantIntValue(forOp.getLowerBound());
    std::optional<int64_t> ub = getConstantIntValue(forOp.getUpperBound());
    std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
    auto cmp = ifOp.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!lb || !ub || !step || *step != 1 || *ub <= *lb || !cmp ||
        cmp.getPredicate() != arith::CmpIPredicate::eq) {
      return nullptr;
    }
    Value iv = forOp.getInductionVar();
    Value other = cmp.getLhs() == iv   ? cmp.getRhs()
                  : cmp.getRhs() == iv ? cmp.getLhs()
                                       : Value();
    std::optional<int64_t> last = other ? getConstantIntValue(other)
                                        : std::nullopt;
    return last && *last == *ub - 1 ? forOp.getOperation() : nullptr;
  }

  // All users of `cb` in the function.
  SmallVector<Operation *> users(Value cb) {
    return SmallVector<Operation *>(cb.getUsers().begin(), cb.getUsers().end());
  }

  // Two tile indices name the same tile, with B's loop variable read as A's
  // (loops about to fuse).
  static bool sameIndex(Value a, Value b, Value aIV, Value bIV) {
    std::optional<int64_t> ca = getConstantIntValue(a);
    std::optional<int64_t> cb = getConstantIntValue(b);
    if (ca || cb) {
      return ca && cb && *ca == *cb;
    }
    return a == b || (aIV && a == aIV && b == bIV);
  }

  // The section that is the whole body of `loop` (beside pure ops), for a
  // loop with constant bounds.
  static std::optional<Section> bodySection(scf::ForOp loop) {
    if (!getConstantIntValue(loop.getLowerBound()) ||
        !getConstantIntValue(loop.getUpperBound()) ||
        !getConstantIntValue(loop.getStep()) || loop.getNumResults()) {
      return std::nullopt;
    }
    SmallVector<Section> all = sections(*loop.getBody());
    if (all.size() != 1) {
      return std::nullopt;
    }
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (!all.front().contains(&op) &&
          !(isPure(&op) && op.getNumRegions() == 0)) {
        return std::nullopt;
      }
    }
    return all.front();
  }

  // A unit of a block: a section, or a loop whose body is one section (then
  // `iv` is its loop variable).
  struct Unit {
    Operation *first, *last; // in the block
    Section section;
    Value iv;
  };

  SmallVector<Unit> units(Block &block) {
    SmallVector<Unit> r;
    for (const Section &s : sections(block)) {
      r.push_back(Unit{s.acquire, s.last, s, Value()});
    }
    for (Operation &op : block) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        if (std::optional<Section> s = bodySection(loop)) {
          r.push_back(Unit{loop, loop, *s, loop.getInductionVar()});
        }
      }
    }
    llvm::sort(r, [](const Unit &x, const Unit &y) {
      return x.first->isBeforeInBlock(y.first);
    });
    return r;
  }

  // A unit that only copies tiles of CB X into DST and packs them, each to
  // the same tile of CB I (as wide as X or wider): I's loads read X instead,
  // X is popped where I was, and the unit and I's synchronization go.
  bool forwardCopy(Block &block) {
    for (const Unit &u : units(block)) {
      ttkernel::CopyTileOp copy;
      ttkernel::PackTileOp pack;
      bool other = false;
      for (Operation *op : u.section.ops()) {
        if (auto c = dyn_cast<ttkernel::CopyTileOp>(op)) {
          other |= bool(copy);
          copy = c;
        } else if (auto p = dyn_cast<ttkernel::PackTileOp>(op)) {
          other |= bool(pack);
          pack = p;
        } else if (!(isa<ttkernel::CopyTileInitOp,
                         ttkernel::ReconfigDataFormatSrcAOp,
                         ttkernel::PackReconfigDataFormatOp,
                         ttkernel::TileRegsAcquireOp>(op) ||
                     isCBSync(op) ||
                     (isPure(op) && op->getNumRegions() == 0))) {
          other = true;
        }
      }
      if (other || !copy || !pack ||
          !getConstantIntValue(copy.getTileIndexDst()) ||
          !getConstantIntValue(pack.getDstIndex()) ||
          constant(&copy.getTileIndexDstMutable()) !=
              constant(&pack.getDstIndexMutable())) {
        continue;
      }
      // Each tile copied to the same index: the loop's, or one constant.
      Value ci = copy.getTileIndexCb(), pi = pack.getOutIndex();
      std::optional<int64_t> k = getConstantIntValue(ci);
      if (u.iv ? !(ci == u.iv && pi == u.iv)
               : !(k && getConstantIntValue(pi) == k)) {
        continue;
      }
      Value x = copy.getCb0(), i = pack.getOutCb();
      if (cbBits(i) < cbBits(x)) {
        continue;
      }
      // X: popped once, after the unit, in this block; nothing else after.
      SmallVector<Operation *> xPops;
      bool ok = true;
      for (Operation *user : users(x)) {
        Operation *top = block.findAncestorOpInBlock(*user);
        if (isa<ttkernel::CBPopFrontOp>(user)) {
          xPops.push_back(user);
          ok &= user->getBlock() == &block && u.last->isBeforeInBlock(user);
        } else if (top && u.last->isBeforeInBlock(top)) {
          ok = false;
        }
      }
      // I: loads (of any tile from a loop unit, else of tile k) and its
      // synchronization.
      SmallVector<Operation *> loads, sync, pops;
      for (Operation *user : users(i)) {
        if (u.section.contains(user)) {
          continue;
        }
        if (isa<ttkernel::CBPopFrontOp>(user)) {
          pops.push_back(user);
        } else if (isCBSync(user)) {
          sync.push_back(user);
        } else if (isLoadOp(user)) {
          Value index;
          if (auto c = dyn_cast<ttkernel::CopyTileOp>(user)) {
            index = c.getTileIndexCb();
          } else if (auto c = dyn_cast<ttkernel::UnaryBcastTileOp>(user)) {
            index = c.getInTileIndex();
          }
          ok &= !index || u.iv || getConstantIntValue(index) == k;
          loads.push_back(user);
        } else if (!isa<ttkernel::ComputeKernelHWStartupOp>(user)) {
          ok = false;
        }
      }
      if (!ok || xPops.size() != 1 || pops.size() != 1 || loads.empty()) {
        continue;
      }
      LLVM_DEBUG(llvm::dbgs() << "forwarded a copy unit\n");
      for (Operation *user : loads) {
        for (OpOperand &o : user->getOpOperands()) {
          if (o.get() == i) {
            o.set(x);
          }
        }
      }
      xPops.front()->moveAfter(pops.front());
      pops.front()->erase();
      for (Operation *op : sync) {
        op->erase();
      }
      if (u.iv) {
        u.first->erase();
      } else {
        for (Operation *op : llvm::reverse(u.section.ops())) {
          if (isCBSync(op) && op->getOperand(0) != i && op->getOperand(0) != x) {
            op->moveBefore(u.first);
            continue;
          }
          op->dropAllUses();
          op->erase();
        }
      }
      return true;
    }
    return false;
  }

  // What merging section B into section A (A's tiles all read by B) does.
  struct Plan {
    SmallVector<Operation *> erase;
    SmallVector<std::pair<OpOperand *, int64_t>> dst; // B's new DST tiles
  };

  // Merging B into A: every tile A packs is read by B only as a copy (or a
  // column broadcast of a row-broadcast tile) of the same tile index, B's
  // loop variable read as A's. `glue` (between them) may hold only CB
  // synchronization, stalls and pure ops.
  std::optional<Plan> plan(const Section &a, const Section &b,
                           ArrayRef<Operation *> glue, Value aIV,
                           Value bIV) {
    auto fail = [&](StringRef why) -> std::optional<Plan> {
      LLVM_DEBUG(llvm::dbgs() << "no merge: " << why << "\n");
      return std::nullopt;
    };
    Plan p;
    for (Operation *op : glue) {
      if (!isGlue(*op)) {
        return fail("glue");
      }
      if (isa<ttkernel::UnpackStallOnPackOp>(op)) {
        p.erase.push_back(op);
      }
    }
    SmallVector<OpOperand *> aDst, bDst;
    SmallVector<Operation *> aOps = a.ops(), bOps = b.ops();
    for (Operation *op : aOps) {
      if (!constantDstOperands(op, aDst)) {
        return fail("A's DST operands");
      }
    }
    for (Operation *op : bOps) {
      if (!constantDstOperands(op, bDst)) {
        return fail("B's DST operands");
      }
    }
    // A's packs: each a tile of its own CB.
    struct Packed {
      int64_t tile;
      Value index;
    };
    llvm::DenseMap<Value, Packed> packed;
    for (Operation *op : aOps) {
      if (auto pk = dyn_cast<ttkernel::PackTileOp>(op)) {
        if (packed.count(pk.getOutCb())) {
          return fail("two packs to one CB");
        }
        packed[pk.getOutCb()] =
            Packed{constant(&pk.getDstIndexMutable()), pk.getOutIndex()};
        p.erase.push_back(op);
      }
    }
    if (packed.empty()) {
      return fail("no packs");
    }
    llvm::DenseSet<int64_t> rowBcast = rowBroadcastTiles(aOps);
    llvm::DenseMap<int64_t, int64_t> alias; // B's DST tile -> A's
    for (auto [cb, pk] : packed) {
      int loads = 0;
      for (Operation *u : users(cb)) {
        if (a.contains(u)) {
          if (isa<ttkernel::PackReconfigDataFormatOp>(u) || isCBSync(u)) {
            p.erase.push_back(u);
          } else if (!isa<ttkernel::PackTileOp>(u)) {
            return fail("A uses its packed CB");
          }
          continue;
        }
        if (isa<ttkernel::ComputeKernelHWStartupOp>(u)) {
          continue;
        }
        if (isCBSync(u)) {
          p.erase.push_back(u);
          continue;
        }
        if (!b.contains(u) || !isLoadOp(u)) {
          return fail("packed CB used elsewhere");
        }
        p.erase.push_back(u);
        int64_t dst;
        if (auto c = dyn_cast<ttkernel::CopyTileOp>(u)) {
          dst = constant(&c.getTileIndexDstMutable());
          if (!sameIndex(pk.index, c.getTileIndexCb(), aIV, bIV)) {
            return fail("copy of another tile");
          }
        } else if (auto c = dyn_cast<ttkernel::UnaryBcastTileOp>(u)) {
          dst = constant(&c.getDstTileIndexMutable());
          if (c.getBcastType() != ttkernel::BcastType::Col ||
              !rowBcast.contains(pk.tile)) {
            return fail("broadcast of a tile not row-broadcast");
          }
          if (!sameIndex(pk.index, c.getInTileIndex(), aIV, bIV)) {
            return fail("broadcast of another tile");
          }
        } else {
          continue;
        }
        if (++loads > 1 || alias.count(dst)) {
          return fail("several loads");
        }
        alias[dst] = pk.tile;
      }
      if (loads != 1) {
        return fail("not loaded once");
      }
    }
    // B's other DST tiles after all of A's.
    int64_t offset = 0;
    for (OpOperand *o : aDst) {
      offset = std::max(offset, constant(o) + 1);
    }
    llvm::DenseSet<Operation *> gone(p.erase.begin(), p.erase.end());
    for (OpOperand *o : bDst) {
      if (gone.contains(o->getOwner())) {
        continue;
      }
      int64_t t = constant(o);
      int64_t n = alias.count(t) ? alias.lookup(t) : t + offset;
      if (n >= kFp32DstTiles) {
        return fail("DST full");
      }
      p.dst.push_back({o, n});
    }
    p.erase.push_back(b.acquire);
    return p;
  }

  void apply(Plan &p) {
    for (auto [o, n] : p.dst) {
      OpBuilder builder(o->getOwner());
      o->set(builder.create<arith::ConstantIndexOp>(o->getOwner()->getLoc(),
                                                    n));
    }
    llvm::DenseSet<Operation *> unique;
    for (Operation *op : p.erase) {
      if (unique.insert(op).second) {
        op->dropAllUses();
        op->erase();
      }
    }
  }

  // Merges a section with the next one in its block (plan).
  bool mergeAdjacent(Block &block) {
    SmallVector<Section> all = sections(block);
    for (size_t k = 0; k + 1 < all.size(); ++k) {
      const Section &a = all[k], &b = all[k + 1];
      SmallVector<Operation *> glue;
      for (Operation *op = a.last->getNextNode(); op != b.acquire;
           op = op->getNextNode()) {
        glue.push_back(op);
      }
      if (std::optional<Plan> p = plan(a, b, glue, Value(), Value())) {
        apply(*p);
        return true;
      }
    }
    return false;
  }

  // Fuses two adjacent loops of equal bounds, each a section, when the
  // second's section merges into the first's (iteration by iteration):
  // the CB waits and reserves between them move before the loops.
  bool fuseLoops(Block &block) {
    SmallVector<scf::ForOp> loops;
    for (Operation &op : block) {
      if (auto loop = dyn_cast<scf::ForOp>(op)) {
        loops.push_back(loop);
      }
    }
    for (size_t k = 0; k + 1 < loops.size(); ++k) {
      scf::ForOp l1 = loops[k], l2 = loops[k + 1];
      std::optional<Section> a = bodySection(l1), b = bodySection(l2);
      if (!a || !b ||
          getConstantIntValue(l1.getLowerBound()) !=
              getConstantIntValue(l2.getLowerBound()) ||
          getConstantIntValue(l1.getUpperBound()) !=
              getConstantIntValue(l2.getUpperBound()) ||
          getConstantIntValue(l1.getStep()) !=
              getConstantIntValue(l2.getStep())) {
        continue;
      }
      SmallVector<Operation *> glue;
      for (Operation *op = l1->getNextNode(); op != l2; op = op->getNextNode()) {
        glue.push_back(op);
      }
      std::optional<Plan> p =
          plan(*a, *b, glue, l1.getInductionVar(), l2.getInductionVar());
      if (!p) {
        continue;
      }
      LLVM_DEBUG(llvm::dbgs() << "fused two loops\n");
      llvm::DenseSet<Operation *> gone(p->erase.begin(), p->erase.end());
      // (With the pure ops between the loops that they use.)
      std::function<void(Operation *)> hoist = [&](Operation *op) {
        for (Value v : op->getOperands()) {
          Operation *def = v.getDefiningOp();
          if (def && def->getBlock() == &block && l1->isBeforeInBlock(def)) {
            hoist(def);
          }
        }
        op->moveBefore(l1);
      };
      for (Operation *op : glue) {
        if (!gone.contains(op) &&
            isa<ttkernel::CBWaitFrontOp, ttkernel::CBReserveBackOp>(op)) {
          hoist(op);
        }
      }
      Block *body1 = l1.getBody(), *body2 = l2.getBody();
      l2.getInductionVar().replaceAllUsesWith(l1.getInductionVar());
      body1->getOperations().splice(Block::iterator(body1->getTerminator()),
                                    body2->getOperations(), body2->begin(),
                                    Block::iterator(body2->getTerminator()));
      apply(*p);
      l2.erase();
      return true;
    }
    return false;
  }

  // The DST tiles holding row-broadcast values (each row's value in all of
  // its columns) after `ops`: row sums, column broadcasts, and elementwise
  // ops of such tiles and scalars. Ops in loops or ifs make their tiles
  // unknown.
  llvm::DenseSet<int64_t> rowBroadcastTiles(ArrayRef<Operation *> ops,
                                            bool mark = false) {
    llvm::DenseSet<int64_t> bcast;
    auto tileOf = [](OpOperand *o) { return constant(o); };
    for (Operation *op : ops) {
      if (op->getNumRegions() && !isa<ttkernel::InvokeSFPIOp>(op)) {
        // Anything written inside is no longer known.
        op->walk([&](Operation *inner) {
          if (auto d = dstTileOperands(inner)) {
            for (OpOperand *o : *d) {
              if (getConstantIntValue(o->get())) {
                bcast.erase(tileOf(o));
              }
            }
          }
        });
        continue;
      }
      if (auto region = dyn_cast<ttkernel::InvokeSFPIOp>(op)) {
        region.walk([&](sfpi::CallOp call) {
          if (call.getCallee() == "libtt_sfpu::row_sum") {
            bcast.insert(*getConstantIntValue(call.getOperand(0)));
          }
        });
        continue;
      }
      auto operands = dstTileOperands(op);
      if (!operands || operands->empty() ||
          isa<ttkernel::PackTileOp>(op)) {
        continue;
      }
      if (auto c = dyn_cast<ttkernel::UnaryBcastTileOp>(op)) {
        int64_t t = constant(&c.getDstTileIndexMutable());
        if (c.getBcastType() == ttkernel::BcastType::Col) {
          bcast.insert(t);
        } else {
          bcast.erase(t);
        }
        continue;
      }
      if (isa<ttkernel::CopyTileOp, ttkernel::TypecastTileOp,
              ttkernel::SFPUReduceTileOp>(op)) {
        bcast.erase(tileOf(operands->back()));
        continue;
      }
      // Elementwise: the written tile is the last DST operand (binary ops'
      // odst) or the only one.
      bool all = true;
      for (OpOperand *o : *operands) {
        if (o != operands->back() || operands->size() == 1) {
          all &= bcast.contains(tileOf(o));
        }
      }
      if (isa<ttkernel::FillTileOp>(op)) {
        all = true;
      }
      if (all) {
        bcast.insert(tileOf(operands->back()));
        if (mark) {
          op->setAttr("libtt.row_bcast", UnitAttr::get(op->getContext()));
        }
      } else {
        bcast.erase(tileOf(operands->back()));
      }
    }
    return bcast;
  }

  void markRowBroadcastOps() {
    for (Block *block : blocks()) {
      for (const Section &s : sections(*block)) {
        rowBroadcastTiles(s.ops(), /*mark=*/true);
      }
    }
  }

  func::FuncOp func;
};

} // namespace

void mergeDstSections(func::FuncOp kernel) { SectionMerger(kernel).run(); }

} // namespace mlir::tt::d2m_fusion
