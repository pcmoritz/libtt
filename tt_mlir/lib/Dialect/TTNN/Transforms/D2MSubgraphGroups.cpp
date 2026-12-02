// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

// libtt's D2M subgraph groups (see ttmlir/D2MFusion.h): the gated RMS norms
// TTNNCreateD2MSubgraphs outlines, each alone.

#include "ttmlir/D2MFusion.h"

#include "mlir/IR/BuiltinOps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"

namespace mlir::tt::d2m_fusion {

// The product of a tensor's leading dims (all but the last two).
static int64_t batchOf(RankedTensorType t) {
  int64_t b = 1;
  for (int64_t d = 0; d + 2 < t.getRank(); ++d) {
    b *= t.getDimSize(d);
  }
  return b;
}

// Tiles of a tensor in TTNN's tile layout (the last two dims padded).
static int64_t tileCount(RankedTensorType t) {
  const int64_t rank = t.getRank();
  int64_t rows = rank >= 2 ? (t.getDimSize(rank - 2) + 31) / 32 : 1;
  return rows * batchOf(t) * ((t.getDimSize(rank - 1) + 31) / 32);
}

bool gatedNormInD2M(RankedTensorType input, int64_t group,
                    RankedTensorType gate, int64_t gateOffset) {
  const int64_t rank = input.getRank();
  if (rank < 2 || group <= 0 || group % 32 != 0 ||
      input.getShape().back() % group != 0 ||
      !(input.getElementType().isBF16() || input.getElementType().isF32()) ||
      !(gate.getElementType().isBF16() || gate.getElementType().isF32())) {
    return false;
  }
  const int64_t width = input.getShape().back();
  if (width == group) {
    // Whole rows, the gate the input's shape: one tile row of few leading
    // indices (up to 32 tiles, 64 in all), or rows [R, D] of up to 1024
    // columns, whole rows on each core (prefill's heads as rows: up to 8192).
    if (gateOffset != 0 || gate.getShape() != input.getShape() ||
        width > 32 * 32) {
      return false;
    }
    if (input.getDimSize(rank - 2) <= 32 && batchOf(input) <= 32) {
      return tileCount(input) <= 64;
    }
    return rank == 2 && input.getDimSize(0) <= 8192;
  }
  // Heads [T, H * D] (blocks of a head and a tile row: tile
  // reinterpretations), T one tile row or tile rows, the last one's padding
  // rows computed too (decode and prefill; a core streams its rows, up to
  // 65536 heads times rows), the gate whole rows [T, N] read from
  // tile-aligned column gate_offset.
  const int64_t T = input.getDimSize(0);
  const int64_t paddedT = (T + 31) / 32 * 32;
  return rank == 2 && gate.getRank() == 2 && gate.getDimSize(0) == T &&
         (T <= 32 || paddedT * (width / group) <= 65536) &&
         gateOffset % 32 == 0 && gateOffset + width <= gate.getDimSize(1);
}

static bool takes(ttnn::RMSNormGatedOp op) {
  return gatedNormInD2M(op.getInput().getType(),
                        op.getWeight().getType().getNumElements(),
                        op.getGate().getType(), op.getGateOffset());
}

SmallVector<SmallVector<Operation *>> gatedNormGroups(ModuleOp module) {
  SmallVector<SmallVector<Operation *>> groups;
  module.walk([&](ttnn::RMSNormGatedOp op) {
    if (takes(op)) {
      groups.push_back({op.getOperation()});
    }
  });
  return groups;
}

LogicalResult checkD2MOnlyOpsOutlined(ModuleOp module) {
  // (After the D2M stage, which inlined the subgraphs.)
  WalkResult result = module.walk([&](ttnn::RMSNormGatedOp op) {
    op.emitOpError("has no TTNN kernel and was not outlined into a D2M "
                   "subgraph (d2m_fusion::gatedNormInD2M)");
    return WalkResult::interrupt();
  });
  return failure(result.wasInterrupted());
}

} // namespace mlir::tt::d2m_fusion
