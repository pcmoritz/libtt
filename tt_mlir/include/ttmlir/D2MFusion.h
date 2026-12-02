// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

// libtt's extensions of tt-mlir's D2M subgraph fusion (TTNN ops outlined into
// D2M subgraphs and compiled to generated kernels), in pipeline order. Each
// group is called from the upstream pass named in its heading
// (tt_mlir_d2m.patch); the definitions are in the libtt sources named there.
// Gated RMS norms (ttnn.rms_norm_gated, which has no TTNN kernel) always go
// through it; with D2M fusion on (enable_create_d2m_subgraphs), upstream's
// elementwise chains too.

#ifndef TTMLIR_D2MFUSION_H
#define TTMLIR_D2MFUSION_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>

namespace mlir::tt::d2m_fusion {

//===----------------------------------------------------------------------===//
// TTNNCreateD2MSubgraphs (lib/Dialect/TTNN/Transforms/D2MSubgraphGroups.cpp)
//===----------------------------------------------------------------------===//

// Whether D2M takes a gated RMS norm of `input` over groups of `group`
// columns, its gate read from column `gate_offset` of `gate`: libtt's TTIR
// fusion forms ttir.rms_norm_gated only then (the op has no TTNN kernel).
bool gatedNormInD2M(RankedTensorType input, int64_t group,
                    RankedTensorType gate, int64_t gateOffset);
// Each gated RMS norm, a group of its own.
SmallVector<SmallVector<Operation *>> gatedNormGroups(ModuleOp module);
// Fails on a gated RMS norm left after the D2M stage (outside the D2M
// subgraphs): its flatbuffer would hold no op.
LogicalResult checkD2MOnlyOpsOutlined(ModuleOp module);

//===----------------------------------------------------------------------===//
// ConvertTTNNToTTIR (lib/Conversion/TTNNToTTIR/D2MSubgraphs.cpp)
//===----------------------------------------------------------------------===//

// Gated RMS norms as their FP32 primitives.
void populateD2MSubgraphPatterns(MLIRContext *ctx, RewritePatternSet &patterns,
                                 TypeConverter &typeConverter);
// After the conversion: each subgraph's tile rows (libtt.tile_rows) and
// identical subgraphs deduplicated.
void finishD2MSubgraphs(ModuleOp module, ArrayRef<func::FuncOp> d2mSubgraphs);

//===----------------------------------------------------------------------===//
// D2MGridSelection, D2MGenericFusion (lib/Dialect/D2M/Transforms/)
//===----------------------------------------------------------------------===//

// RowMerge.cpp: marks the generics of functions that hold whole rows per core
// (d2m.unsplit_dims), then merges each such function's generics into one.
void annotateRowMergeCandidates(ModuleOp module);
void mergeRowGroups(ModuleOp module);
// How a merged row group of rows x cols tiles (with a transcendental op or
// not) is laid out on a grid of cores: spread over the columns or on whole
// rows, and the rows of its virtual grid (0: none).
struct RowLayout {
  bool spread;
  int64_t virtualRows;
  // Cores each row's columns spread over (1: whole rows).
  int64_t across;
};
RowLayout rowMergeLayout(int64_t rows, int64_t cols, bool transcendental,
                         ArrayRef<int64_t> grid);
// D2MReblockGenerics, after reblocking: in a generic streaming its rows (one
// column block), the loads of row-invariant blocks (a broadcast operand) and
// the pure linalg ops of only those (its typecast) move before the blocking
// loops: loaded once, not per row.
void hoistRowInvariantLoads(func::FuncOp func);

//===----------------------------------------------------------------------===//
// ConvertD2MToTTKernel (lib/Conversion/D2MToTTKernel/SFPUChains.cpp)
//===----------------------------------------------------------------------===//

// DstSections.cpp: in compute kernels with FP32 DST, FP32 row sums as
// row-broadcast SFPI sums, sections that only copy a CB tile dropped, and
// sections merged with the next one when it reads their packed tiles only
// (the values stay in DST). fuseSFPUChains runs it first.
void mergeDstSections(func::FuncOp kernel);
// The DST tile index operands of a TTKernel compute op, or nullopt for an op
// that may use DST tiles in ways DstSections.cpp does not know.
std::optional<SmallVector<OpOperand *>> dstTileOperands(Operation *op);
// Fuses runs of elementwise SFPU tile ops into one pass of SFPI ops each
// (a ttkernel.invoke_sfpi region), in compute kernels with FP32 DST.
void fuseSFPUChains(func::FuncOp kernel);

//===----------------------------------------------------------------------===//
// TTKernelToCpp (lib/Target/TTKernel/SFPUHelpers.cpp)
//===----------------------------------------------------------------------===//

// C++ emitted into kernels with fused SFPU chains: the helpers they call.
llvm::StringRef sfpuChainHelpers();

} // namespace mlir::tt::d2m_fusion

#endif // TTMLIR_D2MFUSION_H
