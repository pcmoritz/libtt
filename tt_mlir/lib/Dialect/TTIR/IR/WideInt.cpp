// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttnn/operations/experimental/wide_int/wide_int_op.hpp"

namespace mlir::tt::ttir {

LogicalResult WideIntOp::verify() {
  using ::ttnn::experimental::kWideIntMaxRank;
  using ::ttnn::experimental::wide_int_num_inputs;
  using ::ttnn::experimental::wide_int_view_fits;
  using Opcode = ::ttnn::experimental::WideIntOp;
  const auto opcode = static_cast<Opcode>(getOpcode());
  const auto arity = wide_int_num_inputs(opcode);
  if (!arity || getInputs().size() != arity) {
    return emitOpError("invalid opcode or input count");
  }
  auto output = cast<RankedTensorType>(getResult().getType());
  const auto rank = output.getRank();
  if (!output.hasStaticShape() || rank > kWideIntMaxRank) {
    return emitOpError("requires a static output of rank at most ")
           << kWideIntMaxRank;
  }
  if (getOffsets().size() != arity || getStrides().size() != arity * rank) {
    return emitOpError(
        "requires one offset per input and one stride per output dimension");
  }
  if (llvm::any_of(getOffsets(), [](int64_t n) { return n < 0; }) ||
      llvm::any_of(getStrides(), [](int64_t n) { return n < 0; })) {
    return emitOpError("requires nonnegative offsets and strides");
  }
  for (auto [n, input] : llvm::enumerate(getInputs())) {
    auto type = cast<RankedTensorType>(input.getType());
    if (!type.hasStaticShape()) {
      return emitOpError("requires static inputs");
    }
    // UpdateSlice reads the update and starts densely, not through views.
    if (opcode == Opcode::UpdateSlice && n != 0) {
      if (n == 1) {
        if (rank == 0 || type.getRank() != rank) {
          return emitOpError("update must have the output rank");
        }
        for (int64_t k = 0; k < rank; ++k) {
          if (type.getDimSize(k) > output.getDimSize(k)) {
            return emitOpError("update exceeds output shape");
          }
        }
      } else if (type.getNumElements() != rank) {
        return emitOpError("requires one start index per output dimension");
      }
      continue;
    }
    if (!wide_int_view_fits(type.getNumElements(), getOffsets()[n], rank,
                            output.getShape(),
                            getStrides().slice(n * rank, rank))) {
      return emitOpError("view exceeds input ") << n;
    }
  }
  return success();
}

} // namespace mlir::tt::ttir
