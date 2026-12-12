// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#ifndef RUNTIME_LIB_TTNN_OPERATIONS_WIDE_INT_WIDE_INT_H
#define RUNTIME_LIB_TTNN_OPERATIONS_WIDE_INT_WIDE_INT_H

#include "tt/runtime/detail/ttnn/types/types.h"
#include "ttmlir/Target/TTNN/program_generated.h"

namespace tt::runtime::ttnn::operations::wide_int {
// TTNN typecast has no 64-bit integers. Device conversions use a row-major
// wide_int Copy; callers handle their destination layout afterward.
bool needsTypecast(::ttnn::DataType input, ::ttnn::DataType output);
::ttnn::Tensor typecast(const ::ttnn::Tensor &input, ::ttnn::DataType output);

void run(const ::tt::target::ttnn::WideIntOp *op, ProgramContext &context);
} // namespace tt::runtime::ttnn::operations::wide_int

#endif // RUNTIME_LIB_TTNN_OPERATIONS_WIDE_INT_WIDE_INT_H
