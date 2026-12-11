// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#ifndef RUNTIME_LIB_TTNN_OPERATIONS_WIDE_INT_WIDE_INT_H
#define RUNTIME_LIB_TTNN_OPERATIONS_WIDE_INT_WIDE_INT_H

#include "tt/runtime/detail/ttnn/types/types.h"
#include "ttmlir/Target/TTNN/program_generated.h"

namespace tt::runtime::ttnn::operations::wide_int {
void run(const ::tt::target::ttnn::WideIntOp *op, ProgramContext &context);
} // namespace tt::runtime::ttnn::operations::wide_int

#endif // RUNTIME_LIB_TTNN_OPERATIONS_WIDE_INT_WIDE_INT_H
