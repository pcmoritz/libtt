// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/experimental/wide_int/device/wide_int_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// Splits the output into tiles of 64-bit lanes over the cores. On each core a reader gathers the inputs' elements
// into the lanes, the compute kernel runs the operation on the SFPU and a writer stores the lanes as the output.
struct WideIntProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const WideIntParams&, const WideIntInputs&, Tensor&);
};

// Kernel dtype codes (compile-time args e0..e2, eo).
uint32_t wide_int_dtype_code(tt::tt_metal::DataType dtype);
uint32_t wide_int_dtype_bytes(tt::tt_metal::DataType dtype);
constexpr uint32_t kWideIntMaxRank = 8;

}  // namespace ttnn::experimental::prim
