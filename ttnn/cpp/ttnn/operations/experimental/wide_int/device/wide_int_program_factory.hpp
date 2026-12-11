// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/experimental/wide_int/device/wide_int_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// Splits the output rows over the cores. Each core's data movement kernel reads its inputs' elements through
// a cached window of each input's pages, computes in 64 bits and writes its output rows window by window.
struct WideIntProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const WideIntParams&, const WideIntInputs&, Tensor&);
};

// Kernel dtype codes (compile-time args e0..e2, eo).
uint32_t wide_int_dtype_code(tt::tt_metal::DataType dtype);
uint32_t wide_int_dtype_bytes(tt::tt_metal::DataType dtype);
constexpr uint32_t kWideIntMaxRank = 8;

}  // namespace ttnn::experimental::prim
