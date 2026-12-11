// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/operations/experimental/wide_int/wide_int.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct WideIntParams {
    WideIntOp op;
    std::vector<WideIntView> views;
    ttnn::Shape output_shape;
    tt::tt_metal::DataType output_dtype;
    bool is_signed;
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct WideIntInputs {
    Tensor a;
    std::optional<Tensor> b;
    std::optional<Tensor> c;
};

}  // namespace ttnn::experimental::prim
