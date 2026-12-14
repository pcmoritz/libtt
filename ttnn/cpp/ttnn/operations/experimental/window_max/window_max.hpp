// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

struct WindowMaxParams {
    Shape shape;
    std::vector<int32_t> sizes, strides, dilations, base_dilations, padding;
    uint32_t predicate;
    std::vector<MemoryConfig> memory_configs;
};

// (values, init) -> maxima, (values, indices, init, init_index) -> maxima and
// indices. With values alone, return flat positions for the backward scatter.
std::vector<Tensor> window_max(const std::vector<Tensor>& inputs, const WindowMaxParams& params);

} // namespace ttnn::experimental
