// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "operations/pool/window_max.h"

#include "tt/runtime/detail/ttnn/operations/utils.h"
#include "tt/runtime/detail/ttnn/ttnn.h"
#include "tt/runtime/detail/ttnn/utils.h"
#include "ttnn/operations/experimental/window_max/window_max.hpp"

namespace tt::runtime::ttnn::operations::pool {

void run(const ::tt::target::ttnn::WindowMaxOp *op, ProgramContext &context) {
  auto &pool = context.getTensorPool();
  std::vector<::ttnn::Tensor> inputs;
  for (auto *input : *op->inputs())
    inputs.push_back(pool.getTTNNTensorAndValidate(input));
  std::vector<::ttnn::MemoryConfig> configs;
  for (auto *output : *op->outputs())
    configs.push_back(
        ::tt::runtime::ttnn::utils::createMemoryConfigIfNeeded(
            ::tt::runtime::ttnn::utils::getTensorRefMemoryConfig(output))
            .value_or(::ttnn::DRAM_MEMORY_CONFIG));
  auto array = [](const auto *attr) {
    return std::vector<int32_t>(attr->begin(), attr->end());
  };
  auto shape =
      operations::utils::toTTNNShape(*op->outputs()->Get(0)->desc()->shape());
  auto outputs = ::ttnn::experimental::window_max(
      inputs,
      {shape, array(op->window_dimensions()), array(op->window_strides()),
       array(op->window_dilations()), array(op->base_dilations()),
       array(op->padding()), op->predicate(), configs});
  for (size_t i = 0; i < outputs.size(); ++i)
    pool.insertTTNNTensorAndValidate(op->outputs()->Get(i), outputs[i]);
}
} // namespace tt::runtime::ttnn::operations::pool
