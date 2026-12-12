// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#include "operations/wide_int/wide_int.h"

#include <vector>

#include "tt/runtime/detail/ttnn/operations/utils.h"
#include "tt/runtime/detail/ttnn/ttnn.h"
#include "tt/runtime/detail/ttnn/utils.h"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/experimental/wide_int/wide_int.hpp"

namespace tt::runtime::ttnn::operations::wide_int {

bool needsTypecast(::ttnn::DataType input, ::ttnn::DataType output) {
  const auto is64 = [](::ttnn::DataType dtype) {
    return dtype == ::ttnn::DataType::INT64 ||
           dtype == ::ttnn::DataType::UINT64;
  };
  return input != output && (is64(input) || is64(output));
}

::ttnn::Tensor typecast(const ::ttnn::Tensor &input, ::ttnn::DataType output) {
  auto rowMajor = input.layout() == ::ttnn::Layout::ROW_MAJOR
                      ? input
                      : ::ttnn::to_layout(input, ::ttnn::Layout::ROW_MAJOR);
  return ::ttnn::experimental::wide_int_eltwise(
      ::ttnn::experimental::WideIntOp::Copy, {rowMajor}, output,
      /*is_signed=*/input.dtype() != ::ttnn::DataType::UINT64 &&
          input.dtype() != ::ttnn::DataType::UINT32);
}

void run(const ::tt::target::ttnn::WideIntOp *op, ProgramContext &context) {
  ProgramTensorPool &tensorPool = context.getTensorPool();
  std::vector<::ttnn::Tensor> inputs;
  for (const auto *input : *op->inputs()) {
    inputs.push_back(tensorPool.getTTNNTensorAndValidate(input));
  }
  const ::ttnn::Shape shape =
      ::tt::runtime::ttnn::operations::utils::toTTNNShape(
          *op->out()->desc()->shape());
  const size_t rank = shape.rank();
  std::vector<::ttnn::experimental::WideIntView> views;
  for (size_t n = 0; n < inputs.size(); ++n) {
    ::ttnn::experimental::WideIntView view;
    view.offset = static_cast<uint64_t>(op->offsets()->Get(n));
    for (size_t k = 0; k < rank; ++k) {
      view.strides.push_back(
          static_cast<uint64_t>(op->strides()->Get(n * rank + k)));
    }
    views.push_back(std::move(view));
  }
  const ::ttnn::DataType outputDataType =
      ::tt::runtime::ttnn::utils::toTTNNDataType(
          op->out()->desc()->layout()->memory_desc()->data_type());
  std::optional<::ttnn::MemoryConfig> outputMemoryConfig =
      ::tt::runtime::ttnn::utils::createMemoryConfigIfNeeded(
          ::tt::runtime::ttnn::utils::getTensorRefMemoryConfig(op->out()));
  ::ttnn::Tensor out = ::ttnn::experimental::wide_int(
      static_cast<::ttnn::experimental::WideIntOp>(op->opcode()), inputs,
      views, shape, outputDataType, op->is_signed(), outputMemoryConfig);
  tensorPool.insertTTNNTensorAndValidate(op->out(), out);
}

} // namespace tt::runtime::ttnn::operations::wide_int
