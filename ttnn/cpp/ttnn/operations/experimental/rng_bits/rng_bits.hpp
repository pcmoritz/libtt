// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental {

enum class RngAlgorithm : uint32_t { Threefry = 0, Philox = 1 };

// StableHLO's rng_bit_generator with device state: returns {bits, new_state}.
// The state is two uint64 values in a row-major UINT64 [2] tensor. w0, w1 are
// the low words and h0, h1 the high words. Element i of bits, in row-major
// order, uses word 0 for UINT32 or words 0 and 1 (low, high) for UINT64.
//
//   Threefry-2x32-20: key Threefry((w0, h0), (h1, 0x1BD11BDA)), counter (i, w1)
//   Philox-4x32-10:   key (w0, h0), counter (i, w1, 0, h1)
//
// Every state word feeds the bits, so different states draw different streams.
// The bits are tiled for UINT32 and row-major for UINT64 (rank >= 1).
// Scalar outputs arrive from the compiler as [1]. Threefry key derivation
// returns both words and runs once per core, before generating output tiles.
// new_state increments the second uint64 state element by one modulo 2^64.
// The kernels read state on the device, so a cached program draws new bits
// from each new state.
std::vector<ttnn::Tensor> rng_bits(
    const ttnn::Tensor& state,
    const ttnn::Shape& shape,
    RngAlgorithm algorithm,
    const std::optional<ttnn::MemoryConfig>& memory_config = std::nullopt,
    ttnn::DataType dtype = ttnn::DataType::UINT32);

}  // namespace ttnn::experimental
