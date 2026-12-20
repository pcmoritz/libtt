// SPDX-License-Identifier: Apache-2.0

// Prod over N or C used to initialize its output with a host write during
// trace capture in SGLang-TorchTPU's speculative decoding warmup.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "ttnn/operations/reduction/prod/prod.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace tt::tt_metal::distributed::test {
namespace {

TEST(ProdTrace, WritesEveryOutputTileOnReplay) {
    auto mesh = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}), DEFAULT_L1_SMALL_SIZE, 8 << 20);
    mesh->enable_program_cache();
    auto& queue = mesh->mesh_command_queue();
    constexpr uint32_t rows = 35, cols = 67, factors = 6;
    for (const auto dtype : {DataType::BFLOAT16, DataType::FLOAT32}) {
        for (uint32_t axis : {0u, 1u}) {
            const uint32_t n = axis == 0 ? factors : 2;
            const uint32_t c = axis == 0 ? 2 : factors;
            const TensorSpec spec(ttnn::Shape({n, c, rows, cols}), TensorLayout(dtype, PageConfig(Layout::TILE), {}));
            std::vector<float> input(n * c * rows * cols);
            std::vector<float> expected(2 * rows * cols, 1.0f);
            for (uint32_t i = 0; i < input.size(); ++i) {
                const uint32_t plane = i / (rows * cols);
                const uint32_t out_plane = axis == 0 ? plane % c : plane / c;
                input[i] = (i % 11 == 0) ? -2.0f : (i % 13 == 0 ? 0.5f : 1.0f);
                expected[out_plane * rows * cols + i % (rows * cols)] *= input[i];
            }
            auto x = ttnn::Tensor::from_vector(input, spec).to_device(mesh.get());
            auto product = [&]() { return ttnn::prod(x, axis, /*keepdim=*/true); };
            EXPECT_EQ(product().cpu().to_vector<float>(), expected);
            const auto trace = mesh->begin_mesh_trace(queue);
            const auto result = product();
            mesh->end_mesh_trace(queue, trace);
            for (int replay = 0; replay < 2; ++replay) {
                // Double each factor in place. Every product is nonzero and
                // scales by 2^factors, so a stale tile cannot pass the check.
                for (float& value : input) {
                    value *= 2.0f;
                }
                for (float& value : expected) {
                    value *= 1u << factors;
                }
                const auto updated = ttnn::Tensor::from_vector(input, spec);
                ttnn::copy_to_device(updated, x);
                mesh->replay_mesh_trace(queue, trace, /*blocking=*/true);
                EXPECT_EQ(result.cpu().to_vector<float>(), expected) << "axis " << axis << ", replay " << replay;
            }
            mesh->release_mesh_trace(trace);
        }
    }
    mesh->close();
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
