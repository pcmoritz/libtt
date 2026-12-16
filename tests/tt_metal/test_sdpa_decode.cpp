// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/mesh_device.hpp>

#include "ttnn/command_list.hpp"
#include "ttnn/operations/transformer/sdpa_decode/sdpa_decode.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal::distributed::test {
namespace {

TEST(SdpaDecode, RecordAndReplay) {
    auto device = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}));
    device->enable_program_cache();
    {
        auto tile = [&](const ttnn::Shape& shape, const std::vector<float>& data, MemoryConfig memory = {}) {
            const TensorSpec spec(shape, TensorLayout(DataType::BFLOAT16, Layout::TILE, memory));
            return ttnn::Tensor::from_vector(data, spec, device.get());
        };
        auto index = [&](const ttnn::Shape& shape, const std::vector<int32_t>& data) {
            const TensorSpec spec(shape, TensorLayout(DataType::INT32, Layout::ROW_MAJOR, MemoryConfig{}));
            return ttnn::Tensor::from_vector(data, spec, device.get());
        };

        // Zero scores give a uniform average. The paged cache holds [K | V] rows in two
        // reversed pages. Only the visible window [24, 47] has V = 1, so the result
        // detects an incorrect row stride or either mask missing from the same chunk.
        constexpr uint32_t dim = 64;
        auto q = tile(ttnn::Shape{1, 1, 32, dim}, std::vector<float>(32 * dim), ttnn::L1_MEMORY_CONFIG);
        std::vector<float> values(64 * dim);
        std::fill_n(values.begin(), 24 * dim, 1.0f);
        auto plain_kv = tile(ttnn::Shape{1, 1, 64, dim}, values);
        auto pos = index(ttnn::Shape{1}, {47});
        auto pages = index(ttnn::Shape{1, 2}, {1, 0});
        std::vector<float> rows(64 * 2 * dim);
        for (uint32_t i = 24; i <= 47; ++i) {
            const uint32_t row = (i + 32) % 64;
            std::fill_n(rows.begin() + (2 * row + 1) * dim, dim, 1.0f);
        }
        auto kv = tile(ttnn::Shape{2, 1, 32, 2 * dim}, rows);
        const ttnn::operations::transformer::SDPAProgramConfig config{
            device->compute_with_storage_grid_size(), std::nullopt, 32, 0, false, 1};

        ttnn::command_list::CommandListBuilder builder(*device);
        ttnn::Tensor plain, paged;
        {
            auto scope = builder.record_scope();
            ttnn::command_list::CmdListBindScope query(
                "scaled_dot_product_attention_decode", {{"q", "input_tensor_q", q}});
            plain = ttnn::transformer::scaled_dot_product_attention_decode(
                q, plain_kv, plain_kv, true, std::nullopt, {}, pos);
            query.finish();
            ttnn::command_list::CmdListBindScope position(
                "paged_scaled_dot_product_attention_decode", {{"pos", "cur_pos_tensor", pos}});
            paged = ttnn::transformer::paged_scaled_dot_product_attention_decode(
                q, kv, kv, pages, true, std::nullopt, pos, std::nullopt, std::nullopt, 24, std::nullopt, config);
            position.finish();
        }
        auto list = builder.build();
        auto check = [&](const ttnn::Tensor& output, float expected) {
            const auto actual = output.cpu().to_vector<float>();
            ASSERT_EQ(actual.size(), 32 * dim);
            for (float x : actual) {
                ASSERT_NEAR(x, expected, 0.02f);
            }
        };
        list.enqueue(true);
        check(plain, 0.5f);
        check(paged, 1.0f);

        // With Q = 1, plain attention favors the first 24 keys by exp(8).
        // Moving the paged window to [0, 23] leaves only zeros.
        auto q1 = tile(q.logical_shape(), std::vector<float>(32 * dim, 1.0f), ttnn::L1_MEMORY_CONFIG);
        auto pos1 = index(ttnn::Shape{1}, {23});
        list.update_args({{"q", q1}, {"pos", pos1}});
        list.enqueue(true);
        check(plain, 1.0f);
        check(paged, 0.0f);
    }
    device->close();
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
