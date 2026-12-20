// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <tt-metalium/mesh_device.hpp>

#include "ttnn/operations/data_movement/slice/slice.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal::distributed::test {

TEST(WideRowMajorSlice, UnalignedChunks) {
    auto device = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}));
    // Two full rows cannot fit in one core's L1. Exercise both full and partial final chunks.
    constexpr uint32_t rows = 3, width = 262144 + 32;
    std::vector<int32_t> values(rows * width);
    std::iota(values.begin(), values.end(), 0);
    const TensorSpec spec(ttnn::Shape({rows, width}), TensorLayout(DataType::INT32, PageConfig(Layout::ROW_MAJOR), {}));
    auto input = ttnn::Tensor::from_vector(values, spec).to_device(device.get());
    for (uint32_t start : {1u, 8u, 16u, 17u}) {
        for (uint32_t count : {101u, 262144u, 261112u}) {
            const ttsl::SmallVector<uint32_t> begins = {0, start}, ends = {rows, start + count}, step = {1, 1};
            auto output = ttnn::slice(input, begins, ends, step).cpu().to_vector<int32_t>();
            ASSERT_EQ(output.size(), rows * count);
            for (uint32_t row = 0; row < rows; ++row) {
                auto first = values.begin() + row * width + start;
                EXPECT_TRUE(std::equal(first, first + count, output.begin() + row * count))
                    << "start=" << start << " count=" << count << " row=" << row;
            }
        }
    }
    device->close();
}

TEST(WideRowMajorSlice, StridedColumns) {
    auto device = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}));
    // Force reuse of both entries across chunk and row boundaries on the same core.
    const CoreRangeSet one_core(CoreRange({0, 0}, {0, 0}));
    constexpr uint32_t rows = 3;
    for (uint32_t width : {200000u, 400003u}) {
        std::vector<int32_t> values(rows * width);
        std::iota(values.begin(), values.end(), 0);
        const TensorSpec spec(
            ttnn::Shape({rows, width}), TensorLayout(DataType::INT32, PageConfig(Layout::ROW_MAJOR), {}));
        auto input = ttnn::Tensor::from_vector(values, spec).to_device(device.get());
        for (uint32_t start : {0u, 1u}) {
            const ttsl::SmallVector<uint32_t> begins = {0, start}, ends = {rows, width}, step = {1, 2};
            auto output = ttnn::slice(input, begins, ends, step, std::nullopt, std::nullopt, std::nullopt, one_core)
                              .cpu()
                              .to_vector<int32_t>();
            const uint32_t count = (width - start + 1) / 2;
            ASSERT_EQ(output.size(), rows * count);
            for (uint32_t i = 0; i < output.size(); ++i) {
                ASSERT_EQ(output[i], static_cast<int32_t>(i / count * width + 2 * (i % count) + start));
            }
        }
    }
    device->close();
}

TEST(WideRowMajorSlice, StridedOuterDimensions) {
    auto device = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1}));
    constexpr uint32_t width = 32797;
    std::vector<int32_t> values(6 * width);
    std::iota(values.begin(), values.end(), 0);
    const TensorSpec spec(
        ttnn::Shape({2, 1, 1, 3, width}), TensorLayout(DataType::INT32, PageConfig(Layout::ROW_MAJOR), {}));
    auto input = ttnn::Tensor::from_vector(values, spec).to_device(device.get());
    // Exercise contiguous columns, unaligned chunk boundaries, and a stride larger than a chunk.
    for (uint32_t stride : {1u, 3u, 4099u}) {
        const ttsl::SmallVector<uint32_t> begins = {0, 0, 0, 0, 13}, ends = {2, 1, 1, 3, width - 5};
        const ttsl::SmallVector<uint32_t> steps = {1, 1, 1, 2, stride};
        auto output = ttnn::slice(input, begins, ends, steps).cpu().to_vector<int32_t>();
        std::vector<int32_t> expected;
        for (uint32_t row : {0u, 2u, 3u, 5u}) {
            for (uint32_t x = 13; x < width - 5; x += stride) {
                expected.push_back(values[row * width + x]);
            }
        }
        EXPECT_EQ(output, expected) << "stride=" << stride;
    }
    device->close();
}

}  // namespace tt::tt_metal::distributed::test
