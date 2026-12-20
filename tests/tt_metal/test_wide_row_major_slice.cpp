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

}  // namespace tt::tt_metal::distributed::test
