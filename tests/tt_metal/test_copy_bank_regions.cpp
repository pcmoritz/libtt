// SPDX-License-Identifier: Apache-2.0
// ttnn::copy between row-major tensors in interleaved DRAM with the same page
// layout moves each DRAM bank's region in large chunks (libtt's
// copy_bank_regions kernel) instead of a row at a time. The copy must equal its
// input bit for bit: rows much shorter than the DRAM alignment (Qwen4-35B-A3B's
// [9, 8192, 9] short-convolution state, a page per 18-byte row), rows of a few
// KiB, page counts that leave the banks uneven, one page, and more pages than
// fit one chunk per bank, in 16- and 32-bit types; and a copy into a slot that
// held other data.
#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include <tt-metalium/mesh_device.hpp>

#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal::distributed::test {
namespace {

class CopyBankRegionsTest : public ::testing::Test {
protected:
    void SetUp() override { mesh_device_ = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1})); }

    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            mesh_device_.reset();
        }
    }

    // A ROW_MAJOR tensor in interleaved DRAM of distinct values.
    ttnn::Tensor row_major(const ttnn::Shape& shape, DataType dtype, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int32_t> value(-1000, 1000);
        std::vector<float> values(shape.volume());
        for (float& v : values) {
            v = static_cast<float>(value(rng)) / 8.0f;
        }
        const TensorSpec spec(shape, TensorLayout(dtype, PageConfig(Layout::ROW_MAJOR), {}));
        if (dtype == DataType::INT32) {
            std::vector<int32_t> ints(values.begin(), values.end());
            return ttnn::Tensor::from_vector(ints, spec).to_device(mesh_device_.get());
        }
        return ttnn::Tensor::from_vector(values, spec).to_device(mesh_device_.get());
    }

    static std::vector<uint32_t> bits(const ttnn::Tensor& t) {
        if (t.dtype() == DataType::INT32) {
            const auto v = t.cpu().to_vector<int32_t>();
            return {v.begin(), v.end()};
        }
        const auto v = t.cpu().to_vector<float>();
        std::vector<uint32_t> out(v.size());
        for (size_t i = 0; i < v.size(); ++i) {
            out[i] = std::bit_cast<uint32_t>(v[i]);
        }
        return out;
    }

    std::shared_ptr<MeshDevice> mesh_device_;
};

TEST_F(CopyBankRegionsTest, MatchesInput) {
    uint32_t seed = 1;
    for (const ttnn::Shape& shape :
         {ttnn::Shape({9, 8192, 9}), ttnn::Shape({1, 1}), ttnn::Shape({3, 7, 5}), ttnn::Shape({37, 300}),
          ttnn::Shape({1000, 33}), ttnn::Shape({2, 3000, 1})}) {
        for (DataType dtype : {DataType::BFLOAT16, DataType::FLOAT32, DataType::INT32}) {
            const ttnn::Tensor src = row_major(shape, dtype, seed++);
            ttnn::Tensor dst = row_major(shape, dtype, seed++);
            ttnn::copy(src, dst);
            EXPECT_EQ(bits(dst), bits(src)) << shape.volume() << " elements, dtype " << static_cast<int>(dtype);
            ttnn::Tensor fresh = ttnn::empty_like(src);
            ttnn::copy(src, fresh);
            EXPECT_EQ(bits(fresh), bits(src)) << shape.volume() << " elements, dtype " << static_cast<int>(dtype) << " into an empty tensor";
        }
    }
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
