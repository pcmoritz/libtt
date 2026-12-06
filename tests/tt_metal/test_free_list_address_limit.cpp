// SPDX-License-Identifier: Apache-2.0

// An allocation whose address would be below the allocator's address limit
// fails with std::errc::not_enough_memory and leaves the free list as it was.
// It used to fail only after taking the block, which nothing gave back, so
// every such failure lost that memory for good, although running out of
// memory is reported as an error a program can recover from.

#include <gtest/gtest.h>

#include <cstdint>
#include <system_error>

#include "tt_metal/impl/allocator/algorithms/free_list_opt.hpp"

namespace {

using tt::tt_metal::allocator::FreeListOpt;

constexpr uint64_t kSize = 1 << 20;
constexpr uint64_t kAlignment = 32;

TEST(FreeListOptAddressLimit, FailedAllocationKeepsTheFreeList) {
    FreeListOpt allocator(kSize, /*offset_bytes=*/0, /*min_allocation_size=*/kAlignment, kAlignment);
    // Top-down, half of the memory lands at kSize / 2, below the limit.
    try {
        allocator.allocate(kSize / 2, /*bottom_up=*/false, /*address_limit=*/kSize / 2 + kAlignment);
        FAIL() << "the allocation below the address limit succeeded";
    } catch (const std::system_error& error) {
        EXPECT_EQ(error.code(), std::errc::not_enough_memory);
    }
    EXPECT_EQ(allocator.get_statistics().total_allocated_bytes, 0u);
    EXPECT_EQ(allocator.get_statistics().largest_free_block_bytes, kSize);
    EXPECT_EQ(allocator.allocate(kSize), std::optional<tt::tt_metal::DeviceAddr>(0));
}

}  // namespace
