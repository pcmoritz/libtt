// SPDX-License-Identifier: Apache-2.0

// INT64/UINT64 tensors hold 64-bit integers exactly on the device, row-major and tiled, and
// ttnn::experimental::wide_int computes on them in 64 bits: element-wise arithmetic, bitwise, shift, comparison
// and where operations with broadcasting, typecasts to and from the other dtypes, and strided views (slice,
// permute). Qwen4's N-gram hash (token * 63-bit multiplier, xor, remainder) must match the host.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include <tt-metalium/mesh_device.hpp>

#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/experimental/wide_int/wide_int.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal::distributed::test {
namespace {

using ttnn::experimental::WideIntOp;
using ttnn::experimental::WideIntView;

class WideIntTest : public ::testing::Test {
protected:
    void SetUp() override { mesh_device_ = MeshDevice::create(MeshDeviceConfig(MeshShape{1, 1})); }

    void TearDown() override {
        if (mesh_device_) {
            mesh_device_->close();
            mesh_device_.reset();
        }
    }

    template <typename T>
    ttnn::Tensor put(const std::vector<T>& values, const std::vector<uint32_t>& shape, Layout layout = Layout::ROW_MAJOR) {
        const TensorSpec spec(
            ttnn::Shape(shape), TensorLayout(convert_to_data_type<T>(), PageConfig(layout), MemoryConfig{}));
        return ttnn::Tensor::from_vector(values, spec).to_device(mesh_device_.get());
    }

    std::shared_ptr<MeshDevice> mesh_device_;
};

constexpr int64_t kEdges[] = {0, 1, -1, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
                              int64_t{1} << 32, -(int64_t{1} << 32), 0xFFFFFFFFll};

std::vector<int64_t> random_int64(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<int64_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = i < std::size(kEdges) ? kEdges[i] : static_cast<int64_t>(rng());
    }
    return v;
}

TEST_F(WideIntTest, RejectsInvalidViewsAndOpcodes) {
    const auto input = put<int64_t>({1, 2, 3, 4}, {4});
    auto copy = [&](WideIntView view, ttnn::Shape shape = ttnn::Shape({2})) {
        return ttnn::experimental::wide_int(WideIntOp::Copy, {input}, {view}, shape, DataType::INT64, true);
    };
    EXPECT_ANY_THROW(copy({4, {0}}));
    EXPECT_ANY_THROW(copy({1, {3}}));
    EXPECT_ANY_THROW(copy({0, {std::numeric_limits<uint64_t>::max()}}));
    EXPECT_ANY_THROW(copy({0, {uint64_t{1} << 63}}, ttnn::Shape({3})));
    EXPECT_ANY_THROW(copy({0, {}}));
    for (uint32_t opcode : {6u, 25u, 36u, 43u, 52u, 0xFFFFFFFFu}) {
        EXPECT_ANY_THROW(
            ttnn::experimental::wide_int(
                static_cast<WideIntOp>(opcode), {input}, {{0, {1}}}, ttnn::Shape({2}), DataType::INT64, true));
    }
    EXPECT_ANY_THROW(
        ttnn::experimental::wide_int(WideIntOp::Add, {input}, {{0, {1}}}, ttnn::Shape({2}), DataType::INT64, true));
    EXPECT_EQ(copy({1, {2}}).cpu().to_vector<int64_t>(), (std::vector<int64_t>{2, 4}));
    EXPECT_EQ(copy({3, {0}}).cpu().to_vector<int64_t>(), (std::vector<int64_t>{4, 4}));
}

TEST_F(WideIntTest, Int64RoundTripsRowMajorAndTiled) {
    for (Layout layout : {Layout::ROW_MAJOR, Layout::TILE}) {
        const auto values = random_int64(3 * 37, 1);
        const auto back = put(values, {3, 37}, layout).cpu().to_vector<int64_t>();
        EXPECT_EQ(back, values) << layout;
        std::vector<uint64_t> u(values.begin(), values.end());
        EXPECT_EQ(put(u, {3, 37}, layout).cpu().to_vector<uint64_t>(), u) << layout;
    }
}

TEST_F(WideIntTest, CopyMovesAll64Bits) {
    // Trace input slots are refreshed with ttnn::copy.
    const auto values = random_int64(5 * 41, 7);
    const ttnn::Tensor src = put(values, {5, 41});
    const ttnn::Tensor dst = put(std::vector<int64_t>(values.size(), 0), {5, 41});
    ttnn::copy(src, dst);
    EXPECT_EQ(dst.cpu().to_vector<int64_t>(), values);
    std::vector<uint64_t> u(values.begin(), values.end());
    const ttnn::Tensor usrc = put(u, {5, 41});
    const ttnn::Tensor udst = put(std::vector<uint64_t>(u.size(), 0), {5, 41});
    ttnn::copy(usrc, udst);
    EXPECT_EQ(udst.cpu().to_vector<uint64_t>(), u);
}

TEST_F(WideIntTest, SignAndClamp) {
    const auto x = random_int64(2 * 33, 8);
    std::vector<int64_t> lo(x.size()), hi(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        lo[i] = -static_cast<int64_t>(i) * (int64_t{1} << 40);
        hi[i] = static_cast<int64_t>(i) * (int64_t{1} << 41);
    }
    const auto sign = ttnn::experimental::wide_int_eltwise(WideIntOp::Sign, {put(x, {2, 33})}, DataType::INT64, true)
                          .cpu()
                          .to_vector<int64_t>();
    const auto clamp = ttnn::experimental::wide_int_eltwise(
                           WideIntOp::Clamp, {put(lo, {2, 33}), put(x, {2, 33}), put(hi, {2, 33})}, DataType::INT64, true)
                           .cpu()
                           .to_vector<int64_t>();
    for (size_t i = 0; i < x.size(); ++i) {
        EXPECT_EQ(sign[i], (x[i] > 0) - (x[i] < 0)) << i;
        EXPECT_EQ(clamp[i], std::min(std::max(x[i], lo[i]), hi[i])) << i;
    }
}

// Every operation, signed and unsigned, as the scalar 64-bit code computes it.
uint64_t reference(WideIntOp op, uint64_t a, uint64_t b, uint64_t c, bool is_signed) {
    const int64_t sa = static_cast<int64_t>(a), sb = static_cast<int64_t>(b);
    auto lt = [&](uint64_t x, uint64_t y) {
        return is_signed ? static_cast<int64_t>(x) < static_cast<int64_t>(y) : x < y;
    };
    switch (op) {
        case WideIntOp::Copy: return a;
        case WideIntOp::Neg: return 0 - a;
        case WideIntOp::BitwiseNot: return ~a;
        case WideIntOp::Abs: return is_signed && sa < 0 ? 0 - a : a;
        case WideIntOp::Sign: return a == 0 ? 0 : (is_signed && sa < 0 ? ~0ull : 1);
        case WideIntOp::HighWord: return a >> 32;
        case WideIntOp::JoinWords: return (a & 0xFFFFFFFFull) | (b << 32);
        case WideIntOp::Add: return a + b;
        case WideIntOp::Sub: return a - b;
        case WideIntOp::Mul: return a * b;
        case WideIntOp::Div:
            if (b == 0) {
                return ~0ull;
            }
            if (is_signed) {
                return sa == std::numeric_limits<int64_t>::min() && sb == -1 ? a : static_cast<uint64_t>(sa / sb);
            }
            return a / b;
        case WideIntOp::Rem:
            if (b == 0) {
                return a;
            }
            if (is_signed) {
                return sb == -1 ? 0 : static_cast<uint64_t>(sa % sb);
            }
            return a % b;
        case WideIntOp::Mod: {
            if (b == 0) {
                return 0;
            }
            const auto r = reference(WideIntOp::Rem, a, b, c, is_signed);
            return is_signed && r != 0 && (sa < 0) != (sb < 0) ? r + b : r;
        }
        case WideIntOp::BitwiseAnd: return a & b;
        case WideIntOp::BitwiseOr: return a | b;
        case WideIntOp::BitwiseXor: return a ^ b;
        case WideIntOp::ShiftLeft: return b >= 64 ? 0 : a << b;
        case WideIntOp::ShiftRightArithmetic: return b >= 64 ? (sa < 0 ? ~0ull : 0) : static_cast<uint64_t>(sa >> b);
        case WideIntOp::ShiftRightLogical: return b >= 64 ? 0 : a >> b;
        case WideIntOp::Min: return lt(a, b) ? a : b;
        case WideIntOp::Max: return lt(b, a) ? a : b;
        case WideIntOp::Eq: return a == b;
        case WideIntOp::Ne: return a != b;
        case WideIntOp::Lt: return lt(a, b);
        case WideIntOp::Le: return !lt(b, a);
        case WideIntOp::Gt: return lt(b, a);
        case WideIntOp::Ge: return !lt(a, b);
        case WideIntOp::Where: return a != 0 ? b : c;
        case WideIntOp::Clamp: {
            const uint64_t x = lt(b, a) ? a : b;
            return lt(c, x) ? c : x;
        }
        default: ADD_FAILURE() << "no reference"; return 0;
    }
}

// Every operation on short rows (several per tile), long rows (cut into segments), a single long row and a
// scalar, signed (INT64) and unsigned (UINT64), on edge values, random values and small shift amounts.
TEST_F(WideIntTest, AllOpsAllShapes) {
    const std::vector<std::vector<uint32_t>> shapes = {{5, 37}, {3, 1100}, {4096}, {}};
    const std::vector<WideIntOp> ops = {
        WideIntOp::Copy, WideIntOp::Neg, WideIntOp::BitwiseNot, WideIntOp::Abs, WideIntOp::Sign, WideIntOp::Add,
        WideIntOp::Sub, WideIntOp::Mul, WideIntOp::Div, WideIntOp::Rem, WideIntOp::BitwiseAnd, WideIntOp::BitwiseOr,
        WideIntOp::BitwiseXor, WideIntOp::HighWord, WideIntOp::JoinWords, WideIntOp::Mod,
        WideIntOp::ShiftLeft, WideIntOp::ShiftRightArithmetic, WideIntOp::ShiftRightLogical, WideIntOp::Min,
        WideIntOp::Max, WideIntOp::Eq, WideIntOp::Ne, WideIntOp::Lt, WideIntOp::Le, WideIntOp::Gt, WideIntOp::Ge,
        WideIntOp::Where, WideIntOp::Clamp};
    std::mt19937_64 rng(100);
    for (const auto& shape : shapes) {
        size_t n = 1;
        for (uint32_t d : shape) {
            n *= d;
        }
        for (bool is_signed : {true, false}) {
            const DataType dtype = is_signed ? DataType::INT64 : DataType::UINT64;
            // Stagger the edge cases so they meet independent full-width values.
            auto values = [&](size_t edge_slot) {
                std::vector<uint64_t> v(n);
                for (size_t i = 0; i < n; ++i) {
                    v[i] = i % 5 == edge_slot ? static_cast<uint64_t>(kEdges[i % std::size(kEdges)]) : rng();
                }
                return v;
            };
            const auto a = values(1), c = values(3);
            auto b = values(2);
            for (size_t i = 0; i < n; i += 3) {
                b[i] %= 70;  // Exercise shifts on both sides of 32 and 64.
            }
            auto upload = [&](const std::vector<uint64_t>& v) {
                if (is_signed) {
                    return put(std::vector<int64_t>(v.begin(), v.end()), shape);
                }
                return put(v, shape);
            };
            const auto ta = upload(a), tb = upload(b), tc = upload(c);
            for (WideIntOp op : ops) {
                const auto code = static_cast<uint32_t>(op);
                std::vector<ttnn::Tensor> in = {ta};
                if (op >= WideIntOp::Add && op < WideIntOp::BitcastToFloat64) {
                    in.push_back(tb);
                }
                if (op == WideIntOp::Where || op == WideIntOp::Clamp) {
                    in.push_back(tc);
                }
                const auto out = ttnn::experimental::wide_int_eltwise(op, in, dtype, is_signed).cpu();
                const auto got = is_signed ? [&] {
                    const auto g = out.to_vector<int64_t>();
                    return std::vector<uint64_t>(g.begin(), g.end());
                }()
                                           : out.to_vector<uint64_t>();
                ASSERT_EQ(got.size(), n);
                size_t bad = 0;
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t want = reference(op, a[i], b[i], c[i], is_signed);
                    if (got[i] != want && bad++ < 3) {
                        ADD_FAILURE() << "op " << code << (is_signed ? " signed" : " unsigned") << " shape rank "
                                      << shape.size() << " element " << i << ": " << got[i] << " vs " << want
                                      << " (a " << a[i] << " b " << b[i] << ")";
                    }
                }
                EXPECT_EQ(bad, 0u) << "op " << code << (is_signed ? " signed" : " unsigned");
            }
        }
    }
}

TEST_F(WideIntTest, BinaryOpsBroadcast) {
    const auto a = random_int64(4 * 33, 2);
    auto b = random_int64(33, 3);
    b[5] = 0;
    b[6] = -1;
    const auto ta = put(a, {4, 33});
    const auto tb = put(b, {1, 33});
    for (WideIntOp op :
         {WideIntOp::Add, WideIntOp::Sub, WideIntOp::Mul, WideIntOp::Div, WideIntOp::Rem, WideIntOp::BitwiseAnd,
          WideIntOp::BitwiseOr, WideIntOp::BitwiseXor, WideIntOp::Min, WideIntOp::Max, WideIntOp::Lt, WideIntOp::Eq,
          WideIntOp::Ge}) {
        const auto got = ttnn::experimental::wide_int_eltwise(op, {ta, tb}, DataType::INT64, true)
                             .cpu()
                             .to_vector<int64_t>();
        ASSERT_EQ(got.size(), a.size());
        size_t bad = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const int64_t want = static_cast<int64_t>(reference(op, a[i], b[i % 33], 0, /*is_signed=*/true));
            if (got[i] != want && bad++ < 4) {
                ADD_FAILURE() << "op " << static_cast<int>(op) << " element " << i << ": " << got[i] << " vs " << want;
            }
        }
        EXPECT_EQ(bad, 0u) << "op " << static_cast<int>(op);
    }
}

TEST_F(WideIntTest, Typecasts) {
    const auto a = random_int64(70, 4);
    const auto ta = put(a, {70});
    const auto i32 = ttnn::experimental::wide_int_eltwise(WideIntOp::Copy, {ta}, DataType::INT32, true)
                         .cpu()
                         .to_vector<int32_t>();
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_EQ(i32[i], static_cast<int32_t>(a[i])) << i;
    }
    std::vector<int32_t> narrow = {0, 1, -1, 2147483647, -2147483647 - 1, 12345};
    const auto wide = ttnn::experimental::wide_int_eltwise(WideIntOp::Copy, {put(narrow, {6})}, DataType::INT64, true)
                          .cpu()
                          .to_vector<int64_t>();
    for (size_t i = 0; i < narrow.size(); ++i) {
        EXPECT_EQ(wide[i], narrow[i]) << i;
    }
    std::vector<uint32_t> unarrow = {0, 1, 0xFFFFFFFFu, 0x80000000u};
    const auto uwide =
        ttnn::experimental::wide_int_eltwise(WideIntOp::Copy, {put(unarrow, {4})}, DataType::UINT64, false)
            .cpu()
            .to_vector<uint64_t>();
    for (size_t i = 0; i < unarrow.size(); ++i) {
        EXPECT_EQ(uwide[i], unarrow[i]) << i;
    }
    std::vector<float> f = {0.0f, 1.5f, -1.5f, 3.0e9f, -3.0e9f, 1.0e30f};
    const auto fi = ttnn::experimental::wide_int_eltwise(WideIntOp::Copy, {put(f, {6})}, DataType::INT64, true)
                        .cpu()
                        .to_vector<int64_t>();
    const int64_t fwant[] = {0, 1, -1, 3000000000ll, -3000000000ll, std::numeric_limits<int64_t>::max()};
    for (size_t i = 0; i < f.size(); ++i) {
        EXPECT_EQ(fi[i], fwant[i]) << i;
    }
    const auto back = ttnn::experimental::wide_int_eltwise(WideIntOp::Copy, {put(std::vector<int64_t>{-3, 1ll << 40}, {2})},
                                                           DataType::FLOAT32, true)
                          .cpu()
                          .to_vector<float>();
    EXPECT_EQ(back[0], -3.0f);
    EXPECT_EQ(back[1], static_cast<float>(1ll << 40));
}

TEST_F(WideIntTest, ViewsSliceAndPermute) {
    std::vector<int64_t> a(6 * 5);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = (static_cast<int64_t>(i) << 40) + 7;
    }
    const auto ta = put(a, {6, 5});
    // Transpose to [5, 6]: output (i, j) reads input (j, i) = j * 5 + i.
    const auto t = ttnn::experimental::wide_int(
                       WideIntOp::Copy, {ta}, {WideIntView{.offset = 0, .strides = {1, 5}}}, ttnn::Shape({5, 6}),
                       DataType::INT64, true)
                       .cpu()
                       .to_vector<int64_t>();
    for (uint32_t i = 0; i < 5; ++i) {
        for (uint32_t j = 0; j < 6; ++j) {
            EXPECT_EQ(t[i * 6 + j], a[j * 5 + i]);
        }
    }
    // Last column as [6, 1]: offset 4, stride 5.
    const auto s = ttnn::experimental::wide_int(
                       WideIntOp::Copy, {ta}, {WideIntView{.offset = 4, .strides = {5, 0}}}, ttnn::Shape({6, 1}),
                       DataType::INT64, true)
                       .cpu()
                       .to_vector<int64_t>();
    for (uint32_t i = 0; i < 6; ++i) {
        EXPECT_EQ(s[i], a[i * 5 + 4]);
    }
}

TEST_F(WideIntTest, WhereSelects) {
    std::vector<int64_t> a = {1ll << 50, 2, 3, 4};
    std::vector<int64_t> b = {-5, -(1ll << 45), -7, -8};
    std::vector<bfloat16> cond = {bfloat16(1.0f), bfloat16(0.0f), bfloat16(-2.0f), bfloat16(0.0f)};
    const auto got = ttnn::experimental::wide_int_eltwise(
                         WideIntOp::Where, {put(cond, {4}), put(a, {4}), put(b, {4})}, DataType::INT64, true)
                         .cpu()
                         .to_vector<int64_t>();
    EXPECT_EQ(got, (std::vector<int64_t>{1ll << 50, -(1ll << 45), 3, -8}));
}

TEST_F(WideIntTest, NgramHashMatchesHost) {
    // tokens [T, 3] times multipliers below 2^63 / vocab, xor, remainder by primes near 1e7.
    const uint32_t T = 257;
    std::mt19937_64 rng(5);
    std::vector<int64_t> tokens(T * 3);
    for (auto& t : tokens) {
        t = static_cast<int64_t>(rng() % 248320);
    }
    const std::vector<int64_t> mult = {33350356283905ll, 20916434706183ll, 4120394562887ll};
    const std::vector<int64_t> sizes = {10000019, 10000079, 10000103, 10000121};
    const auto tt = put(tokens, {T, 3});
    const auto tm = put(mult, {1, 3});
    const auto prod = ttnn::experimental::wide_int_eltwise(WideIntOp::Mul, {tt, tm}, DataType::INT64, true);
    auto column = [&](uint32_t c) {
        return ttnn::experimental::wide_int(
            WideIntOp::Copy, {prod}, {WideIntView{.offset = c, .strides = {3, 0}}}, ttnn::Shape({T, 1}),
            DataType::INT64, true);
    };
    const auto mix = ttnn::experimental::wide_int_eltwise(
        WideIntOp::BitwiseXor,
        {ttnn::experimental::wide_int_eltwise(WideIntOp::BitwiseXor, {column(0), column(1)}, DataType::INT64, true),
         column(2)},
        DataType::INT64,
        true);
    const auto ids =
        ttnn::experimental::wide_int_eltwise(WideIntOp::Rem, {mix, put(sizes, {1, 4})}, DataType::INT32, true)
            .cpu()
            .to_vector<int32_t>();
    ASSERT_EQ(ids.size(), T * 4);
    size_t bad = 0;
    for (uint32_t i = 0; i < T; ++i) {
        const int64_t m = (tokens[i * 3] * mult[0]) ^ (tokens[i * 3 + 1] * mult[1]) ^ (tokens[i * 3 + 2] * mult[2]);
        for (uint32_t h = 0; h < 4; ++h) {
            if (ids[i * 4 + h] != static_cast<int32_t>(m % sizes[h]) && bad++ < 4) {
                ADD_FAILURE() << i << "," << h << ": " << ids[i * 4 + h] << " vs " << m % sizes[h];
            }
        }
    }
    EXPECT_EQ(bad, 0u);
}

}  // namespace
}  // namespace tt::tt_metal::distributed::test
