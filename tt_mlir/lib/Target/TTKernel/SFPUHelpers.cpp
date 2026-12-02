// SPDX-FileCopyrightText: © 2026 libtt authors
// SPDX-License-Identifier: Apache-2.0

// The C++ that TTKernelToCpp emits into D2M compute kernels with libtt's
// fused SFPU chains (see ttmlir/D2MFusion.h).

#include "ttmlir/D2MFusion.h"

namespace {

// Helpers for fused SFPU chains (D2MToTTKernel's fuseSFPUChains), math
// thread only, with raw-vector forms for the chains' SFPI ops. rsqrt: the
// SQRT_23-bits estimate with a reciprocal refinement; recip: two Newton steps
// on approx_recip.
static const char *const kLibttSfpuHelpers = R"libtt(#ifdef TRISC_MATH
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"
namespace libtt_sfpu {
sfpi_inline sfpi::vFloat rsqrt_positive(sfpi::vFloat x) {
  sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
  sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f1110a0) - i);
  sfpi::vFloat xy = x * y;
  sfpi::vFloat c = -y * xy;
  y = y * (2.2825186f + c * (2.2533049f + c));
  xy = x * y;
  sfpi::vFloat one_minus_xyy = 1.0f - y * xy;
  return one_minus_xyy * sfpi::addexp(y, -1) + y;
}
sfpi_inline sfpi::vFloat rsqrt(sfpi::vFloat x) {
  sfpi::vFloat y = rsqrt_positive(x);
  v_if(x == 0.0f) { y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x7f800000)); }
  v_endif;
  return y;
}
sfpi_inline sfpi::vFloat recip(sfpi::vFloat x) {
  sfpi::vFloat y = sfpi::approx_recip(x);
  y = y * (2.0f - x * y);
  y = y * (2.0f - x * y);
  return y;
}
// Accurate FP32 exp (tt-llk's), sigmoid without overflow: t = exp(-|x|) is in
// (0, 1]; sigmoid(x) = 1 / (1 + t) for x >= 0, t / (1 + t) otherwise.
sfpi_inline sfpi::vFloat exp(sfpi::vFloat x) {
  return ckernel::sfpu::_sfpu_exp_accurate_<true>(x);
}
sfpi_inline sfpi::vFloat sigmoid(sfpi::vFloat x) {
  sfpi::vFloat t = exp(-sfpi::abs(x));
  sfpi::vFloat d = recip(1.0f + t);
  v_if(x < 0.0f) { d = t * d; }
  v_endif;
  return d;
}
sfpi_inline sfpi::vFloat silu(sfpi::vFloat x) { return x * sigmoid(x); }
// x rounded to the nearest BF16, ties to even, as an FP32 value (its low 16
// bits zero): packing it to BF16 keeps it (the packer rounds ties away).
sfpi_inline sfpi::vUInt rne_bf16_bits(sfpi::vUInt bits) {
  bits = bits + (((bits >> 16) & 1) + 0x7fff);
  return bits & 0xffff0000;
}
sfpi_inline sfpi::vFloat rne_bf16(sfpi::vFloat x) {
  return sfpi::as<sfpi::vFloat>(rne_bf16_bits(sfpi::as<sfpi::vUInt>(x)));
}
sfpi_inline __xtt_vector rsqrt(__xtt_vector x) {
  return rsqrt(sfpi::vFloat(x)).get();
}
sfpi_inline __xtt_vector silu(__xtt_vector x) {
  return silu(sfpi::vFloat(x)).get();
}
sfpi_inline __xtt_vector rne_bf16(__xtt_vector x) {
  return rne_bf16(sfpi::vFloat(x)).get();
}
sfpi_inline sfpi::vFloat rotate8f(sfpi::vFloat v) {
  return sfpi::vFloat(sfpi::subvec_shflror1(v));
}
// Every lane of each 8-lane subvector gets the subvector's sum.
sfpi_inline sfpi::vFloat sum_lanes8f(sfpi::vFloat v) {
  v += rotate8f(v);
  sfpi::vFloat r = rotate8f(v);
  v += rotate8f(r);
  r = rotate8f(v);
  r = rotate8f(r);
  r = rotate8f(r);
  v += rotate8f(r);
  return v;
}
// sfpu_reduce<SUM, Float32, REDUCE_ROW> on rows < rows (<= 32) of tile t,
// each row's sum over its 32 columns left in all of its columns. Band b (rows
// 4b .. 4b + 3) is the even and odd vectors of faces 0 and 1 (b < 4) or 2
// and 3.
sfpi_inline void row_sum(uint32_t t, uint32_t rows) {
#pragma GCC unroll 8
  for (uint32_t b = 0; b < 8; ++b) {
    if (4 * b < rows) {
      const uint32_t v = t * 32 + (b < 4 ? 0 : 16) + 2 * (b % 4);
      sfpi::vFloat a = sfpi::dst_reg[v];
      sfpi::vFloat c = sfpi::dst_reg[v + 1];
      sfpi::vFloat d = sfpi::dst_reg[v + 8];
      sfpi::vFloat e = sfpi::dst_reg[v + 9];
      sfpi::vFloat sum = sum_lanes8f((a + c) + (d + e));
      sfpi::dst_reg[v] = sum;
      sfpi::dst_reg[v + 1] = sum;
      sfpi::dst_reg[v + 8] = sum;
      sfpi::dst_reg[v + 9] = sum;
    }
  }
}
} // namespace libtt_sfpu
#endif)libtt";

} // namespace

namespace mlir::tt::d2m_fusion {

llvm::StringRef sfpuChainHelpers() { return kLibttSfpuHelpers; }

} // namespace mlir::tt::d2m_fusion
