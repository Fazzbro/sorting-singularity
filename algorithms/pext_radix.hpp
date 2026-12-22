#pragma once
// =============================================================================
// PextRadix — Generalized Multi-Pass Hardware BMI2 PEXT/PDEP
// Active-Bit-Compressed Radix Sort (32-bit and 64-bit)
//
// Core Theorem (Generalized PEXT Active-Bit Decomposition):
//   Let Delta = OR_i (u_i ^ u_0) with k = popcnt(Delta) active bit positions
//   scattered arbitrarily across w in {32, 64} bits. Partitioning Delta via
//   hardware PDEP into d = ceil(k / r) disjoint ordered masks Delta_0..Delta_{d-1}
//   reduces radix sorting from ceil(w / r) passes to ceil(k / r) passes —
//   achieving bit-entropy-support optimality regardless of bit contiguity!
//
// Provides two strictly separated modes for apples-to-apples evaluation:
//   1. pext_radix_inplace_i64 / i32 : Strictly O(1) auxiliary space (in-place
//      8-bit PEXT-MSD + single-pass PEXT/PDEP for k <= 12 + SingularitySort-CMP).
//   2. pext_radix_lsd_i64 / i32     : Out-of-place O(N) stable 11-bit PEXT-LSD
//      (combined single-pass histogram + L1 write-combining scatter).
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace singularity {

void pext_radix_inplace_i64(int64_t* data, size_t n);
void pext_radix_inplace_i32(int32_t* data, size_t n);

void pext_radix_lsd_i64(int64_t* data, size_t n);
void pext_radix_lsd_i32(int32_t* data, size_t n);

} // namespace singularity
