#pragma once
#include <cstddef>
#include <cstdint>

namespace singularity {

// Candidate 03: EntroSort
// Key-aware, strictly O(1) auxiliary space (fixed L1 buffers, zero O(N) heap copy!),
// AVX2 structural & bit-entropy probe + hardware BMI2 PEXT/PDEP single-pass
// bit-plane compression + in-place L1-buffered MSD Radix + VxQuickSort leaves.
void entrosort_i32(int32_t* data, size_t n);
void entrosort_i64(int64_t* data, size_t n);
void entrosort_f32(float* data, size_t n);
void entrosort_f64(double* data, size_t n);

} // namespace singularity
