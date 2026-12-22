#pragma once
#include <cstddef>
#include <cstdint>

namespace singularity {

// Candidate 01: VxQuickSort
// Pure comparison-based, in-place O(log N) stack, unstable, worst-case O(N log N).
// Uses AVX2-LUT double-ended partitioning + in-register AVX2 bitonic networks +
// pattern-defeating adaptive guards.
void vx_quicksort_i32(int32_t* data, size_t n);
void vx_quicksort_i64(int64_t* data, size_t n);
void vx_quicksort_f32(float* data, size_t n);
void vx_quicksort_f64(double* data, size_t n);

} // namespace singularity
