#pragma once
#include <cstddef>
#include <cstdint>

namespace singularity {

// Candidate 02: EytzingerVxSampleSort
// Pure comparison-based, cache-optimal 16-way gather-free register-resident
// AVX2 Eytzinger decision tree + L1 cache-line buffered scatter + VxQuickSort leaves.
void eytzinger_vx_samplesort_i32(int32_t* data, size_t n);

} // namespace singularity
