#pragma once
// =============================================================================
// Sorting Singularity — Final Evolved Algorithm: SingularitySort v2
// Provides strictly separated engines for apples-to-apples evaluation + a
// universal drop-in generic template `singularity_sort<T>()`:
//   1. singularity_sort_cmp_*      : Pure Comparison-Based, In-Place O(log N)
//      + 8 KB static LUT, Unstable, Guaranteed O(N log N) worst-case.
//   2. singularity_sort_key_*      : Key-Aware (Word-RAM), Strictly O(1) fixed
//      cache-resident buffers (NO O(N) scaling!), Unstable, Adaptive O(N)/O(N log N).
//   3. singularity_sort_str16      : Key-Aware 16-byte Fixed-Length String Sort.
//   4. singularity_sort_parallel_* : Multi-Threaded (4T) Comparison & Key Engines.
//   5. singularity_sort<T>()       : Universal drop-in generic C++20 API.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "../benchmarks/datasets.hpp"
#include "baselines.hpp"

namespace singularity {

// Tier 1: Pure Comparison-Based Engine
void singularity_sort_cmp_i32(int32_t* data, size_t n);
void singularity_sort_cmp_i64(int64_t* data, size_t n);
void singularity_sort_cmp_f32(float* data, size_t n);
void singularity_sort_cmp_f64(double* data, size_t n);

// Tier 2: Key-Aware / Word-RAM Engine (strictly O(1) auxiliary space!)
void singularity_sort_key_i32(int32_t* data, size_t n);
void singularity_sort_key_i64(int64_t* data, size_t n);
void singularity_sort_key_f32(float* data, size_t n);
void singularity_sort_key_f64(double* data, size_t n);
void singularity_sort_str16(datasets::FixedStr16* data, size_t n);

// Tier 3: Parallel Multi-Threaded Engines (4 hardware threads)
void singularity_sort_parallel_i32(int32_t* data, size_t n);
void singularity_sort_parallel_key_i32(int32_t* data, size_t n);

// Universal Drop-In Generic C++20 Sorting API (works for ANY comparable type T!)
template <typename T>
inline void singularity_sort(T* data, size_t n) {
    if constexpr (std::is_same_v<T, int32_t>) {
        singularity_sort_cmp_i32(data, n);
    } else if constexpr (std::is_same_v<T, int64_t>) {
        singularity_sort_cmp_i64(data, n);
    } else if constexpr (std::is_same_v<T, float>) {
        singularity_sort_cmp_f32(data, n);
    } else if constexpr (std::is_same_v<T, double>) {
        singularity_sort_cmp_f64(data, n);
    } else if constexpr (std::is_same_v<T, datasets::FixedStr16>) {
        singularity_sort_str16(data, n);
    } else {
        baselines::pdqsort_ref<T>(data, n);
    }
}

} // namespace singularity
