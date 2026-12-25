#pragma once
// =============================================================================
// Sorting Singularity v3 — Unified Public C++20 Sorting API
//
// Strictly separated engines for apples-to-apples scientific evaluation +
// universal entropy-aware `singularity::sort<T>()` entry point:
//   1. singularity_sort_cmp_*      : Pure Comparison-Based, In-Place O(log N),
//      guaranteed O(N log N) worst-case (AVX2/AVX-512 Singularity-VQ).
//   2. singularity_sort_key_*      : Key-Aware (Word-RAM), Strictly O(1) space.
//   3. pext_radix_inplace_*        : Strictly O(1)-space BMI2 PEXT/PDEP Radix.
//   4. pext_radix_lsd_*            : Stable O(N) BMI2 PEXT LSD Radix.
//   5. singularity_sort_parallel_* : Multi-threaded Comparison & Key Engines.
//   6. singularity::sort<T>()      : Universal entropy-aware adaptive router.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "singularity/cpu_dispatch.hpp"
#include "singularity/pext_radix.hpp"
#include "singularity/types.hpp"

namespace singularity {

// Tier 1: Pure Comparison-Based Engine (Singularity-VQ)
void singularity_sort_cmp_i32(int32_t* data, size_t n);
void singularity_sort_cmp_u32(uint32_t* data, size_t n);
void singularity_sort_cmp_i64(int64_t* data, size_t n);
void singularity_sort_cmp_u64(uint64_t* data, size_t n);
void singularity_sort_cmp_f32(float* data, size_t n);
void singularity_sort_cmp_f64(double* data, size_t n);

// Tier 2: Key-Aware / Word-RAM Engine (strictly O(1) auxiliary space)
void singularity_sort_key_i32(int32_t* data, size_t n);
void singularity_sort_key_u32(uint32_t* data, size_t n);
void singularity_sort_key_i64(int64_t* data, size_t n);
void singularity_sort_key_u64(uint64_t* data, size_t n);
void singularity_sort_key_f32(float* data, size_t n);
void singularity_sort_key_f64(double* data, size_t n);
void singularity_sort_str16(FixedStr16* data, size_t n);

// Tier 3: Parallel Multi-Threaded Engines
void singularity_sort_parallel_i32(int32_t* data, size_t n);
void singularity_sort_parallel_key_i32(int32_t* data, size_t n);

// Tier 4: Unified Entropy-Aware Hybrid Router (best-of-all-worlds O(1) sort)
void singularity_sort_hybrid_i32(int32_t* data, size_t n);
void singularity_sort_hybrid_u32(uint32_t* data, size_t n);
void singularity_sort_hybrid_i64(int64_t* data, size_t n);
void singularity_sort_hybrid_u64(uint64_t* data, size_t n);
void singularity_sort_hybrid_f32(float* data, size_t n);
void singularity_sort_hybrid_f64(double* data, size_t n);

// Universal Drop-In Generic C++20 Sorting API (works for ANY comparable type T!)
template <typename T>
inline void singularity_sort(T* data, size_t n) {
    if constexpr (std::is_same_v<T, int32_t>) {
        singularity_sort_cmp_i32(data, n);
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        singularity_sort_cmp_u32(data, n);
    } else if constexpr (std::is_same_v<T, int64_t>) {
        singularity_sort_cmp_i64(data, n);
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        singularity_sort_cmp_u64(data, n);
    } else if constexpr (std::is_same_v<T, float>) {
        singularity_sort_cmp_f32(data, n);
    } else if constexpr (std::is_same_v<T, double>) {
        singularity_sort_cmp_f64(data, n);
    } else if constexpr (std::is_same_v<T, FixedStr16>) {
        singularity_sort_str16(data, n);
    } else {
        std::sort(data, data + n);
    }
}

// Recommended v3 Hybrid Entry Point (routes sparse -> PextRadix v3, dense -> Singularity-VQ, runs -> AVX2 Merge)
template <typename T>
inline void sort(T* data, size_t n) {
    if constexpr (std::is_same_v<T, int32_t>) {
        singularity_sort_hybrid_i32(data, n);
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        singularity_sort_hybrid_u32(data, n);
    } else if constexpr (std::is_same_v<T, int64_t>) {
        singularity_sort_hybrid_i64(data, n);
    } else if constexpr (std::is_same_v<T, uint64_t>) {
        singularity_sort_hybrid_u64(data, n);
    } else if constexpr (std::is_same_v<T, float>) {
        singularity_sort_hybrid_f32(data, n);
    } else if constexpr (std::is_same_v<T, double>) {
        singularity_sort_hybrid_f64(data, n);
    } else if constexpr (std::is_same_v<T, FixedStr16>) {
        singularity_sort_str16(data, n);
    } else {
        std::sort(data, data + n);
    }
}

} // namespace singularity
