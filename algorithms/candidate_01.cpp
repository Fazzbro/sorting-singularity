// =============================================================================
// Candidate 01: VxQuickSort
// AVX2-LUT Double-Ended Vectorized Pattern-Defeating Quicksort + Bitonic Leaves
// Model: Pure Comparison-Based | Space: O(log N) + 8 KB static LUT | Unstable
// Worst-Case: Guaranteed O(N log N) via heapsort fallback
// =============================================================================

#include "candidate_01.hpp"
#include "avx2_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace singularity {
namespace c01_detail {

constexpr size_t kSmallThreshold   = 32;
constexpr size_t kNintherThreshold = 128;
constexpr size_t kPartialLimit     = 8;

inline int log2_floor(size_t n) noexcept {
    int lg = 0;
    while (n >>= 1) ++lg;
    return lg;
}

template <typename T>
inline void sort2(T& a, T& b) noexcept {
    if (b < a) std::swap(a, b);
}

template <typename T>
inline void sort3(T& a, T& b, T& c) noexcept {
    sort2(a, b);
    sort2(b, c);
    sort2(a, b);
}

template <typename T>
inline void insertion_sort(T* a, size_t n) noexcept {
    for (size_t i = 1; i < n; ++i) {
        T key = a[i];
        size_t j = i;
        while (j > 0 && a[j - 1] > key) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = key;
    }
}

template <typename T>
inline bool partial_insertion_sort(T* a, size_t n) noexcept {
    size_t moves = 0;
    for (size_t i = 1; i < n; ++i) {
        if (a[i] < a[i - 1]) {
            T key = a[i];
            size_t j = i;
            do {
                a[j] = a[j - 1];
                --j;
            } while (j > 0 && key < a[j - 1]);
            a[j] = key;
            moves += (i - j);
            if (moves > kPartialLimit) return false;
        }
    }
    return true;
}

template <typename T>
inline T select_pivot(T* a, size_t n) noexcept {
    const size_t half = n >> 1;
    if (n > kNintherThreshold) {
        sort3(a[0], a[half], a[n - 1]);
        sort3(a[1], a[half - 1], a[n - 2]);
        sort3(a[2], a[half + 1], a[n - 3]);
        sort3(a[half - 1], a[half], a[half + 1]);
        return a[half];
    }
    sort3(a[0], a[half], a[n - 1]);
    return a[half];
}

template <typename T>
inline void defeat_patterns(T* a, size_t n, size_t split) noexcept {
    const size_t l_size = split;
    const size_t r_size = n - split;
    if (l_size >= kSmallThreshold) {
        std::swap(a[0], a[l_size / 4]);
        std::swap(a[split - 1], a[split - l_size / 4]);
        if (l_size > kNintherThreshold) {
            std::swap(a[1], a[l_size / 4 + 1]);
            std::swap(a[2], a[l_size / 4 + 2]);
            std::swap(a[split - 2], a[split - (l_size / 4 + 1)]);
            std::swap(a[split - 3], a[split - (l_size / 4 + 2)]);
        }
    }
    if (r_size >= kSmallThreshold) {
        T* r = a + split;
        std::swap(r[0], r[r_size / 4]);
        std::swap(r[r_size - 1], r[r_size - r_size / 4]);
        if (r_size > kNintherThreshold) {
            std::swap(r[1], r[r_size / 4 + 1]);
            std::swap(r[2], r[r_size / 4 + 2]);
            std::swap(r[r_size - 2], r[r_size - (r_size / 4 + 1)]);
            std::swap(r[r_size - 3], r[r_size - (r_size / 4 + 2)]);
        }
    }
}

inline void vx_quicksort_i32_loop(int32_t* a, size_t n, int bad_allowed, bool leftmost) noexcept {
    while (true) {
        if (n <= kSmallThreshold) {
            avx2::sort_small_i32_avx2(a, n);
            return;
        }

        const int32_t pivot = select_pivot(a, n);

        // Fat-equal optimization: if previous partition's boundary equals pivot,
        // partition all elements <= pivot to the left and skip them in O(n)!
        if (!leftmost && !(a[-1] < pivot)) {
            const size_t eq_end = avx2::partition_i32_avx2<false>(a, n, pivot);
            a += eq_end;
            n -= eq_end;
            leftmost = false;
            continue;
        }

        const size_t split = avx2::partition_i32_avx2<true>(a, n, pivot);
        const size_t l_size = split;
        const size_t r_size = n - split;

        // If ALL elements are >= pivot (split == 0), partition <= pivot so equal
        // elements move left and guarantee strict progress!
        if (l_size == 0) {
            const size_t eq_end = avx2::partition_i32_avx2<false>(a, n, pivot);
            a += eq_end;
            n -= eq_end;
            leftmost = false;
            continue;
        }
        // If ALL elements are < pivot (r_size == 0), cannot happen since pivot is in a[0..n-1]
        // (guaranteed at least one element == pivot goes right under StrictLess=true).

        const bool highly_unbalanced = (l_size < (n >> 3)) || (r_size < (n >> 3));
        if (highly_unbalanced) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + n);
                std::sort_heap(a, a + n);
                return;
            }
            defeat_patterns(a, n, split);
        }

        // Recurse on smaller half to guarantee O(log N) stack depth
        if (l_size < r_size) {
            vx_quicksort_i32_loop(a, l_size, bad_allowed, leftmost);
            a += l_size;
            n = r_size;
            leftmost = false;
        } else {
            vx_quicksort_i32_loop(a + l_size, r_size, bad_allowed, false);
            n = l_size;
        }
    }
}

inline void vx_quicksort_i64_loop(int64_t* a, size_t n, int bad_allowed, bool leftmost) noexcept {
    while (true) {
        if (n <= 24) {
            insertion_sort(a, n);
            return;
        }

        const int64_t pivot = select_pivot(a, n);

        if (!leftmost && !(a[-1] < pivot)) {
            const size_t eq_end = avx2::partition_i64_avx2<false>(a, n, pivot);
            a += eq_end;
            n -= eq_end;
            leftmost = false;
            continue;
        }

        const size_t split = avx2::partition_i64_avx2<true>(a, n, pivot);
        const size_t l_size = split;
        const size_t r_size = n - split;

        if (l_size == 0) {
            const size_t eq_end = avx2::partition_i64_avx2<false>(a, n, pivot);
            a += eq_end;
            n -= eq_end;
            leftmost = false;
            continue;
        }

        const bool highly_unbalanced = (l_size < (n >> 3)) || (r_size < (n >> 3));
        if (highly_unbalanced) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + n);
                std::sort_heap(a, a + n);
                return;
            }
            defeat_patterns(a, n, split);
        }

        if (l_size < r_size) {
            vx_quicksort_i64_loop(a, l_size, bad_allowed, leftmost);
            a += l_size;
            n = r_size;
            leftmost = false;
        } else {
            vx_quicksort_i64_loop(a + l_size, r_size, bad_allowed, false);
            n = l_size;
        }
    }
}

} // namespace c01_detail

void vx_quicksort_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= c01_detail::kSmallThreshold) {
        avx2::sort_small_i32_avx2(data, n);
        return;
    }
    // Fast AVX2 order pre-check for O(N) best-case on sorted / reverse / all-equal
    // Only invoke full scan when endpoints/sample suggest order, OR run lightweight check:
    // Actually check first 32 elements: if monotone, verify full array in one AVX2 pass!
    bool local_asc = true, local_desc = true;
    const size_t check_n = std::min<size_t>(n, 32);
    for (size_t i = 1; i < check_n; ++i) {
        if (data[i] < data[i - 1]) local_asc = false;
        if (data[i] > data[i - 1]) local_desc = false;
    }
    if (local_asc || local_desc) {
        auto pr = avx2::probe_i32_avx2(data, n);
        if (pr.is_sorted) return;
        if (pr.is_reversed) {
            std::reverse(data, data + n);
            return;
        }
        // Nearly-sorted fast check
        if (c01_detail::partial_insertion_sort(data, n)) return;
    }

    c01_detail::vx_quicksort_i32_loop(data, n, c01_detail::log2_floor(n) + 1, true);
}

void vx_quicksort_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 24) {
        c01_detail::insertion_sort(data, n);
        return;
    }
    bool local_asc = true, local_desc = true;
    const size_t check_n = std::min<size_t>(n, 32);
    for (size_t i = 1; i < check_n; ++i) {
        if (data[i] < data[i - 1]) local_asc = false;
        if (data[i] > data[i - 1]) local_desc = false;
    }
    if (local_asc || local_desc) {
        bool asc = true, desc = true;
        for (size_t i = 1; i < n; ++i) {
            if (data[i] < data[i - 1]) asc = false;
            if (data[i] > data[i - 1]) desc = false;
            if (!asc && !desc) break;
        }
        if (asc) return;
        if (desc) { std::reverse(data, data + n); return; }
        if (c01_detail::partial_insertion_sort(data, n)) return;
    }
    c01_detail::vx_quicksort_i64_loop(data, n, c01_detail::log2_floor(n) + 1, true);
}

void vx_quicksort_f32(float* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    // Order-preserving bijection: float -> ordered uint32_t -> signed int32_t (XOR sign bit)
    int32_t* as_i32 = reinterpret_cast<int32_t*>(data);
    for (size_t i = 0; i < valid_n; ++i) {
        uint32_t u = avx2::float_to_ordered_u32(data[i]);
        as_i32[i] = avx2::from_ordered_u32(u);
    }
    vx_quicksort_i32(as_i32, valid_n);
    for (size_t i = 0; i < valid_n; ++i) {
        uint32_t u = avx2::to_ordered_u32(as_i32[i]);
        data[i] = avx2::ordered_u32_to_float(u);
    }
}

void vx_quicksort_f64(double* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    int64_t* as_i64 = reinterpret_cast<int64_t*>(data);
    for (size_t i = 0; i < valid_n; ++i) {
        uint64_t u = avx2::double_to_ordered_u64(data[i]);
        as_i64[i] = avx2::from_ordered_u64(u);
    }
    vx_quicksort_i64(as_i64, valid_n);
    for (size_t i = 0; i < valid_n; ++i) {
        uint64_t u = avx2::to_ordered_u64(as_i64[i]);
        data[i] = avx2::ordered_u64_to_double(u);
    }
}

} // namespace singularity
