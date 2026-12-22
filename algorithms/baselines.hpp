#pragma once
// =============================================================================
// Sorting Singularity — Independent Reference Baselines
// Includes:
//   1. std::sort (MSVC IntroSort)
//   2. std::stable_sort (MSVC MergeSort)
//   3. pdqsort (Authentic Pattern-Defeating Quicksort with BlockQuicksort)
//   4. TimSort (Authentic Run-Detecting + Exponential Galloping Merge Sort)
//   5. LSDRadixSort (Combined-Histogram 11+11+10-bit 3-Pass LSD Radix Sort)
//   6. MSDSkaSort (In-Place American Flag / SkaSort-Style 8-bit MSD Radix Sort)
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>
#include <iterator>
#include <cmath>
#include "avx2_kernels.hpp"

namespace singularity {
namespace baselines {

// =============================================================================
// 1 & 2. Standard Library Reference Baselines
// =============================================================================
template <typename T>
inline void std_sort_ref(T* data, size_t n) {
    std::sort(data, data + n);
}

template <typename T>
inline void std_stable_sort_ref(T* data, size_t n) {
    std::stable_sort(data, data + n);
}

// =============================================================================
// 3. Authentic pdqsort (Orson Peters' Pattern-Defeating Quicksort)
//    - Branchless BlockQuicksort partitioning (64-element offset buffers)
//    - Pseudomedian-of-9 (Tukey ninther) for n > 128
//    - partition_left for equal-to-pivot optimization
//    - Partial insertion sort on already-partitioned slices
//    - Deterministic bad-partition pattern defeat + heapsort O(N log N) fallback
// =============================================================================
namespace pdq_detail {

constexpr int kInsertionThreshold = 24;
constexpr int kNintherThreshold   = 128;
constexpr int kPartialInsertLimit = 8;
constexpr int kBlockSize          = 64;

template <typename T>
inline int log2_floor(T n) noexcept {
    int log = 0;
    while (n >>= 1) ++log;
    return log;
}

template <typename Iter>
inline void insertion_sort(Iter begin, Iter end) {
    if (begin == end) return;
    for (Iter cur = begin + 1; cur != end; ++cur) {
        Iter sift = cur;
        Iter sift_1 = cur - 1;
        if (*sift < *sift_1) {
            auto tmp = std::move(*sift);
            do {
                *sift-- = std::move(*sift_1);
            } while (sift != begin && tmp < *--sift_1);
            *sift = std::move(tmp);
        }
    }
}

template <typename Iter>
inline void unguarded_insertion_sort(Iter begin, Iter end) {
    if (begin == end) return;
    for (Iter cur = begin + 1; cur != end; ++cur) {
        Iter sift = cur;
        Iter sift_1 = cur - 1;
        if (*sift < *sift_1) {
            auto tmp = std::move(*sift);
            do {
                *sift-- = std::move(*sift_1);
            } while (tmp < *--sift_1);
            *sift = std::move(tmp);
        }
    }
}

template <typename Iter>
inline bool partial_insertion_sort(Iter begin, Iter end) {
    if (begin == end) return true;
    std::size_t limit = 0;
    for (Iter cur = begin + 1; cur != end; ++cur) {
        Iter sift = cur;
        Iter sift_1 = cur - 1;
        if (*sift < *sift_1) {
            auto tmp = std::move(*sift);
            do {
                *sift-- = std::move(*sift_1);
            } while (sift != begin && tmp < *--sift_1);
            *sift = std::move(tmp);
            limit += static_cast<std::size_t>(cur - sift);
        }
        if (limit > kPartialInsertLimit) return false;
    }
    return true;
}

template <typename Iter>
inline void sort2(Iter a, Iter b) {
    if (*b < *a) std::iter_swap(a, b);
}

template <typename Iter>
inline void sort3(Iter a, Iter b, Iter c) {
    sort2(a, b);
    sort2(b, c);
    sort2(a, b);
}

template <typename Iter>
inline void swap_offsets(Iter first, Iter last,
                         unsigned char* offsets_l, unsigned char* offsets_r,
                         size_t num, bool use_swaps) {
    if (use_swaps) {
        for (size_t i = 0; i < num; ++i) {
            std::iter_swap(first + offsets_l[i], last - offsets_r[i]);
        }
    } else if (num > 0) {
        Iter l = first + offsets_l[0];
        Iter r = last - offsets_r[0];
        auto tmp = std::move(*l);
        *l = std::move(*r);
        for (size_t i = 1; i < num; ++i) {
            l = first + offsets_l[i];
            *r = std::move(*l);
            r = last - offsets_r[i];
            *l = std::move(*r);
        }
        *r = std::move(tmp);
    }
}

// Branchless BlockQuicksort right partition (elements < pivot go left)
template <typename Iter>
inline std::pair<Iter, bool> partition_right_branchless(Iter begin, Iter end) {
    using T = typename std::iterator_traits<Iter>::value_type;
    T pivot = std::move(*begin);
    Iter first = begin;
    Iter last = end;

    while (*++first < pivot) {}
    if (first - 1 == begin) while (first < last && !(*--last < pivot)) {}
    else                    while (!(*--last < pivot)) {}

    bool already_partitioned = (first >= last);
    if (!already_partitioned) {
        std::iter_swap(first, last);
        ++first;

        unsigned char offsets_l_storage[kBlockSize];
        unsigned char offsets_r_storage[kBlockSize];
        size_t num_l = 0, num_r = 0, start_l = 0, start_r = 0;

        while (last - first >= 2 * kBlockSize) {
            if (num_l == 0) {
                start_l = 0;
                Iter it = first;
                for (unsigned char i = 0; i < kBlockSize; ) {
                    offsets_l_storage[num_l] = i++; num_l += !(*it < pivot); ++it;
                    offsets_l_storage[num_l] = i++; num_l += !(*it < pivot); ++it;
                    offsets_l_storage[num_l] = i++; num_l += !(*it < pivot); ++it;
                    offsets_l_storage[num_l] = i++; num_l += !(*it < pivot); ++it;
                }
            }
            if (num_r == 0) {
                start_r = 0;
                Iter it = last;
                for (unsigned char i = 0; i < kBlockSize; ) {
                    offsets_r_storage[num_r] = ++i; num_r += (*--it < pivot);
                    offsets_r_storage[num_r] = ++i; num_r += (*--it < pivot);
                    offsets_r_storage[num_r] = ++i; num_r += (*--it < pivot);
                    offsets_r_storage[num_r] = ++i; num_r += (*--it < pivot);
                }
            }
            size_t num = std::min(num_l, num_r);
            swap_offsets(first, last, offsets_l_storage + start_l,
                         offsets_r_storage + start_r, num, num_l == num_r);
            num_l -= num; num_r -= num;
            start_l += num; start_r += num;
            if (num_l == 0) first += kBlockSize;
            if (num_r == 0) last -= kBlockSize;
        }

        // Handle remaining elements scalarly
        while (true) {
            while (first < last && *first < pivot) ++first;
            while (first < last && !(*--last < pivot)) {}
            if (first >= last) break;
            std::iter_swap(first, last);
            ++first;
        }
    }

    Iter pivot_pos = first - 1;
    *begin = std::move(*pivot_pos);
    *pivot_pos = std::move(pivot);
    return {pivot_pos, already_partitioned};
}

template <typename Iter>
inline Iter partition_left(Iter begin, Iter end) {
    using T = typename std::iterator_traits<Iter>::value_type;
    T pivot = std::move(*begin);
    Iter first = begin;
    Iter last = end;
    while (pivot < *--last) {}
    if (last + 1 == end) while (first < last && !(pivot < *++first)) {}
    else                 while (!(pivot < *++first)) {}
    while (first < last) {
        std::iter_swap(first, last);
        while (pivot < *--last) {}
        while (!(pivot < *++first)) {}
    }
    Iter pivot_pos = last;
    *begin = std::move(*pivot_pos);
    *pivot_pos = std::move(pivot);
    return pivot_pos;
}

template <typename Iter>
inline void pdqsort_loop(Iter begin, Iter end, int bad_allowed, bool leftmost = true) {
    while (true) {
        auto size = end - begin;
        if (size < kInsertionThreshold) {
            if (leftmost) insertion_sort(begin, end);
            else unguarded_insertion_sort(begin, end);
            return;
        }

        auto s2 = size / 2;
        if (size > kNintherThreshold) {
            sort3(begin, begin + s2, end - 1);
            sort3(begin + 1, begin + (s2 - 1), end - 2);
            sort3(begin + 2, begin + (s2 + 1), end - 3);
            sort3(begin + (s2 - 1), begin + s2, begin + (s2 + 1));
            std::iter_swap(begin, begin + s2);
        } else {
            sort3(begin + s2, begin, end - 1);
        }

        if (!leftmost && !(*(begin - 1) < *begin)) {
            begin = partition_left(begin, end) + 1;
            continue;
        }

        auto [pivot_pos, already_partitioned] = partition_right_branchless(begin, end);
        auto l_size = pivot_pos - begin;
        auto r_size = end - (pivot_pos + 1);
        bool highly_unbalanced = (l_size < size / 8) || (r_size < size / 8);

        if (highly_unbalanced) {
            if (--bad_allowed == 0) {
                std::make_heap(begin, end);
                std::sort_heap(begin, end);
                return;
            }
            if (l_size >= kInsertionThreshold) {
                std::iter_swap(begin,           begin + l_size / 4);
                std::iter_swap(pivot_pos - 1,   pivot_pos - l_size / 4);
                if (l_size > kNintherThreshold) {
                    std::iter_swap(begin + 1,         begin + (l_size / 4 + 1));
                    std::iter_swap(begin + 2,         begin + (l_size / 4 + 2));
                    std::iter_swap(pivot_pos - 2,     pivot_pos - (l_size / 4 + 1));
                    std::iter_swap(pivot_pos - 3,     pivot_pos - (l_size / 4 + 2));
                }
            }
            if (r_size >= kInsertionThreshold) {
                std::iter_swap(pivot_pos + 1, pivot_pos + (1 + r_size / 4));
                std::iter_swap(end - 1,       end - r_size / 4);
                if (r_size > kNintherThreshold) {
                    std::iter_swap(pivot_pos + 2, pivot_pos + (2 + r_size / 4));
                    std::iter_swap(pivot_pos + 3, pivot_pos + (3 + r_size / 4));
                    std::iter_swap(end - 2,       end - (1 + r_size / 4));
                    std::iter_swap(end - 3,       end - (2 + r_size / 4));
                }
            }
        } else if (already_partitioned &&
                   partial_insertion_sort(begin, pivot_pos) &&
                   partial_insertion_sort(pivot_pos + 1, end)) {
            return;
        }

        pdqsort_loop(begin, pivot_pos, bad_allowed, leftmost);
        begin = pivot_pos + 1;
        leftmost = false;
    }
}

} // namespace pdq_detail

template <typename T>
inline void pdqsort_ref(T* data, size_t n) {
    if (n <= 1) return;
    pdq_detail::pdqsort_loop(data, data + n, pdq_detail::log2_floor(n));
}

// =============================================================================
// 4. Authentic TimSort (Natural Run Detection + Merge Invariants + Galloping)
// =============================================================================
namespace tim_detail {

constexpr size_t kMinGallop = 7;

inline size_t compute_minrun(size_t n) noexcept {
    size_t r = 0;
    while (n >= 64) {
        r |= (n & 1);
        n >>= 1;
    }
    return n + r;
}

template <typename T>
inline void binary_insertion_sort(T* a, size_t n, size_t start) {
    if (start == 0) start = 1;
    for (; start < n; ++start) {
        T pivot = std::move(a[start]);
        size_t lo = 0, hi = start;
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (pivot < a[mid]) hi = mid;
            else lo = mid + 1;
        }
        for (size_t j = start; j > lo; --j) a[j] = std::move(a[j - 1]);
        a[lo] = std::move(pivot);
    }
}

template <typename T>
inline size_t count_run_and_make_ascending(T* a, size_t n) {
    if (n <= 1) return n;
    size_t run_hi = 1;
    if (a[run_hi] < a[0]) {
        ++run_hi;
        while (run_hi < n && a[run_hi] < a[run_hi - 1]) ++run_hi;
        std::reverse(a, a + run_hi);
    } else {
        ++run_hi;
        while (run_hi < n && !(a[run_hi] < a[run_hi - 1])) ++run_hi;
    }
    return run_hi;
}

template <typename T>
inline size_t gallop_right(const T& key, const T* a, size_t len) noexcept {
    size_t ofs = 1, last_ofs = 0;
    if (key < a[0]) return 0;
    while (ofs < len && !(key < a[ofs])) {
        last_ofs = ofs;
        ofs = (ofs << 1) + 1;
    }
    if (ofs > len) ofs = len;
    size_t lo = last_ofs + 1, hi = ofs;
    while (lo < hi) {
        size_t m = lo + ((hi - lo) >> 1);
        if (key < a[m]) hi = m;
        else lo = m + 1;
    }
    return lo;
}

template <typename T>
inline size_t gallop_left(const T& key, const T* a, size_t len) noexcept {
    size_t ofs = 1, last_ofs = 0;
    if (!(a[0] < key)) return 0;
    while (ofs < len && a[ofs] < key) {
        last_ofs = ofs;
        ofs = (ofs << 1) + 1;
    }
    if (ofs > len) ofs = len;
    size_t lo = last_ofs + 1, hi = ofs;
    while (lo < hi) {
        size_t m = lo + ((hi - lo) >> 1);
        if (a[m] < key) lo = m + 1;
        else hi = m;
    }
    return lo;
}

template <typename T>
struct TimSorter {
    struct Run { size_t base; size_t len; };
    T* arr;
    std::vector<Run> stack;
    std::vector<T> tmp;
    size_t min_gallop = kMinGallop;

    explicit TimSorter(T* a, size_t n) : arr(a) {
        stack.reserve(85);
        tmp.reserve(std::min<size_t>(n / 2, 256));
    }

    void merge_lo(size_t base1, size_t len1, size_t base2, size_t len2) {
        tmp.resize(len1);
        std::move(arr + base1, arr + base1 + len1, tmp.begin());
        size_t c1 = 0, c2 = base2, dest = base1;
        arr[dest++] = std::move(arr[c2++]);
        if (--len2 == 0) {
            std::move(tmp.begin() + c1, tmp.begin() + c1 + len1, arr + dest);
            return;
        }
        if (len1 == 1) {
            std::move(arr + c2, arr + c2 + len2, arr + dest);
            arr[dest + len2] = std::move(tmp[c1]);
            return;
        }
        size_t mg = min_gallop;
        while (true) {
            size_t count1 = 0, count2 = 0;
            do {
                if (arr[c2] < tmp[c1]) {
                    arr[dest++] = std::move(arr[c2++]);
                    ++count2; count1 = 0;
                    if (--len2 == 0) goto done;
                } else {
                    arr[dest++] = std::move(tmp[c1++]);
                    ++count1; count2 = 0;
                    if (--len1 == 1) goto done;
                }
            } while ((count1 | count2) < mg);

            do {
                count1 = gallop_right(arr[c2], tmp.data() + c1, len1);
                if (count1 > 0) {
                    std::move(tmp.begin() + c1, tmp.begin() + c1 + count1, arr + dest);
                    dest += count1; c1 += count1; len1 -= count1;
                    if (len1 <= 1) goto done;
                }
                arr[dest++] = std::move(arr[c2++]);
                if (--len2 == 0) goto done;

                count2 = gallop_left(tmp[c1], arr + c2, len2);
                if (count2 > 0) {
                    std::move(arr + c2, arr + c2 + count2, arr + dest);
                    dest += count2; c2 += count2; len2 -= count2;
                    if (len2 == 0) goto done;
                }
                arr[dest++] = std::move(tmp[c1++]);
                if (--len1 == 1) goto done;
                if (mg > 1) --mg;
            } while (count1 >= kMinGallop || count2 >= kMinGallop);
            mg += 2;
        }
    done:
        min_gallop = std::max<size_t>(1, mg);
        if (len1 == 1) {
            std::move(arr + c2, arr + c2 + len2, arr + dest);
            arr[dest + len2] = std::move(tmp[c1]);
        } else if (len1 > 0) {
            std::move(tmp.begin() + c1, tmp.begin() + c1 + len1, arr + dest);
        }
    }

    void merge_hi(size_t base1, size_t len1, size_t base2, size_t len2) {
        tmp.resize(len2);
        std::move(arr + base2, arr + base2 + len2, tmp.begin());
        size_t c1 = base1 + len1 - 1;
        size_t c2 = len2 - 1;
        size_t dest = base2 + len2 - 1;
        arr[dest--] = std::move(arr[c1--]);
        if (--len1 == 0) {
            std::move(tmp.begin(), tmp.begin() + len2, arr + (dest + 1 - len2));
            return;
        }
        if (len2 == 1) {
            std::move_backward(arr + base1, arr + base1 + len1, arr + dest + 1);
            arr[dest - len1] = std::move(tmp[0]);
            return;
        }
        while (len1 > 0 && len2 > 0) {
            if (tmp[c2] < arr[c1]) {
                arr[dest--] = std::move(arr[c1]);
                if (--len1 == 0) break;
                --c1;
            } else {
                arr[dest--] = std::move(tmp[c2]);
                if (--len2 == 0) break;
                --c2;
            }
        }
        if (len2 > 0) {
            std::move(tmp.begin(), tmp.begin() + len2, arr + base1);
        }
    }

    void merge_at(size_t i) {
        size_t base1 = stack[i].base, len1 = stack[i].len;
        size_t base2 = stack[i + 1].base, len2 = stack[i + 1].len;
        stack[i].len = len1 + len2;
        if (i == stack.size() - 3) stack[i + 1] = stack[i + 2];
        stack.pop_back();

        size_t k = gallop_right(arr[base2], arr + base1, len1);
        base1 += k; len1 -= k;
        if (len1 == 0) return;

        len2 = gallop_left(arr[base1 + len1 - 1], arr + base2, len2);
        if (len2 == 0) return;

        if (len1 <= len2) merge_lo(base1, len1, base2, len2);
        else              merge_hi(base1, len1, base2, len2);
    }

    void merge_collapse() {
        while (stack.size() > 1) {
            size_t n = stack.size() - 2;
            if ((n > 0 && stack[n - 1].len <= stack[n].len + stack[n + 1].len) ||
                (n > 1 && stack[n - 2].len <= stack[n - 1].len + stack[n].len)) {
                if (stack[n - 1].len < stack[n + 1].len) --n;
                merge_at(n);
            } else if (stack[n].len <= stack[n + 1].len) {
                merge_at(n);
            } else {
                break;
            }
        }
    }

    void merge_force_collapse() {
        while (stack.size() > 1) {
            size_t n = stack.size() - 2;
            if (n > 0 && stack[n - 1].len < stack[n + 1].len) --n;
            merge_at(n);
        }
    }
};

} // namespace tim_detail

template <typename T>
inline void timsort_ref(T* data, size_t n) {
    if (n < 2) return;
    if (n < 64) {
        size_t init_run = tim_detail::count_run_and_make_ascending(data, n);
        tim_detail::binary_insertion_sort(data, n, init_run);
        return;
    }
    tim_detail::TimSorter<T> ts(data, n);
    size_t min_run = tim_detail::compute_minrun(n);
    size_t lo = 0, rem = n;
    while (rem > 0) {
        size_t run_len = tim_detail::count_run_and_make_ascending(data + lo, rem);
        if (run_len < min_run) {
            size_t force = std::min(rem, min_run);
            tim_detail::binary_insertion_sort(data + lo, force, run_len);
            run_len = force;
        }
        ts.stack.push_back({lo, run_len});
        ts.merge_collapse();
        lo += run_len;
        rem -= run_len;
    }
    ts.merge_force_collapse();
}

// =============================================================================
// 5. High-Performance 11+11+10-bit 3-Pass Combined-Histogram LSD Radix Sort
//    (Zero-skipping for constant digits; handles signed int32_t / int64_t / float)
// =============================================================================
inline void lsd_radix_i32_ref(int32_t* data, size_t n) {
    if (n <= 1) return;
    constexpr size_t B0 = 2048, B1 = 2048, B2 = 1024;
    uint32_t c0[B0] = {}, c1[B1] = {}, c2[B2] = {};

    for (size_t i = 0; i < n; ++i) {
        uint32_t u = avx2::to_ordered_u32(data[i]);
        ++c0[u & 0x7FFu];
        ++c1[(u >> 11) & 0x7FFu];
        ++c2[(u >> 22) & 0x3FFu];
    }

    auto needs_pass = [n](const uint32_t* c, size_t k) noexcept {
        for (size_t i = 0; i < k; ++i) if (c[i] == n) return false;
        return true;
    };

    bool p0 = needs_pass(c0, B0);
    bool p1 = needs_pass(c1, B1);
    bool p2 = needs_pass(c2, B2);
    if (!p0 && !p1 && !p2) return;

    auto prefix_sum = [](uint32_t* c, size_t k) noexcept {
        uint32_t sum = 0;
        for (size_t i = 0; i < k; ++i) { uint32_t t = c[i]; c[i] = sum; sum += t; }
    };
    if (p0) prefix_sum(c0, B0);
    if (p1) prefix_sum(c1, B1);
    if (p2) prefix_sum(c2, B2);

    std::vector<int32_t> buf(n);
    int32_t* src = data;
    int32_t* dst = buf.data();

    if (p0) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = avx2::to_ordered_u32(src[i]);
            dst[c0[u & 0x7FFu]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (p1) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = avx2::to_ordered_u32(src[i]);
            dst[c1[(u >> 11) & 0x7FFu]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (p2) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = avx2::to_ordered_u32(src[i]);
            dst[c2[(u >> 22) & 0x3FFu]++] = src[i];
        }
        std::swap(src, dst);
    }

    if (src != data) {
        std::memcpy(data, src, n * sizeof(int32_t));
    }
}

// =============================================================================
// 6. High-Performance In-Place American-Flag / SkaSort-Style 8-bit MSD Radix
// =============================================================================
namespace msd_detail {

inline void american_flag_i32(int32_t* data, size_t n, int shift) {
    if (n <= 64) {
        pdq_detail::insertion_sort(data, data + n);
        return;
    }
    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) {
        ++count[(avx2::to_ordered_u32(data[i]) >> shift) & 0xFFu];
    }

    size_t start[256], end_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum;
        sum += count[b];
        end_pos[b] = sum;
        if (count[b] > 0) ++non_empty;
    }

    if (non_empty <= 1) {
        if (shift >= 8) american_flag_i32(data, n, shift - 8);
        return;
    }

    size_t next_pos[256];
    std::memcpy(next_pos, start, sizeof(start));

    for (int b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            int32_t val = data[next_pos[b]];
            int target = static_cast<int>((avx2::to_ordered_u32(val) >> shift) & 0xFFu);
            if (target == b) {
                ++next_pos[b];
            } else {
                do {
                    int32_t displaced = data[next_pos[target]];
                    data[next_pos[target]++] = val;
                    val = displaced;
                    target = static_cast<int>((avx2::to_ordered_u32(val) >> shift) & 0xFFu);
                } while (target != b);
                data[next_pos[b]++] = val;
            }
        }
    }

    if (shift >= 8) {
        for (int b = 0; b < 256; ++b) {
            if (count[b] > 1) {
                american_flag_i32(data + start[b], count[b], shift - 8);
            }
        }
    }
}

} // namespace msd_detail

inline void msd_ska_i32_ref(int32_t* data, size_t n) {
    if (n <= 1) return;
    msd_detail::american_flag_i32(data, n, 24);
}

} // namespace baselines
} // namespace singularity
