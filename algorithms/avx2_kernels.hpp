#pragma once
// =============================================================================
// Sorting Singularity — Low-Level AVX2 Vectorized Kernels
// Target: x86-64 with AVX2 + POPCNT + LZCNT + BMI2 (AMD Zen 3 / Intel Haswell+)
// Guarantees: Zero UB, strict bounds invariants, NaN-safe float/double helpers
// =============================================================================

#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <array>
#include <utility>

namespace singularity {
namespace avx2 {

// -----------------------------------------------------------------------------
// Compile-time 256-entry L1-resident (8 KB) AVX2 compress-permute LUT for 32-bit
// For bitmask m in [0..255]:
//   lanes where bit i == 1 are packed into [0 .. popcnt(m)-1]
//   lanes where bit i == 0 are packed into [popcnt(m) .. 7]
// -----------------------------------------------------------------------------
struct PermLut32 {
    alignas(64) int32_t table[256][8];
    alignas(64) uint8_t popcnt[256];

    constexpr PermLut32() : table{}, popcnt{} {
        for (int m = 0; m < 256; ++m) {
            int left = 0;
            int right = 0;
            for (int i = 0; i < 8; ++i) {
                if ((m >> i) & 1) ++left;
            }
            popcnt[m] = static_cast<uint8_t>(left);
            int l_pos = 0;
            int r_pos = left;
            for (int i = 0; i < 8; ++i) {
                if ((m >> i) & 1) {
                    table[m][l_pos++] = i;
                } else {
                    table[m][r_pos++] = i;
                }
            }
        }
    }
};

inline constexpr PermLut32 kPermLut32{};

// -----------------------------------------------------------------------------
// Compile-time 16-entry (512 B) AVX2 compress-permute LUT for 64-bit (4 lanes)
// Stored as 8 x int32_t indices for _mm256_permutevar8x32_epi32
// -----------------------------------------------------------------------------
struct PermLut64 {
    alignas(64) int32_t table[16][8];
    alignas(64) uint8_t popcnt[16];

    constexpr PermLut64() : table{}, popcnt{} {
        for (int m = 0; m < 16; ++m) {
            int left = 0;
            for (int i = 0; i < 4; ++i) {
                if ((m >> i) & 1) ++left;
            }
            popcnt[m] = static_cast<uint8_t>(left);
            int l_pos = 0;
            int r_pos = left;
            for (int i = 0; i < 4; ++i) {
                if ((m >> i) & 1) {
                    table[m][2 * l_pos]     = 2 * i;
                    table[m][2 * l_pos + 1] = 2 * i + 1;
                    ++l_pos;
                } else {
                    table[m][2 * r_pos]     = 2 * i;
                    table[m][2 * r_pos + 1] = 2 * i + 1;
                    ++r_pos;
                }
            }
        }
    }
};

inline constexpr PermLut64 kPermLut64{};

// -----------------------------------------------------------------------------
// Order-preserving unsigned bijections for signed integers and IEEE-754 floats
// -----------------------------------------------------------------------------
inline uint32_t to_ordered_u32(int32_t x) noexcept {
    return static_cast<uint32_t>(x) ^ 0x80000000u;
}
inline int32_t from_ordered_u32(uint32_t u) noexcept {
    return static_cast<int32_t>(u ^ 0x80000000u);
}

inline uint64_t to_ordered_u64(int64_t x) noexcept {
    return static_cast<uint64_t>(x) ^ 0x8000000000000000ULL;
}
inline int64_t from_ordered_u64(uint64_t u) noexcept {
    return static_cast<int64_t>(u ^ 0x8000000000000000ULL);
}

inline uint32_t float_to_ordered_u32(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t mask = -static_cast<int32_t>(u >> 31) | 0x80000000u;
    return u ^ mask;
}
inline float ordered_u32_to_float(uint32_t u) noexcept {
    uint32_t mask = ((u >> 31) - 1u) | 0x80000000u;
    u ^= mask;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t double_to_ordered_u64(double d) noexcept {
    uint64_t u;
    std::memcpy(&u, &d, sizeof(u));
    uint64_t mask = -static_cast<int64_t>(u >> 63) | 0x8000000000000000ULL;
    return u ^ mask;
}
inline double ordered_u64_to_double(uint64_t u) noexcept {
    uint64_t mask = ((u >> 63) - 1ULL) | 0x8000000000000000ULL;
    u ^= mask;
    double d;
    std::memcpy(&d, &u, sizeof(d));
    return d;
}

// -----------------------------------------------------------------------------
// Segregate NaNs to the end of a float/double array (deterministic NaN policy).
// Returns count of non-NaN elements in [0, valid_n).
// -----------------------------------------------------------------------------
template <typename FloatT>
inline size_t segregate_nans(FloatT* data, size_t n) noexcept {
    size_t write = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(data[i])) {
            if (write != i) std::swap(data[write], data[i]);
            ++write;
        }
    }
    return write;
}

// -----------------------------------------------------------------------------
// Fast AVX2 Single-Pass Structural & Bit-Entropy Probe (int32_t)
// Computes in one streaming pass:
//   - is_sorted (non-decreasing)
//   - is_reversed (non-increasing)
//   - active_mask = OR_i (to_ordered(a[i]) ^ to_ordered(a[0]))
//   - min_u, max_u (in ordered uint32_t space)
// -----------------------------------------------------------------------------
struct ProbeResult32 {
    bool is_sorted;
    bool is_reversed;
    uint32_t active_mask;
    int32_t min_val;
    int32_t max_val;
};

inline ProbeResult32 probe_i32_avx2(const int32_t* data, size_t n) noexcept {
    if (n <= 1) {
        int32_t v = (n == 1) ? data[0] : 0;
        return {true, true, 0u, v, v};
    }

    const __m256i v_sign = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    const __m256i v_first = _mm256_xor_si256(_mm256_set1_epi32(data[0]), v_sign);
    __m256i v_diff = _mm256_setzero_si256();
    __m256i v_min = _mm256_set1_epi32(data[0]);
    __m256i v_max = _mm256_set1_epi32(data[0]);
    __m256i v_not_sorted = _mm256_setzero_si256();
    __m256i v_not_rev = _mm256_setzero_si256();

    size_t i = 0;
    if (n >= 9) {
        const size_t limit = n - 8;
        for (; i < limit; i += 8) {
            __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            __m256i nxt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 1));
            v_not_sorted = _mm256_or_si256(v_not_sorted, _mm256_cmpgt_epi32(cur, nxt));
            v_not_rev    = _mm256_or_si256(v_not_rev,    _mm256_cmpgt_epi32(nxt, cur));
            v_min = _mm256_min_epi32(v_min, cur);
            v_max = _mm256_max_epi32(v_max, cur);
            __m256i cur_u = _mm256_xor_si256(cur, v_sign);
            v_diff = _mm256_or_si256(v_diff, _mm256_xor_si256(cur_u, v_first));
        }
    }

    bool sorted = (_mm256_testz_si256(v_not_sorted, v_not_sorted) != 0);
    bool rev    = (_mm256_testz_si256(v_not_rev, v_not_rev) != 0);

    alignas(32) int32_t tmp_min[8], tmp_max[8];
    alignas(32) uint32_t tmp_diff[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_min), v_min);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_max), v_max);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_diff), v_diff);

    int32_t mn = tmp_min[0], mx = tmp_max[0];
    uint32_t diff = 0;
    for (int k = 0; k < 8; ++k) {
        if (tmp_min[k] < mn) mn = tmp_min[k];
        if (tmp_max[k] > mx) mx = tmp_max[k];
        diff |= tmp_diff[k];
    }

    const uint32_t u0 = to_ordered_u32(data[0]);
    for (; i < n; ++i) {
        int32_t x = data[i];
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        diff |= (to_ordered_u32(x) ^ u0);
        if (i + 1 < n) {
            if (x > data[i + 1]) sorted = false;
            if (x < data[i + 1]) rev = false;
        }
    }
    return {sorted, rev, diff, mn, mx};
}

// -----------------------------------------------------------------------------
// In-Register AVX2 Bitonic Sorting Networks for int32_t
// -----------------------------------------------------------------------------
inline __m256i sort8_i32_reg(__m256i v) noexcept {
    // Stage 1: pairs (0,1)(2,3)(4,5)(6,7) alternating direction (+, -, +, -)
    {
        __m256i s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
        __m256i mn = _mm256_min_epi32(v, s);
        __m256i mx = _mm256_max_epi32(v, s);
        // Lanes 0,3,4,7 take min; lanes 1,2,5,6 take max -> mask 0b01100110 = 0x66
        v = _mm256_blend_epi32(mn, mx, 0x66);
    }
    // Stage 2: quads (bitonic merge of 4, alternating +, -)
    {
        __m256i s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
        __m256i mn = _mm256_min_epi32(v, s);
        __m256i mx = _mm256_max_epi32(v, s);
        // Low 4 ascending (0,1=min, 2,3=max), high 4 descending (4,5=max, 6,7=min) -> 0b00111100 = 0x3C
        v = _mm256_blend_epi32(mn, mx, 0x3C);

        s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
        mn = _mm256_min_epi32(v, s);
        mx = _mm256_max_epi32(v, s);
        // Low 4 ascending (0,2=min, 1,3=max), high 4 descending (4,6=max, 5,7=min) -> 0b01011010 = 0x5A
        v = _mm256_blend_epi32(mn, mx, 0x5A);
    }
    // Stage 3: full 8-element bitonic merge (ascending across all 8 lanes)
    {
        // Step 3a: cross-128-bit lane swap (0<->4, 1<->5, 2<->6, 3<->7)
        __m256i s = _mm256_permute2x128_si256(v, v, 0x01);
        __m256i mn = _mm256_min_epi32(v, s);
        __m256i mx = _mm256_max_epi32(v, s);
        // Low 4 take min, high 4 take max -> 0b11110000 = 0xF0
        v = _mm256_blend_epi32(mn, mx, 0xF0);

        // Step 3b: distance 2 within each 128-bit lane
        s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
        mn = _mm256_min_epi32(v, s);
        mx = _mm256_max_epi32(v, s);
        // 0,1=min, 2,3=max, 4,5=min, 6,7=max -> 0b11001100 = 0xCC
        v = _mm256_blend_epi32(mn, mx, 0xCC);

        // Step 3c: distance 1 within each 128-bit lane
        s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
        mn = _mm256_min_epi32(v, s);
        mx = _mm256_max_epi32(v, s);
        // 0,2,4,6=min, 1,3,5,7=max -> 0b10101010 = 0xAA
        v = _mm256_blend_epi32(mn, mx, 0xAA);
    }
    return v;
}

// Reverse all 8 lanes of an AVX2 register: [0,1,2,3,4,5,6,7] -> [7,6,5,4,3,2,1,0]
inline __m256i reverse8_i32(__m256i v) noexcept {
    __m256i swapped = _mm256_permute2x128_si256(v, v, 0x01);
    return _mm256_shuffle_epi32(swapped, _MM_SHUFFLE(0, 1, 2, 3));
}

// Bitonic merge of two ascending 8-element vectors a, b -> (lo8, hi8) ascending
inline void bitonic_merge_8x8_i32(__m256i& a, __m256i& b) noexcept {
    __m256i b_rev = reverse8_i32(b);
    __m256i lo = _mm256_min_epi32(a, b_rev);
    __m256i hi = _mm256_max_epi32(a, b_rev);

    // Finish 8-lane bitonic merge on lo and hi in parallel!
    auto merge8 = [](__m256i v) noexcept {
        __m256i s = _mm256_permute2x128_si256(v, v, 0x01);
        v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xF0);
        s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
        v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xCC);
        s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
        v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xAA);
        return v;
    };
    a = merge8(lo);
    b = merge8(hi);
}

inline void sort8_i32(int32_t* p) noexcept {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    v = sort8_i32_reg(v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

inline void sort16_i32(int32_t* p) noexcept {
    __m256i a = sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    __m256i b = sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8)));
    bitonic_merge_8x8_i32(a, b);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), a);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8), b);
}

// Sort 1..16 elements using padded register bitonic network (zero branches!)
inline void sort_small_i32_avx2(int32_t* p, size_t n) noexcept {
    if (n <= 1) return;
    if (n <= 8) {
        alignas(32) int32_t buf[8];
        for (size_t i = 0; i < n; ++i) buf[i] = p[i];
        for (size_t i = n; i < 8; ++i) buf[i] = INT32_MAX;
        __m256i v = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf), v);
        for (size_t i = 0; i < n; ++i) p[i] = buf[i];
        return;
    }
    if (n <= 16) {
        alignas(32) int32_t buf[16];
        for (size_t i = 0; i < n; ++i) buf[i] = p[i];
        for (size_t i = n; i < 16; ++i) buf[i] = INT32_MAX;
        __m256i a = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf)));
        __m256i b = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 8)));
        bitonic_merge_8x8_i32(a, b);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf), a);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 8), b);
        for (size_t i = 0; i < n; ++i) p[i] = buf[i];
        return;
    }
    // For 17..64: sort 16-element blocks in registers, then merge cleanly via insertion/bitonic
    if (n <= 32) {
        alignas(32) int32_t buf[32];
        for (size_t i = 0; i < n; ++i) buf[i] = p[i];
        for (size_t i = n; i < 32; ++i) buf[i] = INT32_MAX;
        __m256i v0 = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf)));
        __m256i v1 = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 8)));
        __m256i v2 = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 16)));
        __m256i v3 = sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 24)));
        // 4-vector odd-even / bitonic merge network on sorted 8-element chunks:
        bitonic_merge_8x8_i32(v0, v1); // [v0, v1] sorted (16)
        bitonic_merge_8x8_i32(v2, v3); // [v2, v3] sorted (16)
        // Merge two sorted 16-element sequences [v0,v1] and [v2,v3]:
        // Compare-exchange (v0, rev(v3)) and (v1, rev(v2)), then merge (lo) and (hi)
        __m256i r3 = reverse8_i32(v3);
        __m256i r2 = reverse8_i32(v2);
        __m256i a0 = _mm256_min_epi32(v0, r3);
        __m256i a3 = _mm256_max_epi32(v0, r3);
        __m256i a1 = _mm256_min_epi32(v1, r2);
        __m256i a2 = _mm256_max_epi32(v1, r2);
        // Now (a0, a1) are bitonic (min of paired) and (a2, a3) are bitonic:
        auto finish_bitonic_pair = [](__m256i& x, __m256i& y) noexcept {
            __m256i lo = _mm256_min_epi32(x, y);
            __m256i hi = _mm256_max_epi32(x, y);
            auto merge8 = [](__m256i v) noexcept {
                __m256i s = _mm256_permute2x128_si256(v, v, 0x01);
                v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xF0);
                s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
                v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xCC);
                s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
                v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xAA);
                return v;
            };
            x = merge8(lo);
            y = merge8(hi);
        };
        finish_bitonic_pair(a0, a1);
        finish_bitonic_pair(a2, a3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf),      a0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 8),  a1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 16), a2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 24), a3);
        for (size_t i = 0; i < n; ++i) p[i] = buf[i];
        return;
    }
    // Fallback for n > 32: insertion sort
    for (size_t i = 1; i < n; ++i) {
        int32_t key = p[i];
        size_t j = i;
        while (j > 0 && p[j - 1] > key) {
            p[j] = p[j - 1];
            --j;
        }
        p[j] = key;
    }
}

// -----------------------------------------------------------------------------
// AVX2 Double-Ended In-Place LUT Partitioner for int32_t
// Partitions [data, data + n) into:
//   [0, split)     : elements < pivot  (if strict_less == true)
//                    or <= pivot       (if strict_less == false)
//   [split, n)     : complementary elements
// Proven Invariant: free_L + free_R == 16; before every store pair, free_L >= 8 & free_R >= 8.
// -----------------------------------------------------------------------------
template <bool StrictLess = true>
inline size_t partition_i32_avx2(int32_t* data, size_t n, int32_t pivot) noexcept {
    if (n < 24) {
        size_t lo = 0;
        for (size_t i = 0; i < n; ++i) {
            bool go_left = StrictLess ? (data[i] < pivot) : (data[i] <= pivot);
            if (go_left) {
                std::swap(data[lo], data[i]);
                ++lo;
            }
        }
        return lo;
    }

    const __m256i v_piv = _mm256_set1_epi32(pivot);

    // Pre-buffer leftmost 8 and rightmost 8 elements into YMM registers
    __m256i v_first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
    __m256i v_last  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + n - 8));

    int32_t* r_lo = data + 8;
    int32_t* r_hi = data + n - 8;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto partition_vec = [&](__m256i v) noexcept {
        __m256i cmp;
        if constexpr (StrictLess) {
            // x < pivot  <=>  pivot > x
            cmp = _mm256_cmpgt_epi32(v_piv, v);
        } else {
            // x <= pivot <=>  !(x > pivot)
            cmp = _mm256_xor_si256(_mm256_cmpgt_epi32(v, v_piv), _mm256_set1_epi32(-1));
        }
        const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        const __m256i idx = _mm256_load_si256(reinterpret_cast<const __m256i*>(kPermLut32.table[mask]));
        const __m256i perm = _mm256_permutevar8x32_epi32(v, idx);
        const int k = kPermLut32.popcnt[mask];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), perm);
        w_lo += k;
        w_hi -= (8 - k);
    };

    // Main double-ended branchless loop
    while (r_lo + 8 <= r_hi) {
        __m256i v;
        if (static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi)) {
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_lo));
            r_lo += 8;
        } else {
            r_hi -= 8;
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_hi));
        }
        partition_vec(v);
    }

    // Save the 0..7 leftover unread elements
    int32_t tail[8];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) {
        tail[i] = r_lo[i];
    }

    // Flush v_first (guaranteed w_hi - w_lo = 16 + rem >= 16, so the two 8-elem stores are disjoint)
    partition_vec(v_first);

    // Flush v_last safely via stack buffer (w_hi - w_lo = 8 + rem could overlap if 0 < rem < 8)
    {
        __m256i cmp;
        if constexpr (StrictLess) {
            cmp = _mm256_cmpgt_epi32(v_piv, v_last);
        } else {
            cmp = _mm256_xor_si256(_mm256_cmpgt_epi32(v_last, v_piv), _mm256_set1_epi32(-1));
        }
        const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        const __m256i idx = _mm256_load_si256(reinterpret_cast<const __m256i*>(kPermLut32.table[mask]));
        const __m256i perm = _mm256_permutevar8x32_epi32(v_last, idx);
        const int k = kPermLut32.popcnt[mask];
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), perm);
        for (int i = 0; i < k; ++i) *w_lo++ = tmp[i];
        for (int i = k; i < 8; ++i) *--w_hi = tmp[i];
    }

    // Place the 0..7 leftover elements scalarly
    for (ptrdiff_t i = 0; i < rem; ++i) {
        bool go_left = StrictLess ? (tail[i] < pivot) : (tail[i] <= pivot);
        if (go_left) {
            *w_lo++ = tail[i];
        } else {
            *--w_hi = tail[i];
        }
    }

    return static_cast<size_t>(w_lo - data);
}

// -----------------------------------------------------------------------------
// AVX2 Double-Ended In-Place LUT Partitioner for int64_t (4 lanes / YMM)
// -----------------------------------------------------------------------------
template <bool StrictLess = true>
inline size_t partition_i64_avx2(int64_t* data, size_t n, int64_t pivot) noexcept {
    if (n < 12) {
        size_t lo = 0;
        for (size_t i = 0; i < n; ++i) {
            bool go_left = StrictLess ? (data[i] < pivot) : (data[i] <= pivot);
            if (go_left) {
                std::swap(data[lo], data[i]);
                ++lo;
            }
        }
        return lo;
    }

    const __m256i v_piv = _mm256_set1_epi64x(pivot);
    __m256i v_first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
    __m256i v_last  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + n - 4));

    int64_t* r_lo = data + 4;
    int64_t* r_hi = data + n - 4;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto partition_vec = [&](__m256i v) noexcept {
        __m256i cmp;
        if constexpr (StrictLess) {
            cmp = _mm256_cmpgt_epi64(v_piv, v);
        } else {
            cmp = _mm256_xor_si256(_mm256_cmpgt_epi64(v, v_piv), _mm256_set1_epi64x(-1));
        }
        const int mask = _mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        const __m256i idx = _mm256_load_si256(reinterpret_cast<const __m256i*>(kPermLut64.table[mask]));
        const __m256i perm = _mm256_permutevar8x32_epi32(v, idx);
        const int k = kPermLut64.popcnt[mask];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), perm);
        w_lo += k;
        w_hi -= (4 - k);
    };

    while (r_lo + 4 <= r_hi) {
        __m256i v;
        if (static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi)) {
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_lo));
            r_lo += 4;
        } else {
            r_hi -= 4;
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_hi));
        }
        partition_vec(v);
    }

    int64_t tail[4];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    partition_vec(v_first);
    {
        __m256i cmp;
        if constexpr (StrictLess) {
            cmp = _mm256_cmpgt_epi64(v_piv, v_last);
        } else {
            cmp = _mm256_xor_si256(_mm256_cmpgt_epi64(v_last, v_piv), _mm256_set1_epi64x(-1));
        }
        const int mask = _mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        const __m256i idx = _mm256_load_si256(reinterpret_cast<const __m256i*>(kPermLut64.table[mask]));
        const __m256i perm = _mm256_permutevar8x32_epi32(v_last, idx);
        const int k = kPermLut64.popcnt[mask];
        alignas(32) int64_t tmp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), perm);
        for (int i = 0; i < k; ++i) *w_lo++ = tmp[i];
        for (int i = k; i < 4; ++i) *--w_hi = tmp[i];
    }

    for (ptrdiff_t i = 0; i < rem; ++i) {
        bool go_left = StrictLess ? (tail[i] < pivot) : (tail[i] <= pivot);
        if (go_left) *w_lo++ = tail[i];
        else *--w_hi = tail[i];
    }
    return static_cast<size_t>(w_lo - data);
}

// -----------------------------------------------------------------------------
// Gather-Free Register-Resident 16-Way AVX2 Eytzinger Classifier (int32_t)
// Classifies 8 elements simultaneously against 15 sorted splitters s[0..14]
// using ZERO memory loads, ZERO gathers, ZERO branches (15 AVX2 ops / 8 elems).
// Bucket b in [0..15] satisfies: s[b-1] < x <= s[b]  (with s[-1]=-inf, s[15]=+inf)
// -----------------------------------------------------------------------------
struct EytzingerTree16 {
    __m256i v_root;  // broadcast s[7]
    __m256i v_l1_lo; // broadcast s[3]
    __m256i v_l1_hi; // broadcast s[11]
    __m256i v_lvl2;  // [s[1], s[5], s[9], s[13], 0, 0, 0, 0]
    __m256i v_lvl3;  // [s[0], s[2], s[4], s[6], s[8], s[10], s[12], s[14]]
    int32_t s[15];

    void init(const int32_t sorted_splitters[15]) noexcept {
        for (int i = 0; i < 15; ++i) s[i] = sorted_splitters[i];
        v_root  = _mm256_set1_epi32(s[7]);
        v_l1_lo = _mm256_set1_epi32(s[3]);
        v_l1_hi = _mm256_set1_epi32(s[11]);
        v_lvl2  = _mm256_setr_epi32(s[1], s[5], s[9], s[13], 0, 0, 0, 0);
        v_lvl3  = _mm256_setr_epi32(s[0], s[2], s[4], s[6], s[8], s[10], s[12], s[14]);
    }

    inline __m256i classify8(__m256i x) const noexcept {
        const __m256i zero = _mm256_setzero_si256();
        // Level 0: compare x > s[7]
        __m256i c0 = _mm256_cmpgt_epi32(x, v_root);
        __m256i idx = _mm256_sub_epi32(zero, c0); // 0 or 1

        // Level 1: select s[3] or s[11]
        __m256i sp1 = _mm256_blendv_epi8(v_l1_lo, v_l1_hi, c0);
        __m256i c1 = _mm256_cmpgt_epi32(x, sp1);
        idx = _mm256_sub_epi32(_mm256_add_epi32(idx, idx), c1); // 0..3

        // Level 2: select from [s[1], s[5], s[9], s[13]] via vpermd
        __m256i sp2 = _mm256_permutevar8x32_epi32(v_lvl2, idx);
        __m256i c2 = _mm256_cmpgt_epi32(x, sp2);
        idx = _mm256_sub_epi32(_mm256_add_epi32(idx, idx), c2); // 0..7

        // Level 3: select from [s[0], s[2], ..., s[14]] via vpermd
        __m256i sp3 = _mm256_permutevar8x32_epi32(v_lvl3, idx);
        __m256i c3 = _mm256_cmpgt_epi32(x, sp3);
        idx = _mm256_sub_epi32(_mm256_add_epi32(idx, idx), c3); // 0..15

        return idx;
    }

    inline int classify1(int32_t x) const noexcept {
        int b = (x > s[7]) ? 1 : 0;
        b = (b << 1) | ((x > (b ? s[11] : s[3])) ? 1 : 0);
        static constexpr int l2_map[4] = {1, 5, 9, 13};
        b = (b << 1) | ((x > s[l2_map[b]]) ? 1 : 0);
        b = (b << 1) | ((x > s[2 * b]) ? 1 : 0);
        return b;
    }
};

} // namespace avx2
} // namespace singularity
