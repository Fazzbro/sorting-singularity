#pragma once
// =============================================================================
// Sorting Singularity v4 — Native 512-Bit AVX-512 ZMM Kernels (Singularity-VQ)
//
// Targets Intel Granite Rapids / Sapphire Rapids / Ice Lake & AMD Zen 4 / Zen 5:
//   1. Native ZMM Sorting Networks:
//        - int32_t: sort16/32/64/128/256_i32_zmm (16x16 Green's column-sort +
//          4-stage ZMM transpose + full 512-bit bitonic merge!)
//        - int64_t: sort8/16/32/64/128_i64_zmm (8x8 Bose-Nelson column-sort +
//          24-instruction ZMM transpose + full 512-bit bitonic merge!)
//   2. 100% Unmasked 64-Byte 4x-Unrolled Bidirectional Block Partitioners:
//        - Zero memory-operand vpcompressstore (avoids AMD Zen 4 50-cycle trap)
//        - Zero hot-loop masked stores (right-aligned permutexvar + unmasked
//          64B storeu on BOTH ends — eliminates Granite Rapids store-forwarding stalls!)
//        - Free simultaneous (min_L, max_L, min_R, max_R) tracking via single-cycle
//          masked min/max -> O(1) termination on all-equal partitions!
//   3. 48-Sample (3-ZMM) / 24-Sample (3-ZMM) Median Pivot Selection
//   4. 512-bit AVX-512 Float / Double Order-Preserving Bit Bijections
// =============================================================================

#if defined(__AVX512F__) && !defined(SINGULARITY_PORTABLE_ONLY)

#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstring>

namespace singularity {
namespace avx512 {

inline unsigned popcnt32(uint32_t x) noexcept {
#ifdef _MSC_VER
    return static_cast<unsigned>(__popcnt(x));
#else
    return static_cast<unsigned>(__builtin_popcount(x));
#endif
}

template <typename T>
struct PartResult {
    size_t split;
    T min_l;
    T max_l;
    T min_r;
    T max_r;
};

// =============================================================================
// 1. 512-Bit ZMM int32_t Sorting Networks (16 -> 32 -> 64 -> 128 -> 256)
// =============================================================================
inline void cmp_exch_i32(__m512i& a, __m512i& b) noexcept {
    __m512i mn = _mm512_min_epi32(a, b);
    __m512i mx = _mm512_max_epi32(a, b);
    a = mn;
    b = mx;
}

inline __m512i cmp_exch_lanes16_i32(__m512i v, __m512i idx, __mmask16 hi_mask) noexcept {
    __m512i p  = _mm512_permutexvar_epi32(idx, v);
    __m512i lo = _mm512_min_epi32(v, p);
    __m512i hi = _mm512_max_epi32(v, p);
    return _mm512_mask_mov_epi32(lo, hi_mask, hi);
}

inline __m512i reverse16_i32(__m512i v) noexcept {
    const __m512i idx = _mm512_set_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    return _mm512_permutexvar_epi32(idx, v);
}

inline __m512i merge16_bitonic_i32(__m512i v) noexcept {
    const __m512i idx8 = _mm512_set_epi32(7,6,5,4,3,2,1,0, 15,14,13,12,11,10,9,8);
    const __m512i idx4 = _mm512_set_epi32(11,10,9,8, 15,14,13,12, 3,2,1,0, 7,6,5,4);
    const __m512i idx2 = _mm512_set_epi32(13,12,15,14, 9,8,11,10, 5,4,7,6, 1,0,3,2);
    const __m512i idx1 = _mm512_set_epi32(14,15,12,13, 10,11,8,9, 6,7,4,5, 2,3,0,1);
    v = cmp_exch_lanes16_i32(v, idx8, 0xFF00);
    v = cmp_exch_lanes16_i32(v, idx4, 0xF0F0);
    v = cmp_exch_lanes16_i32(v, idx2, 0xCCCC);
    v = cmp_exch_lanes16_i32(v, idx1, 0xAAAA);
    return v;
}

inline __m512i sort16_i32_reg(__m512i v) noexcept {
    const __m512i idx1 = _mm512_set_epi32(14,15,12,13, 10,11,8,9, 6,7,4,5, 2,3,0,1);
    const __m512i idx2 = _mm512_set_epi32(13,12,15,14, 9,8,11,10, 5,4,7,6, 1,0,3,2);
    const __m512i idx4 = _mm512_set_epi32(11,10,9,8, 15,14,13,12, 3,2,1,0, 7,6,5,4);
    // Stage 1: sorted pairs alternating asc/desc -> bitonic 4s
    v = cmp_exch_lanes16_i32(v, idx1, 0x6666);
    // Stage 2: sorted 4s alternating asc/desc -> bitonic 8s
    v = cmp_exch_lanes16_i32(v, idx2, 0x3C3C);
    v = cmp_exch_lanes16_i32(v, idx1, 0x5A5A);
    // Stage 3: sorted 8s ([0..7] asc, [8..15] desc) -> bitonic 16
    v = cmp_exch_lanes16_i32(v, idx4, 0x0FF0);
    v = cmp_exch_lanes16_i32(v, idx2, 0x33CC);
    v = cmp_exch_lanes16_i32(v, idx1, 0x55AA);
    // Stage 4: bitonic 16 -> sorted 16 ascending
    return merge16_bitonic_i32(v);
}

inline void merge32_from_bitonic_i32(__m512i& a, __m512i& b) noexcept {
    cmp_exch_i32(a, b);
    a = merge16_bitonic_i32(a);
    b = merge16_bitonic_i32(b);
}

inline void merge32_sorted_i32(__m512i& a, __m512i& b) noexcept {
    __m512i br = reverse16_i32(b);
    __m512i lo = _mm512_min_epi32(a, br);
    __m512i hi = _mm512_max_epi32(a, br);
    a = merge16_bitonic_i32(lo);
    b = merge16_bitonic_i32(hi);
}

inline void merge64_from_bitonic_i32(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3) noexcept {
    cmp_exch_i32(v0, v2);
    cmp_exch_i32(v1, v3);
    merge32_from_bitonic_i32(v0, v1);
    merge32_from_bitonic_i32(v2, v3);
}

inline void merge64_sorted_i32(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3) noexcept {
    __m512i r3 = reverse16_i32(v3);
    __m512i r2 = reverse16_i32(v2);
    __m512i a0 = _mm512_min_epi32(v0, r3), a3 = _mm512_max_epi32(v0, r3);
    __m512i a1 = _mm512_min_epi32(v1, r2), a2 = _mm512_max_epi32(v1, r2);
    merge32_from_bitonic_i32(a0, a1);
    merge32_from_bitonic_i32(a2, a3);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3;
}

inline void merge128_from_bitonic_i32(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3,
                                      __m512i& v4, __m512i& v5, __m512i& v6, __m512i& v7) noexcept {
    cmp_exch_i32(v0, v4); cmp_exch_i32(v1, v5); cmp_exch_i32(v2, v6); cmp_exch_i32(v3, v7);
    merge64_from_bitonic_i32(v0, v1, v2, v3);
    merge64_from_bitonic_i32(v4, v5, v6, v7);
}

inline void merge128_sorted_i32(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3,
                                __m512i& v4, __m512i& v5, __m512i& v6, __m512i& v7) noexcept {
    __m512i r7 = reverse16_i32(v7), r6 = reverse16_i32(v6), r5 = reverse16_i32(v5), r4 = reverse16_i32(v4);
    __m512i a0 = _mm512_min_epi32(v0, r7), a7 = _mm512_max_epi32(v0, r7);
    __m512i a1 = _mm512_min_epi32(v1, r6), a6 = _mm512_max_epi32(v1, r6);
    __m512i a2 = _mm512_min_epi32(v2, r5), a5 = _mm512_max_epi32(v2, r5);
    __m512i a3 = _mm512_min_epi32(v3, r4), a4 = _mm512_max_epi32(v3, r4);
    merge64_from_bitonic_i32(a0, a1, a2, a3);
    merge64_from_bitonic_i32(a4, a5, a6, a7);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3; v4 = a4; v5 = a5; v6 = a6; v7 = a7;
}

// 16x16 int32_t ZMM Transpose (64 instructions total!)
inline void transpose16x16_i32(__m512i r[16]) noexcept {
    __m512i s[16];
    for (int i = 0; i < 16; i += 2) {
        s[i + 0] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        s[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    __m512i t[16];
    for (int g = 0; g < 16; g += 4) {
        t[g + 0] = _mm512_unpacklo_epi64(s[g + 0], s[g + 2]);
        t[g + 1] = _mm512_unpackhi_epi64(s[g + 0], s[g + 2]);
        t[g + 2] = _mm512_unpacklo_epi64(s[g + 1], s[g + 3]);
        t[g + 3] = _mm512_unpackhi_epi64(s[g + 1], s[g + 3]);
    }
    __m512i u[16];
    for (int k = 0; k < 4; ++k) {
        u[0 + k]  = _mm512_shuffle_i32x4(t[0 + k], t[4 + k],  0x44);
        u[4 + k]  = _mm512_shuffle_i32x4(t[0 + k], t[4 + k],  0xEE);
        u[8 + k]  = _mm512_shuffle_i32x4(t[8 + k], t[12 + k], 0x44);
        u[12 + k] = _mm512_shuffle_i32x4(t[8 + k], t[12 + k], 0xEE);
    }
    for (int k = 0; k < 4; ++k) {
        r[0 + k]  = _mm512_shuffle_i32x4(u[0 + k], u[8 + k],  0x88);
        r[4 + k]  = _mm512_shuffle_i32x4(u[0 + k], u[8 + k],  0xDD);
        r[8 + k]  = _mm512_shuffle_i32x4(u[4 + k], u[12 + k], 0x88);
        r[12 + k] = _mm512_shuffle_i32x4(u[4 + k], u[12 + k], 0xDD);
    }
}

// Green's optimal 60-comparator 16-element sorting network across 16 ZMM columns!
inline void sort_cols16_i32(__m512i v[16]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_i32(v[i], v[j]); };
    // Layer 1 (dist 1)
    ce(0,1); ce(2,3); ce(4,5); ce(6,7); ce(8,9); ce(10,11); ce(12,13); ce(14,15);
    // Layer 2 (dist 2)
    ce(0,2); ce(1,3); ce(4,6); ce(5,7); ce(8,10); ce(9,11); ce(12,14); ce(13,15);
    // Layer 3 (dist 4)
    ce(0,4); ce(1,5); ce(2,6); ce(3,7); ce(8,12); ce(9,13); ce(10,14); ce(11,15);
    // Layer 4 (dist 8)
    ce(0,8); ce(1,9); ce(2,10); ce(3,11); ce(4,12); ce(5,13); ce(6,14); ce(7,15);
    // Green's remaining 28 comparators
    ce(5,10); ce(6,9); ce(3,12); ce(13,14); ce(7,11); ce(1,2); ce(4,8);
    ce(1,4); ce(7,13); ce(2,8); ce(11,14);
    ce(2,4); ce(5,6); ce(9,10); ce(11,13); ce(3,8); ce(7,12);
    ce(6,8); ce(10,12); ce(3,5); ce(7,9);
    ce(3,4); ce(5,6); ce(7,8); ce(9,10); ce(11,12);
    ce(6,7); ce(8,9);
}

inline void sort256_i32_zmm(int32_t* p) noexcept {
    __m512i v[16];
    for (int i = 0; i < 16; ++i) v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
    // 1. Sort 16 columns of 16 in parallel (60 cmp_exch = 120 instructions!)
    sort_cols16_i32(v);
    // 2. Transpose 16x16 -> now v[0..15] are SIXTEEN sorted 16-element ZMM registers!
    transpose16x16_i32(v);
    // 3. Merge 16 -> 32 -> 64 -> 128 -> 256 completely in 32 ZMM registers!
    for (int i = 0; i < 16; i += 2) merge32_sorted_i32(v[i], v[i + 1]);
    for (int i = 0; i < 16; i += 4) merge64_sorted_i32(v[i], v[i + 1], v[i + 2], v[i + 3]);
    merge128_sorted_i32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    merge128_sorted_i32(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);

    __m512i lo[8], hi[8];
    for (int i = 0; i < 8; ++i) {
        __m512i rv = reverse16_i32(v[15 - i]);
        lo[i]     = _mm512_min_epi32(v[i], rv);
        hi[7 - i] = _mm512_max_epi32(v[i], rv);
    }
    merge128_from_bitonic_i32(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]);
    merge128_from_bitonic_i32(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]);

    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16),      lo[i]);
    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + (i + 8) * 16), hi[i]);
}

inline void sort_small_256_i32_zmm(int32_t* p, size_t n) noexcept {
    if (n <= 1) return;
    if (n <= 16) {
        const __mmask16 m = static_cast<__mmask16>((1u << n) - 1u);
        __m512i v = _mm512_mask_loadu_epi32(_mm512_set1_epi32(INT32_MAX), m, p);
        v = sort16_i32_reg(v);
        _mm512_mask_storeu_epi32(p, m, v);
        return;
    }
    if (n <= 32) {
        const __mmask16 m1 = static_cast<__mmask16>((1u << (n - 16)) - 1u);
        __m512i v0 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p)));
        __m512i v1 = sort16_i32_reg(_mm512_mask_loadu_epi32(_mm512_set1_epi32(INT32_MAX), m1, p + 16));
        merge32_sorted_i32(v0, v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p), v0);
        _mm512_mask_storeu_epi32(p + 16, m1, v1);
        return;
    }
    if (n <= 64) {
        alignas(64) int32_t buf[64];
        std::memcpy(buf, p, n * sizeof(int32_t));
        for (size_t i = n; i < 64; ++i) buf[i] = INT32_MAX;
        __m512i v0 = sort16_i32_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 0)));
        __m512i v1 = sort16_i32_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 16)));
        __m512i v2 = sort16_i32_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 32)));
        __m512i v3 = sort16_i32_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 48)));
        merge32_sorted_i32(v0, v1);
        merge32_sorted_i32(v2, v3);
        merge64_sorted_i32(v0, v1, v2, v3);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 0),  v0);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 16), v1);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 32), v2);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 48), v3);
        std::memcpy(p, buf, n * sizeof(int32_t));
        return;
    }
    if (n <= 128) {
        alignas(64) int32_t buf[128];
        std::memcpy(buf, p, n * sizeof(int32_t));
        for (size_t i = n; i < 128; ++i) buf[i] = INT32_MAX;
        __m512i v[8];
        for (int i = 0; i < 8; ++i) v[i] = sort16_i32_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + i * 16)));
        merge32_sorted_i32(v[0], v[1]); merge32_sorted_i32(v[2], v[3]);
        merge32_sorted_i32(v[4], v[5]); merge32_sorted_i32(v[6], v[7]);
        merge64_sorted_i32(v[0], v[1], v[2], v[3]);
        merge64_sorted_i32(v[4], v[5], v[6], v[7]);
        merge128_sorted_i32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        for (int i = 0; i < 8; ++i) _mm512_store_si512(reinterpret_cast<void*>(buf + i * 16), v[i]);
        std::memcpy(p, buf, n * sizeof(int32_t));
        return;
    }
    if (n == 256) {
        sort256_i32_zmm(p);
        return;
    }
    alignas(64) int32_t buf[256];
    std::memcpy(buf, p, n * sizeof(int32_t));
    for (size_t i = n; i < 256; ++i) buf[i] = INT32_MAX;
    sort256_i32_zmm(buf);
    std::memcpy(p, buf, n * sizeof(int32_t));
}

// =============================================================================
// 2. 512-Bit ZMM int64_t Sorting Networks (8 -> 16 -> 32 -> 64 -> 128)
// =============================================================================
inline void cmp_exch_i64(__m512i& a, __m512i& b) noexcept {
    __m512i mn = _mm512_min_epi64(a, b);
    __m512i mx = _mm512_max_epi64(a, b);
    a = mn;
    b = mx;
}

inline __m512i cmp_exch_lanes8_i64(__m512i v, __m512i idx, __mmask8 hi_mask) noexcept {
    __m512i p  = _mm512_permutexvar_epi64(idx, v);
    __m512i lo = _mm512_min_epi64(v, p);
    __m512i hi = _mm512_max_epi64(v, p);
    return _mm512_mask_mov_epi64(lo, hi_mask, hi);
}

inline __m512i reverse8_i64(__m512i v) noexcept {
    const __m512i idx = _mm512_set_epi64(0,1,2,3,4,5,6,7);
    return _mm512_permutexvar_epi64(idx, v);
}

inline __m512i merge8_bitonic_i64(__m512i v) noexcept {
    const __m512i idx4 = _mm512_set_epi64(3,2,1,0, 7,6,5,4);
    const __m512i idx2 = _mm512_set_epi64(5,4,7,6, 1,0,3,2);
    const __m512i idx1 = _mm512_set_epi64(6,7,4,5, 2,3,0,1);
    v = cmp_exch_lanes8_i64(v, idx4, 0xF0);
    v = cmp_exch_lanes8_i64(v, idx2, 0xCC);
    v = cmp_exch_lanes8_i64(v, idx1, 0xAA);
    return v;
}

inline __m512i sort8_i64_reg(__m512i v) noexcept {
    const __m512i idx1 = _mm512_set_epi64(6,7,4,5, 2,3,0,1);
    const __m512i idx2 = _mm512_set_epi64(5,4,7,6, 1,0,3,2);
    // Stage 1: pairs -> bitonic 4s
    v = cmp_exch_lanes8_i64(v, idx1, 0x66);
    // Stage 2: sorted 4s ([0..3] asc, [4..7] desc) -> bitonic 8
    v = cmp_exch_lanes8_i64(v, idx2, 0x3C);
    v = cmp_exch_lanes8_i64(v, idx1, 0x5A);
    // Stage 3: bitonic 8 -> sorted 8 ascending
    return merge8_bitonic_i64(v);
}

inline void merge16_from_bitonic_i64(__m512i& a, __m512i& b) noexcept {
    cmp_exch_i64(a, b);
    a = merge8_bitonic_i64(a);
    b = merge8_bitonic_i64(b);
}

inline void merge16_sorted_i64(__m512i& a, __m512i& b) noexcept {
    __m512i br = reverse8_i64(b);
    __m512i lo = _mm512_min_epi64(a, br);
    __m512i hi = _mm512_max_epi64(a, br);
    a = merge8_bitonic_i64(lo);
    b = merge8_bitonic_i64(hi);
}

inline void merge32_from_bitonic_i64(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3) noexcept {
    cmp_exch_i64(v0, v2);
    cmp_exch_i64(v1, v3);
    merge16_from_bitonic_i64(v0, v1);
    merge16_from_bitonic_i64(v2, v3);
}

inline void merge32_sorted_i64(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3) noexcept {
    __m512i r3 = reverse8_i64(v3), r2 = reverse8_i64(v2);
    __m512i a0 = _mm512_min_epi64(v0, r3), a3 = _mm512_max_epi64(v0, r3);
    __m512i a1 = _mm512_min_epi64(v1, r2), a2 = _mm512_max_epi64(v1, r2);
    merge16_from_bitonic_i64(a0, a1);
    merge16_from_bitonic_i64(a2, a3);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3;
}

inline void merge64_from_bitonic_i64(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3,
                                     __m512i& v4, __m512i& v5, __m512i& v6, __m512i& v7) noexcept {
    cmp_exch_i64(v0, v4); cmp_exch_i64(v1, v5); cmp_exch_i64(v2, v6); cmp_exch_i64(v3, v7);
    merge32_from_bitonic_i64(v0, v1, v2, v3);
    merge32_from_bitonic_i64(v4, v5, v6, v7);
}

inline void merge64_sorted_i64(__m512i& v0, __m512i& v1, __m512i& v2, __m512i& v3,
                               __m512i& v4, __m512i& v5, __m512i& v6, __m512i& v7) noexcept {
    __m512i r7 = reverse8_i64(v7), r6 = reverse8_i64(v6), r5 = reverse8_i64(v5), r4 = reverse8_i64(v4);
    __m512i a0 = _mm512_min_epi64(v0, r7), a7 = _mm512_max_epi64(v0, r7);
    __m512i a1 = _mm512_min_epi64(v1, r6), a6 = _mm512_max_epi64(v1, r6);
    __m512i a2 = _mm512_min_epi64(v2, r5), a5 = _mm512_max_epi64(v2, r5);
    __m512i a3 = _mm512_min_epi64(v3, r4), a4 = _mm512_max_epi64(v3, r4);
    merge32_from_bitonic_i64(a0, a1, a2, a3);
    merge32_from_bitonic_i64(a4, a5, a6, a7);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3; v4 = a4; v5 = a5; v6 = a6; v7 = a7;
}

// 8x8 int64_t ZMM Transpose (24 instructions total!)
inline void transpose8x8_i64(__m512i r[8]) noexcept {
    __m512i t[8];
    for (int g = 0; g < 8; g += 2) {
        t[g + 0] = _mm512_unpacklo_epi64(r[g], r[g + 1]);
        t[g + 1] = _mm512_unpackhi_epi64(r[g], r[g + 1]);
    }
    __m512i u[8];
    for (int k = 0; k < 2; ++k) {
        u[0 + k] = _mm512_shuffle_i64x2(t[0 + k], t[2 + k], 0x44);
        u[2 + k] = _mm512_shuffle_i64x2(t[0 + k], t[2 + k], 0xEE);
        u[4 + k] = _mm512_shuffle_i64x2(t[4 + k], t[6 + k], 0x44);
        u[6 + k] = _mm512_shuffle_i64x2(t[4 + k], t[6 + k], 0xEE);
    }
    for (int k = 0; k < 2; ++k) {
        r[0 + k] = _mm512_shuffle_i64x2(u[0 + k], u[4 + k], 0x88);
        r[2 + k] = _mm512_shuffle_i64x2(u[0 + k], u[4 + k], 0xDD);
        r[4 + k] = _mm512_shuffle_i64x2(u[2 + k], u[6 + k], 0x88);
        r[6 + k] = _mm512_shuffle_i64x2(u[2 + k], u[6 + k], 0xDD);
    }
}

// Optimal 19-comparator 8-element Bose-Nelson network across 8 ZMM columns!
inline void sort_cols8_i64(__m512i v[8]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_i64(v[i], v[j]); };
    ce(0,1); ce(2,3); ce(4,5); ce(6,7);
    ce(0,2); ce(1,3); ce(4,6); ce(5,7);
    ce(1,2); ce(5,6);
    ce(0,4); ce(3,7);
    ce(1,5); ce(2,6);
    ce(2,4); ce(3,5);
    ce(1,2); ce(3,4); ce(5,6);
}

inline void sort64_i64_zmm_regs(__m512i v[8]) noexcept {
    sort_cols8_i64(v);
    transpose8x8_i64(v);
    merge16_sorted_i64(v[0], v[1]); merge16_sorted_i64(v[2], v[3]);
    merge16_sorted_i64(v[4], v[5]); merge16_sorted_i64(v[6], v[7]);
    merge32_sorted_i64(v[0], v[1], v[2], v[3]);
    merge32_sorted_i64(v[4], v[5], v[6], v[7]);
    merge64_sorted_i64(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
}

inline void sort128_i64_zmm(int64_t* p) noexcept {
    __m512i a[8], b[8];
    for (int i = 0; i < 8; ++i) a[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
    for (int i = 0; i < 8; ++i) b[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + (i + 8) * 8));
    sort64_i64_zmm_regs(a);
    sort64_i64_zmm_regs(b);

    __m512i lo[8], hi[8];
    for (int i = 0; i < 8; ++i) {
        __m512i rb = reverse8_i64(b[7 - i]);
        lo[i]     = _mm512_min_epi64(a[i], rb);
        hi[7 - i] = _mm512_max_epi64(a[i], rb);
    }
    merge64_from_bitonic_i64(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7]);
    merge64_from_bitonic_i64(hi[0], hi[1], hi[2], hi[3], hi[4], hi[5], hi[6], hi[7]);

    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8),      lo[i]);
    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + (i + 8) * 8), hi[i]);
}

inline void sort_small_128_i64_zmm(int64_t* p, size_t n) noexcept {
    if (n <= 1) return;
    if (n <= 8) {
        const __mmask8 m = static_cast<__mmask8>((1u << n) - 1u);
        __m512i v = _mm512_mask_loadu_epi64(_mm512_set1_epi64(INT64_MAX), m, p);
        v = sort8_i64_reg(v);
        _mm512_mask_storeu_epi64(p, m, v);
        return;
    }
    if (n <= 16) {
        const __mmask8 m1 = static_cast<__mmask8>((1u << (n - 8)) - 1u);
        __m512i v0 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p)));
        __m512i v1 = sort8_i64_reg(_mm512_mask_loadu_epi64(_mm512_set1_epi64(INT64_MAX), m1, p + 8));
        merge16_sorted_i64(v0, v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p), v0);
        _mm512_mask_storeu_epi64(p + 8, m1, v1);
        return;
    }
    if (n <= 32) {
        alignas(64) int64_t buf[32];
        std::memcpy(buf, p, n * sizeof(int64_t));
        for (size_t i = n; i < 32; ++i) buf[i] = INT64_MAX;
        __m512i v0 = sort8_i64_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 0)));
        __m512i v1 = sort8_i64_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 8)));
        __m512i v2 = sort8_i64_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 16)));
        __m512i v3 = sort8_i64_reg(_mm512_load_si512(reinterpret_cast<const void*>(buf + 24)));
        merge16_sorted_i64(v0, v1); merge16_sorted_i64(v2, v3);
        merge32_sorted_i64(v0, v1, v2, v3);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 0),  v0);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 8),  v1);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 16), v2);
        _mm512_store_si512(reinterpret_cast<void*>(buf + 24), v3);
        std::memcpy(p, buf, n * sizeof(int64_t));
        return;
    }
    if (n <= 64) {
        alignas(64) int64_t buf[64];
        std::memcpy(buf, p, n * sizeof(int64_t));
        for (size_t i = n; i < 64; ++i) buf[i] = INT64_MAX;
        __m512i v[8];
        for (int i = 0; i < 8; ++i) v[i] = _mm512_load_si512(reinterpret_cast<const void*>(buf + i * 8));
        sort64_i64_zmm_regs(v);
        for (int i = 0; i < 8; ++i) _mm512_store_si512(reinterpret_cast<void*>(buf + i * 8), v[i]);
        std::memcpy(p, buf, n * sizeof(int64_t));
        return;
    }
    if (n == 128) {
        sort128_i64_zmm(p);
        return;
    }
    alignas(64) int64_t buf[128];
    std::memcpy(buf, p, n * sizeof(int64_t));
    for (size_t i = n; i < 128; ++i) buf[i] = INT64_MAX;
    sort128_i64_zmm(buf);
    std::memcpy(p, buf, n * sizeof(int64_t));
}

// =============================================================================
// 3. 100% Unmasked 64B 4x-Unrolled ZMM Partitioners + Free (min, max) Tracking
// =============================================================================
template <bool StrictLess = true>
inline PartResult<int32_t> partition_i32_zmm(int32_t* data, size_t n, int32_t pivot) noexcept {
    alignas(64) int32_t edge[128];
    std::memcpy(edge,      data,          64 * sizeof(int32_t));
    std::memcpy(edge + 64, data + n - 64, 64 * sizeof(int32_t));

    const __m512i v_piv = _mm512_set1_epi32(pivot);
    const __m512i v_rev = _mm512_set_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m512i v_min_l = _mm512_set1_epi32(INT32_MAX);
    __m512i v_max_l = _mm512_set1_epi32(INT32_MIN);
    __m512i v_min_r = _mm512_set1_epi32(INT32_MAX);
    __m512i v_max_r = _mm512_set1_epi32(INT32_MIN);

    int32_t* r_lo = data + 64;
    int32_t* r_hi = data + n - 64;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    // Hot loop: 100% UNMASKED 64B streaming stores on BOTH ends!
    auto part16_unmasked = [&](__m512i v) noexcept {
        const __mmask16 m  = StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv)
                                        : _mm512_cmple_epi32_mask(v, v_piv);
        const __mmask16 nm = static_cast<__mmask16>(~m);
        v_min_l = _mm512_mask_min_epi32(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi32(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi32(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi32(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 16 - k;
        const __m512i v_lo = _mm512_maskz_compress_epi32(m, v);
        const __m512i v_hi = _mm512_permutexvar_epi32(v_rev, _mm512_maskz_compress_epi32(nm, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), v_lo);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi - 16), v_hi);
        w_lo += k;
        w_hi -= rk;
    };

    auto part16_exact = [&](__m512i v) noexcept {
        const __mmask16 m  = StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv)
                                        : _mm512_cmple_epi32_mask(v, v_piv);
        const __mmask16 nm = static_cast<__mmask16>(~m);
        v_min_l = _mm512_mask_min_epi32(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi32(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi32(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi32(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 16 - k;
        const __m512i v_lo = _mm512_maskz_compress_epi32(m, v);
        const __m512i v_hi = _mm512_maskz_compress_epi32(nm, v);
        const __mmask16 lmask = static_cast<__mmask16>((1u << k) - 1u);
        const __mmask16 rmask = static_cast<__mmask16>((1u << rk) - 1u);
        _mm512_mask_storeu_epi32(w_lo, lmask, v_lo);
        _mm512_mask_storeu_epi32(w_hi - rk, rmask, v_hi);
        w_lo += k;
        w_hi -= rk;
    };

    while (r_lo + 64 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int32_t* src = take_left ? r_lo : (r_hi - 64);
        r_lo += take_left ? 64 : 0;
        r_hi -= take_left ? 0 : 64;

        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 32));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 48));
        part16_unmasked(v0);
        part16_unmasked(v1);
        part16_unmasked(v2);
        part16_unmasked(v3);
    }

    int32_t tail[64];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    // First 6 of 8 edge vectors still have >= 32 gap -> unmasked! Last 2 exact!
    for (int e = 0; e < 96; e += 16) {
        part16_unmasked(_mm512_load_si512(reinterpret_cast<const void*>(edge + e)));
    }
    part16_exact(_mm512_load_si512(reinterpret_cast<const void*>(edge + 96)));
    part16_exact(_mm512_load_si512(reinterpret_cast<const void*>(edge + 112)));

    int32_t mn_l = _mm512_reduce_min_epi32(v_min_l);
    int32_t mx_l = _mm512_reduce_max_epi32(v_max_l);
    int32_t mn_r = _mm512_reduce_min_epi32(v_min_r);
    int32_t mx_r = _mm512_reduce_max_epi32(v_max_r);

    for (ptrdiff_t i = 0; i < rem; ++i) {
        const int32_t val = tail[i];
        bool go_left = StrictLess ? (val < pivot) : (val <= pivot);
        if (go_left) {
            *w_lo++ = val;
            if (val < mn_l) mn_l = val;
            if (val > mx_l) mx_l = val;
        } else {
            *--w_hi = val;
            if (val < mn_r) mn_r = val;
            if (val > mx_r) mx_r = val;
        }
    }
    return {static_cast<size_t>(w_lo - data), mn_l, mx_l, mn_r, mx_r};
}

template <bool StrictLess = true>
inline PartResult<int64_t> partition_i64_zmm(int64_t* data, size_t n, int64_t pivot) noexcept {
    alignas(64) int64_t edge[64];
    std::memcpy(edge,      data,          32 * sizeof(int64_t));
    std::memcpy(edge + 32, data + n - 32, 32 * sizeof(int64_t));

    const __m512i v_piv = _mm512_set1_epi64(pivot);
    const __m512i v_rev = _mm512_set_epi64(0,1,2,3,4,5,6,7);
    __m512i v_min_l = _mm512_set1_epi64(INT64_MAX);
    __m512i v_max_l = _mm512_set1_epi64(INT64_MIN);
    __m512i v_min_r = _mm512_set1_epi64(INT64_MAX);
    __m512i v_max_r = _mm512_set1_epi64(INT64_MIN);

    int64_t* r_lo = data + 32;
    int64_t* r_hi = data + n - 32;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto part8_unmasked = [&](__m512i v) noexcept {
        const __mmask8 m  = StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv)
                                       : _mm512_cmple_epi64_mask(v, v_piv);
        const __mmask8 nm = static_cast<__mmask8>(~m);
        v_min_l = _mm512_mask_min_epi64(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi64(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi64(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi64(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 8 - k;
        const __m512i v_lo = _mm512_maskz_compress_epi64(m, v);
        const __m512i v_hi = _mm512_permutexvar_epi64(v_rev, _mm512_maskz_compress_epi64(nm, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), v_lo);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi - 8), v_hi);
        w_lo += k;
        w_hi -= rk;
    };

    auto part8_exact = [&](__m512i v) noexcept {
        const __mmask8 m  = StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv)
                                       : _mm512_cmple_epi64_mask(v, v_piv);
        const __mmask8 nm = static_cast<__mmask8>(~m);
        v_min_l = _mm512_mask_min_epi64(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi64(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi64(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi64(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 8 - k;
        const __m512i v_lo = _mm512_maskz_compress_epi64(m, v);
        const __m512i v_hi = _mm512_maskz_compress_epi64(nm, v);
        const __mmask8 lmask = static_cast<__mmask8>((1u << k) - 1u);
        const __mmask8 rmask = static_cast<__mmask8>((1u << rk) - 1u);
        _mm512_mask_storeu_epi64(w_lo, lmask, v_lo);
        _mm512_mask_storeu_epi64(w_hi - rk, rmask, v_hi);
        w_lo += k;
        w_hi -= rk;
    };

    while (r_lo + 32 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int64_t* src = take_left ? r_lo : (r_hi - 32);
        r_lo += take_left ? 32 : 0;
        r_hi -= take_left ? 0 : 32;

        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 8));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 24));
        part8_unmasked(v0);
        part8_unmasked(v1);
        part8_unmasked(v2);
        part8_unmasked(v3);
    }

    int64_t tail[32];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    for (int e = 0; e < 48; e += 8) {
        part8_unmasked(_mm512_load_si512(reinterpret_cast<const void*>(edge + e)));
    }
    part8_exact(_mm512_load_si512(reinterpret_cast<const void*>(edge + 48)));
    part8_exact(_mm512_load_si512(reinterpret_cast<const void*>(edge + 56)));

    int64_t mn_l = _mm512_reduce_min_epi64(v_min_l);
    int64_t mx_l = _mm512_reduce_max_epi64(v_max_l);
    int64_t mn_r = _mm512_reduce_min_epi64(v_min_r);
    int64_t mx_r = _mm512_reduce_max_epi64(v_max_r);

    for (ptrdiff_t i = 0; i < rem; ++i) {
        const int64_t val = tail[i];
        bool go_left = StrictLess ? (val < pivot) : (val <= pivot);
        if (go_left) {
            *w_lo++ = val;
            if (val < mn_l) mn_l = val;
            if (val > mx_l) mx_l = val;
        } else {
            *--w_hi = val;
            if (val < mn_r) mn_r = val;
            if (val > mx_r) mx_r = val;
        }
    }
    return {static_cast<size_t>(w_lo - data), mn_l, mx_l, mn_r, mx_r};
}

// =============================================================================
// 4. 48-Sample (i32) & 24-Sample (i64) 3-ZMM Median Pivot Selection
// =============================================================================
template <typename T>
struct ZmmPivot {
    T pivot;
    bool heavy_dup;
    bool likely_min;
};

inline ZmmPivot<int32_t> select_pivot_zmm_i32(const int32_t* a, size_t n) noexcept {
    __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(a));
    __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + (n >> 1) - 8));
    __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + n - 16));
    __m512i mn01 = _mm512_min_epi32(v0, v1);
    __m512i mx01 = _mm512_max_epi32(v0, v1);
    __m512i med16 = sort16_i32_reg(_mm512_max_epi32(mn01, _mm512_min_epi32(mx01, v2)));
    alignas(64) int32_t s[16];
    _mm512_store_si512(reinterpret_cast<void*>(s), med16);
    const int32_t p = s[7];
    const bool likely_min = (s[0] == p);
    const bool heavy_dup  = likely_min || (s[5] == p && s[9] == p);
    return {p, heavy_dup, likely_min};
}

inline ZmmPivot<int64_t> select_pivot_zmm_i64(const int64_t* a, size_t n) noexcept {
    __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(a));
    __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + (n >> 1) - 4));
    __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + n - 8));
    __m512i mn01 = _mm512_min_epi64(v0, v1);
    __m512i mx01 = _mm512_max_epi64(v0, v1);
    __m512i med8 = sort8_i64_reg(_mm512_max_epi64(mn01, _mm512_min_epi64(mx01, v2)));
    alignas(64) int64_t s[8];
    _mm512_store_si512(reinterpret_cast<void*>(s), med8);
    const int64_t p = s[3];
    const bool likely_min = (s[0] == p);
    const bool heavy_dup  = likely_min || (s[2] == p && s[4] == p);
    return {p, heavy_dup, likely_min};
}

// =============================================================================
// 5. 512-Bit AVX-512 IEEE-754 Float / Double Order-Preserving Involutions
// =============================================================================
inline void float_to_sortable_i32_zmm(float* data, size_t n) noexcept {
    const __m512i v_mask = _mm512_set1_epi32(0x7FFFFFFF);
    auto* p = reinterpret_cast<int32_t*>(data);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
        __m512i s = _mm512_srai_epi32(v, 31);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + i), _mm512_xor_si512(v, _mm512_and_si512(s, v_mask)));
    }
    for (; i < n; ++i) {
        int32_t x = p[i];
        p[i] = x ^ ((x >> 31) & 0x7FFFFFFF);
    }
}

inline void double_to_sortable_i64_zmm(double* data, size_t n) noexcept {
    const __m512i v_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    auto* p = reinterpret_cast<int64_t*>(data);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i));
        __m512i s = _mm512_srai_epi64(v, 63);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + i), _mm512_xor_si512(v, _mm512_and_si512(s, v_mask)));
    }
    for (; i < n; ++i) {
        int64_t x = p[i];
        p[i] = x ^ ((x >> 63) & 0x7FFFFFFFFFFFFFFFLL);
    }
}

} // namespace avx512
} // namespace singularity

#endif // __AVX512F__ && !SINGULARITY_PORTABLE_ONLY
