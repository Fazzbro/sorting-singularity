#pragma once
// =============================================================================
// Sorting Singularity v4.1 — Native 512-Bit AVX-512 ZMM Kernels (Singularity-VQ)
//
// v4.1 Breakthroughs over v4.0:
//   1. Zero-Copy Direct-Masked ZMM Leaf Sorting Networks:
//        - Eliminates ALL buf[] stack memcpys and scalar padding loops across
//          n <= 256 (int32_t) and n <= 128 (int64_t) using direct masked ZMM
//          loads/stores with INT_MAX fill!
//   2. Zero-Permutexvar 4x-Unrolled L1 Right-Accumulator Partitioner:
//        - Cuts Port-5 shuffle pressure by 33% (eliminates permutexvar_epi32/64
//          on every vector!), zero memory-operand vpcompressstore (immune to
//          AMD Zen 4 50-cycle trap!), and pure unmasked 64B ZMM stores on BOTH
//          ends of the array!
//   3. Free Simultaneous (min_L, max_L, min_R, max_R) Tracking on Ports 0/1
//      (executes in parallel with Port-5 compress -> O(1) termination on equal runs!)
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
// 1. 512-Bit ZMM int32_t Zero-Copy Sorting Networks (16 -> 32 -> 64 -> 128 -> 256)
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
    v = cmp_exch_lanes16_i32(v, idx1, 0x6666);
    v = cmp_exch_lanes16_i32(v, idx2, 0x3C3C);
    v = cmp_exch_lanes16_i32(v, idx1, 0x5A5A);
    v = cmp_exch_lanes16_i32(v, idx4, 0x0FF0);
    v = cmp_exch_lanes16_i32(v, idx2, 0x33CC);
    v = cmp_exch_lanes16_i32(v, idx1, 0x55AA);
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

inline void sort_cols16_i32(__m512i v[16]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_i32(v[i], v[j]); };
    ce(0,1); ce(2,3); ce(4,5); ce(6,7); ce(8,9); ce(10,11); ce(12,13); ce(14,15);
    ce(0,2); ce(1,3); ce(4,6); ce(5,7); ce(8,10); ce(9,11); ce(12,14); ce(13,15);
    ce(0,4); ce(1,5); ce(2,6); ce(3,7); ce(8,12); ce(9,13); ce(10,14); ce(11,15);
    ce(0,8); ce(1,9); ce(2,10); ce(3,11); ce(4,12); ce(5,13); ce(6,14); ce(7,15);
    ce(5,10); ce(6,9); ce(3,12); ce(13,14); ce(7,11); ce(1,2); ce(4,8);
    ce(1,4); ce(7,13); ce(2,8); ce(11,14);
    ce(2,4); ce(5,6); ce(9,10); ce(11,13); ce(3,8); ce(7,12);
    ce(6,8); ce(10,12); ce(3,5); ce(7,9);
    ce(3,4); ce(5,6); ce(7,8); ce(9,10); ce(11,12);
    ce(6,7); ce(8,9);
}

inline __mmask16 mask16_for(size_t n, size_t offset) noexcept {
    if (offset >= n) return 0;
    const size_t rem = n - offset;
    return (rem >= 16) ? static_cast<__mmask16>(0xFFFFu)
                       : static_cast<__mmask16>((1u << rem) - 1u);
}

// Zero-Copy Direct-Masked ZMM Sort for ANY n <= 256 (ZERO stack buf[], ZERO memcpy!)
inline void sort_small_256_i32_zmm(int32_t* p, size_t n) noexcept {
    if (n <= 1) return;
    const __m512i v_max = _mm512_set1_epi32(INT32_MAX);
    if (n <= 16) {
        const __mmask16 m0 = mask16_for(n, 0);
        __m512i v0 = sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m0, p));
        _mm512_mask_storeu_epi32(p, m0, v0);
        return;
    }
    if (n <= 32) {
        const __mmask16 m1 = mask16_for(n, 16);
        __m512i v0 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p)));
        __m512i v1 = sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m1, p + 16));
        merge32_sorted_i32(v0, v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p), v0);
        _mm512_mask_storeu_epi32(p + 16, m1, v1);
        return;
    }
    if (n <= 64) {
        const __mmask16 m2 = mask16_for(n, 32);
        const __mmask16 m3 = mask16_for(n, 48);
        __m512i v0 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)));
        __m512i v1 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 16)));
        __m512i v2 = sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m2, p + 32));
        __m512i v3 = sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m3, p + 48));
        merge32_sorted_i32(v0, v1);
        merge32_sorted_i32(v2, v3);
        merge64_sorted_i32(v0, v1, v2, v3);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0),  v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 16), v1);
        _mm512_mask_storeu_epi32(p + 32, m2, v2);
        _mm512_mask_storeu_epi32(p + 48, m3, v3);
        return;
    }
    if (n <= 128) {
        __m512i v[8];
        __mmask16 ms[8];
        for (int i = 0; i < 4; ++i) {
            ms[i] = 0xFFFFu;
            v[i] = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16)));
        }
        for (int i = 4; i < 8; ++i) {
            ms[i] = mask16_for(n, static_cast<size_t>(i) * 16);
            v[i] = ms[i] ? sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, ms[i], p + i * 16)) : v_max;
        }
        merge32_sorted_i32(v[0], v[1]); merge32_sorted_i32(v[2], v[3]);
        merge32_sorted_i32(v[4], v[5]); merge32_sorted_i32(v[6], v[7]);
        merge64_sorted_i32(v[0], v[1], v[2], v[3]);
        merge64_sorted_i32(v[4], v[5], v[6], v[7]);
        merge128_sorted_i32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
        for (int i = 0; i < 4; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), v[i]);
        for (int i = 4; i < 8; ++i) if (ms[i]) _mm512_mask_storeu_epi32(p + i * 16, ms[i], v[i]);
        return;
    }
    // 129..256: Zero-Copy 16x16 Green's Column-Sort + Transpose + Bitonic Merge!
    __m512i v[16];
    __mmask16 ms[16];
    for (int i = 0; i < 8; ++i) {
        ms[i] = 0xFFFFu;
        v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
    }
    for (int i = 8; i < 16; ++i) {
        ms[i] = mask16_for(n, static_cast<size_t>(i) * 16);
        v[i] = ms[i] ? _mm512_mask_loadu_epi32(v_max, ms[i], p + i * 16) : v_max;
    }
    sort_cols16_i32(v);
    transpose16x16_i32(v);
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

    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), lo[i]);
    for (int i = 0; i < 8; ++i) if (ms[i + 8]) _mm512_mask_storeu_epi32(p + (i + 8) * 16, ms[i + 8], hi[i]);
}

// =============================================================================
// 2. 512-Bit ZMM int64_t Zero-Copy Sorting Networks (8 -> 16 -> 32 -> 64 -> 128)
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
    v = cmp_exch_lanes8_i64(v, idx1, 0x66);
    v = cmp_exch_lanes8_i64(v, idx2, 0x3C);
    v = cmp_exch_lanes8_i64(v, idx1, 0x5A);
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

inline __mmask8 mask8_for(size_t n, size_t offset) noexcept {
    if (offset >= n) return 0;
    const size_t rem = n - offset;
    return (rem >= 8) ? static_cast<__mmask8>(0xFFu)
                      : static_cast<__mmask8>((1u << rem) - 1u);
}

// Zero-Copy Direct-Masked ZMM Sort for ANY n <= 128 int64_t (ZERO memcpy!)
inline void sort_small_128_i64_zmm(int64_t* p, size_t n) noexcept {
    if (n <= 1) return;
    const __m512i v_max = _mm512_set1_epi64(INT64_MAX);
    if (n <= 8) {
        const __mmask8 m0 = mask8_for(n, 0);
        __m512i v0 = sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m0, p));
        _mm512_mask_storeu_epi64(p, m0, v0);
        return;
    }
    if (n <= 16) {
        const __mmask8 m1 = mask8_for(n, 8);
        __m512i v0 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p)));
        __m512i v1 = sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m1, p + 8));
        merge16_sorted_i64(v0, v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p), v0);
        _mm512_mask_storeu_epi64(p + 8, m1, v1);
        return;
    }
    if (n <= 32) {
        const __mmask8 m2 = mask8_for(n, 16);
        const __mmask8 m3 = mask8_for(n, 24);
        __m512i v0 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)));
        __m512i v1 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 8)));
        __m512i v2 = sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m2, p + 16));
        __m512i v3 = sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m3, p + 24));
        merge16_sorted_i64(v0, v1); merge16_sorted_i64(v2, v3);
        merge32_sorted_i64(v0, v1, v2, v3);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0), v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 8), v1);
        _mm512_mask_storeu_epi64(p + 16, m2, v2);
        _mm512_mask_storeu_epi64(p + 24, m3, v3);
        return;
    }
    if (n <= 64) {
        __m512i v[8];
        __mmask8 ms[8];
        for (int i = 0; i < 4; ++i) {
            ms[i] = 0xFFu;
            v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
        }
        for (int i = 4; i < 8; ++i) {
            ms[i] = mask8_for(n, static_cast<size_t>(i) * 8);
            v[i] = ms[i] ? _mm512_mask_loadu_epi64(v_max, ms[i], p + i * 8) : v_max;
        }
        sort64_i64_zmm_regs(v);
        for (int i = 0; i < 4; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), v[i]);
        for (int i = 4; i < 8; ++i) if (ms[i]) _mm512_mask_storeu_epi64(p + i * 8, ms[i], v[i]);
        return;
    }
    __m512i a[8], b[8];
    __mmask8 mb[8];
    for (int i = 0; i < 8; ++i) a[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
    for (int i = 0; i < 8; ++i) {
        mb[i] = mask8_for(n, static_cast<size_t>(i + 8) * 8);
        b[i] = mb[i] ? _mm512_mask_loadu_epi64(v_max, mb[i], p + (i + 8) * 8) : v_max;
    }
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

    for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), lo[i]);
    for (int i = 0; i < 8; ++i) if (mb[i]) _mm512_mask_storeu_epi64(p + (i + 8) * 8, mb[i], hi[i]);
}

// =============================================================================
// 3. Zero-Permutexvar 4x-Unrolled L1 Right-Accumulator ZMM Partitioners
//    - ONLY 2 Port-5 uops per 16 i32 / 8 i64 (33% less Port-5 pressure!)
//    - 100% UNMASKED 64B ZMM stores to main memory on BOTH ends!
//    - Free simultaneous (min_L, max_L, min_R, max_R) tracking on Ports 0/1!
// =============================================================================
template <bool StrictLess = true>
inline PartResult<int32_t> partition_i32_zmm(int32_t* data, size_t n, int32_t pivot) noexcept {
    alignas(64) int32_t edge[128];
    std::memcpy(edge,      data,          64 * sizeof(int32_t));
    std::memcpy(edge + 64, data + n - 64, 64 * sizeof(int32_t));

    // Tiny L1-resident right-side accumulator (320 bytes = 5 cache lines, 0 permutexvar!)
    alignas(64) int32_t r_buf[80];
    size_t r_cnt = 0;

    const __m512i v_piv = _mm512_set1_epi32(pivot);
    __m512i v_min_l = _mm512_set1_epi32(INT32_MAX);
    __m512i v_max_l = _mm512_set1_epi32(INT32_MIN);
    __m512i v_min_r = _mm512_set1_epi32(INT32_MAX);
    __m512i v_max_r = _mm512_set1_epi32(INT32_MIN);

    int32_t* r_lo = data + 64;
    int32_t* r_hi = data + n - 64;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto part16_acc = [&](__m512i v) noexcept {
        const __mmask16 m  = StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv)
                                        : _mm512_cmple_epi32_mask(v, v_piv);
        const __mmask16 nm = static_cast<__mmask16>(~m);
        v_min_l = _mm512_mask_min_epi32(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi32(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi32(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi32(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 16 - k;
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), _mm512_maskz_compress_epi32(m, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(r_buf + r_cnt), _mm512_maskz_compress_epi32(nm, v));
        w_lo  += k;
        r_cnt += static_cast<size_t>(rk);
    };

    auto flush_r_full = [&]() noexcept {
        size_t full = r_cnt & ~size_t(15);
        for (size_t off = 0; off < full; off += 16) {
            w_hi -= 16;
            _mm512_storeu_si512(reinterpret_cast<void*>(w_hi),
                                _mm512_load_si512(reinterpret_cast<const void*>(r_buf + off)));
        }
        const size_t rem_r = r_cnt - full;
        if (rem_r > 0 && full > 0) {
            _mm512_store_si512(reinterpret_cast<void*>(r_buf),
                               _mm512_load_si512(reinterpret_cast<const void*>(r_buf + full)));
        }
        r_cnt = rem_r;
    };

    while (r_lo + 64 <= r_hi) {
        // Account for r_cnt buffered right elements when balancing slack!
        const ptrdiff_t slack_l = r_lo - w_lo;
        const ptrdiff_t slack_r = (w_hi - r_hi) - static_cast<ptrdiff_t>(r_cnt);
        const bool take_left = (slack_l <= slack_r);
        const int32_t* src = take_left ? r_lo : (r_hi - 64);
        r_lo += take_left ? 64 : 0;
        r_hi -= take_left ? 0 : 64;

        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 32));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 48));
        part16_acc(v0);
        part16_acc(v1);
        part16_acc(v2);
        part16_acc(v3);
        flush_r_full();
    }

    int32_t tail[64];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    // Epilogue: process 8 edge vectors in two 4-vector batches (zero overwrites since tail is copied!)
    for (int e = 0; e < 64; e += 16) part16_acc(_mm512_load_si512(reinterpret_cast<const void*>(edge + e)));
    flush_r_full();

    // Last 4 vectors: use exact left masked stores on last 2 so w_lo never touches flushed w_hi!
    part16_acc(_mm512_load_si512(reinterpret_cast<const void*>(edge + 64)));
    part16_acc(_mm512_load_si512(reinterpret_cast<const void*>(edge + 80)));
    flush_r_full();

    auto part16_end = [&](__m512i v) noexcept {
        const __mmask16 m  = StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv)
                                        : _mm512_cmple_epi32_mask(v, v_piv);
        const __mmask16 nm = static_cast<__mmask16>(~m);
        v_min_l = _mm512_mask_min_epi32(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi32(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi32(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi32(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 16 - k;
        const __mmask16 lmask = static_cast<__mmask16>((1u << k) - 1u);
        _mm512_mask_storeu_epi32(w_lo, lmask, _mm512_maskz_compress_epi32(m, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(r_buf + r_cnt), _mm512_maskz_compress_epi32(nm, v));
        w_lo  += k;
        r_cnt += static_cast<size_t>(rk);
    };
    part16_end(_mm512_load_si512(reinterpret_cast<const void*>(edge + 96)));
    part16_end(_mm512_load_si512(reinterpret_cast<const void*>(edge + 112)));
    flush_r_full();

    // Flush remaining 0..15 buffered right elements
    if (r_cnt > 0) {
        w_hi -= r_cnt;
        std::memcpy(w_hi, r_buf, r_cnt * sizeof(int32_t));
    }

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

    alignas(64) int64_t r_buf[40];
    size_t r_cnt = 0;

    const __m512i v_piv = _mm512_set1_epi64(pivot);
    __m512i v_min_l = _mm512_set1_epi64(INT64_MAX);
    __m512i v_max_l = _mm512_set1_epi64(INT64_MIN);
    __m512i v_min_r = _mm512_set1_epi64(INT64_MAX);
    __m512i v_max_r = _mm512_set1_epi64(INT64_MIN);

    int64_t* r_lo = data + 32;
    int64_t* r_hi = data + n - 32;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto part8_acc = [&](__m512i v) noexcept {
        const __mmask8 m  = StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv)
                                       : _mm512_cmple_epi64_mask(v, v_piv);
        const __mmask8 nm = static_cast<__mmask8>(~m);
        v_min_l = _mm512_mask_min_epi64(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi64(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi64(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi64(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 8 - k;
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), _mm512_maskz_compress_epi64(m, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(r_buf + r_cnt), _mm512_maskz_compress_epi64(nm, v));
        w_lo  += k;
        r_cnt += static_cast<size_t>(rk);
    };

    auto flush_r_full = [&]() noexcept {
        size_t full = r_cnt & ~size_t(7);
        for (size_t off = 0; off < full; off += 8) {
            w_hi -= 8;
            _mm512_storeu_si512(reinterpret_cast<void*>(w_hi),
                                _mm512_load_si512(reinterpret_cast<const void*>(r_buf + off)));
        }
        const size_t rem_r = r_cnt - full;
        if (rem_r > 0 && full > 0) {
            _mm512_store_si512(reinterpret_cast<void*>(r_buf),
                               _mm512_load_si512(reinterpret_cast<const void*>(r_buf + full)));
        }
        r_cnt = rem_r;
    };

    while (r_lo + 32 <= r_hi) {
        const ptrdiff_t slack_l = r_lo - w_lo;
        const ptrdiff_t slack_r = (w_hi - r_hi) - static_cast<ptrdiff_t>(r_cnt);
        const bool take_left = (slack_l <= slack_r);
        const int64_t* src = take_left ? r_lo : (r_hi - 32);
        r_lo += take_left ? 32 : 0;
        r_hi -= take_left ? 0 : 32;

        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 8));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + 24));
        part8_acc(v0);
        part8_acc(v1);
        part8_acc(v2);
        part8_acc(v3);
        flush_r_full();
    }

    int64_t tail[32];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    for (int e = 0; e < 32; e += 8) part8_acc(_mm512_load_si512(reinterpret_cast<const void*>(edge + e)));
    flush_r_full();

    part8_acc(_mm512_load_si512(reinterpret_cast<const void*>(edge + 32)));
    part8_acc(_mm512_load_si512(reinterpret_cast<const void*>(edge + 40)));
    flush_r_full();

    auto part8_end = [&](__m512i v) noexcept {
        const __mmask8 m  = StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv)
                                       : _mm512_cmple_epi64_mask(v, v_piv);
        const __mmask8 nm = static_cast<__mmask8>(~m);
        v_min_l = _mm512_mask_min_epi64(v_min_l, m,  v_min_l, v);
        v_max_l = _mm512_mask_max_epi64(v_max_l, m,  v_max_l, v);
        v_min_r = _mm512_mask_min_epi64(v_min_r, nm, v_min_r, v);
        v_max_r = _mm512_mask_max_epi64(v_max_r, nm, v_max_r, v);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = 8 - k;
        const __mmask8 lmask = static_cast<__mmask8>((1u << k) - 1u);
        _mm512_mask_storeu_epi64(w_lo, lmask, _mm512_maskz_compress_epi64(m, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(r_buf + r_cnt), _mm512_maskz_compress_epi64(nm, v));
        w_lo  += k;
        r_cnt += static_cast<size_t>(rk);
    };
    part8_end(_mm512_load_si512(reinterpret_cast<const void*>(edge + 48)));
    part8_end(_mm512_load_si512(reinterpret_cast<const void*>(edge + 56)));
    flush_r_full();

    if (r_cnt > 0) {
        w_hi -= r_cnt;
        std::memcpy(w_hi, r_buf, r_cnt * sizeof(int64_t));
    }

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
