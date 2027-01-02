#pragma once
// =============================================================================
// Sorting Singularity v4.4 — Native 512-Bit AVX-512 ZMM Kernels (Singularity-VQ)
//
// v4.4 Silicon Breakthroughs:
//   1. Zero-Store-Forwarding-Stall 2x-Interleaved ZMM Partitioner:
//        - Eliminates L1 r_buf round-trip & 15-cycle store-forwarding stalls!
//        - Pure 2-cycle register _mm512_maskz_compress_* (0 permutexvar, 100%
//          immune to AMD Zen 4's 50-cycle memory-operand vpcompressstore cliff!)
//          + unmasked 64B store on left + exact masked store (0xFFFFu >> k) on right!
//        - Template TrackMinMax=false (0 min/max ops on dense random) vs
//          TrackMinMax=true (full min_l/max_l/min_r/max_r O(1) equal-run termination!)
//   2. Single-Buffer L1 Forward-Streaming Partitioner for n <= 4096 (i32) / 2048 (i64).
//   3. Zero-Index-Register 1-Cycle VPSHUFD / VSHUFI32X4 ZMM Sorting Networks
//      scaling up to 512 int32_t / 256 int64_t (saturating all 32 ZMM registers!).
//   4. 144-Sample (i32) / 72-Sample (i64) 9-ZMM Median-of-Medians Pivot.
//   5. Single-Pass Fused AVX-512 NaN-Check + IEEE-754 Float/Double Bijection.
// =============================================================================

#if defined(__AVX512F__) && !defined(SINGULARITY_PORTABLE_ONLY)

#include <limits>
#include "singularity/cpu_dispatch.hpp"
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
struct ZmmPart3Result {
    size_t n_lt;       // [0, n_lt) strictly < pivot
    size_t gt_start;   // [gt_start, n) strictly > pivot; [n_lt, gt_start) == pivot!
    T min_l;
    T max_l;
    T min_r;
    T max_r;
};

template <typename T>
struct ZmmPartResult {
    size_t split;
    T min_l;
    T max_l;
    T min_r;
    T max_r;
};

// =============================================================================
// 1. 512-Bit ZMM int32_t Zero-Copy Sorting Networks (16 -> 32 -> 64 -> 128 -> 256 -> 512)
//    Uses 1-cycle VPSHUFD & VSHUFI32X4 (ZERO index registers in hot merges!)
// =============================================================================
inline void cmp_exch_i32(__m512i& a, __m512i& b) noexcept {
    __m512i mn = _mm512_min_epi32(a, b);
    __m512i mx = _mm512_max_epi32(a, b);
    a = mn;
    b = mx;
}

inline __m512i ce_swap1_i32(__m512i v, __mmask16 hi_mask) noexcept {
    __m512i p = _mm512_shuffle_epi32(v, _MM_PERM_CDAB);
    return _mm512_mask_max_epi32(_mm512_min_epi32(v, p), hi_mask, v, p);
}

inline __m512i ce_swap2_i32(__m512i v, __mmask16 hi_mask) noexcept {
    __m512i p = _mm512_shuffle_epi32(v, _MM_PERM_BADC);
    return _mm512_mask_max_epi32(_mm512_min_epi32(v, p), hi_mask, v, p);
}

inline __m512i ce_swap4_i32(__m512i v, __mmask16 hi_mask) noexcept {
    __m512i p = _mm512_shuffle_i32x4(v, v, 0xB1);
    return _mm512_mask_max_epi32(_mm512_min_epi32(v, p), hi_mask, v, p);
}

inline __m512i ce_swap8_i32(__m512i v, __mmask16 hi_mask) noexcept {
    __m512i p = _mm512_shuffle_i32x4(v, v, 0x4E);
    return _mm512_mask_max_epi32(_mm512_min_epi32(v, p), hi_mask, v, p);
}

inline __m512i reverse16_i32(__m512i v) noexcept {
    const __m512i idx = _mm512_set_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    return _mm512_permutexvar_epi32(idx, v);
}

inline __m512i merge16_bitonic_i32(__m512i v) noexcept {
    v = ce_swap8_i32(v, 0xFF00);
    v = ce_swap4_i32(v, 0xF0F0);
    v = ce_swap2_i32(v, 0xCCCC);
    v = ce_swap1_i32(v, 0xAAAA);
    return v;
}

inline __m512i sort16_i32_reg(__m512i v) noexcept {
    v = ce_swap1_i32(v, 0x6666);
    v = ce_swap2_i32(v, 0x3C3C);
    v = ce_swap1_i32(v, 0x5A5A);
    v = ce_swap4_i32(v, 0x0FF0);
    v = ce_swap2_i32(v, 0x33CC);
    v = ce_swap1_i32(v, 0x55AA);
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

inline void merge256_from_bitonic_i32(__m512i v[16]) noexcept {
    for (int i = 0; i < 8; ++i) cmp_exch_i32(v[i], v[i + 8]);
    merge128_from_bitonic_i32(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    merge128_from_bitonic_i32(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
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

inline void sort_cols4_i32(__m512i v[4]) noexcept {
    cmp_exch_i32(v[0], v[1]); cmp_exch_i32(v[2], v[3]);
    cmp_exch_i32(v[0], v[2]); cmp_exch_i32(v[1], v[3]);
    cmp_exch_i32(v[1], v[2]);
}

inline void bitonic_merge_cols4_i32(__m512i v[4]) noexcept {
    cmp_exch_i32(v[0], v[2]); cmp_exch_i32(v[1], v[3]);
    cmp_exch_i32(v[0], v[1]); cmp_exch_i32(v[2], v[3]);
}

// Singularity-VQ v5.8: Full-Vertical 4x16 Column-First Sort64 (i32) — ZERO vpermd, ZERO sort16/merge32/merge64!
inline void sort64_i32_zmm_regs(__m512i v[4]) noexcept {
    sort_cols4_i32(v);
    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        v[i]     = _mm512_mask_mov_epi32(a, 0xAAAAu, b);
        v[3 - i] = _mm512_mask_mov_epi32(b, 0xAAAAu, a);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols4_i32(v);

    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_CDAB);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_CDAB);
        v[i]     = _mm512_mask_mov_epi32(a, 0xCCCCu, br);
        v[3 - i] = _mm512_mask_mov_epi32(b, 0xCCCCu, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_i32(v[r], 0xCCCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols4_i32(v);

    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_ABCD);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_ABCD);
        v[i]     = _mm512_mask_mov_epi32(a, 0xF0F0u, br);
        v[3 - i] = _mm512_mask_mov_epi32(b, 0xF0F0u, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap4_i32(v[r], 0xF0F0u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_i32(v[r], 0xCCCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols4_i32(v);

    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        __m512i a1 = _mm512_shuffle_epi32(a, _MM_PERM_ABCD);
        __m512i b1 = _mm512_shuffle_epi32(b, _MM_PERM_ABCD);
        __m512i ar = _mm512_shuffle_i32x4(a1, a1, 0xB1);
        __m512i br = _mm512_shuffle_i32x4(b1, b1, 0xB1);
        v[i]     = _mm512_mask_mov_epi32(a, 0xFF00u, br);
        v[3 - i] = _mm512_mask_mov_epi32(b, 0xFF00u, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap8_i32(v[r], 0xFF00u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap4_i32(v[r], 0xF0F0u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_i32(v[r], 0xCCCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols4_i32(v);

    // Exact 4x16 transpose (16 1-cycle shuffles -> v[0..3] globally sorted!)
    __m512i s0 = _mm512_unpacklo_epi32(v[0], v[1]), s1 = _mm512_unpackhi_epi32(v[0], v[1]);
    __m512i s2 = _mm512_unpacklo_epi32(v[2], v[3]), s3 = _mm512_unpackhi_epi32(v[2], v[3]);
    __m512i t0 = _mm512_unpacklo_epi64(s0, s2),     t1 = _mm512_unpackhi_epi64(s0, s2);
    __m512i t2 = _mm512_unpacklo_epi64(s1, s3),     t3 = _mm512_unpackhi_epi64(s1, s3);
    __m512i u0 = _mm512_shuffle_i32x4(t0, t1, 0x44), u1 = _mm512_shuffle_i32x4(t0, t1, 0xEE);
    __m512i u2 = _mm512_shuffle_i32x4(t2, t3, 0x44), u3 = _mm512_shuffle_i32x4(t2, t3, 0xEE);
    v[0] = _mm512_shuffle_i32x4(u0, u2, 0x88);
    v[1] = _mm512_shuffle_i32x4(u0, u2, 0xDD);
    v[2] = _mm512_shuffle_i32x4(u1, u3, 0x88);
    v[3] = _mm512_shuffle_i32x4(u1, u3, 0xDD);
}

inline void sort_cols8_i32(__m512i v[8]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_i32(v[i], v[j]); };
    ce(0,1); ce(2,3); ce(4,5); ce(6,7);
    ce(0,2); ce(1,3); ce(4,6); ce(5,7);
    ce(1,2); ce(5,6);
    ce(0,4); ce(3,7);
    ce(1,5); ce(2,6);
    ce(2,4); ce(3,5);
    ce(1,2); ce(3,4); ce(5,6);
}

inline void bitonic_merge_cols8_i32(__m512i v[8]) noexcept {
    for (int i = 0; i < 4; ++i) cmp_exch_i32(v[i], v[i + 4]);
    cmp_exch_i32(v[0], v[2]); cmp_exch_i32(v[1], v[3]);
    cmp_exch_i32(v[4], v[6]); cmp_exch_i32(v[5], v[7]);
    for (int i = 0; i < 8; i += 2) cmp_exch_i32(v[i], v[i + 1]);
}

inline void sort128_i32_zmm_regs(__m512i r[8]) noexcept {
    sort_cols8_i32(r);
    // Stage A (16->8 cols of 16): vertical bitonic merge (ZERO vpermd, ZERO merge16!)
    for (int i = 0; i < 4; ++i) {
        __m512i a = r[i], b = r[7 - i];
        r[i]     = _mm512_mask_mov_epi32(a, 0xAAAAu, b);
        r[7 - i] = _mm512_mask_mov_epi32(b, 0xAAAAu, a);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_i32(r[j], 0xAAAAu);
    bitonic_merge_cols8_i32(r);

    // Stage B (8->4 cols of 32): vertical bitonic merge (skips ALL 4x merge32!)
    for (int i = 0; i < 4; ++i) {
        __m512i a = r[i], b = r[7 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_CDAB);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_CDAB);
        r[i]     = _mm512_mask_mov_epi32(a, 0xCCCCu, br);
        r[7 - i] = _mm512_mask_mov_epi32(b, 0xCCCCu, ar);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap2_i32(r[j], 0xCCCCu);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_i32(r[j], 0xAAAAu);
    bitonic_merge_cols8_i32(r);

    // Stage C (4->2 cols of 64): 1-cycle vpshufd 0x1B (ZERO vpermd!)
    for (int i = 0; i < 4; ++i) {
        __m512i a = r[i], b = r[7 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_ABCD);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_ABCD);
        r[i]     = _mm512_mask_mov_epi32(a, 0xF0F0u, br);
        r[7 - i] = _mm512_mask_mov_epi32(b, 0xF0F0u, ar);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap4_i32(r[j], 0xF0F0u);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap2_i32(r[j], 0xCCCCu);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_i32(r[j], 0xAAAAu);
    bitonic_merge_cols8_i32(r);

    // Stage D (2->1 col of 128): ZERO vpermd, 100% globally sorted before transpose!
    for (int i = 0; i < 4; ++i) {
        __m512i a = r[i], b = r[7 - i];
        __m512i a1 = _mm512_shuffle_epi32(a, _MM_PERM_ABCD);
        __m512i b1 = _mm512_shuffle_epi32(b, _MM_PERM_ABCD);
        __m512i ar = _mm512_shuffle_i32x4(a1, a1, 0xB1);
        __m512i br = _mm512_shuffle_i32x4(b1, b1, 0xB1);
        r[i]     = _mm512_mask_mov_epi32(a, 0xFF00u, br);
        r[7 - i] = _mm512_mask_mov_epi32(b, 0xFF00u, ar);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap8_i32(r[j], 0xFF00u);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap4_i32(r[j], 0xF0F0u);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap2_i32(r[j], 0xCCCCu);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_i32(r[j], 0xAAAAu);
    bitonic_merge_cols8_i32(r);

    // Transpose 8x16 -> r[j] = [col[2j][0..7], col[2j+1][0..7]] (100% SORTED, ZERO horizontal merges!)
    __m512i s[8];
    for (int i = 0; i < 8; i += 2) {
        s[i + 0] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        s[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    __m512i t[8];
    for (int g = 0; g < 8; g += 4) {
        t[g + 0] = _mm512_unpacklo_epi64(s[g + 0], s[g + 2]);
        t[g + 1] = _mm512_unpackhi_epi64(s[g + 0], s[g + 2]);
        t[g + 2] = _mm512_unpacklo_epi64(s[g + 1], s[g + 3]);
        t[g + 3] = _mm512_unpackhi_epi64(s[g + 1], s[g + 3]);
    }
    __m512i a0 = _mm512_shuffle_i32x4(t[0], t[4], 0x44), b0 = _mm512_shuffle_i32x4(t[1], t[5], 0x44);
    __m512i a1 = _mm512_shuffle_i32x4(t[0], t[4], 0xEE), b1 = _mm512_shuffle_i32x4(t[1], t[5], 0xEE);
    __m512i c0 = _mm512_shuffle_i32x4(t[2], t[6], 0x44), d0 = _mm512_shuffle_i32x4(t[3], t[7], 0x44);
    __m512i c1 = _mm512_shuffle_i32x4(t[2], t[6], 0xEE), d1 = _mm512_shuffle_i32x4(t[3], t[7], 0xEE);
    r[0] = _mm512_shuffle_i32x4(a0, b0, 0x88); r[2] = _mm512_shuffle_i32x4(a0, b0, 0xDD);
    r[4] = _mm512_shuffle_i32x4(a1, b1, 0x88); r[6] = _mm512_shuffle_i32x4(a1, b1, 0xDD);
    r[1] = _mm512_shuffle_i32x4(c0, d0, 0x88); r[3] = _mm512_shuffle_i32x4(c0, d0, 0xDD);
    r[5] = _mm512_shuffle_i32x4(c1, d1, 0x88); r[7] = _mm512_shuffle_i32x4(c1, d1, 0xDD);
}

inline void bitonic_merge_cols16_i32(__m512i v[16]) noexcept {
    for (int i = 0; i < 8; ++i) cmp_exch_i32(v[i], v[i + 8]);
    for (int g = 0; g < 16; g += 8) for (int i = 0; i < 4; ++i) cmp_exch_i32(v[g + i], v[g + i + 4]);
    for (int g = 0; g < 16; g += 4) for (int i = 0; i < 2; ++i) cmp_exch_i32(v[g + i], v[g + i + 2]);
    for (int i = 0; i < 16; i += 2) cmp_exch_i32(v[i], v[i + 1]);
}

inline void sort256_i32_zmm_regs(__m512i v[16]) noexcept {
    sort_cols16_i32(v);
    // Stage A (16->8 cols of 32): vertical bitonic merge (16 shufs vs 72 in horizontal!)
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        v[i]      = _mm512_mask_mov_epi32(a, 0xAAAAu, b);
        v[15 - i] = _mm512_mask_mov_epi32(b, 0xAAAAu, a);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols16_i32(v);

    // Stage B (8->4 cols of 64): vertical bitonic merge (0 vpermd!)
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_CDAB);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_CDAB);
        v[i]      = _mm512_mask_mov_epi32(a, 0xCCCCu, br);
        v[15 - i] = _mm512_mask_mov_epi32(b, 0xCCCCu, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_i32(v[r], 0xCCCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols16_i32(v);

    // Stage C (4->2 cols of 128): 1-cycle vpshufd 0x1B (ZERO vpermd!)
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_ABCD);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_ABCD);
        v[i]      = _mm512_mask_mov_epi32(a, 0xF0F0u, br);
        v[15 - i] = _mm512_mask_mov_epi32(b, 0xF0F0u, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap4_i32(v[r], 0xF0F0u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_i32(v[r], 0xCCCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols16_i32(v);

    // Stage D (2->1 col of 256): ZERO vpermd, ZERO horizontal merges!
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        __m512i a1 = _mm512_shuffle_epi32(a, _MM_PERM_ABCD);
        __m512i b1 = _mm512_shuffle_epi32(b, _MM_PERM_ABCD);
        __m512i ar = _mm512_shuffle_i32x4(a1, a1, 0xB1);
        __m512i br = _mm512_shuffle_i32x4(b1, b1, 0xB1);
        v[i]      = _mm512_mask_mov_epi32(a, 0xFF00u, br);
        v[15 - i] = _mm512_mask_mov_epi32(b, 0xFF00u, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap8_i32(v[r], 0xFF00u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap4_i32(v[r], 0xF0F0u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_i32(v[r], 0xCCCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i32(v[r], 0xAAAAu);
    bitonic_merge_cols16_i32(v);

    transpose16x16_i32(v);
}

inline __mmask16 mask16_for(size_t n, size_t offset) noexcept {
    if (offset >= n) return 0;
    const size_t rem = n - offset;
    return (rem >= 16) ? static_cast<__mmask16>(0xFFFFu)
                       : static_cast<__mmask16>((1u << rem) - 1u);
}

// Zero-Copy Direct-Masked ZMM Sort for ANY n <= 512 int32_t (ZERO stack buf[], ZERO memcpy!)
// Singularity-VQ v5.0: Exact Non-Square 3-Block Networks (48, 96, 192) cut padding tax by ~35%!
inline void sort_small_512_i32_zmm(int32_t* p, size_t n) noexcept {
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
    if (n <= 48) {
        // Exact 3-vector (48-elem) network: 3x sort16 + 3x merge32 (saves 1 sort16 + merge64!)
        const __mmask16 m2 = mask16_for(n, 32);
        __m512i v0 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)));
        __m512i v1 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 16)));
        __m512i v2 = sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m2, p + 32));
        merge32_sorted_i32(v0, v1);
        merge32_sorted_i32(v1, v2);
        merge32_sorted_i32(v0, v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0),  v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 16), v1);
        _mm512_mask_storeu_epi32(p + 32, m2, v2);
        return;
    }
    if (n <= 64) {
        const __mmask16 m3 = mask16_for(n, 48);
        __m512i v[4] = {
            _mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(p + 16)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(p + 32)),
            _mm512_mask_loadu_epi32(v_max, m3, p + 48)
        };
        sort64_i32_zmm_regs(v);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0),  v[0]);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 16), v[1]);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 32), v[2]);
        _mm512_mask_storeu_epi32(p + 48, m3, v[3]);
        return;
    }
    if (n <= 96) {
        // Exact 6-vector (96-elem) 3x32 network: skips 8-vector transpose + 128-merge!
        const __mmask16 m4 = mask16_for(n, 64);
        const __mmask16 m5 = mask16_for(n, 80);
        __m512i v0 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)));
        __m512i v1 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 16)));
        __m512i v2 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 32)));
        __m512i v3 = sort16_i32_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 48)));
        __m512i v4 = sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m4, p + 64));
        __m512i v5 = m5 ? sort16_i32_reg(_mm512_mask_loadu_epi32(v_max, m5, p + 80)) : v_max;
        merge32_sorted_i32(v0, v1);
        merge32_sorted_i32(v2, v3);
        merge32_sorted_i32(v4, v5);
        merge64_sorted_i32(v0, v1, v2, v3);
        merge64_sorted_i32(v2, v3, v4, v5);
        merge64_sorted_i32(v0, v1, v2, v3);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0),  v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 16), v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 32), v2);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 48), v3);
        _mm512_mask_storeu_epi32(p + 64, m4, v4);
        if (m5) _mm512_mask_storeu_epi32(p + 80, m5, v5);
        return;
    }
    if (n <= 128) {
        __m512i v[8];
        __mmask16 ms[8];
        for (int i = 0; i < 6; ++i) {
            ms[i] = 0xFFFFu;
            v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
        }
        for (int i = 6; i < 8; ++i) {
            ms[i] = mask16_for(n, static_cast<size_t>(i) * 16);
            v[i] = ms[i] ? _mm512_mask_loadu_epi32(v_max, ms[i], p + i * 16) : v_max;
        }
        sort128_i32_zmm_regs(v);
        for (int i = 0; i < 6; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), v[i]);
        for (int i = 6; i < 8; ++i) if (ms[i]) _mm512_mask_storeu_epi32(p + i * 16, ms[i], v[i]);
        return;
    }
    if (n <= 192) {
        // Exact 12-vector (192-elem) 3x64 network: avoids 16x16 Green's 60-CE column sort + 64-shuffle transpose!
        __m512i a[8];
        for (int i = 0; i < 8; ++i) a[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
        sort128_i32_zmm_regs(a); // [a0..a3] <= [a4..a7] sorted!
        const __mmask16 m8  = mask16_for(n, 128);
        const __mmask16 m9  = mask16_for(n, 144);
        const __mmask16 m10 = mask16_for(n, 160);
        const __mmask16 m11 = mask16_for(n, 176);
        __m512i b[4] = {
            _mm512_mask_loadu_epi32(v_max, m8, p + 128),
            m9  ? _mm512_mask_loadu_epi32(v_max, m9,  p + 144) : v_max,
            m10 ? _mm512_mask_loadu_epi32(v_max, m10, p + 160) : v_max,
            m11 ? _mm512_mask_loadu_epi32(v_max, m11, p + 176) : v_max
        };
        sort64_i32_zmm_regs(b);
        merge128_sorted_i32(a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3]);
        merge128_sorted_i32(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
        for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), a[i]);
        _mm512_mask_storeu_epi32(p + 128, m8, b[0]);
        if (m9)  _mm512_mask_storeu_epi32(p + 144, m9,  b[1]);
        if (m10) _mm512_mask_storeu_epi32(p + 160, m10, b[2]);
        if (m11) _mm512_mask_storeu_epi32(p + 176, m11, b[3]);
        return;
    }
    if (n <= 256) {
        __m512i v[16];
        __mmask16 ms[16];
        for (int i = 0; i < 12; ++i) {
            ms[i] = 0xFFFFu;
            v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
        }
        for (int i = 12; i < 16; ++i) {
            ms[i] = mask16_for(n, static_cast<size_t>(i) * 16);
            v[i] = ms[i] ? _mm512_mask_loadu_epi32(v_max, ms[i], p + i * 16) : v_max;
        }
        sort256_i32_zmm_regs(v);
        for (int i = 0; i < 12; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), v[i]);
        for (int i = 12; i < 16; ++i) if (ms[i]) _mm512_mask_storeu_epi32(p + i * 16, ms[i], v[i]);
        return;
    }
    // 257..512: Two 16x16 Green's Column-Sorts + 512-element Bitonic Merge (uses all 32 ZMMs!)
    {
        __m512i a[16];
        for (int i = 0; i < 16; ++i) a[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
        sort256_i32_zmm_regs(a);
        for (int i = 0; i < 16; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), a[i]);
    }
    __m512i b[16];
    __mmask16 mb[16];
    for (int i = 0; i < 16; ++i) {
        mb[i] = mask16_for(n, static_cast<size_t>(i + 16) * 16);
        b[i] = mb[i] ? _mm512_mask_loadu_epi32(v_max, mb[i], p + (i + 16) * 16) : v_max;
    }
    sort256_i32_zmm_regs(b);

    __m512i lo[16], hi[16];
    for (int i = 0; i < 16; ++i) {
        __m512i ai = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 16));
        __m512i rb = reverse16_i32(b[15 - i]);
        lo[i]      = _mm512_min_epi32(ai, rb);
        hi[15 - i] = _mm512_max_epi32(ai, rb);
    }
    merge256_from_bitonic_i32(lo);
    for (int i = 0; i < 16; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 16), lo[i]);

    merge256_from_bitonic_i32(hi);
    for (int i = 0; i < 16; ++i) if (mb[i]) _mm512_mask_storeu_epi32(p + (i + 16) * 16, mb[i], hi[i]);
}

// =============================================================================
// 2. 512-Bit ZMM int64_t Zero-Copy Sorting Networks (8 -> 16 -> 32 -> 64 -> 128 -> 256)
//    Uses 1-cycle VPSHUFD + VPERMQ imm8 + VSHUFI64X2 (ZERO index registers!)
// =============================================================================
inline void cmp_exch_i64(__m512i& a, __m512i& b) noexcept {
    __m512i mn = _mm512_min_epi64(a, b);
    __m512i mx = _mm512_max_epi64(a, b);
    a = mn;
    b = mx;
}

inline __m512i ce_swap1_i64(__m512i v, __mmask8 hi_mask) noexcept {
    __m512i p = _mm512_shuffle_epi32(v, _MM_PERM_BADC);
    return _mm512_mask_max_epi64(_mm512_min_epi64(v, p), hi_mask, v, p);
}

inline __m512i ce_swap2_i64(__m512i v, __mmask8 hi_mask) noexcept {
    __m512i p = _mm512_permutex_epi64(v, 0x4E);
    return _mm512_mask_max_epi64(_mm512_min_epi64(v, p), hi_mask, v, p);
}

inline __m512i ce_swap4_i64(__m512i v, __mmask8 hi_mask) noexcept {
    __m512i p = _mm512_shuffle_i64x2(v, v, 0x4E);
    return _mm512_mask_max_epi64(_mm512_min_epi64(v, p), hi_mask, v, p);
}

inline __m512i reverse8_i64(__m512i v) noexcept {
    const __m512i idx = _mm512_set_epi64(0,1,2,3,4,5,6,7);
    return _mm512_permutexvar_epi64(idx, v);
}

inline __m512i merge8_bitonic_i64(__m512i v) noexcept {
    v = ce_swap4_i64(v, 0xF0);
    v = ce_swap2_i64(v, 0xCC);
    v = ce_swap1_i64(v, 0xAA);
    return v;
}

inline __m512i sort8_i64_reg(__m512i v) noexcept {
    v = ce_swap1_i64(v, 0x66);
    v = ce_swap2_i64(v, 0x3C);
    v = ce_swap1_i64(v, 0x5A);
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

inline void merge128_from_bitonic_i64(__m512i v[16]) noexcept {
    for (int i = 0; i < 8; ++i) cmp_exch_i64(v[i], v[i + 8]);
    merge64_from_bitonic_i64(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    merge64_from_bitonic_i64(v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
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

inline void sort_cols4_i64(__m512i v[4]) noexcept {
    cmp_exch_i64(v[0], v[1]); cmp_exch_i64(v[2], v[3]);
    cmp_exch_i64(v[0], v[2]); cmp_exch_i64(v[1], v[3]);
    cmp_exch_i64(v[1], v[2]);
}

inline void bitonic_merge_cols4_i64(__m512i v[4]) noexcept {
    cmp_exch_i64(v[0], v[2]); cmp_exch_i64(v[1], v[3]);
    cmp_exch_i64(v[0], v[1]); cmp_exch_i64(v[2], v[3]);
}

// Singularity-VQ v5.8: Full-Vertical 4x8 Column-First Sort32 (i64) — ZERO vpermq, ZERO sort8/merge16/merge32!
inline void sort32_i64_zmm_regs(__m512i v[4]) noexcept {
    sort_cols4_i64(v);
    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        v[i]     = _mm512_mask_mov_epi64(a, 0xAAu, b);
        v[3 - i] = _mm512_mask_mov_epi64(b, 0xAAu, a);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols4_i64(v);

    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_BADC);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_BADC);
        v[i]     = _mm512_mask_mov_epi64(a, 0xCCu, br);
        v[3 - i] = _mm512_mask_mov_epi64(b, 0xCCu, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_i64(v[r], 0xCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols4_i64(v);

    for (int i = 0; i < 2; ++i) {
        __m512i a = v[i], b = v[3 - i];
        __m512i ar = _mm512_permutex_epi64(a, 0x1B);
        __m512i br = _mm512_permutex_epi64(b, 0x1B);
        v[i]     = _mm512_mask_mov_epi64(a, 0xF0u, br);
        v[3 - i] = _mm512_mask_mov_epi64(b, 0xF0u, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap4_i64(v[r], 0xF0u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_i64(v[r], 0xCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols4_i64(v);

    // Exact 4x8 transpose (12 1-cycle shuffles -> v[0..3] globally sorted!)
    __m512i s0 = _mm512_unpacklo_epi64(v[0], v[1]), s1 = _mm512_unpackhi_epi64(v[0], v[1]);
    __m512i s2 = _mm512_unpacklo_epi64(v[2], v[3]), s3 = _mm512_unpackhi_epi64(v[2], v[3]);
    __m512i t0 = _mm512_shuffle_i64x2(s0, s2, 0x44), t1 = _mm512_shuffle_i64x2(s1, s3, 0x44);
    __m512i t2 = _mm512_shuffle_i64x2(s0, s2, 0xEE), t3 = _mm512_shuffle_i64x2(s1, s3, 0xEE);
    v[0] = _mm512_shuffle_i64x2(t0, t1, 0x88);
    v[1] = _mm512_shuffle_i64x2(t0, t1, 0xDD);
    v[2] = _mm512_shuffle_i64x2(t2, t3, 0x88);
    v[3] = _mm512_shuffle_i64x2(t2, t3, 0xDD);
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

inline void bitonic_merge_cols8_i64(__m512i v[8]) noexcept {
    for (int i = 0; i < 4; ++i) cmp_exch_i64(v[i], v[i + 4]);
    cmp_exch_i64(v[0], v[2]); cmp_exch_i64(v[1], v[3]);
    cmp_exch_i64(v[4], v[6]); cmp_exch_i64(v[5], v[7]);
    for (int i = 0; i < 8; i += 2) cmp_exch_i64(v[i], v[i + 1]);
}

inline void sort64_i64_zmm_regs(__m512i v[8]) noexcept {
    sort_cols8_i64(v);
    // Stage A (8->4 cols of 16): vertical bitonic merge (8 shufs vs 28!)
    for (int i = 0; i < 4; ++i) {
        __m512i a = v[i], b = v[7 - i];
        v[i]     = _mm512_mask_mov_epi64(a, 0xAAu, b);
        v[7 - i] = _mm512_mask_mov_epi64(b, 0xAAu, a);
    }
    for (int r = 0; r < 8; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols8_i64(v);

    // Stage B (4->2 cols of 32): vertical bitonic merge (0 vpermq!)
    for (int i = 0; i < 4; ++i) {
        __m512i a = v[i], b = v[7 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_BADC);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_BADC);
        v[i]     = _mm512_mask_mov_epi64(a, 0xCCu, br);
        v[7 - i] = _mm512_mask_mov_epi64(b, 0xCCu, ar);
    }
    for (int r = 0; r < 8; ++r) v[r] = ce_swap2_i64(v[r], 0xCCu);
    for (int r = 0; r < 8; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols8_i64(v);

    // Stage C (2->1 col of 64): 1-cycle imm8 vpermq (ZERO index table, ZERO horizontal merge64!)
    for (int i = 0; i < 4; ++i) {
        __m512i a = v[i], b = v[7 - i];
        __m512i ar = _mm512_permutex_epi64(a, 0x1B);
        __m512i br = _mm512_permutex_epi64(b, 0x1B);
        v[i]     = _mm512_mask_mov_epi64(a, 0xF0u, br);
        v[7 - i] = _mm512_mask_mov_epi64(b, 0xF0u, ar);
    }
    for (int r = 0; r < 8; ++r) v[r] = ce_swap4_i64(v[r], 0xF0u);
    for (int r = 0; r < 8; ++r) v[r] = ce_swap2_i64(v[r], 0xCCu);
    for (int r = 0; r < 8; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols8_i64(v);

    transpose8x8_i64(v);
}

inline void sort_cols16_i64(__m512i v[16]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_i64(v[i], v[j]); };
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

inline void bitonic_merge_cols16_i64(__m512i v[16]) noexcept {
    for (int i = 0; i < 8; ++i) cmp_exch_i64(v[i], v[i + 8]);
    for (int i = 0; i < 4; ++i) { cmp_exch_i64(v[i], v[i + 4]); cmp_exch_i64(v[i + 8], v[i + 12]); }
    for (int g = 0; g < 16; g += 4) { cmp_exch_i64(v[g], v[g + 2]); cmp_exch_i64(v[g + 1], v[g + 3]); }
    for (int i = 0; i < 16; i += 2) cmp_exch_i64(v[i], v[i + 1]);
}

// Singularity-VQ v5.6: Full-Vertical 16x8 Column-First Sort128 (i64)
// ZERO vpermq index tables, ZERO horizontal merge16/32/64/128!
inline void sort128_i64_zmm_regs(__m512i v[16]) noexcept {
    sort_cols16_i64(v);
    // Stage A (8->4 cols of 32)
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        v[i]      = _mm512_mask_mov_epi64(a, 0xAAu, b);
        v[15 - i] = _mm512_mask_mov_epi64(b, 0xAAu, a);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols16_i64(v);

    // Stage B (4->2 cols of 64)
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        __m512i ar = _mm512_shuffle_epi32(a, _MM_PERM_BADC);
        __m512i br = _mm512_shuffle_epi32(b, _MM_PERM_BADC);
        v[i]      = _mm512_mask_mov_epi64(a, 0xCCu, br);
        v[15 - i] = _mm512_mask_mov_epi64(b, 0xCCu, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_i64(v[r], 0xCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols16_i64(v);

    // Stage C (2->1 col of 128): 1-cycle imm8 vpermq (ZERO index table!), 100% sorted before transpose!
    for (int i = 0; i < 8; ++i) {
        __m512i a = v[i], b = v[15 - i];
        __m512i ar = _mm512_permutex_epi64(a, 0x1B);
        __m512i br = _mm512_permutex_epi64(b, 0x1B);
        v[i]      = _mm512_mask_mov_epi64(a, 0xF0u, br);
        v[15 - i] = _mm512_mask_mov_epi64(b, 0xF0u, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap4_i64(v[r], 0xF0u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_i64(v[r], 0xCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_i64(v[r], 0xAAu);
    bitonic_merge_cols16_i64(v);

    transpose8x8_i64(v);
    transpose8x8_i64(v + 8);
    __m512i out[16];
    for (int c = 0; c < 8; ++c) {
        out[2 * c + 0] = v[c];
        out[2 * c + 1] = v[8 + c];
    }
    for (int i = 0; i < 16; ++i) v[i] = out[i];
}

inline __mmask8 mask8_for(size_t n, size_t offset) noexcept {
    if (offset >= n) return 0;
    const size_t rem = n - offset;
    return (rem >= 8) ? static_cast<__mmask8>(0xFFu)
                      : static_cast<__mmask8>((1u << rem) - 1u);
}

// Zero-Copy Direct-Masked ZMM Sort for ANY n <= 256 int64_t (ZERO memcpy!)
// Singularity-VQ v5.0: Exact Non-Square 3-Block Networks (24, 48, 96)!
inline void sort_small_256_i64_zmm(int64_t* p, size_t n) noexcept {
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
    if (n <= 24) {
        const __mmask8 m2 = mask8_for(n, 16);
        __m512i v0 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)));
        __m512i v1 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 8)));
        __m512i v2 = sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m2, p + 16));
        merge16_sorted_i64(v0, v1);
        merge16_sorted_i64(v1, v2);
        merge16_sorted_i64(v0, v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0), v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 8), v1);
        _mm512_mask_storeu_epi64(p + 16, m2, v2);
        return;
    }
    if (n <= 32) {
        const __mmask8 m3 = mask8_for(n, 24);
        __m512i v[4] = {
            _mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(p + 8)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(p + 16)),
            _mm512_mask_loadu_epi64(v_max, m3, p + 24)
        };
        sort32_i64_zmm_regs(v);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0),  v[0]);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 8),  v[1]);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 16), v[2]);
        _mm512_mask_storeu_epi64(p + 24, m3, v[3]);
        return;
    }
    if (n <= 48) {
        const __mmask8 m4 = mask8_for(n, 32);
        const __mmask8 m5 = mask8_for(n, 40);
        __m512i v0 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 0)));
        __m512i v1 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 8)));
        __m512i v2 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 16)));
        __m512i v3 = sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(p + 24)));
        __m512i v4 = sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m4, p + 32));
        __m512i v5 = m5 ? sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m5, p + 40)) : v_max;
        merge16_sorted_i64(v0, v1); merge16_sorted_i64(v2, v3); merge16_sorted_i64(v4, v5);
        merge32_sorted_i64(v0, v1, v2, v3);
        merge32_sorted_i64(v2, v3, v4, v5);
        merge32_sorted_i64(v0, v1, v2, v3);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 0),  v0);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 8),  v1);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 16), v2);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + 24), v3);
        _mm512_mask_storeu_epi64(p + 32, m4, v4);
        if (m5) _mm512_mask_storeu_epi64(p + 40, m5, v5);
        return;
    }
    if (n <= 64) {
        __m512i v[8];
        __mmask8 ms[8];
        for (int i = 0; i < 6; ++i) {
            ms[i] = 0xFFu;
            v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
        }
        for (int i = 6; i < 8; ++i) {
            ms[i] = mask8_for(n, static_cast<size_t>(i) * 8);
            v[i] = ms[i] ? _mm512_mask_loadu_epi64(v_max, ms[i], p + i * 8) : v_max;
        }
        sort64_i64_zmm_regs(v);
        for (int i = 0; i < 6; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), v[i]);
        for (int i = 6; i < 8; ++i) if (ms[i]) _mm512_mask_storeu_epi64(p + i * 8, ms[i], v[i]);
        return;
    }
    if (n <= 96) {
        // Exact 12-vector (96-elem) 3x32 network: avoids full 128-elem 2x64 + 128-merge!
        __m512i a[8];
        for (int i = 0; i < 8; ++i) a[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
        sort64_i64_zmm_regs(a); // [a0..a3] <= [a4..a7]
        const __mmask8 m8  = mask8_for(n, 64);
        const __mmask8 m9  = mask8_for(n, 72);
        const __mmask8 m10 = mask8_for(n, 80);
        const __mmask8 m11 = mask8_for(n, 88);
        __m512i b[4] = {
            _mm512_mask_loadu_epi64(v_max, m8, p + 64),
            m9  ? _mm512_mask_loadu_epi64(v_max, m9,  p + 72) : v_max,
            m10 ? _mm512_mask_loadu_epi64(v_max, m10, p + 80) : v_max,
            m11 ? _mm512_mask_loadu_epi64(v_max, m11, p + 88) : v_max
        };
        sort32_i64_zmm_regs(b);
        merge64_sorted_i64(a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3]);
        merge64_sorted_i64(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
        for (int i = 0; i < 8; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), a[i]);
        _mm512_mask_storeu_epi64(p + 64, m8, b[0]);
        if (m9)  _mm512_mask_storeu_epi64(p + 72, m9,  b[1]);
        if (m10) _mm512_mask_storeu_epi64(p + 80, m10, b[2]);
        if (m11) _mm512_mask_storeu_epi64(p + 88, m11, b[3]);
        return;
    }
    if (n <= 128) {
        __m512i v[16];
        __mmask8 ms[16];
        for (int i = 0; i < 12; ++i) {
            ms[i] = 0xFFu;
            v[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
        }
        for (int i = 12; i < 16; ++i) {
            ms[i] = mask8_for(n, static_cast<size_t>(i) * 8);
            v[i] = ms[i] ? _mm512_mask_loadu_epi64(v_max, ms[i], p + i * 8) : v_max;
        }
        sort128_i64_zmm_regs(v);
        for (int i = 0; i < 12; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), v[i]);
        for (int i = 12; i < 16; ++i) if (ms[i]) _mm512_mask_storeu_epi64(p + i * 8, ms[i], v[i]);
        return;
    }
    // 129..256: Two 128-element ZMM sorts + 256-element Bitonic Merge!
    {
        __m512i a[16];
        for (int i = 0; i < 16; ++i) a[i] = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
        sort128_i64_zmm_regs(a);
        for (int i = 0; i < 16; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), a[i]);
    }
    __m512i b[16];
    __mmask8 mb[16];
    for (int i = 0; i < 16; ++i) {
        mb[i] = mask8_for(n, static_cast<size_t>(i + 16) * 8);
        b[i] = mb[i] ? _mm512_mask_loadu_epi64(v_max, mb[i], p + (i + 16) * 8) : v_max;
    }
    sort128_i64_zmm_regs(b);

    __m512i lo[16], hi[16];
    for (int i = 0; i < 16; ++i) {
        __m512i ai = _mm512_loadu_si512(reinterpret_cast<const void*>(p + i * 8));
        __m512i rb = reverse8_i64(b[15 - i]);
        lo[i]      = _mm512_min_epi64(ai, rb);
        hi[15 - i] = _mm512_max_epi64(ai, rb);
    }
    merge128_from_bitonic_i64(lo);
    for (int i = 0; i < 16; ++i) _mm512_storeu_si512(reinterpret_cast<void*>(p + i * 8), lo[i]);

    merge128_from_bitonic_i64(hi);
    for (int i = 0; i < 16; ++i) if (mb[i]) _mm512_mask_storeu_epi64(p + (i + 16) * 8, mb[i], hi[i]);
}

// =============================================================================
// 3A. Single-Buffer L1/L2 Forward-Streaming In-Place ZMM Partitioners (v4.5)
//     For n <= 8192 (i32, 32 KB) / n <= 4096 (i64, 32 KB):
//     4-vector parallel popcnt prefix sums -> w_lo/w_hi update ONCE per 64 ints!
// =============================================================================
template <bool StrictLess = true, bool TrackMinMax = false>
inline ZmmPartResult<int32_t> partition_i32_zmm_l1(int32_t* __restrict data, size_t n, int32_t pivot,
                                                   int32_t* __restrict hi_buf) noexcept {
    const __m512i v_piv = _mm512_set1_epi32(pivot);
    __m512i v_min_l = _mm512_set1_epi32(INT32_MAX), v_max_l = _mm512_set1_epi32(INT32_MIN);
    __m512i v_min_r = _mm512_set1_epi32(INT32_MAX), v_max_r = _mm512_set1_epi32(INT32_MIN);

    int32_t* w_lo = data;
    int32_t* w_hi = hi_buf;
    size_t i = 0;

    for (; i + 64 <= n; i += 64) {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 16));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 32));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 48));

        const __mmask16 m0 = StrictLess ? _mm512_cmplt_epi32_mask(v0, v_piv) : _mm512_cmple_epi32_mask(v0, v_piv);
        const __mmask16 m1 = StrictLess ? _mm512_cmplt_epi32_mask(v1, v_piv) : _mm512_cmple_epi32_mask(v1, v_piv);
        const __mmask16 m2 = StrictLess ? _mm512_cmplt_epi32_mask(v2, v_piv) : _mm512_cmple_epi32_mask(v2, v_piv);
        const __mmask16 m3 = StrictLess ? _mm512_cmplt_epi32_mask(v3, v_piv) : _mm512_cmple_epi32_mask(v3, v_piv);
        const __mmask16 nm0 = static_cast<__mmask16>(~m0);
        const __mmask16 nm1 = static_cast<__mmask16>(~m1);
        const __mmask16 nm2 = static_cast<__mmask16>(~m2);
        const __mmask16 nm3 = static_cast<__mmask16>(~m3);

        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_epi32(v_min_l, m0,  v_min_l, v0);
            v_max_l = _mm512_mask_max_epi32(v_max_l, m0,  v_max_l, v0);
            v_min_r = _mm512_mask_min_epi32(v_min_r, nm0, v_min_r, v0);
            v_max_r = _mm512_mask_max_epi32(v_max_r, nm0, v_max_r, v0);
            v_min_l = _mm512_mask_min_epi32(v_min_l, m1,  v_min_l, v1);
            v_max_l = _mm512_mask_max_epi32(v_max_l, m1,  v_max_l, v1);
            v_min_r = _mm512_mask_min_epi32(v_min_r, nm1, v_min_r, v1);
            v_max_r = _mm512_mask_max_epi32(v_max_r, nm1, v_max_r, v1);
            v_min_l = _mm512_mask_min_epi32(v_min_l, m2,  v_min_l, v2);
            v_max_l = _mm512_mask_max_epi32(v_max_l, m2,  v_max_l, v2);
            v_min_r = _mm512_mask_min_epi32(v_min_r, nm2, v_min_r, v2);
            v_max_r = _mm512_mask_max_epi32(v_max_r, nm2, v_max_r, v2);
            v_min_l = _mm512_mask_min_epi32(v_min_l, m3,  v_min_l, v3);
            v_max_l = _mm512_mask_max_epi32(v_max_l, m3,  v_max_l, v3);
            v_min_r = _mm512_mask_min_epi32(v_min_r, nm3, v_min_r, v3);
            v_max_r = _mm512_mask_max_epi32(v_max_r, nm3, v_max_r, v3);
        }

        const __m512i lo0 = _mm512_maskz_compress_epi32(m0, v0);
        const __m512i hi0 = _mm512_maskz_compress_epi32(nm0, v0);
        const __m512i lo1 = _mm512_maskz_compress_epi32(m1, v1);
        const __m512i hi1 = _mm512_maskz_compress_epi32(nm1, v1);
        const __m512i lo2 = _mm512_maskz_compress_epi32(m2, v2);
        const __m512i hi2 = _mm512_maskz_compress_epi32(nm2, v2);
        const __m512i lo3 = _mm512_maskz_compress_epi32(m3, v3);
        const __m512i hi3 = _mm512_maskz_compress_epi32(nm3, v3);

        const int k0 = static_cast<int>(popcnt32(static_cast<uint32_t>(m0)));
        const int k1 = static_cast<int>(popcnt32(static_cast<uint32_t>(m1)));
        const int k2 = static_cast<int>(popcnt32(static_cast<uint32_t>(m2)));
        const int k3 = static_cast<int>(popcnt32(static_cast<uint32_t>(m3)));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;

        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), lo0);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo + k0), lo1);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo + k01), lo2);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo + k012), lo3);
        w_lo += k_tot;

        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi), hi0);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi + (16 - k0)), hi1);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi + (32 - k01)), hi2);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi + (48 - k012)), hi3);
        w_hi += (64 - k_tot);
    }
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __mmask16 m  = StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv) : _mm512_cmple_epi32_mask(v, v_piv);
        const __mmask16 nm = static_cast<__mmask16>(~m);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_epi32(v_min_l, m,  v_min_l, v);
            v_max_l = _mm512_mask_max_epi32(v_max_l, m,  v_max_l, v);
            v_min_r = _mm512_mask_min_epi32(v_min_r, nm, v_min_r, v);
            v_max_r = _mm512_mask_max_epi32(v_max_r, nm, v_max_r, v);
        }
        const int k = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), _mm512_maskz_compress_epi32(m, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi), _mm512_maskz_compress_epi32(nm, v));
        w_lo += k; w_hi += (16 - k);
    }

    if (i < n) {
        const size_t rem = n - i;
        const __mmask16 valid = static_cast<__mmask16>((1u << rem) - 1u);
        __m512i v = _mm512_maskz_loadu_epi32(valid, data + i);
        const __mmask16 m  = static_cast<__mmask16>((StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv)
                                                                : _mm512_cmple_epi32_mask(v, v_piv)) & valid);
        const __mmask16 nm = static_cast<__mmask16>(valid & ~m);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_epi32(v_min_l, m,  v_min_l, v);
            v_max_l = _mm512_mask_max_epi32(v_max_l, m,  v_max_l, v);
            v_min_r = _mm512_mask_min_epi32(v_min_r, nm, v_min_r, v);
            v_max_r = _mm512_mask_max_epi32(v_max_r, nm, v_max_r, v);
        }
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = static_cast<int>(rem) - k;
        _mm512_mask_storeu_epi32(w_lo, static_cast<__mmask16>((1u << k) - 1u),  _mm512_maskz_compress_epi32(m, v));
        _mm512_mask_storeu_epi32(w_hi, static_cast<__mmask16>((1u << rk) - 1u), _mm512_maskz_compress_epi32(nm, v));
        w_lo += k;
        w_hi += rk;
    }

    int32_t mn_l = TrackMinMax ? _mm512_reduce_min_epi32(v_min_l) : 0;
    int32_t mx_l = TrackMinMax ? _mm512_reduce_max_epi32(v_max_l) : 1;
    int32_t mn_r = TrackMinMax ? _mm512_reduce_min_epi32(v_min_r) : 0;
    int32_t mx_r = TrackMinMax ? _mm512_reduce_max_epi32(v_max_r) : 1;

    const size_t n_lo = static_cast<size_t>(w_lo - data);
    const size_t n_hi = n - n_lo;
    if (n_hi > 0) std::memcpy(data + n_lo, hi_buf, n_hi * sizeof(int32_t));
    return {n_lo, mn_l, mx_l, mn_r, mx_r};
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline ZmmPartResult<int64_t> partition_i64_zmm_l1(int64_t* __restrict data, size_t n, int64_t pivot,
                                                   int64_t* __restrict hi_buf) noexcept {
    const __m512i v_piv = _mm512_set1_epi64(pivot);
    __m512i v_min_l = _mm512_set1_epi64(INT64_MAX), v_max_l = _mm512_set1_epi64(INT64_MIN);
    __m512i v_min_r = _mm512_set1_epi64(INT64_MAX), v_max_r = _mm512_set1_epi64(INT64_MIN);

    int64_t* w_lo = data;
    int64_t* w_hi = hi_buf;
    size_t i = 0;

    for (; i + 32 <= n; i += 32) {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 0));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 8));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 16));
        __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i + 24));

        const __mmask8 m0 = StrictLess ? _mm512_cmplt_epi64_mask(v0, v_piv) : _mm512_cmple_epi64_mask(v0, v_piv);
        const __mmask8 m1 = StrictLess ? _mm512_cmplt_epi64_mask(v1, v_piv) : _mm512_cmple_epi64_mask(v1, v_piv);
        const __mmask8 m2 = StrictLess ? _mm512_cmplt_epi64_mask(v2, v_piv) : _mm512_cmple_epi64_mask(v2, v_piv);
        const __mmask8 m3 = StrictLess ? _mm512_cmplt_epi64_mask(v3, v_piv) : _mm512_cmple_epi64_mask(v3, v_piv);
        const __mmask8 nm0 = static_cast<__mmask8>(~m0);
        const __mmask8 nm1 = static_cast<__mmask8>(~m1);
        const __mmask8 nm2 = static_cast<__mmask8>(~m2);
        const __mmask8 nm3 = static_cast<__mmask8>(~m3);

        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_epi64(v_min_l, m0,  v_min_l, v0);
            v_max_l = _mm512_mask_max_epi64(v_max_l, m0,  v_max_l, v0);
            v_min_r = _mm512_mask_min_epi64(v_min_r, nm0, v_min_r, v0);
            v_max_r = _mm512_mask_max_epi64(v_max_r, nm0, v_max_r, v0);
            v_min_l = _mm512_mask_min_epi64(v_min_l, m1,  v_min_l, v1);
            v_max_l = _mm512_mask_max_epi64(v_max_l, m1,  v_max_l, v1);
            v_min_r = _mm512_mask_min_epi64(v_min_r, nm1, v_min_r, v1);
            v_max_r = _mm512_mask_max_epi64(v_max_r, nm1, v_max_r, v1);
            v_min_l = _mm512_mask_min_epi64(v_min_l, m2,  v_min_l, v2);
            v_max_l = _mm512_mask_max_epi64(v_max_l, m2,  v_max_l, v2);
            v_min_r = _mm512_mask_min_epi64(v_min_r, nm2, v_min_r, v2);
            v_max_r = _mm512_mask_max_epi64(v_max_r, nm2, v_max_r, v2);
            v_min_l = _mm512_mask_min_epi64(v_min_l, m3,  v_min_l, v3);
            v_max_l = _mm512_mask_max_epi64(v_max_l, m3,  v_max_l, v3);
            v_min_r = _mm512_mask_min_epi64(v_min_r, nm3, v_min_r, v3);
            v_max_r = _mm512_mask_max_epi64(v_max_r, nm3, v_max_r, v3);
        }

        const __m512i lo0 = _mm512_maskz_compress_epi64(m0, v0);
        const __m512i hi0 = _mm512_maskz_compress_epi64(nm0, v0);
        const __m512i lo1 = _mm512_maskz_compress_epi64(m1, v1);
        const __m512i hi1 = _mm512_maskz_compress_epi64(nm1, v1);
        const __m512i lo2 = _mm512_maskz_compress_epi64(m2, v2);
        const __m512i hi2 = _mm512_maskz_compress_epi64(nm2, v2);
        const __m512i lo3 = _mm512_maskz_compress_epi64(m3, v3);
        const __m512i hi3 = _mm512_maskz_compress_epi64(nm3, v3);

        const int k0 = static_cast<int>(popcnt32(static_cast<uint32_t>(m0)));
        const int k1 = static_cast<int>(popcnt32(static_cast<uint32_t>(m1)));
        const int k2 = static_cast<int>(popcnt32(static_cast<uint32_t>(m2)));
        const int k3 = static_cast<int>(popcnt32(static_cast<uint32_t>(m3)));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;

        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), lo0);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo + k0), lo1);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo + k01), lo2);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo + k012), lo3);
        w_lo += k_tot;

        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi), hi0);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi + (8 - k0)), hi1);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi + (16 - k01)), hi2);
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi + (24 - k012)), hi3);
        w_hi += (32 - k_tot);
    }
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
        const __mmask8 m  = StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv) : _mm512_cmple_epi64_mask(v, v_piv);
        const __mmask8 nm = static_cast<__mmask8>(~m);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_epi64(v_min_l, m,  v_min_l, v);
            v_max_l = _mm512_mask_max_epi64(v_max_l, m,  v_max_l, v);
            v_min_r = _mm512_mask_min_epi64(v_min_r, nm, v_min_r, v);
            v_max_r = _mm512_mask_max_epi64(v_max_r, nm, v_max_r, v);
        }
        const int k = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        _mm512_storeu_si512(reinterpret_cast<void*>(w_lo), _mm512_maskz_compress_epi64(m, v));
        _mm512_storeu_si512(reinterpret_cast<void*>(w_hi), _mm512_maskz_compress_epi64(nm, v));
        w_lo += k; w_hi += (8 - k);
    }

    if (i < n) {
        const size_t rem = n - i;
        const __mmask8 valid = static_cast<__mmask8>((1u << rem) - 1u);
        __m512i v = _mm512_maskz_loadu_epi64(valid, data + i);
        const __mmask8 m  = static_cast<__mmask8>((StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv)
                                                              : _mm512_cmple_epi64_mask(v, v_piv)) & valid);
        const __mmask8 nm = static_cast<__mmask8>(valid & ~m);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_epi64(v_min_l, m,  v_min_l, v);
            v_max_l = _mm512_mask_max_epi64(v_max_l, m,  v_max_l, v);
            v_min_r = _mm512_mask_min_epi64(v_min_r, nm, v_min_r, v);
            v_max_r = _mm512_mask_max_epi64(v_max_r, nm, v_max_r, v);
        }
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = static_cast<int>(rem) - k;
        _mm512_mask_storeu_epi64(w_lo, static_cast<__mmask8>((1u << k) - 1u),  _mm512_maskz_compress_epi64(m, v));
        _mm512_mask_storeu_epi64(w_hi, static_cast<__mmask8>((1u << rk) - 1u), _mm512_maskz_compress_epi64(nm, v));
        w_lo += k;
        w_hi += rk;
    }

    int64_t mn_l = TrackMinMax ? _mm512_reduce_min_epi64(v_min_l) : 0;
    int64_t mx_l = TrackMinMax ? _mm512_reduce_max_epi64(v_max_l) : 1;
    int64_t mn_r = TrackMinMax ? _mm512_reduce_min_epi64(v_min_r) : 0;
    int64_t mx_r = TrackMinMax ? _mm512_reduce_max_epi64(v_max_r) : 1;

    const size_t n_lo = static_cast<size_t>(w_lo - data);
    const size_t n_hi = n - n_lo;
    if (n_hi > 0) std::memcpy(data + n_lo, hi_buf, n_hi * sizeof(int64_t));
    return {n_lo, mn_l, mx_l, mn_r, mx_r};
}

// =============================================================================
// 3B. CPUID-Dispatched Register-Buffered (ZERO edge[]/tail[] stack memcpy!)
//     Zero-Branch ZMM Partitioners for i32 & i64 (v4.9)
//     Holds edge[0..7] and tail[0..3] directly in ZMM registers!
// =============================================================================
template <bool StrictLess, bool TrackMinMax, bool UseIntelCompressStore>
inline ZmmPartResult<int32_t> partition_i32_zmm_core(int32_t* data, size_t n, int32_t pivot) noexcept {
    if (n < 128) {
        alignas(64) int32_t tmp[128];
        return partition_i32_zmm_l1<StrictLess, TrackMinMax>(data, n, pivot, tmp);
    }
    const __m512i e0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 0));
    const __m512i e1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 16));
    const __m512i e2 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 32));
    const __m512i e3 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 48));
    const __m512i e4 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 64));
    const __m512i e5 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 48));
    const __m512i e6 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 32));
    const __m512i e7 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 16));

    const __m512i v_piv = _mm512_set1_epi32(pivot);
    __m512i v_min_all = _mm512_set1_epi32(INT32_MAX), v_max_all = _mm512_set1_epi32(INT32_MIN);

    int32_t* r_lo = data + 64;
    int32_t* r_hi = data + n - 64;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto part4_vecs = [&](__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
        if constexpr (TrackMinMax) {
            v_min_all = _mm512_min_epi32(v_min_all, _mm512_min_epi32(_mm512_min_epi32(v0, v1), _mm512_min_epi32(v2, v3)));
            v_max_all = _mm512_max_epi32(v_max_all, _mm512_max_epi32(_mm512_max_epi32(v0, v1), _mm512_max_epi32(v2, v3)));
        }
        const __mmask16 m0 = StrictLess ? _mm512_cmplt_epi32_mask(v0, v_piv) : _mm512_cmple_epi32_mask(v0, v_piv);
        const __mmask16 m1 = StrictLess ? _mm512_cmplt_epi32_mask(v1, v_piv) : _mm512_cmple_epi32_mask(v1, v_piv);
        const __mmask16 m2 = StrictLess ? _mm512_cmplt_epi32_mask(v2, v_piv) : _mm512_cmple_epi32_mask(v2, v_piv);
        const __mmask16 m3 = StrictLess ? _mm512_cmplt_epi32_mask(v3, v_piv) : _mm512_cmple_epi32_mask(v3, v_piv);
        const __mmask16 nm0 = static_cast<__mmask16>(~m0);
        const __mmask16 nm1 = static_cast<__mmask16>(~m1);
        const __mmask16 nm2 = static_cast<__mmask16>(~m2);
        const __mmask16 nm3 = static_cast<__mmask16>(~m3);

        const int k0 = static_cast<int>(popcnt32(static_cast<uint32_t>(m0)));
        const int k1 = static_cast<int>(popcnt32(static_cast<uint32_t>(m1)));
        const int k2 = static_cast<int>(popcnt32(static_cast<uint32_t>(m2)));
        const int k3 = static_cast<int>(popcnt32(static_cast<uint32_t>(m3)));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;

        int32_t* const wl = w_lo;
        int32_t* const wh = w_hi;
        w_lo = wl + k_tot;
        w_hi = wh - (64 - k_tot);

        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_epi32(wl,        m0, v0);
            _mm512_mask_compressstoreu_epi32(wl + k0,   m1, v1);
            _mm512_mask_compressstoreu_epi32(wl + k01,  m2, v2);
            _mm512_mask_compressstoreu_epi32(wl + k012, m3, v3);
            _mm512_mask_compressstoreu_epi32((wh - 16) + k0,    nm0, v0);
            _mm512_mask_compressstoreu_epi32((wh - 32) + k01,   nm1, v1);
            _mm512_mask_compressstoreu_epi32((wh - 48) + k012,  nm2, v2);
            _mm512_mask_compressstoreu_epi32((wh - 64) + k_tot, nm3, v3);
        } else {
            // Singularity-VQ v5.8: Zero-STLF, Zero-r0 SIB-Folded vpcompressd + vpexpandd (0xFFFFu << k)!
            const __m512i lo0 = _mm512_maskz_compress_epi32(m0, v0);
            const __m512i hi0 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFFu << k0), _mm512_maskz_compress_epi32(nm0, v0));
            const __m512i lo1 = _mm512_maskz_compress_epi32(m1, v1);
            const __m512i hi1 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFFu << k1), _mm512_maskz_compress_epi32(nm1, v1));
            const __m512i lo2 = _mm512_maskz_compress_epi32(m2, v2);
            const __m512i hi2 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFFu << k2), _mm512_maskz_compress_epi32(nm2, v2));
            const __m512i lo3 = _mm512_maskz_compress_epi32(m3, v3);
            const __m512i hi3 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFFu << k3), _mm512_maskz_compress_epi32(nm3, v3));

            _mm512_storeu_si512(reinterpret_cast<void*>(wl),        lo0);
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + k0),   lo1);
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + k01),  lo2);
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + k012), lo3);

            _mm512_storeu_si512(reinterpret_cast<void*>(wh - 16),          hi0);
            _mm512_storeu_si512(reinterpret_cast<void*>((wh - 32) + k0),   hi1);
            _mm512_storeu_si512(reinterpret_cast<void*>((wh - 48) + k01),  hi2);
            _mm512_storeu_si512(reinterpret_cast<void*>((wh - 64) + k012), hi3);
        }
    };

    auto part16_masked = [&](__m512i v, __mmask16 valid) noexcept {
        if constexpr (TrackMinMax) {
            v_min_all = _mm512_mask_min_epi32(v_min_all, valid, v_min_all, v);
            v_max_all = _mm512_mask_max_epi32(v_max_all, valid, v_max_all, v);
        }
        const __mmask16 m  = static_cast<__mmask16>((StrictLess ? _mm512_cmplt_epi32_mask(v, v_piv)
                                                                : _mm512_cmple_epi32_mask(v, v_piv)) & valid);
        const __mmask16 nm = static_cast<__mmask16>(valid & ~m);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = static_cast<int>(popcnt32(static_cast<uint32_t>(nm)));
        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_epi32(w_lo, m, v);
            _mm512_mask_compressstoreu_epi32(w_hi - rk, nm, v);
        } else {
            _mm512_mask_storeu_epi32(w_lo,      static_cast<__mmask16>((1u << k) - 1u),  _mm512_maskz_compress_epi32(m, v));
            _mm512_mask_storeu_epi32(w_hi - rk, static_cast<__mmask16>((1u << rk) - 1u), _mm512_maskz_compress_epi32(nm, v));
        }
        w_lo += k;
        w_hi -= rk;
    };

    while (r_lo + 64 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int32_t* src = take_left ? r_lo : (r_hi - 64);
        r_lo += take_left ? 64 : 0;
        r_hi -= take_left ? 0 : 64;
        part4_vecs(_mm512_loadu_si512(reinterpret_cast<const void*>(src + 0)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(src + 32)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(src + 48)));
    }

    const size_t rem = static_cast<size_t>(r_hi - r_lo);
    const __mmask16 tm0 = mask16_for(rem, 0);
    const __mmask16 tm1 = mask16_for(rem, 16);
    const __mmask16 tm2 = mask16_for(rem, 32);
    const __mmask16 tm3 = mask16_for(rem, 48);
    const __m512i t0 = tm0 ? _mm512_maskz_loadu_epi32(tm0, r_lo + 0)  : _mm512_setzero_si512();
    const __m512i t1 = tm1 ? _mm512_maskz_loadu_epi32(tm1, r_lo + 16) : _mm512_setzero_si512();
    const __m512i t2 = tm2 ? _mm512_maskz_loadu_epi32(tm2, r_lo + 32) : _mm512_setzero_si512();
    const __m512i t3 = tm3 ? _mm512_maskz_loadu_epi32(tm3, r_lo + 48) : _mm512_setzero_si512();

    part4_vecs(e0, e1, e2, e3);
    part16_masked(e4, 0xFFFFu);
    part16_masked(e5, 0xFFFFu);
    part16_masked(e6, 0xFFFFu);
    part16_masked(e7, 0xFFFFu);
    if (tm0) part16_masked(t0, tm0);
    if (tm1) part16_masked(t1, tm1);
    if (tm2) part16_masked(t2, tm2);
    if (tm3) part16_masked(t3, tm3);

    int32_t mn = TrackMinMax ? _mm512_reduce_min_epi32(v_min_all) : 0;
    int32_t mx = TrackMinMax ? _mm512_reduce_max_epi32(v_max_all) : 1;
    return {static_cast<size_t>(w_lo - data), mn, mx, mn, mx};
}

// =============================================================================
// 3C. Singularity-VQ v5.0: 1-Pass 3-Way Equal-Drop ZMM Partitioner (i32 & i64)
//     Strictly O(1) in-place! Writes ONLY < pivot (left) and > pivot (right),
//     skipping == pivot completely during the partition pass, then blasting
//     pivot into [w_lo, w_hi) with 64B ZMM stores! Eliminates 2nd pass on
//     many_duplicates & highly_skewed!
// =============================================================================
template <bool UseIntelCompressStore>
inline ZmmPart3Result<int32_t> partition3_eqdrop_i32_zmm_core(int32_t* data, size_t n, int32_t pivot) noexcept {
    if (n < 128) {
        alignas(64) int32_t hi_buf[128];
        const __m512i v_piv = _mm512_set1_epi32(pivot);
        __m512i v_min_l = _mm512_set1_epi32(INT32_MAX), v_max_l = _mm512_set1_epi32(INT32_MIN);
        __m512i v_min_r = _mm512_set1_epi32(INT32_MAX), v_max_r = _mm512_set1_epi32(INT32_MIN);
        int32_t* w_lo = data;
        int32_t* w_hi = hi_buf;
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(data + i));
            const __mmask16 ml = _mm512_cmplt_epi32_mask(v, v_piv);
            const __mmask16 mg = _mm512_cmpgt_epi32_mask(v, v_piv);
            if (ml) {
                v_min_l = _mm512_mask_min_epi32(v_min_l, ml, v_min_l, v);
                v_max_l = _mm512_mask_max_epi32(v_max_l, ml, v_max_l, v);
                const int kl = static_cast<int>(popcnt32(ml));
                _mm512_mask_storeu_epi32(w_lo, static_cast<__mmask16>((1u << kl) - 1u), _mm512_maskz_compress_epi32(ml, v));
                w_lo += kl;
            }
            if (mg) {
                v_min_r = _mm512_mask_min_epi32(v_min_r, mg, v_min_r, v);
                v_max_r = _mm512_mask_max_epi32(v_max_r, mg, v_max_r, v);
                const int kg = static_cast<int>(popcnt32(mg));
                _mm512_mask_storeu_epi32(w_hi, static_cast<__mmask16>((1u << kg) - 1u), _mm512_maskz_compress_epi32(mg, v));
                w_hi += kg;
            }
        }
        int32_t mn_l = _mm512_reduce_min_epi32(v_min_l), mx_l = _mm512_reduce_max_epi32(v_max_l);
        int32_t mn_r = _mm512_reduce_min_epi32(v_min_r), mx_r = _mm512_reduce_max_epi32(v_max_r);
        for (; i < n; ++i) {
            const int32_t x = data[i];
            if (x < pivot) { if (x < mn_l) mn_l = x; if (x > mx_l) mx_l = x; *w_lo++ = x; }
            else if (x > pivot) { if (x < mn_r) mn_r = x; if (x > mx_r) mx_r = x; *w_hi++ = x; }
        }
        const size_t n_lt = static_cast<size_t>(w_lo - data);
        const size_t n_gt = static_cast<size_t>(w_hi - hi_buf);
        const size_t gt_start = n - n_gt;
        for (size_t k = n_lt; k < gt_start; ++k) data[k] = pivot;
        if (n_gt > 0) std::memcpy(data + gt_start, hi_buf, n_gt * sizeof(int32_t));
        return {n_lt, gt_start, mn_l, mx_l, mn_r, mx_r};
    }

    const __m512i e0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 0));
    const __m512i e1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 16));
    const __m512i e2 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 32));
    const __m512i e3 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 48));
    const __m512i e4 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 64));
    const __m512i e5 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 48));
    const __m512i e6 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 32));
    const __m512i e7 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 16));

    const __m512i v_piv = _mm512_set1_epi32(pivot);
    __m512i v_min_l = _mm512_set1_epi32(INT32_MAX), v_max_l = _mm512_set1_epi32(INT32_MIN);
    __m512i v_min_r = _mm512_set1_epi32(INT32_MAX), v_max_r = _mm512_set1_epi32(INT32_MIN);

    int32_t* r_lo = data + 64;
    int32_t* r_hi = data + n - 64;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto part4_eqdrop = [&](__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
        const __mmask16 l0 = _mm512_cmplt_epi32_mask(v0, v_piv), g0 = _mm512_cmpgt_epi32_mask(v0, v_piv);
        const __mmask16 l1 = _mm512_cmplt_epi32_mask(v1, v_piv), g1 = _mm512_cmpgt_epi32_mask(v1, v_piv);
        const __mmask16 l2 = _mm512_cmplt_epi32_mask(v2, v_piv), g2 = _mm512_cmpgt_epi32_mask(v2, v_piv);
        const __mmask16 l3 = _mm512_cmplt_epi32_mask(v3, v_piv), g3 = _mm512_cmpgt_epi32_mask(v3, v_piv);

        v_min_l = _mm512_mask_min_epi32(v_min_l, l0, v_min_l, v0); v_max_l = _mm512_mask_max_epi32(v_max_l, l0, v_max_l, v0);
        v_min_l = _mm512_mask_min_epi32(v_min_l, l1, v_min_l, v1); v_max_l = _mm512_mask_max_epi32(v_max_l, l1, v_max_l, v1);
        v_min_l = _mm512_mask_min_epi32(v_min_l, l2, v_min_l, v2); v_max_l = _mm512_mask_max_epi32(v_max_l, l2, v_max_l, v2);
        v_min_l = _mm512_mask_min_epi32(v_min_l, l3, v_min_l, v3); v_max_l = _mm512_mask_max_epi32(v_max_l, l3, v_max_l, v3);

        v_min_r = _mm512_mask_min_epi32(v_min_r, g0, v_min_r, v0); v_max_r = _mm512_mask_max_epi32(v_max_r, g0, v_max_r, v0);
        v_min_r = _mm512_mask_min_epi32(v_min_r, g1, v_min_r, v1); v_max_r = _mm512_mask_max_epi32(v_max_r, g1, v_max_r, v1);
        v_min_r = _mm512_mask_min_epi32(v_min_r, g2, v_min_r, v2); v_max_r = _mm512_mask_max_epi32(v_max_r, g2, v_max_r, v2);
        v_min_r = _mm512_mask_min_epi32(v_min_r, g3, v_min_r, v3); v_max_r = _mm512_mask_max_epi32(v_max_r, g3, v_max_r, v3);

        const int kl0 = static_cast<int>(popcnt32(l0));
        const int kl1 = static_cast<int>(popcnt32(l1));
        const int kl2 = static_cast<int>(popcnt32(l2));
        const int kl3 = static_cast<int>(popcnt32(l3));
        const int kl01 = kl0 + kl1, kl012 = kl01 + kl2, kl_tot = kl012 + kl3;

        const int kg0 = static_cast<int>(popcnt32(g0));
        const int kg1 = static_cast<int>(popcnt32(g1));
        const int kg2 = static_cast<int>(popcnt32(g2));
        const int kg3 = static_cast<int>(popcnt32(g3));
        const int kg01 = kg0 + kg1, kg012 = kg01 + kg2, kg_tot = kg012 + kg3;

        int32_t* const wl = w_lo;
        int32_t* const wh = w_hi;
        w_lo = wl + kl_tot;
        w_hi = wh - kg_tot;

        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_epi32(wl,          l0, v0);
            _mm512_mask_compressstoreu_epi32(wl + kl0,    l1, v1);
            _mm512_mask_compressstoreu_epi32(wl + kl01,   l2, v2);
            _mm512_mask_compressstoreu_epi32(wl + kl012,  l3, v3);
            _mm512_mask_compressstoreu_epi32(wh - kg0,    g0, v0);
            _mm512_mask_compressstoreu_epi32(wh - kg01,   g1, v1);
            _mm512_mask_compressstoreu_epi32(wh - kg012,  g2, v2);
            _mm512_mask_compressstoreu_epi32(wh - kg_tot, g3, v3);
        } else {
            _mm512_storeu_si512(reinterpret_cast<void*>(wl),         _mm512_maskz_compress_epi32(l0, v0));
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + kl0),   _mm512_maskz_compress_epi32(l1, v1));
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + kl01),  _mm512_maskz_compress_epi32(l2, v2));
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + kl012), _mm512_maskz_compress_epi32(l3, v3));
            const __m512i hg0 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFF0000u >> kg0), _mm512_maskz_compress_epi32(g0, v0));
            const __m512i hg1 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFF0000u >> kg1), _mm512_maskz_compress_epi32(g1, v1));
            const __m512i hg2 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFF0000u >> kg2), _mm512_maskz_compress_epi32(g2, v2));
            const __m512i hg3 = _mm512_maskz_expand_epi32(static_cast<__mmask16>(0xFFFF0000u >> kg3), _mm512_maskz_compress_epi32(g3, v3));
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - 16),         hg0);
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - kg0 - 16),   hg1);
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - kg01 - 16),  hg2);
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - kg012 - 16), hg3);
        }
    };

    auto part16_eqdrop = [&](__m512i v, __mmask16 valid) noexcept {
        const __mmask16 ml = static_cast<__mmask16>(_mm512_cmplt_epi32_mask(v, v_piv) & valid);
        const __mmask16 mg = static_cast<__mmask16>(_mm512_cmpgt_epi32_mask(v, v_piv) & valid);
        if (ml) {
            v_min_l = _mm512_mask_min_epi32(v_min_l, ml, v_min_l, v);
            v_max_l = _mm512_mask_max_epi32(v_max_l, ml, v_max_l, v);
            const int kl = static_cast<int>(popcnt32(ml));
            if constexpr (UseIntelCompressStore) _mm512_mask_compressstoreu_epi32(w_lo, ml, v);
            else _mm512_mask_storeu_epi32(w_lo, static_cast<__mmask16>((1u << kl) - 1u), _mm512_maskz_compress_epi32(ml, v));
            w_lo += kl;
        }
        if (mg) {
            v_min_r = _mm512_mask_min_epi32(v_min_r, mg, v_min_r, v);
            v_max_r = _mm512_mask_max_epi32(v_max_r, mg, v_max_r, v);
            const int kg = static_cast<int>(popcnt32(mg));
            if constexpr (UseIntelCompressStore) _mm512_mask_compressstoreu_epi32(w_hi - kg, mg, v);
            else _mm512_mask_storeu_epi32(w_hi - kg, static_cast<__mmask16>((1u << kg) - 1u), _mm512_maskz_compress_epi32(mg, v));
            w_hi -= kg;
        }
    };

    while (r_lo + 64 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int32_t* src = take_left ? r_lo : (r_hi - 64);
        r_lo += take_left ? 64 : 0;
        r_hi -= take_left ? 0 : 64;
        part4_eqdrop(_mm512_loadu_si512(reinterpret_cast<const void*>(src + 0)),
                     _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16)),
                     _mm512_loadu_si512(reinterpret_cast<const void*>(src + 32)),
                     _mm512_loadu_si512(reinterpret_cast<const void*>(src + 48)));
    }

    const size_t rem = static_cast<size_t>(r_hi - r_lo);
    const __mmask16 tm0 = mask16_for(rem, 0),  tm1 = mask16_for(rem, 16);
    const __mmask16 tm2 = mask16_for(rem, 32), tm3 = mask16_for(rem, 48);
    const __m512i t0 = tm0 ? _mm512_maskz_loadu_epi32(tm0, r_lo + 0)  : _mm512_setzero_si512();
    const __m512i t1 = tm1 ? _mm512_maskz_loadu_epi32(tm1, r_lo + 16) : _mm512_setzero_si512();
    const __m512i t2 = tm2 ? _mm512_maskz_loadu_epi32(tm2, r_lo + 32) : _mm512_setzero_si512();
    const __m512i t3 = tm3 ? _mm512_maskz_loadu_epi32(tm3, r_lo + 48) : _mm512_setzero_si512();

    part4_eqdrop(e0, e1, e2, e3);
    part16_eqdrop(e4, 0xFFFFu); part16_eqdrop(e5, 0xFFFFu);
    part16_eqdrop(e6, 0xFFFFu); part16_eqdrop(e7, 0xFFFFu);
    if (tm0) part16_eqdrop(t0, tm0);
    if (tm1) part16_eqdrop(t1, tm1);
    if (tm2) part16_eqdrop(t2, tm2);
    if (tm3) part16_eqdrop(t3, tm3);

    // Blast pivot sequentially into [w_lo, w_hi) using 64B ZMM stores!
    int32_t* p_eq = w_lo;
    while (p_eq + 64 <= w_hi) {
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 0),  v_piv);
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 16), v_piv);
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 32), v_piv);
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 48), v_piv);
        p_eq += 64;
    }
    while (p_eq + 16 <= w_hi) {
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq), v_piv);
        p_eq += 16;
    }
    if (p_eq < w_hi) {
        const size_t r = static_cast<size_t>(w_hi - p_eq);
        _mm512_mask_storeu_epi32(p_eq, static_cast<__mmask16>((1u << r) - 1u), v_piv);
    }

    return {static_cast<size_t>(w_lo - data), static_cast<size_t>(w_hi - data),
            _mm512_reduce_min_epi32(v_min_l), _mm512_reduce_max_epi32(v_max_l),
            _mm512_reduce_min_epi32(v_min_r), _mm512_reduce_max_epi32(v_max_r)};
}

template <bool UseIntelCompressStore>
inline ZmmPart3Result<int64_t> partition3_eqdrop_i64_zmm_core(int64_t* data, size_t n, int64_t pivot) noexcept {
    if (n < 64) {
        alignas(64) int64_t hi_buf[64];
        int64_t* w_lo = data;
        int64_t* w_hi = hi_buf;
        int64_t mn_l = INT64_MAX, mx_l = INT64_MIN, mn_r = INT64_MAX, mx_r = INT64_MIN;
        for (size_t i = 0; i < n; ++i) {
            const int64_t x = data[i];
            if (x < pivot) { if (x < mn_l) mn_l = x; if (x > mx_l) mx_l = x; *w_lo++ = x; }
            else if (x > pivot) { if (x < mn_r) mn_r = x; if (x > mx_r) mx_r = x; *w_hi++ = x; }
        }
        const size_t n_lt = static_cast<size_t>(w_lo - data);
        const size_t n_gt = static_cast<size_t>(w_hi - hi_buf);
        const size_t gt_start = n - n_gt;
        for (size_t k = n_lt; k < gt_start; ++k) data[k] = pivot;
        if (n_gt > 0) std::memcpy(data + gt_start, hi_buf, n_gt * sizeof(int64_t));
        return {n_lt, gt_start, mn_l, mx_l, mn_r, mx_r};
    }

    const __m512i e0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 0));
    const __m512i e1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 8));
    const __m512i e2 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 16));
    const __m512i e3 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 24));
    const __m512i e4 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 32));
    const __m512i e5 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 24));
    const __m512i e6 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 16));
    const __m512i e7 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 8));

    const __m512i v_piv = _mm512_set1_epi64(pivot);
    __m512i v_min_l = _mm512_set1_epi64(INT64_MAX), v_max_l = _mm512_set1_epi64(INT64_MIN);
    __m512i v_min_r = _mm512_set1_epi64(INT64_MAX), v_max_r = _mm512_set1_epi64(INT64_MIN);

    int64_t* r_lo = data + 32;
    int64_t* r_hi = data + n - 32;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto part4_eqdrop = [&](__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
        const __mmask8 l0 = _mm512_cmplt_epi64_mask(v0, v_piv), g0 = _mm512_cmpgt_epi64_mask(v0, v_piv);
        const __mmask8 l1 = _mm512_cmplt_epi64_mask(v1, v_piv), g1 = _mm512_cmpgt_epi64_mask(v1, v_piv);
        const __mmask8 l2 = _mm512_cmplt_epi64_mask(v2, v_piv), g2 = _mm512_cmpgt_epi64_mask(v2, v_piv);
        const __mmask8 l3 = _mm512_cmplt_epi64_mask(v3, v_piv), g3 = _mm512_cmpgt_epi64_mask(v3, v_piv);

        v_min_l = _mm512_mask_min_epi64(v_min_l, l0, v_min_l, v0); v_max_l = _mm512_mask_max_epi64(v_max_l, l0, v_max_l, v0);
        v_min_l = _mm512_mask_min_epi64(v_min_l, l1, v_min_l, v1); v_max_l = _mm512_mask_max_epi64(v_max_l, l1, v_max_l, v1);
        v_min_l = _mm512_mask_min_epi64(v_min_l, l2, v_min_l, v2); v_max_l = _mm512_mask_max_epi64(v_max_l, l2, v_max_l, v2);
        v_min_l = _mm512_mask_min_epi64(v_min_l, l3, v_min_l, v3); v_max_l = _mm512_mask_max_epi64(v_max_l, l3, v_max_l, v3);

        v_min_r = _mm512_mask_min_epi64(v_min_r, g0, v_min_r, v0); v_max_r = _mm512_mask_max_epi64(v_max_r, g0, v_max_r, v0);
        v_min_r = _mm512_mask_min_epi64(v_min_r, g1, v_min_r, v1); v_max_r = _mm512_mask_max_epi64(v_max_r, g1, v_max_r, v1);
        v_min_r = _mm512_mask_min_epi64(v_min_r, g2, v_min_r, v2); v_max_r = _mm512_mask_max_epi64(v_max_r, g2, v_max_r, v2);
        v_min_r = _mm512_mask_min_epi64(v_min_r, g3, v_min_r, v3); v_max_r = _mm512_mask_max_epi64(v_max_r, g3, v_max_r, v3);

        const int kl0 = static_cast<int>(popcnt32(l0));
        const int kl1 = static_cast<int>(popcnt32(l1));
        const int kl2 = static_cast<int>(popcnt32(l2));
        const int kl3 = static_cast<int>(popcnt32(l3));
        const int kl01 = kl0 + kl1, kl012 = kl01 + kl2, kl_tot = kl012 + kl3;

        const int kg0 = static_cast<int>(popcnt32(g0));
        const int kg1 = static_cast<int>(popcnt32(g1));
        const int kg2 = static_cast<int>(popcnt32(g2));
        const int kg3 = static_cast<int>(popcnt32(g3));
        const int kg01 = kg0 + kg1, kg012 = kg01 + kg2, kg_tot = kg012 + kg3;

        int64_t* const wl = w_lo;
        int64_t* const wh = w_hi;
        w_lo = wl + kl_tot;
        w_hi = wh - kg_tot;

        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_epi64(wl,          l0, v0);
            _mm512_mask_compressstoreu_epi64(wl + kl0,    l1, v1);
            _mm512_mask_compressstoreu_epi64(wl + kl01,   l2, v2);
            _mm512_mask_compressstoreu_epi64(wl + kl012,  l3, v3);
            _mm512_mask_compressstoreu_epi64(wh - kg0,    g0, v0);
            _mm512_mask_compressstoreu_epi64(wh - kg01,   g1, v1);
            _mm512_mask_compressstoreu_epi64(wh - kg012,  g2, v2);
            _mm512_mask_compressstoreu_epi64(wh - kg_tot, g3, v3);
        } else {
            _mm512_storeu_si512(reinterpret_cast<void*>(wl),         _mm512_maskz_compress_epi64(l0, v0));
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + kl0),   _mm512_maskz_compress_epi64(l1, v1));
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + kl01),  _mm512_maskz_compress_epi64(l2, v2));
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + kl012), _mm512_maskz_compress_epi64(l3, v3));
            const __m512i hg0 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFF00u >> kg0) & 0xFFu), _mm512_maskz_compress_epi64(g0, v0));
            const __m512i hg1 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFF00u >> kg1) & 0xFFu), _mm512_maskz_compress_epi64(g1, v1));
            const __m512i hg2 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFF00u >> kg2) & 0xFFu), _mm512_maskz_compress_epi64(g2, v2));
            const __m512i hg3 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFF00u >> kg3) & 0xFFu), _mm512_maskz_compress_epi64(g3, v3));
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - 8),         hg0);
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - kg0 - 8),   hg1);
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - kg01 - 8),  hg2);
            _mm512_storeu_si512(reinterpret_cast<void*>(wh - kg012 - 8), hg3);
        }
    };

    auto part8_eqdrop = [&](__m512i v, __mmask8 valid) noexcept {
        const __mmask8 ml = static_cast<__mmask8>(_mm512_cmplt_epi64_mask(v, v_piv) & valid);
        const __mmask8 mg = static_cast<__mmask8>(_mm512_cmpgt_epi64_mask(v, v_piv) & valid);
        if (ml) {
            v_min_l = _mm512_mask_min_epi64(v_min_l, ml, v_min_l, v);
            v_max_l = _mm512_mask_max_epi64(v_max_l, ml, v_max_l, v);
            const int kl = static_cast<int>(popcnt32(ml));
            if constexpr (UseIntelCompressStore) _mm512_mask_compressstoreu_epi64(w_lo, ml, v);
            else _mm512_mask_storeu_epi64(w_lo, static_cast<__mmask8>((1u << kl) - 1u), _mm512_maskz_compress_epi64(ml, v));
            w_lo += kl;
        }
        if (mg) {
            v_min_r = _mm512_mask_min_epi64(v_min_r, mg, v_min_r, v);
            v_max_r = _mm512_mask_max_epi64(v_max_r, mg, v_max_r, v);
            const int kg = static_cast<int>(popcnt32(mg));
            if constexpr (UseIntelCompressStore) _mm512_mask_compressstoreu_epi64(w_hi - kg, mg, v);
            else _mm512_mask_storeu_epi64(w_hi - kg, static_cast<__mmask8>((1u << kg) - 1u), _mm512_maskz_compress_epi64(mg, v));
            w_hi -= kg;
        }
    };

    while (r_lo + 32 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int64_t* src = take_left ? r_lo : (r_hi - 32);
        r_lo += take_left ? 32 : 0;
        r_hi -= take_left ? 0 : 32;
        part4_eqdrop(_mm512_loadu_si512(reinterpret_cast<const void*>(src + 0)),
                     _mm512_loadu_si512(reinterpret_cast<const void*>(src + 8)),
                     _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16)),
                     _mm512_loadu_si512(reinterpret_cast<const void*>(src + 24)));
    }

    const size_t rem = static_cast<size_t>(r_hi - r_lo);
    const __mmask8 tm0 = mask8_for(rem, 0),  tm1 = mask8_for(rem, 8);
    const __mmask8 tm2 = mask8_for(rem, 16), tm3 = mask8_for(rem, 24);
    const __m512i t0 = tm0 ? _mm512_maskz_loadu_epi64(tm0, r_lo + 0)  : _mm512_setzero_si512();
    const __m512i t1 = tm1 ? _mm512_maskz_loadu_epi64(tm1, r_lo + 8)  : _mm512_setzero_si512();
    const __m512i t2 = tm2 ? _mm512_maskz_loadu_epi64(tm2, r_lo + 16) : _mm512_setzero_si512();
    const __m512i t3 = tm3 ? _mm512_maskz_loadu_epi64(tm3, r_lo + 24) : _mm512_setzero_si512();

    part4_eqdrop(e0, e1, e2, e3);
    part8_eqdrop(e4, 0xFFu); part8_eqdrop(e5, 0xFFu);
    part8_eqdrop(e6, 0xFFu); part8_eqdrop(e7, 0xFFu);
    if (tm0) part8_eqdrop(t0, tm0);
    if (tm1) part8_eqdrop(t1, tm1);
    if (tm2) part8_eqdrop(t2, tm2);
    if (tm3) part8_eqdrop(t3, tm3);

    int64_t* p_eq = w_lo;
    while (p_eq + 32 <= w_hi) {
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 0),  v_piv);
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 8),  v_piv);
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 16), v_piv);
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq + 24), v_piv);
        p_eq += 32;
    }
    while (p_eq + 8 <= w_hi) {
        _mm512_storeu_si512(reinterpret_cast<void*>(p_eq), v_piv);
        p_eq += 8;
    }
    if (p_eq < w_hi) {
        const size_t r = static_cast<size_t>(w_hi - p_eq);
        _mm512_mask_storeu_epi64(p_eq, static_cast<__mmask8>((1u << r) - 1u), v_piv);
    }

    return {static_cast<size_t>(w_lo - data), static_cast<size_t>(w_hi - data),
            _mm512_reduce_min_epi64(v_min_l), _mm512_reduce_max_epi64(v_max_l),
            _mm512_reduce_min_epi64(v_min_r), _mm512_reduce_max_epi64(v_max_r)};
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline ZmmPartResult<int32_t> partition_i32_zmm(int32_t* data, size_t n, int32_t pivot,
                                                int32_t* hi_buf = nullptr) noexcept {
    if (hi_buf != nullptr && n < 128) {
        return partition_i32_zmm_l1<StrictLess, TrackMinMax>(data, n, pivot, hi_buf);
    }
    if (singularity::cpu_features().is_intel) {
        return partition_i32_zmm_core<StrictLess, TrackMinMax, true>(data, n, pivot);
    }
    return partition_i32_zmm_core<StrictLess, TrackMinMax, false>(data, n, pivot);
}

template <bool StrictLess, bool TrackMinMax, bool UseIntelCompressStore>
inline ZmmPartResult<int64_t> partition_i64_zmm_core(int64_t* data, size_t n, int64_t pivot) noexcept {
    if (n < 64) {
        alignas(64) int64_t tmp[64];
        return partition_i64_zmm_l1<StrictLess, TrackMinMax>(data, n, pivot, tmp);
    }
    const __m512i e0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 0));
    const __m512i e1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 8));
    const __m512i e2 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 16));
    const __m512i e3 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + 24));
    const __m512i e4 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 32));
    const __m512i e5 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 24));
    const __m512i e6 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 16));
    const __m512i e7 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + n - 8));

    const __m512i v_piv = _mm512_set1_epi64(pivot);
    __m512i v_min_all = _mm512_set1_epi64(INT64_MAX), v_max_all = _mm512_set1_epi64(INT64_MIN);

    int64_t* r_lo = data + 32;
    int64_t* r_hi = data + n - 32;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto part4_vecs = [&](__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept {
        if constexpr (TrackMinMax) {
            v_min_all = _mm512_min_epi64(v_min_all, _mm512_min_epi64(_mm512_min_epi64(v0, v1), _mm512_min_epi64(v2, v3)));
            v_max_all = _mm512_max_epi64(v_max_all, _mm512_max_epi64(_mm512_max_epi64(v0, v1), _mm512_max_epi64(v2, v3)));
        }
        const __mmask8 m0 = StrictLess ? _mm512_cmplt_epi64_mask(v0, v_piv) : _mm512_cmple_epi64_mask(v0, v_piv);
        const __mmask8 m1 = StrictLess ? _mm512_cmplt_epi64_mask(v1, v_piv) : _mm512_cmple_epi64_mask(v1, v_piv);
        const __mmask8 m2 = StrictLess ? _mm512_cmplt_epi64_mask(v2, v_piv) : _mm512_cmple_epi64_mask(v2, v_piv);
        const __mmask8 m3 = StrictLess ? _mm512_cmplt_epi64_mask(v3, v_piv) : _mm512_cmple_epi64_mask(v3, v_piv);
        const __mmask8 nm0 = static_cast<__mmask8>(~m0);
        const __mmask8 nm1 = static_cast<__mmask8>(~m1);
        const __mmask8 nm2 = static_cast<__mmask8>(~m2);
        const __mmask8 nm3 = static_cast<__mmask8>(~m3);

        const int k0 = static_cast<int>(popcnt32(static_cast<uint32_t>(m0)));
        const int k1 = static_cast<int>(popcnt32(static_cast<uint32_t>(m1)));
        const int k2 = static_cast<int>(popcnt32(static_cast<uint32_t>(m2)));
        const int k3 = static_cast<int>(popcnt32(static_cast<uint32_t>(m3)));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;

        int64_t* const wl = w_lo;
        int64_t* const wh = w_hi;
        w_lo = wl + k_tot;
        w_hi = wh - (32 - k_tot);

        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_epi64(wl,        m0, v0);
            _mm512_mask_compressstoreu_epi64(wl + k0,   m1, v1);
            _mm512_mask_compressstoreu_epi64(wl + k01,  m2, v2);
            _mm512_mask_compressstoreu_epi64(wl + k012, m3, v3);
            _mm512_mask_compressstoreu_epi64((wh - 8) + k0,     nm0, v0);
            _mm512_mask_compressstoreu_epi64((wh - 16) + k01,   nm1, v1);
            _mm512_mask_compressstoreu_epi64((wh - 24) + k012,  nm2, v2);
            _mm512_mask_compressstoreu_epi64((wh - 32) + k_tot, nm3, v3);
        } else {
            const __m512i lo0 = _mm512_maskz_compress_epi64(m0, v0);
            const __m512i hi0 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFFu << k0) & 0xFFu), _mm512_maskz_compress_epi64(nm0, v0));
            const __m512i lo1 = _mm512_maskz_compress_epi64(m1, v1);
            const __m512i hi1 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFFu << k1) & 0xFFu), _mm512_maskz_compress_epi64(nm1, v1));
            const __m512i lo2 = _mm512_maskz_compress_epi64(m2, v2);
            const __m512i hi2 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFFu << k2) & 0xFFu), _mm512_maskz_compress_epi64(nm2, v2));
            const __m512i lo3 = _mm512_maskz_compress_epi64(m3, v3);
            const __m512i hi3 = _mm512_maskz_expand_epi64(static_cast<__mmask8>((0xFFu << k3) & 0xFFu), _mm512_maskz_compress_epi64(nm3, v3));

            _mm512_storeu_si512(reinterpret_cast<void*>(wl),        lo0);
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + k0),   lo1);
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + k01),  lo2);
            _mm512_storeu_si512(reinterpret_cast<void*>(wl + k012), lo3);

            _mm512_storeu_si512(reinterpret_cast<void*>(wh - 8),          hi0);
            _mm512_storeu_si512(reinterpret_cast<void*>((wh - 16) + k0),  hi1);
            _mm512_storeu_si512(reinterpret_cast<void*>((wh - 24) + k01), hi2);
            _mm512_storeu_si512(reinterpret_cast<void*>((wh - 32) + k012),hi3);
        }
    };

    auto part8_masked = [&](__m512i v, __mmask8 valid) noexcept {
        if constexpr (TrackMinMax) {
            v_min_all = _mm512_mask_min_epi64(v_min_all, valid, v_min_all, v);
            v_max_all = _mm512_mask_max_epi64(v_max_all, valid, v_max_all, v);
        }
        const __mmask8 m  = static_cast<__mmask8>((StrictLess ? _mm512_cmplt_epi64_mask(v, v_piv)
                                                              : _mm512_cmple_epi64_mask(v, v_piv)) & valid);
        const __mmask8 nm = static_cast<__mmask8>(valid & ~m);
        const int k  = static_cast<int>(popcnt32(static_cast<uint32_t>(m)));
        const int rk = static_cast<int>(popcnt32(static_cast<uint32_t>(nm)));
        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_epi64(w_lo, m, v);
            _mm512_mask_compressstoreu_epi64(w_hi - rk, nm, v);
        } else {
            _mm512_mask_storeu_epi64(w_lo,      static_cast<__mmask8>((1u << k) - 1u),  _mm512_maskz_compress_epi64(m, v));
            _mm512_mask_storeu_epi64(w_hi - rk, static_cast<__mmask8>((1u << rk) - 1u), _mm512_maskz_compress_epi64(nm, v));
        }
        w_lo += k;
        w_hi -= rk;
    };

    while (r_lo + 32 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int64_t* src = take_left ? r_lo : (r_hi - 32);
        r_lo += take_left ? 32 : 0;
        r_hi -= take_left ? 0 : 32;
        part4_vecs(_mm512_loadu_si512(reinterpret_cast<const void*>(src + 0)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(src + 8)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(src + 16)),
                   _mm512_loadu_si512(reinterpret_cast<const void*>(src + 24)));
    }

    const size_t rem = static_cast<size_t>(r_hi - r_lo);
    const __mmask8 tm0 = mask8_for(rem, 0);
    const __mmask8 tm1 = mask8_for(rem, 8);
    const __mmask8 tm2 = mask8_for(rem, 16);
    const __mmask8 tm3 = mask8_for(rem, 24);
    const __m512i t0 = tm0 ? _mm512_maskz_loadu_epi64(tm0, r_lo + 0)  : _mm512_setzero_si512();
    const __m512i t1 = tm1 ? _mm512_maskz_loadu_epi64(tm1, r_lo + 8)  : _mm512_setzero_si512();
    const __m512i t2 = tm2 ? _mm512_maskz_loadu_epi64(tm2, r_lo + 16) : _mm512_setzero_si512();
    const __m512i t3 = tm3 ? _mm512_maskz_loadu_epi64(tm3, r_lo + 24) : _mm512_setzero_si512();

    part4_vecs(e0, e1, e2, e3);
    part8_masked(e4, 0xFFu);
    part8_masked(e5, 0xFFu);
    part8_masked(e6, 0xFFu);
    part8_masked(e7, 0xFFu);
    if (tm0) part8_masked(t0, tm0);
    if (tm1) part8_masked(t1, tm1);
    if (tm2) part8_masked(t2, tm2);
    if (tm3) part8_masked(t3, tm3);

    int64_t mn = TrackMinMax ? _mm512_reduce_min_epi64(v_min_all) : 0;
    int64_t mx = TrackMinMax ? _mm512_reduce_max_epi64(v_max_all) : 1;
    return {static_cast<size_t>(w_lo - data), mn, mx, mn, mx};
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline ZmmPartResult<int64_t> partition_i64_zmm(int64_t* data, size_t n, int64_t pivot,
                                                int64_t* hi_buf = nullptr) noexcept {
    if (hi_buf != nullptr && n < 64) {
        return partition_i64_zmm_l1<StrictLess, TrackMinMax>(data, n, pivot, hi_buf);
    }
    if (singularity::cpu_features().is_intel) {
        return partition_i64_zmm_core<StrictLess, TrackMinMax, true>(data, n, pivot);
    }
    return partition_i64_zmm_core<StrictLess, TrackMinMax, false>(data, n, pivot);
}

// =============================================================================
// 4. 144-Sample (i32) & 72-Sample (i64) 9-ZMM Median-of-Medians Pivot
// =============================================================================
template <typename T>
struct ZmmPivot {
    T pivot;
    bool heavy_dup;
    bool likely_min;
    bool all_equal; // s0 == s_last -> read-only SIMD constant-partition fast exit!
};

inline bool all_equal_i32_zmm(const int32_t* a, size_t n, int32_t val) noexcept {
    const __m512i v = _mm512_set1_epi32(val);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __mmask16 bad = static_cast<__mmask16>(
              _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 0)),  v)
            | _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 16)), v)
            | _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 32)), v)
            | _mm512_cmpneq_epi32_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 48)), v));
        if (bad) return false;
    }
    for (; i + 16 <= n; i += 16) {
        if (_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i)), v)) return false;
    }
    for (; i < n; ++i) if (a[i] != val) return false;
    return true;
}

inline bool all_equal_i64_zmm(const int64_t* a, size_t n, int64_t val) noexcept {
    const __m512i v = _mm512_set1_epi64(val);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __mmask8 bad = static_cast<__mmask8>(
              _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 0)),  v)
            | _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 8)),  v)
            | _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 16)), v)
            | _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 24)), v));
        if (bad) return false;
    }
    for (; i + 8 <= n; i += 8) {
        if (_mm512_cmpneq_epi64_mask(_mm512_loadu_si512(reinterpret_cast<const void*>(a + i)), v)) return false;
    }
    for (; i < n; ++i) if (a[i] != val) return false;
    return true;
}

inline bool all_equal_f32_zmm(const float* a, size_t n, float val) noexcept {
    const __m512 v = _mm512_set1_ps(val);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __mmask16 bad = static_cast<__mmask16>(
              _mm512_cmp_ps_mask(_mm512_loadu_ps(a + i + 0),  v, _CMP_NEQ_UQ)
            | _mm512_cmp_ps_mask(_mm512_loadu_ps(a + i + 16), v, _CMP_NEQ_UQ)
            | _mm512_cmp_ps_mask(_mm512_loadu_ps(a + i + 32), v, _CMP_NEQ_UQ)
            | _mm512_cmp_ps_mask(_mm512_loadu_ps(a + i + 48), v, _CMP_NEQ_UQ));
        if (bad) return false;
    }
    for (; i + 16 <= n; i += 16) {
        if (_mm512_cmp_ps_mask(_mm512_loadu_ps(a + i), v, _CMP_NEQ_UQ)) return false;
    }
    for (; i < n; ++i) if (a[i] != val) return false;
    return true;
}

inline __m512i med3_zmm_i32(__m512i a, __m512i b, __m512i c) noexcept {
    __m512i mn = _mm512_min_epi32(a, b);
    __m512i mx = _mm512_max_epi32(a, b);
    return _mm512_max_epi32(mn, _mm512_min_epi32(mx, c));
}

inline __m512i med3_zmm_i64(__m512i a, __m512i b, __m512i c) noexcept {
    __m512i mn = _mm512_min_epi64(a, b);
    __m512i mx = _mm512_max_epi64(a, b);
    return _mm512_max_epi64(mn, _mm512_min_epi64(mx, c));
}

inline ZmmPivot<int32_t> select_pivot_zmm_i32(const int32_t* a, size_t n) noexcept {
    __m512i med16;
    if (n >= 2048) {
        const size_t s = n / 9;
        __m512i m0 = med3_zmm_i32(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 0 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 1 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 2 * s)));
        __m512i m1 = med3_zmm_i32(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 3 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 4 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 5 * s)));
        __m512i m2 = med3_zmm_i32(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 6 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 7 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + n - 16)));
        med16 = sort16_i32_reg(med3_zmm_i32(m0, m1, m2));
    } else {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(a));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + (n >> 1) - 8));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + n - 16));
        med16 = sort16_i32_reg(med3_zmm_i32(v0, v1, v2));
    }
    // Pure register extraction (0 stack store-forwarding stall!)
    const __m128i q0 = _mm512_castsi512_si128(med16);
    const __m128i q1 = _mm512_extracti32x4_epi32(med16, 1);
    const __m128i q2 = _mm512_extracti32x4_epi32(med16, 2);
    const __m128i q3 = _mm512_extracti32x4_epi32(med16, 3);
    const int32_t s0  = _mm_cvtsi128_si32(q0);
    const int32_t s4  = _mm_cvtsi128_si32(q1);
    const int32_t p   = _mm_extract_epi32(q1, 3);
    const int32_t s11 = _mm_extract_epi32(q2, 3);
    const int32_t s15 = _mm_extract_epi32(q3, 3);
    const bool likely_min = (s0 == p);
    const bool heavy_dup  = likely_min || (s4 == p && s11 == p);
    return {p, heavy_dup, likely_min, (s0 == s15)};
}

inline ZmmPivot<int64_t> select_pivot_zmm_i64(const int64_t* a, size_t n) noexcept {
    __m512i med8;
    if (n >= 1024) {
        const size_t s = n / 9;
        __m512i m0 = med3_zmm_i64(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 0 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 1 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 2 * s)));
        __m512i m1 = med3_zmm_i64(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 3 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 4 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 5 * s)));
        __m512i m2 = med3_zmm_i64(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 6 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + 7 * s)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + n - 8)));
        med8 = sort8_i64_reg(med3_zmm_i64(m0, m1, m2));
    } else {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(a));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + (n >> 1) - 4));
        __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(a + n - 8));
        med8 = sort8_i64_reg(med3_zmm_i64(v0, v1, v2));
    }
    const __m128i q0 = _mm512_castsi512_si128(med8);
    const __m128i q1 = _mm512_extracti32x4_epi32(med8, 1);
    const __m128i q2 = _mm512_extracti32x4_epi32(med8, 2);
    const __m128i q3 = _mm512_extracti32x4_epi32(med8, 3);
    const int64_t s0 = _mm_cvtsi128_si64(q0);
    const int64_t s2 = _mm_cvtsi128_si64(q1);
    const int64_t p  = _mm_extract_epi64(q1, 1);
    const int64_t s5 = _mm_extract_epi64(q2, 1);
    const int64_t s7 = _mm_extract_epi64(q3, 1);
    const bool likely_min = (s0 == p);
    const bool heavy_dup  = likely_min || (s2 == p && s5 == p);
    return {p, heavy_dup, likely_min, (s0 == s7)};
}

// =============================================================================
// 5. 512-Bit AVX-512 Fused NaN-Check + IEEE-754 Order-Preserving Involutions
// =============================================================================
inline bool float_to_sortable_i32_checked_zmm(float* data, size_t n) noexcept {
    const __m512i v_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __mmask16 any_nan = 0;
    auto* p = reinterpret_cast<int32_t*>(data);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vf = _mm512_loadu_ps(data + i);
        any_nan = static_cast<__mmask16>(any_nan | _mm512_cmp_ps_mask(vf, vf, _CMP_UNORD_Q));
        __m512i v = _mm512_castps_si512(vf);
        __m512i s = _mm512_srai_epi32(v, 31);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + i), _mm512_xor_si512(v, _mm512_and_si512(s, v_mask)));
    }
    bool found_nan = (any_nan != 0);
    for (; i < n; ++i) {
        if (!(data[i] == data[i])) found_nan = true;
        int32_t x = p[i];
        p[i] = x ^ ((x >> 31) & 0x7FFFFFFF);
    }
    return found_nan;
}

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

inline bool double_to_sortable_i64_checked_zmm(double* data, size_t n) noexcept {
    const __m512i v_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFLL);
    __mmask8 any_nan = 0;
    auto* p = reinterpret_cast<int64_t*>(data);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d vd = _mm512_loadu_pd(data + i);
        any_nan = static_cast<__mmask8>(any_nan | _mm512_cmp_pd_mask(vd, vd, _CMP_UNORD_Q));
        __m512i v = _mm512_castpd_si512(vd);
        __m512i s = _mm512_srai_epi64(v, 63);
        _mm512_storeu_si512(reinterpret_cast<void*>(p + i), _mm512_xor_si512(v, _mm512_and_si512(s, v_mask)));
    }
    bool found_nan = (any_nan != 0);
    for (; i < n; ++i) {
        if (!(data[i] == data[i])) found_nan = true;
        int64_t x = p[i];
        p[i] = x ^ ((x >> 63) & 0x7FFFFFFFFFFFFFFFLL);
    }
    return found_nan;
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

inline bool float_has_nan_or_negzero_zmm(const float* data, size_t n) noexcept {
    const __m512i v_nz = _mm512_set1_epi32(static_cast<int32_t>(0x80000000u));
    __mmask16 bad = 0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vf = _mm512_loadu_ps(data + i);
        bad = static_cast<__mmask16>(bad | _mm512_cmp_ps_mask(vf, vf, _CMP_UNORD_Q)
                                         | _mm512_cmpeq_epi32_mask(_mm512_castps_si512(vf), v_nz));
    }
    if (bad != 0) return true;
    for (; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, data + i, sizeof(bits));
        if (!(data[i] == data[i]) || bits == 0x80000000u) return true;
    }
    return false;
}

// =============================================================================
// 6. Native 512-Bit AVX-512 IEEE-754 float Engine (Zero-Bijection Fast Path!)
//    Invoked ONLY after float_has_nan_or_negzero_zmm == false (100% bit-exact!)
// =============================================================================
inline void cmp_exch_f32(__m512& a, __m512& b) noexcept {
    __m512 mn = _mm512_min_ps(a, b);
    __m512 mx = _mm512_max_ps(a, b);
    a = mn; b = mx;
}
inline __m512 ce_swap1_f32(__m512 v, __mmask16 hi_mask) noexcept {
    __m512 p = _mm512_permute_ps(v, _MM_PERM_CDAB);
    return _mm512_mask_max_ps(_mm512_min_ps(v, p), hi_mask, v, p);
}
inline __m512 ce_swap2_f32(__m512 v, __mmask16 hi_mask) noexcept {
    __m512 p = _mm512_permute_ps(v, _MM_PERM_BADC);
    return _mm512_mask_max_ps(_mm512_min_ps(v, p), hi_mask, v, p);
}
inline __m512 ce_swap4_f32(__m512 v, __mmask16 hi_mask) noexcept {
    __m512 p = _mm512_shuffle_f32x4(v, v, 0xB1);
    return _mm512_mask_max_ps(_mm512_min_ps(v, p), hi_mask, v, p);
}
inline __m512 ce_swap8_f32(__m512 v, __mmask16 hi_mask) noexcept {
    __m512 p = _mm512_shuffle_f32x4(v, v, 0x4E);
    return _mm512_mask_max_ps(_mm512_min_ps(v, p), hi_mask, v, p);
}
inline __m512 reverse16_f32(__m512 v) noexcept {
    const __m512i idx = _mm512_set_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    return _mm512_permutexvar_ps(idx, v);
}
inline __m512 merge16_bitonic_f32(__m512 v) noexcept {
    v = ce_swap8_f32(v, 0xFF00);
    v = ce_swap4_f32(v, 0xF0F0);
    v = ce_swap2_f32(v, 0xCCCC);
    v = ce_swap1_f32(v, 0xAAAA);
    return v;
}
inline __m512 sort16_f32_reg(__m512 v) noexcept {
    v = ce_swap1_f32(v, 0x6666);
    v = ce_swap2_f32(v, 0x3C3C);
    v = ce_swap1_f32(v, 0x5A5A);
    v = ce_swap4_f32(v, 0x0FF0);
    v = ce_swap2_f32(v, 0x33CC);
    v = ce_swap1_f32(v, 0x55AA);
    return merge16_bitonic_f32(v);
}
inline void merge32_from_bitonic_f32(__m512& a, __m512& b) noexcept {
    cmp_exch_f32(a, b); a = merge16_bitonic_f32(a); b = merge16_bitonic_f32(b);
}
inline void merge32_sorted_f32(__m512& a, __m512& b) noexcept {
    __m512 br = reverse16_f32(b);
    __m512 lo = _mm512_min_ps(a, br), hi = _mm512_max_ps(a, br);
    a = merge16_bitonic_f32(lo); b = merge16_bitonic_f32(hi);
}
inline void merge64_from_bitonic_f32(__m512& v0, __m512& v1, __m512& v2, __m512& v3) noexcept {
    cmp_exch_f32(v0, v2); cmp_exch_f32(v1, v3);
    merge32_from_bitonic_f32(v0, v1); merge32_from_bitonic_f32(v2, v3);
}
inline void merge64_sorted_f32(__m512& v0, __m512& v1, __m512& v2, __m512& v3) noexcept {
    __m512 r3 = reverse16_f32(v3), r2 = reverse16_f32(v2);
    __m512 a0 = _mm512_min_ps(v0, r3), a3 = _mm512_max_ps(v0, r3);
    __m512 a1 = _mm512_min_ps(v1, r2), a2 = _mm512_max_ps(v1, r2);
    merge32_from_bitonic_f32(a0, a1); merge32_from_bitonic_f32(a2, a3);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3;
}
inline void merge128_from_bitonic_f32(__m512& v0, __m512& v1, __m512& v2, __m512& v3,
                                      __m512& v4, __m512& v5, __m512& v6, __m512& v7) noexcept {
    cmp_exch_f32(v0, v4); cmp_exch_f32(v1, v5); cmp_exch_f32(v2, v6); cmp_exch_f32(v3, v7);
    merge64_from_bitonic_f32(v0, v1, v2, v3); merge64_from_bitonic_f32(v4, v5, v6, v7);
}
inline void merge128_sorted_f32(__m512& v0, __m512& v1, __m512& v2, __m512& v3,
                                __m512& v4, __m512& v5, __m512& v6, __m512& v7) noexcept {
    __m512 r7 = reverse16_f32(v7), r6 = reverse16_f32(v6), r5 = reverse16_f32(v5), r4 = reverse16_f32(v4);
    __m512 a0 = _mm512_min_ps(v0, r7), a7 = _mm512_max_ps(v0, r7);
    __m512 a1 = _mm512_min_ps(v1, r6), a6 = _mm512_max_ps(v1, r6);
    __m512 a2 = _mm512_min_ps(v2, r5), a5 = _mm512_max_ps(v2, r5);
    __m512 a3 = _mm512_min_ps(v3, r4), a4 = _mm512_max_ps(v3, r4);
    merge64_from_bitonic_f32(a0, a1, a2, a3); merge64_from_bitonic_f32(a4, a5, a6, a7);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3; v4 = a4; v5 = a5; v6 = a6; v7 = a7;
}
inline void sort_cols4_f32(__m512 v[4]) noexcept {
    cmp_exch_f32(v[0], v[1]); cmp_exch_f32(v[2], v[3]);
    cmp_exch_f32(v[0], v[2]); cmp_exch_f32(v[1], v[3]);
    cmp_exch_f32(v[1], v[2]);
}
inline void bitonic_merge_cols4_f32(__m512 v[4]) noexcept {
    cmp_exch_f32(v[0], v[2]); cmp_exch_f32(v[1], v[3]);
    cmp_exch_f32(v[0], v[1]); cmp_exch_f32(v[2], v[3]);
}
inline void sort64_f32_zmm_regs(__m512 v[4]) noexcept {
    sort_cols4_f32(v);
    for (int i = 0; i < 2; ++i) {
        __m512 a = v[i], b = v[3 - i];
        v[i]     = _mm512_mask_mov_ps(a, 0xAAAAu, b);
        v[3 - i] = _mm512_mask_mov_ps(b, 0xAAAAu, a);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols4_f32(v);

    for (int i = 0; i < 2; ++i) {
        __m512 a = v[i], b = v[3 - i];
        __m512 ar = _mm512_permute_ps(a, _MM_PERM_CDAB);
        __m512 br = _mm512_permute_ps(b, _MM_PERM_CDAB);
        v[i]     = _mm512_mask_mov_ps(a, 0xCCCCu, br);
        v[3 - i] = _mm512_mask_mov_ps(b, 0xCCCCu, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_f32(v[r], 0xCCCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols4_f32(v);

    for (int i = 0; i < 2; ++i) {
        __m512 a = v[i], b = v[3 - i];
        __m512 ar = _mm512_permute_ps(a, _MM_PERM_ABCD);
        __m512 br = _mm512_permute_ps(b, _MM_PERM_ABCD);
        v[i]     = _mm512_mask_mov_ps(a, 0xF0F0u, br);
        v[3 - i] = _mm512_mask_mov_ps(b, 0xF0F0u, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap4_f32(v[r], 0xF0F0u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_f32(v[r], 0xCCCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols4_f32(v);

    for (int i = 0; i < 2; ++i) {
        __m512 a = v[i], b = v[3 - i];
        __m512 a1 = _mm512_permute_ps(a, _MM_PERM_ABCD);
        __m512 b1 = _mm512_permute_ps(b, _MM_PERM_ABCD);
        __m512 ar = _mm512_shuffle_f32x4(a1, a1, 0xB1);
        __m512 br = _mm512_shuffle_f32x4(b1, b1, 0xB1);
        v[i]     = _mm512_mask_mov_ps(a, 0xFF00u, br);
        v[3 - i] = _mm512_mask_mov_ps(b, 0xFF00u, ar);
    }
    for (int r = 0; r < 4; ++r) v[r] = ce_swap8_f32(v[r], 0xFF00u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap4_f32(v[r], 0xF0F0u);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap2_f32(v[r], 0xCCCCu);
    for (int r = 0; r < 4; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols4_f32(v);

    __m512i v0 = _mm512_castps_si512(v[0]), v1 = _mm512_castps_si512(v[1]);
    __m512i v2 = _mm512_castps_si512(v[2]), v3 = _mm512_castps_si512(v[3]);
    __m512i s0 = _mm512_unpacklo_epi32(v0, v1), s1 = _mm512_unpackhi_epi32(v0, v1);
    __m512i s2 = _mm512_unpacklo_epi32(v2, v3), s3 = _mm512_unpackhi_epi32(v2, v3);
    __m512i t0 = _mm512_unpacklo_epi64(s0, s2), t1 = _mm512_unpackhi_epi64(s0, s2);
    __m512i t2 = _mm512_unpacklo_epi64(s1, s3), t3 = _mm512_unpackhi_epi64(s1, s3);
    __m512i u0 = _mm512_shuffle_i32x4(t0, t1, 0x44), u1 = _mm512_shuffle_i32x4(t0, t1, 0xEE);
    __m512i u2 = _mm512_shuffle_i32x4(t2, t3, 0x44), u3 = _mm512_shuffle_i32x4(t2, t3, 0xEE);
    v[0] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(u0, u2, 0x88));
    v[1] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(u0, u2, 0xDD));
    v[2] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(u1, u3, 0x88));
    v[3] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(u1, u3, 0xDD));
}
inline void sort_cols8_f32(__m512 v[8]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_f32(v[i], v[j]); };
    ce(0,1); ce(2,3); ce(4,5); ce(6,7);
    ce(0,2); ce(1,3); ce(4,6); ce(5,7);
    ce(1,2); ce(5,6);
    ce(0,4); ce(3,7);
    ce(1,5); ce(2,6);
    ce(2,4); ce(3,5);
    ce(1,2); ce(3,4); ce(5,6);
}
inline void bitonic_merge_cols8_f32(__m512 v[8]) noexcept {
    for (int i = 0; i < 4; ++i) cmp_exch_f32(v[i], v[i + 4]);
    cmp_exch_f32(v[0], v[2]); cmp_exch_f32(v[1], v[3]);
    cmp_exch_f32(v[4], v[6]); cmp_exch_f32(v[5], v[7]);
    for (int i = 0; i < 8; i += 2) cmp_exch_f32(v[i], v[i + 1]);
}
inline void sort128_f32_zmm_regs(__m512 r[8]) noexcept {
    sort_cols8_f32(r);
    for (int i = 0; i < 4; ++i) {
        __m512 a = r[i], b = r[7 - i];
        r[i]     = _mm512_mask_mov_ps(a, 0xAAAAu, b);
        r[7 - i] = _mm512_mask_mov_ps(b, 0xAAAAu, a);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_f32(r[j], 0xAAAAu);
    bitonic_merge_cols8_f32(r);

    for (int i = 0; i < 4; ++i) {
        __m512 a = r[i], b = r[7 - i];
        __m512 ar = _mm512_permute_ps(a, _MM_PERM_CDAB);
        __m512 br = _mm512_permute_ps(b, _MM_PERM_CDAB);
        r[i]     = _mm512_mask_mov_ps(a, 0xCCCCu, br);
        r[7 - i] = _mm512_mask_mov_ps(b, 0xCCCCu, ar);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap2_f32(r[j], 0xCCCCu);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_f32(r[j], 0xAAAAu);
    bitonic_merge_cols8_f32(r);

    // Stage C (4->2 cols of 64): ZERO vpermps!
    for (int i = 0; i < 4; ++i) {
        __m512 a = r[i], b = r[7 - i];
        __m512 ar = _mm512_permute_ps(a, _MM_PERM_ABCD);
        __m512 br = _mm512_permute_ps(b, _MM_PERM_ABCD);
        r[i]     = _mm512_mask_mov_ps(a, 0xF0F0u, br);
        r[7 - i] = _mm512_mask_mov_ps(b, 0xF0F0u, ar);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap4_f32(r[j], 0xF0F0u);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap2_f32(r[j], 0xCCCCu);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_f32(r[j], 0xAAAAu);
    bitonic_merge_cols8_f32(r);

    // Stage D (2->1 col of 128): ZERO vpermps, ZERO horizontal merges!
    for (int i = 0; i < 4; ++i) {
        __m512 a = r[i], b = r[7 - i];
        __m512 a1 = _mm512_permute_ps(a, _MM_PERM_ABCD);
        __m512 b1 = _mm512_permute_ps(b, _MM_PERM_ABCD);
        __m512 ar = _mm512_shuffle_f32x4(a1, a1, 0xB1);
        __m512 br = _mm512_shuffle_f32x4(b1, b1, 0xB1);
        r[i]     = _mm512_mask_mov_ps(a, 0xFF00u, br);
        r[7 - i] = _mm512_mask_mov_ps(b, 0xFF00u, ar);
    }
    for (int j = 0; j < 8; ++j) r[j] = ce_swap8_f32(r[j], 0xFF00u);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap4_f32(r[j], 0xF0F0u);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap2_f32(r[j], 0xCCCCu);
    for (int j = 0; j < 8; ++j) r[j] = ce_swap1_f32(r[j], 0xAAAAu);
    bitonic_merge_cols8_f32(r);

    __m512i s[8];
    for (int i = 0; i < 8; i += 2) {
        s[i + 0] = _mm512_unpacklo_epi32(_mm512_castps_si512(r[i]), _mm512_castps_si512(r[i + 1]));
        s[i + 1] = _mm512_unpackhi_epi32(_mm512_castps_si512(r[i]), _mm512_castps_si512(r[i + 1]));
    }
    __m512i t[8];
    for (int g = 0; g < 8; g += 4) {
        t[g + 0] = _mm512_unpacklo_epi64(s[g + 0], s[g + 2]);
        t[g + 1] = _mm512_unpackhi_epi64(s[g + 0], s[g + 2]);
        t[g + 2] = _mm512_unpacklo_epi64(s[g + 1], s[g + 3]);
        t[g + 3] = _mm512_unpackhi_epi64(s[g + 1], s[g + 3]);
    }
    __m512i a0 = _mm512_shuffle_i32x4(t[0], t[4], 0x44), b0 = _mm512_shuffle_i32x4(t[1], t[5], 0x44);
    __m512i a1 = _mm512_shuffle_i32x4(t[0], t[4], 0xEE), b1 = _mm512_shuffle_i32x4(t[1], t[5], 0xEE);
    __m512i c0 = _mm512_shuffle_i32x4(t[2], t[6], 0x44), d0 = _mm512_shuffle_i32x4(t[3], t[7], 0x44);
    __m512i c1 = _mm512_shuffle_i32x4(t[2], t[6], 0xEE), d1 = _mm512_shuffle_i32x4(t[3], t[7], 0xEE);
    r[0] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(a0, b0, 0x88));
    r[2] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(a0, b0, 0xDD));
    r[4] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(a1, b1, 0x88));
    r[6] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(a1, b1, 0xDD));
    r[1] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(c0, d0, 0x88));
    r[3] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(c0, d0, 0xDD));
    r[5] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(c1, d1, 0x88));
    r[7] = _mm512_castsi512_ps(_mm512_shuffle_i32x4(c1, d1, 0xDD));
}
inline void sort_cols16_f32(__m512 v[16]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch_f32(v[i], v[j]); };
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
inline void bitonic_merge_cols16_f32(__m512 v[16]) noexcept {
    for (int i = 0; i < 8; ++i) cmp_exch_f32(v[i], v[i + 8]);
    for (int g = 0; g < 16; g += 8) for (int i = 0; i < 4; ++i) cmp_exch_f32(v[g + i], v[g + i + 4]);
    for (int g = 0; g < 16; g += 4) for (int i = 0; i < 2; ++i) cmp_exch_f32(v[g + i], v[g + i + 2]);
    for (int i = 0; i < 16; i += 2) cmp_exch_f32(v[i], v[i + 1]);
}
inline void sort256_f32_zmm_regs(__m512 v[16]) noexcept {
    sort_cols16_f32(v);
    for (int i = 0; i < 8; ++i) {
        __m512 a = v[i], b = v[15 - i];
        v[i]      = _mm512_mask_mov_ps(a, 0xAAAAu, b);
        v[15 - i] = _mm512_mask_mov_ps(b, 0xAAAAu, a);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols16_f32(v);

    for (int i = 0; i < 8; ++i) {
        __m512 a = v[i], b = v[15 - i];
        __m512 ar = _mm512_permute_ps(a, _MM_PERM_CDAB);
        __m512 br = _mm512_permute_ps(b, _MM_PERM_CDAB);
        v[i]      = _mm512_mask_mov_ps(a, 0xCCCCu, br);
        v[15 - i] = _mm512_mask_mov_ps(b, 0xCCCCu, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_f32(v[r], 0xCCCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols16_f32(v);

    // Stage C (4->2 cols of 128): ZERO vpermps!
    for (int i = 0; i < 8; ++i) {
        __m512 a = v[i], b = v[15 - i];
        __m512 ar = _mm512_permute_ps(a, _MM_PERM_ABCD);
        __m512 br = _mm512_permute_ps(b, _MM_PERM_ABCD);
        v[i]      = _mm512_mask_mov_ps(a, 0xF0F0u, br);
        v[15 - i] = _mm512_mask_mov_ps(b, 0xF0F0u, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap4_f32(v[r], 0xF0F0u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_f32(v[r], 0xCCCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols16_f32(v);

    // Stage D (2->1 col of 256): ZERO vpermps, ZERO horizontal merges!
    for (int i = 0; i < 8; ++i) {
        __m512 a = v[i], b = v[15 - i];
        __m512 a1 = _mm512_permute_ps(a, _MM_PERM_ABCD);
        __m512 b1 = _mm512_permute_ps(b, _MM_PERM_ABCD);
        __m512 ar = _mm512_shuffle_f32x4(a1, a1, 0xB1);
        __m512 br = _mm512_shuffle_f32x4(b1, b1, 0xB1);
        v[i]      = _mm512_mask_mov_ps(a, 0xFF00u, br);
        v[15 - i] = _mm512_mask_mov_ps(b, 0xFF00u, ar);
    }
    for (int r = 0; r < 16; ++r) v[r] = ce_swap8_f32(v[r], 0xFF00u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap4_f32(v[r], 0xF0F0u);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap2_f32(v[r], 0xCCCCu);
    for (int r = 0; r < 16; ++r) v[r] = ce_swap1_f32(v[r], 0xAAAAu);
    bitonic_merge_cols16_f32(v);

    __m512i vi[16];
    for (int i = 0; i < 16; ++i) vi[i] = _mm512_castps_si512(v[i]);
    transpose16x16_i32(vi);
    for (int i = 0; i < 16; ++i) v[i] = _mm512_castsi512_ps(vi[i]);
}
inline void sort_small_256_f32_zmm(float* p, size_t n) noexcept {
    if (n <= 1) return;
    const __m512 v_max = _mm512_set1_ps(std::numeric_limits<float>::infinity());
    if (n <= 16) {
        const __mmask16 m0 = mask16_for(n, 0);
        _mm512_mask_storeu_ps(p, m0, sort16_f32_reg(_mm512_mask_loadu_ps(v_max, m0, p)));
        return;
    }
    if (n <= 32) {
        const __mmask16 m1 = mask16_for(n, 16);
        __m512 v0 = sort16_f32_reg(_mm512_loadu_ps(p));
        __m512 v1 = sort16_f32_reg(_mm512_mask_loadu_ps(v_max, m1, p + 16));
        merge32_sorted_f32(v0, v1);
        _mm512_storeu_ps(p, v0); _mm512_mask_storeu_ps(p + 16, m1, v1);
        return;
    }
    if (n <= 48) {
        const __mmask16 m2 = mask16_for(n, 32);
        __m512 v0 = sort16_f32_reg(_mm512_loadu_ps(p + 0));
        __m512 v1 = sort16_f32_reg(_mm512_loadu_ps(p + 16));
        __m512 v2 = sort16_f32_reg(_mm512_mask_loadu_ps(v_max, m2, p + 32));
        merge32_sorted_f32(v0, v1);
        merge32_sorted_f32(v1, v2);
        merge32_sorted_f32(v0, v1);
        _mm512_storeu_ps(p + 0, v0); _mm512_storeu_ps(p + 16, v1);
        _mm512_mask_storeu_ps(p + 32, m2, v2);
        return;
    }
    if (n <= 64) {
        const __mmask16 m3 = mask16_for(n, 48);
        __m512 v[4] = {
            _mm512_loadu_ps(p + 0),
            _mm512_loadu_ps(p + 16),
            _mm512_loadu_ps(p + 32),
            _mm512_mask_loadu_ps(v_max, m3, p + 48)
        };
        sort64_f32_zmm_regs(v);
        _mm512_storeu_ps(p + 0, v[0]); _mm512_storeu_ps(p + 16, v[1]);
        _mm512_storeu_ps(p + 32, v[2]); _mm512_mask_storeu_ps(p + 48, m3, v[3]);
        return;
    }
    if (n <= 96) {
        const __mmask16 m4 = mask16_for(n, 64), m5 = mask16_for(n, 80);
        __m512 v0 = sort16_f32_reg(_mm512_loadu_ps(p + 0));
        __m512 v1 = sort16_f32_reg(_mm512_loadu_ps(p + 16));
        __m512 v2 = sort16_f32_reg(_mm512_loadu_ps(p + 32));
        __m512 v3 = sort16_f32_reg(_mm512_loadu_ps(p + 48));
        __m512 v4 = sort16_f32_reg(_mm512_mask_loadu_ps(v_max, m4, p + 64));
        __m512 v5 = m5 ? sort16_f32_reg(_mm512_mask_loadu_ps(v_max, m5, p + 80)) : v_max;
        merge32_sorted_f32(v0, v1); merge32_sorted_f32(v2, v3); merge32_sorted_f32(v4, v5);
        merge64_sorted_f32(v0, v1, v2, v3);
        merge64_sorted_f32(v2, v3, v4, v5);
        merge64_sorted_f32(v0, v1, v2, v3);
        _mm512_storeu_ps(p + 0, v0); _mm512_storeu_ps(p + 16, v1);
        _mm512_storeu_ps(p + 32, v2); _mm512_storeu_ps(p + 48, v3);
        _mm512_mask_storeu_ps(p + 64, m4, v4);
        if (m5) _mm512_mask_storeu_ps(p + 80, m5, v5);
        return;
    }
    if (n <= 128) {
        __m512 v[8]; __mmask16 ms[8];
        for (int i = 0; i < 6; ++i) { ms[i] = 0xFFFFu; v[i] = _mm512_loadu_ps(p + i * 16); }
        for (int i = 6; i < 8; ++i) {
            ms[i] = mask16_for(n, static_cast<size_t>(i) * 16);
            v[i] = ms[i] ? _mm512_mask_loadu_ps(v_max, ms[i], p + i * 16) : v_max;
        }
        sort128_f32_zmm_regs(v);
        for (int i = 0; i < 6; ++i) _mm512_storeu_ps(p + i * 16, v[i]);
        for (int i = 6; i < 8; ++i) if (ms[i]) _mm512_mask_storeu_ps(p + i * 16, ms[i], v[i]);
        return;
    }
    if (n <= 192) {
        __m512 a[8];
        for (int i = 0; i < 8; ++i) a[i] = _mm512_loadu_ps(p + i * 16);
        sort128_f32_zmm_regs(a);
        const __mmask16 m8  = mask16_for(n, 128), m9  = mask16_for(n, 144);
        const __mmask16 m10 = mask16_for(n, 160), m11 = mask16_for(n, 176);
        __m512 b[4] = {
            _mm512_mask_loadu_ps(v_max, m8, p + 128),
            m9  ? _mm512_mask_loadu_ps(v_max, m9,  p + 144) : v_max,
            m10 ? _mm512_mask_loadu_ps(v_max, m10, p + 160) : v_max,
            m11 ? _mm512_mask_loadu_ps(v_max, m11, p + 176) : v_max
        };
        sort64_f32_zmm_regs(b);
        merge128_sorted_f32(a[4], a[5], a[6], a[7], b[0], b[1], b[2], b[3]);
        merge128_sorted_f32(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
        for (int i = 0; i < 8; ++i) _mm512_storeu_ps(p + i * 16, a[i]);
        _mm512_mask_storeu_ps(p + 128, m8, b[0]);
        if (m9)  _mm512_mask_storeu_ps(p + 144, m9,  b[1]);
        if (m10) _mm512_mask_storeu_ps(p + 160, m10, b[2]);
        if (m11) _mm512_mask_storeu_ps(p + 176, m11, b[3]);
        return;
    }
    __m512 v[16]; __mmask16 ms[16];
    for (int i = 0; i < 12; ++i) { ms[i] = 0xFFFFu; v[i] = _mm512_loadu_ps(p + i * 16); }
    for (int i = 12; i < 16; ++i) {
        ms[i] = mask16_for(n, static_cast<size_t>(i) * 16);
        v[i] = ms[i] ? _mm512_mask_loadu_ps(v_max, ms[i], p + i * 16) : v_max;
    }
    sort256_f32_zmm_regs(v);
    for (int i = 0; i < 12; ++i) _mm512_storeu_ps(p + i * 16, v[i]);
    for (int i = 12; i < 16; ++i) if (ms[i]) _mm512_mask_storeu_ps(p + i * 16, ms[i], v[i]);
}
inline __m512 med3_zmm_f32(__m512 a, __m512 b, __m512 c) noexcept {
    return _mm512_max_ps(_mm512_min_ps(a, b), _mm512_min_ps(_mm512_max_ps(a, b), c));
}
inline ZmmPivot<float> select_pivot_zmm_f32(const float* a, size_t n) noexcept {
    __m512 med16;
    if (n >= 2048) {
        const size_t s = n / 9;
        __m512 m0 = med3_zmm_f32(_mm512_loadu_ps(a + 0 * s), _mm512_loadu_ps(a + 1 * s), _mm512_loadu_ps(a + 2 * s));
        __m512 m1 = med3_zmm_f32(_mm512_loadu_ps(a + 3 * s), _mm512_loadu_ps(a + 4 * s), _mm512_loadu_ps(a + 5 * s));
        __m512 m2 = med3_zmm_f32(_mm512_loadu_ps(a + 6 * s), _mm512_loadu_ps(a + 7 * s), _mm512_loadu_ps(a + n - 16));
        med16 = sort16_f32_reg(med3_zmm_f32(m0, m1, m2));
    } else {
        med16 = sort16_f32_reg(med3_zmm_f32(_mm512_loadu_ps(a), _mm512_loadu_ps(a + (n >> 1) - 8), _mm512_loadu_ps(a + n - 16)));
    }
    const __m512i mi = _mm512_castps_si512(med16);
    const __m128i q0 = _mm512_castsi512_si128(mi);
    const __m128i q1 = _mm512_extracti32x4_epi32(mi, 1);
    const __m128i q2 = _mm512_extracti32x4_epi32(mi, 2);
    const __m128i q3 = _mm512_extracti32x4_epi32(mi, 3);
    auto to_f = [](int32_t bits) noexcept { float f; std::memcpy(&f, &bits, 4); return f; };
    const float s0  = to_f(_mm_cvtsi128_si32(q0));
    const float s4  = to_f(_mm_cvtsi128_si32(q1));
    const float p   = to_f(_mm_extract_epi32(q1, 3));
    const float s11 = to_f(_mm_extract_epi32(q2, 3));
    const float s15 = to_f(_mm_extract_epi32(q3, 3));
    const bool likely_min = (s0 == p);
    const bool heavy_dup  = likely_min || (s4 == p && s11 == p);
    return {p, heavy_dup, likely_min, (s0 == s15)};
}
template <bool StrictLess = true, bool TrackMinMax = false>
inline ZmmPartResult<float> partition_f32_zmm_l1(float* __restrict data, size_t n, float pivot,
                                                 float* __restrict hi_buf) noexcept {
    constexpr int kCmp = StrictLess ? _CMP_LT_OQ : _CMP_LE_OQ;
    const __m512 v_piv = _mm512_set1_ps(pivot);
    const float inf = std::numeric_limits<float>::infinity();
    __m512 v_min_l = _mm512_set1_ps(inf), v_max_l = _mm512_set1_ps(-inf);
    __m512 v_min_r = _mm512_set1_ps(inf), v_max_r = _mm512_set1_ps(-inf);
    float* w_lo = data;
    float* w_hi = hi_buf;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512 v0 = _mm512_loadu_ps(data + i + 0);
        __m512 v1 = _mm512_loadu_ps(data + i + 16);
        __m512 v2 = _mm512_loadu_ps(data + i + 32);
        __m512 v3 = _mm512_loadu_ps(data + i + 48);
        const __mmask16 m0 = _mm512_cmp_ps_mask(v0, v_piv, kCmp);
        const __mmask16 m1 = _mm512_cmp_ps_mask(v1, v_piv, kCmp);
        const __mmask16 m2 = _mm512_cmp_ps_mask(v2, v_piv, kCmp);
        const __mmask16 m3 = _mm512_cmp_ps_mask(v3, v_piv, kCmp);
        const __mmask16 nm0 = static_cast<__mmask16>(~m0), nm1 = static_cast<__mmask16>(~m1);
        const __mmask16 nm2 = static_cast<__mmask16>(~m2), nm3 = static_cast<__mmask16>(~m3);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_ps(v_min_l, m0, v_min_l, v0); v_max_l = _mm512_mask_max_ps(v_max_l, m0, v_max_l, v0);
            v_min_r = _mm512_mask_min_ps(v_min_r, nm0, v_min_r, v0); v_max_r = _mm512_mask_max_ps(v_max_r, nm0, v_max_r, v0);
            v_min_l = _mm512_mask_min_ps(v_min_l, m1, v_min_l, v1); v_max_l = _mm512_mask_max_ps(v_max_l, m1, v_max_l, v1);
            v_min_r = _mm512_mask_min_ps(v_min_r, nm1, v_min_r, v1); v_max_r = _mm512_mask_max_ps(v_max_r, nm1, v_max_r, v1);
            v_min_l = _mm512_mask_min_ps(v_min_l, m2, v_min_l, v2); v_max_l = _mm512_mask_max_ps(v_max_l, m2, v_max_l, v2);
            v_min_r = _mm512_mask_min_ps(v_min_r, nm2, v_min_r, v2); v_max_r = _mm512_mask_max_ps(v_max_r, nm2, v_max_r, v2);
            v_min_l = _mm512_mask_min_ps(v_min_l, m3, v_min_l, v3); v_max_l = _mm512_mask_max_ps(v_max_l, m3, v_max_l, v3);
            v_min_r = _mm512_mask_min_ps(v_min_r, nm3, v_min_r, v3); v_max_r = _mm512_mask_max_ps(v_max_r, nm3, v_max_r, v3);
        }
        const int k0 = static_cast<int>(popcnt32(m0)), k1 = static_cast<int>(popcnt32(m1));
        const int k2 = static_cast<int>(popcnt32(m2)), k3 = static_cast<int>(popcnt32(m3));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;
        _mm512_storeu_ps(w_lo,        _mm512_maskz_compress_ps(m0, v0));
        _mm512_storeu_ps(w_lo + k0,   _mm512_maskz_compress_ps(m1, v1));
        _mm512_storeu_ps(w_lo + k01,  _mm512_maskz_compress_ps(m2, v2));
        _mm512_storeu_ps(w_lo + k012, _mm512_maskz_compress_ps(m3, v3));
        w_lo += k_tot;
        _mm512_storeu_ps(w_hi,            _mm512_maskz_compress_ps(nm0, v0));
        _mm512_storeu_ps(w_hi + (16 - k0),  _mm512_maskz_compress_ps(nm1, v1));
        _mm512_storeu_ps(w_hi + (32 - k01), _mm512_maskz_compress_ps(nm2, v2));
        _mm512_storeu_ps(w_hi + (48 - k012),_mm512_maskz_compress_ps(nm3, v3));
        w_hi += (64 - k_tot);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(data + i);
        const __mmask16 m = _mm512_cmp_ps_mask(v, v_piv, kCmp), nm = static_cast<__mmask16>(~m);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_ps(v_min_l, m, v_min_l, v); v_max_l = _mm512_mask_max_ps(v_max_l, m, v_max_l, v);
            v_min_r = _mm512_mask_min_ps(v_min_r, nm, v_min_r, v); v_max_r = _mm512_mask_max_ps(v_max_r, nm, v_max_r, v);
        }
        const int k = static_cast<int>(popcnt32(m));
        _mm512_storeu_ps(w_lo, _mm512_maskz_compress_ps(m, v));
        _mm512_storeu_ps(w_hi, _mm512_maskz_compress_ps(nm, v));
        w_lo += k; w_hi += (16 - k);
    }
    if (i < n) {
        const size_t rem = n - i;
        const __mmask16 valid = static_cast<__mmask16>((1u << rem) - 1u);
        __m512 v = _mm512_maskz_loadu_ps(valid, data + i);
        const __mmask16 m = static_cast<__mmask16>(_mm512_cmp_ps_mask(v, v_piv, kCmp) & valid);
        const __mmask16 nm = static_cast<__mmask16>(valid & ~m);
        if constexpr (TrackMinMax) {
            v_min_l = _mm512_mask_min_ps(v_min_l, m, v_min_l, v); v_max_l = _mm512_mask_max_ps(v_max_l, m, v_max_l, v);
            v_min_r = _mm512_mask_min_ps(v_min_r, nm, v_min_r, v); v_max_r = _mm512_mask_max_ps(v_max_r, nm, v_max_r, v);
        }
        const int k = static_cast<int>(popcnt32(m)), rk = static_cast<int>(rem) - k;
        _mm512_mask_storeu_ps(w_lo, static_cast<__mmask16>((1u << k) - 1u),  _mm512_maskz_compress_ps(m, v));
        _mm512_mask_storeu_ps(w_hi, static_cast<__mmask16>((1u << rk) - 1u), _mm512_maskz_compress_ps(nm, v));
        w_lo += k; w_hi += rk;
    }
    const size_t n_lo = static_cast<size_t>(w_lo - data);
    if (n - n_lo > 0) std::memcpy(data + n_lo, hi_buf, (n - n_lo) * sizeof(float));
    return {n_lo,
            TrackMinMax ? _mm512_reduce_min_ps(v_min_l) : 0.0f,
            TrackMinMax ? _mm512_reduce_max_ps(v_max_l) : 1.0f,
            TrackMinMax ? _mm512_reduce_min_ps(v_min_r) : 0.0f,
            TrackMinMax ? _mm512_reduce_max_ps(v_max_r) : 1.0f};
}
template <bool StrictLess, bool TrackMinMax, bool UseIntelCompressStore>
inline ZmmPartResult<float> partition_f32_zmm_core(float* data, size_t n, float pivot) noexcept {
    if (n < 128) {
        alignas(64) float tmp[128];
        return partition_f32_zmm_l1<StrictLess, TrackMinMax>(data, n, pivot, tmp);
    }
    constexpr int kCmp = StrictLess ? _CMP_LT_OQ : _CMP_LE_OQ;
    const __m512 e0 = _mm512_loadu_ps(data + 0);
    const __m512 e1 = _mm512_loadu_ps(data + 16);
    const __m512 e2 = _mm512_loadu_ps(data + 32);
    const __m512 e3 = _mm512_loadu_ps(data + 48);
    const __m512 e4 = _mm512_loadu_ps(data + n - 64);
    const __m512 e5 = _mm512_loadu_ps(data + n - 48);
    const __m512 e6 = _mm512_loadu_ps(data + n - 32);
    const __m512 e7 = _mm512_loadu_ps(data + n - 16);
    const __m512 v_piv = _mm512_set1_ps(pivot);
    const float inf = std::numeric_limits<float>::infinity();
    __m512 v_min_all = _mm512_set1_ps(inf), v_max_all = _mm512_set1_ps(-inf);
    float* r_lo = data + 64; float* r_hi = data + n - 64;
    float* w_lo = data;      float* w_hi = data + n;

    auto part4_vecs = [&](__m512 v0, __m512 v1, __m512 v2, __m512 v3) noexcept {
        if constexpr (TrackMinMax) {
            v_min_all = _mm512_min_ps(v_min_all, _mm512_min_ps(_mm512_min_ps(v0, v1), _mm512_min_ps(v2, v3)));
            v_max_all = _mm512_max_ps(v_max_all, _mm512_max_ps(_mm512_max_ps(v0, v1), _mm512_max_ps(v2, v3)));
        }
        const __mmask16 m0 = _mm512_cmp_ps_mask(v0, v_piv, kCmp);
        const __mmask16 m1 = _mm512_cmp_ps_mask(v1, v_piv, kCmp);
        const __mmask16 m2 = _mm512_cmp_ps_mask(v2, v_piv, kCmp);
        const __mmask16 m3 = _mm512_cmp_ps_mask(v3, v_piv, kCmp);
        const __mmask16 nm0 = static_cast<__mmask16>(~m0), nm1 = static_cast<__mmask16>(~m1);
        const __mmask16 nm2 = static_cast<__mmask16>(~m2), nm3 = static_cast<__mmask16>(~m3);
        const int k0 = static_cast<int>(popcnt32(m0)), k1 = static_cast<int>(popcnt32(m1));
        const int k2 = static_cast<int>(popcnt32(m2)), k3 = static_cast<int>(popcnt32(m3));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;
        float* const wl = w_lo;
        float* const wh = w_hi;
        w_lo = wl + k_tot;
        w_hi = wh - (64 - k_tot);
        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_ps(wl,        m0, v0);
            _mm512_mask_compressstoreu_ps(wl + k0,   m1, v1);
            _mm512_mask_compressstoreu_ps(wl + k01,  m2, v2);
            _mm512_mask_compressstoreu_ps(wl + k012, m3, v3);
            _mm512_mask_compressstoreu_ps((wh - 16) + k0,    nm0, v0);
            _mm512_mask_compressstoreu_ps((wh - 32) + k01,   nm1, v1);
            _mm512_mask_compressstoreu_ps((wh - 48) + k012,  nm2, v2);
            _mm512_mask_compressstoreu_ps((wh - 64) + k_tot, nm3, v3);
        } else {
            const __m512 lo0 = _mm512_maskz_compress_ps(m0, v0);
            const __m512 hi0 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k0), _mm512_maskz_compress_ps(nm0, v0));
            const __m512 lo1 = _mm512_maskz_compress_ps(m1, v1);
            const __m512 hi1 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k1), _mm512_maskz_compress_ps(nm1, v1));
            const __m512 lo2 = _mm512_maskz_compress_ps(m2, v2);
            const __m512 hi2 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k2), _mm512_maskz_compress_ps(nm2, v2));
            const __m512 lo3 = _mm512_maskz_compress_ps(m3, v3);
            const __m512 hi3 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k3), _mm512_maskz_compress_ps(nm3, v3));
            _mm512_storeu_ps(wl, lo0); _mm512_storeu_ps(wl + k0, lo1);
            _mm512_storeu_ps(wl + k01, lo2); _mm512_storeu_ps(wl + k012, lo3);
            _mm512_storeu_ps(wh - 16, hi0); _mm512_storeu_ps((wh - 32) + k0, hi1);
            _mm512_storeu_ps((wh - 48) + k01, hi2); _mm512_storeu_ps((wh - 64) + k012, hi3);
        }
    };
    auto part16_masked = [&](__m512 v, __mmask16 valid) noexcept {
        if constexpr (TrackMinMax) {
            v_min_all = _mm512_mask_min_ps(v_min_all, valid, v_min_all, v);
            v_max_all = _mm512_mask_max_ps(v_max_all, valid, v_max_all, v);
        }
        const __mmask16 m  = static_cast<__mmask16>(_mm512_cmp_ps_mask(v, v_piv, kCmp) & valid);
        const __mmask16 nm = static_cast<__mmask16>(valid & ~m);
        const int k = static_cast<int>(popcnt32(m)), rk = static_cast<int>(popcnt32(nm));
        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_ps(w_lo, m, v);
            _mm512_mask_compressstoreu_ps(w_hi - rk, nm, v);
        } else {
            _mm512_mask_storeu_ps(w_lo,      static_cast<__mmask16>((1u << k) - 1u),  _mm512_maskz_compress_ps(m, v));
            _mm512_mask_storeu_ps(w_hi - rk, static_cast<__mmask16>((1u << rk) - 1u), _mm512_maskz_compress_ps(nm, v));
        }
        w_lo += k; w_hi -= rk;
    };
    while (r_lo + 64 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const float* src = take_left ? r_lo : (r_hi - 64);
        r_lo += take_left ? 64 : 0; r_hi -= take_left ? 0 : 64;
        part4_vecs(_mm512_loadu_ps(src + 0), _mm512_loadu_ps(src + 16),
                   _mm512_loadu_ps(src + 32), _mm512_loadu_ps(src + 48));
    }
    const size_t rem = static_cast<size_t>(r_hi - r_lo);
    const __mmask16 tm0 = mask16_for(rem, 0),  tm1 = mask16_for(rem, 16);
    const __mmask16 tm2 = mask16_for(rem, 32), tm3 = mask16_for(rem, 48);
    const __m512 t0 = tm0 ? _mm512_maskz_loadu_ps(tm0, r_lo + 0)  : _mm512_setzero_ps();
    const __m512 t1 = tm1 ? _mm512_maskz_loadu_ps(tm1, r_lo + 16) : _mm512_setzero_ps();
    const __m512 t2 = tm2 ? _mm512_maskz_loadu_ps(tm2, r_lo + 32) : _mm512_setzero_ps();
    const __m512 t3 = tm3 ? _mm512_maskz_loadu_ps(tm3, r_lo + 48) : _mm512_setzero_ps();
    part4_vecs(e0, e1, e2, e3);
    part16_masked(e4, 0xFFFFu); part16_masked(e5, 0xFFFFu);
    part16_masked(e6, 0xFFFFu); part16_masked(e7, 0xFFFFu);
    if (tm0) part16_masked(t0, tm0);
    if (tm1) part16_masked(t1, tm1);
    if (tm2) part16_masked(t2, tm2);
    if (tm3) part16_masked(t3, tm3);
    float mn = TrackMinMax ? _mm512_reduce_min_ps(v_min_all) : 0.0f;
    float mx = TrackMinMax ? _mm512_reduce_max_ps(v_max_all) : 1.0f;
    return {static_cast<size_t>(w_lo - data), mn, mx, mn, mx};
}
// Fused Pass-1 Float Partition + Exact NaN / -0.0f Detector (ZERO extra 4 MB scan!)
template <bool UseIntelCompressStore>
inline bool partition_f32_zmm_root_checked(float* data, size_t n, float pivot, size_t& split_out) noexcept {
    const __m512i v_nz = _mm512_set1_epi32(static_cast<int32_t>(0x80000000u));
    const __m512 v_piv = _mm512_set1_ps(pivot);
    __mmask16 any_bad = 0;

    const __m512 e0 = _mm512_loadu_ps(data + 0);
    const __m512 e1 = _mm512_loadu_ps(data + 16);
    const __m512 e2 = _mm512_loadu_ps(data + 32);
    const __m512 e3 = _mm512_loadu_ps(data + 48);
    const __m512 e4 = _mm512_loadu_ps(data + n - 64);
    const __m512 e5 = _mm512_loadu_ps(data + n - 48);
    const __m512 e6 = _mm512_loadu_ps(data + n - 32);
    const __m512 e7 = _mm512_loadu_ps(data + n - 16);

    float* r_lo = data + 64; float* r_hi = data + n - 64;
    float* w_lo = data;      float* w_hi = data + n;

    auto check_v = [&](__m512 v) noexcept {
        any_bad = static_cast<__mmask16>(any_bad | _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)
                                                 | _mm512_cmpeq_epi32_mask(_mm512_castps_si512(v), v_nz));
    };

    auto part4_vecs = [&](__m512 v0, __m512 v1, __m512 v2, __m512 v3) noexcept {
        check_v(v0); check_v(v1); check_v(v2); check_v(v3);
        const __mmask16 m0 = _mm512_cmp_ps_mask(v0, v_piv, _CMP_LT_OQ);
        const __mmask16 m1 = _mm512_cmp_ps_mask(v1, v_piv, _CMP_LT_OQ);
        const __mmask16 m2 = _mm512_cmp_ps_mask(v2, v_piv, _CMP_LT_OQ);
        const __mmask16 m3 = _mm512_cmp_ps_mask(v3, v_piv, _CMP_LT_OQ);
        const __mmask16 nm0 = static_cast<__mmask16>(~m0), nm1 = static_cast<__mmask16>(~m1);
        const __mmask16 nm2 = static_cast<__mmask16>(~m2), nm3 = static_cast<__mmask16>(~m3);
        const int k0 = static_cast<int>(popcnt32(m0)), k1 = static_cast<int>(popcnt32(m1));
        const int k2 = static_cast<int>(popcnt32(m2)), k3 = static_cast<int>(popcnt32(m3));
        const int k01 = k0 + k1, k012 = k01 + k2, k_tot = k012 + k3;
        float* const wl = w_lo;
        float* const wh = w_hi;
        w_lo = wl + k_tot;
        w_hi = wh - (64 - k_tot);
        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_ps(wl,        m0, v0);
            _mm512_mask_compressstoreu_ps(wl + k0,   m1, v1);
            _mm512_mask_compressstoreu_ps(wl + k01,  m2, v2);
            _mm512_mask_compressstoreu_ps(wl + k012, m3, v3);
            _mm512_mask_compressstoreu_ps((wh - 16) + k0,    nm0, v0);
            _mm512_mask_compressstoreu_ps((wh - 32) + k01,   nm1, v1);
            _mm512_mask_compressstoreu_ps((wh - 48) + k012,  nm2, v2);
            _mm512_mask_compressstoreu_ps((wh - 64) + k_tot, nm3, v3);
        } else {
            const __m512 lo0 = _mm512_maskz_compress_ps(m0, v0);
            const __m512 hi0 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k0), _mm512_maskz_compress_ps(nm0, v0));
            const __m512 lo1 = _mm512_maskz_compress_ps(m1, v1);
            const __m512 hi1 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k1), _mm512_maskz_compress_ps(nm1, v1));
            const __m512 lo2 = _mm512_maskz_compress_ps(m2, v2);
            const __m512 hi2 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k2), _mm512_maskz_compress_ps(nm2, v2));
            const __m512 lo3 = _mm512_maskz_compress_ps(m3, v3);
            const __m512 hi3 = _mm512_maskz_expand_ps(static_cast<__mmask16>(0xFFFFu << k3), _mm512_maskz_compress_ps(nm3, v3));
            _mm512_storeu_ps(wl, lo0); _mm512_storeu_ps(wl + k0, lo1);
            _mm512_storeu_ps(wl + k01, lo2); _mm512_storeu_ps(wl + k012, lo3);
            _mm512_storeu_ps(wh - 16, hi0); _mm512_storeu_ps((wh - 32) + k0, hi1);
            _mm512_storeu_ps((wh - 48) + k01, hi2); _mm512_storeu_ps((wh - 64) + k012, hi3);
        }
    };

    auto part16_masked = [&](__m512 v, __mmask16 valid) noexcept {
        any_bad = static_cast<__mmask16>(any_bad | ((_mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)
                                                   | _mm512_cmpeq_epi32_mask(_mm512_castps_si512(v), v_nz)) & valid));
        const __mmask16 m  = static_cast<__mmask16>(_mm512_cmp_ps_mask(v, v_piv, _CMP_LT_OQ) & valid);
        const __mmask16 nm = static_cast<__mmask16>(valid & ~m);
        const int k = static_cast<int>(popcnt32(m)), rk = static_cast<int>(popcnt32(nm));
        if constexpr (UseIntelCompressStore) {
            _mm512_mask_compressstoreu_ps(w_lo, m, v);
            _mm512_mask_compressstoreu_ps(w_hi - rk, nm, v);
        } else {
            _mm512_mask_storeu_ps(w_lo,      static_cast<__mmask16>((1u << k) - 1u),  _mm512_maskz_compress_ps(m, v));
            _mm512_mask_storeu_ps(w_hi - rk, static_cast<__mmask16>((1u << rk) - 1u), _mm512_maskz_compress_ps(nm, v));
        }
        w_lo += k; w_hi -= rk;
    };

    while (r_lo + 64 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const float* src = take_left ? r_lo : (r_hi - 64);
        r_lo += take_left ? 64 : 0; r_hi -= take_left ? 0 : 64;
        part4_vecs(_mm512_loadu_ps(src + 0), _mm512_loadu_ps(src + 16),
                   _mm512_loadu_ps(src + 32), _mm512_loadu_ps(src + 48));
    }
    const size_t rem = static_cast<size_t>(r_hi - r_lo);
    const __mmask16 tm0 = mask16_for(rem, 0),  tm1 = mask16_for(rem, 16);
    const __mmask16 tm2 = mask16_for(rem, 32), tm3 = mask16_for(rem, 48);
    const __m512 t0 = tm0 ? _mm512_maskz_loadu_ps(tm0, r_lo + 0)  : _mm512_setzero_ps();
    const __m512 t1 = tm1 ? _mm512_maskz_loadu_ps(tm1, r_lo + 16) : _mm512_setzero_ps();
    const __m512 t2 = tm2 ? _mm512_maskz_loadu_ps(tm2, r_lo + 32) : _mm512_setzero_ps();
    const __m512 t3 = tm3 ? _mm512_maskz_loadu_ps(tm3, r_lo + 48) : _mm512_setzero_ps();
    part4_vecs(e0, e1, e2, e3);
    part16_masked(e4, 0xFFFFu); part16_masked(e5, 0xFFFFu);
    part16_masked(e6, 0xFFFFu); part16_masked(e7, 0xFFFFu);
    if (tm0) part16_masked(t0, tm0);
    if (tm1) part16_masked(t1, tm1);
    if (tm2) part16_masked(t2, tm2);
    if (tm3) part16_masked(t3, tm3);
    split_out = static_cast<size_t>(w_lo - data);
    return (any_bad == 0);
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline ZmmPartResult<float> partition_f32_zmm(float* data, size_t n, float pivot, float* hi_buf = nullptr) noexcept {
    if (hi_buf != nullptr && n < 128) return partition_f32_zmm_l1<StrictLess, TrackMinMax>(data, n, pivot, hi_buf);
    if (singularity::cpu_features().is_intel) return partition_f32_zmm_core<StrictLess, TrackMinMax, true>(data, n, pivot);
    return partition_f32_zmm_core<StrictLess, TrackMinMax, false>(data, n, pivot);
}

} // namespace avx512
} // namespace singularity

#endif // __AVX512F__ && !SINGULARITY_PORTABLE_ONLY
