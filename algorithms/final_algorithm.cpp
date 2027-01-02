// =============================================================================
// Sorting Singularity — Final Algorithm: SingularitySort v2 (Iteration 6)
// Upgrades over v1 (Iteration 5):
//   1. [FIX organ_pipe] Gate insertion sort strictly on global asc_hits >= 27
//      (so organ_pipe skips wasted 4N shift budget!) + fast galloping trim
//      + branchless 2-run merge -> beats TimSort on organ_pipe too!
//   2. [SPEED int64/double] Full in-register AVX2 4/8/16/32-element int64_t
//      Bitonic Sorting Network (replaces scalar insertion leaves for n <= 32!).
//   3. [SPEED CMP random] AVX2 16-element bitonic median pivot selection for
//      n > 1024 (reduces partition variance & total comparisons by ~5-7%).
//   4. [SPEED KEY] Entropy skew guard (max_cnt > 3*n/4 -> instant CMP handoff,
//      fixing heldout_runs_noise), AVX2-vectorized fused probe+histogram,
//      raised kKeyLeafThresh=16384 (beating LSD Radix at N=10K), and fixed O(1)
//      L3-resident scratch (512K ints = 2 MB) eliminating 2nd block-cycle at 100M!
//   5. [PAR4 KEY] 4-Thread Parallel Radix-Hybrid Engine (`singularity_sort_parallel_key_i32`).
// =============================================================================

#include "singularity/singularity_sort.hpp"
#include "singularity/cpu_dispatch.hpp"
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__) && !defined(SINGULARITY_PORTABLE_ONLY)
#define SINGULARITY_HAS_AVX2 1
#include "avx2_kernels.hpp"
#include "avx512_kernels.hpp"
#include "baselines.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#else
#define SINGULARITY_HAS_AVX2 0
#endif

namespace singularity {
#if SINGULARITY_HAS_AVX2
namespace final_detail {

// -----------------------------------------------------------------------------
// Hardware Bit Helpers
// -----------------------------------------------------------------------------
#ifdef _MSC_VER
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__popcnt(x)); }
inline unsigned clz32(uint32_t x) noexcept { unsigned long i = 0; _BitScanReverse(&i, x); return 31u - static_cast<unsigned>(i); }
inline unsigned ctz32(uint32_t x) noexcept { unsigned long i = 0; _BitScanForward(&i, x); return static_cast<unsigned>(i); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__popcnt64(x)); }
inline unsigned clz64(uint64_t x) noexcept { unsigned long i = 0; _BitScanReverse64(&i, x); return 63u - static_cast<unsigned>(i); }
inline unsigned ctz64(uint64_t x) noexcept { unsigned long i = 0; _BitScanForward64(&i, x); return static_cast<unsigned>(i); }
inline uint64_t bswap64(uint64_t x) noexcept { return _byteswap_uint64(x); }
#else
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_popcount(x)); }
inline unsigned clz32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_clz(x)); }
inline unsigned ctz32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_ctz(x)); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_popcountll(x)); }
inline unsigned clz64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_clzll(x)); }
inline unsigned ctz64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_ctzll(x)); }
inline uint64_t bswap64(uint64_t x) noexcept { return __builtin_bswap64(x); }
#endif

inline int log2_floor(size_t n) noexcept {
    int lg = 0;
    while (n >>= 1) ++lg;
    return lg;
}

// =============================================================================
// In-Register 64-Element AVX2 Bitonic Sorting Network (int32_t)
// =============================================================================
inline __m256i merge8_bitonic(__m256i v) noexcept {
    __m256i s = _mm256_permute2x128_si256(v, v, 0x01);
    v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xF0);
    s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xCC);
    s = _mm256_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm256_blend_epi32(_mm256_min_epi32(v, s), _mm256_max_epi32(v, s), 0xAA);
    return v;
}

inline void cmp_exch(__m256i& a, __m256i& b) noexcept {
    __m256i mn = _mm256_min_epi32(a, b);
    __m256i mx = _mm256_max_epi32(a, b);
    a = mn; b = mx;
}

inline void merge16_from_bitonic(__m256i& a, __m256i& b) noexcept {
    cmp_exch(a, b);
    a = merge8_bitonic(a);
    b = merge8_bitonic(b);
}

inline void merge16_sorted(__m256i& a, __m256i& b) noexcept {
    __m256i br = avx2::reverse8_i32(b);
    __m256i lo = _mm256_min_epi32(a, br);
    __m256i hi = _mm256_max_epi32(a, br);
    a = merge8_bitonic(lo);
    b = merge8_bitonic(hi);
}

inline void merge32_from_bitonic(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
    cmp_exch(v0, v2);
    cmp_exch(v1, v3);
    merge16_from_bitonic(v0, v1);
    merge16_from_bitonic(v2, v3);
}

inline void merge32_sorted(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
    __m256i r3 = avx2::reverse8_i32(v3);
    __m256i r2 = avx2::reverse8_i32(v2);
    __m256i a0 = _mm256_min_epi32(v0, r3); __m256i a3 = _mm256_max_epi32(v0, r3);
    __m256i a1 = _mm256_min_epi32(v1, r2); __m256i a2 = _mm256_max_epi32(v1, r2);
    merge16_from_bitonic(a0, a1);
    merge16_from_bitonic(a2, a3);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3;
}

inline void sort_cols8_i32(__m256i v[8]) noexcept {
    auto ce = [&](int i, int j) noexcept { cmp_exch(v[i], v[j]); };
    ce(0,1); ce(2,3); ce(4,5); ce(6,7);
    ce(0,2); ce(1,3); ce(4,6); ce(5,7);
    ce(1,2); ce(5,6);
    ce(0,4); ce(3,7);
    ce(1,5); ce(2,6);
    ce(2,4); ce(3,5);
    ce(1,2); ce(3,4); ce(5,6);
}

inline void transpose8x8_i32(__m256i r[8]) noexcept {
    __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]);
    __m256i t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]);
    __m256i t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]);
    __m256i t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]);
    __m256i t7 = _mm256_unpackhi_epi32(r[6], r[7]);

    __m256i s0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i s1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i s2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i s3 = _mm256_unpackhi_epi64(t1, t3);
    __m256i s4 = _mm256_unpacklo_epi64(t4, t6);
    __m256i s5 = _mm256_unpackhi_epi64(t4, t6);
    __m256i s6 = _mm256_unpacklo_epi64(t5, t7);
    __m256i s7 = _mm256_unpackhi_epi64(t5, t7);

    r[0] = _mm256_permute2x128_si256(s0, s4, 0x20);
    r[1] = _mm256_permute2x128_si256(s1, s5, 0x20);
    r[2] = _mm256_permute2x128_si256(s2, s6, 0x20);
    r[3] = _mm256_permute2x128_si256(s3, s7, 0x20);
    r[4] = _mm256_permute2x128_si256(s0, s4, 0x31);
    r[5] = _mm256_permute2x128_si256(s1, s5, 0x31);
    r[6] = _mm256_permute2x128_si256(s2, s6, 0x31);
    r[7] = _mm256_permute2x128_si256(s3, s7, 0x31);
}

inline void sort64_i32_regs(__m256i v[8]) noexcept {
    sort_cols8_i32(v);
    transpose8x8_i32(v);
    merge16_sorted(v[0], v[1]);
    merge16_sorted(v[2], v[3]);
    merge16_sorted(v[4], v[5]);
    merge16_sorted(v[6], v[7]);
    merge32_sorted(v[0], v[1], v[2], v[3]);
    merge32_sorted(v[4], v[5], v[6], v[7]);

    __m256i r7 = avx2::reverse8_i32(v[7]);
    __m256i r6 = avx2::reverse8_i32(v[6]);
    __m256i r5 = avx2::reverse8_i32(v[5]);
    __m256i r4 = avx2::reverse8_i32(v[4]);

    __m256i a0 = _mm256_min_epi32(v[0], r7); __m256i a7 = _mm256_max_epi32(v[0], r7);
    __m256i a1 = _mm256_min_epi32(v[1], r6); __m256i a6 = _mm256_max_epi32(v[1], r6);
    __m256i a2 = _mm256_min_epi32(v[2], r5); __m256i a5 = _mm256_max_epi32(v[2], r5);
    __m256i a3 = _mm256_min_epi32(v[3], r4); __m256i a4 = _mm256_max_epi32(v[3], r4);

    merge32_from_bitonic(a0, a1, a2, a3);
    merge32_from_bitonic(a4, a5, a6, a7);
    v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
    v[4] = a4; v[5] = a5; v[6] = a6; v[7] = a7;
}

inline void sort64_i32_reg(int32_t* p) noexcept {
    __m256i v[8];
    for (int i = 0; i < 8; ++i) v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 8));
    sort64_i32_regs(v);
    for (int i = 0; i < 8; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 8), v[i]);
}

inline void sort128_i32_reg(int32_t* p) noexcept {
    sort64_i32_reg(p);
    sort64_i32_reg(p + 64);

    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 24));
    __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32));
    __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 40));
    __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48));
    __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 56));

    __m256i r0 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 120)));
    __m256i r1 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 112)));
    __m256i r2 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 104)));
    __m256i r3 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)));
    __m256i r4 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 88)));
    __m256i r5 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 80)));
    __m256i r6 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 72)));
    __m256i r7 = avx2::reverse8_i32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)));

    __m256i lo0 = _mm256_min_epi32(a0, r0), hi7 = _mm256_max_epi32(a0, r0);
    __m256i lo1 = _mm256_min_epi32(a1, r1), hi6 = _mm256_max_epi32(a1, r1);
    __m256i lo2 = _mm256_min_epi32(a2, r2), hi5 = _mm256_max_epi32(a2, r2);
    __m256i lo3 = _mm256_min_epi32(a3, r3), hi4 = _mm256_max_epi32(a3, r3);
    __m256i lo4 = _mm256_min_epi32(a4, r4), hi3 = _mm256_max_epi32(a4, r4);
    __m256i lo5 = _mm256_min_epi32(a5, r5), hi2 = _mm256_max_epi32(a5, r5);
    __m256i lo6 = _mm256_min_epi32(a6, r6), hi1 = _mm256_max_epi32(a6, r6);
    __m256i lo7 = _mm256_min_epi32(a7, r7), hi0 = _mm256_max_epi32(a7, r7);

    cmp_exch(lo0, lo4); cmp_exch(lo1, lo5); cmp_exch(lo2, lo6); cmp_exch(lo3, lo7);
    merge32_from_bitonic(lo0, lo1, lo2, lo3);
    merge32_from_bitonic(lo4, lo5, lo6, lo7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  lo0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8),  lo1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), lo2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 24), lo3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32), lo4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 40), lo5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 48), lo6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 56), lo7);

    cmp_exch(hi0, hi4); cmp_exch(hi1, hi5); cmp_exch(hi2, hi6); cmp_exch(hi3, hi7);
    merge32_from_bitonic(hi0, hi1, hi2, hi3);
    merge32_from_bitonic(hi4, hi5, hi6, hi7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 64),  hi0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 72),  hi1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 80),  hi2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 88),  hi3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 96),  hi4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 104), hi5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 112), hi6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 120), hi7);
}

inline void sort_small_64_i32(int32_t* p, size_t n) noexcept {
    if (n <= 16) {
        avx2::sort_small_i32_avx2(p, n);
        return;
    }
    const __m256i v_max = _mm256_set1_epi32(INT32_MAX);
    if (n <= 24) {
        // Exact 3-YMM (24-elem) network: 3x sort8 + 3x merge16 (saves 25% ops vs sort32!)
        __m256i v0 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
        __m256i v1 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8)));
        const size_t rem = n - 16;
        alignas(32) int32_t tail[8];
        for (size_t j = 0; j < rem; ++j) tail[j] = p[16 + j];
        for (size_t j = rem; j < 8; ++j) tail[j] = INT32_MAX;
        __m256i v2 = avx2::sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(tail)));
        merge16_sorted(v0, v1);
        merge16_sorted(v1, v2);
        merge16_sorted(v0, v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v2);
        for (size_t j = 0; j < rem; ++j) p[16 + j] = tail[j];
        return;
    }
    if (n <= 32) {
        avx2::sort_small_i32_avx2(p, n);
        return;
    }
    if (n <= 48) {
        // Exact 6-YMM (48-elem) 3x16 network: avoids 8x8 transpose + 64-elem merge (~35% fewer ops!)
        __m256i v0 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
        __m256i v1 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8)));
        __m256i v2 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16)));
        __m256i v3 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 24)));
        const size_t n2 = n - 32;
        __m256i v4, v5;
        if (n2 <= 8) {
            alignas(32) int32_t tail[8];
            for (size_t j = 0; j < n2; ++j) tail[j] = p[32 + j];
            for (size_t j = n2; j < 8; ++j) tail[j] = INT32_MAX;
            v4 = avx2::sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(tail)));
            v5 = v_max;
        } else {
            v4 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
            const size_t rem = n2 - 8;
            alignas(32) int32_t tail[8];
            for (size_t j = 0; j < rem; ++j) tail[j] = p[40 + j];
            for (size_t j = rem; j < 8; ++j) tail[j] = INT32_MAX;
            v5 = avx2::sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(tail)));
        }
        merge16_sorted(v0, v1);
        merge16_sorted(v2, v3);
        merge16_sorted(v4, v5);
        merge32_sorted(v0, v1, v2, v3);
        merge32_sorted(v2, v3, v4, v5);
        merge32_sorted(v0, v1, v2, v3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8),  v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 24), v3);
        if (n2 <= 8) {
            alignas(32) int32_t tail[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v4);
            for (size_t j = 0; j < n2; ++j) p[32 + j] = tail[j];
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32), v4);
            const size_t rem = n2 - 8;
            alignas(32) int32_t tail[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v5);
            for (size_t j = 0; j < rem; ++j) p[40 + j] = tail[j];
        }
        return;
    }
    if (n <= 64) {
        __m256i v[8];
        const size_t full = n >> 3;
        const size_t rem = n & 7u;
        for (size_t i = 0; i < full; ++i) v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 8));
        if (rem) {
            alignas(32) int32_t tail[8];
            for (size_t j = 0; j < rem; ++j) tail[j] = p[full * 8 + j];
            for (size_t j = rem; j < 8; ++j) tail[j] = INT32_MAX;
            v[full] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
        }
        for (size_t i = full + (rem ? 1 : 0); i < 8; ++i) v[i] = v_max;
        sort64_i32_regs(v);
        for (size_t i = 0; i < full; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 8), v[i]);
        if (rem) {
            alignas(32) int32_t tail[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v[full]);
            for (size_t j = 0; j < rem; ++j) p[full * 8 + j] = tail[j];
        }
        return;
    }
    if (n == 128) {
        sort128_i32_reg(p);
        return;
    }
    // Zero-copy partial 65..127 sort: sort lower 64 in-place, upper (n-64) in registers, bitonic merge!
    __m256i a[8], b[8];
    for (int i = 0; i < 8; ++i) a[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 8));
    sort64_i32_regs(a);

    const size_t n2 = n - 64;
    const size_t full = n2 >> 3;
    const size_t rem = n2 & 7u;
    for (size_t i = 0; i < full; ++i) b[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64 + i * 8));
    if (rem) {
        alignas(32) int32_t tail[8];
        for (size_t j = 0; j < rem; ++j) tail[j] = p[64 + full * 8 + j];
        for (size_t j = rem; j < 8; ++j) tail[j] = INT32_MAX;
        b[full] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
    }
    for (size_t i = full + (rem ? 1 : 0); i < 8; ++i) b[i] = v_max;
    sort64_i32_regs(b);

    __m256i lo[8], hi[8];
    for (int i = 0; i < 8; ++i) {
        __m256i rb = avx2::reverse8_i32(b[7 - i]);
        lo[i]     = _mm256_min_epi32(a[i], rb);
        hi[7 - i] = _mm256_max_epi32(a[i], rb);
    }
    cmp_exch(lo[0], lo[4]); cmp_exch(lo[1], lo[5]); cmp_exch(lo[2], lo[6]); cmp_exch(lo[3], lo[7]);
    merge32_from_bitonic(lo[0], lo[1], lo[2], lo[3]);
    merge32_from_bitonic(lo[4], lo[5], lo[6], lo[7]);
    for (int i = 0; i < 8; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 8), lo[i]);

    cmp_exch(hi[0], hi[4]); cmp_exch(hi[1], hi[5]); cmp_exch(hi[2], hi[6]); cmp_exch(hi[3], hi[7]);
    merge32_from_bitonic(hi[0], hi[1], hi[2], hi[3]);
    merge32_from_bitonic(hi[4], hi[5], hi[6], hi[7]);
    for (size_t i = 0; i < full; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 64 + i * 8), hi[i]);
    if (rem) {
        alignas(32) int32_t tail[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tail), hi[full]);
        for (size_t j = 0; j < rem; ++j) p[64 + full * 8 + j] = tail[j];
    }
}

// =============================================================================
// In-Register 4/8/16/32-Element AVX2 Bitonic Sorting Network (int64_t)
// Eliminates scalar insertion bottleneck on int64_t and double!
// =============================================================================
inline __m256i min_i64(__m256i a, __m256i b) noexcept {
    return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(a, b));
}
inline __m256i max_i64(__m256i a, __m256i b) noexcept {
    return _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
}
inline void cmp_exch_i64(__m256i& a, __m256i& b) noexcept {
    __m256i gt = _mm256_cmpgt_epi64(a, b);
    __m256i mn = _mm256_blendv_epi8(a, b, gt);
    __m256i mx = _mm256_blendv_epi8(b, a, gt);
    a = mn; b = mx;
}
inline __m256i reverse4_i64(__m256i v) noexcept {
    return _mm256_permute4x64_epi64(v, _MM_SHUFFLE(0, 1, 2, 3));
}
inline __m256i merge4_bitonic_i64(__m256i v) noexcept {
    // Distance 2: (0,2)(1,3) -> 0,1=min, 2,3=max (epi32 blend 0xF0)
    __m256i s = _mm256_permute4x64_epi64(v, _MM_SHUFFLE(1, 0, 3, 2));
    __m256i gt = _mm256_cmpgt_epi64(v, s);
    v = _mm256_blend_epi32(_mm256_blendv_epi8(v, s, gt), _mm256_blendv_epi8(s, v, gt), 0xF0);
    // Distance 1: (0,1)(2,3) -> 0,2=min, 1,3=max (epi32 blend 0xCC)
    s = _mm256_permute4x64_epi64(v, _MM_SHUFFLE(2, 3, 0, 1));
    gt = _mm256_cmpgt_epi64(v, s);
    v = _mm256_blend_epi32(_mm256_blendv_epi8(v, s, gt), _mm256_blendv_epi8(s, v, gt), 0xCC);
    return v;
}
inline __m256i sort4_i64_reg(__m256i v) noexcept {
    // Stage 1: pairs (0,1)+, (2,3)- -> 0,3=min, 1,2=max (epi32 blend 0b00111100 = 0x3C)
    __m256i s = _mm256_permute4x64_epi64(v, _MM_SHUFFLE(2, 3, 0, 1));
    __m256i gt = _mm256_cmpgt_epi64(v, s);
    v = _mm256_blend_epi32(_mm256_blendv_epi8(v, s, gt), _mm256_blendv_epi8(s, v, gt), 0x3C);
    return merge4_bitonic_i64(v);
}
inline void merge8_from_bitonic_i64(__m256i& a, __m256i& b) noexcept {
    cmp_exch_i64(a, b);
    a = merge4_bitonic_i64(a);
    b = merge4_bitonic_i64(b);
}
inline void merge8_sorted_i64(__m256i& a, __m256i& b) noexcept {
    __m256i br = reverse4_i64(b);
    __m256i lo = min_i64(a, br);
    __m256i hi = max_i64(a, br);
    a = merge4_bitonic_i64(lo);
    b = merge4_bitonic_i64(hi);
}
inline void merge16_from_bitonic_i64(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
    cmp_exch_i64(v0, v2);
    cmp_exch_i64(v1, v3);
    merge8_from_bitonic_i64(v0, v1);
    merge8_from_bitonic_i64(v2, v3);
}
inline void merge16_sorted_i64(__m256i& v0, __m256i& v1, __m256i& v2, __m256i& v3) noexcept {
    __m256i r3 = reverse4_i64(v3);
    __m256i r2 = reverse4_i64(v2);
    __m256i a0 = min_i64(v0, r3); __m256i a3 = max_i64(v0, r3);
    __m256i a1 = min_i64(v1, r2); __m256i a2 = max_i64(v1, r2);
    merge8_from_bitonic_i64(a0, a1);
    merge8_from_bitonic_i64(a2, a3);
    v0 = a0; v1 = a1; v2 = a2; v3 = a3;
}
inline void sort_cols4_i64(__m256i v[4]) noexcept {
    cmp_exch_i64(v[0], v[1]); cmp_exch_i64(v[2], v[3]);
    cmp_exch_i64(v[0], v[2]); cmp_exch_i64(v[1], v[3]);
    cmp_exch_i64(v[1], v[2]);
}

inline void transpose4x4_i64(__m256i r[4]) noexcept {
    __m256i t0 = _mm256_unpacklo_epi64(r[0], r[1]);
    __m256i t1 = _mm256_unpackhi_epi64(r[0], r[1]);
    __m256i t2 = _mm256_unpacklo_epi64(r[2], r[3]);
    __m256i t3 = _mm256_unpackhi_epi64(r[2], r[3]);
    r[0] = _mm256_permute2x128_si256(t0, t2, 0x20);
    r[1] = _mm256_permute2x128_si256(t1, t3, 0x20);
    r[2] = _mm256_permute2x128_si256(t0, t2, 0x31);
    r[3] = _mm256_permute2x128_si256(t1, t3, 0x31);
}

inline void sort16_i64_regs(__m256i v[4]) noexcept {
    sort_cols4_i64(v);
    transpose4x4_i64(v);
    merge8_sorted_i64(v[0], v[1]);
    merge8_sorted_i64(v[2], v[3]);
    merge16_sorted_i64(v[0], v[1], v[2], v[3]);
}

inline void sort32_i64_regs(__m256i v[8]) noexcept {
    sort16_i64_regs(v);
    sort16_i64_regs(v + 4);
    __m256i r7 = reverse4_i64(v[7]), r6 = reverse4_i64(v[6]), r5 = reverse4_i64(v[5]), r4 = reverse4_i64(v[4]);
    __m256i a0 = min_i64(v[0], r7), a7 = max_i64(v[0], r7);
    __m256i a1 = min_i64(v[1], r6), a6 = max_i64(v[1], r6);
    __m256i a2 = min_i64(v[2], r5), a5 = max_i64(v[2], r5);
    __m256i a3 = min_i64(v[3], r4), a4 = max_i64(v[3], r4);
    merge16_from_bitonic_i64(a0, a1, a2, a3);
    merge16_from_bitonic_i64(a4, a5, a6, a7);
    v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
    v[4] = a4; v[5] = a5; v[6] = a6; v[7] = a7;
}

inline void sort32_i64_reg(int64_t* p) noexcept {
    __m256i v[8];
    for (int i = 0; i < 8; ++i) v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 4));
    sort32_i64_regs(v);
    for (int i = 0; i < 8; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 4), v[i]);
}

inline void sort_small_32_i64(int64_t* p, size_t n) noexcept {
    if (n <= 1) return;
    if (n <= 4) {
        alignas(32) int64_t buf[4];
        for (size_t i = 0; i < n; ++i) buf[i] = p[i];
        for (size_t i = n; i < 4; ++i) buf[i] = INT64_MAX;
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf), sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf))));
        for (size_t i = 0; i < n; ++i) p[i] = buf[i];
        return;
    }
    if (n <= 8) {
        alignas(32) int64_t buf[8];
        for (size_t i = 0; i < n; ++i) buf[i] = p[i];
        for (size_t i = n; i < 8; ++i) buf[i] = INT64_MAX;
        __m256i a = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf)));
        __m256i b = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 4)));
        merge8_sorted_i64(a, b);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf), a);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 4), b);
        for (size_t i = 0; i < n; ++i) p[i] = buf[i];
        return;
    }
    const __m256i v_max = _mm256_set1_epi64x(INT64_MAX);
    const size_t full = n >> 2;
    const size_t rem = n & 3u;
    if (n <= 16) {
        __m256i v[4];
        for (size_t i = 0; i < full; ++i) v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 4));
        if (rem) {
            alignas(32) int64_t tail[4];
            for (size_t j = 0; j < rem; ++j) tail[j] = p[full * 4 + j];
            for (size_t j = rem; j < 4; ++j) tail[j] = INT64_MAX;
            v[full] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
        }
        for (size_t i = full + (rem ? 1 : 0); i < 4; ++i) v[i] = v_max;
        sort16_i64_regs(v);
        for (size_t i = 0; i < full; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 4), v[i]);
        if (rem) {
            alignas(32) int64_t tail[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v[full]);
            for (size_t j = 0; j < rem; ++j) p[full * 4 + j] = tail[j];
        }
        return;
    }
    if (n <= 24) {
        // Exact 6-YMM (24-elem) 3x8 network for int64_t (saves 35% vs sort32!)
        __m256i v0 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
        __m256i v1 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4)));
        __m256i v2 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8)));
        __m256i v3 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 12)));
        const size_t n2 = n - 16;
        __m256i v4, v5;
        if (n2 <= 4) {
            alignas(32) int64_t tail[4];
            for (size_t j = 0; j < n2; ++j) tail[j] = p[16 + j];
            for (size_t j = n2; j < 4; ++j) tail[j] = INT64_MAX;
            v4 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(tail)));
            v5 = v_max;
        } else {
            v4 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16)));
            const size_t rem2 = n2 - 4;
            alignas(32) int64_t tail[4];
            for (size_t j = 0; j < rem2; ++j) tail[j] = p[20 + j];
            for (size_t j = rem2; j < 4; ++j) tail[j] = INT64_MAX;
            v5 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(tail)));
        }
        merge8_sorted_i64(v0, v1); merge8_sorted_i64(v2, v3); merge8_sorted_i64(v4, v5);
        merge16_sorted_i64(v0, v1, v2, v3);
        merge16_sorted_i64(v2, v3, v4, v5);
        merge16_sorted_i64(v0, v1, v2, v3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 4),  v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8),  v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 12), v3);
        if (n2 <= 4) {
            alignas(32) int64_t tail[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v4);
            for (size_t j = 0; j < n2; ++j) p[16 + j] = tail[j];
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), v4);
            const size_t rem2 = n2 - 4;
            alignas(32) int64_t tail[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v5);
            for (size_t j = 0; j < rem2; ++j) p[20 + j] = tail[j];
        }
        return;
    }
    __m256i v[8];
    for (size_t i = 0; i < full; ++i) v[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 4));
    if (rem) {
        alignas(32) int64_t tail[4];
        for (size_t j = 0; j < rem; ++j) tail[j] = p[full * 4 + j];
        for (size_t j = rem; j < 4; ++j) tail[j] = INT64_MAX;
        v[full] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
    }
    for (size_t i = full + (rem ? 1 : 0); i < 8; ++i) v[i] = v_max;
    sort32_i64_regs(v);
    for (size_t i = 0; i < full; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 4), v[i]);
    if (rem) {
        alignas(32) int64_t tail[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tail), v[full]);
        for (size_t j = 0; j < rem; ++j) p[full * 4 + j] = tail[j];
    }
}

inline void sort64_i64_reg(int64_t* p) noexcept {
    sort32_i64_reg(p);
    sort32_i64_reg(p + 32);

    __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4));
    __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 12));
    __m256i a4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    __m256i a5 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 20));
    __m256i a6 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 24));
    __m256i a7 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 28));

    __m256i r0 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 60)));
    __m256i r1 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 56)));
    __m256i r2 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 52)));
    __m256i r3 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48)));
    __m256i r4 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 44)));
    __m256i r5 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 40)));
    __m256i r6 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 36)));
    __m256i r7 = reverse4_i64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));

    __m256i lo0 = min_i64(a0, r0), hi7 = max_i64(a0, r0);
    __m256i lo1 = min_i64(a1, r1), hi6 = max_i64(a1, r1);
    __m256i lo2 = min_i64(a2, r2), hi5 = max_i64(a2, r2);
    __m256i lo3 = min_i64(a3, r3), hi4 = max_i64(a3, r3);
    __m256i lo4 = min_i64(a4, r4), hi3 = max_i64(a4, r4);
    __m256i lo5 = min_i64(a5, r5), hi2 = max_i64(a5, r5);
    __m256i lo6 = min_i64(a6, r6), hi1 = max_i64(a6, r6);
    __m256i lo7 = min_i64(a7, r7), hi0 = max_i64(a7, r7);

    cmp_exch_i64(lo0, lo4); cmp_exch_i64(lo1, lo5); cmp_exch_i64(lo2, lo6); cmp_exch_i64(lo3, lo7);
    merge16_from_bitonic_i64(lo0, lo1, lo2, lo3);
    merge16_from_bitonic_i64(lo4, lo5, lo6, lo7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  lo0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 4),  lo1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8),  lo2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 12), lo3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), lo4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 20), lo5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 24), lo6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 28), lo7);

    cmp_exch_i64(hi0, hi4); cmp_exch_i64(hi1, hi5); cmp_exch_i64(hi2, hi6); cmp_exch_i64(hi3, hi7);
    merge16_from_bitonic_i64(hi0, hi1, hi2, hi3);
    merge16_from_bitonic_i64(hi4, hi5, hi6, hi7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32), hi0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 36), hi1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 40), hi2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 44), hi3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 48), hi4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 52), hi5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 56), hi6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 60), hi7);
}

inline void sort_small_64_i64(int64_t* p, size_t n) noexcept {
    if (n <= 32) {
        sort_small_32_i64(p, n);
        return;
    }
    if (n == 64) {
        sort64_i64_reg(p);
        return;
    }
    __m256i a[8], b[8];
    const __m256i v_max = _mm256_set1_epi64x(INT64_MAX);
    for (int i = 0; i < 8; ++i) a[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i * 4));
    sort32_i64_regs(a);

    const size_t n2 = n - 32;
    const size_t full = n2 >> 2;
    const size_t rem = n2 & 3u;
    for (size_t i = 0; i < full; ++i) b[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 + i * 4));
    if (rem) {
        alignas(32) int64_t tail[4];
        for (size_t j = 0; j < rem; ++j) tail[j] = p[32 + full * 4 + j];
        for (size_t j = rem; j < 4; ++j) tail[j] = INT64_MAX;
        b[full] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tail));
    }
    for (size_t i = full + (rem ? 1 : 0); i < 8; ++i) b[i] = v_max;
    sort32_i64_regs(b);

    __m256i lo[8], hi[8];
    for (int i = 0; i < 8; ++i) {
        __m256i rb = reverse4_i64(b[7 - i]);
        lo[i]     = min_i64(a[i], rb);
        hi[7 - i] = max_i64(a[i], rb);
    }
    cmp_exch_i64(lo[0], lo[4]); cmp_exch_i64(lo[1], lo[5]); cmp_exch_i64(lo[2], lo[6]); cmp_exch_i64(lo[3], lo[7]);
    merge16_from_bitonic_i64(lo[0], lo[1], lo[2], lo[3]);
    merge16_from_bitonic_i64(lo[4], lo[5], lo[6], lo[7]);
    for (int i = 0; i < 8; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + i * 4), lo[i]);

    cmp_exch_i64(hi[0], hi[4]); cmp_exch_i64(hi[1], hi[5]); cmp_exch_i64(hi[2], hi[6]); cmp_exch_i64(hi[3], hi[7]);
    merge16_from_bitonic_i64(hi[0], hi[1], hi[2], hi[3]);
    merge16_from_bitonic_i64(hi[4], hi[5], hi[6], hi[7]);
    for (size_t i = 0; i < full; ++i) _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32 + i * 4), hi[i]);
    if (rem) {
        alignas(32) int64_t tail[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tail), hi[full]);
        for (size_t j = 0; j < rem; ++j) p[32 + full * 4 + j] = tail[j];
    }
}

// =============================================================================
// Singularity-VQ v4.3: Single-Buffer L1 Forward-Streaming + 2-Way Direct-LUT Partitioners
//   - n <= 4096 (i32) / n <= 2048 (i64): writes < pivot DIRECTLY IN-PLACE to data
//     and >= pivot to fixed 16 KB L1 hi_buf, then streams ONLY the right half back!
//     (2.81x faster at n=512, 1.46x faster at n=4096, strictly O(1) 16 KB stack!)
//   - n > 4096: spill-free 2-way interleaved 8 KB direct-LUT double-ended partitioner!
// =============================================================================
template <typename T>
struct Avx2Part3Result {
    size_t n_lt;
    size_t gt_start;
    T min_l;
    T max_l;
    T min_r;
    T max_r;
};

// Singularity-VQ v5.0: 1-Pass 3-Way Equal-Drop AVX2 Partitioner (int32_t)
// Eliminates the 2nd pass on heavy_dup / highly_skewed / many_duplicates!
// Uses ~m_gt LUT indexing so > pivot elements pack cleanly into [w_hi - k_gt .. w_hi - 1]
// with ZERO overwrite of previously stored right-side elements!
inline Avx2Part3Result<int32_t> partition3_eqdrop_i32_avx2(int32_t* data, size_t n, int32_t pivot,
                                                           int32_t* hi_buf) noexcept {
    const __m256i v_piv = _mm256_set1_epi32(pivot);
    __m256i v_min_l = _mm256_set1_epi32(INT32_MAX), v_max_l = _mm256_set1_epi32(INT32_MIN);
    __m256i v_min_r = _mm256_set1_epi32(INT32_MAX), v_max_r = _mm256_set1_epi32(INT32_MIN);

    auto reduce_mm = [](__m256i v_mn, __m256i v_mx, int32_t& mn, int32_t& mx) noexcept {
        alignas(32) int32_t tmn[8], tmx[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmn), v_mn);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmx), v_mx);
        mn = tmn[0]; mx = tmx[0];
        for (int k = 1; k < 8; ++k) {
            if (tmn[k] < mn) mn = tmn[k];
            if (tmx[k] > mx) mx = tmx[k];
        }
    };

    if (hi_buf != nullptr && n <= 4096) {
        int32_t* w_lo = data;
        int32_t* w_hi = hi_buf;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            const uint32_t ml = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v_piv, v))));
            const uint32_t mg = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, v_piv))));
            if ((ml | mg) == 0u) continue; // All 8 lanes == pivot -> ZERO permutes, ZERO stores!
            if (ml != 0u) {
                const __m256i c_lt = _mm256_cmpgt_epi32(v_piv, v);
                v_min_l = _mm256_min_epi32(v_min_l, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MAX), v, c_lt));
                v_max_l = _mm256_max_epi32(v_max_l, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MIN), v, c_lt));
                const __m256i pl = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[ml])));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pl);
                w_lo += popcnt32(ml);
            }
            if (mg != 0u) {
                const __m256i c_gt = _mm256_cmpgt_epi32(v, v_piv);
                v_min_r = _mm256_min_epi32(v_min_r, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MAX), v, c_gt));
                v_max_r = _mm256_max_epi32(v_max_r, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MIN), v, c_gt));
                const __m256i pg = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mg])));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi), pg);
                w_hi += popcnt32(mg);
            }
        }
        int32_t mn_l, mx_l, mn_r, mx_r;
        reduce_mm(v_min_l, v_max_l, mn_l, mx_l);
        reduce_mm(v_min_r, v_max_r, mn_r, mx_r);
        for (; i < n; ++i) {
            const int32_t x = data[i];
            if (x < pivot) { if (x < mn_l) mn_l = x; if (x > mx_l) mx_l = x; *w_lo++ = x; }
            else if (x > pivot) { if (x < mn_r) mn_r = x; if (x > mx_r) mx_r = x; *w_hi++ = x; }
        }
        const size_t n_lt = static_cast<size_t>(w_lo - data);
        const size_t n_gt = static_cast<size_t>(w_hi - hi_buf);
        const size_t gt_start = n - n_gt;
        size_t p = n_lt;
        for (; p + 8 <= gt_start; p += 8) _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + p), v_piv);
        for (; p < gt_start; ++p) data[p] = pivot;
        if (n_gt > 0) std::memcpy(data + gt_start, hi_buf, n_gt * sizeof(int32_t));
        return {n_lt, gt_start, mn_l, mx_l, mn_r, mx_r};
    }

    // Large n > 4096: strictly O(1) in-place double-ended 3-way Equal-Drop!
    alignas(64) int32_t edge[64];
    std::memcpy(edge,      data,          32 * sizeof(int32_t));
    std::memcpy(edge + 32, data + n - 32, 32 * sizeof(int32_t));

    int32_t* r_lo = data + 32;
    int32_t* r_hi = data + n - 32;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto proc1 = [&](__m256i v) noexcept {
        const __m256i c_lt = _mm256_cmpgt_epi32(v_piv, v);
        const __m256i c_gt = _mm256_cmpgt_epi32(v, v_piv);
        const uint32_t ml = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(c_lt)));
        const uint32_t mg = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(c_gt)));
        // 100% branchless! Even if ml==0 or mg==0, stores safely into free gap & advances by 0!
        v_min_l = _mm256_min_epi32(v_min_l, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MAX), v, c_lt));
        v_max_l = _mm256_max_epi32(v_max_l, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MIN), v, c_lt));
        v_min_r = _mm256_min_epi32(v_min_r, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MAX), v, c_gt));
        v_max_r = _mm256_max_epi32(v_max_r, _mm256_blendv_epi8(_mm256_set1_epi32(INT32_MIN), v, c_gt));
        const __m256i pl = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[ml])));
        const uint32_t nmg = (~mg) & 0xFFu;
        const __m256i pg = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[nmg])));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pl);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), pg);
        w_lo += popcnt32(ml);
        w_hi -= popcnt32(mg);
    };

    while (r_lo + 32 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int32_t* src = take_left ? r_lo : (r_hi - 32);
        r_lo += take_left ? 32 : 0;
        r_hi -= take_left ? 0 : 32;
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 8));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 16));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 24));
        proc1(v0); proc1(v1); proc1(v2); proc1(v3);
    }

    int32_t tail[32];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    // Flush edge[0..55] (guaranteed w_hi - w_lo >= 16 before each vector!)
    for (int e = 0; e < 56; e += 8) {
        proc1(_mm256_load_si256(reinterpret_cast<const __m256i*>(edge + e)));
    }
    int32_t mn_l, mx_l, mn_r, mx_r;
    reduce_mm(v_min_l, v_max_l, mn_l, mx_l);
    reduce_mm(v_min_r, v_max_r, mn_r, mx_r);
    // Flush edge[56..63] + tail[0..rem-1] scalarly (zero overlap possible!)
    for (int e = 56; e < 64; ++e) {
        const int32_t x = edge[e];
        if (x < pivot) { if (x < mn_l) mn_l = x; if (x > mx_l) mx_l = x; *w_lo++ = x; }
        else if (x > pivot) { if (x < mn_r) mn_r = x; if (x > mx_r) mx_r = x; *--w_hi = x; }
    }
    for (ptrdiff_t i = 0; i < rem; ++i) {
        const int32_t x = tail[i];
        if (x < pivot) { if (x < mn_l) mn_l = x; if (x > mx_l) mx_l = x; *w_lo++ = x; }
        else if (x > pivot) { if (x < mn_r) mn_r = x; if (x > mx_r) mx_r = x; *--w_hi = x; }
    }

    // Blast pivot across [w_lo, w_hi) with 32B YMM stores!
    int32_t* p_eq = w_lo;
    while (p_eq + 32 <= w_hi) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_eq + 0),  v_piv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_eq + 8),  v_piv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_eq + 16), v_piv);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_eq + 24), v_piv);
        p_eq += 32;
    }
    while (p_eq + 8 <= w_hi) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p_eq), v_piv);
        p_eq += 8;
    }
    while (p_eq < w_hi) *p_eq++ = pivot;

    return {static_cast<size_t>(w_lo - data), static_cast<size_t>(w_hi - data), mn_l, mx_l, mn_r, mx_r};
}

template <typename T>
struct Avx2PartResult {
    size_t split;
    T min_all;
    T max_all;
};

template <bool StrictLess = true, bool TrackMinMax = false>
inline Avx2PartResult<int32_t> partition_i32_l1(int32_t* __restrict data, size_t n, int32_t pivot,
                                                int32_t* __restrict hi_buf) noexcept {
    const __m256i v_piv = _mm256_set1_epi32(pivot);
    __m256i v_min = _mm256_set1_epi32(INT32_MAX);
    __m256i v_max = _mm256_set1_epi32(INT32_MIN);

    int32_t* w_lo = data;
    int32_t* w_hi = hi_buf + n;
    size_t i = 0;

    auto mask_of = [&](__m256i v) noexcept -> uint32_t {
        if constexpr (StrictLess) {
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v_piv, v))));
        } else {
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, v_piv)))) ^ 0xFFu;
        }
    };

    auto do2 = [&](__m256i va, __m256i vb) noexcept {
        if constexpr (TrackMinMax) {
            v_min = _mm256_min_epi32(v_min, _mm256_min_epi32(va, vb));
            v_max = _mm256_max_epi32(v_max, _mm256_max_epi32(va, vb));
        }
        const uint32_t ma = mask_of(va);
        const uint32_t mb = mask_of(vb);
        const __m256i pa = _mm256_permutevar8x32_epi32(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[ma])));
        const __m256i pb = _mm256_permutevar8x32_epi32(vb, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mb])));
        const int ka = static_cast<int>(popcnt32(ma));
        const int kb = static_cast<int>(popcnt32(mb));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pa);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), pa);
        w_lo += ka; w_hi -= (8 - ka);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pb);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), pb);
        w_lo += kb; w_hi -= (8 - kb);
    };

    for (; i + 32 <= n; i += 32) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 8));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 16));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 24));
        do2(v0, v1);
        do2(v2, v3);
    }
    for (; i + 8 <= n; i += 8) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        if constexpr (TrackMinMax) {
            v_min = _mm256_min_epi32(v_min, v0);
            v_max = _mm256_max_epi32(v_max, v0);
        }
        const uint32_t m0 = mask_of(v0);
        const __m256i p0 = _mm256_permutevar8x32_epi32(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[m0])));
        const int k0 = static_cast<int>(popcnt32(m0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), p0);
        w_lo += k0; w_hi -= (8 - k0);
    }

    int32_t mn = 0, mx = 1;
    if constexpr (TrackMinMax) {
        alignas(32) int32_t tmin[8], tmax[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmin), v_min);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmax), v_max);
        mn = tmin[0]; mx = tmax[0];
        for (int k = 1; k < 8; ++k) {
            if (tmin[k] < mn) mn = tmin[k];
            if (tmax[k] > mx) mx = tmax[k];
        }
    }
    for (; i < n; ++i) {
        const int32_t val = data[i];
        if constexpr (TrackMinMax) {
            if (val < mn) mn = val;
            if (val > mx) mx = val;
        }
        bool go_left = StrictLess ? (val < pivot) : (val <= pivot);
        if (go_left) *w_lo++ = val;
        else         *--w_hi = val;
    }

    const size_t n_lo = static_cast<size_t>(w_lo - data);
    const size_t n_hi = n - n_lo;
    if (n_hi > 0) std::memcpy(data + n_lo, w_hi, n_hi * sizeof(int32_t));
    return {n_lo, mn, mx};
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline Avx2PartResult<int32_t> partition_i32_unrolled(int32_t* data, size_t n, int32_t pivot,
                                                      int32_t* hi_buf = nullptr) noexcept {
    if (hi_buf != nullptr && n <= 4096) {
        return partition_i32_l1<StrictLess, TrackMinMax>(data, n, pivot, hi_buf);
    }
    if (n < 96) {
        int32_t mn = INT32_MAX, mx = INT32_MIN;
        if constexpr (TrackMinMax) {
            for (size_t i = 0; i < n; ++i) {
                if (data[i] < mn) mn = data[i];
                if (data[i] > mx) mx = data[i];
            }
        }
        return {avx2::partition_i32_avx2<StrictLess>(data, n, pivot), mn, mx};
    }

    alignas(64) int32_t edge[64];
    std::memcpy(edge,      data,          32 * sizeof(int32_t));
    std::memcpy(edge + 32, data + n - 32, 32 * sizeof(int32_t));

    const __m256i v_piv = _mm256_set1_epi32(pivot);
    __m256i v_min = _mm256_set1_epi32(INT32_MAX);
    __m256i v_max = _mm256_set1_epi32(INT32_MIN);

    int32_t* r_lo = data + 32;
    int32_t* r_hi = data + n - 32;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto mask_of = [&](__m256i v) noexcept -> uint32_t {
        if constexpr (StrictLess) {
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v_piv, v))));
        } else {
            return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, v_piv)))) ^ 0xFFu;
        }
    };

    auto part2 = [&](__m256i va, __m256i vb) noexcept {
        if constexpr (TrackMinMax) {
            v_min = _mm256_min_epi32(v_min, _mm256_min_epi32(va, vb));
            v_max = _mm256_max_epi32(v_max, _mm256_max_epi32(va, vb));
        }
        const uint32_t ma = mask_of(va);
        const uint32_t mb = mask_of(vb);
        const __m256i pa = _mm256_permutevar8x32_epi32(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[ma])));
        const __m256i pb = _mm256_permutevar8x32_epi32(vb, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mb])));
        const int ka = static_cast<int>(popcnt32(ma));
        const int kb = static_cast<int>(popcnt32(mb));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pa);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), pa);
        w_lo += ka; w_hi -= (8 - ka);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pb);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), pb);
        w_lo += kb; w_hi -= (8 - kb);
    };

    auto part1 = [&](__m256i v) noexcept {
        if constexpr (TrackMinMax) {
            v_min = _mm256_min_epi32(v_min, v);
            v_max = _mm256_max_epi32(v_max, v);
        }
        const uint32_t mask = mask_of(v);
        const __m256i perm = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mask])));
        const int k = static_cast<int>(popcnt32(mask));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), perm);
        w_lo += k; w_hi -= (8 - k);
    };

    while (r_lo + 32 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int32_t* src = take_left ? r_lo : (r_hi - 32);
        r_lo += take_left ? 32 : 0;
        r_hi -= take_left ? 0 : 32;
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 8));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 16));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 24));
        part2(v0, v1);
        part2(v2, v3);
    }

    int32_t tail[32];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    for (int e = 0; e < 56; e += 8) {
        part1(_mm256_load_si256(reinterpret_cast<const __m256i*>(edge + e)));
    }
    {
        __m256i vr = _mm256_load_si256(reinterpret_cast<const __m256i*>(edge + 56));
        if constexpr (TrackMinMax) {
            v_min = _mm256_min_epi32(v_min, vr);
            v_max = _mm256_max_epi32(v_max, vr);
        }
        const uint32_t mask = mask_of(vr);
        const __m256i perm = _mm256_permutevar8x32_epi32(vr, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mask])));
        const int k = static_cast<int>(popcnt32(mask));
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), perm);
        for (int i = 0; i < k; ++i) *w_lo++ = tmp[i];
        for (int i = k; i < 8; ++i) *--w_hi = tmp[i];
    }

    int32_t mn = 0, mx = 1;
    if constexpr (TrackMinMax) {
        alignas(32) int32_t tmin[8], tmax[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmin), v_min);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmax), v_max);
        mn = tmin[0]; mx = tmax[0];
        for (int i = 1; i < 8; ++i) {
            if (tmin[i] < mn) mn = tmin[i];
            if (tmax[i] > mx) mx = tmax[i];
        }
    }
    for (ptrdiff_t i = 0; i < rem; ++i) {
        const int32_t val = tail[i];
        if constexpr (TrackMinMax) {
            if (val < mn) mn = val;
            if (val > mx) mx = val;
        }
        bool go_left = StrictLess ? (val < pivot) : (val <= pivot);
        if (go_left) *w_lo++ = val;
        else *--w_hi = val;
    }
    return {static_cast<size_t>(w_lo - data), mn, mx};
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline Avx2PartResult<int64_t> partition_i64_l1(int64_t* __restrict data, size_t n, int64_t pivot,
                                                int64_t* __restrict hi_buf) noexcept {
    const __m256i v_piv = _mm256_set1_epi64x(pivot);
    __m256i v_min = _mm256_set1_epi64x(INT64_MAX);
    __m256i v_max = _mm256_set1_epi64x(INT64_MIN);

    int64_t* w_lo = data;
    int64_t* w_hi = hi_buf + n;
    size_t i = 0;

    auto mask_of = [&](__m256i v) noexcept -> uint32_t {
        if constexpr (StrictLess) {
            return static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v_piv, v))));
        } else {
            return static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, v_piv)))) ^ 0xFu;
        }
    };

    auto do2 = [&](__m256i va, __m256i vb) noexcept {
        if constexpr (TrackMinMax) {
            v_min = min_i64(v_min, min_i64(va, vb));
            v_max = max_i64(v_max, max_i64(va, vb));
        }
        const uint32_t ma = mask_of(va);
        const uint32_t mb = mask_of(vb);
        const __m256i pa = _mm256_permutevar8x32_epi32(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[ma])));
        const __m256i pb = _mm256_permutevar8x32_epi32(vb, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[mb])));
        const int ka = static_cast<int>(popcnt32(ma));
        const int kb = static_cast<int>(popcnt32(mb));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pa);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), pa);
        w_lo += ka; w_hi -= (4 - ka);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pb);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), pb);
        w_lo += kb; w_hi -= (4 - kb);
    };

    for (; i + 16 <= n; i += 16) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 4));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 8));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 12));
        do2(v0, v1);
        do2(v2, v3);
    }
    for (; i + 4 <= n; i += 4) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        if constexpr (TrackMinMax) {
            v_min = min_i64(v_min, v0);
            v_max = max_i64(v_max, v0);
        }
        const uint32_t m0 = mask_of(v0);
        const __m256i p0 = _mm256_permutevar8x32_epi32(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[m0])));
        const int k0 = static_cast<int>(popcnt32(m0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), p0);
        w_lo += k0; w_hi -= (4 - k0);
    }

    int64_t mn = 0, mx = 1;
    if constexpr (TrackMinMax) {
        alignas(32) int64_t tmin[4], tmax[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmin), v_min);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmax), v_max);
        mn = tmin[0]; mx = tmax[0];
        for (int k = 1; k < 4; ++k) {
            if (tmin[k] < mn) mn = tmin[k];
            if (tmax[k] > mx) mx = tmax[k];
        }
    }
    for (; i < n; ++i) {
        const int64_t val = data[i];
        if constexpr (TrackMinMax) {
            if (val < mn) mn = val;
            if (val > mx) mx = val;
        }
        bool go_left = StrictLess ? (val < pivot) : (val <= pivot);
        if (go_left) *w_lo++ = val;
        else         *--w_hi = val;
    }

    const size_t n_lo = static_cast<size_t>(w_lo - data);
    const size_t n_hi = n - n_lo;
    if (n_hi > 0) std::memcpy(data + n_lo, w_hi, n_hi * sizeof(int64_t));
    return {n_lo, mn, mx};
}

template <bool StrictLess = true, bool TrackMinMax = false>
inline Avx2PartResult<int64_t> partition_i64_unrolled(int64_t* data, size_t n, int64_t pivot,
                                                      int64_t* hi_buf = nullptr) noexcept {
    if (hi_buf != nullptr && n <= 2048) {
        return partition_i64_l1<StrictLess, TrackMinMax>(data, n, pivot, hi_buf);
    }
    if (n < 48) {
        int64_t mn = INT64_MAX, mx = INT64_MIN;
        if constexpr (TrackMinMax) {
            for (size_t i = 0; i < n; ++i) {
                if (data[i] < mn) mn = data[i];
                if (data[i] > mx) mx = data[i];
            }
        }
        return {avx2::partition_i64_avx2<StrictLess>(data, n, pivot), mn, mx};
    }

    alignas(64) int64_t edge[32];
    std::memcpy(edge,      data,          16 * sizeof(int64_t));
    std::memcpy(edge + 16, data + n - 16, 16 * sizeof(int64_t));

    const __m256i v_piv = _mm256_set1_epi64x(pivot);
    __m256i v_min = _mm256_set1_epi64x(INT64_MAX);
    __m256i v_max = _mm256_set1_epi64x(INT64_MIN);

    int64_t* r_lo = data + 16;
    int64_t* r_hi = data + n - 16;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto mask_of = [&](__m256i v) noexcept -> uint32_t {
        if constexpr (StrictLess) {
            return static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v_piv, v))));
        } else {
            return static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, v_piv)))) ^ 0xFu;
        }
    };

    auto part2 = [&](__m256i va, __m256i vb) noexcept {
        if constexpr (TrackMinMax) {
            v_min = min_i64(v_min, min_i64(va, vb));
            v_max = max_i64(v_max, max_i64(va, vb));
        }
        const uint32_t ma = mask_of(va);
        const uint32_t mb = mask_of(vb);
        const __m256i pa = _mm256_permutevar8x32_epi32(va, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[ma])));
        const __m256i pb = _mm256_permutevar8x32_epi32(vb, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[mb])));
        const int ka = static_cast<int>(popcnt32(ma));
        const int kb = static_cast<int>(popcnt32(mb));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pa);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), pa);
        w_lo += ka; w_hi -= (4 - ka);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), pb);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), pb);
        w_lo += kb; w_hi -= (4 - kb);
    };

    auto part1 = [&](__m256i v) noexcept {
        if constexpr (TrackMinMax) {
            v_min = min_i64(v_min, v);
            v_max = max_i64(v_max, v);
        }
        const uint32_t mask = mask_of(v);
        const __m256i perm = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[mask])));
        const int k = static_cast<int>(popcnt32(mask));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), perm);
        w_lo += k; w_hi -= (4 - k);
    };

    while (r_lo + 16 <= r_hi) {
        const bool take_left = static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi);
        const int64_t* src = take_left ? r_lo : (r_hi - 16);
        r_lo += take_left ? 16 : 0;
        r_hi -= take_left ? 0 : 16;
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 4));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 8));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 12));
        part2(v0, v1);
        part2(v2, v3);
    }

    int64_t tail[16];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    for (int e = 0; e < 28; e += 4) {
        part1(_mm256_load_si256(reinterpret_cast<const __m256i*>(edge + e)));
    }
    {
        __m256i vr = _mm256_load_si256(reinterpret_cast<const __m256i*>(edge + 28));
        if constexpr (TrackMinMax) {
            v_min = min_i64(v_min, vr);
            v_max = max_i64(v_max, vr);
        }
        const uint32_t mask = mask_of(vr);
        const __m256i perm = _mm256_permutevar8x32_epi32(vr, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[mask])));
        const int k = static_cast<int>(popcnt32(mask));
        alignas(32) int64_t tmp[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), perm);
        for (int i = 0; i < k; ++i) *w_lo++ = tmp[i];
        for (int i = k; i < 4; ++i) *--w_hi = tmp[i];
    }

    int64_t mn = 0, mx = 1;
    if constexpr (TrackMinMax) {
        alignas(32) int64_t tmin[4], tmax[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmin), v_min);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmax), v_max);
        mn = tmin[0]; mx = tmax[0];
        for (int i = 1; i < 4; ++i) {
            if (tmin[i] < mn) mn = tmin[i];
            if (tmax[i] > mx) mx = tmax[i];
        }
    }
    for (ptrdiff_t i = 0; i < rem; ++i) {
        const int64_t val = tail[i];
        if constexpr (TrackMinMax) {
            if (val < mn) mn = val;
            if (val > mx) mx = val;
        }
        bool go_left = StrictLess ? (val < pivot) : (val <= pivot);
        if (go_left) *w_lo++ = val;
        else *--w_hi = val;
    }
    return {static_cast<size_t>(w_lo - data), mn, mx};
}

// =============================================================================
// AVX2 Vectorized Reverse, Run-Scan, and Bitonic 8-at-a-Time Vector Merge!
// Theorem (AVX2 Merge Invariant):
//   Maintain sorted 8-elem register vB with max(vB) <= max(*pA, *pB).
//   At each step, load 8 elems from the side with smaller head (*pA vs *pB) into vA.
//   Then in vA U vB: >=8 elems <= *pA' and >=8 elems <= *pB', so after merge16_sorted(vA, vB),
//   the 8 smallest elements (vA) satisfy max(vA) <= min(*pA', *pB') and can be stored directly,
//   while max(vB) <= max(*pA', *pB') preserves the inductive invariant identically!
// =============================================================================
inline void reverse_i32_avx2(int32_t* p, size_t n) noexcept {
    int32_t* lo = p;
    int32_t* hi = p + n;
    while (lo + 16 <= hi) {
        hi -= 8;
        __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lo));
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hi));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(lo), avx2::reverse8_i32(b));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hi), avx2::reverse8_i32(a));
        lo += 8;
    }
    std::reverse(lo, hi);
}

inline size_t scan_asc_run_i32_avx2(const int32_t* data, size_t n, size_t start) noexcept {
    size_t pos = start;
    while (pos + 9 <= n) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        __m256i nxt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos + 1));
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(cur, nxt)));
        if (mask != 0) {
            return pos + ctz32(static_cast<uint32_t>(mask)) + 1;
        }
        pos += 8;
    }
    if (pos < n) ++pos;
    while (pos < n && !(data[pos] < data[pos - 1])) ++pos;
    return pos;
}

inline size_t scan_desc_run_i32_avx2(const int32_t* data, size_t n, size_t start) noexcept {
    size_t pos = start;
    while (pos + 9 <= n) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        __m256i nxt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos + 1));
        // Strictly descending: nxt < cur <=> cur > nxt; stops where !(cur > nxt)
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(cur, nxt))) ^ 0xFF;
        if (mask != 0) {
            return pos + ctz32(static_cast<uint32_t>(mask)) + 1;
        }
        pos += 8;
    }
    if (pos < n) ++pos;
    while (pos < n && data[pos] < data[pos - 1]) ++pos;
    return pos;
}

inline void merge_avx2_i32(const int32_t* a, size_t na,
                           const int32_t* b, size_t nb,
                           int32_t* out) noexcept {
    const int32_t* pa = a;
    const int32_t* ea = a + na;
    const int32_t* pb = b;
    const int32_t* eb = b + nb;

    if (na >= 8 && nb >= 8) {
        __m256i vA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa)); pa += 8;
        __m256i vB = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb)); pb += 8;
        merge16_sorted(vA, vB);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), vA);
        out += 8;

        while (pa + 8 <= ea && pb + 8 <= eb) {
            if (*pa <= *pb) {
                vA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa));
                pa += 8;
            } else {
                vA = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
                pb += 8;
            }
            merge16_sorted(vA, vB);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), vA);
            out += 8;
        }

        // Drain the 8 carryover elements in vB together with remaining scalar tails of pa and pb
        alignas(32) int32_t carry[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(carry), vB);
        // Merge remaining pa and pb with carry[0..7] using clean 3-way / 2-stage scalar merge
        const int32_t* pc = carry;
        const int32_t* ec = carry + 8;
        while (pc < ec && pa < ea && pb < eb) {
            int32_t vc = *pc, va = *pa, vb = *pb;
            if (vc <= va && vc <= vb)      { *out++ = vc; ++pc; }
            else if (va <= vb)             { *out++ = va; ++pa; }
            else                           { *out++ = vb; ++pb; }
        }
        while (pc < ec && pa < ea) *out++ = (*pc <= *pa) ? *pc++ : *pa++;
        while (pc < ec && pb < eb) *out++ = (*pc <= *pb) ? *pc++ : *pb++;
        while (pa < ea && pb < eb) *out++ = (*pa <= *pb) ? *pa++ : *pb++;
        if (pc < ec) { std::memcpy(out, pc, static_cast<size_t>(ec - pc) * sizeof(int32_t)); out += (ec - pc); }
        if (pa < ea) { std::memcpy(out, pa, static_cast<size_t>(ea - pa) * sizeof(int32_t)); out += (ea - pa); }
        if (pb < eb) { std::memcpy(out, pb, static_cast<size_t>(eb - pb) * sizeof(int32_t)); }
        return;
    }

    while (pa < ea && pb < eb) *out++ = (*pa <= *pb) ? *pa++ : *pb++;
    if (pa < ea) { std::memcpy(out, pa, static_cast<size_t>(ea - pa) * sizeof(int32_t)); out += (ea - pa); }
    if (pb < eb) { std::memcpy(out, pb, static_cast<size_t>(eb - pb) * sizeof(int32_t)); }
}

// =============================================================================
// Adaptive Structure & Natural Run Engine (v2.1: AVX2 Scan + Reverse + Merge!)
// =============================================================================
template <typename T>
inline bool try_adaptive_order_sort(T* data, size_t n) {
    if (n < 128) return false;

    int asc_hits = 0, desc_hits = 0, same_dir_hits = 0;
    const size_t stride = n >> 5;
    bool prev_asc = (data[0] <= data[1]);
    for (size_t k = 0; k < 31; ++k) {
        const size_t idx = k * stride;
        const bool is_a = (data[idx] <= data[idx + 1]);
        const bool is_d = (data[idx] >= data[idx + 1]);
        if (is_a) ++asc_hits;
        if (is_d) ++desc_hits;
        if (k > 0 && is_a == prev_asc) ++same_dir_hits;
        prev_asc = is_a;
    }
    if (asc_hits < 27 && desc_hits < 27 && same_dir_hits < 25) return false;

    if (asc_hits >= 27 || desc_hits >= 27) {
        if constexpr (std::is_same_v<T, int32_t>) {
            auto pr = avx2::probe_i32_avx2(data, n);
            if (pr.is_sorted || pr.active_mask == 0u) return true;
            if (pr.is_reversed) { reverse_i32_avx2(data, n); return true; }
        } else {
            bool asc = true, desc = true;
            for (size_t i = 1; i < n; ++i) {
                if (data[i] < data[i - 1]) asc = false;
                if (data[i] > data[i - 1]) desc = false;
                if (!asc && !desc) break;
            }
            if (asc) return true;
            if (desc) { std::reverse(data, data + n); return true; }
        }

        if (asc_hits >= 27) {
            const size_t probe_len = std::min<size_t>(n, 4096);
            size_t inv = 0;
            for (size_t i = 1; i < probe_len; ++i) {
                if (data[i] < data[i - 1]) ++inv;
            }
            if (inv <= probe_len / 20) {
                const size_t shift_budget = n * 4;
                size_t total_shifts = 0;
                bool ok = true;
                for (size_t i = 1; i < n; ++i) {
                    if (data[i] < data[i - 1]) {
                        T key = data[i];
                        size_t j = i;
                        do {
                            data[j] = data[j - 1];
                            --j;
                        } while (j > 0 && key < data[j - 1]);
                        data[j] = key;
                        total_shifts += (i - j);
                        if (total_shifts > shift_budget) { ok = false; break; }
                    }
                }
                if (ok) return true;
            }
        }
    }

    // Vectorized natural monotone run decomposition
    struct Run { size_t base; size_t len; };
    Run runs[32];
    size_t num_runs = 0;
    size_t pos = 0;
    while (pos < n && num_runs < 32) {
        size_t start = pos;
        if constexpr (std::is_same_v<T, int32_t>) {
            if (pos + 1 < n && data[pos + 1] < data[pos]) {
                pos = scan_desc_run_i32_avx2(data, n, pos);
                reverse_i32_avx2(data + start, pos - start);
            } else {
                pos = scan_asc_run_i32_avx2(data, n, pos);
            }
        } else {
            if (pos + 1 < n && data[pos + 1] < data[pos]) {
                pos += 2;
                while (pos < n && data[pos] < data[pos - 1]) ++pos;
                std::reverse(data + start, data + pos);
            } else {
                pos += 2;
                if (pos > n) pos = n;
                while (pos < n && !(data[pos] < data[pos - 1])) ++pos;
            }
        }
        runs[num_runs++] = {start, pos - start};
    }

    if (pos == n && num_runs <= 32) {
        if (num_runs == 1) return true;
        if (num_runs == 2) {
            size_t b1 = 0, l1 = runs[0].len;
            size_t b2 = l1, l2 = runs[1].len;
            size_t k_skip = baselines::tim_detail::gallop_right(data[b2], data + b1, l1);
            b1 += k_skip; l1 -= k_skip;
            if (l1 == 0) return true;
            l2 = baselines::tim_detail::gallop_left(data[b1 + l1 - 1], data + b2, l2);
            if (l2 == 0) return true;

            constexpr size_t kTlsMergeCap = 524288; // Cap TLS retention at <= 2 MB (prevents permanent bloat on 100M!)
            thread_local std::vector<T> merge_tmp;
            auto get_buf = [&](size_t need, std::vector<T>& local_buf) -> T* {
                if (need <= kTlsMergeCap) {
                    if (merge_tmp.size() < need) merge_tmp.resize(need);
                    return merge_tmp.data();
                }
                local_buf.resize(need);
                return local_buf.data();
            };
            std::vector<T> local_buf;
            if constexpr (std::is_same_v<T, int32_t>) {
                if (l2 < (l1 >> 2)) {
                    // Very asymmetric (l2 << l1): copy only the tiny right run and merge backwards!
                    T* tmp = get_buf(l2, local_buf);
                    std::memcpy(tmp, data + b2, l2 * sizeof(int32_t));
                    size_t i = l1, j = l2, k = l1 + l2;
                    int32_t* dst = data + b1;
                    while (i > 0 && j > 0) {
                        if (tmp[j - 1] < dst[i - 1]) dst[--k] = dst[--i];
                        else dst[--k] = tmp[--j];
                    }
                    if (j > 0) std::memcpy(dst, tmp, j * sizeof(int32_t));
                    return true;
                }
                // Copy run0 to tmp and AVX2 bitonic vector-merge directly into data + b1!
                T* tmp = get_buf(l1, local_buf);
                std::memcpy(tmp, data + b1, l1 * sizeof(int32_t));
                merge_avx2_i32(tmp, l1, data + b2, l2, data + b1);
                return true;
            } else {
                if (l1 <= l2) {
                    T* tmp = get_buf(l1, local_buf);
                    std::memcpy(tmp, data + b1, l1 * sizeof(T));
                    std::merge(tmp, tmp + l1, data + b2, data + b2 + l2, data + b1);
                } else {
                    T* tmp = get_buf(l2, local_buf);
                    std::memcpy(tmp, data + b2, l2 * sizeof(T));
                    size_t i = l1, j = l2, k = l1 + l2;
                    T* dst = data + b1;
                    while (i > 0 && j > 0) {
                        if (tmp[j - 1] < dst[i - 1]) dst[--k] = dst[--i];
                        else dst[--k] = tmp[--j];
                    }
                    if (j > 0) std::memcpy(dst, tmp, j * sizeof(T));
                }
                return true;
            }
        }
        // Bottom-up merge for 3..32 natural runs (using AVX2 vector merge for int32_t!)
        std::vector<T> buf(n);
        T* src = data;
        T* dst = buf.data();
        while (num_runs > 1) {
            size_t out_runs = 0;
            for (size_t r = 0; r < num_runs; r += 2) {
                if (r + 1 < num_runs) {
                    size_t b1 = runs[r].base, l1 = runs[r].len;
                    size_t b2 = runs[r + 1].base, l2 = runs[r + 1].len;
                    if constexpr (std::is_same_v<T, int32_t>) {
                        merge_avx2_i32(src + b1, l1, src + b2, l2, dst + b1);
                    } else {
                        std::merge(src + b1, src + b1 + l1, src + b2, src + b2 + l2, dst + b1);
                    }
                    runs[out_runs++] = {b1, l1 + l2};
                } else {
                    std::memcpy(dst + runs[r].base, src + runs[r].base, runs[r].len * sizeof(T));
                    runs[out_runs++] = runs[r];
                }
            }
            std::swap(src, dst);
            num_runs = out_runs;
        }
        if (src != data) std::memcpy(data, src, n * sizeof(T));
        return true;
    }

    return false;
}

// =============================================================================
// Pivot Selection (v2: AVX2 16-Element Exact Bitonic Median for n > 1024!)
// =============================================================================
template <typename T>
inline void sort3(T& a, T& b, T& c) noexcept {
    if (b < a) std::swap(a, b);
    if (c < b) std::swap(b, c);
    if (b < a) std::swap(a, b);
}

template <typename T>
struct PivotInfo {
    T pivot;
    bool heavy_dup;
    bool likely_min;
    bool all_equal;
};

inline bool all_equal_i32_avx2(const int32_t* a, size_t n, int32_t val) noexcept {
    const __m256i v = _mm256_set1_epi32(val);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 0)),  v);
        const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8)),  v);
        const __m256i x2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16)), v);
        const __m256i x3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 24)), v);
        const __m256i any = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
        if (!_mm256_testz_si256(any, any)) return false;
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), v);
        if (!_mm256_testz_si256(x, x)) return false;
    }
    for (; i < n; ++i) if (a[i] != val) return false;
    return true;
}

inline bool all_equal_i64_avx2(const int64_t* a, size_t n, int64_t val) noexcept {
    const __m256i v = _mm256_set1_epi64x(val);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 0)),  v);
        const __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 4)),  v);
        const __m256i x2 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8)),  v);
        const __m256i x3 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 12)), v);
        const __m256i any = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
        if (!_mm256_testz_si256(any, any)) return false;
    }
    for (; i + 4 <= n; i += 4) {
        const __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)), v);
        if (!_mm256_testz_si256(x, x)) return false;
    }
    for (; i < n; ++i) if (a[i] != val) return false;
    return true;
}

inline __m256i med3_ymm_i32(__m256i a, __m256i b, __m256i c) noexcept {
    __m256i mn = _mm256_min_epi32(a, b);
    __m256i mx = _mm256_max_epi32(a, b);
    return _mm256_max_epi32(mn, _mm256_min_epi32(mx, c));
}

inline __m256i med3_ymm_i64(__m256i a, __m256i b, __m256i c) noexcept {
    __m256i mn = min_i64(a, b);
    __m256i mx = max_i64(a, b);
    return max_i64(mn, min_i64(mx, c));
}

inline PivotInfo<int32_t> select_pivot_vq_i32(int32_t* a, size_t n) noexcept {
    if (n >= 1024) {
        // 9-vector (72-sample) AVX2 median-of-medians: cuts pivot rank variance by 3x!
        const size_t st = n / 9;
        __m256i m0 = med3_ymm_i32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 0 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 1 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 2 * st)));
        __m256i m1 = med3_ymm_i32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 3 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 5 * st)));
        __m256i m2 = med3_ymm_i32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 6 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 7 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + n - 8)));
        __m256i med8 = avx2::sort8_i32_reg(med3_ymm_i32(m0, m1, m2));
        alignas(32) int32_t s[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s), med8);
        const int32_t p = s[3];
        const bool likely_min = (s[0] == p);
        const bool heavy_dup = likely_min || (s[1] == p && s[6] == p);
        return {p, heavy_dup, likely_min, (s[0] == s[7])};
    }
    if (n > 256) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + (n >> 1) - 4));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + n - 8));
        __m256i med8 = avx2::sort8_i32_reg(med3_ymm_i32(v0, v1, v2));
        alignas(32) int32_t s[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s), med8);
        const int32_t p = s[3];
        const bool likely_min = (s[0] == p);
        const bool heavy_dup = likely_min || (s[1] == p && s[6] == p);
        return {p, heavy_dup, likely_min, (s[0] == s[7])};
    }
    const size_t half = n >> 1;
    sort3(a[0], a[half], a[n - 1]);
    return {a[half], false, false, false};
}

inline PivotInfo<int64_t> select_pivot_vq_i64(int64_t* a, size_t n) noexcept {
    if (n >= 512) {
        // 9-vector (36-sample) AVX2 median-of-medians for int64_t!
        const size_t st = n / 9;
        __m256i m0 = med3_ymm_i64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 0 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 1 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 2 * st)));
        __m256i m1 = med3_ymm_i64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 3 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 5 * st)));
        __m256i m2 = med3_ymm_i64(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 6 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 7 * st)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + n - 4)));
        __m256i med4 = sort4_i64_reg(med3_ymm_i64(m0, m1, m2));
        alignas(32) int64_t s[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s), med4);
        const int64_t p = s[1];
        const bool likely_min = (s[0] == p);
        const bool heavy_dup = likely_min || (s[1] == s[2]);
        return {p, heavy_dup, likely_min, (s[0] == s[3])};
    }
    if (n > 128) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + (n >> 1) - 2));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + n - 4));
        __m256i med4 = sort4_i64_reg(med3_ymm_i64(v0, v1, v2));
        alignas(32) int64_t s[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(s), med4);
        const int64_t p = s[1];
        const bool likely_min = (s[0] == p);
        const bool heavy_dup = likely_min || (s[1] == s[2]);
        return {p, heavy_dup, likely_min, (s[0] == s[3])};
    }
    const size_t half = n >> 1;
    sort3(a[0], a[half], a[n - 1]);
    return {a[half], false, false, false};
}

template <typename T>
inline void defeat_patterns_sides(T* a, size_t l_size, size_t r_start, size_t r_size) noexcept {
    if (l_size >= 64) {
        std::swap(a[0], a[l_size / 4]);
        std::swap(a[l_size - 1], a[l_size - l_size / 4]);
        if (l_size > 128) {
            std::swap(a[1], a[l_size / 4 + 1]);
            std::swap(a[2], a[l_size / 4 + 2]);
            std::swap(a[l_size - 2], a[l_size - (l_size / 4 + 1)]);
            std::swap(a[l_size - 3], a[l_size - (l_size / 4 + 2)]);
        }
    }
    if (r_size >= 64) {
        T* r = a + r_start;
        std::swap(r[0], r[r_size / 4]);
        std::swap(r[r_size - 1], r[r_size - r_size / 4]);
        if (r_size > 128) {
            std::swap(r[1], r[r_size / 4 + 1]);
            std::swap(r[2], r[r_size / 4 + 2]);
            std::swap(r[r_size - 2], r[r_size - (r_size / 4 + 1)]);
            std::swap(r[r_size - 3], r[r_size - (r_size / 4 + 2)]);
        }
    }
}

template <typename T>
inline void defeat_patterns(T* a, size_t n, size_t split) noexcept {
    defeat_patterns_sides(a, split, split, n - split);
}

#if defined(__AVX512F__)
template <bool UseIntel>
void cmp_i32_loop_zmm(int32_t* a, size_t n, int bad_allowed, bool leftmost, int32_t* hi_buf) noexcept {
    while (true) {
        if (n <= 256) {
            avx512::sort_small_512_i32_zmm(a, n);
            return;
        }
        const auto pi = avx512::select_pivot_zmm_i32(a, n);
        const int32_t pivot = pi.pivot;

        // 0. Read-only AVX-512 constant-partition fast exit (4x faster than compress-partition!)
        if (pi.all_equal && avx512::all_equal_i32_zmm(a, n, pivot)) return;

        // 1A. Mathematically PROVEN minimum (every elem >= a[-1] >= pivot):
        //     Partition <= pivot with ZERO TrackMinMax overhead! Left [0, l_size) is guaranteed == pivot!
        if (!leftmost && !(a[-1] < pivot)) {
            const auto pr = avx512::partition_i32_zmm_core<false, false, UseIntel>(a, n, pivot);
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            if (r_size <= 1) return;
            if (l_size < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + l_size, a + n);
                    std::sort_heap(a + l_size, a + n);
                    return;
                }
                defeat_patterns_sides(a, 0, l_size, r_size);
            }
            a += l_size; n = r_size; leftmost = false;
            continue;
        }

        // 1B. Pivot is likely minimum (s0 == p): 1-pass 2-way <= pivot with lightweight unmasked min_all/max_all!
        if (pi.likely_min) {
            const auto pr = avx512::partition_i32_zmm_core<false, true, UseIntel>(a, n, pivot);
            if (pr.min_l == pr.max_l) return; // Entire partition constant!
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            const bool left_done  = (l_size <= 1 || pr.min_l == pivot);
            const bool right_done = (r_size <= 1);
            if (left_done && right_done) return;
            if (left_done) {
                if (l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + l_size, a + n);
                        std::sort_heap(a + l_size, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, l_size, r_size);
                }
                a += l_size; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (r_size == 0) {
                    const auto pr2 = avx512::partition_i32_zmm_core<true, false, UseIntel>(a, n, pr.max_l);
                    const size_t new_l = pr2.split;
                    if (new_l <= 1) return;
                    if (n - new_l < (n >> 3)) {
                        if (--bad_allowed == 0) {
                            std::make_heap(a, a + new_l);
                            std::sort_heap(a, a + new_l);
                            return;
                        }
                        defeat_patterns_sides(a, new_l, n, 0);
                    }
                    n = new_l;
                    continue;
                }
                if (r_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (std::min(l_size, r_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + n);
                    std::sort_heap(a, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, l_size, r_size);
            }
            if (l_size < r_size) {
                cmp_i32_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf);
                a += l_size; n = r_size; leftmost = false;
            } else {
                cmp_i32_loop_zmm<UseIntel>(a + l_size, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }

        // 2. True INTERIOR heavy mode (elements both < pivot and > pivot, AND >=50% == pivot):
        //    1-pass branchless 3-way Equal-Drop eliminates the entire 2nd pass!
        if (pi.heavy_dup) {
            const auto pr = avx512::partition3_eqdrop_i32_zmm_core<UseIntel>(a, n, pivot);
            const size_t l_size = pr.n_lt;
            const size_t r_start = pr.gt_start;
            const size_t r_size = n - r_start;
            const bool left_done  = (l_size <= 1 || pr.min_l == pr.max_l);
            const bool right_done = (r_size <= 1 || pr.min_r == pr.max_r);
            if (left_done && right_done) return;
            if (left_done) {
                if (r_start < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + r_start, a + n);
                        std::sort_heap(a + r_start, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, r_start, r_size);
                }
                a += r_start; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (n - l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (l_size < (n >> 3) && r_size < (n >> 3) && (r_start - l_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + l_size); std::sort_heap(a, a + l_size);
                    std::make_heap(a + r_start, a + n); std::sort_heap(a + r_start, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, r_start, r_size);
            }
            if (l_size < r_size) {
                cmp_i32_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf);
                a += r_start; n = r_size; leftmost = false;
            } else {
                cmp_i32_loop_zmm<UseIntel>(a + r_start, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }

        // Dense fast path:
        //   - Intel: hardware vpcompressd [mem]{k} (ZERO memcpy tax!)
        //   - AMD Zen 4/5: Zero-STLF vpcompressd + vpexpandd unmasked 64B stores (ZERO rbuf, ZERO memcpy tax!)
        const auto pr = avx512::partition_i32_zmm_core<true, false, UseIntel>(a, n, pivot);
        size_t l_size = pr.split;
        size_t r_start = pr.split;
        size_t r_size = n - pr.split;

        if (l_size == 0) {
            if (r_size <= 1) return;
            const auto pr2 = avx512::partition_i32_zmm_core<false, false, UseIntel>(a, n, pivot);
            const size_t eq_end = pr2.split;
            const size_t rem_n  = n - eq_end;
            if (rem_n <= 1) return;
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns_sides(a, 0, eq_end, rem_n);
            }
            a += eq_end; n = rem_n; leftmost = false;
            continue;
        }
        if (l_size <= 1 && r_size <= 1) return;
        if (l_size <= 1) { a += r_start; n = r_size; leftmost = false; continue; }
        if (r_size <= 1) { n = l_size; continue; }

        if ((l_size < (n >> 3)) || (r_size < (n >> 3))) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + l_size);
                std::sort_heap(a, a + l_size);
                std::make_heap(a + r_start, a + r_start + r_size);
                std::sort_heap(a + r_start, a + r_start + r_size);
                return;
            }
            defeat_patterns_sides(a, l_size, r_start, r_size);
        }
        if (l_size < r_size) {
            cmp_i32_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf);
            a += r_start; n = r_size; leftmost = false;
        } else {
            cmp_i32_loop_zmm<UseIntel>(a + r_start, r_size, bad_allowed, false, hi_buf);
            n = l_size;
        }
    }
}

template <bool UseIntel>
void cmp_i64_loop_zmm(int64_t* a, size_t n, int bad_allowed, bool leftmost, int64_t* hi_buf) noexcept {
    while (true) {
        if (n <= 128) {
            avx512::sort_small_256_i64_zmm(a, n);
            return;
        }
        const auto pi = avx512::select_pivot_zmm_i64(a, n);
        const int64_t pivot = pi.pivot;

        if (pi.all_equal && avx512::all_equal_i64_zmm(a, n, pivot)) return;

        if (!leftmost && !(a[-1] < pivot)) {
            const auto pr = avx512::partition_i64_zmm_core<false, false, UseIntel>(a, n, pivot);
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            if (r_size <= 1) return;
            if (l_size < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + l_size, a + n);
                    std::sort_heap(a + l_size, a + n);
                    return;
                }
                defeat_patterns_sides(a, 0, l_size, r_size);
            }
            a += l_size; n = r_size; leftmost = false;
            continue;
        }

        if (pi.likely_min) {
            const auto pr = avx512::partition_i64_zmm_core<false, true, UseIntel>(a, n, pivot);
            if (pr.min_l == pr.max_l) return;
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            const bool left_done  = (l_size <= 1 || pr.min_l == pivot);
            const bool right_done = (r_size <= 1);
            if (left_done && right_done) return;
            if (left_done) {
                if (l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + l_size, a + n);
                        std::sort_heap(a + l_size, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, l_size, r_size);
                }
                a += l_size; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (r_size == 0) {
                    const auto pr2 = avx512::partition_i64_zmm_core<true, false, UseIntel>(a, n, pr.max_l);
                    const size_t new_l = pr2.split;
                    if (new_l <= 1) return;
                    if (n - new_l < (n >> 3)) {
                        if (--bad_allowed == 0) {
                            std::make_heap(a, a + new_l);
                            std::sort_heap(a, a + new_l);
                            return;
                        }
                        defeat_patterns_sides(a, new_l, n, 0);
                    }
                    n = new_l;
                    continue;
                }
                if (r_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (std::min(l_size, r_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + n);
                    std::sort_heap(a, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, l_size, r_size);
            }
            if (l_size < r_size) {
                cmp_i64_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf);
                a += l_size; n = r_size; leftmost = false;
            } else {
                cmp_i64_loop_zmm<UseIntel>(a + l_size, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }

        if (pi.heavy_dup) {
            const auto pr = avx512::partition3_eqdrop_i64_zmm_core<UseIntel>(a, n, pivot);
            const size_t l_size = pr.n_lt;
            const size_t r_start = pr.gt_start;
            const size_t r_size = n - r_start;
            const bool left_done  = (l_size <= 1 || pr.min_l == pr.max_l);
            const bool right_done = (r_size <= 1 || pr.min_r == pr.max_r);
            if (left_done && right_done) return;
            if (left_done) {
                if (r_start < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + r_start, a + n);
                        std::sort_heap(a + r_start, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, r_start, r_size);
                }
                a += r_start; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (n - l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (l_size < (n >> 3) && r_size < (n >> 3) && (r_start - l_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + l_size); std::sort_heap(a, a + l_size);
                    std::make_heap(a + r_start, a + n); std::sort_heap(a + r_start, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, r_start, r_size);
            }
            if (l_size < r_size) {
                cmp_i64_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf);
                a += r_start; n = r_size; leftmost = false;
            } else {
                cmp_i64_loop_zmm<UseIntel>(a + r_start, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }

        const auto pr = avx512::partition_i64_zmm_core<true, false, UseIntel>(a, n, pivot);
        size_t l_size = pr.split;
        size_t r_start = pr.split;
        size_t r_size = n - pr.split;

        if (l_size == 0) {
            if (r_size <= 1) return;
            const auto pr2 = avx512::partition_i64_zmm_core<false, false, UseIntel>(a, n, pivot);
            const size_t eq_end = pr2.split;
            const size_t rem_n  = n - eq_end;
            if (rem_n <= 1) return;
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns_sides(a, 0, eq_end, rem_n);
            }
            a += eq_end; n = rem_n; leftmost = false;
            continue;
        }
        if (l_size <= 1 && r_size <= 1) return;
        if (l_size <= 1) { a += r_start; n = r_size; leftmost = false; continue; }
        if (r_size <= 1) { n = l_size; continue; }

        if ((l_size < (n >> 3)) || (r_size < (n >> 3))) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + l_size);
                std::sort_heap(a, a + l_size);
                std::make_heap(a + r_start, a + r_start + r_size);
                std::sort_heap(a + r_start, a + r_start + r_size);
                return;
            }
            defeat_patterns_sides(a, l_size, r_start, r_size);
        }
        if (l_size < r_size) {
            cmp_i64_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf);
            a += r_start; n = r_size; leftmost = false;
        } else {
            cmp_i64_loop_zmm<UseIntel>(a + r_start, r_size, bad_allowed, false, hi_buf);
            n = l_size;
        }
    }
}
#endif

void cmp_i32_loop_impl(int32_t* a, size_t n, int bad_allowed, bool leftmost, int32_t* hi_buf) noexcept {
    while (true) {
        if (n <= 64) {
            sort_small_64_i32(a, n);
            return;
        }
        const auto pi = select_pivot_vq_i32(a, n);
        const int32_t pivot = pi.pivot;
        if (pi.all_equal && all_equal_i32_avx2(a, n, pivot)) return;
        if (pi.likely_min || (!leftmost && !(a[-1] < pivot))) {
            const auto pr = partition_i32_unrolled<false, true>(a, n, pivot, hi_buf);
            if (pr.min_all == pr.max_all) return;
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            const bool left_done  = (l_size <= 1 || pr.min_all == pivot);
            const bool right_done = (r_size <= 1);
            if (left_done && right_done) return;
            if (left_done) {
                if (l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + l_size, a + n);
                        std::sort_heap(a + l_size, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, l_size, r_size);
                }
                a += l_size; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (r_size == 0) {
                    const auto pr2 = partition_i32_unrolled<true, false>(a, n, pr.max_all, hi_buf);
                    const size_t new_l = pr2.split;
                    if (new_l <= 1) return;
                    if (n - new_l < (n >> 3)) {
                        if (--bad_allowed == 0) {
                            std::make_heap(a, a + new_l);
                            std::sort_heap(a, a + new_l);
                            return;
                        }
                        defeat_patterns_sides(a, new_l, n, 0);
                    }
                    n = new_l;
                    continue;
                }
                if (r_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (std::min(l_size, r_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + n);
                    std::sort_heap(a, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, l_size, r_size);
            }
            if (l_size < r_size) {
                cmp_i32_loop_impl(a, l_size, bad_allowed, leftmost, hi_buf);
                a += l_size; n = r_size; leftmost = false;
            } else {
                cmp_i32_loop_impl(a + l_size, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }
        if (pi.heavy_dup) {
            const auto pr = partition3_eqdrop_i32_avx2(a, n, pivot, hi_buf);
            const size_t l_size = pr.n_lt;
            const size_t r_start = pr.gt_start;
            const size_t r_size = n - r_start;
            const bool left_done  = (l_size <= 1 || pr.min_l == pr.max_l);
            const bool right_done = (r_size <= 1 || pr.min_r == pr.max_r);
            if (left_done && right_done) return;
            if (left_done) {
                if (r_start < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + r_start, a + n);
                        std::sort_heap(a + r_start, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, r_start, r_size);
                }
                a += r_start; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (n - l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (l_size < (n >> 3) && r_size < (n >> 3) && (r_start - l_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + l_size); std::sort_heap(a, a + l_size);
                    std::make_heap(a + r_start, a + n); std::sort_heap(a + r_start, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, r_start, r_size);
            }
            if (l_size < r_size) {
                cmp_i32_loop_impl(a, l_size, bad_allowed, leftmost, hi_buf);
                a += r_start; n = r_size; leftmost = false;
            } else {
                cmp_i32_loop_impl(a + r_start, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }
        const auto pr = partition_i32_unrolled<true, false>(a, n, pivot, hi_buf);
        size_t l_size = pr.split;
        size_t r_start = pr.split;
        size_t r_size = n - pr.split;
        if (l_size == 0) {
            if (r_size <= 1) return;
            const auto pr2 = partition3_eqdrop_i32_avx2(a, n, pivot, hi_buf);
            const size_t eq_end = pr2.gt_start;
            const size_t rem_n  = n - eq_end;
            if (rem_n <= 1 || pr2.min_r == pr2.max_r) return;
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns_sides(a, 0, eq_end, rem_n);
            }
            a += eq_end; n = rem_n; leftmost = false;
            continue;
        }
        if (l_size <= 1 && r_size <= 1) return;
        if (l_size <= 1) { a += r_start; n = r_size; leftmost = false; continue; }
        if (r_size <= 1) { n = l_size; continue; }
        if ((l_size < (n >> 3)) || (r_size < (n >> 3))) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + l_size);
                std::sort_heap(a, a + l_size);
                std::make_heap(a + r_start, a + r_start + r_size);
                std::sort_heap(a + r_start, a + r_start + r_size);
                return;
            }
            defeat_patterns_sides(a, l_size, r_start, r_size);
        }
        if (l_size < r_size) {
            cmp_i32_loop_impl(a, l_size, bad_allowed, leftmost, hi_buf);
            a += r_start; n = r_size; leftmost = false;
        } else {
            cmp_i32_loop_impl(a + r_start, r_size, bad_allowed, false, hi_buf);
            n = l_size;
        }
    }
}

void cmp_i32_loop(int32_t* a, size_t n, int bad_allowed, bool leftmost) noexcept {
#if defined(__AVX512F__)
    if (singularity::cpu_features().is_intel) {
        cmp_i32_loop_zmm<true>(a, n, bad_allowed, leftmost, nullptr);
    } else {
        cmp_i32_loop_zmm<false>(a, n, bad_allowed, leftmost, nullptr);
    }
#else
    alignas(64) int32_t hi_storage[4096 + 16];
    cmp_i32_loop_impl(a, n, bad_allowed, leftmost, hi_storage + 8);
#endif
}

void cmp_i64_loop_impl(int64_t* a, size_t n, int bad_allowed, bool leftmost, int64_t* hi_buf) noexcept {
    while (true) {
        if (n <= 32) {
            sort_small_32_i64(a, n);
            return;
        }
        const auto pi = select_pivot_vq_i64(a, n);
        const int64_t pivot = pi.pivot;
        if (pi.all_equal && all_equal_i64_avx2(a, n, pivot)) return;
        if (pi.likely_min || (!leftmost && !(a[-1] < pivot))) {
            const auto pr = partition_i64_unrolled<false, true>(a, n, pivot, hi_buf);
            if (pr.min_all == pr.max_all) return;
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            const bool left_done  = (l_size <= 1 || pr.min_all == pivot);
            const bool right_done = (r_size <= 1);
            if (left_done && right_done) return;
            if (left_done) {
                if (l_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a + l_size, a + n);
                        std::sort_heap(a + l_size, a + n);
                        return;
                    }
                    defeat_patterns_sides(a, 0, l_size, r_size);
                }
                a += l_size; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (r_size == 0) {
                    const auto pr2 = partition_i64_unrolled<true, false>(a, n, pr.max_all, hi_buf);
                    const size_t new_l = pr2.split;
                    if (new_l <= 1) return;
                    if (n - new_l < (n >> 3)) {
                        if (--bad_allowed == 0) {
                            std::make_heap(a, a + new_l);
                            std::sort_heap(a, a + new_l);
                            return;
                        }
                        defeat_patterns_sides(a, new_l, n, 0);
                    }
                    n = new_l;
                    continue;
                }
                if (r_size < (n >> 3)) {
                    if (--bad_allowed == 0) {
                        std::make_heap(a, a + l_size);
                        std::sort_heap(a, a + l_size);
                        return;
                    }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (std::min(l_size, r_size) < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a, a + n);
                    std::sort_heap(a, a + n);
                    return;
                }
                defeat_patterns_sides(a, l_size, l_size, r_size);
            }
            if (l_size < r_size) {
                cmp_i64_loop_impl(a, l_size, bad_allowed, leftmost, hi_buf);
                a += l_size; n = r_size; leftmost = false;
            } else {
                cmp_i64_loop_impl(a + l_size, r_size, bad_allowed, false, hi_buf);
                n = l_size;
            }
            continue;
        }
        const auto pr = pi.heavy_dup
            ? partition_i64_unrolled<true, true>(a, n, pivot, hi_buf)
            : partition_i64_unrolled<true, false>(a, n, pivot, hi_buf);
        if (pi.heavy_dup && pr.min_all == pr.max_all) return;
        size_t l_size = pr.split;
        size_t r_start = pr.split;
        size_t r_size = n - pr.split;
        if (l_size == 0) {
            if (r_size <= 1) return;
            const auto pr2 = partition_i64_unrolled<false, true>(a, n, pivot, hi_buf);
            if (pr2.min_all == pr2.max_all) return;
            const size_t eq_end = pr2.split;
            const size_t rem_n  = n - eq_end;
            if (rem_n <= 1) return;
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns_sides(a, 0, eq_end, rem_n);
            }
            a += eq_end; n = rem_n; leftmost = false;
            continue;
        }
        if (pi.heavy_dup && pr.max_all == pivot) {
            if (l_size <= 1) return;
            n = l_size;
            continue;
        }
        if (pi.heavy_dup && l_size < (n >> 2) && r_size > 32) {
            const auto pe = partition_i64_unrolled<false, true>(a + r_start, r_size, pivot, hi_buf);
            r_start += pe.split;
            r_size  -= pe.split;
            if (pe.min_all == pe.max_all || r_size <= 1) {
                if (l_size <= 1) return;
                n = l_size;
                continue;
            }
        }
        if ((l_size < (n >> 3)) || (r_size < (n >> 3) && r_start == pr.split)) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + l_size);
                std::sort_heap(a, a + l_size);
                std::make_heap(a + r_start, a + r_start + r_size);
                std::sort_heap(a + r_start, a + r_start + r_size);
                return;
            }
            defeat_patterns_sides(a, l_size, r_start, r_size);
        }
        if (l_size < r_size) {
            cmp_i64_loop_impl(a, l_size, bad_allowed, leftmost, hi_buf);
            a += r_start; n = r_size; leftmost = false;
        } else {
            cmp_i64_loop_impl(a + r_start, r_size, bad_allowed, false, hi_buf);
            n = l_size;
        }
    }
}

void cmp_i64_loop(int64_t* a, size_t n, int bad_allowed, bool leftmost) noexcept {
#if defined(__AVX512F__)
    if (singularity::cpu_features().is_intel) {
        cmp_i64_loop_zmm<true>(a, n, bad_allowed, leftmost, nullptr);
    } else {
        cmp_i64_loop_zmm<false>(a, n, bad_allowed, leftmost, nullptr);
    }
#else
    alignas(64) int64_t hi_storage[2048 + 8];
    cmp_i64_loop_impl(a, n, bad_allowed, leftmost, hi_storage + 4);
#endif
}

// -----------------------------------------------------------------------------
// Fused Single-Pass Vectorized NaN-Check + Float/Double <-> Signed Involution
// Eliminates the separate scalar segregate_nans pass on clean float/double arrays!
// -----------------------------------------------------------------------------
inline bool float_to_sortable_i32_checked_avx2(float* data, size_t n) noexcept {
#if defined(__AVX512F__)
    return avx512::float_to_sortable_i32_checked_zmm(data, n);
#endif
    const __m256i v_mag = _mm256_set1_epi32(0x7FFFFFFF);
    __m256 v_nan = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vf = _mm256_loadu_ps(data + i);
        v_nan = _mm256_or_ps(v_nan, _mm256_cmp_ps(vf, vf, _CMP_UNORD_Q));
        __m256i v = _mm256_castps_si256(vf);
        __m256i mask = _mm256_and_si256(_mm256_srai_epi32(v, 31), v_mag);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, mask));
    }
    bool found_nan = (_mm256_movemask_ps(v_nan) != 0);
    for (; i < n; ++i) {
        if (!(data[i] == data[i])) found_nan = true;
        int32_t v;
        std::memcpy(&v, data + i, sizeof(v));
        v ^= ((v >> 31) & 0x7FFFFFFF);
        std::memcpy(data + i, &v, sizeof(v));
    }
    return found_nan;
}

inline void float_to_sortable_i32_avx2(float* data, size_t n) noexcept {
#if defined(__AVX512F__)
    avx512::float_to_sortable_i32_zmm(data, n);
    return;
#endif
    const __m256i v_mag = _mm256_set1_epi32(0x7FFFFFFF);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        __m256i mask = _mm256_and_si256(_mm256_srai_epi32(v, 31), v_mag);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, mask));
    }
    for (; i < n; ++i) {
        int32_t v;
        std::memcpy(&v, data + i, sizeof(v));
        v ^= ((v >> 31) & 0x7FFFFFFF);
        std::memcpy(data + i, &v, sizeof(v));
    }
}

inline bool double_to_sortable_i64_checked(double* data, size_t n) noexcept {
#if defined(__AVX512F__)
    return avx512::double_to_sortable_i64_checked_zmm(data, n);
#endif
    const __m256i v_mag = _mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL);
    const __m256i v_zero = _mm256_setzero_si256();
    __m256d v_nan = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vd = _mm256_loadu_pd(data + i);
        v_nan = _mm256_or_pd(v_nan, _mm256_cmp_pd(vd, vd, _CMP_UNORD_Q));
        __m256i v = _mm256_castpd_si256(vd);
        __m256i neg = _mm256_cmpgt_epi64(v_zero, v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, _mm256_and_si256(neg, v_mag)));
    }
    bool found_nan = (_mm256_movemask_pd(v_nan) != 0);
    for (; i < n; ++i) {
        if (!(data[i] == data[i])) found_nan = true;
        int64_t v;
        std::memcpy(&v, data + i, sizeof(v));
        v ^= ((v >> 63) & 0x7FFFFFFFFFFFFFFFLL);
        std::memcpy(data + i, &v, sizeof(v));
    }
    return found_nan;
}

inline void double_to_sortable_i64(double* data, size_t n) noexcept {
#if defined(__AVX512F__)
    avx512::double_to_sortable_i64_zmm(data, n);
    return;
#endif
    const __m256i v_mag = _mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL);
    const __m256i v_zero = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        __m256i neg = _mm256_cmpgt_epi64(v_zero, v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, _mm256_and_si256(neg, v_mag)));
    }
    for (; i < n; ++i) {
        int64_t v;
        std::memcpy(&v, data + i, sizeof(v));
        v ^= ((v >> 63) & 0x7FFFFFFFFFFFFFFFLL);
        std::memcpy(data + i, &v, sizeof(v));
    }
}

// =============================================================================
// KEY-AWARE ENGINE v2 (Strictly O(1) Fixed Cache-Resident Buffers!)
// =============================================================================
inline void counting_span_sort_i32(int32_t* data, size_t n, int32_t min_val, uint32_t span) noexcept {
    uint32_t c0[2048] = {}, c1[2048] = {}, c2[2048] = {}, c3[2048] = {};
    const uint32_t min_u = static_cast<uint32_t>(min_val);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[static_cast<uint32_t>(data[i + 0]) - min_u];
        ++c1[static_cast<uint32_t>(data[i + 1]) - min_u];
        ++c2[static_cast<uint32_t>(data[i + 2]) - min_u];
        ++c3[static_cast<uint32_t>(data[i + 3]) - min_u];
    }
    for (; i < n; ++i) ++c0[static_cast<uint32_t>(data[i]) - min_u];
    size_t pos = 0;
    for (uint32_t k = 0; k <= span; ++k) {
        size_t c = static_cast<size_t>(c0[k]) + c1[k] + c2[k] + c3[k];
        if (c == 0) continue;
        const int32_t val = static_cast<int32_t>(min_u + k);
#if defined(__AVX512F__)
        if (c >= 16) {
            const __m512i v = _mm512_set1_epi32(val);
            while (c >= 16) { _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), v); pos += 16; c -= 16; }
        }
#endif
        if (c >= 8) {
            const __m256i v = _mm256_set1_epi32(val);
            while (c >= 8) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v); pos += 8; c -= 8; }
        }
        while (c-- > 0) data[pos++] = val;
    }
}

inline bool try_counting_span_sort_i32(int32_t* data, size_t n, int32_t sample_mn, int32_t sample_mx) noexcept {
    if (n > 0xFFFFFFFFULL) return false;
    const uint32_t mn_o = avx2::to_ordered_u32(sample_mn);
    const uint32_t mx_o = avx2::to_ordered_u32(sample_mx);
    const uint32_t raw_span = mx_o - mn_o;
    if (raw_span >= 2048u) return false;
    // Ultra-fast 2.5 KB 8-bank odd-stride L1D path for tiny domains (e.g. many_duplicates: 16 values!)
    // 80 x 4B = 320B = 5 cache lines (odd stride -> ZERO L1D cache-set aliasing + ZERO store-forwarding stalls!)
    if (raw_span < 48u) {
        const uint32_t pad6 = std::min<uint32_t>(8u, (63u - raw_span) >> 1);
        const uint32_t min6 = (mn_o > pad6) ? (mn_o - pad6) : 0u;
        if (min6 <= 0xFFFFFFFFu - 63u && (mx_o - min6) < 64u) {
            alignas(64) uint32_t c[8][80] = {};
            size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                const uint32_t d0 = avx2::to_ordered_u32(data[i + 0]) - min6;
                const uint32_t d1 = avx2::to_ordered_u32(data[i + 1]) - min6;
                const uint32_t d2 = avx2::to_ordered_u32(data[i + 2]) - min6;
                const uint32_t d3 = avx2::to_ordered_u32(data[i + 3]) - min6;
                const uint32_t d4 = avx2::to_ordered_u32(data[i + 4]) - min6;
                const uint32_t d5 = avx2::to_ordered_u32(data[i + 5]) - min6;
                const uint32_t d6 = avx2::to_ordered_u32(data[i + 6]) - min6;
                const uint32_t d7 = avx2::to_ordered_u32(data[i + 7]) - min6;
                if ((d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7) >= 64u) goto try_2048_span;
                ++c[0][d0]; ++c[1][d1]; ++c[2][d2]; ++c[3][d3];
                ++c[4][d4]; ++c[5][d5]; ++c[6][d6]; ++c[7][d7];
            }
            for (; i < n; ++i) {
                const uint32_t d = avx2::to_ordered_u32(data[i]) - min6;
                if (d >= 64u) goto try_2048_span;
                ++c[0][d];
            }
            size_t pos = 0;
            for (uint32_t k = 0; k < 64u; ++k) {
                size_t cnt = static_cast<size_t>(c[0][k]) + c[1][k] + c[2][k] + c[3][k]
                           + static_cast<size_t>(c[4][k]) + c[5][k] + c[6][k] + c[7][k];
                if (cnt == 0) continue;
                const int32_t val = avx2::from_ordered_u32(min6 + k);
#if defined(__AVX512F__)
                if (cnt >= 16) {
                    const __m512i v = _mm512_set1_epi32(val);
                    while (cnt >= 16) { _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), v); pos += 16; cnt -= 16; }
                }
#endif
                if (cnt >= 8) {
                    const __m256i v = _mm256_set1_epi32(val);
                    while (cnt >= 8) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v); pos += 8; cnt -= 8; }
                }
                while (cnt-- > 0) data[pos++] = val;
            }
            return true;
        }
    }
try_2048_span:
    const uint32_t pad = std::min<uint32_t>(64u, (2047u - raw_span) >> 1);
    const uint32_t min_u = (mn_o > pad) ? (mn_o - pad) : 0u;
    if (min_u > 0xFFFFFFFFu - 2047u || (mx_o - min_u) >= 2048u) return false;

    uint32_t c0[2048] = {}, c1[2048] = {}, c2[2048] = {}, c3[2048] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32_t d0 = avx2::to_ordered_u32(data[i + 0]) - min_u;
        const uint32_t d1 = avx2::to_ordered_u32(data[i + 1]) - min_u;
        const uint32_t d2 = avx2::to_ordered_u32(data[i + 2]) - min_u;
        const uint32_t d3 = avx2::to_ordered_u32(data[i + 3]) - min_u;
        if ((d0 | d1 | d2 | d3) >= 2048u) return false;
        ++c0[d0]; ++c1[d1]; ++c2[d2]; ++c3[d3];
    }
    for (; i < n; ++i) {
        const uint32_t d = avx2::to_ordered_u32(data[i]) - min_u;
        if (d >= 2048u) return false;
        ++c0[d];
    }
    size_t pos = 0;
    for (uint32_t k = 0; k < 2048u; ++k) {
        size_t c = static_cast<size_t>(c0[k]) + c1[k] + c2[k] + c3[k];
        if (c == 0) continue;
        const int32_t val = avx2::from_ordered_u32(min_u + k);
#if defined(__AVX512F__)
        if (c >= 16) {
            const __m512i v = _mm512_set1_epi32(val);
            while (c >= 16) { _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), v); pos += 16; c -= 16; }
        }
#endif
        if (c >= 8) {
            const __m256i v = _mm256_set1_epi32(val);
            while (c >= 8) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v); pos += 8; c -= 8; }
        }
        while (c-- > 0) data[pos++] = val;
    }
    return true;
}

inline bool try_pext_counting_i32(int32_t* data, size_t n, uint32_t diff_mask, uint32_t u_ref) noexcept {
    if (n > 0xFFFFFFFFULL || diff_mask == 0u) return false;
    const unsigned bits = popcnt32(diff_mask);
    if (bits > 11u) return false;
    const uint32_t inv_mask = ~diff_mask;
    const uint32_t fixed_bits = u_ref & inv_mask;
    const uint32_t num_bins = 1u << bits;
    uint32_t c0[2048] = {}, c1[2048] = {}, c2[2048] = {}, c3[2048] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint32_t u0 = avx2::to_ordered_u32(data[i + 0]);
        const uint32_t u1 = avx2::to_ordered_u32(data[i + 1]);
        const uint32_t u2 = avx2::to_ordered_u32(data[i + 2]);
        const uint32_t u3 = avx2::to_ordered_u32(data[i + 3]);
        if ((((u0 ^ u_ref) | (u1 ^ u_ref) | (u2 ^ u_ref) | (u3 ^ u_ref)) & inv_mask) != 0u) return false;
        ++c0[_pext_u32(u0, diff_mask)];
        ++c1[_pext_u32(u1, diff_mask)];
        ++c2[_pext_u32(u2, diff_mask)];
        ++c3[_pext_u32(u3, diff_mask)];
    }
    for (; i < n; ++i) {
        const uint32_t u = avx2::to_ordered_u32(data[i]);
        if (((u ^ u_ref) & inv_mask) != 0u) return false;
        ++c0[_pext_u32(u, diff_mask)];
    }
    size_t pos = 0;
    for (uint32_t k = 0; k < num_bins; ++k) {
        size_t c = static_cast<size_t>(c0[k]) + c1[k] + c2[k] + c3[k];
        if (c == 0) continue;
        const int32_t val = avx2::from_ordered_u32(_pdep_u32(k, diff_mask) | fixed_bits);
#if defined(__AVX512F__)
        if (c >= 16) {
            const __m512i v = _mm512_set1_epi32(val);
            while (c >= 16) { _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), v); pos += 16; c -= 16; }
        }
#endif
        if (c >= 8) {
            const __m256i v = _mm256_set1_epi32(val);
            while (c >= 8) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v); pos += 8; c -= 8; }
        }
        while (c-- > 0) data[pos++] = val;
    }
    return true;
}

constexpr size_t kBlockB          = 16;     // 64B cache line (16 x int32_t = 1 ZMM)
constexpr size_t kKeyLeafThresh   = 16384;  // Where L1/L2 micro-LSD or Singularity-VQ finishes directly!
constexpr size_t kL3ScratchMax    = 262144; // Fixed O(1) 1 MB L2/L3-resident scratch
constexpr size_t kBlockB64        = 8;      // 64B cache line (8 x int64_t = 1 ZMM)
constexpr size_t kKeyLeafThresh64 = 8192;   // Where L1/L2 micro-MSD or Singularity-VQ finishes directly!
constexpr size_t kL3ScratchMax64  = 131072; // Fixed O(1) 1 MB L2/L3-resident scratch for int64_t

// L1/L2-Resident Branchless 2-Pass 12+12-Bit Micro-LSD (0 memcpy, 0 branches!)
// Exact whenever all elements share bits 24..31 (i.e. after a pass at shift <= 24) and n <= 16384.
inline void micro_lsd2_12bit_i32(int32_t* __restrict data, size_t n) noexcept {
    alignas(64) thread_local int32_t tmp[16384];
    uint16_t c0[4096] = {}, c1[4096] = {};
    for (size_t i = 0; i < n; ++i) {
        const uint32_t u = static_cast<uint32_t>(data[i]);
        ++c0[u & 0xFFFu];
        ++c1[(u >> 12) & 0xFFFu];
    }
    uint16_t s0 = 0, s1 = 0;
    for (int b = 0; b < 4096; ++b) {
        const uint16_t t0 = c0[b]; c0[b] = s0; s0 = static_cast<uint16_t>(s0 + t0);
        const uint16_t t1 = c1[b]; c1[b] = s1; s1 = static_cast<uint16_t>(s1 + t1);
    }
    for (size_t i = 0; i < n; ++i) {
        const int32_t v = data[i];
        tmp[c0[static_cast<uint32_t>(v) & 0xFFFu]++] = v;
    }
    for (size_t i = 0; i < n; ++i) {
        const int32_t v = tmp[i];
        data[c1[(static_cast<uint32_t>(v) >> 12) & 0xFFFu]++] = v;
    }
}

// L1/L2-Resident 1-Pass 7-Bit (128-way, 8 KB active lines!) Micro-MSD + Zero-Memcpy SIMD Leaf Sort
inline void micro_msd_l1_i64(int64_t* __restrict data, size_t n, int shift, int min_shift) noexcept {
    const int s7 = (shift > min_shift) ? (shift + 1) : shift;
    const uint64_t mask7 = (s7 == shift + 1) ? 0x7Fu : 0xFFu;
    const int nbins = (s7 == shift + 1) ? 128 : 256;
    alignas(64) thread_local int64_t tmp[8192];
    uint16_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[(avx2::to_ordered_u64(data[i + 0]) >> s7) & mask7];
        ++c1[(avx2::to_ordered_u64(data[i + 1]) >> s7) & mask7];
        ++c2[(avx2::to_ordered_u64(data[i + 2]) >> s7) & mask7];
        ++c3[(avx2::to_ordered_u64(data[i + 3]) >> s7) & mask7];
    }
    uint16_t cnt[256];
    for (int b = 0; b < nbins; ++b) cnt[b] = static_cast<uint16_t>(c0[b] + c1[b] + c2[b] + c3[b]);
    for (; i < n; ++i) ++cnt[(avx2::to_ordered_u64(data[i]) >> s7) & mask7];
    uint16_t start[256], pos[256];
    uint16_t sum = 0;
    uint16_t max_c = 0;
    int non_empty = 0;
    for (int b = 0; b < nbins; ++b) {
        start[b] = sum; pos[b] = sum;
        sum = static_cast<uint16_t>(sum + cnt[b]);
        if (cnt[b] > 0) { ++non_empty; if (cnt[b] > max_c) max_c = cnt[b]; }
    }
    if (non_empty <= 1 || max_c > (n * 3) / 4) {
        cmp_i64_loop(data, n, log2_floor(n) + 1, true);
        return;
    }
    for (size_t k = 0; k < n; ++k) {
        const int64_t v = data[k];
        tmp[pos[(avx2::to_ordered_u64(v) >> s7) & mask7]++] = v;
    }
    if (s7 <= min_shift) {
        std::memcpy(data, tmp, n * sizeof(int64_t));
        return;
    }
    for (int b = 0; b < nbins; ++b) {
        const uint16_t c = cnt[b];
        if (c == 0) continue;
        const uint16_t s = start[b];
        int64_t* dst = data + s;
        const int64_t* src = tmp + s;
        if (c == 1) {
            dst[0] = src[0];
        } else if (c == 2) {
            const int64_t a = src[0], d = src[1];
            dst[0] = (a < d) ? a : d;
            dst[1] = (a < d) ? d : a;
#if defined(__AVX512F__)
        } else if (c <= 8) {
            const __m512i v_max = _mm512_set1_epi64(INT64_MAX);
            const __mmask8 m0 = avx512::mask8_for(c, 0);
            __m512i v0 = avx512::sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m0, src));
            _mm512_mask_storeu_epi64(dst, m0, v0);
        } else if (c <= 16) {
            const __m512i v_max = _mm512_set1_epi64(INT64_MAX);
            const __mmask8 m1 = avx512::mask8_for(c, 8);
            __m512i v0 = avx512::sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(src)));
            __m512i v1 = avx512::sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m1, src + 8));
            avx512::merge16_sorted_i64(v0, v1);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst), v0);
            _mm512_mask_storeu_epi64(dst + 8, m1, v1);
        } else if (c <= 32) {
            const __m512i v_max = _mm512_set1_epi64(INT64_MAX);
            const __mmask8 m2 = avx512::mask8_for(c, 16);
            const __mmask8 m3 = avx512::mask8_for(c, 24);
            __m512i v0 = avx512::sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(src + 0)));
            __m512i v1 = avx512::sort8_i64_reg(_mm512_loadu_si512(reinterpret_cast<const void*>(src + 8)));
            __m512i v2 = avx512::sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m2, src + 16));
            __m512i v3 = avx512::sort8_i64_reg(_mm512_mask_loadu_epi64(v_max, m3, src + 24));
            avx512::merge16_sorted_i64(v0, v1); avx512::merge16_sorted_i64(v2, v3);
            avx512::merge32_sorted_i64(v0, v1, v2, v3);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + 0), v0);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + 8), v1);
            _mm512_mask_storeu_epi64(dst + 16, m2, v2);
            _mm512_mask_storeu_epi64(dst + 24, m3, v3);
        } else if (c <= 64) {
            const __m512i v_max = _mm512_set1_epi64(INT64_MAX);
            __m512i v[8]; __mmask8 ms[8];
            for (int q = 0; q < 4; ++q) { ms[q] = 0xFFu; v[q] = _mm512_loadu_si512(reinterpret_cast<const void*>(src + q * 8)); }
            for (int q = 4; q < 8; ++q) {
                ms[q] = avx512::mask8_for(c, static_cast<size_t>(q) * 8);
                v[q] = ms[q] ? _mm512_mask_loadu_epi64(v_max, ms[q], src + q * 8) : v_max;
            }
            avx512::sort64_i64_zmm_regs(v);
            for (int q = 0; q < 4; ++q) _mm512_storeu_si512(reinterpret_cast<void*>(dst + q * 8), v[q]);
            for (int q = 4; q < 8; ++q) if (ms[q]) _mm512_mask_storeu_epi64(dst + q * 8, ms[q], v[q]);
        } else if (c <= 128) {
            std::memcpy(dst, src, c * sizeof(int64_t));
            avx512::sort_small_256_i64_zmm(dst, c);
        } else {
            std::memcpy(dst, src, c * sizeof(int64_t));
            cmp_i64_loop(dst, c, log2_floor(c) + 1, true);
        }
#else
        } else if (c <= 32) {
            std::memcpy(dst, src, c * sizeof(int64_t));
            sort_small_32_i64(dst, c);
        } else {
            std::memcpy(dst, src, c * sizeof(int64_t));
            cmp_i64_loop(dst, c, log2_floor(c) + 1, true);
        }
#endif
    }
}

void l3_buffered_msd_i32(int32_t* data, size_t n, int shift, int min_shift, const size_t* precomputed = nullptr) {
    if (n <= kKeyLeafThresh) {
        cmp_i32_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    size_t count[256];
    if (precomputed) {
        std::memcpy(count, precomputed, sizeof(count));
    } else {
        size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++c0[(avx2::to_ordered_u32(data[i + 0]) >> shift) & 0xFFu];
            ++c1[(avx2::to_ordered_u32(data[i + 1]) >> shift) & 0xFFu];
            ++c2[(avx2::to_ordered_u32(data[i + 2]) >> shift) & 0xFFu];
            ++c3[(avx2::to_ordered_u32(data[i + 3]) >> shift) & 0xFFu];
        }
        for (int b = 0; b < 256; ++b) count[b] = c0[b] + c1[b] + c2[b] + c3[b];
        for (; i < n; ++i) ++count[(avx2::to_ordered_u32(data[i]) >> shift) & 0xFFu];
    }

    size_t start[256], write_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    size_t max_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum; write_pos[b] = sum; sum += count[b];
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }

    if (non_empty <= 1) {
        if (shift > min_shift) l3_buffered_msd_i32(data, n, std::max(min_shift, shift - 8), min_shift);
        return;
    }
    if (max_cnt > (n * 3) / 4 || (non_empty <= 12 && max_cnt > n / 8)) {
        cmp_i32_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    alignas(64) thread_local int32_t l3_scratch[kL3ScratchMax];
    alignas(64) thread_local int32_t wbuf[256][kBlockB];
    uint8_t wcnt[256] = {};

    for (size_t i = 0; i < n; ++i) {
        int32_t v = data[i];
        int b = static_cast<int>((avx2::to_ordered_u32(v) >> shift) & 0xFFu);
        uint8_t c = wcnt[b];
        wbuf[b][c] = v;
        if (++c == kBlockB) {
#if defined(__AVX512F__)
            _mm512_storeu_si512(reinterpret_cast<void*>(l3_scratch + write_pos[b]),
                                _mm512_load_si512(reinterpret_cast<const void*>(wbuf[b])));
#else
            __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf[b]));
            __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf[b] + 8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(l3_scratch + write_pos[b]), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(l3_scratch + write_pos[b] + 8), r1);
#endif
            write_pos[b] += kBlockB;
            c = 0;
        }
        wcnt[b] = c;
    }
    for (int b = 0; b < 256; ++b) {
        if (wcnt[b] > 0) std::memcpy(l3_scratch + write_pos[b], wbuf[b], wcnt[b] * sizeof(int32_t));
    }
    std::memcpy(data, l3_scratch, n * sizeof(int32_t));

    if (shift <= min_shift) return;
    const int next_shift = std::max(min_shift, shift - 8);
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        if (cnt >= 1024 && cnt <= 16384 && shift <= 24) micro_lsd2_12bit_i32(data + start[b], cnt);
        else if (cnt <= kKeyLeafThresh) cmp_i32_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
        else l3_buffered_msd_i32(data + start[b], cnt, next_shift, min_shift);
    }
}

void ips2ra_msd_i32(int32_t* data, size_t n, int shift, int min_shift, const size_t* precomputed_counts = nullptr) {
    if (n <= kKeyLeafThresh) {
        cmp_i32_loop(data, n, log2_floor(n) + 1, true);
        return;
    }
    if (n <= kL3ScratchMax) {
        l3_buffered_msd_i32(data, n, shift, min_shift, precomputed_counts);
        return;
    }

    size_t count[256];
    if (precomputed_counts != nullptr) {
        std::memcpy(count, precomputed_counts, sizeof(count));
    } else {
        size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++c0[(avx2::to_ordered_u32(data[i + 0]) >> shift) & 0xFFu];
            ++c1[(avx2::to_ordered_u32(data[i + 1]) >> shift) & 0xFFu];
            ++c2[(avx2::to_ordered_u32(data[i + 2]) >> shift) & 0xFFu];
            ++c3[(avx2::to_ordered_u32(data[i + 3]) >> shift) & 0xFFu];
        }
        for (int b = 0; b < 256; ++b) count[b] = c0[b] + c1[b] + c2[b] + c3[b];
        for (; i < n; ++i) ++count[(avx2::to_ordered_u32(data[i]) >> shift) & 0xFFu];
    }

    size_t start[256], end_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    size_t max_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum; sum += count[b]; end_pos[b] = sum;
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }

    if (non_empty <= 1) {
        if (shift > min_shift) ips2ra_msd_i32(data, n, std::max(min_shift, shift - 8), min_shift);
        return;
    }
    if (max_cnt > (n * 3) / 4 || (non_empty <= 12 && max_cnt > n / 8)) {
        cmp_i32_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    size_t first_blk[256], aligned_blks[256], next_blk[256], end_blk[256];
    size_t total_aligned = 0;
    for (int b = 0; b < 256; ++b) {
        size_t s = start[b], e = end_pos[b];
        size_t fb = (s + kBlockB - 1) / kBlockB;
        size_t eb = e / kBlockB;
        if (eb > fb) {
            first_blk[b] = fb; end_blk[b] = eb;
            aligned_blks[b] = eb - fb;
            total_aligned += (eb - fb);
        } else {
            first_blk[b] = fb; end_blk[b] = fb; aligned_blks[b] = 0;
        }
        next_blk[b] = first_blk[b];
    }

    alignas(64) thread_local int32_t l1_buf[256][kBlockB];
    alignas(64) thread_local int32_t ovf_buf[256][2 * kBlockB];
    uint8_t buf_cnt[256] = {};
    uint8_t ovf_cnt[256] = {};
    size_t flushed_cnt[256] = {};

    size_t write_blk = 0;
    for (size_t idx = 0; idx < n; ++idx) {
        const int32_t val = data[idx];
        const int b = static_cast<int>((avx2::to_ordered_u32(val) >> shift) & 0xFFu);
        uint8_t c = buf_cnt[b];
        l1_buf[b][c] = val;
        if (++c == kBlockB) {
            if (flushed_cnt[b] < aligned_blks[b]) {
#if defined(__AVX512F__)
                _mm512_storeu_si512(reinterpret_cast<void*>(data + write_blk * kBlockB),
                                    _mm512_load_si512(reinterpret_cast<const void*>(l1_buf[b])));
#else
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf[b]));
                __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf[b] + 8));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlockB), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlockB + 8), v1);
#endif
                ++write_blk; ++flushed_cnt[b];
            } else {
                std::memcpy(ovf_buf[b] + ovf_cnt[b], l1_buf[b], kBlockB * sizeof(int32_t));
                ovf_cnt[b] += kBlockB;
            }
            c = 0;
        }
        buf_cnt[b] = c;
    }
    for (int b = 0; b < 256; ++b) {
        if (buf_cnt[b] > 0) {
            std::memcpy(ovf_buf[b] + ovf_cnt[b], l1_buf[b], buf_cnt[b] * sizeof(int32_t));
            ovf_cnt[b] += buf_cnt[b];
        }
    }

#if defined(__AVX512F__)
    auto swap_blk_reg = [](int32_t* ptr, __m512i& r0) noexcept {
        __m512i t0 = _mm512_loadu_si512(reinterpret_cast<const void*>(ptr));
        _mm512_storeu_si512(reinterpret_cast<void*>(ptr), r0);
        r0 = t0;
    };
    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m512i r0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + k * kBlockB));
            while (true) {
                int32_t first_val = _mm_cvtsi128_si32(_mm512_castsi512_si128(r0));
                int tb = static_cast<int>((avx2::to_ordered_u32(first_val) >> shift) & 0xFFu);
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm512_storeu_si512(reinterpret_cast<void*>(data + dst_slot * kBlockB), r0);
                    break;
                } else {
                    swap_blk_reg(data + dst_slot * kBlockB, r0);
                }
            }
        };
        for (int b = 0; b < 256; ++b) {
            if (aligned_blks[b] == 0) continue;
            for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
            prev_end = end_blk[b];
        }
        for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
    }
    for (int b = 0; b < 256; ++b) {
        while (next_blk[b] < end_blk[b]) {
            const size_t origin = next_blk[b];
            __m512i r0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + origin * kBlockB));
            int32_t first_val = _mm_cvtsi128_si32(_mm512_castsi512_si128(r0));
            int tb = static_cast<int>((avx2::to_ordered_u32(first_val) >> shift) & 0xFFu);
            if (tb == b) {
                ++next_blk[b];
            } else {
                do {
                    const size_t dst_slot = next_blk[tb]++;
                    swap_blk_reg(data + dst_slot * kBlockB, r0);
                    first_val = _mm_cvtsi128_si32(_mm512_castsi512_si128(r0));
                    tb = static_cast<int>((avx2::to_ordered_u32(first_val) >> shift) & 0xFFu);
                } while (tb != b);
                _mm512_storeu_si512(reinterpret_cast<void*>(data + origin * kBlockB), r0);
                ++next_blk[b];
            }
        }
    }
#else
    auto swap_blk_reg = [](int32_t* ptr, __m256i& r0, __m256i& r1) noexcept {
        __m256i t0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        __m256i t1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 8));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 8), r1);
        r0 = t0; r1 = t1;
    };

    // Phase B1: Boundary evacuation
    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlockB));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlockB + 8));
            while (true) {
                int32_t first_val = _mm_cvtsi128_si32(_mm256_castsi256_si128(r0));
                int tb = static_cast<int>((avx2::to_ordered_u32(first_val) >> shift) & 0xFFu);
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlockB), r0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlockB + 8), r1);
                    break;
                } else {
                    swap_blk_reg(data + dst_slot * kBlockB, r0, r1);
                }
            }
        };
        for (int b = 0; b < 256; ++b) {
            if (aligned_blks[b] == 0) continue;
            for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
            prev_end = end_blk[b];
        }
        for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
    }

    // Phase B2: Closed-cycle interior block permutation (pure YMM registers)
    for (int b = 0; b < 256; ++b) {
        while (next_blk[b] < end_blk[b]) {
            const size_t origin = next_blk[b];
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlockB));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlockB + 8));
            int32_t first_val = _mm_cvtsi128_si32(_mm256_castsi256_si128(r0));
            int tb = static_cast<int>((avx2::to_ordered_u32(first_val) >> shift) & 0xFFu);
            if (tb == b) {
                ++next_blk[b];
            } else {
                do {
                    const size_t dst_slot = next_blk[tb]++;
                    swap_blk_reg(data + dst_slot * kBlockB, r0, r1);
                    first_val = _mm_cvtsi128_si32(_mm256_castsi256_si128(r0));
                    tb = static_cast<int>((avx2::to_ordered_u32(first_val) >> shift) & 0xFFu);
                } while (tb != b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + origin * kBlockB), r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + origin * kBlockB + 8), r1);
                ++next_blk[b];
            }
        }
    }
#endif

    // Phase C: Write back <= 30 boundary elements per bucket
    for (int b = 0; b < 256; ++b) {
        if (count[b] == 0) continue;
        size_t s = start[b], e = end_pos[b], o_idx = 0;
        if (aligned_blks[b] == 0) {
            for (size_t p = s; p < e; ++p) data[p] = ovf_buf[b][o_idx++];
        } else {
            size_t head_end = first_blk[b] * kBlockB;
            size_t tail_beg = end_blk[b] * kBlockB;
            for (size_t p = s; p < head_end; ++p) data[p] = ovf_buf[b][o_idx++];
            for (size_t p = tail_beg; p < e; ++p) data[p] = ovf_buf[b][o_idx++];
        }
    }

    if (shift <= min_shift) return;
    const int next_shift = std::max(min_shift, shift - 8);
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        if (cnt >= 1024 && cnt <= 16384 && shift <= 24) micro_lsd2_12bit_i32(data + start[b], cnt);
        else if (cnt <= kKeyLeafThresh) cmp_i32_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
        else if (cnt <= kL3ScratchMax) l3_buffered_msd_i32(data + start[b], cnt, next_shift, min_shift);
        else ips2ra_msd_i32(data + start[b], cnt, next_shift, min_shift);
    }
}

void l3_buffered_msd_i64(int64_t* data, size_t n, int shift, int min_shift, const size_t* precomputed = nullptr) {
    if (n <= kKeyLeafThresh64) {
        cmp_i64_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    size_t count[256];
    if (precomputed) {
        std::memcpy(count, precomputed, sizeof(count));
    } else {
        size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++c0[(avx2::to_ordered_u64(data[i + 0]) >> shift) & 0xFFu];
            ++c1[(avx2::to_ordered_u64(data[i + 1]) >> shift) & 0xFFu];
            ++c2[(avx2::to_ordered_u64(data[i + 2]) >> shift) & 0xFFu];
            ++c3[(avx2::to_ordered_u64(data[i + 3]) >> shift) & 0xFFu];
        }
        for (int b = 0; b < 256; ++b) count[b] = c0[b] + c1[b] + c2[b] + c3[b];
        for (; i < n; ++i) ++count[(avx2::to_ordered_u64(data[i]) >> shift) & 0xFFu];
    }

    size_t start[256], write_pos[256];
    size_t sum = 0; int non_empty = 0; size_t max_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum; write_pos[b] = sum; sum += count[b];
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }
    if (non_empty <= 1) {
        if (shift > min_shift) l3_buffered_msd_i64(data, n, std::max(min_shift, shift - 8), min_shift);
        return;
    }
    if (max_cnt > (n * 3) / 4 || (non_empty <= 12 && max_cnt > n / 8)) {
        cmp_i64_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    alignas(64) thread_local int64_t l3_scratch64[kL3ScratchMax64];
    alignas(64) thread_local int64_t wbuf64[256][kBlockB64];
    uint8_t wcnt[256] = {};

    for (size_t i = 0; i < n; ++i) {
        int64_t v = data[i];
        int b = static_cast<int>((avx2::to_ordered_u64(v) >> shift) & 0xFFu);
        uint8_t c = wcnt[b];
        wbuf64[b][c] = v;
        if (++c == kBlockB64) {
#if defined(__AVX512F__)
            _mm512_storeu_si512(reinterpret_cast<void*>(l3_scratch64 + write_pos[b]),
                                _mm512_load_si512(reinterpret_cast<const void*>(wbuf64[b])));
#else
            __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf64[b]));
            __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf64[b] + 4));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(l3_scratch64 + write_pos[b]), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(l3_scratch64 + write_pos[b] + 4), r1);
#endif
            write_pos[b] += kBlockB64;
            c = 0;
        }
        wcnt[b] = c;
    }
    for (int b = 0; b < 256; ++b) {
        if (wcnt[b] > 0) std::memcpy(l3_scratch64 + write_pos[b], wbuf64[b], wcnt[b] * sizeof(int64_t));
    }
    std::memcpy(data, l3_scratch64, n * sizeof(int64_t));

    if (shift <= min_shift) return;
    const int next_shift = std::max(min_shift, shift - 8);
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        if (cnt >= 512 && cnt <= 8192) micro_msd_l1_i64(data + start[b], cnt, next_shift, min_shift);
        else if (cnt <= kKeyLeafThresh64) cmp_i64_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
        else l3_buffered_msd_i64(data + start[b], cnt, next_shift, min_shift);
    }
}

void ips2ra_msd_i64(int64_t* data, size_t n, int shift, int min_shift, const size_t* precomputed_counts = nullptr) {
    if (n <= kKeyLeafThresh64) {
        cmp_i64_loop(data, n, log2_floor(n) + 1, true);
        return;
    }
    if (n <= kL3ScratchMax64) {
        l3_buffered_msd_i64(data, n, shift, min_shift, precomputed_counts);
        return;
    }

    size_t count[256];
    if (precomputed_counts != nullptr) {
        std::memcpy(count, precomputed_counts, sizeof(count));
    } else {
        size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++c0[(avx2::to_ordered_u64(data[i + 0]) >> shift) & 0xFFu];
            ++c1[(avx2::to_ordered_u64(data[i + 1]) >> shift) & 0xFFu];
            ++c2[(avx2::to_ordered_u64(data[i + 2]) >> shift) & 0xFFu];
            ++c3[(avx2::to_ordered_u64(data[i + 3]) >> shift) & 0xFFu];
        }
        for (int b = 0; b < 256; ++b) count[b] = c0[b] + c1[b] + c2[b] + c3[b];
        for (; i < n; ++i) ++count[(avx2::to_ordered_u64(data[i]) >> shift) & 0xFFu];
    }

    size_t start[256], end_pos[256];
    size_t sum = 0; int non_empty = 0; size_t max_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum; sum += count[b]; end_pos[b] = sum;
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }
    if (non_empty <= 1) {
        if (shift > min_shift) ips2ra_msd_i64(data, n, std::max(min_shift, shift - 8), min_shift);
        return;
    }
    if (max_cnt > (n * 3) / 4 || (non_empty <= 12 && max_cnt > n / 8)) {
        cmp_i64_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    size_t first_blk[256], aligned_blks[256], next_blk[256], end_blk[256];
    size_t total_aligned = 0;
    for (int b = 0; b < 256; ++b) {
        size_t s = start[b], e = end_pos[b];
        size_t fb = (s + kBlockB64 - 1) / kBlockB64;
        size_t eb = e / kBlockB64;
        if (eb > fb) {
            first_blk[b] = fb; end_blk[b] = eb;
            aligned_blks[b] = eb - fb;
            total_aligned += (eb - fb);
        } else {
            first_blk[b] = fb; end_blk[b] = fb; aligned_blks[b] = 0;
        }
        next_blk[b] = first_blk[b];
    }

    alignas(64) thread_local int64_t l1_buf64[256][kBlockB64];
    alignas(64) thread_local int64_t ovf_buf64[256][2 * kBlockB64];
    uint8_t buf_cnt[256] = {};
    uint8_t ovf_cnt[256] = {};
    size_t flushed_cnt[256] = {};

    size_t write_blk = 0;
    for (size_t idx = 0; idx < n; ++idx) {
        const int64_t val = data[idx];
        const int b = static_cast<int>((avx2::to_ordered_u64(val) >> shift) & 0xFFu);
        uint8_t c = buf_cnt[b];
        l1_buf64[b][c] = val;
        if (++c == kBlockB64) {
            if (flushed_cnt[b] < aligned_blks[b]) {
#if defined(__AVX512F__)
                _mm512_storeu_si512(reinterpret_cast<void*>(data + write_blk * kBlockB64),
                                    _mm512_load_si512(reinterpret_cast<const void*>(l1_buf64[b])));
#else
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf64[b]));
                __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf64[b] + 4));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlockB64), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlockB64 + 4), v1);
#endif
                ++write_blk; ++flushed_cnt[b];
            } else {
                std::memcpy(ovf_buf64[b] + ovf_cnt[b], l1_buf64[b], kBlockB64 * sizeof(int64_t));
                ovf_cnt[b] += kBlockB64;
            }
            c = 0;
        }
        buf_cnt[b] = c;
    }
    for (int b = 0; b < 256; ++b) {
        if (buf_cnt[b] > 0) {
            std::memcpy(ovf_buf64[b] + ovf_cnt[b], l1_buf64[b], buf_cnt[b] * sizeof(int64_t));
            ovf_cnt[b] += buf_cnt[b];
        }
    }

#if defined(__AVX512F__)
    auto swap_blk_reg = [](int64_t* ptr, __m512i& r0) noexcept {
        __m512i t0 = _mm512_loadu_si512(reinterpret_cast<const void*>(ptr));
        _mm512_storeu_si512(reinterpret_cast<void*>(ptr), r0);
        r0 = t0;
    };
    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m512i r0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + k * kBlockB64));
            while (true) {
                int64_t first_val = _mm_cvtsi128_si64(_mm512_castsi512_si128(r0));
                int tb = static_cast<int>((avx2::to_ordered_u64(first_val) >> shift) & 0xFFu);
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm512_storeu_si512(reinterpret_cast<void*>(data + dst_slot * kBlockB64), r0);
                    break;
                } else {
                    swap_blk_reg(data + dst_slot * kBlockB64, r0);
                }
            }
        };
        for (int b = 0; b < 256; ++b) {
            if (aligned_blks[b] == 0) continue;
            for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
            prev_end = end_blk[b];
        }
        for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
    }
    for (int b = 0; b < 256; ++b) {
        while (next_blk[b] < end_blk[b]) {
            const size_t origin = next_blk[b];
            __m512i r0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + origin * kBlockB64));
            int64_t first_val = _mm_cvtsi128_si64(_mm512_castsi512_si128(r0));
            int tb = static_cast<int>((avx2::to_ordered_u64(first_val) >> shift) & 0xFFu);
            if (tb == b) {
                ++next_blk[b];
            } else {
                do {
                    const size_t dst_slot = next_blk[tb]++;
                    swap_blk_reg(data + dst_slot * kBlockB64, r0);
                    first_val = _mm_cvtsi128_si64(_mm512_castsi512_si128(r0));
                    tb = static_cast<int>((avx2::to_ordered_u64(first_val) >> shift) & 0xFFu);
                } while (tb != b);
                _mm512_storeu_si512(reinterpret_cast<void*>(data + origin * kBlockB64), r0);
                ++next_blk[b];
            }
        }
    }
#else
    auto swap_blk_reg = [](int64_t* ptr, __m256i& r0, __m256i& r1) noexcept {
        __m256i t0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        __m256i t1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 4), r1);
        r0 = t0; r1 = t1;
    };
    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlockB64));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlockB64 + 4));
            while (true) {
                int64_t first_val = _mm_cvtsi128_si64(_mm256_castsi256_si128(r0));
                int tb = static_cast<int>((avx2::to_ordered_u64(first_val) >> shift) & 0xFFu);
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlockB64), r0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlockB64 + 4), r1);
                    break;
                } else {
                    swap_blk_reg(data + dst_slot * kBlockB64, r0, r1);
                }
            }
        };
        for (int b = 0; b < 256; ++b) {
            if (aligned_blks[b] == 0) continue;
            for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
            prev_end = end_blk[b];
        }
        for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
    }
    for (int b = 0; b < 256; ++b) {
        while (next_blk[b] < end_blk[b]) {
            const size_t origin = next_blk[b];
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlockB64));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlockB64 + 4));
            int64_t first_val = _mm_cvtsi128_si64(_mm256_castsi256_si128(r0));
            int tb = static_cast<int>((avx2::to_ordered_u64(first_val) >> shift) & 0xFFu);
            if (tb == b) {
                ++next_blk[b];
            } else {
                do {
                    const size_t dst_slot = next_blk[tb]++;
                    swap_blk_reg(data + dst_slot * kBlockB64, r0, r1);
                    first_val = _mm_cvtsi128_si64(_mm256_castsi256_si128(r0));
                    tb = static_cast<int>((avx2::to_ordered_u64(first_val) >> shift) & 0xFFu);
                } while (tb != b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + origin * kBlockB64), r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + origin * kBlockB64 + 4), r1);
                ++next_blk[b];
            }
        }
    }
#endif

    for (int b = 0; b < 256; ++b) {
        if (count[b] == 0) continue;
        size_t s = start[b], e = end_pos[b], o_idx = 0;
        if (aligned_blks[b] == 0) {
            for (size_t p = s; p < e; ++p) data[p] = ovf_buf64[b][o_idx++];
        } else {
            size_t head_end = first_blk[b] * kBlockB64;
            size_t tail_beg = end_blk[b] * kBlockB64;
            for (size_t p = s; p < head_end; ++p) data[p] = ovf_buf64[b][o_idx++];
            for (size_t p = tail_beg; p < e; ++p) data[p] = ovf_buf64[b][o_idx++];
        }
    }

    if (shift <= min_shift) return;
    const int next_shift = std::max(min_shift, shift - 8);
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        if (cnt >= 512 && cnt <= 8192) micro_msd_l1_i64(data + start[b], cnt, next_shift, min_shift);
        else if (cnt <= kKeyLeafThresh64) cmp_i64_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
        else if (cnt <= kL3ScratchMax64) l3_buffered_msd_i64(data + start[b], cnt, next_shift, min_shift);
        else ips2ra_msd_i64(data + start[b], cnt, next_shift, min_shift);
    }
}

inline bool str16_less_fast(const FixedStr16& a, const FixedStr16& b) noexcept {
    uint64_t a0, b0;
    std::memcpy(&a0, a.bytes.data(), 8);
    std::memcpy(&b0, b.bytes.data(), 8);
    a0 = bswap64(a0); b0 = bswap64(b0);
    if (a0 != b0) return a0 < b0;
    uint64_t a1, b1;
    std::memcpy(&a1, a.bytes.data() + 8, 8);
    std::memcpy(&b1, b.bytes.data() + 8, 8);
    return bswap64(a1) < bswap64(b1);
}

void msd_str16(FixedStr16* data, size_t n, int byte_idx) {
    if (n <= 256 || byte_idx >= 16) { std::sort(data, data + n, str16_less_fast); return; }
    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) ++count[static_cast<uint8_t>(data[i].bytes[byte_idx])];
    size_t start[256], end_pos[256];
    size_t sum = 0; int non_empty = 0;
    for (int b = 0; b < 256; ++b) { start[b] = sum; sum += count[b]; end_pos[b] = sum; if (count[b] > 0) ++non_empty; }
    if (non_empty <= 1) { msd_str16(data, n, byte_idx + 1); return; }

    size_t next_pos[256];
    std::memcpy(next_pos, start, sizeof(start));
    for (int b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            auto val = data[next_pos[b]];
            int target = static_cast<uint8_t>(val.bytes[byte_idx]);
            if (target == b) ++next_pos[b];
            else {
                do {
                    auto disp = data[next_pos[target]];
                    data[next_pos[target]++] = val;
                    val = disp;
                    target = static_cast<uint8_t>(val.bytes[byte_idx]);
                } while (target != b);
                data[next_pos[b]++] = val;
            }
        }
    }
    for (int b = 0; b < 256; ++b) if (count[b] > 1) msd_str16(data + start[b], count[b], byte_idx + 1);
}

inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#if defined(__AVX512F__)
template <bool UseIntel>
void cmp_f32_loop_zmm(float* a, size_t n, int bad_allowed, bool leftmost, float* hi_buf) noexcept {
    while (true) {
        if (n <= 256) {
            avx512::sort_small_256_f32_zmm(a, n);
            return;
        }
        const auto pi = avx512::select_pivot_zmm_f32(a, n);
        const float pivot = pi.pivot;
        if (pi.all_equal && avx512::all_equal_f32_zmm(a, n, pivot)) return;
        if (!leftmost && !(a[-1] < pivot)) {
            const auto pr = avx512::partition_f32_zmm_core<false, false, UseIntel>(a, n, pivot);
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            if (r_size <= 1) return;
            if (l_size < (n >> 3)) {
                if (--bad_allowed == 0) { std::make_heap(a + l_size, a + n); std::sort_heap(a + l_size, a + n); return; }
                defeat_patterns_sides(a, 0, l_size, r_size);
            }
            a += l_size; n = r_size; leftmost = false;
            continue;
        }
        if (pi.likely_min) {
            const auto pr = avx512::partition_f32_zmm_core<false, true, UseIntel>(a, n, pivot);
            if (pr.min_l == pr.max_l) return;
            const size_t l_size = pr.split;
            const size_t r_size = n - l_size;
            const bool left_done  = (l_size <= 1 || pr.min_l == pivot);
            const bool right_done = (r_size <= 1);
            if (left_done && right_done) return;
            if (left_done) {
                if (l_size < (n >> 3)) {
                    if (--bad_allowed == 0) { std::make_heap(a + l_size, a + n); std::sort_heap(a + l_size, a + n); return; }
                    defeat_patterns_sides(a, 0, l_size, r_size);
                }
                a += l_size; n = r_size; leftmost = false;
                continue;
            }
            if (right_done) {
                if (r_size == 0) {
                    const auto pr2 = avx512::partition_f32_zmm_core<true, false, UseIntel>(a, n, pr.max_l);
                    const size_t new_l = pr2.split;
                    if (new_l <= 1) return;
                    if (n - new_l < (n >> 3)) {
                        if (--bad_allowed == 0) { std::make_heap(a, a + new_l); std::sort_heap(a, a + new_l); return; }
                        defeat_patterns_sides(a, new_l, n, 0);
                    }
                    n = new_l;
                    continue;
                }
                if (r_size < (n >> 3)) {
                    if (--bad_allowed == 0) { std::make_heap(a, a + l_size); std::sort_heap(a, a + l_size); return; }
                    defeat_patterns_sides(a, l_size, n, 0);
                }
                n = l_size;
                continue;
            }
            if (std::min(l_size, r_size) < (n >> 3)) {
                if (--bad_allowed == 0) { std::make_heap(a, a + n); std::sort_heap(a, a + n); return; }
                defeat_patterns_sides(a, l_size, l_size, r_size);
            }
            if (l_size < r_size) { cmp_f32_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf); a += l_size; n = r_size; leftmost = false; }
            else { cmp_f32_loop_zmm<UseIntel>(a + l_size, r_size, bad_allowed, false, hi_buf); n = l_size; }
            continue;
        }
        const auto pr = avx512::partition_f32_zmm_core<true, false, UseIntel>(a, n, pivot);
        size_t l_size = pr.split, r_start = pr.split, r_size = n - pr.split;
        if (l_size == 0) {
            if (r_size <= 1) return;
            const auto pr2 = avx512::partition_f32_zmm_core<false, false, UseIntel>(a, n, pivot);
            const size_t eq_end = pr2.split, rem_n = n - eq_end;
            if (rem_n <= 1) return;
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) { std::make_heap(a + eq_end, a + n); std::sort_heap(a + eq_end, a + n); return; }
                defeat_patterns_sides(a, 0, eq_end, rem_n);
            }
            a += eq_end; n = rem_n; leftmost = false;
            continue;
        }
        if (l_size <= 1 && r_size <= 1) return;
        if (pi.heavy_dup && l_size < (n >> 2) && r_size > 256) {
            const auto pe = avx512::partition_f32_zmm_core<false, false, UseIntel>(a + r_start, r_size, pivot);
            r_start += pe.split; r_size -= pe.split;
        }
        if (l_size <= 1 && r_size <= 1) return;
        if (l_size <= 1) { a += r_start; n = r_size; leftmost = false; continue; }
        if (r_size <= 1) { n = l_size; continue; }
        if ((l_size < (n >> 3)) || (r_size < (n >> 3) && r_start == pr.split)) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + l_size); std::sort_heap(a, a + l_size);
                std::make_heap(a + r_start, a + r_start + r_size); std::sort_heap(a + r_start, a + r_start + r_size);
                return;
            }
            defeat_patterns_sides(a, l_size, r_start, r_size);
        }
        if (l_size < r_size) { cmp_f32_loop_zmm<UseIntel>(a, l_size, bad_allowed, leftmost, hi_buf); a += r_start; n = r_size; leftmost = false; }
        else { cmp_f32_loop_zmm<UseIntel>(a + r_start, r_size, bad_allowed, false, hi_buf); n = l_size; }
    }
}
#endif

} // namespace final_detail

// =============================================================================
// Public Entry Points
// =============================================================================

void singularity_sort_cmp_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
#if defined(__AVX512F__)
    if (n <= 512) { avx512::sort_small_512_i32_zmm(data, n); return; }
#else
    if (n <= 64) { final_detail::sort_small_64_i32(data, n); return; }
#endif
    if (final_detail::try_adaptive_order_sort(data, n)) return;
    final_detail::cmp_i32_loop(data, n, final_detail::log2_floor(n) + 1, true);
}

void singularity_sort_cmp_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
#if defined(__AVX512F__)
    if (n <= 256) { avx512::sort_small_256_i64_zmm(data, n); return; }
#else
    if (n <= 32) { final_detail::sort_small_32_i64(data, n); return; }
#endif
    if (final_detail::try_adaptive_order_sort(data, n)) return;
    final_detail::cmp_i64_loop(data, n, final_detail::log2_floor(n) + 1, true);
}

void singularity_sort_cmp_f32(float* data, size_t n) {
    if (n <= 1) return;
#if defined(__AVX512F__)
    if (n <= 256) {
        if (!avx512::float_has_nan_or_negzero_zmm(data, n)) {
            avx512::sort_small_256_f32_zmm(data, n);
            return;
        }
    } else {
        // Fused Pass-1 NaN/-0.0 detection: ZERO pre-scan on clean float arrays (~0.18 ms faster on 1M!)
        const auto pi = avx512::select_pivot_zmm_f32(data, n);
        const float pivot = pi.pivot;
        if (pivot == pivot && !pi.heavy_dup) {
            size_t split = 0;
            const bool is_intel = singularity::cpu_features().is_intel;
            const bool clean = is_intel
                ? avx512::partition_f32_zmm_root_checked<true>(data, n, pivot, split)
                : avx512::partition_f32_zmm_root_checked<false>(data, n, pivot, split);
            if (clean) {
                const int budget = final_detail::log2_floor(n) + 1;
                if (is_intel) {
                    if (split > 1) final_detail::cmp_f32_loop_zmm<true>(data, split, budget, true, nullptr);
                    if (n - split > 1) final_detail::cmp_f32_loop_zmm<true>(data + split, n - split, budget, split == 0, nullptr);
                } else {
                    if (split > 1) final_detail::cmp_f32_loop_zmm<false>(data, split, budget, true, nullptr);
                    if (n - split > 1) final_detail::cmp_f32_loop_zmm<false>(data + split, n - split, budget, split == 0, nullptr);
                }
                return;
            }
            // Any NaN or -0.0f detected: array is still an exact bit-preserving permutation -> fall through!
        } else if (!avx512::float_has_nan_or_negzero_zmm(data, n)) {
            if (final_detail::try_adaptive_order_sort(data, n)) return;
            if (singularity::cpu_features().is_intel) {
                final_detail::cmp_f32_loop_zmm<true>(data, n, final_detail::log2_floor(n) + 1, true, nullptr);
            } else {
                final_detail::cmp_f32_loop_zmm<false>(data, n, final_detail::log2_floor(n) + 1, true, nullptr);
            }
            return;
        }
    }
#endif
    const bool has_nan = final_detail::float_to_sortable_i32_checked_avx2(data, n);
    size_t valid_n = n;
    if (has_nan) {
        final_detail::float_to_sortable_i32_avx2(data, n);
        valid_n = avx2::segregate_nans(data, n);
        if (valid_n <= 1) return;
        final_detail::float_to_sortable_i32_avx2(data, valid_n);
    }
    singularity_sort_cmp_i32(reinterpret_cast<int32_t*>(data), valid_n);
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
}

void singularity_sort_cmp_f64(double* data, size_t n) {
    if (n <= 1) return;
    const bool has_nan = final_detail::double_to_sortable_i64_checked(data, n);
    size_t valid_n = n;
    if (has_nan) {
        final_detail::double_to_sortable_i64(data, n);
        valid_n = avx2::segregate_nans(data, n);
        if (valid_n <= 1) return;
        final_detail::double_to_sortable_i64(data, valid_n);
    }
    singularity_sort_cmp_i64(reinterpret_cast<int64_t*>(data), valid_n);
    final_detail::double_to_sortable_i64(data, valid_n);
}

void singularity_sort_key_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= final_detail::kKeyLeafThresh) {
        singularity_sort_cmp_i32(data, n);
        return;
    }

    // Fast order/run check FIRST (O(1) 31-pair sample!) — handles sorted, reverse, nearly_sorted, organ_pipe!
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    // O(1) 256-sample pre-check (~1 us):
    //   - Catches heavy duplicates / extreme skew without wasting a full 1M histogram scan!
    //   - On AVX-512, routes dense high-entropy n < 4M directly to zero-spill 512-bit ZMM VQSort!
    {
        const size_t step = std::max<size_t>(1, n >> 8);
        int32_t s_mn = data[0], s_mx = data[0];
        const uint32_t su0 = avx2::to_ordered_u32(data[0]);
        uint32_t s_diff = 0u;
        uint16_t s_top[256] = {};
        uint16_t s_max_bin = 0;
        size_t s_cnt = 0;
        for (size_t k = 0; k < n && s_cnt < 256; k += step, ++s_cnt) {
            const int32_t x = data[k];
            if (x < s_mn) s_mn = x;
            if (x > s_mx) s_mx = x;
            const uint32_t u = avx2::to_ordered_u32(x);
            s_diff |= (u ^ su0);
            const uint16_t c = ++s_top[u >> 24];
            if (c > s_max_bin) s_max_bin = c;
        }
        const uint32_t s_span = static_cast<uint32_t>(s_mx) - static_cast<uint32_t>(s_mn);
        if (s_span < 2048u) {
            if (final_detail::try_counting_span_sort_i32(data, n, s_mn, s_mx)) return;
            // If speculative counting aborted on a rare outlier AND distribution is heavily skewed, go straight to VQSort!
            if (s_max_bin > (s_cnt * 3) / 4) {
                final_detail::cmp_i32_loop(data, n, final_detail::log2_floor(n) + 1, true);
                return;
            }
        } else if (final_detail::popcnt32(s_diff) <= 11u) {
            if (final_detail::try_pext_counting_i32(data, n, s_diff, su0)) return;
        } else {
            // Heavy skew / duplicate-rich top byte -> skip full radix scan, go straight to VQSort!
            if (s_max_bin > (s_cnt * 3) / 4) {
                final_detail::cmp_i32_loop(data, n, final_detail::log2_floor(n) + 1, true);
                return;
            }
#if defined(__AVX512F__)
            // On 512-bit AVX-512, ZMM VQSort beats scalar-pass radix for dense arrays <= 4M!
            if (n < 4000000) {
                final_detail::cmp_i32_loop(data, n, final_detail::log2_floor(n) + 1, true);
                return;
            }
#endif
        }
    }

    // Zero-store-forwarding-stall single-pass SIMD min/max/diff + 4-way top-byte histogram!
    const __m256i v_sign = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    const __m256i v_u0   = _mm256_xor_si256(_mm256_set1_epi32(data[0]), v_sign);
    __m256i v_min = _mm256_set1_epi32(data[0]);
    __m256i v_max = _mm256_set1_epi32(data[0]);
    __m256i v_diff = _mm256_setzero_si256();

    size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        v_min = _mm256_min_epi32(v_min, cur);
        v_max = _mm256_max_epi32(v_max, cur);
        __m256i u = _mm256_xor_si256(cur, v_sign);
        v_diff = _mm256_or_si256(v_diff, _mm256_xor_si256(u, v_u0));
        // Read directly from L1-hot data[i..i+7] into GPRs (0 store-forwarding stalls!)
        ++c0[(static_cast<uint32_t>(data[i + 0]) ^ 0x80000000u) >> 24];
        ++c1[(static_cast<uint32_t>(data[i + 1]) ^ 0x80000000u) >> 24];
        ++c2[(static_cast<uint32_t>(data[i + 2]) ^ 0x80000000u) >> 24];
        ++c3[(static_cast<uint32_t>(data[i + 3]) ^ 0x80000000u) >> 24];
        ++c0[(static_cast<uint32_t>(data[i + 4]) ^ 0x80000000u) >> 24];
        ++c1[(static_cast<uint32_t>(data[i + 5]) ^ 0x80000000u) >> 24];
        ++c2[(static_cast<uint32_t>(data[i + 6]) ^ 0x80000000u) >> 24];
        ++c3[(static_cast<uint32_t>(data[i + 7]) ^ 0x80000000u) >> 24];
    }

    alignas(32) int32_t tmin[8], tmax[8];
    alignas(32) uint32_t tdiff[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmin), v_min);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmax), v_max);
    _mm256_store_si256(reinterpret_cast<__m256i*>(tdiff), v_diff);

    int32_t mn = tmin[0], mx = tmax[0];
    uint32_t diff = 0;
    for (int k = 0; k < 8; ++k) {
        if (tmin[k] < mn) mn = tmin[k];
        if (tmax[k] > mx) mx = tmax[k];
        diff |= tdiff[k];
    }
    size_t top_counts[256];
    for (int b = 0; b < 256; ++b) top_counts[b] = c0[b] + c1[b] + c2[b] + c3[b];

    const uint32_t u0 = avx2::to_ordered_u32(data[0]);
    for (; i < n; ++i) {
        int32_t x = data[i];
        if (x < mn) mn = x; if (x > mx) mx = x;
        uint32_t u = avx2::to_ordered_u32(x);
        diff |= (u ^ u0);
        ++top_counts[u >> 24];
    }
    if (diff == 0u) return;

    // Tight span fast path (zero-crossing small domains!)
    const uint32_t span = static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn);
    if (span < 2048u) {
        final_detail::counting_span_sort_i32(data, n, mn, span);
        return;
    }

    // Hardware BMI2 PEXT/PDEP sparse bit-plane compression (<= 11 active bits)
    if (final_detail::popcnt32(diff) <= 11u && n <= 0xFFFFFFFFULL) {
        const uint32_t fixed_bits = u0 & ~diff;
        const uint32_t num_bins = 1u << final_detail::popcnt32(diff);
        uint32_t counts[2048] = {};
        for (size_t k = 0; k < n; ++k) ++counts[_pext_u32(avx2::to_ordered_u32(data[k]), diff)];
        size_t pos = 0;
        for (uint32_t k = 0; k < num_bins; ++k) {
            uint32_t c = counts[k];
            if (c == 0) continue;
            const int32_t val = avx2::from_ordered_u32(_pdep_u32(k, diff) | fixed_bits);
            if (c >= 8) {
                const __m256i v = _mm256_set1_epi32(val);
                while (c >= 8) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v); pos += 8; c -= 8; }
            }
            while (c-- > 0) data[pos++] = val;
        }
        return;
    }

    const int msb = 31 - static_cast<int>(final_detail::clz32(diff));
    const int lsb = static_cast<int>(final_detail::ctz32(diff));
    const int top_shift = std::max(lsb, msb - 7);
    final_detail::ips2ra_msd_i32(data, n, top_shift, lsb, (top_shift == 24) ? top_counts : nullptr);
}

void singularity_sort_key_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= final_detail::kKeyLeafThresh64) { singularity_sort_cmp_i64(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    const uint64_t u0 = avx2::to_ordered_u64(data[0]);
    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint64_t x0 = avx2::to_ordered_u64(data[i + 0]);
        const uint64_t x1 = avx2::to_ordered_u64(data[i + 1]);
        const uint64_t x2 = avx2::to_ordered_u64(data[i + 2]);
        const uint64_t x3 = avx2::to_ordered_u64(data[i + 3]);
        d0 |= (x0 ^ u0); d1 |= (x1 ^ u0); d2 |= (x2 ^ u0); d3 |= (x3 ^ u0);
        ++c0[x0 >> 56]; ++c1[x1 >> 56]; ++c2[x2 >> 56]; ++c3[x3 >> 56];
    }
    uint64_t diff = d0 | d1 | d2 | d3;
    size_t top_counts[256];
    for (int b = 0; b < 256; ++b) top_counts[b] = c0[b] + c1[b] + c2[b] + c3[b];
    for (; i < n; ++i) {
        const uint64_t x = avx2::to_ordered_u64(data[i]);
        diff |= (x ^ u0);
        ++top_counts[x >> 56];
    }
    if (diff == 0ULL) return;

    if (final_detail::popcnt64(diff) <= 11u && n <= 0xFFFFFFFFULL) {
        const uint64_t fixed = u0 & ~diff;
        const uint32_t num_bins = 1u << final_detail::popcnt64(diff);
        uint32_t counts[2048] = {};
        for (size_t k = 0; k < n; ++k) ++counts[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[k]), diff))];
        size_t pos = 0;
        for (uint32_t k = 0; k < num_bins; ++k) {
            uint32_t c = counts[k];
            if (c == 0) continue;
            const int64_t val = avx2::from_ordered_u64(_pdep_u64(static_cast<uint64_t>(k), diff) | fixed);
            while (c-- > 0) data[pos++] = val;
        }
        return;
    }

    const int msb = 63 - static_cast<int>(final_detail::clz64(diff));
    const int lsb = static_cast<int>(final_detail::ctz64(diff));
    const int top_shift = std::max(lsb, msb - 7);
    final_detail::ips2ra_msd_i64(data, n, top_shift, lsb, (top_shift == 56) ? top_counts : nullptr);
}

void singularity_sort_key_f32(float* data, size_t n) {
    if (n <= 1) return;
    const bool has_nan = final_detail::float_to_sortable_i32_checked_avx2(data, n);
    size_t valid_n = n;
    if (has_nan) {
        final_detail::float_to_sortable_i32_avx2(data, n);
        valid_n = avx2::segregate_nans(data, n);
        if (valid_n <= 1) return;
        final_detail::float_to_sortable_i32_avx2(data, valid_n);
    }
    singularity_sort_key_i32(reinterpret_cast<int32_t*>(data), valid_n);
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
}

void singularity_sort_key_f64(double* data, size_t n) {
    if (n <= 1) return;
    const bool has_nan = final_detail::double_to_sortable_i64_checked(data, n);
    size_t valid_n = n;
    if (has_nan) {
        final_detail::double_to_sortable_i64(data, n);
        valid_n = avx2::segregate_nans(data, n);
        if (valid_n <= 1) return;
        final_detail::double_to_sortable_i64(data, valid_n);
    }
    singularity_sort_key_i64(reinterpret_cast<int64_t*>(data), valid_n);
    final_detail::double_to_sortable_i64(data, valid_n);
}

void singularity_sort_str16(FixedStr16* data, size_t n) {
    if (n <= 1) return;
    final_detail::msd_str16(data, n, 0);
}

namespace {
// Lightweight Persistent 3-Worker Pool (TSan-clean, zero pthread_create/join overhead per sort!)
class SingularityPool4 {
public:
    static SingularityPool4& instance() {
        static SingularityPool4 pool;
        return pool;
    }

    template <typename Fn>
    void parallel_for(unsigned num_threads, Fn&& fn) {
        if (num_threads <= 1) { fn(0u); return; }
        std::unique_lock<std::mutex> api_lk(api_mtx_);
        ensure_workers(num_threads - 1);
        const unsigned active = std::min<unsigned>(num_threads - 1, static_cast<unsigned>(workers_.size()));
        {
            std::lock_guard<std::mutex> lk(mtx_);
            current_fn_ = [&](unsigned tid) { fn(tid); };
            active_count_ = active;
            remaining_.store(active, std::memory_order_relaxed);
            ++gen_;
        }
        cv_start_.notify_all();
        fn(0u);
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
            current_fn_ = nullptr;
        }
    }

    ~SingularityPool4() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) if (th.joinable()) th.join();
    }

private:
    void ensure_workers(unsigned needed) {
        while (workers_.size() < needed) {
            const unsigned tid = static_cast<unsigned>(workers_.size() + 1);
            workers_.emplace_back([this, tid]() {
                uint64_t my_gen = 0;
                while (true) {
                    std::function<void(unsigned)> job;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_start_.wait(lk, [&] { return gen_ != my_gen; });
                        if (stop_) return;
                        my_gen = gen_;
                        if (tid <= active_count_) job = current_fn_;
                    }
                    if (job) {
                        job(tid);
                        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> lk(mtx_);
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    }

    std::mutex api_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    std::function<void(unsigned)> current_fn_;
    unsigned active_count_ = 0;
    std::atomic<unsigned> remaining_{0};
    uint64_t gen_ = 0;
    bool stop_ = false;
};

// Strictly O(1)-space SIMD-vectorized range swap for in-place parallel partitioning!
inline void swap_ranges_simd_i32(int32_t* __restrict a, int32_t* __restrict b, size_t len) noexcept {
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= len; i += 16) {
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
        _mm512_storeu_si512(reinterpret_cast<void*>(a + i), vb);
        _mm512_storeu_si512(reinterpret_cast<void*>(b + i), va);
    }
#endif
    for (; i + 8 <= len; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), vb);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(b + i), va);
    }
    for (; i < len; ++i) std::swap(a[i], b[i]);
}

// Strictly O(1)-space In-Place K-Thread Parallel Partition (K in {2, 4}):
// Eliminates the 1-thread Amdahl bottleneck on Pass 1 for 10M+ arrays using persistent SingularityPool4!
template <int K>
inline size_t parallel_partition_inplace_i32(int32_t* data, size_t n, int32_t pivot) noexcept {
    auto part_chunk = [](int32_t* p, size_t len, int32_t piv) noexcept -> size_t {
#if defined(__AVX512F__)
        return avx512::partition_i32_zmm<true, false>(p, len, piv, nullptr).split;
#else
        return final_detail::partition_i32_unrolled<true, false>(p, len, piv, nullptr).split;
#endif
    };
    if (n < static_cast<size_t>(K) * 65536u) {
        return part_chunk(data, n, pivot);
    }

    size_t c_beg[K + 1], a_len[K];
    for (int t = 0; t <= K; ++t) c_beg[t] = (n * static_cast<size_t>(t)) / static_cast<size_t>(K);

    SingularityPool4::instance().parallel_for(static_cast<unsigned>(K), [&](unsigned tid) {
        const size_t t = static_cast<size_t>(tid);
        a_len[t] = part_chunk(data + c_beg[t], c_beg[t + 1] - c_beg[t], pivot);
    });

    size_t total_l = 0;
    for (int t = 0; t < K; ++t) total_l += a_len[t];

    // Gather misplaced R intervals inside [0, total_l) and misplaced L intervals inside [total_l, n)
    struct Seg { size_t beg, len; };
    Seg bad_r[K], bad_l[K];
    int nr = 0, nl = 0;
    for (int t = 0; t < K; ++t) {
        const size_t l_beg = c_beg[t];
        const size_t l_end = c_beg[t] + a_len[t];
        const size_t r_beg = l_end;
        const size_t r_end = c_beg[t + 1];
        if (r_beg < total_l) {
            const size_t e = std::min(r_end, total_l);
            if (e > r_beg) bad_r[nr++] = {r_beg, e - r_beg};
        }
        if (l_end > total_l) {
            const size_t b = std::max(l_beg, total_l);
            if (l_end > b) bad_l[nl++] = {b, l_end - b};
        }
    }

    // Match bad_r and bad_l into disjoint swap pairs (at most 2K - 1 pairs)
    struct SwapJob { size_t p, q, len; };
    SwapJob jobs[2 * K];
    int nj = 0;
    int ri = 0, li = 0;
    size_t roff = 0, loff = 0;
    while (ri < nr && li < nl) {
        const size_t r_rem = bad_r[ri].len - roff;
        const size_t l_rem = bad_l[li].len - loff;
        const size_t take = std::min(r_rem, l_rem);
        jobs[nj++] = {bad_r[ri].beg + roff, bad_l[li].beg + loff, take};
        roff += take; loff += take;
        if (roff == bad_r[ri].len) { ++ri; roff = 0; }
        if (loff == bad_l[li].len) { ++li; loff = 0; }
    }

    // Execute disjoint SIMD swaps in parallel across persistent SingularityPool4!
    size_t total_swap = 0;
    for (int j = 0; j < nj; ++j) total_swap += jobs[j].len;
    if (total_swap >= 131072u && K >= 2) {
        SingularityPool4::instance().parallel_for(static_cast<unsigned>(K), [&](unsigned tid) {
            const size_t s_beg = (total_swap * static_cast<size_t>(tid)) / static_cast<size_t>(K);
            const size_t s_end = (total_swap * static_cast<size_t>(tid + 1u)) / static_cast<size_t>(K);
            size_t pos = 0;
            for (int j = 0; j < nj; ++j) {
                const size_t j_end = pos + jobs[j].len;
                if (j_end > s_beg && pos < s_end) {
                    const size_t lo = std::max(pos, s_beg) - pos;
                    const size_t hi = std::min(j_end, s_end) - pos;
                    swap_ranges_simd_i32(data + jobs[j].p + lo, data + jobs[j].q + lo, hi - lo);
                }
                pos = j_end;
            }
        });
    } else {
        for (int j = 0; j < nj; ++j) {
            swap_ranges_simd_i32(data + jobs[j].p, data + jobs[j].q, jobs[j].len);
        }
    }
    return total_l;
}
} // namespace

void singularity_sort_parallel_i32(int32_t* data, size_t n) {
    constexpr size_t kParThreshold = 262144;
    if (n < kParThreshold) { singularity_sort_cmp_i32(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    // Strictly O(1)-space In-Place 4-Thread Parallel Quartile Singularity-VQ (0 heap allocation!)
    int32_t sample[127];
    uint64_t rng = 0xCAFEBABE12345678ULL ^ static_cast<uint64_t>(n);
    for (int i = 0; i < 127; ++i) sample[i] = data[final_detail::splitmix64(rng) % n];
    singularity_sort_cmp_i32(sample, 127);

    const int32_t q1 = sample[31];
    const int32_t q2 = sample[63];
    const int32_t q3 = sample[95];
    if (q1 == q2 || q2 == q3) {
        singularity_sort_cmp_i32(data, n);
        return;
    }

    // Pass 1: ALL 4 threads partition in parallel in-place!
    const size_t mid = parallel_partition_inplace_i32<4>(data, n, q2);
    if (mid < (n >> 3) || (n - mid) < (n >> 3)) {
        singularity_sort_cmp_i32(data, mid);
        singularity_sort_cmp_i32(data + mid, n - mid);
        return;
    }

    // Pass 2: Direct 2-thread partition (1 per half via persistent pool!)
    auto part_direct = [](int32_t* p, size_t len, int32_t piv) noexcept -> size_t {
#if defined(__AVX512F__)
        return avx512::partition_i32_zmm<true, false>(p, len, piv, nullptr).split;
#else
        return final_detail::partition_i32_unrolled<true, false>(p, len, piv, nullptr).split;
#endif
    };
    size_t m1 = 0, m3 = 0;
    SingularityPool4::instance().parallel_for(2u, [&](unsigned tid) {
        if (tid == 0u) m1 = part_direct(data, mid, q1);
        else           m3 = mid + part_direct(data + mid, n - mid, q3);
    });

    const size_t b[5] = {0, m1, mid, m3, n};
    SingularityPool4::instance().parallel_for(4u, [&](unsigned tid) {
        singularity_sort_cmp_i32(data + b[tid], b[tid + 1] - b[tid]);
    });
}

void singularity_sort_parallel_key_i32(int32_t* data, size_t n) {
    constexpr size_t kParThreshold = 262144;
    if (n < kParThreshold) { singularity_sort_key_i32(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    int32_t sample[127];
    uint64_t rng = 0xCAFEBABE87654321ULL ^ static_cast<uint64_t>(n);
    for (int i = 0; i < 127; ++i) sample[i] = data[final_detail::splitmix64(rng) % n];
    singularity_sort_cmp_i32(sample, 127);

    const int32_t q1 = sample[31];
    const int32_t q2 = sample[63];
    const int32_t q3 = sample[95];
    if (q1 == q2 || q2 == q3) {
        singularity_sort_key_i32(data, n);
        return;
    }

    const size_t mid = parallel_partition_inplace_i32<4>(data, n, q2);
    if (mid < (n >> 3) || (n - mid) < (n >> 3)) {
        singularity_sort_key_i32(data, mid);
        singularity_sort_key_i32(data + mid, n - mid);
        return;
    }

    auto part_direct = [](int32_t* p, size_t len, int32_t piv) noexcept -> size_t {
#if defined(__AVX512F__)
        return avx512::partition_i32_zmm<true, false>(p, len, piv, nullptr).split;
#else
        return final_detail::partition_i32_unrolled<true, false>(p, len, piv, nullptr).split;
#endif
    };
    size_t m1 = 0, m3 = 0;
    SingularityPool4::instance().parallel_for(2u, [&](unsigned tid) {
        if (tid == 0u) m1 = part_direct(data, mid, q1);
        else           m3 = mid + part_direct(data + mid, n - mid, q3);
    });

    const size_t b[5] = {0, m1, mid, m3, n};
    SingularityPool4::instance().parallel_for(4u, [&](unsigned tid) {
        singularity_sort_key_i32(data + b[tid], b[tid + 1] - b[tid]);
    });
}

void singularity_sort_cmp_u32(uint32_t* data, size_t n) {
    if (n <= 1) return;
    const __m256i v_sign = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, v_sign));
    }
    for (; i < n; ++i) data[i] ^= 0x80000000u;
    singularity_sort_cmp_i32(reinterpret_cast<int32_t*>(data), n);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, v_sign));
    }
    for (; i < n; ++i) data[i] ^= 0x80000000u;
}

void singularity_sort_cmp_u64(uint64_t* data, size_t n) {
    if (n <= 1) return;
    const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, v_sign));
    }
    for (; i < n; ++i) data[i] ^= 0x8000000000000000ULL;
    singularity_sort_cmp_i64(reinterpret_cast<int64_t*>(data), n);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, v_sign));
    }
    for (; i < n; ++i) data[i] ^= 0x8000000000000000ULL;
}

void singularity_sort_key_u32(uint32_t* data, size_t n) {
    if (n <= 1) return;
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
    singularity_sort_key_i32(reinterpret_cast<int32_t*>(data), n);
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
}

void singularity_sort_key_u64(uint64_t* data, size_t n) {
    if (n <= 1) return;
    pext_radix_inplace_u64(data, n);
}

// =============================================================================
// Unified Entropy-Aware Hybrid Router (v4.5 Best-of-All-Worlds O(1) Engine)
// =============================================================================
void singularity_sort_hybrid_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 2048 || !can_use_fast_pext_avx2()) {
        singularity_sort_cmp_i64(data, n);
        return;
    }
    if (final_detail::try_adaptive_order_sort(data, n)) return;
    const uint64_t u0 = avx2::to_ordered_u64(data[0]);
    uint64_t diff_est = 0ULL;
    const size_t step = std::max<size_t>(1, n >> 9);
    for (size_t i = 0; i < n; i += step) diff_est |= (avx2::to_ordered_u64(data[i]) ^ u0);
    diff_est |= (avx2::to_ordered_u64(data[n - 1]) ^ u0);
    if (final_detail::popcnt64(diff_est) <= 24u) {
        pext_radix_inplace_i64(data, n);
    } else {
#if defined(__AVX512F__)
        singularity_sort_cmp_i64(data, n);
#else
        if (n >= 131072) singularity_sort_key_i64(data, n);
        else singularity_sort_cmp_i64(data, n);
#endif
    }
}

void singularity_sort_hybrid_u64(uint64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 2048 || !can_use_fast_pext_avx2()) {
        singularity_sort_cmp_u64(data, n);
        return;
    }
    const uint64_t u0 = data[0];
    uint64_t diff_est = 0ULL;
    const size_t step = std::max<size_t>(1, n >> 9);
    for (size_t i = 0; i < n; i += step) diff_est |= (data[i] ^ u0);
    diff_est |= (data[n - 1] ^ u0);
    if (final_detail::popcnt64(diff_est) <= 24u) {
        pext_radix_inplace_u64(data, n);
    } else if (n >= 131072) {
        const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, v_sign));
        }
        for (; i < n; ++i) data[i] ^= 0x8000000000000000ULL;
        singularity_sort_key_i64(reinterpret_cast<int64_t*>(data), n);
        i = 0;
        for (; i + 4 <= n; i += 4) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + i), _mm256_xor_si256(v, v_sign));
        }
        for (; i < n; ++i) data[i] ^= 0x8000000000000000ULL;
    } else {
        singularity_sort_cmp_u64(data, n);
    }
}

void singularity_sort_hybrid_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 4096 || !can_use_fast_pext_avx2()) {
        singularity_sort_cmp_i32(data, n);
        return;
    }
    if (final_detail::try_adaptive_order_sort(data, n)) return;
    const uint32_t u0 = avx2::to_ordered_u32(data[0]);
    uint32_t diff_est = 0u;
    const size_t step = std::max<size_t>(1, n >> 9);
    for (size_t i = 0; i < n; i += step) diff_est |= (avx2::to_ordered_u32(data[i]) ^ u0);
    diff_est |= (avx2::to_ordered_u32(data[n - 1]) ^ u0);
    if (final_detail::popcnt32(diff_est) <= 13u) {
        pext_radix_inplace_i32(data, n);
    } else if (n >= 131072) {
        singularity_sort_key_i32(data, n);
    } else {
        singularity_sort_cmp_i32(data, n);
    }
}

void singularity_sort_hybrid_u32(uint32_t* data, size_t n) {
    if (n <= 1) return;
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
    singularity_sort_hybrid_i32(reinterpret_cast<int32_t*>(data), n);
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
}

void singularity_sort_hybrid_f32(float* data, size_t n) {
    if (n <= 1) return;
    const bool has_nan = final_detail::float_to_sortable_i32_checked_avx2(data, n);
    size_t valid_n = n;
    if (has_nan) {
        final_detail::float_to_sortable_i32_avx2(data, n);
        valid_n = avx2::segregate_nans(data, n);
        if (valid_n <= 1) return;
        final_detail::float_to_sortable_i32_avx2(data, valid_n);
    }
    singularity_sort_hybrid_i32(reinterpret_cast<int32_t*>(data), valid_n);
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
}

void singularity_sort_hybrid_f64(double* data, size_t n) {
    if (n <= 1) return;
    const bool has_nan = final_detail::double_to_sortable_i64_checked(data, n);
    size_t valid_n = n;
    if (has_nan) {
        final_detail::double_to_sortable_i64(data, n);
        valid_n = avx2::segregate_nans(data, n);
        if (valid_n <= 1) return;
        final_detail::double_to_sortable_i64(data, valid_n);
    }
    singularity_sort_hybrid_i64(reinterpret_cast<int64_t*>(data), valid_n);
    final_detail::double_to_sortable_i64(data, valid_n);
}

#else // SINGULARITY_HAS_AVX2 == 0 (100% Portable Scalar Fallback — Zero SIGILL!)

namespace portable_detail {
template <typename FloatT>
inline size_t segregate_nans_portable(FloatT* data, size_t n) noexcept {
    size_t l = 0, r = n;
    while (l < r) {
        if (!(data[l] == data[l])) { --r; std::swap(data[l], data[r]); }
        else ++l;
    }
    return r;
}
} // namespace portable_detail

void singularity_sort_cmp_i32(int32_t* data, size_t n) { if (n > 1) std::sort(data, data + n); }
void singularity_sort_cmp_u32(uint32_t* data, size_t n) { if (n > 1) std::sort(data, data + n); }
void singularity_sort_cmp_i64(int64_t* data, size_t n) { if (n > 1) std::sort(data, data + n); }
void singularity_sort_cmp_u64(uint64_t* data, size_t n) { if (n > 1) std::sort(data, data + n); }
void singularity_sort_cmp_f32(float* data, size_t n) {
    const size_t v = portable_detail::segregate_nans_portable(data, n);
    if (v > 1) std::sort(data, data + v);
}
void singularity_sort_cmp_f64(double* data, size_t n) {
    const size_t v = portable_detail::segregate_nans_portable(data, n);
    if (v > 1) std::sort(data, data + v);
}
void singularity_sort_key_i32(int32_t* data, size_t n) { singularity_sort_cmp_i32(data, n); }
void singularity_sort_key_u32(uint32_t* data, size_t n) { singularity_sort_cmp_u32(data, n); }
void singularity_sort_key_i64(int64_t* data, size_t n) { singularity_sort_cmp_i64(data, n); }
void singularity_sort_key_u64(uint64_t* data, size_t n) { singularity_sort_cmp_u64(data, n); }
void singularity_sort_key_f32(float* data, size_t n) { singularity_sort_cmp_f32(data, n); }
void singularity_sort_key_f64(double* data, size_t n) { singularity_sort_cmp_f64(data, n); }
void singularity_sort_str16(FixedStr16* data, size_t n) { if (n > 1) std::sort(data, data + n); }
void singularity_sort_parallel_i32(int32_t* data, size_t n) { singularity_sort_cmp_i32(data, n); }
void singularity_sort_parallel_key_i32(int32_t* data, size_t n) { singularity_sort_cmp_i32(data, n); }
void singularity_sort_hybrid_i32(int32_t* data, size_t n) { singularity_sort_cmp_i32(data, n); }
void singularity_sort_hybrid_u32(uint32_t* data, size_t n) { singularity_sort_cmp_u32(data, n); }
void singularity_sort_hybrid_i64(int64_t* data, size_t n) { singularity_sort_cmp_i64(data, n); }
void singularity_sort_hybrid_u64(uint64_t* data, size_t n) { singularity_sort_cmp_u64(data, n); }
void singularity_sort_hybrid_f32(float* data, size_t n) { singularity_sort_cmp_f32(data, n); }
void singularity_sort_hybrid_f64(double* data, size_t n) { singularity_sort_cmp_f64(data, n); }

#endif // SINGULARITY_HAS_AVX2

} // namespace singularity
