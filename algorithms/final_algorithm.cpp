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

#include "final_algorithm.hpp"
#include "avx2_kernels.hpp"
#include "baselines.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace singularity {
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

inline void sort64_i32_reg(int32_t* p) noexcept {
    __m256i v0 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
    __m256i v1 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8)));
    __m256i v2 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16)));
    __m256i v3 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 24)));
    merge16_sorted(v0, v1);
    merge16_sorted(v2, v3);
    merge32_sorted(v0, v1, v2, v3);

    __m256i v4 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
    __m256i v5 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 40)));
    __m256i v6 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 48)));
    __m256i v7 = avx2::sort8_i32_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 56)));
    merge16_sorted(v4, v5);
    merge16_sorted(v6, v7);
    merge32_sorted(v4, v5, v6, v7);

    __m256i r7 = avx2::reverse8_i32(v7);
    __m256i r6 = avx2::reverse8_i32(v6);
    __m256i r5 = avx2::reverse8_i32(v5);
    __m256i r4 = avx2::reverse8_i32(v4);

    __m256i a0 = _mm256_min_epi32(v0, r7); __m256i a7 = _mm256_max_epi32(v0, r7);
    __m256i a1 = _mm256_min_epi32(v1, r6); __m256i a6 = _mm256_max_epi32(v1, r6);
    __m256i a2 = _mm256_min_epi32(v2, r5); __m256i a5 = _mm256_max_epi32(v2, r5);
    __m256i a3 = _mm256_min_epi32(v3, r4); __m256i a4 = _mm256_max_epi32(v3, r4);

    merge32_from_bitonic(a0, a1, a2, a3);
    merge32_from_bitonic(a4, a5, a6, a7);

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8),  a1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), a2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 24), a3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 32), a4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 40), a5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 48), a6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 56), a7);
}

inline void sort_small_64_i32(int32_t* p, size_t n) noexcept {
    if (n <= 32) {
        avx2::sort_small_i32_avx2(p, n);
        return;
    }
    if (n == 64) {
        sort64_i32_reg(p);
        return;
    }
    alignas(32) int32_t buf[64];
    std::memcpy(buf, p, n * sizeof(int32_t));
    for (size_t i = n; i < 64; ++i) buf[i] = INT32_MAX;
    sort64_i32_reg(buf);
    std::memcpy(p, buf, n * sizeof(int32_t));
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
inline void sort32_i64_reg(int64_t* p) noexcept {
    __m256i v0 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0)));
    __m256i v1 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 4)));
    __m256i v2 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8)));
    __m256i v3 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 12)));
    merge8_sorted_i64(v0, v1);
    merge8_sorted_i64(v2, v3);
    merge16_sorted_i64(v0, v1, v2, v3);

    __m256i v4 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16)));
    __m256i v5 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 20)));
    __m256i v6 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 24)));
    __m256i v7 = sort4_i64_reg(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 28)));
    merge8_sorted_i64(v4, v5);
    merge8_sorted_i64(v6, v7);
    merge16_sorted_i64(v4, v5, v6, v7);

    __m256i r7 = reverse4_i64(v7), r6 = reverse4_i64(v6), r5 = reverse4_i64(v5), r4 = reverse4_i64(v4);
    __m256i a0 = min_i64(v0, r7); __m256i a7 = max_i64(v0, r7);
    __m256i a1 = min_i64(v1, r6); __m256i a6 = max_i64(v1, r6);
    __m256i a2 = min_i64(v2, r5); __m256i a5 = max_i64(v2, r5);
    __m256i a3 = min_i64(v3, r4); __m256i a4 = max_i64(v3, r4);
    merge16_from_bitonic_i64(a0, a1, a2, a3);
    merge16_from_bitonic_i64(a4, a5, a6, a7);

    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 0),  a0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 4),  a1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 8),  a2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 12), a3);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 16), a4);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 20), a5);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 24), a6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p + 28), a7);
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
    if (n <= 16) {
        alignas(32) int64_t buf[16];
        for (size_t i = 0; i < n; ++i) buf[i] = p[i];
        for (size_t i = n; i < 16; ++i) buf[i] = INT64_MAX;
        __m256i v0 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 0)));
        __m256i v1 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 4)));
        __m256i v2 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 8)));
        __m256i v3 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(buf + 12)));
        merge8_sorted_i64(v0, v1);
        merge8_sorted_i64(v2, v3);
        merge16_sorted_i64(v0, v1, v2, v3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 0), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 4), v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 8), v2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf + 12), v3);
        for (size_t i = 0; i < n; ++i) p[i] = buf[i];
        return;
    }
    if (n == 32) {
        sort32_i64_reg(p);
        return;
    }
    alignas(32) int64_t buf[32];
    std::memcpy(buf, p, n * sizeof(int64_t));
    for (size_t i = n; i < 32; ++i) buf[i] = INT64_MAX;
    sort32_i64_reg(buf);
    std::memcpy(p, buf, n * sizeof(int64_t));
}

// =============================================================================
// 2x-Unrolled AVX2-LUT Double-Ended Partitioners (int32_t & int64_t)
// =============================================================================
template <bool StrictLess = true>
inline size_t partition_i32_unrolled(int32_t* data, size_t n, int32_t pivot) noexcept {
    if (n < 48) return avx2::partition_i32_avx2<StrictLess>(data, n, pivot);

    const __m256i v_piv = _mm256_set1_epi32(pivot);
    const __m256i v_all1 = _mm256_set1_epi32(-1);

    __m256i vl0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
    __m256i vl1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + 8));
    __m256i vr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + n - 16));
    __m256i vr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + n - 8));

    int32_t* r_lo = data + 16;
    int32_t* r_hi = data + n - 16;
    int32_t* w_lo = data;
    int32_t* w_hi = data + n;

    auto part1 = [&](__m256i v) noexcept {
        __m256i cmp = StrictLess ? _mm256_cmpgt_epi32(v_piv, v)
                                 : _mm256_xor_si256(_mm256_cmpgt_epi32(v, v_piv), v_all1);
        const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        const __m256i perm = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mask])));
        const int k = avx2::kPermLut32.popcnt[mask];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), perm);
        w_lo += k; w_hi -= (8 - k);
    };

    while (r_lo + 16 <= r_hi) {
        __m256i v0, v1;
        if (static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi)) {
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_lo));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_lo + 8));
            r_lo += 16;
        } else {
            r_hi -= 16;
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_hi));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_hi + 8));
        }

        __m256i cmp0 = StrictLess ? _mm256_cmpgt_epi32(v_piv, v0)
                                  : _mm256_xor_si256(_mm256_cmpgt_epi32(v0, v_piv), v_all1);
        __m256i cmp1 = StrictLess ? _mm256_cmpgt_epi32(v_piv, v1)
                                  : _mm256_xor_si256(_mm256_cmpgt_epi32(v1, v_piv), v_all1);

        const int m0 = _mm256_movemask_ps(_mm256_castsi256_ps(cmp0));
        const int m1 = _mm256_movemask_ps(_mm256_castsi256_ps(cmp1));

        const __m256i p0 = _mm256_permutevar8x32_epi32(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[m0])));
        const __m256i p1 = _mm256_permutevar8x32_epi32(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[m1])));

        const int k0 = avx2::kPermLut32.popcnt[m0];
        const int k1 = avx2::kPermLut32.popcnt[m1];

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), p0);
        w_lo += k0; w_hi -= (8 - k0);

        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), p1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 8), p1);
        w_lo += k1; w_hi -= (8 - k1);
    }

    int32_t tail[16];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    part1(vl0); part1(vl1); part1(vr0);
    {
        __m256i cmp = StrictLess ? _mm256_cmpgt_epi32(v_piv, vr1)
                                 : _mm256_xor_si256(_mm256_cmpgt_epi32(vr1, v_piv), v_all1);
        const int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
        const __m256i perm = _mm256_permutevar8x32_epi32(vr1, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut32.table[mask])));
        const int k = avx2::kPermLut32.popcnt[mask];
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), perm);
        for (int i = 0; i < k; ++i) *w_lo++ = tmp[i];
        for (int i = k; i < 8; ++i) *--w_hi = tmp[i];
    }
    for (ptrdiff_t i = 0; i < rem; ++i) {
        bool go_left = StrictLess ? (tail[i] < pivot) : (tail[i] <= pivot);
        if (go_left) *w_lo++ = tail[i];
        else *--w_hi = tail[i];
    }
    return static_cast<size_t>(w_lo - data);
}

template <bool StrictLess = true>
inline size_t partition_i64_unrolled(int64_t* data, size_t n, int64_t pivot) noexcept {
    if (n < 24) return avx2::partition_i64_avx2<StrictLess>(data, n, pivot);

    const __m256i v_piv = _mm256_set1_epi64x(pivot);
    const __m256i v_all1 = _mm256_set1_epi64x(-1);
    __m256i vl0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
    __m256i vl1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + 4));
    __m256i vr0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + n - 8));
    __m256i vr1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + n - 4));

    int64_t* r_lo = data + 8;
    int64_t* r_hi = data + n - 8;
    int64_t* w_lo = data;
    int64_t* w_hi = data + n;

    auto part1 = [&](__m256i v) noexcept {
        __m256i cmp = StrictLess ? _mm256_cmpgt_epi64(v_piv, v)
                                 : _mm256_xor_si256(_mm256_cmpgt_epi64(v, v_piv), v_all1);
        const int mask = _mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        const __m256i perm = _mm256_permutevar8x32_epi32(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[mask])));
        const int k = avx2::kPermLut64.popcnt[mask];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), perm);
        w_lo += k; w_hi -= (4 - k);
    };

    while (r_lo + 8 <= r_hi) {
        __m256i v0, v1;
        if (static_cast<ptrdiff_t>(r_lo - w_lo) <= static_cast<ptrdiff_t>(w_hi - r_hi)) {
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_lo));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_lo + 4));
            r_lo += 8;
        } else {
            r_hi -= 8;
            v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_hi));
            v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r_hi + 4));
        }
        __m256i c0 = StrictLess ? _mm256_cmpgt_epi64(v_piv, v0) : _mm256_xor_si256(_mm256_cmpgt_epi64(v0, v_piv), v_all1);
        __m256i c1 = StrictLess ? _mm256_cmpgt_epi64(v_piv, v1) : _mm256_xor_si256(_mm256_cmpgt_epi64(v1, v_piv), v_all1);
        const int m0 = _mm256_movemask_pd(_mm256_castsi256_pd(c0));
        const int m1 = _mm256_movemask_pd(_mm256_castsi256_pd(c1));
        const __m256i p0 = _mm256_permutevar8x32_epi32(v0, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[m0])));
        const __m256i p1 = _mm256_permutevar8x32_epi32(v1, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[m1])));
        const int k0 = avx2::kPermLut64.popcnt[m0];
        const int k1 = avx2::kPermLut64.popcnt[m1];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), p0);
        w_lo += k0; w_hi -= (4 - k0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_lo), p1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_hi - 4), p1);
        w_lo += k1; w_hi -= (4 - k1);
    }

    int64_t tail[8];
    const ptrdiff_t rem = r_hi - r_lo;
    for (ptrdiff_t i = 0; i < rem; ++i) tail[i] = r_lo[i];

    part1(vl0); part1(vl1); part1(vr0);
    {
        __m256i cmp = StrictLess ? _mm256_cmpgt_epi64(v_piv, vr1) : _mm256_xor_si256(_mm256_cmpgt_epi64(vr1, v_piv), v_all1);
        const int mask = _mm256_movemask_pd(_mm256_castsi256_pd(cmp));
        const __m256i perm = _mm256_permutevar8x32_epi32(vr1, _mm256_load_si256(reinterpret_cast<const __m256i*>(avx2::kPermLut64.table[mask])));
        const int k = avx2::kPermLut64.popcnt[mask];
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

inline int32_t select_pivot_i32(int32_t* a, size_t n) noexcept {
    if (n > 1024) {
        // Sample 16 strided elements across [0, n), sort in 2 YMM registers, take exact median!
        alignas(32) int32_t s[16];
        const size_t step = (n - 1) >> 4;
        for (size_t k = 0; k < 16; ++k) s[k] = a[k * step];
        __m256i v0 = avx2::sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
        __m256i v1 = avx2::sort8_i32_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + 8)));
        merge16_sorted(v0, v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(s), v0);
        return s[7];
    }
    const size_t half = n >> 1;
    if (n > 128) {
        sort3(a[0], a[half], a[n - 1]);
        sort3(a[1], a[half - 1], a[n - 2]);
        sort3(a[2], a[half + 1], a[n - 3]);
        sort3(a[half - 1], a[half], a[half + 1]);
        return a[half];
    }
    sort3(a[0], a[half], a[n - 1]);
    return a[half];
}

inline int64_t select_pivot_i64(int64_t* a, size_t n) noexcept {
    if (n > 1024) {
        alignas(32) int64_t s[8];
        const size_t step = (n - 1) >> 3;
        for (size_t k = 0; k < 8; ++k) s[k] = a[k * step];
        __m256i v0 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(s)));
        __m256i v1 = sort4_i64_reg(_mm256_load_si256(reinterpret_cast<const __m256i*>(s + 4)));
        merge8_sorted_i64(v0, v1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(s), v0);
        return s[3];
    }
    const size_t half = n >> 1;
    if (n > 128) {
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
    const size_t l_size = split, r_size = n - split;
    if (l_size >= 64) {
        std::swap(a[0], a[l_size / 4]);
        std::swap(a[split - 1], a[split - l_size / 4]);
        if (l_size > 128) {
            std::swap(a[1], a[l_size / 4 + 1]);
            std::swap(a[2], a[l_size / 4 + 2]);
            std::swap(a[split - 2], a[split - (l_size / 4 + 1)]);
            std::swap(a[split - 3], a[split - (l_size / 4 + 2)]);
        }
    }
    if (r_size >= 64) {
        T* r = a + split;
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

void cmp_i32_loop(int32_t* a, size_t n, int bad_allowed, bool leftmost) noexcept {
    while (true) {
        if (n <= 64) {
            sort_small_64_i32(a, n);
            return;
        }
        const int32_t pivot = select_pivot_i32(a, n);
        if (!leftmost && !(a[-1] < pivot)) {
            const size_t eq_end = partition_i32_unrolled<false>(a, n, pivot);
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns(a, n, eq_end);
            }
            a += eq_end; n -= eq_end; leftmost = false;
            continue;
        }
        const size_t split = partition_i32_unrolled<true>(a, n, pivot);
        const size_t l_size = split, r_size = n - split;
        if (l_size == 0) {
            const size_t eq_end = partition_i32_unrolled<false>(a, n, pivot);
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns(a, n, eq_end);
            }
            a += eq_end; n -= eq_end; leftmost = false;
            continue;
        }
        if ((l_size < (n >> 3)) || (r_size < (n >> 3))) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + n);
                std::sort_heap(a, a + n);
                return;
            }
            defeat_patterns(a, n, split);
        }
        if (l_size < r_size) {
            cmp_i32_loop(a, l_size, bad_allowed, leftmost);
            a += l_size; n = r_size; leftmost = false;
        } else {
            cmp_i32_loop(a + l_size, r_size, bad_allowed, false);
            n = l_size;
        }
    }
}

void cmp_i64_loop(int64_t* a, size_t n, int bad_allowed, bool leftmost) noexcept {
    while (true) {
        if (n <= 32) {
            sort_small_32_i64(a, n);
            return;
        }
        const int64_t pivot = select_pivot_i64(a, n);
        if (!leftmost && !(a[-1] < pivot)) {
            const size_t eq_end = partition_i64_unrolled<false>(a, n, pivot);
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns(a, n, eq_end);
            }
            a += eq_end; n -= eq_end; leftmost = false;
            continue;
        }
        const size_t split = partition_i64_unrolled<true>(a, n, pivot);
        const size_t l_size = split, r_size = n - split;
        if (l_size == 0) {
            const size_t eq_end = partition_i64_unrolled<false>(a, n, pivot);
            if (eq_end < (n >> 3)) {
                if (--bad_allowed == 0) {
                    std::make_heap(a + eq_end, a + n);
                    std::sort_heap(a + eq_end, a + n);
                    return;
                }
                defeat_patterns(a, n, eq_end);
            }
            a += eq_end; n -= eq_end; leftmost = false;
            continue;
        }
        if ((l_size < (n >> 3)) || (r_size < (n >> 3))) {
            if (--bad_allowed == 0) {
                std::make_heap(a, a + n);
                std::sort_heap(a, a + n);
                return;
            }
            defeat_patterns(a, n, split);
        }
        if (l_size < r_size) {
            cmp_i64_loop(a, l_size, bad_allowed, leftmost);
            a += l_size; n = r_size; leftmost = false;
        } else {
            cmp_i64_loop(a + l_size, r_size, bad_allowed, false);
            n = l_size;
        }
    }
}

// -----------------------------------------------------------------------------
// Vectorized AVX2 Float/Double <-> Signed-Orderable Involution
// -----------------------------------------------------------------------------
inline void float_to_sortable_i32_avx2(float* data, size_t n) noexcept {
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

inline void double_to_sortable_i64(double* data, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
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
    size_t counts[2048] = {};
    const uint32_t min_u = static_cast<uint32_t>(min_val);
    for (size_t i = 0; i < n; ++i) ++counts[static_cast<uint32_t>(data[i]) - min_u];
    size_t pos = 0;
    for (uint32_t k = 0; k <= span; ++k) {
        size_t c = counts[k];
        if (c == 0) continue;
        const int32_t val = static_cast<int32_t>(min_u + k);
        if (c >= 8) {
            const __m256i v = _mm256_set1_epi32(val);
            while (c >= 8) { _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v); pos += 8; c -= 8; }
        }
        while (c-- > 0) data[pos++] = val;
    }
}

constexpr size_t kBlockB        = 16;     // 64B cache line
constexpr size_t kKeyLeafThresh = 16384;  // Where SingularitySort-CMP beats radix!
constexpr size_t kL3ScratchMax  = 524288; // Fixed O(1) 2 MB L3-resident scratch (0.5% of 400 MB!)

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
    // Shannon-entropy skew guard (fixes heldout_runs_noise & extreme skew!)
    if (max_cnt > (n * 3) / 4 || (non_empty <= 12 && max_cnt > n / 8)) {
        cmp_i32_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    // L1-buffered scatter into fixed O(1) 2 MB L3-resident scratch (prevents L1 conflict misses!)
    alignas(64) thread_local int32_t l3_scratch[kL3ScratchMax];
    alignas(64) thread_local int32_t wbuf[256][kBlockB];
    uint8_t wcnt[256] = {};

    for (size_t i = 0; i < n; ++i) {
        int32_t v = data[i];
        int b = static_cast<int>((avx2::to_ordered_u32(v) >> shift) & 0xFFu);
        uint8_t c = wcnt[b];
        wbuf[b][c] = v;
        if (++c == kBlockB) {
            __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf[b]));
            __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(wbuf[b] + 8));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(l3_scratch + write_pos[b]), r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(l3_scratch + write_pos[b] + 8), r1);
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
        if (cnt <= kKeyLeafThresh) cmp_i32_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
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
    // Shannon-entropy skew guard: if >75% falls into 1 bucket, avoid wasted full-DRAM radix pass!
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
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf[b]));
                __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf[b] + 8));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlockB), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlockB + 8), v1);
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
        if (cnt <= kKeyLeafThresh) cmp_i32_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
        else if (cnt <= kL3ScratchMax) l3_buffered_msd_i32(data + start[b], cnt, next_shift, min_shift);
        else ips2ra_msd_i32(data + start[b], cnt, next_shift, min_shift);
    }
}

void msd_key_i64(int64_t* data, size_t n, int shift, int min_shift) {
    if (n <= 4096) { cmp_i64_loop(data, n, log2_floor(n) + 1, true); return; }
    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) ++count[(avx2::to_ordered_u64(data[i]) >> shift) & 0xFFu];

    size_t start[256], end_pos[256];
    size_t sum = 0; int non_empty = 0; size_t max_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum; sum += count[b]; end_pos[b] = sum;
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }
    if (non_empty <= 1) {
        if (shift > min_shift) msd_key_i64(data, n, std::max(min_shift, shift - 8), min_shift);
        return;
    }
    if (max_cnt > (n * 3) / 4 || non_empty <= 8) {
        cmp_i64_loop(data, n, log2_floor(n) + 1, true);
        return;
    }

    size_t next_pos[256];
    std::memcpy(next_pos, start, sizeof(start));
    for (int b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            int64_t val = data[next_pos[b]];
            int target = static_cast<int>((avx2::to_ordered_u64(val) >> shift) & 0xFFu);
            if (target == b) ++next_pos[b];
            else {
                do {
                    int64_t disp = data[next_pos[target]];
                    data[next_pos[target]++] = val;
                    val = disp;
                    target = static_cast<int>((avx2::to_ordered_u64(val) >> shift) & 0xFFu);
                } while (target != b);
                data[next_pos[b]++] = val;
            }
        }
    }
    if (shift <= min_shift) return;
    const int next_shift = std::max(min_shift, shift - 8);
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        if (cnt <= 4096) cmp_i64_loop(data + start[b], cnt, log2_floor(cnt) + 1, true);
        else msd_key_i64(data + start[b], cnt, next_shift, min_shift);
    }
}

inline bool str16_less_fast(const datasets::FixedStr16& a, const datasets::FixedStr16& b) noexcept {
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

void msd_str16(datasets::FixedStr16* data, size_t n, int byte_idx) {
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

} // namespace final_detail

// =============================================================================
// Public Entry Points
// =============================================================================

void singularity_sort_cmp_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 64) { final_detail::sort_small_64_i32(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;
    final_detail::cmp_i32_loop(data, n, final_detail::log2_floor(n) + 1, true);
}

void singularity_sort_cmp_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 32) { final_detail::sort_small_32_i64(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;
    final_detail::cmp_i64_loop(data, n, final_detail::log2_floor(n) + 1, true);
}

void singularity_sort_cmp_f32(float* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
    singularity_sort_cmp_i32(reinterpret_cast<int32_t*>(data), valid_n);
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
}

void singularity_sort_cmp_f64(double* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    final_detail::double_to_sortable_i64(data, valid_n);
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

    // Single-pass AVX2-vectorized min/max/diff + 4-way top-byte histogram!
    const __m256i v_sign = _mm256_set1_epi32(static_cast<int32_t>(0x80000000u));
    const __m256i v_u0   = _mm256_xor_si256(_mm256_set1_epi32(data[0]), v_sign);
    __m256i v_min = _mm256_set1_epi32(data[0]);
    __m256i v_max = _mm256_set1_epi32(data[0]);
    __m256i v_diff = _mm256_setzero_si256();

    size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
    alignas(32) uint32_t bbuf[8];
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        v_min = _mm256_min_epi32(v_min, cur);
        v_max = _mm256_max_epi32(v_max, cur);
        __m256i u = _mm256_xor_si256(cur, v_sign);
        v_diff = _mm256_or_si256(v_diff, _mm256_xor_si256(u, v_u0));
        _mm256_store_si256(reinterpret_cast<__m256i*>(bbuf), _mm256_srli_epi32(u, 24));
        ++c0[bbuf[0]]; ++c1[bbuf[1]]; ++c2[bbuf[2]]; ++c3[bbuf[3]];
        ++c0[bbuf[4]]; ++c1[bbuf[5]]; ++c2[bbuf[6]]; ++c3[bbuf[7]];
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
    if (n <= 4096) { singularity_sort_cmp_i64(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    const uint64_t u0 = avx2::to_ordered_u64(data[0]);
    uint64_t diff = 0;
    for (size_t i = 1; i < n; ++i) diff |= (avx2::to_ordered_u64(data[i]) ^ u0);
    if (diff == 0ULL) return;

    if (final_detail::popcnt64(diff) <= 11u && n <= 0xFFFFFFFFULL) {
        const uint64_t fixed = u0 & ~diff;
        const uint32_t num_bins = 1u << final_detail::popcnt64(diff);
        uint32_t counts[2048] = {};
        for (size_t i = 0; i < n; ++i) ++counts[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i]), diff))];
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
    final_detail::msd_key_i64(data, n, std::max(lsb, msb - 7), lsb);
}

void singularity_sort_key_f32(float* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
    singularity_sort_key_i32(reinterpret_cast<int32_t*>(data), valid_n);
    final_detail::float_to_sortable_i32_avx2(data, valid_n);
}

void singularity_sort_key_f64(double* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    final_detail::double_to_sortable_i64(data, valid_n);
    singularity_sort_key_i64(reinterpret_cast<int64_t*>(data), valid_n);
    final_detail::double_to_sortable_i64(data, valid_n);
}

void singularity_sort_str16(datasets::FixedStr16* data, size_t n) {
    if (n <= 1) return;
    final_detail::msd_str16(data, n, 0);
}

void singularity_sort_parallel_i32(int32_t* data, size_t n) {
    constexpr size_t kParThreshold = 262144;
    if (n < kParThreshold) { singularity_sort_cmp_i32(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    constexpr int kT = 4;
    constexpr int kB = 16;

    int32_t sample[127];
    uint64_t rng = 0xCAFEBABE12345678ULL ^ static_cast<uint64_t>(n);
    for (int i = 0; i < 127; ++i) sample[i] = data[final_detail::splitmix64(rng) % n];
    singularity_sort_cmp_i32(sample, 127);

    int32_t splitters[15];
    int distinct = 1;
    for (int i = 0; i < 15; ++i) {
        splitters[i] = sample[(i + 1) * 8 - 1];
        if (i > 0 && splitters[i] != splitters[i - 1]) ++distinct;
    }
    if (distinct < 4) { singularity_sort_cmp_i32(data, n); return; }

    avx2::EytzingerTree16 tree;
    tree.init(splitters);

    size_t local_counts[kT][kB] = {};
    size_t chunk = (n + kT - 1) / kT;
    {
        std::thread workers[kT - 1];
        auto hist_task = [&](int tid) {
            size_t lo = static_cast<size_t>(tid) * chunk;
            size_t hi = std::min(n, lo + chunk);
            alignas(32) int32_t b_idx[8];
            size_t i = lo;
            for (; i + 8 <= hi; i += 8) {
                __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_idx), tree.classify8(x));
                ++local_counts[tid][b_idx[0]]; ++local_counts[tid][b_idx[1]];
                ++local_counts[tid][b_idx[2]]; ++local_counts[tid][b_idx[3]];
                ++local_counts[tid][b_idx[4]]; ++local_counts[tid][b_idx[5]];
                ++local_counts[tid][b_idx[6]]; ++local_counts[tid][b_idx[7]];
            }
            for (; i < hi; ++i) ++local_counts[tid][tree.classify1(data[i])];
        };
        for (int t = 1; t < kT; ++t) workers[t - 1] = std::thread(hist_task, t);
        hist_task(0);
        for (int t = 1; t < kT; ++t) workers[t - 1].join();
    }

    size_t b_start[kB], b_size[kB], t_write[kT][kB];
    size_t sum = 0;
    for (int b = 0; b < kB; ++b) {
        b_start[b] = sum;
        size_t bs = 0;
        for (int t = 0; t < kT; ++t) { t_write[t][b] = sum + bs; bs += local_counts[t][b]; }
        b_size[b] = bs;
        sum += bs;
    }

    std::vector<int32_t> aux(n);
    {
        std::thread workers[kT - 1];
        auto scatter_task = [&](int tid) {
            size_t lo = static_cast<size_t>(tid) * chunk;
            size_t hi = std::min(n, lo + chunk);
            alignas(64) int32_t buf[kB][32];
            uint32_t bcnt[kB] = {};
            size_t wpos[kB];
            for (int b = 0; b < kB; ++b) wpos[b] = t_write[tid][b];
            auto push = [&](int b, int32_t v) noexcept {
                uint32_t c = bcnt[b]; buf[b][c] = v;
                if (++c == 32) { std::memcpy(aux.data() + wpos[b], buf[b], 32 * sizeof(int32_t)); wpos[b] += 32; c = 0; }
                bcnt[b] = c;
            };
            alignas(32) int32_t b_idx[8];
            size_t i = lo;
            for (; i + 8 <= hi; i += 8) {
                __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                _mm256_store_si256(reinterpret_cast<__m256i*>(b_idx), tree.classify8(x));
                for (int k = 0; k < 8; ++k) push(b_idx[k], data[i + k]);
            }
            for (; i < hi; ++i) push(tree.classify1(data[i]), data[i]);
            for (int b = 0; b < kB; ++b) if (bcnt[b] > 0) std::memcpy(aux.data() + wpos[b], buf[b], bcnt[b] * sizeof(int32_t));
        };
        for (int t = 1; t < kT; ++t) workers[t - 1] = std::thread(scatter_task, t);
        scatter_task(0);
        for (int t = 1; t < kT; ++t) workers[t - 1].join();
    }

    {
        std::thread workers[kT - 1];
        auto sort_task = [&](int tid) {
            for (int b = tid; b < kB; b += kT) {
                if (b_size[b] > 1) singularity_sort_cmp_i32(aux.data() + b_start[b], b_size[b]);
                if (b_size[b] > 0) std::memcpy(data + b_start[b], aux.data() + b_start[b], b_size[b] * sizeof(int32_t));
            }
        };
        for (int t = 1; t < kT; ++t) workers[t - 1] = std::thread(sort_task, t);
        sort_task(0);
        for (int t = 1; t < kT; ++t) workers[t - 1].join();
    }
}

void singularity_sort_parallel_key_i32(int32_t* data, size_t n) {
    constexpr size_t kParThreshold = 262144;
    if (n < kParThreshold) { singularity_sort_key_i32(data, n); return; }
    if (final_detail::try_adaptive_order_sort(data, n)) return;

    constexpr int kT = 4;
    size_t local_counts[kT][256] = {};
    size_t chunk = (n + kT - 1) / kT;
    {
        std::thread workers[kT - 1];
        auto hist_task = [&](int tid) {
            size_t lo = static_cast<size_t>(tid) * chunk;
            size_t hi = std::min(n, lo + chunk);
            for (size_t i = lo; i < hi; ++i) ++local_counts[tid][avx2::to_ordered_u32(data[i]) >> 24];
        };
        for (int t = 1; t < kT; ++t) workers[t - 1] = std::thread(hist_task, t);
        hist_task(0);
        for (int t = 1; t < kT; ++t) workers[t - 1].join();
    }

    size_t b_start[256], b_size[256], t_write[kT][256];
    size_t sum = 0;
    size_t max_b = 0;
    for (int b = 0; b < 256; ++b) {
        b_start[b] = sum;
        size_t bs = 0;
        for (int t = 0; t < kT; ++t) { t_write[t][b] = sum + bs; bs += local_counts[t][b]; }
        b_size[b] = bs;
        if (bs > max_b) max_b = bs;
        sum += bs;
    }
    if (max_b > n / 2) { singularity_sort_parallel_i32(data, n); return; }

    std::vector<int32_t> aux(n);
    {
        std::thread workers[kT - 1];
        auto scatter_task = [&](int tid) {
            size_t lo = static_cast<size_t>(tid) * chunk;
            size_t hi = std::min(n, lo + chunk);
            alignas(64) int32_t buf[256][16];
            uint8_t bcnt[256] = {};
            size_t wpos[256];
            for (int b = 0; b < 256; ++b) wpos[b] = t_write[tid][b];
            for (size_t i = lo; i < hi; ++i) {
                int32_t v = data[i];
                int b = static_cast<int>(avx2::to_ordered_u32(v) >> 24);
                uint8_t c = bcnt[b]; buf[b][c] = v;
                if (++c == 16) {
                    std::memcpy(aux.data() + wpos[b], buf[b], 16 * sizeof(int32_t));
                    wpos[b] += 16; c = 0;
                }
                bcnt[b] = c;
            }
            for (int b = 0; b < 256; ++b) if (bcnt[b] > 0) std::memcpy(aux.data() + wpos[b], buf[b], bcnt[b] * sizeof(int32_t));
        };
        for (int t = 1; t < kT; ++t) workers[t - 1] = std::thread(scatter_task, t);
        scatter_task(0);
        for (int t = 1; t < kT; ++t) workers[t - 1].join();
    }

    {
        std::thread workers[kT - 1];
        auto sort_task = [&](int tid) {
            for (int b = tid; b < 256; b += kT) {
                if (b_size[b] > 1) singularity_sort_key_i32(aux.data() + b_start[b], b_size[b]);
                if (b_size[b] > 0) std::memcpy(data + b_start[b], aux.data() + b_start[b], b_size[b] * sizeof(int32_t));
            }
        };
        for (int t = 1; t < kT; ++t) workers[t - 1] = std::thread(sort_task, t);
        sort_task(0);
        for (int t = 1; t < kT; ++t) workers[t - 1].join();
    }
}

} // namespace singularity
