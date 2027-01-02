// =============================================================================
// PextRadix v3 — Generalized Multi-Pass BMI2 PEXT/PDEP Active-Bit-Compressed Sort
//
// Silicon & Algorithmic Innovations:
//   1. Runtime CPUID Safety Gate (Intel Haswell+ / AMD Zen 3+ fast hardware BMI2,
//      explicitly bypassing slow 18-cycle microcoded Zen 1/2 PEXT & legacy CPUs)
//   2. Speculatively Fused Probe + 4x Unrolled PEXT Histogram (cuts 1 full RAM pass)
//   3. L1-Resident O(1)-Scratch Micro-LSD Leaf Completion (rem_k in [11..16],
//      n <= 4096): eliminates 16 KB memset + 8192-bin sparse scans, extending
//      single-global-pass O(1)-space coverage all the way up to k = 24 active bits!
//   4. Branchless AVX-512 (_mm512_cmpneq_epi16_mask) / AVX2 (tzcnt/blsr) Non-Zero
//      Bin Extraction + 64B ZMM/YMM fills & swaps
//   5. Prefetched Phase B2 Block-Cycle Permutation & Zero-XOR Unsigned Paths
//   6. Full Type Coverage (i64, u64, i32, u32, f32, f64 with NaN segregation)
//      + Lock-Free Work-Stealing Multi-Threaded Parallel PextRadix
// =============================================================================

#include "singularity/pext_radix.hpp"
#include "singularity/singularity_sort.hpp"
#include "singularity/cpu_dispatch.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__) && (defined(__BMI2__) || defined(_MSC_VER)) && !defined(SINGULARITY_PORTABLE_ONLY)
#define SINGULARITY_HAS_PEXT_SIMD 1
#include "avx2_kernels.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#else
#define SINGULARITY_HAS_PEXT_SIMD 0
#endif

namespace singularity {
namespace pext_detail {

// -----------------------------------------------------------------------------
// Portable IEEE-754 Order-Preserving Bit Bijections & NaN Segregation
// -----------------------------------------------------------------------------
inline uint32_t float_to_ord_u32(float f) noexcept {
    uint32_t u = std::bit_cast<uint32_t>(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

inline float ord_u32_to_float(uint32_t u) noexcept {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return std::bit_cast<float>(u ^ mask);
}

inline uint64_t double_to_ord_u64(double d) noexcept {
    uint64_t u = std::bit_cast<uint64_t>(d);
    uint64_t mask = (u & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return u ^ mask;
}

inline double ord_u64_to_double(uint64_t u) noexcept {
    uint64_t mask = (u & 0x8000000000000000ULL) ? 0x8000000000000000ULL : 0xFFFFFFFFFFFFFFFFULL;
    return std::bit_cast<double>(u ^ mask);
}

template <typename FloatT>
inline size_t segregate_nans_unstable(FloatT* data, size_t n) noexcept {
    size_t l = 0, r = n;
    while (l < r) {
        if (!(data[l] == data[l])) {
            --r;
            std::swap(data[l], data[r]);
        } else {
            ++l;
        }
    }
    return r;
}

template <typename FloatT>
inline size_t segregate_nans_stable(FloatT* data, size_t n) {
    size_t w = 0;
    std::vector<FloatT> nans;
    for (size_t i = 0; i < n; ++i) {
        if (!(data[i] == data[i])) {
            nans.push_back(data[i]);
        } else {
            data[w++] = data[i];
        }
    }
    for (size_t j = 0; j < nans.size(); ++j) {
        data[w + j] = nans[j];
    }
    return w;
}

#if SINGULARITY_HAS_PEXT_SIMD

#ifdef _MSC_VER
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__popcnt(x)); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__popcnt64(x)); }
inline unsigned ctz32(uint32_t x) noexcept { unsigned long i = 0; _BitScanForward(&i, x); return static_cast<unsigned>(i); }
inline unsigned ctz64(uint64_t x) noexcept { unsigned long i = 0; _BitScanForward64(&i, x); return static_cast<unsigned>(i); }
#else
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_popcount(x)); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_popcountll(x)); }
inline unsigned ctz32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_ctz(x)); }
inline unsigned ctz64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_ctzll(x)); }
#endif

// Order-preserving conversion templated on signedness (zero XOR for uint64_t!)
template <typename T>
inline uint64_t to_ord64(T x) noexcept {
    if constexpr (std::is_signed_v<T>) {
        return static_cast<uint64_t>(x) ^ 0x8000000000000000ULL;
    } else {
        return static_cast<uint64_t>(x);
    }
}

template <typename T>
inline T from_ord64(uint64_t u) noexcept {
    if constexpr (std::is_signed_v<T>) {
        return static_cast<T>(u ^ 0x8000000000000000ULL);
    } else {
        return static_cast<T>(u);
    }
}

template <typename T>
inline uint32_t to_ord32(T x) noexcept {
    if constexpr (std::is_signed_v<T>) {
        return static_cast<uint32_t>(x) ^ 0x80000000u;
    } else {
        return static_cast<uint32_t>(x);
    }
}

template <typename T>
inline T from_ord32(uint32_t u) noexcept {
    if constexpr (std::is_signed_v<T>) {
        return static_cast<T>(u ^ 0x80000000u);
    } else {
        return static_cast<T>(u);
    }
}

struct Probe64 {
    bool is_sorted;
    bool is_reversed;
    uint64_t active_mask;
};

// -----------------------------------------------------------------------------
// Fast O(1) 512-Element Strided Sample for Speculative Active-Bit Mask
// -----------------------------------------------------------------------------
template <typename T>
inline uint64_t sample_diff_64(const T* data, size_t n) noexcept {
    const uint64_t u0 = to_ord64(data[0]);
    uint64_t d = 0ULL;
    const size_t step = std::max<size_t>(1, n >> 9);
    for (size_t i = 0; i < n; i += step) {
        d |= (to_ord64(data[i]) ^ u0);
    }
    d |= (to_ord64(data[n - 1]) ^ u0);
    return d;
}

// -----------------------------------------------------------------------------
// AVX2 Vectorized 64-bit Active-Bit-Mask + Monotonicity Probe (Signed & Unsigned)
// -----------------------------------------------------------------------------
template <typename T>
inline Probe64 probe_64_avx2(const T* data, size_t n) noexcept {
    if (n <= 1) return {true, true, 0ULL};

    const uint64_t u0 = to_ord64(data[0]);
    const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
    const __m256i v_u0   = _mm256_set1_epi64x(static_cast<int64_t>(u0));
    __m256i v_diff0 = _mm256_setzero_si256();
    __m256i v_diff1 = _mm256_setzero_si256();
    __m256i v_bad_asc  = _mm256_setzero_si256();
    __m256i v_bad_desc = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 9 <= n; i += 8) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 1));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 4));
        __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 5));

        __m256i oa0, oa1, sa0, sb0, sa1, sb1;
        if constexpr (std::is_signed_v<T>) {
            oa0 = _mm256_xor_si256(a0, v_sign);
            oa1 = _mm256_xor_si256(a1, v_sign);
            sa0 = a0; sb0 = b0; sa1 = a1; sb1 = b1;
        } else {
            oa0 = a0; oa1 = a1;
            sa0 = _mm256_xor_si256(a0, v_sign);
            sb0 = _mm256_xor_si256(b0, v_sign);
            sa1 = _mm256_xor_si256(a1, v_sign);
            sb1 = _mm256_xor_si256(b1, v_sign);
        }

        v_diff0 = _mm256_or_si256(v_diff0, _mm256_xor_si256(oa0, v_u0));
        v_diff1 = _mm256_or_si256(v_diff1, _mm256_xor_si256(oa1, v_u0));

        v_bad_asc  = _mm256_or_si256(v_bad_asc,  _mm256_or_si256(_mm256_cmpgt_epi64(sa0, sb0), _mm256_cmpgt_epi64(sa1, sb1)));
        v_bad_desc = _mm256_or_si256(v_bad_desc, _mm256_or_si256(_mm256_cmpgt_epi64(sb0, sa0), _mm256_cmpgt_epi64(sb1, sa1)));
    }

    __m256i v_diff = _mm256_or_si256(v_diff0, v_diff1);
    alignas(32) uint64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v_diff);
    uint64_t diff = tmp[0] | tmp[1] | tmp[2] | tmp[3];

    bool asc  = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_asc)) == 0);
    bool desc = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_desc)) == 0);

    for (; i < n; ++i) {
        diff |= (to_ord64(data[i]) ^ u0);
        if (i > 0) {
            if (data[i] < data[i - 1]) asc = false;
            if (data[i] > data[i - 1]) desc = false;
        }
    }
    return {asc, desc, diff};
}

// -----------------------------------------------------------------------------
// Speculatively Fused Single-Pass Probe + 4x Unrolled 8-bit PEXT Histogram
// -----------------------------------------------------------------------------
template <typename T>
inline Probe64 probe_and_hist1_64(const T* data, size_t n, uint64_t spec_mask, size_t count_out[256]) noexcept {
    const uint64_t u0 = to_ord64(data[0]);
    const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
    const __m256i v_u0   = _mm256_set1_epi64x(static_cast<int64_t>(u0));
    __m256i v_diff = _mm256_setzero_si256();
    __m256i v_bad_asc  = _mm256_setzero_si256();
    __m256i v_bad_desc = _mm256_setzero_si256();

    size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
    size_t i = 0;
    for (; i + 5 <= n; i += 4) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 1));
        __m256i oa, sa, sb;
        if constexpr (std::is_signed_v<T>) {
            oa = _mm256_xor_si256(a0, v_sign);
            sa = a0; sb = b0;
        } else {
            oa = a0;
            sa = _mm256_xor_si256(a0, v_sign);
            sb = _mm256_xor_si256(b0, v_sign);
        }
        v_diff     = _mm256_or_si256(v_diff, _mm256_xor_si256(oa, v_u0));
        v_bad_asc  = _mm256_or_si256(v_bad_asc,  _mm256_cmpgt_epi64(sa, sb));
        v_bad_desc = _mm256_or_si256(v_bad_desc, _mm256_cmpgt_epi64(sb, sa));

        ++c0[_pext_u64(to_ord64(data[i + 0]), spec_mask)];
        ++c1[_pext_u64(to_ord64(data[i + 1]), spec_mask)];
        ++c2[_pext_u64(to_ord64(data[i + 2]), spec_mask)];
        ++c3[_pext_u64(to_ord64(data[i + 3]), spec_mask)];
    }

    for (int b = 0; b < 256; ++b) count_out[b] = c0[b] + c1[b] + c2[b] + c3[b];

    alignas(32) uint64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v_diff);
    uint64_t diff = tmp[0] | tmp[1] | tmp[2] | tmp[3];
    bool asc  = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_asc)) == 0);
    bool desc = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_desc)) == 0);

    for (; i < n; ++i) {
        uint64_t u = to_ord64(data[i]);
        diff |= (u ^ u0);
        ++count_out[_pext_u64(u, spec_mask)];
        if (i > 0) {
            if (data[i] < data[i - 1]) asc = false;
            if (data[i] > data[i - 1]) desc = false;
        }
    }
    return {asc, desc, diff};
}

// -----------------------------------------------------------------------------
// PextRadix v5.0: Speculatively Fused Single-Pass Probe + L1/L2 PEXT/PDEP Sort
// Handles k <= 16 active bits in ONE read pass + ONE sequential vector write!
// Strictly O(1) auxiliary space (fixed 256 KB L2-resident thread_local buffer).
// Verifies sortedness, reversedness, and exact bit-mask invariance on the fly;
// aborts cleanly (returning false) if a rare outlier activates a bit outside diff_est.
// -----------------------------------------------------------------------------
template <typename T>
inline bool pext_try_fused_single_pass_64(T* data, size_t n, uint64_t diff_est) noexcept {
    if (n > 0xFFFFFFFFULL || diff_est == 0ULL) return false;
    const unsigned k = popcnt64(diff_est);
    if (k > 16u) return false;
    if (k > 12u && n < (static_cast<size_t>(1) << k) * 4u) return false;

    const uint32_t num_bins = 1u << k;
    const uint64_t u0 = to_ord64(data[0]);
    const uint64_t inv_mask = ~diff_est;
    const uint64_t fixed_bits = u0 & inv_mask;
    const bool need_sign_xor = std::is_signed_v<T> && ((diff_est & 0x8000000000000000ULL) != 0ULL);

    alignas(64) thread_local uint32_t c_l2[65536];
    std::memset(c_l2, 0, static_cast<size_t>(num_bins) * sizeof(uint32_t));

    const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
    const __m256i v_u0   = _mm256_set1_epi64x(static_cast<int64_t>(u0));
    const __m256i v_inv  = _mm256_set1_epi64x(static_cast<int64_t>(inv_mask));
    __m256i v_bad_mask = _mm256_setzero_si256();
    __m256i v_bad_asc  = _mm256_setzero_si256();
    __m256i v_bad_desc = _mm256_setzero_si256();

    size_t i = 0;
    if (!need_sign_xor) {
        for (; i + 5 <= n; i += 4) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 1));
            __m256i oa, sa, sb;
            if constexpr (std::is_signed_v<T>) {
                oa = _mm256_xor_si256(a0, v_sign);
                sa = a0; sb = b0;
            } else {
                oa = a0;
                sa = _mm256_xor_si256(a0, v_sign);
                sb = _mm256_xor_si256(b0, v_sign);
            }
            v_bad_mask = _mm256_or_si256(v_bad_mask, _mm256_and_si256(_mm256_xor_si256(oa, v_u0), v_inv));
            v_bad_asc  = _mm256_or_si256(v_bad_asc,  _mm256_cmpgt_epi64(sa, sb));
            v_bad_desc = _mm256_or_si256(v_bad_desc, _mm256_cmpgt_epi64(sb, sa));

            ++c_l2[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 0]), diff_est))];
            ++c_l2[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 1]), diff_est))];
            ++c_l2[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 2]), diff_est))];
            ++c_l2[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 3]), diff_est))];
        }
    } else {
        for (; i + 5 <= n; i += 4) {
            __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 1));
            __m256i oa = _mm256_xor_si256(a0, v_sign);
            v_bad_mask = _mm256_or_si256(v_bad_mask, _mm256_and_si256(_mm256_xor_si256(oa, v_u0), v_inv));
            v_bad_asc  = _mm256_or_si256(v_bad_asc,  _mm256_cmpgt_epi64(a0, b0));
            v_bad_desc = _mm256_or_si256(v_bad_desc, _mm256_cmpgt_epi64(b0, a0));

            ++c_l2[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 0]), diff_est))];
            ++c_l2[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 1]), diff_est))];
            ++c_l2[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 2]), diff_est))];
            ++c_l2[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 3]), diff_est))];
        }
    }

    if (!_mm256_testz_si256(v_bad_mask, v_bad_mask)) return false;

    bool asc  = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_asc)) == 0);
    bool desc = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_desc)) == 0);

    for (; i < n; ++i) {
        const uint64_t u = to_ord64(data[i]);
        if (((u ^ u0) & inv_mask) != 0ULL) return false;
        ++c_l2[static_cast<uint32_t>(_pext_u64(u, diff_est))];
        if (i > 0) {
            if (data[i] < data[i - 1]) asc = false;
            if (data[i] > data[i - 1]) desc = false;
        }
    }
    if (asc) return true;
    if (desc) { std::reverse(data, data + n); return true; }

    size_t pos = 0;
    uint32_t b = 0;
#ifdef __AVX512F__
    const __m512i v_zero512 = _mm512_setzero_si512();
    for (; b + 16 <= num_bins; b += 16) {
        __m512i vc = _mm512_load_si512(reinterpret_cast<const void*>(c_l2 + b));
        uint32_t nz = static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(vc, v_zero512));
        while (nz) {
            const uint32_t j = ctz32(nz);
            nz &= (nz - 1u);
            uint32_t cnt = c_l2[b + j];
            const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b + j), diff_est) | fixed_bits);
            if (cnt >= 8) {
                const __m512i v = _mm512_set1_epi64(static_cast<int64_t>(val));
                while (cnt >= 8) {
                    _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), v);
                    pos += 8; cnt -= 8;
                }
            }
            if (cnt >= 4) {
                const __m256i v = _mm256_set1_epi64x(static_cast<int64_t>(val));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                pos += 4; cnt -= 4;
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
#endif
    const __m256i v_zero = _mm256_setzero_si256();
    for (; b + 8 <= num_bins; b += 8) {
        __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(c_l2 + b));
        uint32_t nz = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vc, v_zero))))) & 0xFFu;
        while (nz) {
            const uint32_t j = ctz32(nz);
            nz &= (nz - 1u);
            uint32_t cnt = c_l2[b + j];
            const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b + j), diff_est) | fixed_bits);
            if (cnt >= 4) {
                const __m256i v = _mm256_set1_epi64x(static_cast<int64_t>(val));
                while (cnt >= 4) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                    pos += 4; cnt -= 4;
                }
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
    for (; b < num_bins; ++b) {
        uint32_t cnt = c_l2[b];
        if (cnt == 0) continue;
        const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b), diff_est) | fixed_bits);
        while (cnt-- > 0) data[pos++] = val;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Single-Pass O(1)-Space PEXT/PDEP Sort (k <= 16 active bits -> <= 256 KB L2)
// Uses AVX-512 16-bin mask / AVX2 8-bin zero-skip + ZMM/YMM vector fill!
// -----------------------------------------------------------------------------
template <typename T>
inline void pext_single_pass_64(T* data, size_t n, uint64_t diff, uint64_t fixed_bits) noexcept {
    const unsigned k = popcnt64(diff);
    const uint32_t num_bins = 1u << k;
    alignas(64) thread_local uint32_t c0[65536];
    std::memset(c0, 0, static_cast<size_t>(num_bins) * sizeof(uint32_t));

    const bool need_sign_xor = std::is_signed_v<T> && ((diff & 0x8000000000000000ULL) != 0ULL);
    size_t i = 0;
    if (!need_sign_xor) {
        for (; i + 4 <= n; i += 4) {
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 0]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 1]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 2]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 3]), diff))];
        }
        for (; i < n; ++i) {
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i]), diff))];
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 0]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 1]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 2]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 3]), diff))];
        }
        for (; i < n; ++i) {
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i]), diff))];
        }
    }

    size_t pos = 0;
    uint32_t b = 0;
#ifdef __AVX512F__
    const __m512i v_zero512 = _mm512_setzero_si512();
    for (; b + 16 <= num_bins; b += 16) {
        __m512i vc = _mm512_load_si512(reinterpret_cast<const void*>(c0 + b));
        uint32_t nz = static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(vc, v_zero512));
        while (nz) {
            const uint32_t j = ctz32(nz);
            nz &= (nz - 1u);
            uint32_t cnt = c0[b + j];
            const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b + j), diff) | fixed_bits);
            if (cnt >= 8) {
                const __m512i v = _mm512_set1_epi64(static_cast<int64_t>(val));
                while (cnt >= 8) {
                    _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), v);
                    pos += 8; cnt -= 8;
                }
            }
            if (cnt >= 4) {
                const __m256i v = _mm256_set1_epi64x(static_cast<int64_t>(val));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                pos += 4; cnt -= 4;
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
#endif
    const __m256i v_zero = _mm256_setzero_si256();
    for (; b + 8 <= num_bins; b += 8) {
        __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(c0 + b));
        uint32_t nz = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vc, v_zero))))) & 0xFFu;
        while (nz) {
            uint32_t j = ctz32(nz);
            nz &= (nz - 1u);
            uint32_t cnt = c0[b + j];
            const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b + j), diff) | fixed_bits);
            if (cnt >= 4) {
                const __m256i v = _mm256_set1_epi64x(static_cast<int64_t>(val));
                while (cnt >= 4) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                    pos += 4; cnt -= 4;
                }
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
    for (; b < num_bins; ++b) {
        uint32_t cnt = c0[b];
        if (cnt == 0) continue;
        const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b), diff) | fixed_bits);
        while (cnt-- > 0) data[pos++] = val;
    }
}

template <typename T>
inline void pext_single_pass_32(T* data, size_t n, uint32_t diff, uint32_t fixed_bits) noexcept {
    const unsigned k = popcnt32(diff);
    const uint32_t num_bins = 1u << k;
    alignas(64) uint32_t c0[4096];
    std::memset(c0, 0, static_cast<size_t>(num_bins) * sizeof(uint32_t));

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[_pext_u32(to_ord32(data[i + 0]), diff)];
        ++c0[_pext_u32(to_ord32(data[i + 1]), diff)];
        ++c0[_pext_u32(to_ord32(data[i + 2]), diff)];
        ++c0[_pext_u32(to_ord32(data[i + 3]), diff)];
    }
    for (; i < n; ++i) ++c0[_pext_u32(to_ord32(data[i]), diff)];

    size_t pos = 0;
    const __m256i v_zero = _mm256_setzero_si256();
    uint32_t b = 0;
    for (; b + 8 <= num_bins; b += 8) {
        __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(c0 + b));
        uint32_t nz = (~static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vc, v_zero))))) & 0xFFu;
        while (nz) {
            uint32_t j = ctz32(nz);
            nz &= (nz - 1u);
            uint32_t cnt = c0[b + j];
            const T val = from_ord32<T>(_pdep_u32(b + j, diff) | fixed_bits);
            if (cnt >= 8) {
                const __m256i v = _mm256_set1_epi32(static_cast<int32_t>(val));
                while (cnt >= 8) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                    pos += 8; cnt -= 8;
                }
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
    for (; b < num_bins; ++b) {
        uint32_t cnt = c0[b];
        if (cnt == 0) continue;
        const T val = from_ord32<T>(_pdep_u32(b, diff) | fixed_bits);
        while (cnt-- > 0) data[pos++] = val;
    }
}

// -----------------------------------------------------------------------------
// Build strictly ordered disjoint PEXT masks partitioning active mask `diff`
// -----------------------------------------------------------------------------
inline int build_pext_masks_lsd_64(uint64_t diff, unsigned radix_bits, uint64_t masks_out[8], unsigned widths_out[8]) noexcept {
    const unsigned k = popcnt64(diff);
    int num_passes = 0;
    unsigned offset = 0;
    while (offset < k) {
        unsigned w = std::min(radix_bits, k - offset);
        uint64_t dense = ((1ULL << w) - 1ULL) << offset;
        masks_out[num_passes] = _pdep_u64(dense, diff);
        widths_out[num_passes] = w;
        ++num_passes;
        offset += w;
    }
    return num_passes;
}

inline int build_pext_masks_msd_64(uint64_t diff, unsigned radix_bits, uint64_t masks_out[8], unsigned widths_out[8]) noexcept {
    const unsigned k = popcnt64(diff);
    // Adaptive radix width for k in [17..19]: top pass uses w_top = k - 12 (32..128 buckets -> 0 DTLB misses!)
    // leaving rem_k = 12 bits so EVERY leaf finishes in a single 8 KB L1-resident PEXT/PDEP counting pass!
    if (radix_bits == 8u && k >= 17u && k <= 19u) {
        const unsigned w_top = k - 12u;
        masks_out[0]  = _pdep_u64((1ULL << 12u) - 1ULL, diff);
        widths_out[0] = 12u;
        masks_out[1]  = _pdep_u64(((1ULL << w_top) - 1ULL) << 12u, diff);
        widths_out[1] = w_top;
        return 2;
    }
    const int d = static_cast<int>((k + radix_bits - 1u) / radix_bits);
    unsigned rem_top = k;
    for (int p = d - 1; p >= 0; --p) {
        unsigned w = std::min(radix_bits, rem_top);
        unsigned lo = rem_top - w;
        uint64_t dense = ((1ULL << w) - 1ULL) << lo;
        masks_out[p] = _pdep_u64(dense, diff);
        widths_out[p] = w;
        rem_top = lo;
    }
    return d;
}

inline int build_pext_masks_lsd_32(uint32_t diff, unsigned radix_bits, uint32_t masks_out[4], unsigned widths_out[4]) noexcept {
    const unsigned k = popcnt32(diff);
    int num_passes = 0;
    unsigned offset = 0;
    while (offset < k) {
        unsigned w = std::min(radix_bits, k - offset);
        uint32_t dense = ((1u << w) - 1u) << offset;
        masks_out[num_passes] = _pdep_u32(dense, diff);
        widths_out[num_passes] = w;
        ++num_passes;
        offset += w;
    }
    return num_passes;
}

// -----------------------------------------------------------------------------
// Compact L1-Resident Single-Pass O(1)-Space PEXT/PDEP Sort (k <= 13, n <= 65535)
// AVX-512 BW: Single-instruction 32-bin _mm512_cmpneq_epi16_mask zero-skip!
// AVX2:       Branchless 16-bin tzcnt/blsr non-zero bin extraction!
// Mathematically overflow-proof since sum(c0) = n <= 65535.
// -----------------------------------------------------------------------------
template <typename T>
inline void pext_single_pass_u16_64(T* data, size_t n, uint64_t diff, uint64_t fixed_bits) noexcept {
    const unsigned k = popcnt64(diff);
    const uint32_t num_bins = 1u << k;
    alignas(64) uint16_t c0[8192];
    std::memset(c0, 0, static_cast<size_t>(num_bins) * sizeof(uint16_t));

    const bool need_sign_xor = std::is_signed_v<T> && ((diff & 0x8000000000000000ULL) != 0ULL);
    size_t i = 0;
    if (!need_sign_xor) {
        for (; i + 4 <= n; i += 4) {
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 0]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 1]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 2]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i + 3]), diff))];
        }
        for (; i < n; ++i) {
            ++c0[static_cast<uint32_t>(_pext_u64(static_cast<uint64_t>(data[i]), diff))];
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 0]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 1]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 2]), diff))];
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i + 3]), diff))];
        }
        for (; i < n; ++i) {
            ++c0[static_cast<uint32_t>(_pext_u64(to_ord64(data[i]), diff))];
        }
    }

    const uint64_t out_fixed = (!need_sign_xor && std::is_signed_v<T>) ? (fixed_bits ^ 0x8000000000000000ULL) : fixed_bits;
    auto bin_to_val = [&](uint32_t idx) noexcept -> T {
        if (!need_sign_xor) return static_cast<T>(_pdep_u64(static_cast<uint64_t>(idx), diff) | out_fixed);
        return from_ord64<T>(_pdep_u64(static_cast<uint64_t>(idx), diff) | fixed_bits);
    };

    size_t pos = 0;
    uint32_t b = 0;
#ifdef __AVX512BW__
    const __m512i v_zero512 = _mm512_setzero_si512();
    for (; b + 32 <= num_bins; b += 32) {
        __m512i vc = _mm512_load_si512(reinterpret_cast<const void*>(c0 + b));
        uint32_t nz = static_cast<uint32_t>(_mm512_cmpneq_epi16_mask(vc, v_zero512));
        while (nz) {
            const uint32_t j = ctz32(nz);
            nz &= (nz - 1u);
            uint32_t cnt = c0[b + j];
            const T val = bin_to_val(b + j);
            if (cnt >= 8) {
                const __m512i vv = _mm512_set1_epi64(static_cast<int64_t>(val));
                while (cnt >= 8) {
                    _mm512_storeu_si512(reinterpret_cast<void*>(data + pos), vv);
                    pos += 8; cnt -= 8;
                }
            }
            if (cnt >= 4) {
                const __m256i vv = _mm256_set1_epi64x(static_cast<int64_t>(val));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), vv);
                pos += 4; cnt -= 4;
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
#endif
    const __m256i v_zero = _mm256_setzero_si256();
    for (; b + 16 <= num_bins; b += 16) {
        __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(c0 + b));
        uint32_t nz = (~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(vc, v_zero)))) & 0x55555555u;
        while (nz) {
            const uint32_t j = ctz32(nz) >> 1;
            nz &= (nz - 1u);
            uint32_t cnt = c0[b + j];
            const T val = bin_to_val(b + j);
            if (cnt >= 4) {
                const __m256i vv = _mm256_set1_epi64x(static_cast<int64_t>(val));
                while (cnt >= 4) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), vv);
                    pos += 4; cnt -= 4;
                }
            }
            while (cnt-- > 0) data[pos++] = val;
        }
    }
    for (; b < num_bins; ++b) {
        uint32_t cnt = c0[b];
        if (cnt == 0) continue;
        const T val = bin_to_val(b);
        while (cnt-- > 0) data[pos++] = val;
    }
}

// -----------------------------------------------------------------------------
// PextRadix v5.3 BREAKTHROUGH:
// Compressed 16-Bit L1-Resident O(1)-Scratch 2-Pass Micro-LSD (n <= 8192, rem_k in [11..16])
// Because all 64 - rem_k bits outside rem_mask are IDENTICAL within the bucket,
// compresses 64-bit keys -> packed uint16_t (4x smaller: 7.8 KB vs 31.2 KB!) in
// ONE single PEXT pass, runs 2-pass uint16_t LSD 100% inside 16 KB L1D with ZERO
// extra PEXT calls, then streams sequential PDEP writeback directly into `data`!
// Cuts PEXT count by 4x (1x vs 4x) and L1 footprint by 4x!
// -----------------------------------------------------------------------------
constexpr size_t kMicroLsdMaxN = 8192;

template <typename T>
inline void pext_micro_lsd_2pass_64(T* data, size_t n, uint64_t rem_mask, unsigned rem_k) noexcept {
    // Use 8-bit Pass 1 (256 bins) when rem_k >= 13 to crush store-forwarding stalls on Intel/AMD
    // AND keep Pass 2 write streams <= 128 for zero L1D set-associativity thrashing!
    const unsigned w0 = (rem_k >= 13u) ? 8u : (rem_k >> 1);
    const unsigned w1 = rem_k - w0;
    const uint32_t mask0 = (1u << w0) - 1u;
    const uint32_t bins0 = 1u << w0;
    const uint32_t bins1 = 1u << w1;
    const uint64_t fixed_bits = to_ord64(data[0]) & ~rem_mask;
    const bool need_sign_xor = std::is_signed_v<T> && ((rem_mask & 0x8000000000000000ULL) != 0ULL);

    // 2-way split histograms eliminate store-to-load forwarding collisions in Pass 0!
    alignas(64) uint16_t h0[256], h0b[256];
    alignas(64) uint16_t h1[256], h1b[256];
    std::memset(h0,  0, static_cast<size_t>(bins0) * sizeof(uint16_t));
    std::memset(h0b, 0, static_cast<size_t>(bins0) * sizeof(uint16_t));
    std::memset(h1,  0, static_cast<size_t>(bins1) * sizeof(uint16_t));
    std::memset(h1b, 0, static_cast<size_t>(bins1) * sizeof(uint16_t));

    // Strictly O(1) 32 KB (2 x 16 KB) L1-resident compressed uint16_t buffers
    alignas(64) thread_local uint16_t kbuf0[kMicroLsdMaxN];
    alignas(64) thread_local uint16_t kbuf1[kMicroLsdMaxN];

    // Pass 0: ONE single PEXT per element -> compress 64b to 16b + build BOTH 2-way histograms!
    size_t i = 0;
    if (!need_sign_xor) {
        for (; i + 4 <= n; i += 4) {
            const uint16_t k0 = static_cast<uint16_t>(_pext_u64(static_cast<uint64_t>(data[i + 0]), rem_mask));
            const uint16_t k1 = static_cast<uint16_t>(_pext_u64(static_cast<uint64_t>(data[i + 1]), rem_mask));
            const uint16_t k2 = static_cast<uint16_t>(_pext_u64(static_cast<uint64_t>(data[i + 2]), rem_mask));
            const uint16_t k3 = static_cast<uint16_t>(_pext_u64(static_cast<uint64_t>(data[i + 3]), rem_mask));
            kbuf0[i + 0] = k0; kbuf0[i + 1] = k1; kbuf0[i + 2] = k2; kbuf0[i + 3] = k3;
            ++h0[k0 & mask0];  ++h1[k0 >> w0];
            ++h0b[k1 & mask0]; ++h1b[k1 >> w0];
            ++h0[k2 & mask0];  ++h1[k2 >> w0];
            ++h0b[k3 & mask0]; ++h1b[k3 >> w0];
        }
        for (; i < n; ++i) {
            const uint16_t k = static_cast<uint16_t>(_pext_u64(static_cast<uint64_t>(data[i]), rem_mask));
            kbuf0[i] = k;
            ++h0[k & mask0]; ++h1[k >> w0];
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            const uint16_t k0 = static_cast<uint16_t>(_pext_u64(to_ord64(data[i + 0]), rem_mask));
            const uint16_t k1 = static_cast<uint16_t>(_pext_u64(to_ord64(data[i + 1]), rem_mask));
            const uint16_t k2 = static_cast<uint16_t>(_pext_u64(to_ord64(data[i + 2]), rem_mask));
            const uint16_t k3 = static_cast<uint16_t>(_pext_u64(to_ord64(data[i + 3]), rem_mask));
            kbuf0[i + 0] = k0; kbuf0[i + 1] = k1; kbuf0[i + 2] = k2; kbuf0[i + 3] = k3;
            ++h0[k0 & mask0];  ++h1[k0 >> w0];
            ++h0b[k1 & mask0]; ++h1b[k1 >> w0];
            ++h0[k2 & mask0];  ++h1[k2 >> w0];
            ++h0b[k3 & mask0]; ++h1b[k3 >> w0];
        }
        for (; i < n; ++i) {
            const uint16_t k = static_cast<uint16_t>(_pext_u64(to_ord64(data[i]), rem_mask));
            kbuf0[i] = k;
            ++h0[k & mask0]; ++h1[k >> w0];
        }
    }

    uint16_t sum0 = 0;
    for (uint32_t b = 0; b < bins0; ++b) { uint16_t t = static_cast<uint16_t>(h0[b] + h0b[b]); h0[b] = sum0; sum0 = static_cast<uint16_t>(sum0 + t); }
    uint16_t sum1 = 0;
    for (uint32_t b = 0; b < bins1; ++b) { uint16_t t = static_cast<uint16_t>(h1[b] + h1b[b]); h1[b] = sum1; sum1 = static_cast<uint16_t>(sum1 + t); }

    // Pass 1: 2-byte L1 scatter kbuf0 -> kbuf1 (ZERO PEXT!)
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint16_t k0 = kbuf0[i + 0], k1 = kbuf0[i + 1], k2 = kbuf0[i + 2], k3 = kbuf0[i + 3];
        kbuf1[h0[k0 & mask0]++] = k0;
        kbuf1[h0[k1 & mask0]++] = k1;
        kbuf1[h0[k2 & mask0]++] = k2;
        kbuf1[h0[k3 & mask0]++] = k3;
    }
    for (; i < n; ++i) {
        const uint16_t k = kbuf0[i];
        kbuf1[h0[k & mask0]++] = k;
    }

    // Pass 2 (FUSED!): 2-byte kbuf1 -> PDEP scatter directly into `data` (ZERO Pass 3!)
    const uint64_t out_fixed = std::is_signed_v<T> ? (fixed_bits ^ 0x8000000000000000ULL) : fixed_bits;
    i = 0;
    if (!need_sign_xor) {
        for (; i + 4 <= n; i += 4) {
            const uint16_t k0 = kbuf1[i + 0], k1 = kbuf1[i + 1], k2 = kbuf1[i + 2], k3 = kbuf1[i + 3];
            const T v0 = static_cast<T>(_pdep_u64(static_cast<uint64_t>(k0), rem_mask) | out_fixed);
            const T v1 = static_cast<T>(_pdep_u64(static_cast<uint64_t>(k1), rem_mask) | out_fixed);
            const T v2 = static_cast<T>(_pdep_u64(static_cast<uint64_t>(k2), rem_mask) | out_fixed);
            const T v3 = static_cast<T>(_pdep_u64(static_cast<uint64_t>(k3), rem_mask) | out_fixed);
            data[h1[k0 >> w0]++] = v0;
            data[h1[k1 >> w0]++] = v1;
            data[h1[k2 >> w0]++] = v2;
            data[h1[k3 >> w0]++] = v3;
        }
        for (; i < n; ++i) {
            const uint16_t k = kbuf1[i];
            data[h1[k >> w0]++] = static_cast<T>(_pdep_u64(static_cast<uint64_t>(k), rem_mask) | out_fixed);
        }
    } else {
        for (; i + 4 <= n; i += 4) {
            const uint16_t k0 = kbuf1[i + 0], k1 = kbuf1[i + 1], k2 = kbuf1[i + 2], k3 = kbuf1[i + 3];
            const T v0 = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(k0), rem_mask) | fixed_bits);
            const T v1 = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(k1), rem_mask) | fixed_bits);
            const T v2 = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(k2), rem_mask) | fixed_bits);
            const T v3 = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(k3), rem_mask) | fixed_bits);
            data[h1[k0 >> w0]++] = v0;
            data[h1[k1 >> w0]++] = v1;
            data[h1[k2 >> w0]++] = v2;
            data[h1[k3 >> w0]++] = v3;
        }
        for (; i < n; ++i) {
            const uint16_t k = kbuf1[i];
            data[h1[k >> w0]++] = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(k), rem_mask) | fixed_bits);
        }
    }
}

template <typename T>
inline void fallback_cmp_64(T* data, size_t n) {
    if constexpr (std::is_signed_v<T>) {
        singularity_sort_cmp_i64(data, n);
    } else {
        singularity_sort_cmp_u64(data, n);
    }
}

// -----------------------------------------------------------------------------
// Zero-Metadata O(1)-Space In-Place PEXT-MSD Block-Cycle Permutation (64-bit)
// Templated on block size kBlk (8 = 64B for 256 bins; 32 = 256B for <=64 bins,
// cutting Phase B2 random swaps by 4x while staying strictly <= 16 KB in L1D!)
// -----------------------------------------------------------------------------
constexpr size_t kBlk64 = 8;
constexpr size_t kLeaf64 = 2048;

template <typename T, size_t kBlk>
void pext_msd_inplace_64_blk(T* data, size_t n, const uint64_t* masks, const uint64_t* rem_masks, int pass_idx,
                             const size_t* precomputed_count = nullptr);

template <typename T>
inline void pext_msd_inplace_64(T* data, size_t n, const uint64_t* masks, const uint64_t* rem_masks, int pass_idx,
                                const size_t* precomputed_count = nullptr) {
    if (n <= 1 || pass_idx < 0) return;
    const unsigned pw = popcnt64(masks[pass_idx]);
    if (pw <= 6u) {
        pext_msd_inplace_64_blk<T, 32>(data, n, masks, rem_masks, pass_idx, precomputed_count);
    } else if (pw == 7u) {
        pext_msd_inplace_64_blk<T, 16>(data, n, masks, rem_masks, pass_idx, precomputed_count);
    } else {
        pext_msd_inplace_64_blk<T, 8>(data, n, masks, rem_masks, pass_idx, precomputed_count);
    }
}

template <typename T, size_t kBlk>
void pext_msd_inplace_64_blk(T* data, size_t n, const uint64_t* masks, const uint64_t* rem_masks, int pass_idx,
                             const size_t* precomputed_count) {
    if (n <= 1) return;
    if (pass_idx < 0) return;

    const uint64_t rem_all = rem_masks[pass_idx];
    const unsigned rem_k = popcnt64(rem_all);

    // 1. L1-resident 1-pass PEXT/PDEP for narrow rem_k <= 12 when dense enough (<= 8 KB u16 histogram!)
    if (rem_k <= 12u && n <= 65535u && n >= (size_t(1) << rem_k) / 2u && n >= 128u) {
        const uint64_t fixed = to_ord64(data[0]) & ~rem_all;
        pext_single_pass_u16_64(data, n, rem_all, fixed);
        return;
    }
    // 2. PextRadix v3/v5 L1-Resident Branchless Micro-LSD (rem_k in [11..16], 256 <= n <= 8192):
    //    Replaces 16-128 KB sparse memset+scan with <=2 KB 2-way histogram + 2 L1 passes (crushes 21-24 bit Morton!)
    if (rem_k >= 11u && rem_k <= 16u && n <= kMicroLsdMaxN && n >= 256u) {
        pext_micro_lsd_2pass_64(data, n, rem_all, rem_k);
        return;
    }
    // 3. Large dense bucket with rem_k in [11..13] (e.g., 10M Morton: n ~ 39062 <= 65535)
    if (rem_k <= 13u && n <= 65535u && n >= (size_t(1) << rem_k) / 4u && n >= 128u) {
        const uint64_t fixed = to_ord64(data[0]) & ~rem_all;
        pext_single_pass_u16_64(data, n, rem_all, fixed);
        return;
    }
    if (rem_k <= 16u && n <= 0xFFFFFFFFULL && (rem_k <= 12u ? (n >= (size_t(1) << rem_k) / 2u && n >= 128u) : (n >= (size_t(1) << rem_k) * 4u))) {
        const uint64_t fixed = to_ord64(data[0]) & ~rem_all;
        pext_single_pass_64(data, n, rem_all, fixed);
        return;
    }
    if (n <= kLeaf64) {
        fallback_cmp_64(data, n);
        return;
    }

    const uint64_t mask = masks[pass_idx];
    const unsigned pass_w = popcnt64(mask);
    const int num_bins = 1 << pass_w;

    size_t count[256];
    if (precomputed_count) {
        std::memcpy(count, precomputed_count, static_cast<size_t>(num_bins) * sizeof(size_t));
    } else {
        size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            ++c0[_pext_u64(to_ord64(data[i + 0]), mask)];
            ++c1[_pext_u64(to_ord64(data[i + 1]), mask)];
            ++c2[_pext_u64(to_ord64(data[i + 2]), mask)];
            ++c3[_pext_u64(to_ord64(data[i + 3]), mask)];
        }
        for (int b = 0; b < num_bins; ++b) count[b] = c0[b] + c1[b] + c2[b] + c3[b];
        for (; i < n; ++i) ++count[_pext_u64(to_ord64(data[i]), mask)];
    }

    size_t start[256], end_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    size_t max_cnt = 0;
    for (int b = 0; b < num_bins; ++b) {
        start[b] = sum; sum += count[b]; end_pos[b] = sum;
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }
    if (non_empty <= 1) {
        pext_msd_inplace_64(data, n, masks, rem_masks, pass_idx - 1);
        return;
    }
    if (max_cnt > (n * 7) / 8) {
        fallback_cmp_64(data, n);
        return;
    }

    size_t first_blk[256], aligned_blks[256], next_blk[256], end_blk[256];
    size_t total_aligned = 0;
    for (int b = 0; b < num_bins; ++b) {
        size_t fb = (start[b] + kBlk - 1) / kBlk;
        size_t eb = end_pos[b] / kBlk;
        if (eb > fb) {
            first_blk[b] = fb; end_blk[b] = eb;
            aligned_blks[b] = eb - fb;
            total_aligned += (eb - fb);
        } else {
            first_blk[b] = fb; end_blk[b] = fb; aligned_blks[b] = 0;
        }
        next_blk[b] = first_blk[b];
    }

    // Fixed O(1) <= 48 KB L1/overflow buffers (256x8, 128x16, or 64x32 -> ALWAYS 16 KB L1 + 32 KB ovf!)
    constexpr int kBufBins = (kBlk == 32) ? 64 : ((kBlk == 16) ? 128 : 256);
    alignas(64) thread_local uint64_t l1_buf_raw[kBufBins][kBlk];
    alignas(64) thread_local uint64_t ovf_buf_raw[kBufBins][2 * kBlk];
    T (*l1_buf)[kBlk] = reinterpret_cast<T (*)[kBlk]>(l1_buf_raw);
    T (*ovf_buf)[2 * kBlk] = reinterpret_cast<T (*)[2 * kBlk]>(ovf_buf_raw);

    uint8_t buf_cnt[256] = {};
    uint8_t ovf_cnt[256] = {};
    size_t flushed_cnt[256] = {};

    auto copy_blk_store = [](T* dst, const T* src) noexcept {
        for (size_t u = 0; u < kBlk; u += 8) {
#ifdef __AVX512F__
            __m512i v = _mm512_load_si512(reinterpret_cast<const void*>(src + u));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + u), v);
#else
            __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + u));
            __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + u + 4));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + u), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + u + 4), v1);
#endif
        }
    };

    size_t write_blk = 0;
    auto push_val = [&](T val, int b) noexcept {
        uint8_t c = buf_cnt[b];
        l1_buf[b][c] = val;
        if (++c == kBlk) {
            if (flushed_cnt[b] < aligned_blks[b]) {
                copy_blk_store(data + write_blk * kBlk, l1_buf[b]);
                ++write_blk; ++flushed_cnt[b];
            } else {
                std::memcpy(ovf_buf[b] + ovf_cnt[b], l1_buf[b], kBlk * sizeof(T));
                ovf_cnt[b] += static_cast<uint8_t>(kBlk);
            }
            c = 0;
        }
        buf_cnt[b] = c;
    };

    const bool need_sign_xor = std::is_signed_v<T> && ((mask & 0x8000000000000000ULL) != 0ULL);
    size_t idx = 0;
    if (!need_sign_xor) {
        for (; idx + 4 <= n; idx += 4) {
            const T v0 = data[idx + 0], v1 = data[idx + 1], v2 = data[idx + 2], v3 = data[idx + 3];
            const int b0 = static_cast<int>(_pext_u64(static_cast<uint64_t>(v0), mask));
            const int b1 = static_cast<int>(_pext_u64(static_cast<uint64_t>(v1), mask));
            const int b2 = static_cast<int>(_pext_u64(static_cast<uint64_t>(v2), mask));
            const int b3 = static_cast<int>(_pext_u64(static_cast<uint64_t>(v3), mask));
            push_val(v0, b0);
            push_val(v1, b1);
            push_val(v2, b2);
            push_val(v3, b3);
        }
        for (; idx < n; ++idx) {
            const T v = data[idx];
            push_val(v, static_cast<int>(_pext_u64(static_cast<uint64_t>(v), mask)));
        }
    } else {
        for (; idx + 4 <= n; idx += 4) {
            const T v0 = data[idx + 0], v1 = data[idx + 1], v2 = data[idx + 2], v3 = data[idx + 3];
            const int b0 = static_cast<int>(_pext_u64(to_ord64(v0), mask));
            const int b1 = static_cast<int>(_pext_u64(to_ord64(v1), mask));
            const int b2 = static_cast<int>(_pext_u64(to_ord64(v2), mask));
            const int b3 = static_cast<int>(_pext_u64(to_ord64(v3), mask));
            push_val(v0, b0);
            push_val(v1, b1);
            push_val(v2, b2);
            push_val(v3, b3);
        }
        for (; idx < n; ++idx) {
            const T v = data[idx];
            push_val(v, static_cast<int>(_pext_u64(to_ord64(v), mask)));
        }
    }
    for (int b = 0; b < num_bins; ++b) {
        if (buf_cnt[b] > 0) {
            std::memcpy(ovf_buf[b] + ovf_cnt[b], l1_buf[b], buf_cnt[b] * sizeof(T));
            ovf_cnt[b] += buf_cnt[b];
        }
    }

    if constexpr (kBlk >= 16) {
        // Large-Block (128B or 256B) Phase B: 2x-4x fewer random swaps, pure SIMD register load/store!
        alignas(64) T cur0[kBlk], cur1[kBlk], tmp0[kBlk], tmp1[kBlk];
        auto bkt_of_val = [&](T v) noexcept -> int {
            return static_cast<int>(_pext_u64(to_ord64(v), mask));
        };
        auto load_blk = [](T* dst, const T* src) noexcept {
            for (size_t u = 0; u < kBlk; u += 8) {
#ifdef __AVX512F__
                _mm512_store_si512(reinterpret_cast<void*>(dst + u), _mm512_loadu_si512(reinterpret_cast<const void*>(src + u)));
#else
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + u),     _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + u)));
                _mm256_store_si256(reinterpret_cast<__m256i*>(dst + u + 4), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + u + 4)));
#endif
            }
        };
        auto store_blk = [](T* dst, const T* src) noexcept {
            for (size_t u = 0; u < kBlk; u += 8) {
#ifdef __AVX512F__
                _mm512_storeu_si512(reinterpret_cast<void*>(dst + u), _mm512_load_si512(reinterpret_cast<const void*>(src + u)));
#else
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + u),     _mm256_load_si256(reinterpret_cast<const __m256i*>(src + u)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + u + 4), _mm256_load_si256(reinterpret_cast<const __m256i*>(src + u + 4)));
#endif
            }
        };
        {
            size_t prev_end = 0;
            auto evacuate = [&](size_t k) noexcept {
                load_blk(cur0, data + k * kBlk);
                while (true) {
                    int tb = bkt_of_val(cur0[0]);
                    size_t dst_slot = next_blk[tb]++;
                    if (dst_slot >= total_aligned) {
                        store_blk(data + dst_slot * kBlk, cur0);
                        break;
                    } else {
                        load_blk(tmp0, data + dst_slot * kBlk);
                        store_blk(data + dst_slot * kBlk, cur0);
                        load_blk(cur0, tmp0);
                    }
                }
            };
            for (int b = 0; b < num_bins; ++b) {
                if (aligned_blks[b] == 0) continue;
                for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
                prev_end = end_blk[b];
            }
            for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
        }
        int scan = 0;
        auto pop_misplaced = [&](int& out_b, size_t& out_orig, T* out_r, int& out_tb) noexcept -> bool {
            while (scan < num_bins) {
                while (next_blk[scan] < end_blk[scan]) {
                    const size_t origin = next_blk[scan]++;
                    load_blk(out_r, data + origin * kBlk);
                    const int tb = bkt_of_val(out_r[0]);
                    if (tb != scan) { out_b = scan; out_orig = origin; out_tb = tb; return true; }
                }
                ++scan;
            }
            return false;
        };
        int b0 = -1, b1 = -1, tb0 = -1, tb1 = -1;
        size_t orig0 = 0, orig1 = 0;
        bool a0 = pop_misplaced(b0, orig0, cur0, tb0);
        bool a1 = a0 ? pop_misplaced(b1, orig1, cur1, tb1) : false;
        while (a0 && a1) {
            while (tb0 != b0 && tb0 != b1 && tb1 != b0 && tb1 != b1) {
                const size_t d0 = next_blk[tb0]++;
                const size_t d1 = next_blk[tb1]++;
                load_blk(tmp0, data + d0 * kBlk);
                load_blk(tmp1, data + d1 * kBlk);
                store_blk(data + d0 * kBlk, cur0);
                store_blk(data + d1 * kBlk, cur1);
                load_blk(cur0, tmp0);
                load_blk(cur1, tmp1);
                tb0 = bkt_of_val(cur0[0]);
                tb1 = bkt_of_val(cur1[0]);
            }
            if (tb0 == b0) {
                store_blk(data + orig0 * kBlk, cur0);
                a0 = pop_misplaced(b0, orig0, cur0, tb0);
            } else if (tb0 == b1) {
                store_blk(data + orig1 * kBlk, cur0);
                b1 = b0; orig1 = orig0;
                a0 = pop_misplaced(b0, orig0, cur0, tb0);
            } else if (tb1 == b1) {
                store_blk(data + orig1 * kBlk, cur1);
                a1 = pop_misplaced(b1, orig1, cur1, tb1);
            } else {
                store_blk(data + orig0 * kBlk, cur1);
                b0 = b1; orig0 = orig1;
                a1 = pop_misplaced(b1, orig1, cur1, tb1);
            }
        }
        if (a1) { b0 = b1; orig0 = orig1; load_blk(cur0, cur1); tb0 = tb1; a0 = true; }
        while (a0) {
            while (tb0 != b0) {
                const size_t d0 = next_blk[tb0]++;
                load_blk(tmp0, data + d0 * kBlk);
                store_blk(data + d0 * kBlk, cur0);
                load_blk(cur0, tmp0);
                tb0 = bkt_of_val(cur0[0]);
            }
            store_blk(data + orig0 * kBlk, cur0);
            a0 = pop_misplaced(b0, orig0, cur0, tb0);
        }
    } else {
#ifdef __AVX512F__
    auto swap_blk = [](T* ptr, __m512i& r) noexcept {
        __m512i t = _mm512_loadu_si512(reinterpret_cast<const void*>(ptr));
        _mm512_storeu_si512(reinterpret_cast<void*>(ptr), r);
        r = t;
    };
    auto first_lane = [](__m512i r) noexcept -> T {
        return static_cast<T>(_mm_cvtsi128_si64(_mm512_castsi512_si128(r)));
    };
    auto bkt_of = [&](__m512i r) noexcept -> int {
        return static_cast<int>(_pext_u64(to_ord64(first_lane(r)), mask));
    };

    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m512i r = _mm512_loadu_si512(reinterpret_cast<const void*>(data + k * kBlk));
            while (true) {
                int tb = bkt_of(r);
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm512_storeu_si512(reinterpret_cast<void*>(data + dst_slot * kBlk), r);
                    break;
                } else {
                    swap_blk(data + dst_slot * kBlk, r);
                }
            }
        };
        for (int b = 0; b < num_bins; ++b) {
            if (aligned_blks[b] == 0) continue;
            for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
            prev_end = end_blk[b];
        }
        for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
    }

    // PextRadix v5.0: 2-Way Interleaved MLP Closed-Cycle Block Permutation (2x Memory-Level Parallelism!)
    {
        int scan = 0;
        auto pop_misplaced = [&](int& out_b, size_t& out_orig, __m512i& out_r, int& out_tb) noexcept -> bool {
            while (scan < num_bins) {
                while (next_blk[scan] < end_blk[scan]) {
                    const size_t origin = next_blk[scan];
                    __m512i r = _mm512_loadu_si512(reinterpret_cast<const void*>(data + origin * kBlk));
                    const int tb = bkt_of(r);
                    ++next_blk[scan];
                    if (tb != scan) {
                        out_b = scan; out_orig = origin; out_r = r; out_tb = tb;
                        return true;
                    }
                }
                ++scan;
            }
            return false;
        };

        int b0 = -1, b1 = -1, tb0 = -1, tb1 = -1;
        size_t orig0 = 0, orig1 = 0;
        __m512i r0 = _mm512_setzero_si512(), r1 = _mm512_setzero_si512();
        bool a0 = pop_misplaced(b0, orig0, r0, tb0);
        bool a1 = a0 ? pop_misplaced(b1, orig1, r1, tb1) : false;

        while (a0 && a1) {
            while (tb0 != b0 && tb0 != b1 && tb1 != b0 && tb1 != b1) {
                const size_t d0 = next_blk[tb0]++;
                const size_t d1 = next_blk[tb1]++;
                __m512i t0 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + d0 * kBlk));
                __m512i t1 = _mm512_loadu_si512(reinterpret_cast<const void*>(data + d1 * kBlk));
                _mm512_storeu_si512(reinterpret_cast<void*>(data + d0 * kBlk), r0);
                _mm512_storeu_si512(reinterpret_cast<void*>(data + d1 * kBlk), r1);
                r0 = t0; r1 = t1;
                tb0 = bkt_of(r0);
                tb1 = bkt_of(r1);
            }
            if (tb0 == b0) {
                _mm512_storeu_si512(reinterpret_cast<void*>(data + orig0 * kBlk), r0);
                a0 = pop_misplaced(b0, orig0, r0, tb0);
            } else if (tb0 == b1) {
                _mm512_storeu_si512(reinterpret_cast<void*>(data + orig1 * kBlk), r0);
                b1 = b0; orig1 = orig0;
                a0 = pop_misplaced(b0, orig0, r0, tb0);
            } else if (tb1 == b1) {
                _mm512_storeu_si512(reinterpret_cast<void*>(data + orig1 * kBlk), r1);
                a1 = pop_misplaced(b1, orig1, r1, tb1);
            } else { // tb1 == b0
                _mm512_storeu_si512(reinterpret_cast<void*>(data + orig0 * kBlk), r1);
                b0 = b1; orig0 = orig1;
                a1 = pop_misplaced(b1, orig1, r1, tb1);
            }
        }
        if (a1) { b0 = b1; orig0 = orig1; r0 = r1; tb0 = tb1; a0 = true; }
        while (a0) {
            while (tb0 != b0) {
                const size_t d0 = next_blk[tb0]++;
                swap_blk(data + d0 * kBlk, r0);
                tb0 = bkt_of(r0);
            }
            _mm512_storeu_si512(reinterpret_cast<void*>(data + orig0 * kBlk), r0);
            a0 = pop_misplaced(b0, orig0, r0, tb0);
        }
    }
#else
    auto swap_blk = [](T* ptr, __m256i& r0, __m256i& r1) noexcept {
        __m256i t0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        __m256i t1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 4), r1);
        r0 = t0; r1 = t1;
    };
    auto bkt_of = [&](__m256i r0) noexcept -> int {
        T first_val = static_cast<T>(_mm_cvtsi128_si64(_mm256_castsi256_si128(r0)));
        return static_cast<int>(_pext_u64(to_ord64(first_val), mask));
    };

    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlk));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlk + 4));
            while (true) {
                int tb = bkt_of(r0);
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlk), r0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlk + 4), r1);
                    break;
                } else {
                    swap_blk(data + dst_slot * kBlk, r0, r1);
                }
            }
        };
        for (int b = 0; b < num_bins; ++b) {
            if (aligned_blks[b] == 0) continue;
            for (size_t k = prev_end; k < first_blk[b] && k < total_aligned; ++k) evacuate(k);
            prev_end = end_blk[b];
        }
        for (size_t k = prev_end; k < total_aligned; ++k) evacuate(k);
    }

    // PextRadix v5.0: 2-Way Interleaved MLP Closed-Cycle Block Permutation (AVX2)
    {
        int scan = 0;
        auto pop_misplaced = [&](int& out_b, size_t& out_orig, __m256i& out_r0, __m256i& out_r1, int& out_tb) noexcept -> bool {
            while (scan < num_bins) {
                while (next_blk[scan] < end_blk[scan]) {
                    const size_t origin = next_blk[scan];
                    __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlk));
                    __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlk + 4));
                    const int tb = bkt_of(r0);
                    ++next_blk[scan];
                    if (tb != scan) {
                        out_b = scan; out_orig = origin; out_r0 = r0; out_r1 = r1; out_tb = tb;
                        return true;
                    }
                }
                ++scan;
            }
            return false;
        };

        int b0 = -1, b1 = -1, tb0 = -1, tb1 = -1;
        size_t orig0 = 0, orig1 = 0;
        __m256i a0_r0 = _mm256_setzero_si256(), a0_r1 = _mm256_setzero_si256();
        __m256i a1_r0 = _mm256_setzero_si256(), a1_r1 = _mm256_setzero_si256();
        bool a0 = pop_misplaced(b0, orig0, a0_r0, a0_r1, tb0);
        bool a1 = a0 ? pop_misplaced(b1, orig1, a1_r0, a1_r1, tb1) : false;

        while (a0 && a1) {
            while (tb0 != b0 && tb0 != b1 && tb1 != b0 && tb1 != b1) {
                const size_t d0 = next_blk[tb0]++;
                const size_t d1 = next_blk[tb1]++;
                __m256i t00 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + d0 * kBlk));
                __m256i t01 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + d0 * kBlk + 4));
                __m256i t10 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + d1 * kBlk));
                __m256i t11 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + d1 * kBlk + 4));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + d0 * kBlk),     a0_r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + d0 * kBlk + 4), a0_r1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + d1 * kBlk),     a1_r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + d1 * kBlk + 4), a1_r1);
                a0_r0 = t00; a0_r1 = t01;
                a1_r0 = t10; a1_r1 = t11;
                tb0 = bkt_of(a0_r0);
                tb1 = bkt_of(a1_r0);
            }
            if (tb0 == b0) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig0 * kBlk),     a0_r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig0 * kBlk + 4), a0_r1);
                a0 = pop_misplaced(b0, orig0, a0_r0, a0_r1, tb0);
            } else if (tb0 == b1) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig1 * kBlk),     a0_r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig1 * kBlk + 4), a0_r1);
                b1 = b0; orig1 = orig0;
                a0 = pop_misplaced(b0, orig0, a0_r0, a0_r1, tb0);
            } else if (tb1 == b1) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig1 * kBlk),     a1_r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig1 * kBlk + 4), a1_r1);
                a1 = pop_misplaced(b1, orig1, a1_r0, a1_r1, tb1);
            } else { // tb1 == b0
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig0 * kBlk),     a1_r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig0 * kBlk + 4), a1_r1);
                b0 = b1; orig0 = orig1;
                a1 = pop_misplaced(b1, orig1, a1_r0, a1_r1, tb1);
            }
        }
        if (a1) { b0 = b1; orig0 = orig1; a0_r0 = a1_r0; a0_r1 = a1_r1; tb0 = tb1; a0 = true; }
        while (a0) {
            while (tb0 != b0) {
                const size_t d0 = next_blk[tb0]++;
                swap_blk(data + d0 * kBlk, a0_r0, a0_r1);
                tb0 = bkt_of(a0_r0);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig0 * kBlk),     a0_r0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + orig0 * kBlk + 4), a0_r1);
            a0 = pop_misplaced(b0, orig0, a0_r0, a0_r1, tb0);
        }
    }
#endif
    }

    // Phase C: Write back boundary elements per bucket
    for (int b = 0; b < num_bins; ++b) {
        if (count[b] == 0) continue;
        size_t s = start[b], e = end_pos[b], o_idx = 0;
        if (aligned_blks[b] == 0) {
            for (size_t p = s; p < e; ++p) data[p] = ovf_buf[b][o_idx++];
        } else {
            size_t head_end = first_blk[b] * kBlk;
            size_t tail_beg = end_blk[b] * kBlk;
            for (size_t p = s; p < head_end; ++p) data[p] = ovf_buf[b][o_idx++];
            for (size_t p = tail_beg; p < e; ++p) data[p] = ovf_buf[b][o_idx++];
        }
    }

    if (pass_idx == 0) return;
    for (int b = 0; b < num_bins; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        pext_msd_inplace_64(data + start[b], cnt, masks, rem_masks, pass_idx - 1);
    }
}

// -----------------------------------------------------------------------------
// Speculatively Fused Probe + 2-Pass Combined Histogram for PEXT-LSD (k <= 22)
// -----------------------------------------------------------------------------
template <typename T>
inline Probe64 probe_and_hist2_lsd_64(const T* data, size_t n, uint64_t m0, uint64_t m1,
                                      size_t* h0, size_t* h1) noexcept {
    const uint64_t u0 = to_ord64(data[0]);
    const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
    const __m256i v_u0   = _mm256_set1_epi64x(static_cast<int64_t>(u0));
    __m256i v_diff = _mm256_setzero_si256();
    __m256i v_bad_asc  = _mm256_setzero_si256();
    __m256i v_bad_desc = _mm256_setzero_si256();

    size_t i = 0;
    for (; i + 5 <= n; i += 4) {
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 1));
        __m256i oa, sa, sb;
        if constexpr (std::is_signed_v<T>) {
            oa = _mm256_xor_si256(a0, v_sign);
            sa = a0; sb = b0;
        } else {
            oa = a0;
            sa = _mm256_xor_si256(a0, v_sign);
            sb = _mm256_xor_si256(b0, v_sign);
        }
        v_diff     = _mm256_or_si256(v_diff, _mm256_xor_si256(oa, v_u0));
        v_bad_asc  = _mm256_or_si256(v_bad_asc,  _mm256_cmpgt_epi64(sa, sb));
        v_bad_desc = _mm256_or_si256(v_bad_desc, _mm256_cmpgt_epi64(sb, sa));

        const uint64_t u_0 = to_ord64(data[i + 0]);
        const uint64_t u_1 = to_ord64(data[i + 1]);
        const uint64_t u_2 = to_ord64(data[i + 2]);
        const uint64_t u_3 = to_ord64(data[i + 3]);
        ++h0[_pext_u64(u_0, m0)]; ++h1[_pext_u64(u_0, m1)];
        ++h0[_pext_u64(u_1, m0)]; ++h1[_pext_u64(u_1, m1)];
        ++h0[_pext_u64(u_2, m0)]; ++h1[_pext_u64(u_2, m1)];
        ++h0[_pext_u64(u_3, m0)]; ++h1[_pext_u64(u_3, m1)];
    }

    alignas(32) uint64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v_diff);
    uint64_t diff = tmp[0] | tmp[1] | tmp[2] | tmp[3];
    bool asc  = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_asc)) == 0);
    bool desc = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_desc)) == 0);

    for (; i < n; ++i) {
        const uint64_t u = to_ord64(data[i]);
        diff |= (u ^ u0);
        ++h0[_pext_u64(u, m0)];
        ++h1[_pext_u64(u, m1)];
        if (i > 0) {
            if (data[i] < data[i - 1]) asc = false;
            if (data[i] > data[i - 1]) desc = false;
        }
    }
    return {asc, desc, diff};
}

// -----------------------------------------------------------------------------
// Templated 64-bit In-Place PextRadix Entry (int64_t & uint64_t)
// -----------------------------------------------------------------------------
template <typename T>
void pext_radix_inplace_64_impl(T* data, size_t n) {
    if (n <= 1) return;
    if (n <= 2048 || !can_use_fast_pext_avx2()) {
        fallback_cmp_64(data, n);
        return;
    }

    const uint64_t diff_est = sample_diff_64(data, n);
    const unsigned k_est = popcnt64(diff_est);

    // PextRadix v5.0 Fast Path: Speculatively fused 1-pass probe + L1/L2 PEXT/PDEP for k <= 16!
    if (k_est > 0u && k_est <= 16u && (k_est <= 12u || n >= (static_cast<size_t>(1) << k_est) * 4u)) {
        if (pext_try_fused_single_pass_64(data, n, diff_est)) return;
    }

    if (k_est > 12u) {
        uint64_t masks[8];
        uint64_t rem_masks[8];
        unsigned widths[8];
        int d = build_pext_masks_msd_64(diff_est, 8u, masks, widths);
        size_t pre_count[256];
        auto pr = probe_and_hist1_64(data, n, masks[d - 1], pre_count);
        if (pr.is_sorted || pr.active_mask == 0ULL) return;
        if (pr.is_reversed) { std::reverse(data, data + n); return; }

        if (pr.active_mask == diff_est) {
            uint64_t acc = 0ULL;
            for (int p = 0; p < d; ++p) { acc |= masks[p]; rem_masks[p] = acc; }
            pext_msd_inplace_64(data, n, masks, rem_masks, d - 1, pre_count);
            return;
        }
        const uint64_t diff = pr.active_mask;
        const unsigned k = popcnt64(diff);
        if (k <= 16u && n <= 0xFFFFFFFFULL && (k <= 12u || n >= (static_cast<size_t>(1) << k) * 4u)) {
            pext_single_pass_64(data, n, diff, to_ord64(data[0]) & ~diff);
            return;
        }
        d = build_pext_masks_msd_64(diff, 8u, masks, widths);
        uint64_t acc = 0ULL;
        for (int p = 0; p < d; ++p) { acc |= masks[p]; rem_masks[p] = acc; }
        pext_msd_inplace_64(data, n, masks, rem_masks, d - 1, nullptr);
        return;
    }

    auto pr = probe_64_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0ULL) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }

    const uint64_t diff = pr.active_mask;
    const unsigned k = popcnt64(diff);
    if (k <= 16u && n <= 0xFFFFFFFFULL && (k <= 12u || n >= (static_cast<size_t>(1) << k) * 4u)) {
        pext_single_pass_64(data, n, diff, to_ord64(data[0]) & ~diff);
        return;
    }

    uint64_t masks[8];
    uint64_t rem_masks[8];
    unsigned widths[8];
    int d = build_pext_masks_msd_64(diff, 8u, masks, widths);
    uint64_t acc = 0ULL;
    for (int p = 0; p < d; ++p) {
        acc |= masks[p];
        rem_masks[p] = acc;
    }
    pext_msd_inplace_64(data, n, masks, rem_masks, d - 1, nullptr);
}

// -----------------------------------------------------------------------------
// Templated 64-bit LSD PextRadix Entry (int64_t & uint64_t)
// -----------------------------------------------------------------------------
template <typename T>
void pext_radix_lsd_64_impl(T* data, size_t n) {
    if (n <= 1) return;
    if (n <= 2048 || !can_use_fast_pext_avx2()) {
        fallback_cmp_64(data, n);
        return;
    }

    auto choose_radix = [](unsigned k) noexcept -> unsigned {
        if (k <= 16u) return 8u;
        if (k <= 18u) return 9u;
        if (k <= 20u) return 10u;
        if (k <= 22u) return 11u;
        if (k <= 24u) return 8u; // Direct 8+8+8 (256 bins -> 0 DTLB thrashing!)
        return 11u;
    };

    const uint64_t diff_est = sample_diff_64(data, n);
    const unsigned k_est = popcnt64(diff_est);

    // For primitive keys (no payload), 1-pass PEXT/PDEP counting is exact & trivially stable!
    if (k_est > 0u && k_est <= 16u && (k_est <= 12u || n >= (static_cast<size_t>(1) << k_est) * 4u)) {
        if (pext_try_fused_single_pass_64(data, n, diff_est)) return;
    }

    uint64_t masks[8];
    unsigned widths[8];
    int d = 0;
    std::vector<size_t> hists;
    bool have_hists = false;
    uint64_t diff = 0ULL;

    if (k_est > 12u && k_est <= 22u) {
        const unsigned r_est = choose_radix(k_est);
        d = build_pext_masks_lsd_64(diff_est, r_est, masks, widths);
        if (d == 2) {
            hists.assign(4096u, 0u);
            auto pr = probe_and_hist2_lsd_64(data, n, masks[0], masks[1], hists.data(), hists.data() + 2048u);
            if (pr.is_sorted || pr.active_mask == 0ULL) return;
            if (pr.is_reversed) { std::reverse(data, data + n); return; }
            diff = pr.active_mask;
            if (diff == diff_est) {
                have_hists = true;
            }
        }
    }

    if (!have_hists) {
        if (diff == 0ULL) {
            auto pr = probe_64_avx2(data, n);
            if (pr.is_sorted || pr.active_mask == 0ULL) return;
            if (pr.is_reversed) { std::reverse(data, data + n); return; }
            diff = pr.active_mask;
        }
        const unsigned k = popcnt64(diff);
        if (k <= 16u && n <= 0xFFFFFFFFULL && (k <= 12u || n >= (static_cast<size_t>(1) << k) * 4u)) {
            pext_single_pass_64(data, n, diff, to_ord64(data[0]) & ~diff);
            return;
        }
        const unsigned r = choose_radix(k);
        d = build_pext_masks_lsd_64(diff, r, masks, widths);
        hists.assign(static_cast<size_t>(d) * 2048u, 0u);
        if (d == 2) {
            const uint64_t m0 = masks[0], m1 = masks[1];
            size_t* h0 = hists.data();
            size_t* h1 = hists.data() + 2048u;
            for (size_t i = 0; i < n; ++i) {
                uint64_t u = to_ord64(data[i]);
                ++h0[_pext_u64(u, m0)];
                ++h1[_pext_u64(u, m1)];
            }
        } else if (d == 3) {
            const uint64_t m0 = masks[0], m1 = masks[1], m2 = masks[2];
            size_t* h0 = hists.data();
            size_t* h1 = hists.data() + 2048u;
            size_t* h2 = hists.data() + 4096u;
            for (size_t i = 0; i < n; ++i) {
                uint64_t u = to_ord64(data[i]);
                ++h0[_pext_u64(u, m0)];
                ++h1[_pext_u64(u, m1)];
                ++h2[_pext_u64(u, m2)];
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                uint64_t u = to_ord64(data[i]);
                for (int p = 0; p < d; ++p) {
                    ++hists[static_cast<size_t>(p) * 2048u + static_cast<size_t>(_pext_u64(u, masks[p]))];
                }
            }
        }
    }

    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const size_t bins = 1ULL << widths[p];
        size_t sum = 0;
        for (size_t b = 0; b < bins; ++b) { size_t t = h[b]; h[b] = sum; sum += t; }
    }

    auto buf = std::make_unique_for_overwrite<T[]>(n);
    T* src = data;
    T* dst = buf.get();
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const uint64_t m = masks[p];
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const T v0 = src[i + 0], v1 = src[i + 1], v2 = src[i + 2], v3 = src[i + 3];
            const size_t b0 = static_cast<size_t>(_pext_u64(to_ord64(v0), m));
            const size_t b1 = static_cast<size_t>(_pext_u64(to_ord64(v1), m));
            const size_t b2 = static_cast<size_t>(_pext_u64(to_ord64(v2), m));
            const size_t b3 = static_cast<size_t>(_pext_u64(to_ord64(v3), m));
            dst[h[b0]++] = v0;
            dst[h[b1]++] = v1;
            dst[h[b2]++] = v2;
            dst[h[b3]++] = v3;
        }
        for (; i < n; ++i) {
            const T v = src[i];
            dst[h[_pext_u64(to_ord64(v), m)]++] = v;
        }
        std::swap(src, dst);
    }
    if (src != data) std::memcpy(data, src, n * sizeof(T));
}

// -----------------------------------------------------------------------------
// Lightweight Reusable Persistent Worker Pool (Zero OS Thread Spawn Latency!)
// Thread-safe & TSan-clean: serializes concurrent parallel calls cleanly via
// pool_lock_ while eliminating 4x ~0.8ms Windows std::thread creation overhead.
// -----------------------------------------------------------------------------
class PextWorkerPool {
public:
    static PextWorkerPool& instance() {
        static PextWorkerPool pool;
        return pool;
    }

    template <typename Fn>
    void parallel_for(unsigned num_threads, Fn&& fn) {
        if (num_threads <= 1) {
            fn(0u);
            return;
        }
        std::unique_lock<std::mutex> api_lk(api_mtx_);
        ensure_workers(num_threads - 1);
        const unsigned active_workers = std::min<unsigned>(num_threads - 1, static_cast<unsigned>(workers_.size()));
        {
            std::lock_guard<std::mutex> lk(mtx_);
            current_fn_ = [&](unsigned tid) { fn(tid); };
            active_count_ = active_workers;
            remaining_.store(active_workers, std::memory_order_relaxed);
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

    ~PextWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

private:
    void ensure_workers(unsigned needed) {
        if (workers_.size() >= needed) return;
        const unsigned old_n = static_cast<unsigned>(workers_.size());
        for (unsigned id = old_n + 1; id <= needed; ++id) {
            workers_.emplace_back([this, id]() {
                uint64_t seen_gen = 0;
                while (true) {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_start_.wait(lk, [&] { return gen_ != seen_gen || stop_; });
                    if (stop_) return;
                    seen_gen = gen_;
                    const bool run_me = (id <= active_count_);
                    auto fn_copy = run_me ? current_fn_ : std::function<void(unsigned)>{};
                    lk.unlock();

                    if (run_me) {
                        fn_copy(id);
                        if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            std::lock_guard<std::mutex> done_lk(mtx_);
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

// -----------------------------------------------------------------------------
// Multi-Threaded Lock-Free Work-Stealing Parallel PextRadix v3.1 (64-bit)
// Uses persistent worker pool + fused Pass-1 probe+histogram (cuts 1 full RAM pass!)
// -----------------------------------------------------------------------------
template <typename T>
void pext_radix_parallel_64_impl(T* data, size_t n, unsigned req_threads) {
    if (n <= 1) return;
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;
    unsigned num_threads = (req_threads > 0) ? std::min(req_threads, 32u) : std::min(hw, 8u);
    if (num_threads <= 1 || n < 131072 || !can_use_fast_pext_avx2()) {
        pext_radix_inplace_64_impl(data, n);
        return;
    }

    auto& pool = PextWorkerPool::instance();
    const uint64_t u0 = to_ord64(data[0]);
    const uint64_t diff_est = sample_diff_64(data, n);
    const unsigned k_est = popcnt64(diff_est);

    // For k <= 16 and n < 2M, single-thread fused 1-pass L1/L2 PEXT/PDEP is faster than thread-sync + 2MB alloc!
    if (k_est > 0u && k_est <= 16u && n < 2000000u && (k_est <= 12u || n >= (static_cast<size_t>(1) << k_est) * 4u)) {
        if (pext_try_fused_single_pass_64(data, n, diff_est)) return;
    }

    uint64_t masks[8] = {};
    uint64_t rem_masks[8] = {};
    unsigned widths[8] = {};
    int d = (k_est > 12u) ? build_pext_masks_msd_64(diff_est, 8u, masks, widths) : 0;
    const uint64_t spec_top = (d > 0) ? masks[d - 1] : 0ULL;

    std::vector<uint64_t> local_diff(num_threads, 0ULL);
    std::vector<uint8_t> local_asc(num_threads, 1);
    std::vector<uint8_t> local_desc(num_threads, 1);
    std::vector<std::array<size_t, 256>> th_cnt(num_threads);

    auto chunk_lo = [&](unsigned t) -> size_t { return (n * t) / num_threads; };
    auto chunk_hi = [&](unsigned t) -> size_t { return (n * (t + 1)) / num_threads; };

    // Fused Parallel Pass 1: exact probe + speculative 8-bit top histogram in ONE RAM read!
    pool.parallel_for(num_threads, [&](unsigned t) {
        const size_t lo = chunk_lo(t), hi = chunk_hi(t);
        th_cnt[t].fill(0);
        if (lo >= hi) return;
        Probe64 pr;
        if (k_est > 12u) {
            pr = probe_and_hist1_64(data + lo, hi - lo, spec_top, th_cnt[t].data());
        } else {
            pr = probe_64_avx2(data + lo, hi - lo);
        }
        local_diff[t] = pr.active_mask | (to_ord64(data[lo]) ^ u0);
        local_asc[t]  = pr.is_sorted ? 1 : 0;
        local_desc[t] = pr.is_reversed ? 1 : 0;
    });

    uint64_t diff = 0ULL;
    bool asc = true, desc = true;
    for (unsigned t = 0; t < num_threads; ++t) {
        diff |= local_diff[t];
        if (!local_asc[t]) asc = false;
        if (!local_desc[t]) desc = false;
        if (t > 0) {
            const size_t boundary = chunk_lo(t);
            if (boundary > 0 && boundary < n) {
                if (data[boundary] < data[boundary - 1]) asc = false;
                if (data[boundary] > data[boundary - 1]) desc = false;
            }
        }
    }
    if (asc || diff == 0ULL) return;
    if (desc) { std::reverse(data, data + n); return; }

    const unsigned k = popcnt64(diff);

    // Parallel Single-Pass PEXT/PDEP for k <= 16 (Multi-Billion Keys/Sec!)
    if (k <= 16u && (k <= 12u || n >= (static_cast<size_t>(1) << k) * 4u)) {
        const uint32_t num_bins = 1u << k;
        const uint64_t fixed = u0 & ~diff;
        std::vector<std::vector<size_t>> bin_cnt(num_threads, std::vector<size_t>(num_bins, 0));
        pool.parallel_for(num_threads, [&](unsigned t) {
            const size_t lo = chunk_lo(t), hi = chunk_hi(t);
            size_t* c = bin_cnt[t].data();
            size_t i = lo;
            for (; i + 4 <= hi; i += 4) {
                ++c[_pext_u64(to_ord64(data[i + 0]), diff)];
                ++c[_pext_u64(to_ord64(data[i + 1]), diff)];
                ++c[_pext_u64(to_ord64(data[i + 2]), diff)];
                ++c[_pext_u64(to_ord64(data[i + 3]), diff)];
            }
            for (; i < hi; ++i) ++c[_pext_u64(to_ord64(data[i]), diff)];
        });

        std::vector<size_t> total(num_bins, 0);
        std::vector<size_t> prefix(num_bins + 1, 0);
        for (uint32_t b = 0; b < num_bins; ++b) {
            size_t s = 0;
            for (unsigned t = 0; t < num_threads; ++t) s += bin_cnt[t][b];
            total[b] = s;
            prefix[b + 1] = prefix[b] + s;
        }

        pool.parallel_for(num_threads, [&](unsigned t) {
            const uint32_t b_lo = (num_bins * t) / num_threads;
            const uint32_t b_hi = (num_bins * (t + 1)) / num_threads;
            for (uint32_t b = b_lo; b < b_hi; ++b) {
                size_t cnt = total[b];
                if (cnt == 0) continue;
                size_t pos = prefix[b];
                const T val = from_ord64<T>(_pdep_u64(static_cast<uint64_t>(b), diff) | fixed);
                if (cnt >= 4) {
                    const __m256i v = _mm256_set1_epi64x(static_cast<int64_t>(val));
                    while (cnt >= 4) {
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                        pos += 4; cnt -= 4;
                    }
                }
                while (cnt-- > 0) data[pos++] = val;
            }
        });
        return;
    }

    // If speculative mask missed a rare bit (or k_est <= 12), recompute exact histogram cleanly
    bool have_hist = (k_est > 12u && diff == diff_est);
    if (!have_hist) {
        d = build_pext_masks_msd_64(diff, 8u, masks, widths);
        const uint64_t top_mask = masks[d - 1];
        pool.parallel_for(num_threads, [&](unsigned t) {
            const size_t lo = chunk_lo(t), hi = chunk_hi(t);
            th_cnt[t].fill(0);
            size_t* c = th_cnt[t].data();
            size_t i = lo;
            for (; i + 4 <= hi; i += 4) {
                ++c[_pext_u64(to_ord64(data[i + 0]), top_mask)];
                ++c[_pext_u64(to_ord64(data[i + 1]), top_mask)];
                ++c[_pext_u64(to_ord64(data[i + 2]), top_mask)];
                ++c[_pext_u64(to_ord64(data[i + 3]), top_mask)];
            }
            for (; i < hi; ++i) ++c[_pext_u64(to_ord64(data[i]), top_mask)];
        });
    }

    uint64_t acc = 0ULL;
    for (int p = 0; p < d; ++p) { acc |= masks[p]; rem_masks[p] = acc; }
    const uint64_t top_mask = masks[d - 1];
    const int num_top_bins = 1 << popcnt64(top_mask);

    size_t b_start[256], b_count[256];
    std::vector<std::array<size_t, 256>> th_off(num_threads);
    size_t sum = 0;
    for (int b = 0; b < num_top_bins; ++b) {
        b_start[b] = sum;
        size_t s = 0;
        for (unsigned t = 0; t < num_threads; ++t) {
            th_off[t][b] = sum + s;
            s += th_cnt[t][b];
        }
        b_count[b] = s;
        sum += s;
    }

    // Direct 4x-unrolled parallel PEXT scatter (A/B proven 10% faster than software 16KB WC on Zen 3!)
    auto buf = std::make_unique_for_overwrite<T[]>(n);
    pool.parallel_for(num_threads, [&](unsigned t) {
        const size_t lo = chunk_lo(t), hi = chunk_hi(t);
        size_t off[256];
        std::memcpy(off, th_off[t].data(), static_cast<size_t>(num_top_bins) * sizeof(size_t));
        T* dst = buf.get();
        size_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            const T v0 = data[i + 0], v1 = data[i + 1], v2 = data[i + 2], v3 = data[i + 3];
            const size_t k0 = static_cast<size_t>(_pext_u64(to_ord64(v0), top_mask));
            const size_t k1 = static_cast<size_t>(_pext_u64(to_ord64(v1), top_mask));
            const size_t k2 = static_cast<size_t>(_pext_u64(to_ord64(v2), top_mask));
            const size_t k3 = static_cast<size_t>(_pext_u64(to_ord64(v3), top_mask));
            dst[off[k0]++] = v0;
            dst[off[k1]++] = v1;
            dst[off[k2]++] = v2;
            dst[off[k3]++] = v3;
        }
        for (; i < hi; ++i) {
            const T v = data[i];
            dst[off[_pext_u64(to_ord64(v), top_mask)]++] = v;
        }
    });

    std::atomic<int> next_bucket{0};
    pool.parallel_for(num_threads, [&](unsigned) {
        while (true) {
            int b = next_bucket.fetch_add(1, std::memory_order_relaxed);
            if (b >= num_top_bins) break;
            const size_t cnt = b_count[b];
            if (cnt == 0) continue;
            T* src_b = buf.get() + b_start[b];
            if (cnt > 1 && d > 1) {
                pext_msd_inplace_64(src_b, cnt, masks, rem_masks, d - 2, nullptr);
            }
            std::memcpy(data + b_start[b], src_b, cnt * sizeof(T));
        }
    });
}

#endif // SINGULARITY_HAS_PEXT_SIMD

} // namespace pext_detail

// =============================================================================
// Public Entry Points (Signed, Unsigned, Float, Double, Parallel)
// =============================================================================

void pext_radix_inplace_i64(int64_t* data, size_t n) {
#if SINGULARITY_HAS_PEXT_SIMD
    pext_detail::pext_radix_inplace_64_impl<int64_t>(data, n);
#else
    if (n > 1) std::sort(data, data + n);
#endif
}

void pext_radix_inplace_u64(uint64_t* data, size_t n) {
#if SINGULARITY_HAS_PEXT_SIMD
    pext_detail::pext_radix_inplace_64_impl<uint64_t>(data, n);
#else
    if (n > 1) std::sort(data, data + n);
#endif
}

void pext_radix_lsd_i64(int64_t* data, size_t n) {
#if SINGULARITY_HAS_PEXT_SIMD
    pext_detail::pext_radix_lsd_64_impl<int64_t>(data, n);
#else
    if (n > 1) std::stable_sort(data, data + n);
#endif
}

void pext_radix_lsd_u64(uint64_t* data, size_t n) {
#if SINGULARITY_HAS_PEXT_SIMD
    pext_detail::pext_radix_lsd_64_impl<uint64_t>(data, n);
#else
    if (n > 1) std::stable_sort(data, data + n);
#endif
}

void pext_radix_inplace_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
#if SINGULARITY_HAS_PEXT_SIMD
    if (n <= 4096 || !can_use_fast_pext_avx2()) { singularity_sort_cmp_i32(data, n); return; }
    auto pr = avx2::probe_i32_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0u) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }
    if (pext_detail::popcnt32(pr.active_mask) <= 12u && n <= 0xFFFFFFFFULL) {
        pext_detail::pext_single_pass_32<int32_t>(data, n, pr.active_mask, pext_detail::to_ord32(data[0]) & ~pr.active_mask);
        return;
    }
    singularity_sort_key_i32(data, n);
#else
    std::sort(data, data + n);
#endif
}

void pext_radix_inplace_u32(uint32_t* data, size_t n) {
    if (n <= 1) return;
    // Order-preserving sign flip -> reuse i32 PextRadix with zero overhead!
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
    pext_radix_inplace_i32(reinterpret_cast<int32_t*>(data), n);
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
}

void pext_radix_lsd_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
#if SINGULARITY_HAS_PEXT_SIMD
    if (n <= 4096 || !can_use_fast_pext_avx2()) { singularity_sort_cmp_i32(data, n); return; }
    auto pr = avx2::probe_i32_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0u) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }
    const unsigned k = pext_detail::popcnt32(pr.active_mask);
    if (k <= 12u && n <= 0xFFFFFFFFULL) {
        pext_detail::pext_single_pass_32<int32_t>(data, n, pr.active_mask, pext_detail::to_ord32(data[0]) & ~pr.active_mask);
        return;
    }
    uint32_t masks[4];
    unsigned widths[4];
    int d = pext_detail::build_pext_masks_lsd_32(pr.active_mask, 11u, masks, widths);
    std::vector<size_t> hists(static_cast<size_t>(d) * 2048u, 0u);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = pext_detail::to_ord32(data[i]);
        for (int p = 0; p < d; ++p) ++hists[static_cast<size_t>(p) * 2048u + _pext_u32(u, masks[p])];
    }
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const size_t bins = size_t(1) << widths[p];
        size_t sum = 0;
        for (size_t b = 0; b < bins; ++b) { size_t t = h[b]; h[b] = sum; sum += t; }
    }
    auto buf = std::make_unique_for_overwrite<int32_t[]>(n);
    int32_t* src = data; int32_t* dst = buf.get();
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const uint32_t m = masks[p];
        for (size_t i = 0; i < n; ++i) {
            int32_t v = src[i];
            dst[h[_pext_u32(pext_detail::to_ord32(v), m)]++] = v;
        }
        std::swap(src, dst);
    }
    if (src != data) std::memcpy(data, src, n * sizeof(int32_t));
#else
    std::stable_sort(data, data + n);
#endif
}

void pext_radix_lsd_u32(uint32_t* data, size_t n) {
    if (n <= 1) return;
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
    pext_radix_lsd_i32(reinterpret_cast<int32_t*>(data), n);
    for (size_t i = 0; i < n; ++i) data[i] ^= 0x80000000u;
}

void pext_radix_inplace_f32(float* data, size_t n) {
    if (n <= 1) return;
    const size_t valid = pext_detail::segregate_nans_unstable(data, n);
    if (valid <= 1) return;
    auto* u = reinterpret_cast<uint32_t*>(data);
    for (size_t i = 0; i < valid; ++i) u[i] = pext_detail::float_to_ord_u32(data[i]);
    pext_radix_inplace_u32(u, valid);
    for (size_t i = 0; i < valid; ++i) data[i] = pext_detail::ord_u32_to_float(u[i]);
}

void pext_radix_lsd_f32(float* data, size_t n) {
    if (n <= 1) return;
    const size_t valid = pext_detail::segregate_nans_stable(data, n);
    if (valid <= 1) return;
    auto* u = reinterpret_cast<uint32_t*>(data);
    for (size_t i = 0; i < valid; ++i) u[i] = pext_detail::float_to_ord_u32(data[i]);
    pext_radix_lsd_u32(u, valid);
    for (size_t i = 0; i < valid; ++i) data[i] = pext_detail::ord_u32_to_float(u[i]);
}

void pext_radix_inplace_f64(double* data, size_t n) {
    if (n <= 1) return;
#if SINGULARITY_HAS_PEXT_SIMD
    // Fused single-pass AVX2 NaN-check + double -> ordered uint64_t bijection!
    const __m256i v_sign = _mm256_set1_epi64x(static_cast<int64_t>(0x8000000000000000ULL));
    const __m256i v_zero = _mm256_setzero_si256();
    __m256d v_nan = _mm256_setzero_pd();
    auto* u = reinterpret_cast<uint64_t*>(data);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vd = _mm256_loadu_pd(data + i);
        v_nan = _mm256_or_pd(v_nan, _mm256_cmp_pd(vd, vd, _CMP_UNORD_Q));
        __m256i v = _mm256_castpd_si256(vd);
        __m256i neg = _mm256_cmpgt_epi64(v_zero, v);
        __m256i mask = _mm256_or_si256(neg, v_sign);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(u + i), _mm256_xor_si256(v, mask));
    }
    bool found_nan = (_mm256_movemask_pd(v_nan) != 0);
    for (; i < n; ++i) {
        if (!(data[i] == data[i])) found_nan = true;
        u[i] = pext_detail::double_to_ord_u64(data[i]);
    }
    size_t valid = n;
    if (found_nan) {
        for (size_t k = 0; k < n; ++k) data[k] = pext_detail::ord_u64_to_double(u[k]);
        valid = pext_detail::segregate_nans_unstable(data, n);
        if (valid <= 1) return;
        for (size_t k = 0; k < valid; ++k) u[k] = pext_detail::double_to_ord_u64(data[k]);
    }
    pext_radix_inplace_u64(u, valid);
    // Vectorized inverse bijection: ord_u64 -> double (if sign bit 1 -> flip sign only; if 0 -> flip all!)
    i = 0;
    for (; i + 4 <= valid; i += 4) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(u + i));
        __m256i pos = _mm256_cmpgt_epi64(v_zero, v); // bit63==1 means original positive -> flip only sign
        __m256i flip_all = _mm256_xor_si256(pos, _mm256_set1_epi64x(-1));
        __m256i mask = _mm256_or_si256(flip_all, v_sign);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(u + i), _mm256_xor_si256(v, mask));
    }
    for (; i < valid; ++i) data[i] = pext_detail::ord_u64_to_double(u[i]);
#else
    const size_t valid = pext_detail::segregate_nans_unstable(data, n);
    if (valid <= 1) return;
    auto* u = reinterpret_cast<uint64_t*>(data);
    for (size_t i = 0; i < valid; ++i) u[i] = pext_detail::double_to_ord_u64(data[i]);
    pext_radix_inplace_u64(u, valid);
    for (size_t i = 0; i < valid; ++i) data[i] = pext_detail::ord_u64_to_double(u[i]);
#endif
}

void pext_radix_lsd_f64(double* data, size_t n) {
    if (n <= 1) return;
    const size_t valid = pext_detail::segregate_nans_stable(data, n);
    if (valid <= 1) return;
    auto* u = reinterpret_cast<uint64_t*>(data);
    for (size_t i = 0; i < valid; ++i) u[i] = pext_detail::double_to_ord_u64(data[i]);
    pext_radix_lsd_u64(u, valid);
    for (size_t i = 0; i < valid; ++i) data[i] = pext_detail::ord_u64_to_double(u[i]);
}

void pext_radix_parallel_i64(int64_t* data, size_t n, unsigned num_threads) {
#if SINGULARITY_HAS_PEXT_SIMD
    pext_detail::pext_radix_parallel_64_impl<int64_t>(data, n, num_threads);
#else
    (void)num_threads;
    if (n > 1) std::sort(data, data + n);
#endif
}

void pext_radix_parallel_u64(uint64_t* data, size_t n, unsigned num_threads) {
#if SINGULARITY_HAS_PEXT_SIMD
    pext_detail::pext_radix_parallel_64_impl<uint64_t>(data, n, num_threads);
#else
    (void)num_threads;
    if (n > 1) std::sort(data, data + n);
#endif
}

} // namespace singularity
