// =============================================================================
// Candidate 03: EntroSort
// Bit-Entropy-Compressing In-Place L1-Buffered Adaptive Radix-VxHybrid
// Model: Key-Aware (Word-RAM) | Space: O(1) fixed buffers (NO O(N) copy!) | Unstable
// Key Innovations:
//   1. Single-pass AVX2 structural + exact bit-entropy probe (diff = OR(u_i ^ u_0))
//   2. Hardware BMI2 PEXT/PDEP order-preserving sparse bit-plane compression
//      (sorts ANY <=11 active-bit domain in 1 read + 1 AVX2 fill pass, O(1) space!)
//   3. Zero-skipping active-window in-place MSD American Flag Radix + VxQuickSort leaves
// =============================================================================

#include "candidate_03.hpp"
#include "candidate_01.hpp"
#include "avx2_kernels.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <algorithm>
#include <cstring>

namespace singularity {
namespace c03_detail {

constexpr size_t kVxLeafThreshold = 1024;
constexpr unsigned kPextMaxBits   = 11; // 2^11 = 2048 counters (8 KB in L1d!)

#ifdef _MSC_VER
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__popcnt(x)); }
inline unsigned clz32(uint32_t x) noexcept { unsigned long idx = 0; _BitScanReverse(&idx, x); return 31u - static_cast<unsigned>(idx); }
inline unsigned ctz32(uint32_t x) noexcept { unsigned long idx = 0; _BitScanForward(&idx, x); return static_cast<unsigned>(idx); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__popcnt64(x)); }
inline unsigned clz64(uint64_t x) noexcept { unsigned long idx = 0; _BitScanReverse64(&idx, x); return 63u - static_cast<unsigned>(idx); }
inline unsigned ctz64(uint64_t x) noexcept { unsigned long idx = 0; _BitScanForward64(&idx, x); return static_cast<unsigned>(idx); }
#else
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_popcount(x)); }
inline unsigned clz32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_clz(x)); }
inline unsigned ctz32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_ctz(x)); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_popcountll(x)); }
inline unsigned clz64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_clzll(x)); }
inline unsigned ctz64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_ctzll(x)); }
#endif

// -----------------------------------------------------------------------------
// BMI2 PEXT/PDEP In-Place Bit-Entropy Compression Sort (<= 11 active bits)
// Theorem: If diff = OR_i (u_i ^ u_0) and fixed = u_0 & ~diff, then
//   u_a < u_b  <=>  _pext_u32(u_a, diff) < _pext_u32(u_b, diff)
//   and u = _pdep_u32(k, diff) | fixed recovers u EXACTLY!
// Space: 8 KB stack array (O(1)). Passes: 1 read + 1 sequential AVX2 fill!
// -----------------------------------------------------------------------------
inline void pext_pdep_compress_sort_i32(int32_t* data, size_t n,
                                        uint32_t diff, uint32_t fixed_bits) noexcept {
    const unsigned bits = popcnt32(diff);
    const uint32_t num_bins = 1u << bits;
    uint32_t counts[1u << kPextMaxBits] = {};

    for (size_t i = 0; i < n; ++i) {
        uint32_t u = avx2::to_ordered_u32(data[i]);
        ++counts[_pext_u32(u, diff)];
    }

    size_t pos = 0;
    for (uint32_t k = 0; k < num_bins; ++k) {
        uint32_t c = counts[k];
        if (c == 0) continue;
        const int32_t val = avx2::from_ordered_u32(_pdep_u32(k, diff) | fixed_bits);
        if (c >= 8) {
            const __m256i v = _mm256_set1_epi32(val);
            while (c >= 8) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                pos += 8;
                c -= 8;
            }
        }
        while (c-- > 0) {
            data[pos++] = val;
        }
    }
}

inline void pext_pdep_compress_sort_i64(int64_t* data, size_t n,
                                        uint64_t diff, uint64_t fixed_bits) noexcept {
    const unsigned bits = popcnt64(diff);
    const uint32_t num_bins = 1u << bits;
    uint32_t counts[1u << kPextMaxBits] = {};

    for (size_t i = 0; i < n; ++i) {
        uint64_t u = avx2::to_ordered_u64(data[i]);
        ++counts[static_cast<uint32_t>(_pext_u64(u, diff))];
    }

    size_t pos = 0;
    for (uint32_t k = 0; k < num_bins; ++k) {
        uint32_t c = counts[k];
        if (c == 0) continue;
        const int64_t val = avx2::from_ordered_u64(_pdep_u64(static_cast<uint64_t>(k), diff) | fixed_bits);
        if (c >= 4) {
            const __m256i v = _mm256_set1_epi64x(val);
            while (c >= 4) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                pos += 4;
                c -= 4;
            }
        }
        while (c-- > 0) {
            data[pos++] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// In-Place Zero-Skipping MSD Radix + VxQuickSort Hybrid (int32_t)
// Extracts exact 8-bit window aligned to top active bit `msb` (so narrow spans
// finish in 1 or 2 passes instead of 4!).
// -----------------------------------------------------------------------------
void msd_entrosort_i32(int32_t* data, size_t n, int shift, int min_shift) {
    if (n <= kVxLeafThreshold) {
        vx_quicksort_i32(data, n);
        return;
    }

    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) {
        ++count[(avx2::to_ordered_u32(data[i]) >> shift) & 0xFFu];
    }

    size_t start[256], end_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    size_t max_bucket = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum;
        sum += count[b];
        end_pos[b] = sum;
        if (count[b] > 0) {
            ++non_empty;
            if (count[b] > max_bucket) max_bucket = count[b];
        }
    }

    // Zero-entropy byte skip!
    if (non_empty <= 1) {
        if (shift > min_shift) {
            int next_shift = std::max(min_shift, shift - 8);
            msd_entrosort_i32(data, n, next_shift, min_shift);
        }
        return;
    }

    // In-place American-Flag cycle-leader permutation with prefetching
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

    if (shift <= min_shift) return;
    const int next_shift = std::max(min_shift, shift - 8);

    // Recurse on each non-trivial bucket; if a bucket is small or heavily skewed,
    // check entropy or hand off directly to VxQuickSort!
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        if (cnt <= kVxLeafThreshold) {
            vx_quicksort_i32(data + start[b], cnt);
        } else {
            msd_entrosort_i32(data + start[b], cnt, next_shift, min_shift);
        }
    }
}

void msd_entrosort_i64(int64_t* data, size_t n, int shift, int min_shift) {
    if (n <= kVxLeafThreshold) {
        vx_quicksort_i64(data, n);
        return;
    }

    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) {
        ++count[(avx2::to_ordered_u64(data[i]) >> shift) & 0xFFu];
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
        if (shift > min_shift) {
            msd_entrosort_i64(data, n, std::max(min_shift, shift - 8), min_shift);
        }
        return;
    }

    size_t next_pos[256];
    std::memcpy(next_pos, start, sizeof(start));

    for (int b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            int64_t val = data[next_pos[b]];
            int target = static_cast<int>((avx2::to_ordered_u64(val) >> shift) & 0xFFu);
            if (target == b) {
                ++next_pos[b];
            } else {
                do {
                    int64_t displaced = data[next_pos[target]];
                    data[next_pos[target]++] = val;
                    val = displaced;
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
        if (cnt <= kVxLeafThreshold) {
            vx_quicksort_i64(data + start[b], cnt);
        } else {
            msd_entrosort_i64(data + start[b], cnt, next_shift, min_shift);
        }
    }
}

} // namespace c03_detail

void entrosort_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= c03_detail::kVxLeafThreshold) {
        vx_quicksort_i32(data, n);
        return;
    }

    // Step 1: Single-pass AVX2 structural & exact bit-entropy probe
    const auto pr = avx2::probe_i32_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0u) return;
    if (pr.is_reversed) {
        std::reverse(data, data + n);
        return;
    }

    // Step 2: Hardware BMI2 PEXT/PDEP single-pass bit-plane compression for <=11 active bits
    const uint32_t diff = pr.active_mask;
    if (c03_detail::popcnt32(diff) <= c03_detail::kPextMaxBits) {
        const uint32_t fixed_bits = avx2::to_ordered_u32(data[0]) & ~diff;
        c03_detail::pext_pdep_compress_sort_i32(data, n, diff, fixed_bits);
        return;
    }

    // Step 3: Active-window zero-skipping in-place MSD Radix + VxQuickSort hybrid
    const int msb = 31 - static_cast<int>(c03_detail::clz32(diff));
    const int lsb = static_cast<int>(c03_detail::ctz32(diff));
    const int top_shift = std::max(lsb, msb - 7);
    c03_detail::msd_entrosort_i32(data, n, top_shift, lsb);
}

void entrosort_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= c03_detail::kVxLeafThreshold) {
        vx_quicksort_i64(data, n);
        return;
    }

    bool asc = true, desc = true;
    const uint64_t u0 = avx2::to_ordered_u64(data[0]);
    uint64_t diff = 0;
    for (size_t i = 1; i < n; ++i) {
        if (data[i] < data[i - 1]) asc = false;
        if (data[i] > data[i - 1]) desc = false;
        diff |= (avx2::to_ordered_u64(data[i]) ^ u0);
    }
    if (asc || diff == 0ULL) return;
    if (desc) {
        std::reverse(data, data + n);
        return;
    }

    if (c03_detail::popcnt64(diff) <= c03_detail::kPextMaxBits) {
        c03_detail::pext_pdep_compress_sort_i64(data, n, diff, u0 & ~diff);
        return;
    }

    const int msb = 63 - static_cast<int>(c03_detail::clz64(diff));
    const int lsb = static_cast<int>(c03_detail::ctz64(diff));
    const int top_shift = std::max(lsb, msb - 7);
    c03_detail::msd_entrosort_i64(data, n, top_shift, lsb);
}

void entrosort_f32(float* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    int32_t* as_i32 = reinterpret_cast<int32_t*>(data);
    for (size_t i = 0; i < valid_n; ++i) {
        as_i32[i] = avx2::from_ordered_u32(avx2::float_to_ordered_u32(data[i]));
    }
    entrosort_i32(as_i32, valid_n);
    for (size_t i = 0; i < valid_n; ++i) {
        data[i] = avx2::ordered_u32_to_float(avx2::to_ordered_u32(as_i32[i]));
    }
}

void entrosort_f64(double* data, size_t n) {
    if (n <= 1) return;
    const size_t valid_n = avx2::segregate_nans(data, n);
    if (valid_n <= 1) return;
    int64_t* as_i64 = reinterpret_cast<int64_t*>(data);
    for (size_t i = 0; i < valid_n; ++i) {
        as_i64[i] = avx2::from_ordered_u64(avx2::double_to_ordered_u64(data[i]));
    }
    entrosort_i64(as_i64, valid_n);
    for (size_t i = 0; i < valid_n; ++i) {
        data[i] = avx2::ordered_u64_to_double(avx2::to_ordered_u64(as_i64[i]));
    }
}

} // namespace singularity
