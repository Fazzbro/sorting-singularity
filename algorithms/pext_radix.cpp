// =============================================================================
// PextRadix — Generalized Multi-Pass BMI2 PEXT/PDEP Active-Bit-Compressed Sort
// =============================================================================

#include "pext_radix.hpp"
#include "avx2_kernels.hpp"
#include "final_algorithm.hpp"
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <algorithm>
#include <cstring>
#include <vector>

namespace singularity {
namespace pext_detail {

#ifdef _MSC_VER
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__popcnt(x)); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__popcnt64(x)); }
#else
inline unsigned popcnt32(uint32_t x) noexcept { return static_cast<unsigned>(__builtin_popcount(x)); }
inline unsigned popcnt64(uint64_t x) noexcept { return static_cast<unsigned>(__builtin_popcountll(x)); }
#endif

struct Probe64 {
    bool is_sorted;
    bool is_reversed;
    uint64_t active_mask;
};

// -----------------------------------------------------------------------------
// AVX2 Vectorized 64-bit Active-Bit-Mask + Monotonicity Probe
// Streams at full DRAM bandwidth (~25 GB/s -> ~0.3 ms per 1M int64_t)
// -----------------------------------------------------------------------------
inline Probe64 probe_i64_avx2(const int64_t* data, size_t n) noexcept {
    if (n <= 1) return {true, true, 0ULL};

    const uint64_t u0 = avx2::to_ordered_u64(data[0]);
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

        __m256i oa0 = _mm256_xor_si256(a0, v_sign);
        __m256i oa1 = _mm256_xor_si256(a1, v_sign);
        v_diff0 = _mm256_or_si256(v_diff0, _mm256_xor_si256(oa0, v_u0));
        v_diff1 = _mm256_or_si256(v_diff1, _mm256_xor_si256(oa1, v_u0));

        // Signed 64-bit comparisons: a > b breaks ascending; b > a breaks descending
        v_bad_asc  = _mm256_or_si256(v_bad_asc,  _mm256_or_si256(_mm256_cmpgt_epi64(a0, b0), _mm256_cmpgt_epi64(a1, b1)));
        v_bad_desc = _mm256_or_si256(v_bad_desc, _mm256_or_si256(_mm256_cmpgt_epi64(b0, a0), _mm256_cmpgt_epi64(b1, a1)));
    }

    __m256i v_diff = _mm256_or_si256(v_diff0, v_diff1);
    alignas(32) uint64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v_diff);
    uint64_t diff = tmp[0] | tmp[1] | tmp[2] | tmp[3];

    bool asc  = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_asc)) == 0);
    bool desc = (_mm256_movemask_pd(_mm256_castsi256_pd(v_bad_desc)) == 0);

    for (; i < n; ++i) {
        diff |= (avx2::to_ordered_u64(data[i]) ^ u0);
        if (i > 0) {
            if (data[i] < data[i - 1]) asc = false;
            if (data[i] > data[i - 1]) desc = false;
        }
    }
    return {asc, desc, diff};
}

// -----------------------------------------------------------------------------
// Single-Pass O(1)-Space PEXT/PDEP Sort (k <= 12 active bits -> 16 KB stack!)
// -----------------------------------------------------------------------------
inline void pext_single_pass_i64(int64_t* data, size_t n, uint64_t diff, uint64_t fixed_bits) noexcept {
    const unsigned k = popcnt64(diff);
    const uint32_t num_bins = 1u << k;
    uint32_t c0[4096];
    std::memset(c0, 0, static_cast<size_t>(num_bins) * sizeof(uint32_t));

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 0]), diff))];
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 1]), diff))];
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 2]), diff))];
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 3]), diff))];
    }
    for (; i < n; ++i) {
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i]), diff))];
    }

    size_t pos = 0;
    for (uint32_t b = 0; b < num_bins; ++b) {
        uint32_t cnt = c0[b];
        if (cnt == 0) continue;
        const int64_t val = avx2::from_ordered_u64(_pdep_u64(static_cast<uint64_t>(b), diff) | fixed_bits);
        if (cnt >= 4) {
            const __m256i v = _mm256_set1_epi64x(val);
            while (cnt >= 4) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                pos += 4; cnt -= 4;
            }
        }
        while (cnt-- > 0) data[pos++] = val;
    }
}

inline void pext_single_pass_i32(int32_t* data, size_t n, uint32_t diff, uint32_t fixed_bits) noexcept {
    const unsigned k = popcnt32(diff);
    const uint32_t num_bins = 1u << k;
    uint32_t c0[4096];
    std::memset(c0, 0, static_cast<size_t>(num_bins) * sizeof(uint32_t));

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[_pext_u32(avx2::to_ordered_u32(data[i + 0]), diff)];
        ++c0[_pext_u32(avx2::to_ordered_u32(data[i + 1]), diff)];
        ++c0[_pext_u32(avx2::to_ordered_u32(data[i + 2]), diff)];
        ++c0[_pext_u32(avx2::to_ordered_u32(data[i + 3]), diff)];
    }
    for (; i < n; ++i) ++c0[_pext_u32(avx2::to_ordered_u32(data[i]), diff)];

    size_t pos = 0;
    for (uint32_t b = 0; b < num_bins; ++b) {
        uint32_t cnt = c0[b];
        if (cnt == 0) continue;
        const int32_t val = avx2::from_ordered_u32(_pdep_u32(b, diff) | fixed_bits);
        if (cnt >= 8) {
            const __m256i v = _mm256_set1_epi32(val);
            while (cnt >= 8) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + pos), v);
                pos += 8; cnt -= 8;
            }
        }
        while (cnt-- > 0) data[pos++] = val;
    }
}

// -----------------------------------------------------------------------------
// Build strictly ordered disjoint PEXT masks partitioning active mask `diff`:
//   - For LSD: LSB-first chunks of <= radix_bits bits (passes 0..d-1)
//   - For MSD: MSB-first chunks of <= radix_bits bits so pass (d-1) ALWAYS has
//              a full 8-bit fanout (256 cache-resident buckets on Pass 1!).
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
// Uses uint16_t counts (8192 * 2B = 16 KB L1!) + AVX2 16-bin zero-skip!
// Mathematically overflow-proof since sum(c0) = n <= 65535.
// -----------------------------------------------------------------------------
inline void pext_single_pass_u16_i64(int64_t* data, size_t n, uint64_t diff, uint64_t fixed_bits) noexcept {
    const unsigned k = popcnt64(diff);
    const uint32_t num_bins = 1u << k;
    alignas(32) uint16_t c0[8192];
    std::memset(c0, 0, static_cast<size_t>(num_bins) * sizeof(uint16_t));

    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 0]), diff))];
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 1]), diff))];
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 2]), diff))];
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i + 3]), diff))];
    }
    for (; i < n; ++i) {
        ++c0[static_cast<uint32_t>(_pext_u64(avx2::to_ordered_u64(data[i]), diff))];
    }

    size_t pos = 0;
    const __m256i v_zero = _mm256_setzero_si256();
    uint32_t b = 0;
    for (; b + 16 <= num_bins; b += 16) {
        __m256i vc = _mm256_load_si256(reinterpret_cast<const __m256i*>(c0 + b));
        if (_mm256_testz_si256(vc, vc)) continue; // Skip 16 empty bins in 1 cycle!
        for (uint32_t j = 0; j < 16; ++j) {
            uint32_t cnt = c0[b + j];
            if (cnt == 0) continue;
            const int64_t val = avx2::from_ordered_u64(_pdep_u64(static_cast<uint64_t>(b + j), diff) | fixed_bits);
            while (cnt-- > 0) data[pos++] = val;
        }
    }
    for (; b < num_bins; ++b) {
        uint32_t cnt = c0[b];
        if (cnt == 0) continue;
        const int64_t val = avx2::from_ordered_u64(_pdep_u64(static_cast<uint64_t>(b), diff) | fixed_bits);
        while (cnt-- > 0) data[pos++] = val;
    }
    (void)v_zero;
}

// -----------------------------------------------------------------------------
// Zero-Metadata O(1)-Space In-Place 8-bit PEXT-MSD Block-Cycle Permutation (int64_t)
// Block size B = 8 int64_t = 64 bytes (1 exact cache line!)
// -----------------------------------------------------------------------------
constexpr size_t kBlk64 = 8; // 64 bytes = 1 cache line!
constexpr size_t kLeaf64 = 2048;

void pext_msd_inplace_64(int64_t* data, size_t n, const uint64_t* masks, const uint64_t* rem_masks, int pass_idx) {
    if (n <= 1) return;
    if (pass_idx < 0) return;

    // L1-resident single-pass PEXT/PDEP completion (<= 16 KB stack histogram!):
    //   - rem_k <= 13 & n <= 65535 -> 16 KB uint16_t histogram with AVX2 zero-skip!
    //   - rem_k <= 12 & n > 65535  -> 16 KB uint32_t histogram!
    const uint64_t rem_all = rem_masks[pass_idx];
    const unsigned rem_k = popcnt64(rem_all);
    if (rem_k <= 13u && n <= 65535u && n >= (size_t(1) << rem_k) / 4u && n >= 128u) {
        const uint64_t fixed = avx2::to_ordered_u64(data[0]) & ~rem_all;
        pext_single_pass_u16_i64(data, n, rem_all, fixed);
        return;
    }
    if (rem_k <= 12u && n <= 0xFFFFFFFFULL && n >= (size_t(1) << rem_k) / 2u && n >= 128u) {
        const uint64_t fixed = avx2::to_ordered_u64(data[0]) & ~rem_all;
        pext_single_pass_i64(data, n, rem_all, fixed);
        return;
    }
    if (n <= kLeaf64) {
        singularity_sort_cmp_i64(data, n);
        return;
    }

    const uint64_t mask = masks[pass_idx];

    // 4x unrolled PEXT histogram
    size_t c0[256] = {}, c1[256] = {}, c2[256] = {}, c3[256] = {};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        ++c0[_pext_u64(avx2::to_ordered_u64(data[i + 0]), mask)];
        ++c1[_pext_u64(avx2::to_ordered_u64(data[i + 1]), mask)];
        ++c2[_pext_u64(avx2::to_ordered_u64(data[i + 2]), mask)];
        ++c3[_pext_u64(avx2::to_ordered_u64(data[i + 3]), mask)];
    }
    size_t count[256];
    for (int b = 0; b < 256; ++b) count[b] = c0[b] + c1[b] + c2[b] + c3[b];
    for (; i < n; ++i) ++count[_pext_u64(avx2::to_ordered_u64(data[i]), mask)];

    size_t start[256], end_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    size_t max_cnt = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = sum; sum += count[b]; end_pos[b] = sum;
        if (count[b] > 0) { ++non_empty; if (count[b] > max_cnt) max_cnt = count[b]; }
    }
    if (non_empty <= 1) {
        pext_msd_inplace_64(data, n, masks, rem_masks, pass_idx - 1);
        return;
    }
    if (max_cnt > (n * 7) / 8) {
        singularity_sort_cmp_i64(data, n);
        return;
    }

    // Zero-metadata IPS2Ra 64B cache-line block-cycle permutation using PEXT digit!
    size_t first_blk[256], aligned_blks[256], next_blk[256], end_blk[256];
    size_t total_aligned = 0;
    for (int b = 0; b < 256; ++b) {
        size_t fb = (start[b] + kBlk64 - 1) / kBlk64;
        size_t eb = end_pos[b] / kBlk64;
        if (eb > fb) {
            first_blk[b] = fb; end_blk[b] = eb;
            aligned_blks[b] = eb - fb;
            total_aligned += (eb - fb);
        } else {
            first_blk[b] = fb; end_blk[b] = fb; aligned_blks[b] = 0;
        }
        next_blk[b] = first_blk[b];
    }

    // Fixed O(1) 48 KB L1/overflow buffers (256 x 8 x 8B = 16 KB + 32 KB overflow)
    alignas(64) thread_local int64_t l1_buf[256][kBlk64];
    alignas(64) thread_local int64_t ovf_buf[256][2 * kBlk64];
    uint8_t buf_cnt[256] = {};
    uint8_t ovf_cnt[256] = {};
    size_t flushed_cnt[256] = {};

    size_t write_blk = 0;
    for (size_t idx = 0; idx < n; ++idx) {
        const int64_t val = data[idx];
        const int b = static_cast<int>(_pext_u64(avx2::to_ordered_u64(val), mask));
        uint8_t c = buf_cnt[b];
        l1_buf[b][c] = val;
        if (++c == kBlk64) {
            if (flushed_cnt[b] < aligned_blks[b]) {
                __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf[b]));
                __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(l1_buf[b] + 4));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlk64), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + write_blk * kBlk64 + 4), v1);
                ++write_blk; ++flushed_cnt[b];
            } else {
                std::memcpy(ovf_buf[b] + ovf_cnt[b], l1_buf[b], kBlk64 * sizeof(int64_t));
                ovf_cnt[b] += kBlk64;
            }
            c = 0;
        }
        buf_cnt[b] = c;
    }
    for (int b = 0; b < 256; ++b) {
        if (buf_cnt[b] > 0) {
            std::memcpy(ovf_buf[b] + ovf_cnt[b], l1_buf[b], buf_cnt[b] * sizeof(int64_t));
            ovf_cnt[b] += buf_cnt[b];
        }
    }

    auto swap_blk = [](int64_t* ptr, __m256i& r0, __m256i& r1) noexcept {
        __m256i t0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
        __m256i t1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + 4));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), r0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr + 4), r1);
        r0 = t0; r1 = t1;
    };

    // Phase B1: Boundary evacuation
    {
        size_t prev_end = 0;
        auto evacuate = [&](size_t k) noexcept {
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlk64));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + k * kBlk64 + 4));
            while (true) {
                int64_t first_val = _mm_cvtsi128_si64(_mm256_castsi256_si128(r0));
                int tb = static_cast<int>(_pext_u64(avx2::to_ordered_u64(first_val), mask));
                size_t dst_slot = next_blk[tb]++;
                if (dst_slot >= total_aligned) {
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlk64), r0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + dst_slot * kBlk64 + 4), r1);
                    break;
                } else {
                    swap_blk(data + dst_slot * kBlk64, r0, r1);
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

    // Phase B2: Closed-cycle interior permutation
    for (int b = 0; b < 256; ++b) {
        while (next_blk[b] < end_blk[b]) {
            const size_t origin = next_blk[b];
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlk64));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + origin * kBlk64 + 4));
            int64_t first_val = _mm_cvtsi128_si64(_mm256_castsi256_si128(r0));
            int tb = static_cast<int>(_pext_u64(avx2::to_ordered_u64(first_val), mask));
            if (tb == b) {
                ++next_blk[b];
            } else {
                do {
                    const size_t dst_slot = next_blk[tb]++;
                    swap_blk(data + dst_slot * kBlk64, r0, r1);
                    first_val = _mm_cvtsi128_si64(_mm256_castsi256_si128(r0));
                    tb = static_cast<int>(_pext_u64(avx2::to_ordered_u64(first_val), mask));
                } while (tb != b);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + origin * kBlk64), r0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(data + origin * kBlk64 + 4), r1);
                ++next_blk[b];
            }
        }
    }

    // Phase C: Write back <= 14 boundary elements per bucket
    for (int b = 0; b < 256; ++b) {
        if (count[b] == 0) continue;
        size_t s = start[b], e = end_pos[b], o_idx = 0;
        if (aligned_blks[b] == 0) {
            for (size_t p = s; p < e; ++p) data[p] = ovf_buf[b][o_idx++];
        } else {
            size_t head_end = first_blk[b] * kBlk64;
            size_t tail_beg = end_blk[b] * kBlk64;
            for (size_t p = s; p < head_end; ++p) data[p] = ovf_buf[b][o_idx++];
            for (size_t p = tail_beg; p < e; ++p) data[p] = ovf_buf[b][o_idx++];
        }
    }

    if (pass_idx == 0) return;
    for (int b = 0; b < 256; ++b) {
        const size_t cnt = count[b];
        if (cnt <= 1) continue;
        pext_msd_inplace_64(data + start[b], cnt, masks, rem_masks, pass_idx - 1);
    }
}

} // namespace pext_detail

// =============================================================================
// Public Entry Points
// =============================================================================

void pext_radix_inplace_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 2048) { singularity_sort_cmp_i64(data, n); return; }

    auto pr = pext_detail::probe_i64_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0ULL) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }

    const uint64_t diff = pr.active_mask;
    const unsigned k = pext_detail::popcnt64(diff);
    if (k <= 12u && n <= 0xFFFFFFFFULL) {
        pext_detail::pext_single_pass_i64(data, n, diff, avx2::to_ordered_u64(data[0]) & ~diff);
        return;
    }

    // Generalized Multi-Pass MSB-First 8-bit PEXT-MSD In-Place!
    uint64_t masks[8];
    uint64_t rem_masks[8];
    unsigned widths[8];
    int d = pext_detail::build_pext_masks_msd_64(diff, 8u, masks, widths);
    uint64_t acc = 0ULL;
    for (int p = 0; p < d; ++p) {
        acc |= masks[p];
        rem_masks[p] = acc;
    }
    pext_detail::pext_msd_inplace_64(data, n, masks, rem_masks, d - 1);
}

void pext_radix_lsd_i64(int64_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 2048) { singularity_sort_cmp_i64(data, n); return; }

    auto pr = pext_detail::probe_i64_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0ULL) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }

    const uint64_t diff = pr.active_mask;
    const unsigned k = pext_detail::popcnt64(diff);
    if (k <= 12u && n <= 0xFFFFFFFFULL) {
        pext_detail::pext_single_pass_i64(data, n, diff, avx2::to_ordered_u64(data[0]) & ~diff);
        return;
    }

    // Generalized Multi-Pass 11-bit Stable PEXT-LSD (ONLY ceil(k/11) passes!)
    uint64_t masks[8];
    unsigned widths[8];
    int d = pext_detail::build_pext_masks_lsd_64(diff, 11u, masks, widths);

    // Combined single-pass histograms for ALL d passes (64-bit size_t: overflow-proof!)
    std::vector<size_t> hists(static_cast<size_t>(d) * 2048u, 0u);
    if (d == 2) {
        const uint64_t m0 = masks[0], m1 = masks[1];
        size_t* h0 = hists.data();
        size_t* h1 = hists.data() + 2048u;
        for (size_t i = 0; i < n; ++i) {
            uint64_t u = avx2::to_ordered_u64(data[i]);
            ++h0[_pext_u64(u, m0)];
            ++h1[_pext_u64(u, m1)];
        }
    } else if (d == 3) {
        const uint64_t m0 = masks[0], m1 = masks[1], m2 = masks[2];
        size_t* h0 = hists.data();
        size_t* h1 = hists.data() + 2048u;
        size_t* h2 = hists.data() + 4096u;
        for (size_t i = 0; i < n; ++i) {
            uint64_t u = avx2::to_ordered_u64(data[i]);
            ++h0[_pext_u64(u, m0)];
            ++h1[_pext_u64(u, m1)];
            ++h2[_pext_u64(u, m2)];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint64_t u = avx2::to_ordered_u64(data[i]);
            for (int p = 0; p < d; ++p) {
                ++hists[static_cast<size_t>(p) * 2048u + static_cast<size_t>(_pext_u64(u, masks[p]))];
            }
        }
    }

    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const size_t bins = 1ULL << widths[p];
        size_t sum = 0;
        for (size_t b = 0; b < bins; ++b) { size_t t = h[b]; h[b] = sum; sum += t; }
    }

    std::vector<int64_t> buf(n);
    int64_t* src = data;
    int64_t* dst = buf.data();
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const uint64_t m = masks[p];
        for (size_t i = 0; i < n; ++i) {
            int64_t v = src[i];
            dst[h[_pext_u64(avx2::to_ordered_u64(v), m)]++] = v;
        }
        std::swap(src, dst);
    }
    if (src != data) std::memcpy(data, src, n * sizeof(int64_t));
}

void pext_radix_inplace_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 4096) { singularity_sort_cmp_i32(data, n); return; }
    auto pr = avx2::probe_i32_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0u) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }
    if (pext_detail::popcnt32(pr.active_mask) <= 12u && n <= 0xFFFFFFFFULL) {
        pext_detail::pext_single_pass_i32(data, n, pr.active_mask, avx2::to_ordered_u32(data[0]) & ~pr.active_mask);
        return;
    }
    singularity_sort_key_i32(data, n);
}

void pext_radix_lsd_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= 4096) { singularity_sort_cmp_i32(data, n); return; }
    auto pr = avx2::probe_i32_avx2(data, n);
    if (pr.is_sorted || pr.active_mask == 0u) return;
    if (pr.is_reversed) { std::reverse(data, data + n); return; }
    const unsigned k = pext_detail::popcnt32(pr.active_mask);
    if (k <= 12u && n <= 0xFFFFFFFFULL) {
        pext_detail::pext_single_pass_i32(data, n, pr.active_mask, avx2::to_ordered_u32(data[0]) & ~pr.active_mask);
        return;
    }
    uint32_t masks[4];
    unsigned widths[4];
    int d = pext_detail::build_pext_masks_lsd_32(pr.active_mask, 11u, masks, widths);
    std::vector<size_t> hists(static_cast<size_t>(d) * 2048u, 0u);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = avx2::to_ordered_u32(data[i]);
        for (int p = 0; p < d; ++p) ++hists[static_cast<size_t>(p) * 2048u + _pext_u32(u, masks[p])];
    }
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const size_t bins = size_t(1) << widths[p];
        size_t sum = 0;
        for (size_t b = 0; b < bins; ++b) { size_t t = h[b]; h[b] = sum; sum += t; }
    }
    std::vector<int32_t> buf(n);
    int32_t* src = data; int32_t* dst = buf.data();
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * 2048u;
        const uint32_t m = masks[p];
        for (size_t i = 0; i < n; ++i) {
            int32_t v = src[i];
            dst[h[_pext_u32(avx2::to_ordered_u32(v), m)]++] = v;
        }
        std::swap(src, dst);
    }
    if (src != data) std::memcpy(data, src, n * sizeof(int32_t));
}

} // namespace singularity
