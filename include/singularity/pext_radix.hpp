#pragma once
// =============================================================================
// PextRadix v3 — Generalized Multi-Pass Hardware BMI2 PEXT/PDEP
// Active-Bit-Compressed Radix Sort
//
// Core Theorem (Generalized PEXT Active-Bit Decomposition):
//   Let Delta = OR_i (u_i ^ u_0) with k = popcnt(Delta) active bit positions
//   scattered arbitrarily across w in {32, 64} bits. Partitioning Delta via
//   hardware PDEP into d = ceil(k / r) disjoint ordered masks Delta_0..Delta_{d-1}
//   reduces radix sorting from ceil(w / r) passes to ceil(k / r) passes —
//   achieving bit-entropy-support optimality regardless of bit contiguity.
//
// Runtime CPUID safety: automatically verifies AVX2 + fast hardware BMI2
// (Intel Haswell+ or AMD Zen 3+) and falls back cleanly on slow-microcode
// Zen 1/2 or non-BMI2 CPUs.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

#include "singularity/cpu_dispatch.hpp"
#include "singularity/types.hpp"

#if defined(__AVX2__) && (defined(__BMI2__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

namespace singularity {

// --- Strictly O(1) Auxiliary Space In-Place PextRadix ---
void pext_radix_inplace_i64(int64_t* data, size_t n);
void pext_radix_inplace_u64(uint64_t* data, size_t n);
void pext_radix_inplace_i32(int32_t* data, size_t n);
void pext_radix_inplace_u32(uint32_t* data, size_t n);
void pext_radix_inplace_f32(float* data, size_t n);
void pext_radix_inplace_f64(double* data, size_t n);

// --- Stable Out-of-Place O(N) PextRadix LSD ---
void pext_radix_lsd_i64(int64_t* data, size_t n);
void pext_radix_lsd_u64(uint64_t* data, size_t n);
void pext_radix_lsd_i32(int32_t* data, size_t n);
void pext_radix_lsd_u32(uint32_t* data, size_t n);
void pext_radix_lsd_f32(float* data, size_t n);
void pext_radix_lsd_f64(double* data, size_t n);

// --- Multi-Threaded Parallel PextRadix (0 = auto hardware_concurrency) ---
void pext_radix_parallel_i64(int64_t* data, size_t n, unsigned num_threads = 0);
void pext_radix_parallel_u64(uint64_t* data, size_t n, unsigned num_threads = 0);

// --- Portable Bit-Order Bijections for Generic Key-Value PextRadix ---
namespace kv_detail {

template <typename KeyT>
inline uint64_t key_to_ordered_u64(KeyT k) noexcept {
    if constexpr (std::is_same_v<KeyT, uint64_t>) {
        return k;
    } else if constexpr (std::is_same_v<KeyT, int64_t>) {
        return static_cast<uint64_t>(k) ^ 0x8000000000000000ULL;
    } else if constexpr (std::is_same_v<KeyT, uint32_t>) {
        return static_cast<uint64_t>(k);
    } else if constexpr (std::is_same_v<KeyT, int32_t>) {
        return static_cast<uint64_t>(static_cast<uint32_t>(k) ^ 0x80000000u);
    } else if constexpr (std::is_same_v<KeyT, float>) {
        uint32_t u = std::bit_cast<uint32_t>(k);
        uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return static_cast<uint64_t>(u ^ mask);
    } else if constexpr (std::is_same_v<KeyT, double>) {
        uint64_t u = std::bit_cast<uint64_t>(k);
        uint64_t mask = (u & 0x8000000000000000ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
        return u ^ mask;
    }
}

inline uint64_t portable_pext64(uint64_t val, uint64_t mask) noexcept {
#if defined(__AVX2__) && (defined(__BMI2__) || defined(_MSC_VER))
    return _pext_u64(val, mask);
#else
    uint64_t res = 0;
    unsigned bit = 0;
    while (mask) {
        uint64_t lsb = mask & (~mask + 1ULL);
        if (val & lsb) res |= (1ULL << bit);
        mask ^= lsb;
        ++bit;
    }
    return res;
#endif
}

inline uint64_t portable_pdep64(uint64_t val, uint64_t mask) noexcept {
#if defined(__AVX2__) && (defined(__BMI2__) || defined(_MSC_VER))
    return _pdep_u64(val, mask);
#else
    uint64_t res = 0;
    unsigned bit = 0;
    while (mask) {
        uint64_t lsb = mask & (~mask + 1ULL);
        if ((val >> bit) & 1ULL) res |= lsb;
        mask ^= lsb;
        ++bit;
    }
    return res;
#endif
}

inline unsigned popcnt64_portable(uint64_t x) noexcept {
    return static_cast<unsigned>(std::popcount(x));
}

template <typename KeyT>
inline bool is_nan_key(KeyT k) noexcept {
    if constexpr (std::is_floating_point_v<KeyT>) {
        return !(k == k);
    } else {
        (void)k;
        return false;
    }
}

} // namespace kv_detail

// =============================================================================
// Stable Out-of-Place PextRadix LSD for Arbitrary (Key, Payload) Records
// Preserves relative order of equal keys (true stability) and compresses
// arbitrary scattered active bits in KeyT via hardware BMI2 PEXT.
// =============================================================================
template <typename RecordT, typename KeyExtractor>
inline void pext_radix_kv_lsd(RecordT* data, size_t n, KeyExtractor&& extract_key) {
    using KeyT = std::decay_t<decltype(extract_key(data[0]))>;
    static_assert(
        std::is_same_v<KeyT, uint64_t> || std::is_same_v<KeyT, int64_t> ||
        std::is_same_v<KeyT, uint32_t> || std::is_same_v<KeyT, int32_t> ||
        std::is_same_v<KeyT, float>    || std::is_same_v<KeyT, double>,
        "pext_radix_kv_lsd supports 32/64-bit integer and IEEE-754 float/double keys");

    if (n <= 1) return;

    // Segregate NaNs to the end if floating-point key
    size_t valid_n = n;
    if constexpr (std::is_floating_point_v<KeyT>) {
        size_t w = 0;
        std::vector<RecordT> nans;
        for (size_t i = 0; i < n; ++i) {
            if (kv_detail::is_nan_key(extract_key(data[i]))) {
                nans.push_back(std::move(data[i]));
            } else {
                if (w != i) data[w] = std::move(data[i]);
                ++w;
            }
        }
        valid_n = w;
        for (size_t j = 0; j < nans.size(); ++j) {
            data[valid_n + j] = std::move(nans[j]);
        }
        if (valid_n <= 1) return;
    }

    if (valid_n <= 512 || !can_use_fast_pext_avx2()) {
        std::stable_sort(data, data + valid_n, [&](const RecordT& a, const RecordT& b) {
            return kv_detail::key_to_ordered_u64(extract_key(a)) <
                   kv_detail::key_to_ordered_u64(extract_key(b));
        });
        return;
    }

    // Exact active-bit mask + sortedness probe
    const uint64_t u0 = kv_detail::key_to_ordered_u64(extract_key(data[0]));
    uint64_t diff = 0ULL;
    uint64_t prev = u0;
    bool sorted = true;
    for (size_t i = 1; i < valid_n; ++i) {
        const uint64_t u = kv_detail::key_to_ordered_u64(extract_key(data[i]));
        diff |= (u ^ u0);
        if (u < prev) sorted = false;
        prev = u;
    }
    if (sorted || diff == 0ULL) return;

    const unsigned k = kv_detail::popcnt64_portable(diff);
    // If key entropy is very dense and records are large, fall back cleanly
    if (k > 33u && sizeof(RecordT) > 32) {
        std::stable_sort(data, data + valid_n, [&](const RecordT& a, const RecordT& b) {
            return kv_detail::key_to_ordered_u64(extract_key(a)) <
                   kv_detail::key_to_ordered_u64(extract_key(b));
        });
        return;
    }

    const unsigned radix_bits = (k <= 16u) ? 8u : ((k <= 20u) ? 10u : 11u);
    uint64_t masks[8] = {};
    unsigned widths[8] = {};
    int d = 0;
    unsigned offset = 0;
    while (offset < k) {
        unsigned w = std::min(radix_bits, k - offset);
        uint64_t dense = ((1ULL << w) - 1ULL) << offset;
        masks[d] = kv_detail::portable_pdep64(dense, diff);
        widths[d] = w;
        ++d;
        offset += w;
    }

    const size_t stride = size_t(1) << radix_bits;
    std::vector<size_t> hists(static_cast<size_t>(d) * stride, 0u);
    for (size_t i = 0; i < valid_n; ++i) {
        const uint64_t u = kv_detail::key_to_ordered_u64(extract_key(data[i]));
        for (int p = 0; p < d; ++p) {
            ++hists[static_cast<size_t>(p) * stride + static_cast<size_t>(kv_detail::portable_pext64(u, masks[p]))];
        }
    }
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * stride;
        const size_t bins = size_t(1) << widths[p];
        size_t sum = 0;
        for (size_t b = 0; b < bins; ++b) {
            size_t t = h[b];
            h[b] = sum;
            sum += t;
        }
    }

    std::vector<RecordT> buf(valid_n);
    RecordT* src = data;
    RecordT* dst = buf.data();
    for (int p = 0; p < d; ++p) {
        size_t* h = hists.data() + static_cast<size_t>(p) * stride;
        const uint64_t m = masks[p];
        for (size_t i = 0; i < valid_n; ++i) {
            const uint64_t u = kv_detail::key_to_ordered_u64(extract_key(src[i]));
            const size_t bin = static_cast<size_t>(kv_detail::portable_pext64(u, m));
            dst[h[bin]++] = std::move(src[i]);
        }
        std::swap(src, dst);
    }
    if (src != data) {
        for (size_t i = 0; i < valid_n; ++i) data[i] = std::move(src[i]);
    }
}

// =============================================================================
// In-Place O(1)-Space PextRadix MSD for Arbitrary (Key, Payload) Records
// Uses American-Flag in-place cycle permutation indexed by PEXT active-bit
// masks (never reconstructs keys via PDEP, so arbitrary payloads are preserved).
// =============================================================================
namespace kv_detail {

template <typename RecordT, typename KeyExtractor>
inline void kv_msd_inplace_rec(RecordT* data, size_t n, const uint64_t* masks, int pass_idx,
                               KeyExtractor& extract_key) {
    if (n <= 1 || pass_idx < 0) return;
    if (n <= 128) {
        std::sort(data, data + n, [&](const RecordT& a, const RecordT& b) {
            return key_to_ordered_u64(extract_key(a)) < key_to_ordered_u64(extract_key(b));
        });
        return;
    }

    const uint64_t mask = masks[pass_idx];
    size_t count[256] = {};
    for (size_t i = 0; i < n; ++i) {
        const uint64_t u = key_to_ordered_u64(extract_key(data[i]));
        ++count[portable_pext64(u, mask)];
    }

    size_t start[256], next_pos[256], end_pos[256];
    size_t sum = 0;
    int non_empty = 0;
    for (int b = 0; b < 256; ++b) {
        start[b] = next_pos[b] = sum;
        sum += count[b];
        end_pos[b] = sum;
        if (count[b] > 0) ++non_empty;
    }
    if (non_empty <= 1) {
        kv_msd_inplace_rec(data, n, masks, pass_idx - 1, extract_key);
        return;
    }

    for (int b = 0; b < 256; ++b) {
        while (next_pos[b] < end_pos[b]) {
            const size_t origin = next_pos[b];
            RecordT cur = std::move(data[origin]);
            int tb = static_cast<int>(portable_pext64(key_to_ordered_u64(extract_key(cur)), mask));
            if (tb == b) {
                data[origin] = std::move(cur);
                ++next_pos[b];
            } else {
                do {
                    const size_t dst = next_pos[tb]++;
                    std::swap(cur, data[dst]);
                    tb = static_cast<int>(portable_pext64(key_to_ordered_u64(extract_key(cur)), mask));
                } while (tb != b);
                data[origin] = std::move(cur);
                ++next_pos[b];
            }
        }
    }

    if (pass_idx == 0) return;
    for (int b = 0; b < 256; ++b) {
        if (count[b] > 1) {
            kv_msd_inplace_rec(data + start[b], count[b], masks, pass_idx - 1, extract_key);
        }
    }
}

} // namespace kv_detail

template <typename RecordT, typename KeyExtractor>
inline void pext_radix_kv_inplace(RecordT* data, size_t n, KeyExtractor&& extract_key) {
    using KeyT = std::decay_t<decltype(extract_key(data[0]))>;
    static_assert(
        std::is_same_v<KeyT, uint64_t> || std::is_same_v<KeyT, int64_t> ||
        std::is_same_v<KeyT, uint32_t> || std::is_same_v<KeyT, int32_t> ||
        std::is_same_v<KeyT, float>    || std::is_same_v<KeyT, double>,
        "pext_radix_kv_inplace supports 32/64-bit integer and IEEE-754 float/double keys");

    if (n <= 1) return;

    size_t valid_n = n;
    if constexpr (std::is_floating_point_v<KeyT>) {
        size_t l = 0, r = n;
        while (l < r) {
            if (kv_detail::is_nan_key(extract_key(data[l]))) {
                --r;
                std::swap(data[l], data[r]);
            } else {
                ++l;
            }
        }
        valid_n = r;
        if (valid_n <= 1) return;
    }

    if (valid_n <= 256 || !can_use_fast_pext_avx2()) {
        std::sort(data, data + valid_n, [&](const RecordT& a, const RecordT& b) {
            return kv_detail::key_to_ordered_u64(extract_key(a)) <
                   kv_detail::key_to_ordered_u64(extract_key(b));
        });
        return;
    }

    const uint64_t u0 = kv_detail::key_to_ordered_u64(extract_key(data[0]));
    uint64_t diff = 0ULL;
    uint64_t prev = u0;
    bool sorted = true;
    for (size_t i = 1; i < valid_n; ++i) {
        const uint64_t u = kv_detail::key_to_ordered_u64(extract_key(data[i]));
        diff |= (u ^ u0);
        if (u < prev) sorted = false;
        prev = u;
    }
    if (sorted || diff == 0ULL) return;

    const unsigned k = kv_detail::popcnt64_portable(diff);
    uint64_t masks[8] = {};
    const int d = static_cast<int>((k + 7u) / 8u);
    unsigned rem_top = k;
    for (int p = d - 1; p >= 0; --p) {
        unsigned w = std::min(8u, rem_top);
        unsigned lo = rem_top - w;
        uint64_t dense = ((1ULL << w) - 1ULL) << lo;
        masks[p] = kv_detail::portable_pdep64(dense, diff);
        rem_top = lo;
    }

    kv_detail::kv_msd_inplace_rec(data, valid_n, masks, d - 1, extract_key);
}

// Convenience overload for KeyValue<K, V>
template <typename K, typename V>
inline void pext_radix_kv_lsd(KeyValue<K, V>* data, size_t n) {
    pext_radix_kv_lsd(data, n, [](const KeyValue<K, V>& kv) noexcept { return kv.key; });
}

template <typename K, typename V>
inline void pext_radix_kv_inplace(KeyValue<K, V>* data, size_t n) {
    pext_radix_kv_inplace(data, n, [](const KeyValue<K, V>& kv) noexcept { return kv.key; });
}

} // namespace singularity
