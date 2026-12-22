// =============================================================================
// Candidate 02: EytzingerVxSampleSort
// Gather-Free Register-Resident 16-Way AVX2 Eytzinger Tree Block Sample Sort
// Model: Pure Comparison-Based | Cache Passes: log_16(N/L2) | Unstable
// Worst-Case: O(N log N) via VxQuickSort fallback on degenerate/L2-fit buckets
// =============================================================================

#include "candidate_02.hpp"
#include "candidate_01.hpp"
#include "avx2_kernels.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace singularity {
namespace c02_detail {

constexpr size_t kNumBuckets    = 16;
constexpr size_t kNumSplitters  = 15;
constexpr size_t kOversample    = 8;    // 16 * 8 - 1 = 127 samples
constexpr size_t kSampleSize    = kNumBuckets * kOversample - 1;
constexpr size_t kL2LeafSize    = 65536; // 256 KB = half of Zen-3 L2 cache
constexpr size_t kBufElems      = 32;    // 128 B (2 cache lines) per bucket -> 2 KB total in L1d!

// Deterministic splitmix64 PRNG for splitter sampling (zero dependence on global state)
inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Ping-pong recursive 16-way EytzingerVxSampleSort.
// If in_aux == false: input is in `src` (which is the main array); final result must end in `src`.
// If in_aux == true:  input is in `src` (which is aux); final result must end in `dst` (main array).
void eytzinger_recurse(int32_t* src, int32_t* dst, size_t n, bool result_in_dst, int depth_limit) {
    if (n <= kL2LeafSize || depth_limit <= 0) {
        if (result_in_dst) {
            std::memcpy(dst, src, n * sizeof(int32_t));
            vx_quicksort_i32(dst, n);
        } else {
            vx_quicksort_i32(src, n);
        }
        return;
    }

    // Step 1: Sample kSampleSize = 127 elements pseudorandomly and sort them
    int32_t sample[kSampleSize];
    uint64_t rng = 0x51a7f3c9d2b1e407ULL ^ static_cast<uint64_t>(n);
    for (size_t i = 0; i < kSampleSize; ++i) {
        size_t idx = static_cast<size_t>(splitmix64(rng) % n);
        sample[i] = src[idx];
    }
    vx_quicksort_i32(sample, kSampleSize);

    // Extract 15 splitters at evenly spaced quantiles
    int32_t splitters[kNumSplitters];
    for (size_t i = 0; i < kNumSplitters; ++i) {
        splitters[i] = sample[(i + 1) * kOversample - 1];
    }

    // Check if splitters have heavy duplicates (e.g. > 50% equal splitters)
    size_t distinct_splitters = 1;
    for (size_t i = 1; i < kNumSplitters; ++i) {
        if (splitters[i] != splitters[i - 1]) ++distinct_splitters;
    }
    if (distinct_splitters < 4) {
        // Low-entropy / heavy-duplicate input: VxQuickSort handles fat-equal in O(N)
        if (result_in_dst) {
            std::memcpy(dst, src, n * sizeof(int32_t));
            vx_quicksort_i32(dst, n);
        } else {
            vx_quicksort_i32(src, n);
        }
        return;
    }

    // Build gather-free register-resident 16-way AVX2 Eytzinger tree
    avx2::EytzingerTree16 tree;
    tree.init(splitters);

    // Step 2: Read-only AVX2 histogram pass (classify 8 elements / 15 AVX2 ops, zero writes to DRAM!)
    size_t counts[kNumBuckets] = {};
    size_t i = 0;
    alignas(32) int32_t b_idx[8];
    for (; i + 8 <= n; i += 8) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i b = tree.classify8(x);
        _mm256_store_si256(reinterpret_cast<__m256i*>(b_idx), b);
        ++counts[b_idx[0]]; ++counts[b_idx[1]];
        ++counts[b_idx[2]]; ++counts[b_idx[3]];
        ++counts[b_idx[4]]; ++counts[b_idx[5]];
        ++counts[b_idx[6]]; ++counts[b_idx[7]];
    }
    for (; i < n; ++i) {
        ++counts[tree.classify1(src[i])];
    }

    // Prefix sums -> bucket offsets in `dst`
    size_t offsets[kNumBuckets];
    size_t write_pos[kNumBuckets];
    size_t sum = 0;
    size_t max_bucket = 0;
    for (size_t b = 0; b < kNumBuckets; ++b) {
        offsets[b] = sum;
        write_pos[b] = sum;
        sum += counts[b];
        if (counts[b] > max_bucket) max_bucket = counts[b];
    }

    // Guard against adversarial skew where one bucket still holds > 85% of elements
    if (max_bucket > (n * 7) / 8) {
        if (result_in_dst) {
            std::memcpy(dst, src, n * sizeof(int32_t));
            vx_quicksort_i32(dst, n);
        } else {
            vx_quicksort_i32(src, n);
        }
        return;
    }

    // Step 3: L1-Cache-Line Buffered Scatter into `dst` (16 x 32 ints = 2 KB total L1 buffer!)
    alignas(64) int32_t l1_buf[kNumBuckets][kBufElems];
    uint32_t buf_cnt[kNumBuckets] = {};

    auto push_elem = [&](int b, int32_t val) noexcept {
        uint32_t c = buf_cnt[b];
        l1_buf[b][c] = val;
        ++c;
        if (c == kBufElems) {
            std::memcpy(dst + write_pos[b], l1_buf[b], kBufElems * sizeof(int32_t));
            write_pos[b] += kBufElems;
            c = 0;
        }
        buf_cnt[b] = c;
    };

    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i b = tree.classify8(x);
        _mm256_store_si256(reinterpret_cast<__m256i*>(b_idx), b);
        push_elem(b_idx[0], src[i + 0]);
        push_elem(b_idx[1], src[i + 1]);
        push_elem(b_idx[2], src[i + 2]);
        push_elem(b_idx[3], src[i + 3]);
        push_elem(b_idx[4], src[i + 4]);
        push_elem(b_idx[5], src[i + 5]);
        push_elem(b_idx[6], src[i + 6]);
        push_elem(b_idx[7], src[i + 7]);
    }
    for (; i < n; ++i) {
        push_elem(tree.classify1(src[i]), src[i]);
    }

    // Flush remaining partial L1 buffers
    for (size_t b = 0; b < kNumBuckets; ++b) {
        if (buf_cnt[b] > 0) {
            std::memcpy(dst + write_pos[b], l1_buf[b], buf_cnt[b] * sizeof(int32_t));
            write_pos[b] += buf_cnt[b];
        }
    }

    // Step 4: Recurse on each of the 16 buckets (ping-pong src <-> dst!)
    // Right now the partitioned data resides in `dst`.
    // If result_in_dst == true, we want each bucket sorted IN PLACE inside `dst` (so pass dst as src, src as dst, result_in_dst=false).
    // If result_in_dst == false, we want each bucket sorted into `src` (so pass dst as src, src as dst, result_in_dst=true).
    const bool child_result_in_dst = !result_in_dst;
    for (size_t b = 0; b < kNumBuckets; ++b) {
        const size_t cnt = counts[b];
        if (cnt <= 1) {
            if (child_result_in_dst && cnt == 1) {
                src[offsets[b]] = dst[offsets[b]];
            }
            continue;
        }
        // Skip sorting if bucket bounds are strictly equal (all elements equal to s[b])
        if (b > 0 && b < kNumBuckets - 1 && splitters[b - 1] == splitters[b]) {
            if (child_result_in_dst) {
                std::memcpy(src + offsets[b], dst + offsets[b], cnt * sizeof(int32_t));
            }
            continue;
        }
        eytzinger_recurse(dst + offsets[b], src + offsets[b], cnt, child_result_in_dst, depth_limit - 1);
    }
}

} // namespace c02_detail

void eytzinger_vx_samplesort_i32(int32_t* data, size_t n) {
    if (n <= 1) return;
    if (n <= c02_detail::kL2LeafSize) {
        vx_quicksort_i32(data, n);
        return;
    }

    // Fast pre-check for sorted/reverse/all-equal
    bool local_asc = true, local_desc = true;
    for (size_t i = 1; i < 32; ++i) {
        if (data[i] < data[i - 1]) local_asc = false;
        if (data[i] > data[i - 1]) local_desc = false;
    }
    if (local_asc || local_desc) {
        auto pr = avx2::probe_i32_avx2(data, n);
        if (pr.is_sorted) return;
        if (pr.is_reversed) {
            std::reverse(data, data + n);
            return;
        }
    }

    std::vector<int32_t> aux(n);
    c02_detail::eytzinger_recurse(data, aux.data(), n, false, 8);
}

} // namespace singularity
