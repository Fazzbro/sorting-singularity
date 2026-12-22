#pragma once
// =============================================================================
// Sorting Singularity — Reproducible Benchmark & Test Dataset Generators
// Covers all 13 required distributions + held-out validation distributions.
// =============================================================================

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <array>

namespace singularity {
namespace datasets {

enum class DistKind {
    RandomFull32,       // 1. Random full-range signed 32-bit integers
    Sorted,             // 2. Sorted ascending
    ReverseSorted,      // 3. Reverse-sorted descending
    NearlySorted,       // 4. Nearly sorted (1% random swaps + small jitter)
    ManyDuplicates,     // 5. Many duplicates (16 distinct values)
    AllEqual,           // 6. All-equal array
    SmallDomain,        // 7. Small-domain integers [-500, 500]
    UniformRange,       // 8. Uniformly distributed [0, 10^9)
    HighlySkewed,       // 9. Highly skewed Zipf/exponential heavy tail
    OrganPipe,          // 10. Organ-pipe (0,1,...,n/2,...,1,0)
    AdversarialKiller,  // 11. Adversarial anti-quicksort / sawtooth / median-of-3 killer
    // Held-out validation distributions (never used for tuning thresholds!)
    HeldOutSparseBits,  // Sparse 10 active bits scattered across 32-bit space
    HeldOutClustered,   // Mixture of 8 Gaussian clusters + outliers
    HeldOutRunsPlusNoise // 12 random monotone runs with 2% local inversions
};

const char* dist_name(DistKind kind) noexcept;

std::vector<int32_t> generate_i32(DistKind kind, size_t n, uint64_t seed = 0x123456789ABCDEF0ULL);
std::vector<int64_t> generate_i64(DistKind kind, size_t n, uint64_t seed = 0x123456789ABCDEF0ULL);
std::vector<float>   generate_f32(size_t n, bool include_specials = false, uint64_t seed = 0xCAFEBABE12345678ULL);
std::vector<double>  generate_f64(size_t n, bool include_specials = false, uint64_t seed = 0xDEADBEEF87654321ULL);

struct FixedStr16 {
    std::array<char, 16> bytes;
    bool operator<(const FixedStr16& o) const noexcept;
    bool operator>(const FixedStr16& o) const noexcept;
    bool operator==(const FixedStr16& o) const noexcept;
};

std::vector<FixedStr16> generate_fixed_str16(size_t n, uint64_t seed = 0x9988776655443322ULL);

} // namespace datasets
} // namespace singularity
