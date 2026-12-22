#include "datasets.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>

namespace singularity {
namespace datasets {

const char* dist_name(DistKind kind) noexcept {
    switch (kind) {
        case DistKind::RandomFull32:         return "random_full32";
        case DistKind::Sorted:               return "sorted";
        case DistKind::ReverseSorted:        return "reverse_sorted";
        case DistKind::NearlySorted:         return "nearly_sorted";
        case DistKind::ManyDuplicates:       return "many_duplicates";
        case DistKind::AllEqual:             return "all_equal";
        case DistKind::SmallDomain:          return "small_domain";
        case DistKind::UniformRange:         return "uniform_1e9";
        case DistKind::HighlySkewed:         return "highly_skewed";
        case DistKind::OrganPipe:            return "organ_pipe";
        case DistKind::AdversarialKiller:    return "adversarial_killer";
        case DistKind::HeldOutSparseBits:    return "heldout_sparse_bits";
        case DistKind::HeldOutClustered:     return "heldout_clustered";
        case DistKind::HeldOutRunsPlusNoise: return "heldout_runs_noise";
    }
    return "unknown";
}

bool FixedStr16::operator<(const FixedStr16& o) const noexcept {
    return std::memcmp(bytes.data(), o.bytes.data(), 16) < 0;
}
bool FixedStr16::operator>(const FixedStr16& o) const noexcept {
    return std::memcmp(bytes.data(), o.bytes.data(), 16) > 0;
}
bool FixedStr16::operator==(const FixedStr16& o) const noexcept {
    return std::memcmp(bytes.data(), o.bytes.data(), 16) == 0;
}

std::vector<int32_t> generate_i32(DistKind kind, size_t n, uint64_t seed) {
    std::vector<int32_t> v(n);
    std::mt19937_64 rng(seed);
    if (n == 0) return v;

    switch (kind) {
        case DistKind::RandomFull32: {
            std::uniform_int_distribution<int32_t> d(INT32_MIN, INT32_MAX);
            for (size_t i = 0; i < n; ++i) v[i] = d(rng);
            break;
        }
        case DistKind::Sorted: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i) - static_cast<int32_t>(n / 2);
            break;
        }
        case DistKind::ReverseSorted: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(n - i) - static_cast<int32_t>(n / 2);
            break;
        }
        case DistKind::NearlySorted: {
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i);
            std::uniform_int_distribution<size_t> idx_d(0, n - 1);
            size_t swaps = std::max<size_t>(1, n / 100);
            for (size_t s = 0; s < swaps; ++s) {
                size_t a = idx_d(rng);
                size_t delta = static_cast<size_t>(rng() % 32);
                size_t b = std::min(n - 1, a + delta);
                std::swap(v[a], v[b]);
            }
            break;
        }
        case DistKind::ManyDuplicates: {
            static constexpr int32_t vals[16] = {
                -1000000, -5000, -42, -1, 0, 1, 2, 7, 13, 42, 99, 256, 1024, 99999, 1000000, INT32_MAX
            };
            for (size_t i = 0; i < n; ++i) v[i] = vals[rng() & 15u];
            break;
        }
        case DistKind::AllEqual: {
            std::fill(v.begin(), v.end(), 424242);
            break;
        }
        case DistKind::SmallDomain: {
            std::uniform_int_distribution<int32_t> d(-500, 500);
            for (size_t i = 0; i < n; ++i) v[i] = d(rng);
            break;
        }
        case DistKind::UniformRange: {
            std::uniform_int_distribution<int32_t> d(0, 1000000000);
            for (size_t i = 0; i < n; ++i) v[i] = d(rng);
            break;
        }
        case DistKind::HighlySkewed: {
            // Heavy-tailed Pareto/Zipf-like skew: ~80% small integers, 20% extreme outliers
            std::uniform_real_distribution<double> u(1e-9, 1.0);
            for (size_t i = 0; i < n; ++i) {
                double r = u(rng);
                if (r < 0.5) {
                    v[i] = static_cast<int32_t>(rng() % 8);
                } else {
                    double p = std::pow(u(rng), -1.35);
                    int64_t val = static_cast<int64_t>(std::min<double>(p, 2.0e9));
                    v[i] = (rng() & 1) ? static_cast<int32_t>(val) : -static_cast<int32_t>(val);
                }
            }
            break;
        }
        case DistKind::OrganPipe: {
            const size_t half = n / 2;
            for (size_t i = 0; i < half; ++i) v[i] = static_cast<int32_t>(i);
            for (size_t i = half; i < n; ++i) v[i] = static_cast<int32_t>(n - 1 - i);
            break;
        }
        case DistKind::AdversarialKiller: {
            // Anti-median-of-3 / sawtooth-interleaved pattern (Musser killer + alternating extremes)
            // Construct classic anti-quicksort median-of-3 killer permutation
            std::vector<size_t> pos(n);
            std::iota(pos.begin(), pos.end(), 0);
            if (n >= 4) {
                // Interleave odd/even halves to defeat fixed median-of-3/ninther heuristics
                const size_t half = n / 2;
                for (size_t i = 0; i < half; ++i) {
                    v[i] = (i & 1) ? static_cast<int32_t>(i) : static_cast<int32_t>(half + i);
                }
                for (size_t i = half; i < n; ++i) {
                    v[i] = static_cast<int32_t>(2 * (i - half) + 1);
                }
                // Inject periodic sawtooth waves of period 64
                for (size_t i = 0; i < n; i += 64) {
                    v[i] = INT32_MIN;
                    if (i + 32 < n) v[i + 32] = INT32_MAX;
                }
            } else {
                for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(n - i);
            }
            break;
        }
        case DistKind::HeldOutSparseBits: {
            // 10 varying bit positions scattered across all 32 bits (tests BMI2 PEXT compression!)
            constexpr uint32_t kMask = 0x84210845u; // popcnt = 10 bits scattered across bits 0..31
            const uint32_t base = 0x12345678u & ~kMask;
            for (size_t i = 0; i < n; ++i) {
                uint32_t r = static_cast<uint32_t>(rng()) & kMask;
                v[i] = static_cast<int32_t>(base | r);
            }
            break;
        }
        case DistKind::HeldOutClustered: {
            static constexpr int32_t centers[8] = {
                -1500000000, -400000000, -5000, 0, 100000, 25000000, 900000000, 1900000000
            };
            std::normal_distribution<double> nd(0.0, 5000.0);
            for (size_t i = 0; i < n; ++i) {
                int32_t c = centers[rng() & 7u];
                int64_t val = static_cast<int64_t>(c) + static_cast<int64_t>(nd(rng));
                val = std::clamp<int64_t>(val, INT32_MIN, INT32_MAX);
                v[i] = static_cast<int32_t>(val);
            }
            break;
        }
        case DistKind::HeldOutRunsPlusNoise: {
            const size_t runs = 12;
            const size_t run_len = std::max<size_t>(1, n / runs);
            for (size_t i = 0; i < n; ++i) {
                size_t r = i / run_len;
                size_t off = i % run_len;
                v[i] = (r & 1) ? static_cast<int32_t>(run_len - off) : static_cast<int32_t>(off);
            }
            size_t noise = std::max<size_t>(1, n / 50);
            for (size_t i = 0; i < noise; ++i) {
                size_t idx = rng() % n;
                v[idx] = static_cast<int32_t>(rng());
            }
            break;
        }
    }
    return v;
}

std::vector<int64_t> generate_i64(DistKind kind, size_t n, uint64_t seed) {
    if (kind == DistKind::RandomFull32) {
        std::vector<int64_t> v(n);
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<int64_t> d(INT64_MIN, INT64_MAX);
        for (size_t i = 0; i < n; ++i) v[i] = d(rng);
        return v;
    }
    auto v32 = generate_i32(kind, n, seed);
    std::vector<int64_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<int64_t>(v32[i]) * 1000003LL + static_cast<int64_t>(v32[i] & 0xFFFF);
    }
    return v;
}

std::vector<float> generate_f32(size_t n, bool include_specials, uint64_t seed) {
    std::vector<float> v(n);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> d(-1.0e6f, 1.0e6f);
    for (size_t i = 0; i < n; ++i) v[i] = d(rng);
    if (include_specials && n >= 10) {
        v[0] = -0.0f;
        v[1] = +0.0f;
        v[2] = std::numeric_limits<float>::infinity();
        v[3] = -std::numeric_limits<float>::infinity();
        v[4] = std::numeric_limits<float>::quiet_NaN();
        v[5] = -std::numeric_limits<float>::quiet_NaN();
        v[6] = std::numeric_limits<float>::denorm_min();
        v[7] = -std::numeric_limits<float>::denorm_min();
        v[8] = std::numeric_limits<float>::lowest();
        v[9] = std::numeric_limits<float>::max();
    }
    return v;
}

std::vector<double> generate_f64(size_t n, bool include_specials, uint64_t seed) {
    std::vector<double> v(n);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> d(-1.0e12, 1.0e12);
    for (size_t i = 0; i < n; ++i) v[i] = d(rng);
    if (include_specials && n >= 10) {
        v[0] = -0.0;
        v[1] = +0.0;
        v[2] = std::numeric_limits<double>::infinity();
        v[3] = -std::numeric_limits<double>::infinity();
        v[4] = std::numeric_limits<double>::quiet_NaN();
        v[5] = -std::numeric_limits<double>::quiet_NaN();
        v[6] = std::numeric_limits<double>::denorm_min();
        v[7] = -std::numeric_limits<double>::denorm_min();
        v[8] = std::numeric_limits<double>::lowest();
        v[9] = std::numeric_limits<double>::max();
    }
    return v;
}

std::vector<FixedStr16> generate_fixed_str16(size_t n, uint64_t seed) {
    std::vector<FixedStr16> v(n);
    std::mt19937_64 rng(seed);
    static constexpr char kAlpha[] = "abcdefghijklmnopqrstuvwxyz0123456789";
    for (size_t i = 0; i < n; ++i) {
        uint64_t r1 = rng(), r2 = rng();
        for (int j = 0; j < 8; ++j) {
            v[i].bytes[j]     = kAlpha[(r1 >> (j * 8)) % 36];
            v[i].bytes[j + 8] = kAlpha[(r2 >> (j * 8)) % 36];
        }
    }
    return v;
}

} // namespace datasets
} // namespace singularity
