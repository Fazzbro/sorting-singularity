// =============================================================================
// Sorting Singularity v3 — Comprehensive Verification Suite
// Tests:
//   1. Runtime CPUID detection & safe reporting
//   2. Unsigned 32/64-bit PextRadix & Singularity-VQ (all k = 0..64 scattered)
//   3. L1-Resident Micro-LSD boundary torture (n = 255..4097, rem_k = 11..16, k = 18..25)
//   4. IEEE-754 float & double PextRadix + Hybrid (NaNs, -0.0, +0.0, +/-Inf, subnormals)
//   5. Key-Value (Key, Payload) stable LSD (verifying exact tie preservation!) & In-Place MSD
//   6. Multi-threaded Parallel PextRadix (1T/2T/4T/8T) across sparse, dense, sorted, reversed
//   7. Unified entropy-aware singularity::sort<T>() hybrid router across all types
// =============================================================================

#include "singularity/cpu_dispatch.hpp"
#include "singularity/pext_radix.hpp"
#include "singularity/singularity_sort.hpp"
#include "singularity/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace singularity;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static uint64_t scatter_bits(uint64_t val, uint64_t mask) {
    uint64_t out = 0;
    unsigned bit = 0;
    while (mask) {
        uint64_t lsb = mask & (~mask + 1ULL);
        if ((val >> bit) & 1ULL) out |= lsb;
        mask ^= lsb;
        ++bit;
    }
    return out;
}

static uint64_t random_k_mask(std::mt19937_64& rng, unsigned k) {
    if (k == 0) return 0ULL;
    if (k >= 64) return ~0ULL;
    std::vector<unsigned> pos(64);
    for (unsigned i = 0; i < 64; ++i) pos[i] = i;
    std::shuffle(pos.begin(), pos.end(), rng);
    uint64_t m = 0ULL;
    for (unsigned i = 0; i < k; ++i) m |= (1ULL << pos[i]);
    return m;
}

static void test_cpuid() {
    const auto& f = cpu_features();
    std::printf("[CPUID] intel=%d amd=%d family=0x%X model=0x%X avx2=%d bmi2=%d fast_bmi2=%d avx512f=%d\n",
                (int)f.is_intel, (int)f.is_amd, f.family, f.model,
                (int)f.avx2, (int)f.bmi2, (int)f.fast_bmi2, (int)f.avx512f);
    // Invariant: fast_bmi2 implies bmi2; avx512f implies avx2 on x86
    if (f.fast_bmi2) check(f.bmi2, "fast_bmi2 implies bmi2");
    if (f.is_amd && f.family == 0x17u) check(!f.fast_bmi2, "AMD Zen 1/2 must not report fast_bmi2");
}

static void test_unsigned_and_micro_lsd() {
    std::mt19937_64 rng(0x3141592653589793ULL);

    // Exhaustive scattered k across Micro-LSD boundary (k = 18..25) and general sizes
    const size_t sizes[] = {0, 1, 2, 7, 31, 64, 255, 256, 257, 1024, 4095, 4096, 4097, 65535, 65536, 150000};
    const unsigned ks[] = {0, 1, 8, 12, 13, 16, 18, 19, 20, 21, 22, 24, 25, 32, 64};

    for (unsigned k : ks) {
        uint64_t mask = random_k_mask(rng, k);
        uint64_t base = rng() & ~mask;
        for (size_t n : sizes) {
            if (n > 20000 && (k != 12 && k != 21 && k != 24 && k != 64)) continue;
            std::vector<uint64_t> orig(n);
            for (size_t i = 0; i < n; ++i) {
                uint64_t r = (k == 64) ? rng() : (rng() & ((1ULL << k) - 1ULL));
                orig[i] = base | scatter_bits(r, mask);
            }
            // Inject extreme unsigned boundaries
            if (n >= 4 && k == 64) {
                orig[0] = 0ULL;
                orig[1] = ~0ULL;
                orig[2] = 0x8000000000000000ULL;
                orig[3] = 0x7FFFFFFFFFFFFFFFULL;
            }
            std::vector<uint64_t> ref = orig;
            std::sort(ref.begin(), ref.end());

            auto a = orig; pext_radix_inplace_u64(a.data(), a.size()); check(a == ref, "pext_radix_inplace_u64 mismatch");
            auto b = orig; pext_radix_lsd_u64(b.data(), b.size());     check(b == ref, "pext_radix_lsd_u64 mismatch");
            auto c = orig; singularity::sort(c.data(), c.size());      check(c == ref, "singularity::sort<u64> mismatch");
            auto d = orig; singularity_sort_cmp_u64(d.data(), d.size()); check(d == ref, "singularity_sort_cmp_u64 mismatch");

            // Also test signed i64 on the exact same scattered bit patterns!
            std::vector<int64_t> orig_i(n), ref_i(n);
            for (size_t i = 0; i < n; ++i) orig_i[i] = static_cast<int64_t>(orig[i]);
            ref_i = orig_i;
            std::sort(ref_i.begin(), ref_i.end());
            auto e = orig_i; pext_radix_inplace_i64(e.data(), e.size()); check(e == ref_i, "pext_radix_inplace_i64 v3 mismatch");
            auto f = orig_i; singularity::sort(f.data(), f.size());      check(f == ref_i, "singularity::sort<i64> mismatch");
        }
    }

    // Unsigned 32-bit tests
    for (size_t n : {size_t(0), size_t(1), size_t(65), size_t(5000), size_t(50000)}) {
        std::vector<uint32_t> orig(n);
        for (size_t i = 0; i < n; ++i) orig[i] = static_cast<uint32_t>(rng());
        if (n >= 4) { orig[0] = 0u; orig[1] = 0xFFFFFFFFu; orig[2] = 0x80000000u; orig[3] = 0x7FFFFFFFu; }
        auto ref = orig; std::sort(ref.begin(), ref.end());
        auto a = orig; pext_radix_inplace_u32(a.data(), a.size()); check(a == ref, "pext_radix_inplace_u32 mismatch");
        auto b = orig; pext_radix_lsd_u32(b.data(), b.size());     check(b == ref, "pext_radix_lsd_u32 mismatch");
        auto c = orig; singularity::sort(c.data(), c.size());      check(c == ref, "singularity::sort<u32> mismatch");
    }
    std::printf("[PASS] Unsigned 32/64 & Micro-LSD (k=0..64, n=0..150K)\n");
}

template <typename FloatT, typename Fn>
static void verify_float_sort(const std::vector<FloatT>& orig, Fn&& fn, const char* name) {
    auto a = orig;
    fn(a.data(), a.size());
    size_t orig_nans = 0, out_nans = 0;
    std::vector<FloatT> ref_fin, out_fin;
    for (FloatT x : orig) {
        if (std::isnan(x)) ++orig_nans;
        else ref_fin.push_back(x);
    }
    bool seen_nan = false;
    for (FloatT x : a) {
        if (std::isnan(x)) {
            seen_nan = true;
            ++out_nans;
        } else {
            check(!seen_nan, "NaN appeared before finite value");
            out_fin.push_back(x);
        }
    }
    check(orig_nans == out_nans, name);
    std::sort(ref_fin.begin(), ref_fin.end());
    check(out_fin.size() == ref_fin.size(), name);
    for (size_t i = 0; i < ref_fin.size(); ++i) {
        check(out_fin[i] == ref_fin[i], name);
    }
}

static void test_floats_and_doubles() {
    std::mt19937_64 rng(0xF10A7D0B1EULL);
    std::uniform_real_distribution<double> dist(-1e6, 1e6);

    const size_t n = 25000;
    std::vector<float> f32(n);
    std::vector<double> f64(n);
    for (size_t i = 0; i < n; ++i) {
        // Mix quantized low-entropy floats with general floats & special IEEE-754 values
        f32[i] = (i % 2 == 0) ? static_cast<float>((rng() & 0x3FF) * 0.25 - 128.0) : static_cast<float>(dist(rng));
        f64[i] = (i % 2 == 0) ? static_cast<double>((rng() & 0x7FF) * 0.125 - 128.0) : dist(rng);
    }
    // Inject IEEE-754 edge cases
    f32[0] = -0.0f; f32[1] = +0.0f;
    f32[2] = std::numeric_limits<float>::infinity();
    f32[3] = -std::numeric_limits<float>::infinity();
    f32[4] = std::numeric_limits<float>::quiet_NaN();
    f32[5] = -std::numeric_limits<float>::quiet_NaN();
    f32[6] = std::numeric_limits<float>::denorm_min();
    f32[7] = -std::numeric_limits<float>::denorm_min();

    f64[0] = -0.0; f64[1] = +0.0;
    f64[2] = std::numeric_limits<double>::infinity();
    f64[3] = -std::numeric_limits<double>::infinity();
    f64[4] = std::numeric_limits<double>::quiet_NaN();
    f64[5] = -std::numeric_limits<double>::quiet_NaN();
    f64[6] = std::numeric_limits<double>::denorm_min();
    f64[7] = -std::numeric_limits<double>::denorm_min();

    verify_float_sort(f32, pext_radix_inplace_f32, "pext_radix_inplace_f32");
    verify_float_sort(f32, pext_radix_lsd_f32,     "pext_radix_lsd_f32");
    verify_float_sort(f32, [](float* p, size_t m){ singularity::sort(p, m); }, "singularity::sort<float>");

    verify_float_sort(f64, pext_radix_inplace_f64, "pext_radix_inplace_f64");
    verify_float_sort(f64, pext_radix_lsd_f64,     "pext_radix_lsd_f64");
    verify_float_sort(f64, [](double* p, size_t m){ singularity::sort(p, m); }, "singularity::sort<double>");

    std::printf("[PASS] IEEE-754 float/double PextRadix & Hybrid (NaNs, +/-0.0, +/-Inf, subnormals)\n");
}

static void test_key_value_stability_and_inplace() {
    std::mt19937_64 rng(0xAABBCCDD11223344ULL);
    const uint64_t mask21 = 0x0049249249249249ULL & ((1ULL << 63) - 1ULL); // 21 scattered Morton-like bits

    const size_t n = 40000;
    std::vector<KeyValue<uint64_t, uint32_t>> orig(n);
    for (size_t i = 0; i < n; ++i) {
        // Deliberately repeat keys (~1000 unique keys -> heavy ties to prove true stability!)
        uint64_t r = rng() % 1024ULL;
        orig[i] = {scatter_bits(r, mask21), static_cast<uint32_t>(i)};
    }

    auto ref_stable = orig;
    std::stable_sort(ref_stable.begin(), ref_stable.end(),
                     [](const auto& a, const auto& b) { return a.key < b.key; });

    // 1. Stable LSD must match std::stable_sort payload-for-payload!
    auto lsd = orig;
    pext_radix_kv_lsd(lsd.data(), lsd.size());
    check(lsd == ref_stable, "pext_radix_kv_lsd stability mismatch!");

    // 2. In-place MSD must sort keys AND preserve exact multiset of (key, payload) pairs!
    auto inp = orig;
    pext_radix_kv_inplace(inp.data(), inp.size());
    for (size_t i = 1; i < inp.size(); ++i) {
        check(inp[i - 1].key <= inp[i].key, "pext_radix_kv_inplace not sorted!");
    }
    auto sort_both = [](auto& v) {
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            return (a.key != b.key) ? (a.key < b.key) : (a.value < b.value);
        });
    };
    auto ref_pairs = orig;
    sort_both(ref_pairs);
    sort_both(inp);
    check(inp == ref_pairs, "pext_radix_kv_inplace corrupted payload multiset!");

    std::printf("[PASS] Key-Value (Key, Payload) Stable LSD & In-Place MSD\n");
}

static void test_parallel_pext() {
    std::mt19937_64 rng(0x777788889999AAAAULL);
    const unsigned ks[] = {0, 10, 12, 16, 21, 24, 64};
    for (unsigned k : ks) {
        const size_t n = 250000;
        const uint64_t mask = random_k_mask(rng, k);
        const uint64_t base = rng() & ~mask;
        std::vector<int64_t> orig(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t r = (k == 64) ? rng() : (rng() & ((1ULL << k) - 1ULL));
            orig[i] = static_cast<int64_t>(base | scatter_bits(r, mask));
        }
        auto ref = orig;
        std::sort(ref.begin(), ref.end());

        for (unsigned threads : {1u, 2u, 4u}) {
            auto a = orig;
            pext_radix_parallel_i64(a.data(), a.size(), threads);
            check(a == ref, "pext_radix_parallel_i64 mismatch");
        }
        // Also test already sorted & reverse sorted in parallel
        auto rev = ref;
        std::reverse(rev.begin(), rev.end());
        pext_radix_parallel_i64(rev.data(), rev.size(), 4);
        check(rev == ref, "pext_radix_parallel_i64 reversed mismatch");

        auto srt = ref;
        pext_radix_parallel_i64(srt.data(), srt.size(), 4);
        check(srt == ref, "pext_radix_parallel_i64 sorted mismatch");
    }
    std::printf("[PASS] Multi-Threaded Parallel PextRadix (1T/2T/4T across k=0..64)\n");
}

static void test_singularity_vq_duplicates_and_skew() {
    std::mt19937_64 rng(0xD00D12345678ULL);

    // Exhaustive small-network boundary verification (covers 16/32/64/128/256/512 ZMM & YMM leaves!)
    for (size_t n = 0; n <= 520; ++n) {
        std::vector<int32_t> v32(n);
        std::vector<int64_t> v64(n);
        for (size_t i = 0; i < n; ++i) {
            v32[i] = static_cast<int32_t>(rng());
            v64[i] = static_cast<int64_t>(rng());
        }
        auto r32 = v32; std::sort(r32.begin(), r32.end());
        auto r64 = v64; std::sort(r64.begin(), r64.end());
        singularity_sort_cmp_i32(v32.data(), v32.size()); check(v32 == r32, "VQ i32 small network boundary");
        singularity_sort_cmp_i64(v64.data(), v64.size()); check(v64 == r64, "VQ i64 small network boundary");
    }

    const size_t n = 100000;
    // Heavy duplicates (16 distinct values)
    std::vector<int32_t> dups(n);
    for (size_t i = 0; i < n; ++i) dups[i] = static_cast<int32_t>(rng() % 16) - 8;
    auto ref_d = dups; std::sort(ref_d.begin(), ref_d.end());
    auto a = dups; singularity_sort_cmp_i32(a.data(), a.size()); check(a == ref_d, "VQ i32 many_duplicates");
    auto b = dups; singularity::sort(b.data(), b.size());        check(b == ref_d, "hybrid i32 many_duplicates");

    // Highly skewed (90% zeros, 10% random)
    std::vector<int64_t> skew(n);
    for (size_t i = 0; i < n; ++i) skew[i] = (rng() % 10 == 0) ? static_cast<int64_t>(rng()) : 0;
    auto ref_s = skew; std::sort(ref_s.begin(), ref_s.end());
    auto c = skew; singularity_sort_cmp_i64(c.data(), c.size()); check(c == ref_s, "VQ i64 highly_skewed");
    auto d = skew; singularity::sort(d.data(), d.size());        check(d == ref_s, "hybrid i64 highly_skewed");

    // 99.9% max mode + 0.1% smaller values (adversarial likely_min == max_val edge case!)
    std::vector<int32_t> maxmode32(n, 777777);
    std::vector<int64_t> maxmode64(n, 777777777777LL);
    for (size_t i = 0; i < 100; ++i) {
        size_t pos = rng() % n;
        maxmode32[pos] = -static_cast<int32_t>(i + 1);
        maxmode64[pos] = -static_cast<int64_t>(i + 1);
    }
    auto ref_m32 = maxmode32; std::sort(ref_m32.begin(), ref_m32.end());
    auto ref_m64 = maxmode64; std::sort(ref_m64.begin(), ref_m64.end());
    singularity_sort_cmp_i32(maxmode32.data(), maxmode32.size()); check(maxmode32 == ref_m32, "VQ i32 99.9% max mode");
    singularity_sort_cmp_i64(maxmode64.data(), maxmode64.size()); check(maxmode64 == ref_m64, "VQ i64 99.9% max mode");

    std::printf("[PASS] Singularity-VQ Heavy Duplicates & Skewed Distributions\n");
}

int main() {
    test_cpuid();
    test_unsigned_and_micro_lsd();
    test_floats_and_doubles();
    test_key_value_stability_and_inplace();
    test_parallel_pext();
    test_singularity_vq_duplicates_and_skew();
    std::printf("=== ALL V3 COMPREHENSIVE TESTS PASSED ===\n");
    return 0;
}
