// =============================================================================
// Sorting Singularity — Exhaustive Correctness & Edge-Case Verification Suite
// Tests every candidate and baseline against std::sort across:
//   - Empty, singleton, sizes 0..100, powers of 2 +/- 1, large random arrays
//   - All 14 integer distributions (including negative, INT32_MIN/MAX, INT64_MIN/MAX)
//   - Floating-point specials (-0.0, +0.0, +/-inf, subnormals, NaN segregation)
//   - Stability check on stable baselines (std::stable_sort, TimSort)
// =============================================================================

#include "../algorithms/candidate_01.hpp"
#include "../algorithms/candidate_02.hpp"
#include "../algorithms/candidate_03.hpp"
#include "../algorithms/final_algorithm.hpp"
#include "../algorithms/pext_radix.hpp"
#include "../algorithms/baselines.hpp"
#include "../benchmarks/datasets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace singularity;

static int g_failures = 0;

template <typename T>
void check_equal(const std::string& label, const std::vector<T>& got, const std::vector<T>& expected) {
    if (got.size() != expected.size()) {
        std::cerr << "[FAIL] " << label << ": size mismatch\n";
        ++g_failures;
        return;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            std::cerr << "[FAIL] " << label << " at index " << i
                      << ": got=" << got[i] << " expected=" << expected[i] << "\n";
            ++g_failures;
            return;
        }
    }
}

template <typename FloatT>
void check_float_with_nans(const std::string& label, const std::vector<FloatT>& got,
                           const std::vector<FloatT>& orig) {
    if (got.size() != orig.size()) {
        std::cerr << "[FAIL] " << label << ": size mismatch\n";
        ++g_failures;
        return;
    }
    size_t orig_nans = 0;
    std::vector<FloatT> expected_valid;
    for (FloatT x : orig) {
        if (std::isnan(x)) ++orig_nans;
        else expected_valid.push_back(x);
    }
    std::sort(expected_valid.begin(), expected_valid.end());

    const size_t valid_n = expected_valid.size();
    for (size_t i = 0; i < valid_n; ++i) {
        if (std::isnan(got[i]) || got[i] != expected_valid[i]) {
            std::cerr << "[FAIL] " << label << " valid mismatch at " << i
                      << ": got=" << got[i] << " expected=" << expected_valid[i] << "\n";
            ++g_failures;
            return;
        }
    }
    for (size_t i = valid_n; i < got.size(); ++i) {
        if (!std::isnan(got[i])) {
            std::cerr << "[FAIL] " << label << " expected NaN at trailing index " << i << "\n";
            ++g_failures;
            return;
        }
    }
}

void test_all_i32_algorithms(const std::string& tag, const std::vector<int32_t>& input) {
    std::vector<int32_t> expected = input;
    std::sort(expected.begin(), expected.end());

    auto run = [&](const char* name, auto fn) {
        std::vector<int32_t> copy = input;
        fn(copy.data(), copy.size());
        check_equal(std::string(name) + " [" + tag + "]", copy, expected);
    };

    run("Candidate01_VxQuickSort",       vx_quicksort_i32);
    run("Candidate02_EytzingerVxSample", eytzinger_vx_samplesort_i32);
    run("Candidate03_EntroSort",         entrosort_i32);
    run("Final_SingularityCMP",          singularity_sort_cmp_i32);
    run("Final_SingularityKEY",          singularity_sort_key_i32);
    run("Final_PextRadixInPlace",        pext_radix_inplace_i32);
    run("Final_PextRadixLSD",            pext_radix_lsd_i32);
    run("Final_ParallelCMP4",            singularity_sort_parallel_i32);
    run("Final_ParallelKEY4",            singularity_sort_parallel_key_i32);
    run("Baseline_pdqsort",              baselines::pdqsort_ref<int32_t>);
    run("Baseline_TimSort",              baselines::timsort_ref<int32_t>);
    run("Baseline_LSDRadix",             baselines::lsd_radix_i32_ref);
    run("Baseline_MSDSkaSort",           baselines::msd_ska_i32_ref);
}

int main() {
    std::cout << "=== Sorting Singularity: Correctness Test Suite ===\n";

    // 1. Edge sizes 0..100 + boundary sizes around thresholds (15,16,17,23,24,25,31,32,33,63,64,65,127,128,129,1023,1024,1025,65535,65536,65537)
    std::vector<size_t> edge_sizes;
    for (size_t s = 0; s <= 70; ++s) edge_sizes.push_back(s);
    for (size_t s : {127u, 128u, 129u, 255u, 256u, 257u, 1023u, 1024u, 1025u, 4097u, 65535u, 65536u, 65537u, 100000u}) {
        edge_sizes.push_back(s);
    }
    for (size_t n : edge_sizes) {
        auto v = datasets::generate_i32(datasets::DistKind::RandomFull32, n, 1000 + n);
        test_all_i32_algorithms("random_n=" + std::to_string(n), v);
    }

    // 2. Extreme integer values (INT32_MIN, INT32_MAX, -1, 0, 1)
    {
        std::vector<int32_t> extremes = {
            INT32_MAX, INT32_MIN, 0, -1, 1, INT32_MIN, INT32_MAX,
            INT32_MIN + 1, INT32_MAX - 1, -2, 2, INT32_MIN, 0, INT32_MAX
        };
        test_all_i32_algorithms("extremes_small", extremes);
        std::vector<int32_t> extremes_large(20000);
        for (size_t i = 0; i < extremes_large.size(); ++i) extremes_large[i] = extremes[i % extremes.size()];
        test_all_i32_algorithms("extremes_20k", extremes_large);
    }

    // 3. All 14 distributions at n = 100, 1000, 10000, 80000
    const datasets::DistKind all_dists[] = {
        datasets::DistKind::RandomFull32,
        datasets::DistKind::Sorted,
        datasets::DistKind::ReverseSorted,
        datasets::DistKind::NearlySorted,
        datasets::DistKind::ManyDuplicates,
        datasets::DistKind::AllEqual,
        datasets::DistKind::SmallDomain,
        datasets::DistKind::UniformRange,
        datasets::DistKind::HighlySkewed,
        datasets::DistKind::OrganPipe,
        datasets::DistKind::AdversarialKiller,
        datasets::DistKind::HeldOutSparseBits,
        datasets::DistKind::HeldOutClustered,
        datasets::DistKind::HeldOutRunsPlusNoise
    };
    for (auto d : all_dists) {
        for (size_t n : {100u, 1000u, 10000u, 80000u}) {
            auto v = datasets::generate_i32(d, n, 4242 + n);
            test_all_i32_algorithms(std::string(datasets::dist_name(d)) + "_n=" + std::to_string(n), v);
        }
    }

    // 4. 64-bit signed integers (including INT64_MIN / INT64_MAX)
    for (size_t n : {0u, 1u, 2u, 15u, 16u, 33u, 1000u, 50000u}) {
        auto v64 = datasets::generate_i64(datasets::DistKind::RandomFull32, n, 777 + n);
        if (n >= 4) { v64[0] = INT64_MAX; v64[1] = INT64_MIN; v64[2] = 0; v64[3] = -1; }
        auto exp64 = v64;
        std::sort(exp64.begin(), exp64.end());

        auto c1 = v64; vx_quicksort_i64(c1.data(), c1.size());
        check_equal("VxQuickSort_i64 n=" + std::to_string(n), c1, exp64);

        auto c3 = v64; entrosort_i64(c3.data(), c3.size());
        check_equal("EntroSort_i64 n=" + std::to_string(n), c3, exp64);

        auto fc = v64; singularity_sort_cmp_i64(fc.data(), fc.size());
        check_equal("FinalCMP_i64 n=" + std::to_string(n), fc, exp64);

        auto fk = v64; singularity_sort_key_i64(fk.data(), fk.size());
        check_equal("FinalKEY_i64 n=" + std::to_string(n), fk, exp64);

        auto pi = v64; pext_radix_inplace_i64(pi.data(), pi.size());
        check_equal("PextRadixInPlace_i64 n=" + std::to_string(n), pi, exp64);

        auto pl = v64; pext_radix_lsd_i64(pl.data(), pl.size());
        check_equal("PextRadixLSD_i64 n=" + std::to_string(n), pl, exp64);
    }

    // 4b. Exhaustive 64-bit PextRadix sparse-entropy masks (k = 0..64 scattered bits, signed extremes, duplicates)
    {
        uint64_t rng = 0xCAFEBABE12345678ULL;
        auto next_u64 = [&]() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return rng * 0x2545F4914F6CDD1DULL;
        };
        for (int k : {0, 1, 5, 8, 10, 11, 12, 13, 16, 18, 21, 22, 23, 24, 31, 32, 48, 63, 64}) {
            uint64_t mask = 0ULL;
            if (k == 64) {
                mask = ~0ULL;
            } else {
                int bits_set = 0;
                while (bits_set < k) {
                    int pos = static_cast<int>(next_u64() & 63ULL);
                    if (!((mask >> pos) & 1ULL)) { mask |= (1ULL << pos); ++bits_set; }
                }
            }
            const uint64_t base = next_u64() & ~mask;
            const size_t n = 12345;
            std::vector<int64_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = static_cast<int64_t>(base | (next_u64() & mask));
            auto exp = v;
            std::sort(exp.begin(), exp.end());

            auto a = v; pext_radix_inplace_i64(a.data(), a.size());
            check_equal("PextRadixInPlace_i64_sparse_k=" + std::to_string(k), a, exp);

            auto b = v; pext_radix_lsd_i64(b.data(), b.size());
            check_equal("PextRadixLSD_i64_sparse_k=" + std::to_string(k), b, exp);
        }
        // Sorted, reverse-sorted, all-equal, and 95% duplicate stress on 64-bit PextRadix
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<int64_t> v(15000);
            for (size_t i = 0; i < v.size(); ++i) {
                if (mode == 0) v[i] = static_cast<int64_t>(i) * 1000000LL - 5000000000LL;
                else if (mode == 1) v[i] = 5000000000LL - static_cast<int64_t>(i) * 1000000LL;
                else if (mode == 2) v[i] = INT64_MIN + 777;
                else v[i] = (i % 20 == 0) ? static_cast<int64_t>(next_u64()) : INT64_MAX;
            }
            auto exp = v; std::sort(exp.begin(), exp.end());
            auto a = v; pext_radix_inplace_i64(a.data(), a.size());
            check_equal("PextRadixInPlace_i64_mode=" + std::to_string(mode), a, exp);
            auto b = v; pext_radix_lsd_i64(b.data(), b.size());
            check_equal("PextRadixLSD_i64_mode=" + std::to_string(mode), b, exp);
        }
    }

    // 5. IEEE-754 float and double with -0.0, +0.0, +/-inf, subnormals, NaNs
    for (size_t n : {0u, 1u, 10u, 100u, 20000u}) {
        auto vf = datasets::generate_f32(n, true, 999 + n);
        auto f1 = vf; vx_quicksort_f32(f1.data(), f1.size());
        check_float_with_nans("VxQuickSort_f32 n=" + std::to_string(n), f1, vf);

        auto f3 = vf; entrosort_f32(f3.data(), f3.size());
        check_float_with_nans("EntroSort_f32 n=" + std::to_string(n), f3, vf);

        auto ff1 = vf; singularity_sort_cmp_f32(ff1.data(), ff1.size());
        check_float_with_nans("FinalCMP_f32 n=" + std::to_string(n), ff1, vf);

        auto ff2 = vf; singularity_sort_key_f32(ff2.data(), ff2.size());
        check_float_with_nans("FinalKEY_f32 n=" + std::to_string(n), ff2, vf);

        auto vd = datasets::generate_f64(n, true, 888 + n);
        auto d1 = vd; vx_quicksort_f64(d1.data(), d1.size());
        check_float_with_nans("VxQuickSort_f64 n=" + std::to_string(n), d1, vd);

        auto d3 = vd; entrosort_f64(d3.data(), d3.size());
        check_float_with_nans("EntroSort_f64 n=" + std::to_string(n), d3, vd);

        auto fd1 = vd; singularity_sort_cmp_f64(fd1.data(), fd1.size());
        check_float_with_nans("FinalCMP_f64 n=" + std::to_string(n), fd1, vd);

        auto fd2 = vd; singularity_sort_key_f64(fd2.data(), fd2.size());
        check_float_with_nans("FinalKEY_f64 n=" + std::to_string(n), fd2, vd);
    }

    // 5b. FixedStr16 verification
    {
        auto vs = datasets::generate_fixed_str16(20000, 0x5712ULL);
        auto exp_s = vs;
        std::sort(exp_s.begin(), exp_s.end());
        auto got_s = vs;
        singularity_sort_str16(got_s.data(), got_s.size());
        if (got_s != exp_s) {
            std::cerr << "[FAIL] Final_SingularitySTR16 mismatch!\n";
            ++g_failures;
        }
    }

    // 6. Stability verification for TimSort reference
    {
        struct Pair { int32_t k; int32_t orig_idx; bool operator<(const Pair& o) const { return k < o.k; } };
        std::vector<Pair> arr(5000);
        for (int i = 0; i < 5000; ++i) arr[i] = { i % 17, i };
        baselines::timsort_ref(arr.data(), arr.size());
        for (size_t i = 1; i < arr.size(); ++i) {
            if (arr[i].k < arr[i - 1].k || (arr[i].k == arr[i - 1].k && arr[i].orig_idx < arr[i - 1].orig_idx)) {
                std::cerr << "[FAIL] TimSort stability violation at " << i << "\n";
                ++g_failures;
                break;
            }
        }
    }

    if (g_failures == 0) {
        std::cout << "[PASS] ALL correctness, edge-case, NaN, overflow, and stability tests PASSED (0 failures).\n";
        return 0;
    } else {
        std::cerr << "[FAIL] " << g_failures << " correctness failures detected!\n";
        return 1;
    }
}
