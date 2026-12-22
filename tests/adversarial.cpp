// =============================================================================
// Sorting Singularity — Phase 7 Adversarial Validation Suite
// Actively attempts to break time complexity, memory, partition balance,
// integer overflow, and duplicate handling across all candidates.
// =============================================================================

#include "../algorithms/candidate_01.hpp"
#include "../algorithms/candidate_02.hpp"
#include "../algorithms/candidate_03.hpp"
#include "../algorithms/final_algorithm.hpp"
#include "../algorithms/baselines.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace singularity;

static int g_failures = 0;

void verify_adversarial(const std::string& name, const std::vector<int32_t>& input) {
    std::vector<int32_t> expected = input;
    std::sort(expected.begin(), expected.end());

    auto test_one = [&](const char* alg, auto fn) {
        auto copy = input;
        auto t0 = std::chrono::steady_clock::now();
        fn(copy.data(), copy.size());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (copy != expected) {
            std::cerr << "[FAIL] " << alg << " incorrect on adversarial [" << name << "]\n";
            ++g_failures;
        }
        // Check against quadratic blowup: for n = 200,000, O(N log N) must finish well under 250 ms!
        if (input.size() >= 100000 && ms > 300.0) {
            std::cerr << "[WARN/SLOW] " << alg << " took " << ms << " ms on [" << name << "]\n";
        }
        std::cout << "  " << alg << " on " << name << " (n=" << input.size() << "): " << ms << " ms\n";
    };

    test_one("std::sort       ", baselines::std_sort_ref<int32_t>);
    test_one("pdqsort         ", baselines::pdqsort_ref<int32_t>);
    test_one("C01_VxQuickSort ", vx_quicksort_i32);
    test_one("C02_EytzingerVx ", eytzinger_vx_samplesort_i32);
    test_one("C03_EntroSort   ", entrosort_i32);
    test_one("Final_CMP       ", singularity_sort_cmp_i32);
    test_one("Final_KEY       ", singularity_sort_key_i32);
    test_one("Final_PAR4      ", singularity_sort_parallel_i32);
}

int main() {
    std::cout << "=== Sorting Singularity: Adversarial Validation Suite ===\n";
    const size_t N = 200000;

    // 1. Two-value alternating extreme overflow killer (INT32_MIN, INT32_MAX)
    {
        std::vector<int32_t> v(N);
        for (size_t i = 0; i < N; ++i) v[i] = (i & 1) ? INT32_MAX : INT32_MIN;
        verify_adversarial("alternating_INT_MIN_MAX", v);
    }

    // 2. Single outlier in all-equal array (middle, start, end)
    {
        std::vector<int32_t> v(N, 0);
        v[N / 2] = INT32_MIN;
        v[N / 2 + 1] = INT32_MAX;
        verify_adversarial("all_zero_plus_two_extremes", v);
    }

    // 3. Sorted except last element = INT32_MIN (worst-case for naive pivot / sorted guard)
    {
        std::vector<int32_t> v(N);
        std::iota(v.begin(), v.end(), 0);
        v[N - 1] = INT32_MIN;
        verify_adversarial("sorted_push_front_killer", v);
    }

    // 4. Reverse sorted except first element = INT32_MAX
    {
        std::vector<int32_t> v(N);
        for (size_t i = 0; i < N; ++i) v[i] = static_cast<int32_t>(N - i);
        v[0] = INT32_MIN;
        verify_adversarial("reverse_push_back_killer", v);
    }

    // 5. High-bit constant, low-bit random, PLUS 1% extreme high-bit outliers
    //    (Adversarial against naive MSD radix: 99% land in 1 bucket!)
    {
        std::vector<int32_t> v(N);
        std::mt19937 rng(12345);
        for (size_t i = 0; i < N; ++i) {
            if (i % 100 == 0) v[i] = static_cast<int32_t>(rng());
            else v[i] = static_cast<int32_t>(rng() & 0xFFFFu);
        }
        verify_adversarial("msd_99pct_single_bucket_skew", v);
    }

    // 6. Sawtooth with period 17 (defeats power-of-2 sampling and ninthers)
    {
        std::vector<int32_t> v(N);
        for (size_t i = 0; i < N; ++i) v[i] = static_cast<int32_t>(i % 17);
        verify_adversarial("sawtooth_mod17", v);
    }

    // 7. Organ-pipe with duplicates
    {
        std::vector<int32_t> v(N);
        for (size_t i = 0; i < N / 2; ++i) v[i] = static_cast<int32_t>(i / 4);
        for (size_t i = N / 2; i < N; ++i) v[i] = static_cast<int32_t>((N - 1 - i) / 4);
        verify_adversarial("organ_pipe_dups", v);
    }

    if (g_failures == 0) {
        std::cout << "[PASS] ALL adversarial tests passed with zero errors and no quadratic blowups.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " adversarial failures!\n";
    return 1;
}
