// =============================================================================
// Sorting Singularity — Randomized Differential Stress Testing Suite
// Runs 1,000 randomized differential trials across random sizes, bit-widths,
// skews, and seeds comparing all candidates against std::sort.
// =============================================================================

#include "../algorithms/candidate_01.hpp"
#include "../algorithms/candidate_02.hpp"
#include "../algorithms/candidate_03.hpp"
#include "../algorithms/final_algorithm.hpp"
#include "../algorithms/baselines.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace singularity;

int main() {
    std::cout << "=== Sorting Singularity: Randomized Differential Stress Test (1,000 trials) ===\n";
    std::mt19937_64 rng(0x20261222ULL);
    int failures = 0;

    for (int trial = 0; trial < 1000; ++trial) {
        // Pick random size across micro (0..256), medium (257..5000), and larger (5001..100000)
        size_t n;
        int mode = trial % 10;
        if (mode < 5)      n = static_cast<size_t>(rng() % 257);
        else if (mode < 9) n = static_cast<size_t>(257 + (rng() % 5000));
        else               n = static_cast<size_t>(5001 + (rng() % 90000));

        std::vector<int32_t> data(n);
        int bit_mode = (trial / 10) % 6;
        if (bit_mode == 0) {
            for (size_t i = 0; i < n; ++i) data[i] = static_cast<int32_t>(rng());
        } else if (bit_mode == 1) {
            int32_t span = static_cast<int32_t>(1 + (rng() % 2048));
            int32_t offset = static_cast<int32_t>(rng());
            for (size_t i = 0; i < n; ++i) data[i] = offset + static_cast<int32_t>(rng() % span);
        } else if (bit_mode == 2) {
            // Random sparse bitmask (1..14 bits)
            uint32_t mask = 0;
            int k = 1 + static_cast<int>(rng() % 14);
            for (int b = 0; b < k; ++b) mask |= (1u << (rng() % 32));
            uint32_t base = static_cast<uint32_t>(rng()) & ~mask;
            for (size_t i = 0; i < n; ++i) data[i] = static_cast<int32_t>(base | (static_cast<uint32_t>(rng()) & mask));
        } else if (bit_mode == 3) {
            // Mostly sorted with random perturbations
            for (size_t i = 0; i < n; ++i) data[i] = static_cast<int32_t>(i);
            for (size_t s = 0; s < n / 20; ++s) std::swap(data[rng() % n], data[rng() % n]);
        } else if (bit_mode == 4) {
            // Heavy duplicates (2..5 values)
            int k = 2 + static_cast<int>(rng() % 4);
            int32_t palette[5];
            for (int j = 0; j < k; ++j) palette[j] = static_cast<int32_t>(rng());
            for (size_t i = 0; i < n; ++i) data[i] = palette[rng() % k];
        } else {
            // Extreme values mixed with random
            for (size_t i = 0; i < n; ++i) {
                uint64_t r = rng() % 10;
                if (r == 0) data[i] = INT32_MIN;
                else if (r == 1) data[i] = INT32_MAX;
                else data[i] = static_cast<int32_t>(rng());
            }
        }

        std::vector<int32_t> expected = data;
        std::sort(expected.begin(), expected.end());

        auto check = [&](const char* name, auto fn) {
            auto copy = data;
            fn(copy.data(), copy.size());
            if (copy != expected) {
                std::cerr << "[FAIL] Trial " << trial << " (n=" << n << ", bit_mode=" << bit_mode
                          << ") failed for " << name << "\n";
                ++failures;
            }
        };

        check("C01_VxQuickSort", vx_quicksort_i32);
        check("C02_EytzingerVx", eytzinger_vx_samplesort_i32);
        check("C03_EntroSort",   entrosort_i32);
        check("Final_CMP",       singularity_sort_cmp_i32);
        check("Final_KEY",       singularity_sort_key_i32);
        check("Final_PAR4",      singularity_sort_parallel_i32);
        check("pdqsort",         baselines::pdqsort_ref<int32_t>);
        check("TimSort",         baselines::timsort_ref<int32_t>);
        check("LSDRadix",        baselines::lsd_radix_i32_ref);
        check("MSDSkaSort",      baselines::msd_ska_i32_ref);

        if (failures > 10) break;
    }

    if (failures == 0) {
        std::cout << "[PASS] 1,000 randomized differential trials x 10 algorithms = 10,000 runs PASSED.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << failures << " stress-test failures!\n";
    return 1;
}
