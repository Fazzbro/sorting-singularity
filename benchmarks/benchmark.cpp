// =============================================================================
// Sorting Singularity — Rigorous Experimental Benchmark Laboratory (Phase 5)
// Measures:
//   - Median latency (ms), IQR dispersion (ms), Cycles/element (__rdtsc),
//     Throughput (ME/s), Auxiliary memory footprint, and instrumented
//     comparison/move counts.
//   - Strict apples-to-apples separation:
//       Tier 1: Pure Comparison-Based (std::sort, std::stable_sort, pdqsort,
//               TimSort, C01_VxQuickSort, C02_EytzingerVx, Final_CMP)
//       Tier 2: Key-Aware / Non-Comparison (LSDRadix, MSDSkaSort,
//               C03_EntroSort, Final_KEY)
//       Tier 3: Multi-type (int64_t, float, double, FixedStr16) & Scaling to 10^8
// =============================================================================

#include "../algorithms/candidate_01.hpp"
#include "../algorithms/candidate_02.hpp"
#include "../algorithms/candidate_03.hpp"
#include "../algorithms/baselines.hpp"
#include "datasets.hpp"

#ifdef SINGULARITY_INCLUDE_FINAL
#include "../algorithms/final_algorithm.hpp"
#endif

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace singularity;

struct BenchStats {
    double median_ms;
    double iqr_ms;
    double min_ms;
    double cycles_per_elem;
    double me_per_sec;
    bool ok;
};

template <typename T, typename SortFn>
BenchStats run_benchmark(const std::vector<T>& orig, SortFn&& fn, int warmups, int repeats) {
    const size_t n = orig.size();
    std::vector<T> work(n);

    // Reference checksum (XOR + sum) to verify multiset preservation cheaply
    uint64_t orig_sum = 0;
    if constexpr (std::is_integral_v<T>) {
        for (size_t i = 0; i < n; ++i) orig_sum += static_cast<uint64_t>(orig[i]);
    }

    for (int w = 0; w < warmups; ++w) {
        std::memcpy(work.data(), orig.data(), n * sizeof(T));
        fn(work.data(), n);
    }

    std::vector<double> times_ms;
    std::vector<double> cpe_list;
    times_ms.reserve(repeats);
    cpe_list.reserve(repeats);
    bool all_ok = true;

    for (int r = 0; r < repeats; ++r) {
        std::memcpy(work.data(), orig.data(), n * sizeof(T));

        unsigned int aux_tsc = 0;
        uint64_t c0 = __rdtscp(&aux_tsc);
        auto t0 = std::chrono::steady_clock::now();

        fn(work.data(), n);

        auto t1 = std::chrono::steady_clock::now();
        uint64_t c1 = __rdtscp(&aux_tsc);

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times_ms.push_back(ms);
        cpe_list.push_back(n > 0 ? static_cast<double>(c1 - c0) / static_cast<double>(n) : 0.0);

        if (r == 0) {
            if (!std::is_sorted(work.begin(), work.end())) all_ok = false;
            if constexpr (std::is_integral_v<T>) {
                uint64_t s = 0;
                for (size_t i = 0; i < n; ++i) s += static_cast<uint64_t>(work[i]);
                if (s != orig_sum) all_ok = false;
            }
        }
    }

    std::sort(times_ms.begin(), times_ms.end());
    std::sort(cpe_list.begin(), cpe_list.end());

    const size_t m = times_ms.size();
    double med = (m & 1) ? times_ms[m / 2] : 0.5 * (times_ms[m / 2 - 1] + times_ms[m / 2]);
    double q25 = times_ms[m / 4];
    double q75 = times_ms[(3 * m) / 4];
    double cpe = (m & 1) ? cpe_list[m / 2] : 0.5 * (cpe_list[m / 2 - 1] + cpe_list[m / 2]);
    double meps = (med > 0.0) ? (static_cast<double>(n) / (med * 1000.0)) : 0.0;

    return {med, q75 - q25, times_ms.front(), cpe, meps, all_ok};
}

// Instrumented comparison/move counter for algorithmic complexity diagnostics
struct TrackedInt32 {
    int32_t v;
    static inline uint64_t comparisons = 0;
    static inline uint64_t moves = 0;
    static void reset() { comparisons = 0; moves = 0; }
    TrackedInt32() noexcept : v(0) {}
    explicit TrackedInt32(int32_t x) noexcept : v(x) {}
    TrackedInt32(const TrackedInt32& o) noexcept : v(o.v) { ++moves; }
    TrackedInt32(TrackedInt32&& o) noexcept : v(o.v) { ++moves; }
    TrackedInt32& operator=(const TrackedInt32& o) noexcept { v = o.v; ++moves; return *this; }
    TrackedInt32& operator=(TrackedInt32&& o) noexcept { v = o.v; ++moves; return *this; }
    bool operator<(const TrackedInt32& o) const noexcept { ++comparisons; return v < o.v; }
};

struct AlgoEntry {
    std::string name;
    std::string tier; // "CMP" or "KEY"
    std::string aux_space;
    void (*fn)(int32_t*, size_t);
};

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "phase5_initial";
    std::string csv_path = (argc > 2) ? argv[2] : "benchmarks/results/initial_results.csv";

    std::vector<AlgoEntry> algos = {
        {"std::sort",          "CMP", "O(log N)", baselines::std_sort_ref<int32_t>},
        {"std::stable_sort",   "CMP", "O(N)",     baselines::std_stable_sort_ref<int32_t>},
        {"pdqsort",            "CMP", "O(log N)", baselines::pdqsort_ref<int32_t>},
        {"TimSort",            "CMP", "O(N)",     baselines::timsort_ref<int32_t>},
        {"C01_VxQuickSort",    "CMP", "O(log N)", vx_quicksort_i32},
        {"C02_EytzingerVx",    "CMP", "O(N)",     eytzinger_vx_samplesort_i32},
        {"LSDRadix_11bit",     "KEY", "O(N)",     baselines::lsd_radix_i32_ref},
        {"MSDSkaSort",         "KEY", "O(1)",     baselines::msd_ska_i32_ref},
        {"C03_EntroSort",      "KEY", "O(1)",     entrosort_i32},
    };

#ifdef SINGULARITY_INCLUDE_FINAL
    algos.push_back({"Final_SingularityCMP", "CMP", "O(log N)", singularity_sort_cmp_i32});
    algos.push_back({"Final_SingularityKEY", "KEY", "O(1)",     singularity_sort_key_i32});
    algos.push_back({"Final_ParallelCMP_4T", "PAR", "O(N)",     singularity_sort_parallel_i32});
    algos.push_back({"Final_ParallelKEY_4T", "PAR", "O(N)",     singularity_sort_parallel_key_i32});
#endif

    std::ofstream csv(csv_path);
    csv << "mode,type,distribution,n,tier,algorithm,aux_space,median_ms,iqr_ms,min_ms,cycles_per_elem,me_per_sec,verified\n";

    std::cout << "=== Sorting Singularity Benchmark Lab [" << mode << "] ===\n";

    // -------------------------------------------------------------------------
    // PART A: Distribution Matrix at N = 1,000,000 (int32_t) across all 14 dists
    // -------------------------------------------------------------------------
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

    const size_t N_dist = 1000000;
    std::cout << "\n--- Part A: 14 Distributions at N = " << N_dist << " (int32_t) ---\n";
    for (auto dist : all_dists) {
        auto data = datasets::generate_i32(dist, N_dist, 0xA1B2C3D4ULL);
        std::cout << "\n[" << datasets::dist_name(dist) << ", N=" << N_dist << "]\n";
        for (const auto& a : algos) {
            auto st = run_benchmark(data, a.fn, 1, 7);
            std::cout << "  " << std::left << std::setw(22) << a.name
                      << " (" << a.tier << ") : "
                      << std::right << std::fixed << std::setprecision(3) << std::setw(8) << st.median_ms << " ms"
                      << "  (IQR " << std::setw(6) << st.iqr_ms << ")"
                      << "  | " << std::setprecision(1) << std::setw(6) << st.cycles_per_elem << " cyc/el"
                      << "  | " << std::setw(7) << st.me_per_sec << " ME/s"
                      << (st.ok ? "" : " [BAD!]") << "\n";
            csv << mode << ",int32," << datasets::dist_name(dist) << "," << N_dist << ","
                << a.tier << "," << a.name << "," << a.aux_space << ","
                << std::fixed << std::setprecision(6) << st.median_ms << "," << st.iqr_ms << ","
                << st.min_ms << "," << st.cycles_per_elem << "," << st.me_per_sec << ","
                << (st.ok ? 1 : 0) << "\n";
        }
    }

    // -------------------------------------------------------------------------
    // PART B: Scaling Sweep from N = 100 to N = 100,000,000 (RandomFull32)
    // -------------------------------------------------------------------------
    const size_t sizes[] = {100, 1000, 10000, 100000, 1000000, 10000000, 100000000};
    std::cout << "\n--- Part B: Scaling Sweep (N = 10^2 .. 10^8, random_full32) ---\n";
    for (size_t n : sizes) {
        if (mode == "fast" && n >= 100000000) continue;
        int warmups = (n <= 100000) ? 3 : 1;
        int repeats = (n <= 10000) ? 15 : (n <= 100000 ? 9 : (n <= 1000000 ? 7 : (n <= 10000000 ? 5 : 3)));
        auto data = datasets::generate_i32(datasets::DistKind::RandomFull32, n, 0x55AA55AAULL + n);
        std::cout << "\n[random_full32, N=" << n << "]\n";
        for (const auto& a : algos) {
            // Skip slow O(N log N) stable baselines at 100M only if needed? No, 100M is ~7s, totally fine!
            auto st = run_benchmark(data, a.fn, warmups, repeats);
            std::cout << "  " << std::left << std::setw(22) << a.name
                      << " (" << a.tier << ") : "
                      << std::right << std::fixed << std::setprecision(4) << std::setw(10) << st.median_ms << " ms"
                      << "  | " << std::setprecision(1) << std::setw(6) << st.cycles_per_elem << " cyc/el"
                      << "  | " << std::setw(7) << st.me_per_sec << " ME/s"
                      << (st.ok ? "" : " [BAD!]") << "\n";
            csv << mode << ",int32,scaling_random," << n << ","
                << a.tier << "," << a.name << "," << a.aux_space << ","
                << std::fixed << std::setprecision(6) << st.median_ms << "," << st.iqr_ms << ","
                << st.min_ms << "," << st.cycles_per_elem << "," << st.me_per_sec << ","
                << (st.ok ? 1 : 0) << "\n";
        }
    }

    // -------------------------------------------------------------------------
    // PART C: Multi-Type Evaluation (int64_t, float, double, FixedStr16 at N = 1,000,000)
    // -------------------------------------------------------------------------
    std::cout << "\n--- Part C: Multi-Type Benchmarks (N = 1,000,000) ---\n";
    {
        auto v64 = datasets::generate_i64(datasets::DistKind::RandomFull32, 1000000, 0x6464ULL);
        auto run64 = [&](const char* name, const char* tier, auto fn) {
            auto st = run_benchmark(v64, fn, 1, 5);
            std::cout << "  [int64 ] " << std::left << std::setw(22) << name
                      << ": " << std::right << std::fixed << std::setprecision(3) << std::setw(8) << st.median_ms
                      << " ms | " << std::setprecision(1) << st.me_per_sec << " ME/s\n";
            csv << mode << ",int64,random_full64,1000000," << tier << "," << name << ",O(logN/1),"
                << std::fixed << std::setprecision(6) << st.median_ms << "," << st.iqr_ms << ","
                << st.min_ms << "," << st.cycles_per_elem << "," << st.me_per_sec << "," << (st.ok ? 1 : 0) << "\n";
        };
        run64("std::sort",       "CMP", baselines::std_sort_ref<int64_t>);
        run64("pdqsort",         "CMP", baselines::pdqsort_ref<int64_t>);
        run64("C01_VxQuickSort", "CMP", vx_quicksort_i64);
        run64("C03_EntroSort",   "KEY", entrosort_i64);
#ifdef SINGULARITY_INCLUDE_FINAL
        run64("Final_SingularityCMP", "CMP", singularity_sort_cmp_i64);
        run64("Final_SingularityKEY", "KEY", singularity_sort_key_i64);
#endif
    }
    {
        auto vf = datasets::generate_f32(1000000, false, 0xF32ULL);
        auto runf = [&](const char* name, const char* tier, auto fn) {
            auto st = run_benchmark(vf, fn, 1, 5);
            std::cout << "  [float ] " << std::left << std::setw(22) << name
                      << ": " << std::right << std::fixed << std::setprecision(3) << std::setw(8) << st.median_ms
                      << " ms | " << std::setprecision(1) << st.me_per_sec << " ME/s\n";
            csv << mode << ",float,random_f32,1000000," << tier << "," << name << ",O(logN/1),"
                << std::fixed << std::setprecision(6) << st.median_ms << "," << st.iqr_ms << ","
                << st.min_ms << "," << st.cycles_per_elem << "," << st.me_per_sec << "," << (st.ok ? 1 : 0) << "\n";
        };
        runf("std::sort",       "CMP", baselines::std_sort_ref<float>);
        runf("pdqsort",         "CMP", baselines::pdqsort_ref<float>);
        runf("C01_VxQuickSort", "CMP", vx_quicksort_f32);
        runf("C03_EntroSort",   "KEY", entrosort_f32);
#ifdef SINGULARITY_INCLUDE_FINAL
        runf("Final_SingularityCMP", "CMP", singularity_sort_cmp_f32);
        runf("Final_SingularityKEY", "KEY", singularity_sort_key_f32);
#endif
    }
    {
        auto vd = datasets::generate_f64(1000000, false, 0xF64ULL);
        auto rund = [&](const char* name, const char* tier, auto fn) {
            auto st = run_benchmark(vd, fn, 1, 5);
            std::cout << "  [double] " << std::left << std::setw(22) << name
                      << ": " << std::right << std::fixed << std::setprecision(3) << std::setw(8) << st.median_ms
                      << " ms | " << std::setprecision(1) << st.me_per_sec << " ME/s\n";
            csv << mode << ",double,random_f64,1000000," << tier << "," << name << ",O(logN/1),"
                << std::fixed << std::setprecision(6) << st.median_ms << "," << st.iqr_ms << ","
                << st.min_ms << "," << st.cycles_per_elem << "," << st.me_per_sec << "," << (st.ok ? 1 : 0) << "\n";
        };
        rund("std::sort",       "CMP", baselines::std_sort_ref<double>);
        rund("pdqsort",         "CMP", baselines::pdqsort_ref<double>);
        rund("C01_VxQuickSort", "CMP", vx_quicksort_f64);
        rund("C03_EntroSort",   "KEY", entrosort_f64);
#ifdef SINGULARITY_INCLUDE_FINAL
        rund("Final_SingularityCMP", "CMP", singularity_sort_cmp_f64);
        rund("Final_SingularityKEY", "KEY", singularity_sort_key_f64);
#endif
    }
    {
        auto vs = datasets::generate_fixed_str16(250000, 0x5712ULL);
        auto runs = [&](const char* name, const char* tier, auto fn) {
            auto st = run_benchmark(vs, fn, 1, 5);
            std::cout << "  [str16 ] " << std::left << std::setw(22) << name
                      << ": " << std::right << std::fixed << std::setprecision(3) << std::setw(8) << st.median_ms
                      << " ms | " << std::setprecision(1) << st.me_per_sec << " ME/s\n";
            csv << mode << ",str16,random_str16,250000," << tier << "," << name << ",O(logN/N),"
                << std::fixed << std::setprecision(6) << st.median_ms << "," << st.iqr_ms << ","
                << st.min_ms << "," << st.cycles_per_elem << "," << st.me_per_sec << "," << (st.ok ? 1 : 0) << "\n";
        };
        runs("std::sort",        "CMP", baselines::std_sort_ref<datasets::FixedStr16>);
        runs("std::stable_sort", "CMP", baselines::std_stable_sort_ref<datasets::FixedStr16>);
        runs("pdqsort",          "CMP", baselines::pdqsort_ref<datasets::FixedStr16>);
        runs("TimSort",          "CMP", baselines::timsort_ref<datasets::FixedStr16>);
#ifdef SINGULARITY_INCLUDE_FINAL
        runs("Final_SingularitySTR16", "KEY", singularity_sort_str16);
#endif
    }

    // -------------------------------------------------------------------------
    // PART D: Instrumented Comparison & Data Movement Counts (N = 100,000)
    // -------------------------------------------------------------------------
    std::cout << "\n--- Part D: Comparison & Data-Movement Counters (N = 100,000, random_full32) ---\n";
    {
        auto raw = datasets::generate_i32(datasets::DistKind::RandomFull32, 100000, 0xC0FFEEULL);
        std::vector<TrackedInt32> base(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) base[i].v = raw[i];
        auto measure_tracked = [&](const char* name, auto fn) {
            auto work = base;
            TrackedInt32::reset();
            fn(work.data(), work.size());
            std::cout << "  " << std::left << std::setw(18) << name
                      << ": comparisons = " << std::right << std::setw(10) << TrackedInt32::comparisons
                      << " (" << std::fixed << std::setprecision(2)
                      << static_cast<double>(TrackedInt32::comparisons) / (100000.0 * std::log2(100000.0)) << " n log2 n)"
                      << " | moves = " << std::setw(10) << TrackedInt32::moves << "\n";
        };
        measure_tracked("std::sort",        baselines::std_sort_ref<TrackedInt32>);
        measure_tracked("std::stable_sort", baselines::std_stable_sort_ref<TrackedInt32>);
        measure_tracked("pdqsort",          baselines::pdqsort_ref<TrackedInt32>);
        measure_tracked("TimSort",          baselines::timsort_ref<TrackedInt32>);
    }

    std::cout << "\nSaved benchmark CSV to: " << csv_path << "\n";
    return 0;
}
