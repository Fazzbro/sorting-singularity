// Fast Development-Set Ablation Harness (Excludes Held-Out Distributions!)
#include "../algorithms/candidate_01.hpp"
#include "../algorithms/candidate_02.hpp"
#include "../algorithms/candidate_03.hpp"
#include "../algorithms/final_algorithm.hpp"
#include "../algorithms/baselines.hpp"
#include "datasets.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace singularity;

template <typename T, typename Fn>
double bench_ms(const std::vector<T>& orig, Fn&& fn, int reps = 5) {
    std::vector<T> w(orig.size());
    std::memcpy(w.data(), orig.data(), orig.size() * sizeof(T));
    fn(w.data(), w.size());
    if (!std::is_sorted(w.begin(), w.end())) {
        std::cerr << "[ERROR] NOT SORTED!\n";
        std::exit(2);
    }
    std::vector<double> ts;
    for (int r = 0; r < reps; ++r) {
        std::memcpy(w.data(), orig.data(), orig.size() * sizeof(T));
        auto t0 = std::chrono::steady_clock::now();
        fn(w.data(), w.size());
        auto t1 = std::chrono::steady_clock::now();
        ts.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

int main(int argc, char** argv) {
    std::string tag = (argc > 1) ? argv[1] : "iter";
    std::cout << "=== Phase 6 Dev Ablation [" << tag << "] ===\n";

    // Dev distributions at N=1,000,000 (NO held-out datasets!)
    const datasets::DistKind dev_dists[] = {
        datasets::DistKind::RandomFull32,
        datasets::DistKind::Sorted,
        datasets::DistKind::ReverseSorted,
        datasets::DistKind::NearlySorted,
        datasets::DistKind::ManyDuplicates,
        datasets::DistKind::SmallDomain,
        datasets::DistKind::HighlySkewed,
        datasets::DistKind::OrganPipe,
        datasets::DistKind::AdversarialKiller
    };

    std::cout << std::left << std::setw(20) << "Distribution"
              << " | " << std::setw(8) << "pdqsort"
              << " | " << std::setw(8) << "TimSort"
              << " | " << std::setw(8) << "C01_VxQ"
              << " | " << std::setw(9) << "FinalCMP"
              << " | " << std::setw(8) << "LSDRadix"
              << " | " << std::setw(8) << "C03_Ent"
              << " | " << std::setw(9) << "FinalKEY" << "\n";
    std::cout << std::string(96, '-') << "\n";

    for (auto d : dev_dists) {
        auto v = datasets::generate_i32(d, 1000000, 0xD3ADB33FULL);
        double t_pdq = bench_ms(v, baselines::pdqsort_ref<int32_t>);
        double t_tim = bench_ms(v, baselines::timsort_ref<int32_t>);
        double t_c01 = bench_ms(v, vx_quicksort_i32);
        double t_fc  = bench_ms(v, singularity_sort_cmp_i32);
        double t_lsd = bench_ms(v, baselines::lsd_radix_i32_ref);
        double t_c03 = bench_ms(v, entrosort_i32);
        double t_fk  = bench_ms(v, singularity_sort_key_i32);

        std::cout << std::left << std::setw(20) << datasets::dist_name(d)
                  << " | " << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << t_pdq
                  << " | " << std::setw(8) << t_tim
                  << " | " << std::setw(8) << t_c01
                  << " | " << std::setw(9) << t_fc
                  << " | " << std::setw(8) << t_lsd
                  << " | " << std::setw(8) << t_c03
                  << " | " << std::setw(9) << t_fk << "\n";
    }

    // Large scale N = 10,000,000 random_full32
    {
        auto v10 = datasets::generate_i32(datasets::DistKind::RandomFull32, 10000000, 0x101010ULL);
        double t_pdq = bench_ms(v10, baselines::pdqsort_ref<int32_t>, 3);
        double t_c01 = bench_ms(v10, vx_quicksort_i32, 3);
        double t_fc  = bench_ms(v10, singularity_sort_cmp_i32, 3);
        double t_lsd = bench_ms(v10, baselines::lsd_radix_i32_ref, 3);
        double t_fk  = bench_ms(v10, singularity_sort_key_i32, 3);
        double t_par = bench_ms(v10, singularity_sort_parallel_i32, 3);
        std::cout << "\n[N=10M random_full32] pdq=" << t_pdq << " | C01=" << t_c01
                  << " | FinalCMP=" << t_fc << " | LSDRadix=" << t_lsd
                  << " | FinalKEY=" << t_fk << " | FinalPAR4=" << t_par << " ms\n";
    }

    // Multi-type N = 1,000,000 (float, int64)
    {
        auto vf = datasets::generate_f32(1000000, false, 0xF1ULL);
        double tf_pdq = bench_ms(vf, baselines::pdqsort_ref<float>, 5);
        double tf_c01 = bench_ms(vf, vx_quicksort_f32, 5);
        double tf_fc  = bench_ms(vf, singularity_sort_cmp_f32, 5);
        double tf_fk  = bench_ms(vf, singularity_sort_key_f32, 5);
        std::cout << "[N=1M  float]         pdq=" << tf_pdq << " | C01=" << tf_c01
                  << " | FinalCMP=" << tf_fc << " | FinalKEY=" << tf_fk << " ms\n";

        auto v64 = datasets::generate_i64(datasets::DistKind::RandomFull32, 1000000, 0x64ULL);
        double t64_pdq = bench_ms(v64, baselines::pdqsort_ref<int64_t>, 5);
        double t64_c01 = bench_ms(v64, vx_quicksort_i64, 5);
        double t64_fc  = bench_ms(v64, singularity_sort_cmp_i64, 5);
        double t64_fk  = bench_ms(v64, singularity_sort_key_i64, 5);
        std::cout << "[N=1M  int64]         pdq=" << t64_pdq << " | C01=" << t64_c01
                  << " | FinalCMP=" << t64_fc << " | FinalKEY=" << t64_fk << " ms\n";
    }
    return 0;
}
