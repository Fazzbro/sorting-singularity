// =============================================================================
// Sorting Singularity v3 — Real-World & SOTA Micro-Benchmark Suite
// Benchmarks real-world workloads across:
//   - 3D Morton Z-order spatial codes (21-bit & 24-bit, 1M & 10M)
//   - TPC-H style composite SQL keys (18-bit & 24-bit)
//   - Snowflake distributed IDs (16-bit burst window)
//   - Sparse telemetry 12-bit keys
//   - Dense 64-bit random (control: PextRadix vs Singularity-VQ vs Unified Hybrid)
//   - Dense 32-bit random + many_duplicates + highly_skewed (Singularity-VQ!)
//   - Quantized IEEE-754 floats/doubles (ML weights / financial prices)
//   - Key-Value (uint64_t key, uint64_t payload) database records
//   - Multi-threaded Parallel PextRadix (4T) scaling
// =============================================================================

#include "singularity/cpu_dispatch.hpp"
#include "singularity/pext_radix.hpp"
#include "singularity/singularity_sort.hpp"
#include "singularity/types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace singularity;

static uint64_t part1by2_u64(uint64_t x) noexcept {
    x &= 0x1FFFFFULL;
    x = (x | (x << 32)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
    x = (x | (x << 8))  & 0x100F00F00F00F00FULL;
    x = (x | (x << 4))  & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2))  & 0x1249249249249249ULL;
    return x;
}

static uint64_t morton3d(uint64_t x, uint64_t y, uint64_t z) noexcept {
    return (part1by2_u64(z) << 2) | (part1by2_u64(y) << 1) | part1by2_u64(x);
}

struct Stats {
    double median_ms;
    double ci_lo;
    double ci_hi;
    double me_per_sec;
    bool ok;
};

template <typename T, typename GenFn, typename SortFn>
static Stats run_bench(size_t n, int seeds, GenFn&& gen, SortFn&& fn) {
    std::vector<double> ts;
    ts.reserve(seeds);
    bool all_ok = true;
    for (int s = 0; s < seeds; ++s) {
        auto arr = gen(n, 0xA1B2C3D400000000ULL + static_cast<uint64_t>(s) * 0x9E3779B97F4A7C15ULL);
        if (s == 0) {
            auto warm = arr;
            fn(warm.data(), warm.size());
        }
        auto t0 = std::chrono::steady_clock::now();
        fn(arr.data(), arr.size());
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ts.push_back(ms);
        if (!std::is_sorted(arr.begin(), arr.end())) all_ok = false;
    }
    std::sort(ts.begin(), ts.end());
    double med = ts[seeds / 2];
    double lo = ts[std::max(0, seeds / 10)];
    double hi = ts[std::min(seeds - 1, seeds - 1 - seeds / 10)];
    return {med, lo, hi, (double(n) / 1e6) / (med / 1000.0), all_ok};
}

static void print_row(const char* wl, const char* alg, const Stats& st, double base_ms = 0.0) {
    if (base_ms > 0.0) {
        std::printf("%-28s | %-24s | %8.3f ms [%6.2f..%6.2f] | %7.1f ME/s | %5.2fx | %s\n",
                    wl, alg, st.median_ms, st.ci_lo, st.ci_hi, st.me_per_sec,
                    base_ms / st.median_ms, st.ok ? "OK" : "FAIL");
    } else {
        std::printf("%-28s | %-24s | %8.3f ms [%6.2f..%6.2f] | %7.1f ME/s |   base | %s\n",
                    wl, alg, st.median_ms, st.ci_lo, st.ci_hi, st.me_per_sec,
                    st.ok ? "OK" : "FAIL");
    }
}

int main() {
    const auto& cpu = cpu_features();
    std::printf("=== Sorting Singularity v3 Real-World Benchmark ===\n");
    std::printf("CPU: intel=%d amd=%d family=0x%X avx2=%d fast_bmi2=%d avx512f=%d\n\n",
                (int)cpu.is_intel, (int)cpu.is_amd, cpu.family,
                (int)cpu.avx2, (int)cpu.fast_bmi2, (int)cpu.avx512f);

    const int kSeeds = 7;

    // 1. 64-bit Scattered-Entropy Workloads
    auto gen_telemetry12 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t a = rng() & 0xF, b = rng() & 0xF, c = rng() & 0xF;
            v[i] = static_cast<int64_t>((a << 48) | (b << 24) | (c << 4) | 0x0500000000000001ULL);
        }
        return v;
    };
    auto gen_snowflake16 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t ts = rng() & 0x3FF, w = rng() & 0x7, seq = rng() & 0x7;
            v[i] = static_cast<int64_t>((1700000000ULL << 22) | (ts << 22) | (w << 12) | seq);
        }
        return v;
    };
    auto gen_tpch18 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t d = rng() & 0x3FF, p = rng() & 0xF, r = rng() & 0xF;
            v[i] = static_cast<int64_t>((d << 44) | (p << 26) | (r << 8) | 0x0000000000000055ULL);
        }
        return v;
    };
    auto gen_morton21 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = static_cast<int64_t>(morton3d(rng() & 0x7F, rng() & 0x7F, rng() & 0x7F));
        }
        return v;
    };
    auto gen_morton24 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = static_cast<int64_t>(morton3d(rng() & 0xFF, rng() & 0xFF, rng() & 0xFF));
        }
        return v;
    };
    auto gen_dense64 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int64_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<int64_t>(rng());
        return v;
    };

    auto run_i64_suite = [&](const char* name, size_t n, auto&& gen) {
        auto st_std = run_bench<int64_t>(n, kSeeds, gen, [](int64_t* p, size_t m){ std::sort(p, p + m); });
        auto st_inp = run_bench<int64_t>(n, kSeeds, gen, pext_radix_inplace_i64);
        auto st_lsd = run_bench<int64_t>(n, kSeeds, gen, pext_radix_lsd_i64);
        auto st_hyb = run_bench<int64_t>(n, kSeeds, gen, [](int64_t* p, size_t m){ singularity::sort(p, m); });
        auto st_par = run_bench<int64_t>(n, kSeeds, gen, [](int64_t* p, size_t m){ pext_radix_parallel_i64(p, m, 4); });
        print_row(name, "std::sort", st_std);
        print_row(name, "PextRadix_v3_InPlace_O1", st_inp, st_std.median_ms);
        print_row(name, "PextRadix_v3_LSD_Stable", st_lsd, st_std.median_ms);
        print_row(name, "Singularity_v3_Hybrid", st_hyb, st_std.median_ms);
        print_row(name, "PextRadix_v3_Parallel4T", st_par, st_std.median_ms);
        std::printf("--------------------------------------------------------------------------------------------------\n");
    };

    run_i64_suite("telemetry_12bit (1M)", 1000000, gen_telemetry12);
    run_i64_suite("snowflake_16bit (1M)", 1000000, gen_snowflake16);
    run_i64_suite("tpch_sql_18bit (1M)",  1000000, gen_tpch18);
    run_i64_suite("morton_3d_21bit (1M)", 1000000, gen_morton21);
    run_i64_suite("morton_3d_24bit (1M)", 1000000, gen_morton24);
    run_i64_suite("dense_random_64 (1M)", 1000000, gen_dense64);
    run_i64_suite("morton_3d_21bit (10M)", 10000000, gen_morton21);

    // 2. 32-bit Singularity-VQ (Dense, Many Duplicates, Highly Skewed)
    auto gen_i32_dense = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(rng());
        return v;
    };
    auto gen_i32_dups = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(rng() % 16) - 8;
        return v;
    };
    auto gen_i32_skew = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<int32_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = (rng() % 8 == 0) ? static_cast<int32_t>(rng() & 0xFFFF) : 0;
        return v;
    };
    for (auto [name, fn_gen] : std::vector<std::pair<const char*, std::vector<int32_t>(*)(size_t, uint64_t)>>{
             {"i32_random_dense (1M)", gen_i32_dense},
             {"i32_many_dups (1M)",    gen_i32_dups},
             {"i32_highly_skew (1M)",  gen_i32_skew}}) {
        auto st_std = run_bench<int32_t>(1000000, kSeeds, fn_gen, [](int32_t* p, size_t m){ std::sort(p, p + m); });
        auto st_vq  = run_bench<int32_t>(1000000, kSeeds, fn_gen, singularity_sort_cmp_i32);
        auto st_hyb = run_bench<int32_t>(1000000, kSeeds, fn_gen, [](int32_t* p, size_t m){ singularity::sort(p, m); });
        print_row(name, "std::sort", st_std);
        print_row(name, "Singularity_VQ_v3_CMP", st_vq, st_std.median_ms);
        print_row(name, "Singularity_v3_Hybrid", st_hyb, st_std.median_ms);
        std::printf("--------------------------------------------------------------------------------------------------\n");
    }

    // 3. Quantized IEEE-754 Doubles (ML weights / financial ticks: 14 active bits!)
    auto gen_quant_f64 = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<double> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<double>(static_cast<int>(rng() & 0x3FFF) - 8192) * 0.0625;
        return v;
    };
    {
        auto st_std = run_bench<double>(1000000, kSeeds, gen_quant_f64, [](double* p, size_t m){ std::sort(p, p + m); });
        auto st_inp = run_bench<double>(1000000, kSeeds, gen_quant_f64, pext_radix_inplace_f64);
        auto st_hyb = run_bench<double>(1000000, kSeeds, gen_quant_f64, [](double* p, size_t m){ singularity::sort(p, m); });
        print_row("quantized_f64_14b (1M)", "std::sort", st_std);
        print_row("quantized_f64_14b (1M)", "PextRadix_v3_InPlace_f64", st_inp, st_std.median_ms);
        print_row("quantized_f64_14b (1M)", "Singularity_v3_Hybrid", st_hyb, st_std.median_ms);
        std::printf("--------------------------------------------------------------------------------------------------\n");
    }

    // 4. Key-Value Database Records (1M x 16B: 18-bit composite SQL key + 8B row_id)
    auto gen_kv = [](size_t n, uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::vector<KeyValue<uint64_t, uint64_t>> v(n);
        for (size_t i = 0; i < n; ++i) {
            uint64_t d = rng() & 0x3FF, p = rng() & 0xF, r = rng() & 0xF;
            v[i] = {(d << 44) | (p << 26) | (r << 8), static_cast<uint64_t>(i)};
        }
        return v;
    };
    {
        auto st_std = run_bench<KeyValue<uint64_t, uint64_t>>(1000000, kSeeds, gen_kv,
            [](auto* p, size_t m){ std::stable_sort(p, p + m, [](const auto& a, const auto& b){ return a.key < b.key; }); });
        auto st_lsd = run_bench<KeyValue<uint64_t, uint64_t>>(1000000, kSeeds, gen_kv,
            [](auto* p, size_t m){ pext_radix_kv_lsd(p, m); });
        auto st_inp = run_bench<KeyValue<uint64_t, uint64_t>>(1000000, kSeeds, gen_kv,
            [](auto* p, size_t m){ pext_radix_kv_inplace(p, m); });
        print_row("kv_sql_18b_16B (1M)", "std::stable_sort", st_std);
        print_row("kv_sql_18b_16B (1M)", "PextRadix_KV_LSD_Stable", st_lsd, st_std.median_ms);
        print_row("kv_sql_18b_16B (1M)", "PextRadix_KV_InPlace", st_inp, st_std.median_ms);
    }

    return 0;
}
