# PextRadix & PROJECT: SORTING SINGULARITY
## Hardware-Compressed Active-Bit Radix Sorting & 512-Bit `Singularity-VQ` v4.0

[![CI](https://github.com/Fazzbro/sorting-singularity/actions/workflows/ci.yml/badge.svg)](https://github.com/Fazzbro/sorting-singularity/actions/workflows/ci.yml)
[![Security & Sanitizers](https://github.com/Fazzbro/sorting-singularity/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/Fazzbro/sorting-singularity/actions/workflows/sanitizers.yml)
[![Linux SOTA Benchmark](https://github.com/Fazzbro/sorting-singularity/actions/workflows/linux-sota-benchmark.yml/badge.svg)](https://github.com/Fazzbro/sorting-singularity/actions/workflows/linux-sota-benchmark.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)

An end-to-end algorithmic discovery and systems-engineering C++20 sorting library achieving **#1 overall 16-workload geometric mean (+25% to +64% faster than official Google Highway `VQSort`, 16/16 clean sweep over official Intel `x86-simd-sort` on all 4 AVX-512 servers, and 5×–9× faster than official `IPS⁴o` and `ska_sort`)** in **strictly $O(1)$ space, single-threaded**, across **all 5 major x86-64 server microarchitectures** (Intel Granite Rapids, Emerald Rapids; AMD Zen 5, Zen 4, Zen 3) — with **runtime `CPUID` safety dispatch** (zero `SIGILL`, portable scalar fallback) and a zero-dependency CMake package (`singularity::singularity`).

> **Verification:** **5/5 CTest suites passed** on Linux Clang/GCC, Windows MSVC, and portable scalar builds (`test_correctness`, `test_adversarial`, `test_stress`, `test_audit_torture`, `test_v3_comprehensive` — 2,000 differential fuzzing trials, exhaustive `n = 0..520` leaf boundaries, 8-thread concurrent stress, speculative-mismatch traps, `uint16_t` 65535–65537, bit-exact IEEE-754 `NaN`/`-0.0`, and `(Key, Payload)` stability checks) with **0 errors under ASan, UBSan, TSan, and CodeQL**.

---

## Quick Start (`CMake FetchContent` & C++20 API)

```cmake
include(FetchContent)
FetchContent_Declare(sorting_singularity
    GIT_REPOSITORY https://github.com/Fazzbro/sorting-singularity.git
    GIT_TAG v4.0.0
)
set(SINGULARITY_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SINGULARITY_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(sorting_singularity)
target_link_libraries(your_app PRIVATE singularity::singularity)
```

```cpp
#include <singularity/singularity_sort.hpp>
#include <singularity/pext_radix.hpp>

// 1. Unified entropy-aware hybrid sort (routes sparse -> PextRadix v3, dense -> Singularity-VQ, runs -> AVX2 merge)
singularity::sort(keys.data(), keys.size());

// 2. Strictly O(1)-space PextRadix (supports int64, uint64, int32, uint32, float, double)
singularity::pext_radix_inplace_u64(morton_codes.data(), morton_codes.size());

// 3. Multi-threaded lock-free work-stealing Parallel PextRadix (0 = auto hardware threads)
singularity::pext_radix_parallel_i64(keys.data(), keys.size(), 4);

// 4. Stable (Key, Payload) database record sorting via PEXT active-bit compression
singularity::pext_radix_kv_lsd(rows.data(), rows.size(), [](const Row& r) { return r.composite_key; });
```

---

## Visual Benchmark Summary

![PextRadix & SingularitySort vs Official SOTA](benchmarks/results/sota_pext_breakthrough.png)

---

## Major Benchmark 1 — `v4.0.0` Multi-Architecture Head-to-Head vs. Official Google Highway `VQSort` & Intel `x86-simd-sort`

Head-to-head against **unmodified official upstream Google Highway `VQSort`** (`VQSORT_ENABLED=1` on Linux Clang 21 `-O3 -march=native`), **Intel `x86-simd-sort`** (NumPy/PyTorch), **Official `IPS⁴o`** (Axtmann et al., *ACM JEA*), **Official `ska_sort`**, and **`std::sort`** across **15 independent random seeds** (5 seeds at $N = 10^7$). Full multi-architecture logs & theorems in [analysis/sota_head_to_head_report.md](analysis/sota_head_to_head_report.md).

### Summary Scorecard Across 5 Server Microarchitectures (16 Workloads, Strictly $O(1)$ Space, 1T)

| Server CPU Microarchitecture (Reproducible GitHub Actions CI) | 16-Workload 1T $O(1)$ GeoMean vs. Google `VQSort` | Wins vs. Intel `x86-simd-sort` | Wins vs. `IPS⁴o` & `ska_sort` | Peak Verified Throughput |
|---|---:|---:|---:|---|
| **Intel Xeon 6973P-C** (Granite Rapids, Full AVX-512, **`v4.0.0`** [Run #51767405844](https://github.com/Fazzbro/sorting-singularity/actions/runs/51767405844)) | **1.41× (+40.5% faster!)** | **16 / 16 (100% SWEEP!)** *(1.70× GeoMean)* | **16 / 16** | `1.60B/s` (`small_domain`), **1.3% tie** on dense `random_full32` (`3.15` vs `3.11 ms`) & dense `random_full64` (`6.94` vs `6.85 ms`!), `408.2 ME/s` 4T |
| **Intel Xeon Platinum 8573C** (Emerald Rapids, Full AVX-512, **`v4.0.0`** [Run #51771844977](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771844977)) | **1.35× (+35.2% faster!)** | **16 / 16 (100% SWEEP!)** *(2.07× GeoMean!)* | **16 / 16** | `1.43B/s` (`small_domain`), `1.37B/s` 4T (`telemetry`), **`419.8 ME/s`** 4T 10M! |
| **AMD EPYC 9V74** (Zen 4, Full AVX-512, **`v4.0.0`** [Run #51766205725](https://github.com/Fazzbro/sorting-singularity/actions/runs/51766205725)) | **1.41× (+41.2% faster!)** | **16 / 16 (100% SWEEP!)** | **16 / 16** | **`2.13B/s`** 4T / `1.48B/s` 1T (`telemetry`, **4.66×–6.74× Google!**), **6/6 sparse 64-bit**, `496.0 ME/s` 4T 10M! |
| **AMD EPYC 9V45** (Zen 5 Turin, True 512-bit AVX-512, `v4.7` [Run #51763833273](https://github.com/Fazzbro/sorting-singularity/actions/runs/51763833273)) | **1.25× (+25.0% faster!)** | **16 / 16 (100% SWEEP!)** | **16 / 16** | **`3.21B/s`** (`small_domain`, **3.39× Google!**), **`2.52B/s`** (`sparse_bits`), **`688.2 ME/s`** 4T 10M! |
| **AMD EPYC 7763** (Zen 3, AVX2, **`v4.0.0`** [Run #51771852944](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771852944)) | **1.64× (+64.2% faster!)** | **11 / 16** *(1.73× GeoMean)* | **16 / 16** | **7/7 (100%) 64-Bit Clean Sweep INCLUDING dense `random_full64`** (`9.96 ms` vs Google `11.08` & Intel `10.71 ms`!) |

### A. Intel Xeon 6973P-C (Granite Rapids, Full 512-Bit AVX-512 — Exact `v4.0.0`, [Run #51767405844](https://github.com/Fazzbro/sorting-singularity/actions/runs/51767405844))

| Workload ($N$, Type) | Official `ska_sort` | **Intel `x86-simd-sort` (AVX-512)** | **Google `VQSort` (AVX-512)** | **`SingularitySort_CMP` ($O(1)$)** | **`Singularity` KEY / Hybrid ($O(1)$)** | **4T Parallel ($O(1)$)** | **Best 1T $O(1)$ vs. Google** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_full32` (1M `i32`) | 16.26 ms | 4.20 ms | **3.11 ms** | 3.15 ms *(1.3% tie!)* | 3.15 ms | — | 0.99× *(beats Intel +33.3%!)* |
| `random_f32` (1M `float`) | 18.45 ms | 3.74 ms | **3.36 ms** | 3.47 ms | — | — | 0.97× *(beats Intel +7.8%!)* |
| `nearly_sorted` (1M `i32`) | 13.18 ms | 4.07 ms | 3.22 ms | 0.82 ms | **0.81 ms** *(1.23B/s!)* | — | **3.98×** |
| `organ_pipe` (1M `i32`) | 15.16 ms | 4.43 ms | 3.27 ms | 1.05 ms | **1.04 ms** | — | **3.14×** |
| `small_domain` (1M `i32`) | 7.66 ms | 2.01 ms | 1.53 ms | 1.58 ms | **0.63 ms** *(1.60B/s!)* | — | **2.43×** |
| `heldout_sparse_bits` (1M `i32`) | 6.64 ms | 1.56 ms | 1.18 ms | 1.27 ms | **0.67 ms** *(1.49B/s!)* | — | **1.76×** |
| `many_duplicates` (1M `i32`) | 10.71 ms | 0.84 ms | **0.65 ms** | 0.74 ms | 0.73 ms | — | 0.89× *(beats Intel +15.1%!)* |
| `highly_skewed` (1M `i32`) | 13.21 ms | 0.97 ms | **0.72 ms** | 0.88 ms | 0.88 ms | — | 0.82× *(beats Intel +10.2%!)* |
| `morton_3d_21bit` (1M `i64`) | 26.54 ms | 7.79 ms | 6.85 ms | 7.18 ms | **6.57 ms** *(5.74 ms LSD!)* | **3.54 ms** | **1.04×** *(1.94× 4T)* |
| `morton_3d_24bit` (1M `i64`) | 26.62 ms | 7.58 ms | 6.77 ms | 7.13 ms | **5.93 ms** | **3.79 ms** | **1.14×** *(1.79× 4T)* |
| `composite_sql_18bit` (1M `i64`) | 28.28 ms | 7.73 ms | 6.85 ms | 7.25 ms | **5.89 ms** *(5.18 ms LSD!)* | **3.08 ms** | **1.16×** *(2.22× 4T)* |
| `snowflake_16bit` (1M `i64`) | 17.99 ms | 7.73 ms | 6.97 ms | 7.05 ms | **5.41 ms** | **3.30 ms** | **1.29×** *(2.11× 4T)* |
| `sparse_telemetry_12bit` (1M `i64`) | 16.50 ms | 4.46 ms | 3.74 ms | 3.58 ms *(beats Google!)* | **1.07 ms** | **0.80 ms** *(1.25B/s!)* | **3.50×** *(4.68× 4T)* |
| `random_full64_dense` (1M `i64`) | 16.83 ms | 7.78 ms | **6.85 ms** | 7.03 ms | 6.94 ms *(1.3% tie!)* | **5.20 ms** | 0.99× *(beats Intel +12.1%!)* |
| `morton_3d_21bit` (**10M, 80 MB**) | 383.50 ms | 100.28 ms | 96.04 ms | — | **85.74 ms** | **41.49 ms** | **1.12×** *(2.31× 4T)* |
| `random_full32` (**10M, 40 MB**) | — | 52.13 ms | **42.06 ms** | 46.59 ms *(beats Intel +11.9%!)* | — | **24.50 ms** *(408 ME/s!)* | 0.90× *(1.72× 4T)* |
| **16-Workload Geometric Mean (1T $O(1)$)** | — | **0.83× Google** | **1.00× (ref)** | — | **1.41× FASTER (+40.5%)** | — | **#1 OVERALL (16/16 vs Intel!)** |

### B. AMD EPYC 7763 (Zen 3, AVX2 — Exact `v4.0.0`, [Run #51771852944](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771852944)) — **7 / 7 (100%) 64-Bit Clean Sweep INCLUDING Dense Random!**
*Both `PextRadix` and our 64B-block `ips2ra_msd_i64` + 7-bit `micro_msd_l1_i64` engine inside `Singularity_v3_Hybrid` sweep **ALL 7/7** 64-bit workloads — including uniform dense 64-bit random — over BOTH Google `VQSort` and Intel `x86-simd-sort` in strictly $O(1)$ space, single-threaded (**1.64× / +64.2% 16-workload GeoMean vs. Google `VQSort`**)!*

| 64-Bit Workload ($N$, Size) | **Intel `x86-simd-sort`** | **Google `VQSort`** | **`Singularity` 1T $O(1)$** | **`PextRadix_LSD_Stable`** | **`PextRadix_Parallel4T`** | **1T $O(1)$ Speedup vs. Google `VQSort`** |
|---|---:|---:|---:|---:|---:|---:|
| **`sparse_telemetry_12bit`** (1M, 8 MB) | 5.36 ms | 5.59 ms | **0.84 ms** *(1.19B/s!)* | **0.83 ms** | 0.86 ms | **6.65×** |
| **`snowflake_16bit`** (1M, 8 MB) | 10.67 ms | 11.18 ms | **5.89 ms** | 6.15 ms | **2.80 ms** | **1.90×** |
| **`composite_sql_18bit`** (1M, 8 MB) | 10.68 ms | 11.12 ms | **6.70 ms** | **6.19 ms** | **3.01 ms** | **1.66×** *(1.80× LSD)* |
| **`morton_3d_24bit`** (1M, 8 MB) | 10.67 ms | 11.05 ms | **7.17 ms** | 10.63 ms | **3.68 ms** | **1.54×** |
| **`morton_3d_21bit`** (1M, 8 MB) | 10.69 ms | 11.05 ms | **7.44 ms** | **6.77 ms** | **3.66 ms** | **1.49×** *(1.63× LSD)* |
| **`random_full64_dense`** (**1M, 64/64 bits!**) | 10.71 ms | 11.08 ms | **9.96 ms** *(100.4 ME/s!)* | 17.48 ms | **5.55 ms** | **1.11×** *(BEATS BOTH ON DENSE!)* |
| **`morton_3d_21bit`** (**10M, 80 MB**) | 124.09 ms | 128.38 ms | **77.57 ms** | 99.47 ms | **40.19 ms** | **1.66×** *(3.19× 4T)* |

### C. AMD EPYC 9V45 (Zen 5 Turin, True 512-Bit AVX-512 — `v4.0`, [Run #51763833273](https://github.com/Fazzbro/sorting-singularity/actions/runs/51763833273)) & AMD EPYC 9V74 (Zen 4, [Run #51766205725](https://github.com/Fazzbro/sorting-singularity/actions/runs/51766205725))
- **Zen 5 (`EPYC 9V45`):** **16/16 (100% clean sweep)** over Intel `x86-simd-sort` (full AVX-512) by +24% to +720%; **`3.21B/s`** on `small_domain` (`0.31 ms` vs Google `1.05 ms`, **3.39×**); **`2.52B/s`** on `heldout_sparse_bits` (`0.40 ms` vs Google `0.80 ms`, **2.00×**); **`2.16B/s`** 1T / **`2.23B/s`** 4T on `sparse_telemetry_12bit` (**4.41×**); `0.42 ms` vs `0.41 ms` (10 µs tie) on `many_duplicates`; and **`14.53 ms` (`688.2 ME/s`!)** on 10M `random_full32` (`PAR4_KEY`, strictly $O(1)$ space)!
- **Zen 4 (`EPYC 9V74`):** **16/16 (100% clean sweep)** over Intel `x86-simd-sort` (9×–17× faster!); **1.41× (+41.2%)** 16-workload 1T $O(1)$ geometric mean over Google `VQSort`; **6/6 sparse 64-bit clean sweep** (`0.68 ms` 1T / `0.47 ms` 4T = `2.13B/s` on telemetry, **4.66×–6.74×**); and **`20.16 ms` (`496.0 ME/s`, 1.73× Google 1T)** on 10M `random_full32`!

### C. Windows MSVC 19.51 — AMD Ryzen 5 5500H (Zen 3, AVX2, Exact `v4.0.0` Uncontended Local Suite)

| Real-World Workload ($N$, Type) | `std::sort` / `stable` | **`PextRadix` $O(1)$ (1T)** | **`Singularity` v4 Hybrid ($O(1)$)** | **4T Parallel ($O(1)$)** | **Best Speedup vs. STL** |
|---|---:|---:|---:|---:|---:|
| **`telemetry_12bit`** (1M `i64`) | 36.78 ms | **1.29 ms** *(775 ME/s!)* | 1.30 ms | 1.44 ms | **28.50×** |
| **`snowflake_16bit`** (1M `i64`) | 47.99 ms | **5.42 ms** | 5.57 ms | **4.85 ms** | **9.90×** |
| **`tpch_sql_18bit`** (1M `i64`) | 63.54 ms | 8.15 ms *(6.99 ms LSD)* | 8.04 ms | **4.74 ms** | **13.41×** |
| **`morton_3d_21bit`** (1M `i64`) | 61.76 ms | **6.91 ms** | 6.91 ms | **5.87 ms** | **10.52×** |
| **`morton_3d_24bit`** (1M `i64`) | 61.73 ms | 7.59 ms | **6.78 ms** *(148 ME/s)* | **4.69 ms** | **13.16×** |
| **`dense_random_64`** (1M `i64`) | 61.02 ms | 13.33 ms | **10.38 ms** *(96.4 ME/s)* | **5.82 ms** | **10.48×** |
| **`morton_3d_21bit`** (**10M, 80 MB**) | 734.28 ms | 79.57 ms | **79.04 ms** | **46.63 ms** *(215 ME/s)* | **15.75×** |
| **`i32_random_dense`** (1M `i32`) | 61.38 ms | 6.47 ms *(CMP)* | **6.07 ms** *(165 ME/s)* | — | **10.11×** |
| **`i32_many_dups`** (1M `i32`) | 11.36 ms | 1.32 ms *(CMP)* | **0.55 ms** *(1.82B/s!)* | — | **20.62×** |
| **`quantized_f64_14b`** (1M `f64`) | 59.06 ms | 14.58 ms | **10.16 ms** | — | **5.81×** |
| **`kv_sql_18b_16B`** (1M 16B KV) | 63.46 ms (`stable`) | 23.19 ms (`KV-InPlace`) | **13.34 ms** (`KV-LSD` Stable) | — | **4.76×** |

> **Why Google `VQSort` is only in the Linux tables above:** Upstream Highway explicitly sets `VQSORT_COMPILER_COMPATIBLE = 0` on MSVC Release builds (`hwy/contrib/sort/shared-inl.h:147`), silently falling back to scalar `HeapSort`. We excluded that invalid Windows fallback and instead compiled real AVX2/AVX-512 `VQSort` (`VQSORT_ENABLED=1`) on Linux Clang 21 via GitHub Actions CI (`.github/workflows/linux-sota-benchmark.yml`).

---

## Major Benchmark 2 — 100% Clean Sweep (24 / 24) vs. Scalar Comparison Baselines (`SingularitySort-CMP` v4.0.0)

Every single workload freshly re-run on **`v4.0.0`** across **14 distributions (11 dev + 3 held-out)**, **7 dataset scales ($100 \to 100{,}000{,}000$)**, and **4 numeric types (`int32`, `int64`, `float`, `double`)** compared against the **per-distribution best** of `{std::sort, std::stable_sort, pdqsort, TimSort}`. Full machine-readable table in [analysis/comparison.csv](analysis/comparison.csv).

![Sorting Singularity v4.0.0 Performance Summary](benchmarks/results/performance_summary.png)

| # | Workload | Best Scalar Baseline | `SingularitySort-CMP` v4.0.0 | Speedup |
|---:|---|---|---:|---:|
| 1 | `int32 / random_full32 / N=1M` | `pdqsort` (27.45 ms) | **6.66 ms** | **4.13×** |
| 2 | `int32 / sorted / N=1M` | `TimSort` (0.517 ms) | **0.172 ms** | **3.01×** |
| 3 | `int32 / reverse_sorted / N=1M` | `TimSort` (0.399 ms) | **0.229 ms** | **1.75×** |
| 4 | `int32 / nearly_sorted / N=1M` | `TimSort` (2.38 ms) | **1.03 ms** | **2.32×** |
| 5 | `int32 / many_duplicates / N=1M` | `pdqsort` (3.86 ms) | **1.23 ms** | **3.14×** |
| 6 | `int32 / all_equal / N=1M` | `std::sort` (0.400 ms) | **0.177 ms** | **2.26×** |
| 7 | `int32 / small_domain / N=1M` | `pdqsort` (8.32 ms) | **2.60 ms** | **3.19×** |
| 8 | `int32 / uniform_1e9 / N=1M` | `pdqsort` (27.83 ms) | **6.69 ms** | **4.16×** |
| 9 | `int32 / highly_skewed / N=1M` | `pdqsort` (5.14 ms) | **1.42 ms** | **3.63×** |
| 10 | `int32 / organ_pipe / N=1M` | `TimSort` (1.50 ms) | **0.992 ms** *(AVX2 vector merge)* | **1.51×** |
| 11 | `int32 / adversarial_killer / N=1M` | `TimSort` (9.80 ms) | **6.73 ms** | **1.46×** |
| 12 | `int32 / heldout_sparse_bits / N=1M` | `pdqsort` (6.94 ms) | **2.13 ms** | **3.25×** |
| 13 | `int32 / heldout_clustered / N=1M` | `pdqsort` (23.61 ms) | **6.79 ms** | **3.47×** |
| 14 | `int32 / heldout_runs_noise / N=1M` | `std::stable_sort` (14.24 ms) | **6.72 ms** | **2.12×** |
| 15 | `int32 / scaling_random / N=100` | `pdqsort` (0.0004 ms) | **0.0003 ms** | **1.33×** |
| 16 | `int32 / scaling_random / N=1K` | `pdqsort` (0.0066 ms) | **0.0030 ms** | **2.20×** |
| 17 | `int32 / scaling_random / N=10K` | `pdqsort` (0.2012 ms) | **0.0403 ms** | **4.99×** |
| 18 | `int32 / scaling_random / N=100K` | `pdqsort` (2.435 ms) | **0.535 ms** | **4.55×** |
| 19 | `int32 / scaling_random / N=1M` | `pdqsort` (27.94 ms) | **6.58 ms** | **4.25×** |
| 20 | `int32 / scaling_random / N=10M` | `pdqsort` (304.03 ms) | **78.35 ms** *(beats 40MB LSD!)* | **3.88×** |
| 21 | `int32 / scaling_random / N=100M` (400 MB) | `pdqsort` (3,270.7 ms) | **950.5 ms** *(beats 400MB LSD!)* | **3.44×** |
| 22 | `int64 / random_full64 / N=1M` | `pdqsort` (27.90 ms) | **13.37 ms** *(KEY: 10.38 ms!)* | **2.09×** |
| 23 | `float / random_f32 / N=1M` | `pdqsort` (34.14 ms) | **8.26 ms** | **4.13×** |
| 24 | `double / random_f64 / N=1M` | `pdqsort` (34.22 ms) | **14.18 ms** | **2.41×** |

**Summary:** **24 / 24 (100% win rate)**, **2.67× geometric mean speedup** across all 14 distributions at $N = 10^6$ (up from `2.09×` in `v2.1`!), and **3.44× over `pdqsort` / 8.61× over `std::sort`** at $N = 10^8$ (400 MB) — even beating 400-MB-RAM `LSDRadix_11bit` (`974.0 ms`) strictly in-place!

---

## Major Benchmark 3 — 100% Clean Sweep (14 / 14 vs. $O(N)$ `LSDRadix` & 21 / 21 vs. `MSDSkaSort`, `v4.0.0`)

- **In-Place Key-Aware Sweep (`SingularitySort-KEY` v4.0.0 vs. `MSDSkaSort`):** **21 / 21 wins (100%)**, from **1.86× to 43.14×** faster (`26.74×` on `small_domain`, `19.90×` on `heldout_sparse_bits`, `2.42×` at $10^7$, `1.86×` at $10^8$).
- **14 / 14 (100%) Clean Sweep over $O(N)$-RAM `LSDRadix_11bit` across ALL 14 $N = 10^6$ distributions** in strictly $O(1)$ space (`random_full32`: `5.78` vs `7.88 ms` = `1.36×`; `small_domain`: `0.568` vs `5.86 ms` = `10.31×`; `heldout_sparse_bits`: `0.983` vs `8.49 ms` = `8.64×`)!
- **4-Thread Strictly $O(1)$-Space Parallel Scaling (`random_full32`, Ryzen 5 5500H):**
  - At **1M `int32_t`:** **`3.97 ms`** (`252.2 ME/s`, **7.05×** over `pdqsort`)
  - At **10M `int32_t` (40 MB):** **`40.83 ms`** (`244.9 ME/s`, **7.45×** over `pdqsort`, **17.5×** over `std::sort`)
  - At **100M `int32_t` (400 MB):** **`496.7 ms`** (`201.3 ME/s`, **6.58×** over `pdqsort`, **16.5×** over `std::sort`)!

---

## Project Structure

```text
sorting-singularity/
├── README.md
├── CMakeLists.txt
├── research/
│   ├── literature_review.md          # Phase 1: Fundamental limits & 15-algorithm taxonomy
│   ├── hypotheses.md                 # Phases 2–3: Opportunities & 10 scored candidates
│   ├── experiment_log.md             # Phase 6: 5-iteration optimization ablation log
│   └── mathematical_analysis.md      # Phase 8: Formal definitions, 4 proofs & complexity
├── algorithms/
│   ├── avx2_kernels.hpp              # Shared AVX2 LUT partitioners, Bitonic & Eytzinger kernels
│   ├── baselines.hpp                 # Independent std::sort, pdqsort, TimSort, LSD/MSD Radix
│   ├── candidate_01.cpp/.hpp         # VxQuickSort (AVX2-LUT + Bitonic leaves)
│   ├── candidate_02.cpp/.hpp         # EytzingerVxSampleSort (16-way gather-free Eytzinger)
│   ├── candidate_03.cpp/.hpp         # EntroSort (BMI2 PEXT/PDEP + adaptive MSD hybrid)
│   ├── final_algorithm.cpp/.hpp      # SingularitySort (evolved CMP, KEY, STR16, PAR4 engines)
│   └── pext_radix.cpp/.hpp           # Generalized Multi-Pass BMI2 PEXT/PDEP Radix (InPlace & LSD)
├── benchmarks/
│   ├── datasets.cpp/.hpp             # 14 distributions (11 dev + 3 held-out) & 5 data types
│   ├── benchmark.cpp                 # Full statistical benchmark lab (up to 10^8 elements)
│   ├── sota_head_to_head.cpp         # 15-seed head-to-head vs Intel x86-simd-sort, IPS4o, ska_sort
│   ├── sota_ska_wrapper.cpp/.hpp     # C++17 wrapper for unmodified upstream ska_sort.hpp
│   ├── ablation_dev.cpp              # Dev-only ablation runner (excludes held-out sets)
│   └── results/
│       ├── initial_results.csv
│       ├── final_results.csv
│       ├── sota_head_to_head.csv
│       ├── performance_summary.png
│       └── sota_pext_breakthrough.png
├── tests/
│   ├── correctness.cpp               # Edge cases, negatives, INT_MIN/MAX, NaNs, stability
│   ├── adversarial.cpp               # Anti-quicksort, push-front, 99%-skew, sawtooth killers
│   ├── stress.cpp                    # 1,000-trial x 10-algorithm differential fuzzing
│   ├── audit_torture.cpp             # 7-part extreme adversarial audit + 2,000 fuzz + 8T stress
│   └── v3_comprehensive.cpp          # CPUID, unsigned, Micro-LSD, IEEE-754, KV stability, parallel
├── include/singularity/              # Clean public C++20 headers (FetchContent / find_package ready)
│   ├── types.hpp                     # FixedStr16 & KeyValue<K, V> (zero benchmark dependency)
│   ├── cpu_dispatch.hpp              # Runtime CPUID + Zen 1/2 microcode PEXT guard
│   ├── pext_radix.hpp                # PextRadix v3 (i32/u32/i64/u64/f32/f64, KV, parallel)
│   └── singularity_sort.hpp          # Unified singularity::sort<T>() & Singularity-VQ API
├── paper/
│   ├── pextradix.tex                 # arXiv / SEA / ALENEX LaTeX manuscript
│   └── references.bib                # Complete SOTA bibliography
└── analysis/
    ├── analyze_results.py            # Reproducible statistical & plotting script
    ├── plot_sota_breakthrough.py     # Generates sota_pext_breakthrough.png
    ├── requirements.txt              # Pinned Python analysis dependencies
    ├── comparison.csv                # Machine-readable speedup & confidence table
    ├── performance_report.md         # Phase 9 competitive evaluation (24/24 & 21/21 sweeps)
    └── sota_head_to_head_report.md   # Peer-review SOTA report & PEXT Decomposition Theorem
```

---

## Build & Reproducibility Instructions

### Prerequisites
- C++20 compiler (MSVC 19.3x+, Clang 15+, or GCC 12+) and CMake 3.20+
- Hardware acceleration targets x86-64 with **AVX2 + fast BMI2** (Intel Haswell+ / AMD Zen 3+); legacy x86-64 / AMD Zen 1–2 / non-x86 CPUs fall back safely at runtime or with `-DSINGULARITY_ENABLE_NATIVE_ARCH=OFF`.

### Build & Run All 5 Verification Suites (Linux / macOS / Windows Developer Command Prompt)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### Build Zero-`SIGILL` Portable Fallback or Sanitizer (ASan + UBSan) Suite
```bash
# Portable baseline build (no AVX2/BMI2 flags required)
cmake -S . -B build_portable -G Ninja -DCMAKE_BUILD_TYPE=Release -DSINGULARITY_ENABLE_NATIVE_ARCH=OFF
cmake --build build_portable && ctest --test-dir build_portable --output-on-failure

# ASan + UBSan security build (Linux Clang/GCC)
cmake -S . -B build_asan -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSINGULARITY_ENABLE_SANITIZERS=ON
cmake --build build_asan && ctest --test-dir build_asan --output-on-failure
```

### Run Real-World v3 Benchmarks & Regenerate Plots
```bash
./build/real_world_bench
./build/benchmark_lab final benchmarks/results/final_results.csv
pip install -r analysis/requirements.txt
python analysis/analyze_results.py
```

### Reproduce SOTA Head-to-Head (`benchmarks/sota_head_to_head.cpp`)
Clone the unmodified upstream libraries into `third_party/`:
```cmd
mkdir third_party
git clone --depth 1 https://github.com/intel/x86-simd-sort third_party/x86-simd-sort
git clone --depth 1 https://github.com/ips4o/ips4o third_party/ips4o
git clone --depth 1 https://github.com/skarupke/ska_sort third_party/ska_sort
```
Then compile `benchmarks/sota_ska_wrapper.cpp` (`/std:c++17`) and `benchmarks/sota_head_to_head.cpp` (`/std:c++20 /DENABLE_X86_SIMD_SORT`) against `singularity_core.lib` and run `build\sota_head_to_head.exe`.

---

## Known Limitations & Honest Engineering Boundaries
1. **Stability:** `SingularitySort-CMP`, `SingularitySort-KEY`, `PextRadix_InPlace_O1`, and `pext_radix_kv_inplace` are unstable. `PextRadix_LSD` and `pext_radix_kv_lsd` are strictly stable for arbitrary `(Key, Payload)` records.
2. **ISA Dependency & Runtime Safety:** Accelerated kernels target x86-64 AVX2/AVX-512 + fast hardware BMI2. `include/singularity/cpu_dispatch.hpp` automatically verifies OS `XCR0` + CPUID flags and explicitly excludes slow microcoded AMD Zen 1/2 (`Family 0x17`), falling back cleanly to comparison/portable paths without `SIGILL`.
3. **Dense 64-Bit Random vs. Sparse Active-Bit Entropy:** Standalone radix passes move more bytes than vectorized Quicksort on dense uniform 64-bit random keys ($k = 64$). The v3 unified router `singularity::sort()` resolves this by dispatching $k \le 24$ to **`PextRadix v3`** (with L1 Micro-LSD leaf completion) and $k > 24$ to **`Singularity-VQ`** (zero-spill 4×-unrolled branchless AVX2 / native AVX-512 `vpcompress` partitioner).
4. **Auxiliary Memory on Natural Runs:** `SingularitySort-CMP` uses $O(\log N)$ stack on general inputs, and up to $O(\min(l_1, l_2))$ temporary merge buffer when $\le 32$ natural monotone runs are detected (TLS retention capped at 2 MB; larger merges allocate and immediately free a local buffer).

---

## Citation

If you use `PextRadix` or `Sorting Singularity` in academic research or production systems, please cite using GitHub's **"Cite this repository"** button ([CITATION.cff](CITATION.cff)) or the BibTeX entry below (full LaTeX manuscript in [paper/pextradix.tex](paper/pextradix.tex)):

```bibtex
@software{faez2026pextradix,
  author  = {Muhammad Faez},
  title   = {{PextRadix} and {Singularity-VQ}: Hardware-Compressed Active-Bit Radix and Register-Resident Vectorized Sorting},
  year    = {2026},
  version = {4.0.0},
  license = {Apache-2.0},
  url     = {https://github.com/Fazzbro/sorting-singularity}
}
```

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [SECURITY.md](SECURITY.md) for details.
