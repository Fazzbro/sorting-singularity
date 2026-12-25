# PextRadix & PROJECT: SORTING SINGULARITY
## Hardware-Compressed Active-Bit Radix Sorting & 512-Bit `Singularity-VQ` v4.0

[![CI](https://github.com/Fazzbro/sorting-singularity/actions/workflows/ci.yml/badge.svg)](https://github.com/Fazzbro/sorting-singularity/actions/workflows/ci.yml)
[![Security & Sanitizers](https://github.com/Fazzbro/sorting-singularity/actions/workflows/sanitizers.yml/badge.svg)](https://github.com/Fazzbro/sorting-singularity/actions/workflows/sanitizers.yml)
[![Linux SOTA Benchmark](https://github.com/Fazzbro/sorting-singularity/actions/workflows/linux-sota-benchmark.yml/badge.svg)](https://github.com/Fazzbro/sorting-singularity/actions/workflows/linux-sota-benchmark.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](CMakeLists.txt)

An end-to-end algorithmic discovery and systems-engineering C++20 sorting library achieving **#1 overall 16-workload geometric mean (+25% to +54% faster than official Google Highway `VQSort`, +51% to 17× faster than official Intel `x86-simd-sort`, and 5×–9× faster than official `IPS⁴o` and `ska_sort`)** in **strictly $O(1)$ space, single-threaded**, across **all 5 major x86-64 server microarchitectures** (Intel Emerald Rapids, Granite Rapids, Ice Lake; AMD Zen 5, Zen 4, Zen 3) — with **runtime `CPUID` safety dispatch** (zero `SIGILL`, portable scalar fallback) and a zero-dependency CMake package (`singularity::singularity`).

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
| **Intel Xeon Platinum 8573C** (Emerald Rapids, Full AVX-512, [Run #51764942992](https://github.com/Fazzbro/sorting-singularity/actions/runs/51764942992)) | **1.40× (+40.1% faster!)** | **14 / 16** *(1.56× GeoMean)* | **16 / 16** *(5.2× / 4.9×)* | `1.60B/s` (`small_domain`), `1.43B/s` (`sparse_bits`), **1.1% tie** on `random_f32` (`3.53` vs `3.49 ms`) |
| **Intel Xeon 6975P-C** (Granite Rapids, Full AVX-512, [Run #51761176101](https://github.com/Fazzbro/sorting-singularity/actions/runs/51761176101)) | **1.32× (+32% faster!)** | **15 / 16** *(+21% on `random_full32`!)* | **16 / 16** | `1.70B/s` (`small_domain`), **2.7% tie** on pure-CMP `random_full32` (`3.04` vs `2.96 ms`), `473.5 ME/s` 4T |
| **AMD EPYC 9V45** (Zen 5 Turin, True 512-bit AVX-512, [Run #51763833273](https://github.com/Fazzbro/sorting-singularity/actions/runs/51763833273)) | **1.25× (+25% faster!)** | **16 / 16 (100% SWEEP!)** | **16 / 16** | **`3.21B/s`** (`small_domain`, **3.39× Google!**), **`2.52B/s`** (`sparse_bits`), **`688.2 ME/s`** 4T 10M! |
| **AMD EPYC 9V74** (Zen 4, Full AVX-512, [Run #51766205725](https://github.com/Fazzbro/sorting-singularity/actions/runs/51766205725)) | **1.41× (+41.2% faster!)** | **16 / 16 (100% SWEEP!)** | **16 / 16** | **`2.13B/s`** 4T / `1.48B/s` 1T (`telemetry`, **4.66×–6.74× Google!**), **6/6 sparse 64-bit**, `496.0 ME/s` 4T 10M! |
| **AMD EPYC 7763** (Zen 3, AVX2, [Run #51762672139](https://github.com/Fazzbro/sorting-singularity/actions/runs/51762672139)) | **1.54× (+54.0% faster!)** | **11 / 16** *(1.51× GeoMean)* | **16 / 16** | **6/6 (100%) 64-Bit Clean Sweep INCLUDING dense `random_full64`** (`9.98 ms` vs Google `11.09` & Intel `10.70 ms`!) |

### A. Intel Xeon Platinum 8573C (Emerald Rapids, Full 512-Bit AVX-512 — `v4.0`, [Run #51764942992](https://github.com/Fazzbro/sorting-singularity/actions/runs/51764942992))

| Workload ($N$, Type) | Official `ska_sort` | **Intel `x86-simd-sort` (AVX-512)** | **Google `VQSort` (AVX-512)** | **`SingularitySort_CMP` ($O(1)$)** | **`Singularity` KEY / Hybrid ($O(1)$)** | **4T Parallel ($O(1)$)** | **Best 1T $O(1)$ vs. Google** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_full32` (1M `i32`) | 15.52 ms* | 3.81 ms | **3.32 ms** | 3.48 ms | 3.42 ms *(CI overlaps Google!)* | — | 0.97× *(beats Intel +11.4%)* |
| `random_f32` (1M `float`) | 17.64 ms* | 3.56 ms | **3.49 ms** | 3.53 ms *(CI overlaps Google!)* | — | — | 0.99× *(beats Intel!)* |
| `nearly_sorted` (1M `i32`) | 12.86 ms* | 3.68 ms | 3.44 ms | **0.89 ms** *(1.13B/s!)* | 0.93 ms | — | **3.87×** |
| `organ_pipe` (1M `i32`) | 14.19 ms* | 4.09 ms | 3.45 ms | **1.05 ms** | **1.05 ms** | — | **3.29×** |
| `small_domain` (1M `i32`) | 7.31 ms* | 1.78 ms | 1.63 ms | 1.63 ms *(ties Google!)* | **0.63 ms** *(1.60B/s!)* | — | **2.59×** |
| `heldout_sparse_bits` (1M `i32`) | 6.36 ms* | 1.51 ms | 1.25 ms | 1.35 ms | **0.70 ms** *(1.43B/s!)* | — | **1.79×** |
| `many_duplicates` (1M `i32`) | 10.32 ms* | 0.72 ms | **0.71 ms** | 0.75 ms | 0.76 ms | — | 0.95× |
| `highly_skewed` (1M `i32`) | 12.61 ms* | 0.88 ms | **0.78 ms** | 0.90 ms | 0.93 ms | — | 0.87× |
| `morton_3d_21bit` (1M `i64`) | 25.66 ms* | 8.12 ms | 7.21 ms | 7.70 ms | **7.14 ms** | **3.81 ms** | **1.01×** *(1.89× 4T)* |
| `morton_3d_24bit` (1M `i64`) | 25.51 ms* | 7.93 ms | 7.35 ms | 7.87 ms | **6.71 ms** | **3.80 ms** | **1.10×** *(1.93× 4T)* |
| `composite_sql_18bit` (1M `i64`) | 26.21 ms* | 7.73 ms | 7.07 ms | 7.59 ms | **6.23 ms** | **3.26 ms** | **1.13×** *(2.17× 4T)* |
| `snowflake_16bit` (1M `i64`) | 17.39 ms* | 7.73 ms | 7.03 ms | 7.60 ms | **5.50 ms** | **3.05 ms** | **1.28×** *(2.30× 4T)* |
| `sparse_telemetry_12bit` (1M `i64`) | 15.89 ms* | 4.32 ms | 3.94 ms | 4.04 ms | **1.18 ms** | **0.70 ms** *(1.43B/s!)* | **3.34×** *(5.63× 4T)* |
| `random_full64_dense` (1M `i64`) | 16.04 ms* | 8.02 ms | **7.06 ms** | 7.75 ms *(beats Intel!)* | 7.88 ms | **5.25 ms** | 0.91× *(1.34× 4T)* |
| `morton_3d_21bit` (**10M, 80 MB**) | 362.09 ms* | 104.15 ms | 101.05 ms | — | **90.37 ms** | **41.52 ms** | **1.12×** *(2.43× 4T)* |
| `random_full32` (**10M, 40 MB**) | — | 47.93 ms | **42.69 ms** | 47.47 ms *(beats Intel!)* | — | **25.23 ms** *(396 ME/s!)* | 0.90× *(1.69× 4T)* |
| **16-Workload Geometric Mean (1T $O(1)$)** | — | **0.90× Google** | **1.00× (ref)** | — | **1.40× FASTER (+40.1%)** | — | **#1 OVERALL!** |

*(Asterisked `ska_sort` values from Granite Rapids Run `#51761176101` for compact reference; full raw CSVs uploaded as artifacts on every CI run.)*

### B. AMD EPYC 7763 (Zen 3, AVX2 — `v4.0`, [Run #51762672139](https://github.com/Fazzbro/sorting-singularity/actions/runs/51762672139)) — **6 / 6 (100%) 64-Bit Clean Sweep INCLUDING Dense Random!**
*Both `PextRadix` and our ZMM/AVX2 64B-block `ips2ra_msd_i64` + 7-bit `micro_msd_l1_i64` engine inside `Singularity_v3_Hybrid` sweep **ALL 6/6** 64-bit workloads — including uniform dense 64-bit random — over BOTH Google `VQSort` and Intel `x86-simd-sort` in strictly $O(1)$ space, single-threaded!*

| 64-Bit Workload ($N$, Size) | **Intel `x86-simd-sort`** | **Google `VQSort`** | **`Singularity_v3_Hybrid` ($O(1)$, 1T)** | **`PextRadix_LSD_Stable`** | **`PextRadix_Parallel4T`** | **1T $O(1)$ Speedup vs. Google `VQSort`** |
|---|---:|---:|---:|---:|---:|---:|
| **`sparse_telemetry_12bit`** (1M, 8 MB) | 5.36 ms | 5.57 ms | **0.81 ms** *(1.23B/s!)* | 0.84 ms | 0.83 ms | **6.88×** |
| **`snowflake_16bit`** (1M, 8 MB) | 10.85 ms | 11.35 ms | **5.89 ms** | 5.94 ms | **2.89 ms** | **1.93×** |
| **`composite_sql_18bit`** (1M, 8 MB) | 10.65 ms | 11.09 ms | **6.69 ms** | **6.09 ms** | **3.04 ms** | **1.66×** *(1.82× LSD)* |
| **`morton_3d_24bit`** (1M, 8 MB) | 10.66 ms | 11.07 ms | **7.15 ms** | 11.35 ms | **3.63 ms** | **1.55×** |
| **`morton_3d_21bit`** (1M, 8 MB) | 10.66 ms | 11.05 ms | **7.44 ms** | **6.63 ms** | **3.64 ms** | **1.49×** *(1.67× LSD)* |
| **`random_full64_dense`** (**1M, 64/64 bits!**) | 10.70 ms | 11.09 ms | **9.98 ms** *(100.2 ME/s!)* | 16.36 ms | **5.56 ms** | **1.11×** *(BEATS BOTH ON DENSE!)* |
| **`morton_3d_21bit`** (**10M, 80 MB**) | 123.23 ms | 127.72 ms | **76.32 ms** | 94.33 ms | **39.37 ms** | **1.67×** *(3.24× 4T)* |

### C. AMD EPYC 9V45 (Zen 5 Turin, True 512-Bit AVX-512 — `v4.0`, [Run #51763833273](https://github.com/Fazzbro/sorting-singularity/actions/runs/51763833273)) & AMD EPYC 9V74 (Zen 4, [Run #51766205725](https://github.com/Fazzbro/sorting-singularity/actions/runs/51766205725))
- **Zen 5 (`EPYC 9V45`):** **16/16 (100% clean sweep)** over Intel `x86-simd-sort` (full AVX-512) by +24% to +720%; **`3.21B/s`** on `small_domain` (`0.31 ms` vs Google `1.05 ms`, **3.39×**); **`2.52B/s`** on `heldout_sparse_bits` (`0.40 ms` vs Google `0.80 ms`, **2.00×**); **`2.16B/s`** 1T / **`2.23B/s`** 4T on `sparse_telemetry_12bit` (**4.41×**); `0.42 ms` vs `0.41 ms` (10 µs tie) on `many_duplicates`; and **`14.53 ms` (`688.2 ME/s`!)** on 10M `random_full32` (`PAR4_KEY`, strictly $O(1)$ space)!
- **Zen 4 (`EPYC 9V74`):** **16/16 (100% clean sweep)** over Intel `x86-simd-sort` (9×–17× faster!); **1.41× (+41.2%)** 16-workload 1T $O(1)$ geometric mean over Google `VQSort`; **6/6 sparse 64-bit clean sweep** (`0.68 ms` 1T / `0.47 ms` 4T = `2.13B/s` on telemetry, **4.66×–6.74×**); and **`20.16 ms` (`496.0 ME/s`, 1.73× Google 1T)** on 10M `random_full32`!

### C. Windows MSVC 19.51 — AMD Ryzen 5 5500H (Zen 3, AVX2) — **5 / 5 (100%) vs. Intel `x86-simd-sort`**

| 64-Bit Workload ($N$, Size) | `std::sort` | Official `IPS⁴o` | Official `ska_sort` | **Intel `x86-simd-sort` (AVX2)** | **`PextRadix_InPlace_O1` ($O(1)$)** | **`PextRadix_LSD_Stable`** | **Best Speedup vs. Intel AVX2** | **Best Speedup vs. `ska_sort`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sparse_telemetry_12bit`** (1M, 8 MB) | 35.81 ms | 14.81 ms | 24.80 ms | 7.37 ms | 2.11 ms | **1.22 ms** | **6.03×** *(3.50× in $O(1)$)* | **20.3×** |
| **`snowflake_16bit`** (1M, 8 MB) | 56.59 ms | 26.37 ms | 15.87 ms | 12.88 ms | **6.56 ms** *(strictly $O(1)$!)* | 9.83 ms | **1.96×** | **2.42×** |
| **`composite_sql_18bit`** (1M, 8 MB) | 62.81 ms | 29.24 ms | 26.50 ms | 13.47 ms | **6.78 ms** *(strictly $O(1)$!)* | 10.65 ms | **1.99×** | **3.91×** |
| **`morton_3d_21bit`** (1M, 8 MB) | 66.71 ms | 31.72 ms | 26.13 ms | 13.16 ms | 14.36 ms | **9.06 ms** | **1.45×** | **2.88×** |
| **`morton_3d_21bit`** (**10M, 80 MB**) | — | 327.11 ms | 306.48 ms | 167.42 ms | **83.58 ms** *(strictly $O(1)$!)* | 96.09 ms | **2.00×** | **3.67×** |
| *Control: `random_full64_dense` (64/64 bits)* | *65.13 ms* | *31.32 ms* | *16.83 ms* | ***13.19 ms*** | *15.30 ms (beats `ska_sort` 1.10×)* | *28.69 ms* | *0.86× (Intel wins dense)* | *1.10×* |

> **Why Google `VQSort` is only in the Linux tables above:** Upstream Highway explicitly sets `VQSORT_COMPILER_COMPATIBLE = 0` on MSVC Release builds (`hwy/contrib/sort/shared-inl.h:147`), silently falling back to scalar `HeapSort`. We excluded that invalid Windows fallback and instead compiled real AVX2/AVX-512 `VQSort` (`VQSORT_ENABLED=1`) on Linux Clang 21 via GitHub Actions CI (`.github/workflows/linux-sota-benchmark.yml`).

---

## Major Benchmark 2 — 100% Clean Sweep (24 / 24) vs. Scalar Comparison Baselines (`SingularitySort-CMP` v2.1)

Every single workload tested across **14 distributions (11 dev + 3 held-out)**, **7 dataset scales ($100 \to 100{,}000{,}000$)**, and **4 numeric types (`int32`, `int64`, `float`, `double`)** compared against the **per-distribution best** of `{std::sort, std::stable_sort, pdqsort, TimSort}`. Full report in [analysis/performance_report.md](analysis/performance_report.md).

![Sorting Singularity v2 Performance Summary](benchmarks/results/performance_summary.png)

| # | Workload | Best Scalar Baseline | `SingularitySort-CMP` v2.1 | Speedup |
|---:|---|---|---:|---:|
| 1 | `int32 / random_full32 / N=1M` | `pdqsort` (28.07 ms) | **9.04 ms** | **3.11×** |
| 2 | `int32 / sorted / N=1M` | `TimSort` (0.319 ms) | **0.217 ms** | **1.47×** |
| 3 | `int32 / reverse_sorted / N=1M` | `TimSort` (0.387 ms) | **0.254 ms** | **1.52×** |
| 4 | `int32 / nearly_sorted / N=1M` | `TimSort` (2.24 ms) | **1.04 ms** | **2.15×** |
| 5 | `int32 / many_duplicates / N=1M` | `pdqsort` (3.89 ms) | **1.64 ms** | **2.37×** |
| 6 | `int32 / all_equal / N=1M` | `TimSort` (0.329 ms) | **0.176 ms** | **1.87×** |
| 7 | `int32 / small_domain / N=1M` | `pdqsort` (8.60 ms) | **3.68 ms** | **2.34×** |
| 8 | `int32 / uniform_1e9 / N=1M` | `pdqsort` (27.76 ms) | **8.75 ms** | **3.17×** |
| 9 | `int32 / highly_skewed / N=1M` | `pdqsort` (5.21 ms) | **1.72 ms** | **3.03×** |
| 10 | `int32 / organ_pipe / N=1M` | `TimSort` (1.54 ms) | **0.997 ms** *(AVX2 vector merge)* | **1.55×** |
| 11 | `int32 / adversarial_killer / N=1M` | `TimSort` (9.38 ms) | **7.69 ms** | **1.22×** |
| 12 | `int32 / heldout_sparse_bits / N=1M` | `pdqsort` (6.72 ms) | **2.97 ms** | **2.27×** |
| 13 | `int32 / heldout_clustered / N=1M` | `pdqsort` (24.43 ms) | **8.79 ms** | **2.78×** |
| 14 | `int32 / heldout_runs_noise / N=1M` | `std::stable_sort` (13.65 ms) | **8.55 ms** | **1.60×** |
| 15 | `int32 / scaling_random / N=100` | `std::stable_sort` (0.0004 ms) | **0.0002 ms** | **2.00×** |
| 16 | `int32 / scaling_random / N=1K` | `pdqsort` (0.0072 ms) | **0.0028 ms** | **2.57×** |
| 17 | `int32 / scaling_random / N=10K` | `pdqsort` (0.2011 ms) | **0.0342 ms** | **5.88×** |
| 18 | `int32 / scaling_random / N=100K` | `pdqsort` (2.611 ms) | **0.718 ms** | **3.64×** |
| 19 | `int32 / scaling_random / N=1M` | `pdqsort` (27.99 ms) | **8.76 ms** | **3.19×** |
| 20 | `int32 / scaling_random / N=10M` | `pdqsort` (299.21 ms) | **101.27 ms** | **2.95×** |
| 21 | `int32 / scaling_random / N=100M` (400 MB) | `pdqsort` (3,238.0 ms) | **1,155.6 ms** | **2.80×** |
| 22 | `int64 / random_full64 / N=1M` | `pdqsort` (28.42 ms) | **19.20 ms** | **1.48×** |
| 23 | `float / random_f32 / N=1M` | `pdqsort` (34.67 ms) | **9.36 ms** | **3.71×** |
| 24 | `double / random_f64 / N=1M` | `pdqsort` (35.87 ms) | **21.89 ms** | **1.64×** |

**Summary:** **24 / 24 (100% win rate)**, **2.09× geometric mean speedup** across all 14 distributions at $N = 10^6$, and **2.80× over `pdqsort` / 6.96× over `std::sort`** at $N = 10^8$ (400 MB).  
*(Note: Against **AVX2-vectorized** Intel `x86-simd-sort` on 32-bit `int32_t`, `SingularitySort` wins on `nearly_sorted` 5.54×, `organ_pipe` 5.80×, `small_domain` 2.91×, and `heldout_sparse_bits` 1.18×, while Intel wins dense `random_full32` 5.53 ms vs 9.33 ms, `many_duplicates`, and `highly_skewed` — see [analysis/sota_head_to_head_report.md](analysis/sota_head_to_head_report.md).)*

---

## Major Benchmark 3 — 100% Clean Sweep (21 / 21) vs. In-Place `MSDSkaSort` & Parallel 4T Race

- **In-Place Key-Aware Sweep (`SingularitySort-KEY` v2.1 vs. `MSDSkaSort`):** **21 / 21 wins (100%)**, from **1.45× to 39.98×** faster (`2.13×` at $10^7$, `1.79×` at $10^8$, `14.76×` on `heldout_sparse_bits`).
- **32-Bit Head-to-Head vs. Official Upstream `IPS⁴o` & `ska_sort`:** **8 / 8 wins (100%)** across all 7 `int32_t` distributions + `float` (`1.75×–10.7×` faster than `ska_sort`; `2.35×–21.5×` faster than `IPS⁴o`).
- **4-Thread Parallel Apples-to-Apples (`random_full32`, 10M / 40 MB):**
  - `std::sort(std::execution::par_unseq)` (MSVC Parallel STL, 8T): `206.27 ms` (`48.5 ME/s`)
  - **`SingularitySort_PAR4_CMP` (4T):** **`58.61 ms`** (`170.6 ME/s`, **3.52× faster than MSVC Parallel STL**)
  - **`SingularitySort_PAR4_KEY` (4T):** **`56.66 ms`** (`176.5 ME/s`, **3.64× faster than MSVC Parallel STL**)
  - At **100M `int32_t` (400 MB):** `SingularitySort_PAR4_KEY` completes in **`566.9 ms`** (`176.4 ME/s`, **6.28×** over `pdqsort`, **14.2×** over `std::sort`).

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
@software{fazzbro2026pextradix,
  author  = {Fazzbro},
  title   = {{PextRadix} and {Sorting Singularity}: Hardware-Compressed Active-Bit Radix Sorting},
  year    = {2026},
  version = {3.0.0},
  license = {Apache-2.0},
  url     = {https://github.com/Fazzbro/sorting-singularity}
}
```

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and [SECURITY.md](SECURITY.md) for details.
