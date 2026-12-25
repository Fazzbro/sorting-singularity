# Peer-Review SOTA Evaluation & `v4.0.0` Multi-Architecture Report

**Hardware & Compilers Verified (5 Server CPUs + 1 Consumer Workstation / 2 OSes / 2 Compilers):**
1. **Intel Xeon 6973P-C** (Granite Rapids, Full AVX-512 + BMI2, Linux Clang 21 `-O3 -march=native`) — **Exact `v4.0.0`** [Run #51767405844](https://github.com/Fazzbro/sorting-singularity/actions/runs/51767405844)
2. **Intel Xeon Platinum 8573C** (Emerald Rapids, Full AVX-512 + BMI2, Linux Clang 21 `-O3 -march=native`) — **Exact `v4.0.0`** [Run #51771844977](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771844977)
3. **AMD EPYC 9V74** (Zen 4, Full AVX-512 + BMI2, Linux Clang 21 `-O3 -march=native`) — **Exact `v4.0.0`** [Run #51766205725](https://github.com/Fazzbro/sorting-singularity/actions/runs/51766205725)
4. **AMD EPYC 7763** (Zen 3, AVX2 + Hardware BMI2, Linux Clang 21 `-O3 -march=native`) — **Exact `v4.0.0`** [Run #51771852944](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771852944)
5. **AMD EPYC 9V45** (Zen 5 Turin, Native 512-bit AVX-512 + BMI2, Linux Clang 21 `-O3 -march=native`) — `v4.7` [Run #51763833273](https://github.com/Fazzbro/sorting-singularity/actions/runs/51763833273)
6. **AMD Ryzen 5 5500H** (Zen 3, 4C/8T, AVX2 + BMI2, Windows 11, MSVC 19.51 `/O2 /Oi /Ot /arch:AVX2`) — **Exact `v4.0.0`** local suite

**Pinned Official Upstream SOTA Baselines (Unmodified):**
- **Google Highway `VQSort`** (`google/highway` @ `fd647c28`, `VQSORT_ENABLED=1` on Linux Clang 21; excluded from Windows MSVC where upstream sets `VQSORT_COMPILER_COMPATIBLE=0` and falls back to scalar `HeapSort`)
- **Intel `x86-simd-sort`** (`intel/x86-simd-sort` @ `f752fdfc`, full AVX-512 / AVX2)
- **Official `IPS⁴o`** (`ips4o/ips4o` @ `1ceaeda6`, sequential single-threaded build)
- **Official `ska_sort`** (`skarupke/ska_sort` @ `2c14d4bf`)
- **`std::sort` / `std::stable_sort`** (`libstdc++` on Linux, MSVC STL on Windows)

**Verification & Statistical Protocol:** **5/5 CTest suites passed** across Linux Clang, Linux GCC, Windows MSVC, and Portable Scalar builds, with **0 errors under ASan, UBSan, TSan, and CodeQL**. Every $N = 10^6$ workload runs **15 independent random seeds** (5 seeds at $N = 10^7$), reporting medians and empirical 95% confidence intervals with post-sort sortedness and 64-bit multiset checksum verification.

---

## 1. Cross-Architecture `v4.0.0` Scorecard (16 Workloads, Strictly $O(1)$ Space, 1T)

![PextRadix & Singularity-VQ v4.0.0 vs Official SOTA](../benchmarks/results/sota_pext_breakthrough.png)

| Server CPU Microarchitecture | GitHub Actions Run (Tag) | 16-Workload 1T $O(1)$ GeoMean vs. Google `VQSort` | Wins vs. Intel `x86-simd-sort` | Notable Highlights |
|---|---|---:|---:|---|
| **Intel Xeon 6973P-C** (Granite Rapids, AVX-512) | [#51767405844](https://github.com/Fazzbro/sorting-singularity/actions/runs/51767405844) (`v4.0.0`) | **1.41× (+40.5%)** | **16 / 16** *(1.70×)* | `random_full32` `3.15` vs `3.11 ms` (1.3% tie, +33.3% vs Intel), `random_full64_dense` `6.94` vs `6.85 ms` (1.3% tie!), `nearly_sorted` `3.98×`, `telemetry` `3.50×`, 6/6 sparse 64-bit |
| **Intel Xeon Platinum 8573C** (Emerald Rapids, AVX-512) | [#51771844977](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771844977) (`v4.0.0`) | **1.35× (+35.2%)** | **16 / 16** *(2.07×)* | `nearly_sorted` `3.53×`, `telemetry` `3.40×` (`1.37B/s` 4T), `small_domain` `1.43B/s`, `10M PAR4_CMP` `23.82 ms` (`419.8 ME/s`) |
| **AMD EPYC 9V74** (Zen 4, AVX-512) | [#51766205725](https://github.com/Fazzbro/sorting-singularity/actions/runs/51766205725) (`v4.0.0`) | **1.41× (+41.2%)** | **16 / 16** | 6/6 sparse 64-bit sweep (`telemetry` `0.68 ms` 1T / `0.47 ms` 4T = `2.13B/s`, `4.66×–6.74×`), `organ_pipe` `3.27×`, `10M PAR4_KEY` `20.16 ms` (`496.0 ME/s`) |
| **AMD EPYC 9V45** (Zen 5 Turin, True 512b) | [#51763833273](https://github.com/Fazzbro/sorting-singularity/actions/runs/51763833273) (`v4.7`) | **1.25× (+25.0%)** | **16 / 16** | `small_domain` **`3.21B/s`** (`3.39×`), `sparse_bits` **`2.52B/s`** (`2.00×`), `telemetry` **`2.16B/s`** (`4.41×`), `10M PAR4_KEY` **`14.53 ms` (`688.2 ME/s`)** |
| **AMD EPYC 7763** (Zen 3, AVX2) | [#51771852944](https://github.com/Fazzbro/sorting-singularity/actions/runs/51771852944) (`v4.0.0`) | **1.64× (+64.2%)** | **11 / 16** *(1.73×)* | **7/7 (100%) 64-bit clean sweep INCLUDING dense `random_full64_dense` (`9.96 ms` vs Google `11.08 ms` & Intel `10.71 ms`!)**, `telemetry` `6.65×` |

---

## 2. Full 16-Workload AVX-512 Breakdown — Intel Xeon 6973P-C (Granite Rapids, Exact `v4.0.0`, Run `#51767405844`)

| Workload ($N$, Type) | `std::sort` | `IPS⁴o` | `ska_sort` | **Intel SIMD** | **Google `VQSort`** | **Ours 1T $O(1)$** | **4T $O(1)$** | **1T vs. Google** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random_full32` (1M `i32`) | 61.78 ms | 24.25 ms | 16.26 ms | 4.20 ms | **3.11 ms** | 3.15 ms | — | 0.99× *(+33% vs Intel)* |
| `random_f32` (1M `float`) | 69.47 ms | 25.89 ms | 18.45 ms | 3.74 ms | **3.36 ms** | 3.47 ms | — | 0.97× *(+8% vs Intel)* |
| `nearly_sorted` (1M `i32`) | 7.28 ms | 15.88 ms | 13.18 ms | 4.07 ms | 3.22 ms | **0.81 ms** | — | **3.98×** |
| `organ_pipe` (1M `i32`) | 49.32 ms | 19.61 ms | 15.16 ms | 4.43 ms | 3.27 ms | **1.04 ms** | — | **3.14×** |
| `small_domain` (1M `i32`) | 36.38 ms | 8.72 ms | 7.66 ms | 2.01 ms | 1.53 ms | **0.63 ms** | — | **2.43×** |
| `heldout_sparse_bits` (1M `i32`) | 31.51 ms | 6.85 ms | 6.64 ms | 1.56 ms | 1.18 ms | **0.67 ms** | — | **1.76×** |
| `many_duplicates` (1M `i32`) | 21.06 ms | 4.59 ms | 10.71 ms | 0.84 ms | **0.65 ms** | 0.73 ms | — | 0.89× *(+15% vs Intel)* |
| `highly_skewed` (1M `i32`) | 22.37 ms | 5.37 ms | 13.21 ms | 0.97 ms | **0.72 ms** | 0.88 ms | — | 0.82× *(+10% vs Intel)* |
| `morton_3d_21bit` (1M `i64`) | 61.82 ms | 25.67 ms | 26.54 ms | 7.79 ms | 6.85 ms | **6.57 ms** | 3.54 ms | **1.04×** *(5.74 ms LSD)* |
| `morton_3d_24bit` (1M `i64`) | 60.17 ms | 24.90 ms | 26.62 ms | 7.58 ms | 6.77 ms | **5.93 ms** | 3.79 ms | **1.14×** |
| `composite_sql_18bit` (1M `i64`) | 59.52 ms | 24.30 ms | 28.28 ms | 7.73 ms | 6.85 ms | **5.89 ms** | 3.08 ms | **1.16×** *(5.18 ms LSD)* |
| `snowflake_16bit` (1M `i64`) | 56.62 ms | 20.92 ms | 17.99 ms | 7.73 ms | 6.97 ms | **5.41 ms** | 3.30 ms | **1.29×** |
| `sparse_telemetry_12bit` (1M `i64`) | 39.58 ms | 10.50 ms | 16.50 ms | 4.46 ms | 3.74 ms | **1.07 ms** | 0.80 ms | **3.50×** |
| `random_full64_dense` (1M `i64`) | 61.96 ms | 26.73 ms | 16.83 ms | 7.78 ms | **6.85 ms** | 6.94 ms | 5.20 ms | 0.99× *(1.3% tie!)* |
| `morton_3d_21bit` (10M, 80 MB) | — | 295.70 ms | 383.50 ms | 100.28 ms | 96.04 ms | **85.74 ms** | 41.49 ms | **1.12×** |
| `random_full32` (10M, 40 MB) | — | 290.68 ms | — | 52.13 ms | **42.06 ms** | 46.59 ms | **24.50 ms** | 0.90× *(408 ME/s 4T)* |

---

## 3. Full 7/7 64-Bit Clean Sweep — AMD EPYC 7763 (Zen 3, AVX2, Exact `v4.0.0`, Run `#51771852944`)

| 64-Bit Workload ($N$, Size) | `IPS⁴o` | `ska_sort` | **Intel AVX2** | **Google `VQSort`** | **Ours 1T $O(1)$** | **`PextRadix` LSD** | **Ours 4T** | **1T vs. Google** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparse_telemetry_12bit` (1M) | 12.82 ms | 28.91 ms | 5.36 ms | 5.59 ms | **0.84 ms** | 0.83 ms | 0.86 ms | **6.65×** |
| `snowflake_16bit` (1M) | 22.51 ms | 14.19 ms | 10.67 ms | 11.18 ms | **5.89 ms** | 6.15 ms | 2.80 ms | **1.90×** |
| `composite_sql_18bit` (1M) | 25.83 ms | 29.03 ms | 10.68 ms | 11.12 ms | **6.70 ms** | 6.19 ms | 3.01 ms | **1.66×** |
| `morton_3d_24bit` (1M) | 27.92 ms | 20.99 ms | 10.67 ms | 11.05 ms | **7.17 ms** | 10.63 ms | 3.68 ms | **1.54×** |
| `morton_3d_21bit` (1M) | 27.65 ms | 31.30 ms | 10.69 ms | 11.05 ms | **7.44 ms** | 6.77 ms | 3.66 ms | **1.49×** |
| `random_full64_dense` (1M) | 27.72 ms | 18.48 ms | 10.71 ms | 11.08 ms | **9.96 ms** | 17.48 ms | 5.55 ms | **1.11×** |
| `morton_3d_21bit` (10M, 80 MB) | 291.37 ms | 348.67 ms | 124.09 ms | 128.38 ms | **77.57 ms** | 99.47 ms | 40.19 ms | **1.66×** |

---

## 4. Local Workstation Real-World & `(Key, Payload)` Suite (AMD Ryzen 5 5500H, MSVC 19.51, Exact `v4.0.0`)

Full raw uncontended log saved in `benchmarks/results/v4_real_world_local.txt`:
- `telemetry_12bit (1M)`: **`1.29 ms`** (`775 ME/s`, **28.50×** vs `std::sort` `36.78 ms`)
- `snowflake_16bit (1M)`: **`5.42 ms`** 1T / **`4.85 ms`** 4T (**9.90×** vs `std::sort`)
- `tpch_sql_18bit (1M)`: **`6.99 ms`** LSD / **`4.74 ms`** 4T (**13.41×** vs `std::sort`)
- `morton_3d_24bit (1M)`: **`6.78 ms`** 1T / **`4.69 ms`** 4T (**13.16×** vs `std::sort`)
- `dense_random_64 (1M)`: **`10.38 ms`** 1T / **`5.82 ms`** 4T (**10.48×** vs `std::sort`)
- `morton_3d_21bit (10M)`: **`79.04 ms`** 1T / **`46.63 ms`** 4T (**15.75×** vs `std::sort`)
- `i32_random_dense (1M)`: **`6.07 ms`** (`164.7 ME/s`, **10.11×** vs `std::sort`)
- `i32_many_dups (1M)`: **`0.551 ms`** (**1.82B/s**, **20.62×** vs `std::sort`)
- `quantized_f64_14b (1M)`: **`10.16 ms`** (**5.81×** vs `std::sort`)
- `kv_sql_18b_16B (1M 16B KV)`: **`13.34 ms`** (`KV-LSD` Stable, **4.76×** vs `std::stable_sort` `63.46 ms`)
