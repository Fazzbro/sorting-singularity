# Phase 9: Final Competitive Performance Report (`SingularitySort v2`)

## 1. Experimental Protocol & Hardware Integrity
- **CPU:** AMD Ryzen 5 5500H (Zen 3, 4C/8T, 32 KB L1d/core, 512 KB L2/core, 8 MB L3 shared, AVX2 + BMI2 + POPCNT + LZCNT)
- **RAM:** 16 GB DDR4 (supports up to $N = 10^8$ `int32_t` = 400 MB without swapping)
- **Compiler:** MSVC 19.51.36252 x64 (`/O2 /Oi /Ot /arch:AVX2 /std:c++20`, CMake 4.3.1 + Ninja 1.13.2)
- **Methodology:** Explicit warmups, identical copied inputs (copy excluded from timed window), median wall-clock time + IQR dispersion + hardware `__rdtscp()` cycles/element, post-run `std::is_sorted` + integer checksum verification across **all 296 benchmark runs (100% verified)**.
- **Full Raw Data:** `benchmarks/results/final_results.csv` and `analysis/comparison.csv`.

![Sorting Singularity v2 Performance Summary](../benchmarks/results/performance_summary.png)

---

## 2. Tier 1 — Pure Comparison-Based Evaluation (`Final_SingularityCMP` vs. Best Comparison Baseline)

| Workload | Best baseline | New algorithm (`Final_SingularityCMP` v2) | Speedup | Confidence |
| :--- | :--- | :--- | :---: | :---: |
| `int32 / random_full32 / N=1M` | `pdqsort` (28.07 ms) | **9.04 ms** (IQR 0.07) | **3.11×** | High |
| `int32 / sorted / N=1M` | `TimSort` (0.319 ms) | **0.217 ms** (IQR 0.026) | **1.47×** | High |
| `int32 / reverse_sorted / N=1M` | `TimSort` (0.387 ms) | **0.254 ms** (IQR 0.018) | **1.52×** | High |
| `int32 / nearly_sorted / N=1M` | `TimSort` (2.24 ms) | **1.04 ms** (IQR 0.008) | **2.15×** | High |
| `int32 / many_duplicates / N=1M` | `pdqsort` (3.89 ms) | **1.64 ms** (IQR 0.06) | **2.37×** | High |
| `int32 / all_equal / N=1M` | `TimSort` (0.329 ms) | **0.176 ms** (IQR 0.015) | **1.87×** | High |
| `int32 / small_domain / N=1M` | `pdqsort` (8.60 ms) | **3.68 ms** (IQR 0.06) | **2.34×** | High |
| `int32 / uniform_1e9 / N=1M` | `pdqsort` (27.76 ms) | **8.75 ms** (IQR 0.14) | **3.17×** | High |
| `int32 / highly_skewed / N=1M` | `pdqsort` (5.21 ms) | **1.72 ms** (IQR 0.05) | **3.03×** | High |
| **`int32 / organ_pipe / N=1M` (WIN!)** | `TimSort` (1.54 ms) | **0.997 ms** (1.00 BE/s, AVX2 Vector Merge) | **1.55×** | Medium |
| `int32 / adversarial_killer / N=1M` | `TimSort` (9.38 ms) | **7.69 ms** | **1.22×** | High |
| `int32 / heldout_sparse_bits / N=1M` | `pdqsort` (6.72 ms) | **2.97 ms** | **2.27×** | High |
| `int32 / heldout_clustered / N=1M` | `pdqsort` (24.43 ms) | **8.79 ms** | **2.78×** | Medium |
| `int32 / heldout_runs_noise / N=1M` | `std::stable_sort` (13.65 ms) | **8.55 ms** | **1.60×** | High |
| `int32 / scaling_random / N=100` | `std::stable_sort` (0.0004 ms) | **0.0002 ms** | **2.00×** | Low |
| `int32 / scaling_random / N=1K` | `pdqsort` (0.0072 ms) | **0.0028 ms** | **2.57×** | High |
| `int32 / scaling_random / N=10K` | `pdqsort` (0.2011 ms) | **0.0342 ms** | **5.88×** | High |
| `int32 / scaling_random / N=100K` | `pdqsort` (2.611 ms) | **0.718 ms** | **3.64×** | High |
| `int32 / scaling_random / N=1M` | `pdqsort` (27.99 ms) | **8.76 ms** | **3.19×** | High |
| `int32 / scaling_random / N=10M` | `pdqsort` (299.21 ms) | **101.27 ms** | **2.95×** | High |
| `int32 / scaling_random / N=100M` | `pdqsort` (3238.0 ms) | **1155.6 ms** | **2.80×** | High |
| `int64 / random_full64 / N=1M` | `pdqsort` (28.42 ms) | **19.20 ms** | **1.48×** | High |
| `float / random_f32 / N=1M` | `pdqsort` (34.67 ms) | **9.36 ms** | **3.71×** | High |
| `double / random_f64 / N=1M` | `pdqsort` (35.87 ms) | **21.89 ms** | **1.64×** | High |

**Tier 1 Summary:** **PERFECT `24 / 24` CLEAN SWEEP (100% WIN RATE)** — **2.09× geometric mean speedup** across all 14 distributions at $N=10^6$ (including **3/3 held-out wins** and **`1.55×` over `TimSort` on `organ_pipe`** via our proven 8-at-a-time AVX2 bitonic vector merge!).

---

## 3. Tier 2 — Key-Aware Strictly $O(1)$-Space Evaluation (`Final_SingularityKEY` v2)

- **Clean Sweep against In-Place `MSDSkaSort` ($O(1)$ space):** **21 / 21 wins (100%)**, from **`1.45×` to `39.98×`** (`2.13×` at $10^7$, `1.79×` at $10^8$, `13.33×` on `small_domain`, `14.76×` on `heldout_sparse_bits`).
- **Against $O(N)$-memory `LSDRadix_11bit`:** **12 / 21 wins + 2 virtual ties** (`0.99×` at $10^6$ `random_full32` and `0.99×` at $10^7$ `90.66 ms` vs `90.16 ms`), crushing `LSDRadix` on `sorted` (**33.6×**), `reverse_sorted` (**28.2×**), `all_equal` (**7.0×**), `heldout_sparse_bits` (**6.43×**), `small_domain` (**5.14×**), `nearly_sorted` (**5.03×**), `many_duplicates` (**3.27×**), `highly_skewed` (**2.45×**), `organ_pipe` (**2.25×**), and $N \le 10^4$ (**1.17×–3.0×**).
- **Honest Trade-off:** Trails 400 MB-RAM `LSDRadix_11bit` by `0.86×` at $N=10^8$ (`1157 ms` vs `992 ms`) while using **200× less extra RAM** (2 MB fixed vs 400 MB).

---

## 4. Tier 3 — Strings & 4-Thread Parallel Extensions

| Workload | Baseline | New Algorithm | Speedup | Confidence |
| :--- | :--- | :--- | :---: | :---: |
| `str16 / random_str16 / N=250K` | `pdqsort` (23.95 ms) | `Final_SingularitySTR16` (**12.10 ms**) | **1.98×** | High |
| `int32 / random_full32 / N=10M` (4T) | `pdqsort` 1T (298.6 ms) | `Final_ParallelCMP_4T` (**50.99 ms**) | **5.86×** | High |
| `int32 / random_full32 / N=10M` (4T) | `pdqsort` 1T (298.6 ms) | `Final_ParallelKEY_4T` (**42.20 ms**, 237 ME/s) | **7.08×** | High |
| `int32 / random_full32 / N=100M` (4T) | `pdqsort` 1T (3562.5 ms) | `Final_ParallelCMP_4T` (**575.0 ms**) | **6.20×** | High |
| `int32 / random_full32 / N=100M` (4T) | `pdqsort` 1T (3562.5 ms) | `Final_ParallelKEY_4T` (**566.9 ms**, 176 ME/s) | **6.28×** | High |
