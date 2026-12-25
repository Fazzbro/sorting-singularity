# Competitive Performance Report (`Sorting Singularity v4.0.0`)

## 1. Experimental Protocol & Hardware Integrity
- **CPU:** AMD Ryzen 5 5500H (Zen 3, 4C/8T, 32 KB L1d/core, 512 KB L2/core, 8 MB L3 shared, AVX2 + Hardware BMI2 + POPCNT + LZCNT)
- **RAM:** 16 GB DDR4 (supports up to $N = 10^8$ `int32_t` = 400 MB without swapping)
- **Compiler:** MSVC 19.51.36252 x64 (`/O2 /Oi /Ot /arch:AVX2 /std:c++20`, CMake + Ninja)
- **Methodology:** Uncontended sequential execution, explicit warmups, identical copied inputs (copy excluded from timed window), median wall-clock time + IQR dispersion + hardware `__rdtscp()` cycles/element, post-run `std::is_sorted` + integer checksum verification across **all 296 benchmark rows (100% verified)**.
- **Full Raw Data:** `benchmarks/results/final_results.csv`, `benchmarks/results/final_v4.csv`, `benchmarks/results/v4_real_world_local.txt`, and `analysis/comparison.csv`.

![Sorting Singularity v4.0.0 Performance Summary](../benchmarks/results/performance_summary.png)

---

## 2. Tier 1 — Pure Comparison-Based Evaluation (`Final_SingularityCMP` v4.0.0 vs. Best Comparison Baseline)

| Workload | Best baseline | New algorithm (`Final_SingularityCMP` v4.0.0) | Speedup | Confidence |
| :--- | :--- | :--- | :---: | :---: |
| `int32 / random_full32 / N=1M` | `pdqsort` (27.45 ms) | **6.66 ms** | **4.13×** | High |
| `int32 / sorted / N=1M` | `TimSort` (0.517 ms) | **0.172 ms** | **3.01×** | High |
| `int32 / reverse_sorted / N=1M` | `TimSort` (0.399 ms) | **0.229 ms** | **1.75×** | High |
| `int32 / nearly_sorted / N=1M` | `TimSort` (2.38 ms) | **1.03 ms** | **2.32×** | High |
| `int32 / many_duplicates / N=1M` | `pdqsort` (3.86 ms) | **1.23 ms** | **3.14×** | High |
| `int32 / all_equal / N=1M` | `std::sort` (0.400 ms) | **0.177 ms** | **2.26×** | High |
| `int32 / small_domain / N=1M` | `pdqsort` (8.32 ms) | **2.60 ms** | **3.19×** | High |
| `int32 / uniform_1e9 / N=1M` | `pdqsort` (27.83 ms) | **6.69 ms** | **4.16×** | High |
| `int32 / highly_skewed / N=1M` | `pdqsort` (5.14 ms) | **1.42 ms** | **3.63×** | High |
| `int32 / organ_pipe / N=1M` | `TimSort` (1.50 ms) | **0.992 ms** (1.01 BE/s, AVX2 Vector Merge) | **1.51×** | High |
| `int32 / adversarial_killer / N=1M` | `TimSort` (9.80 ms) | **6.73 ms** | **1.46×** | High |
| `int32 / heldout_sparse_bits / N=1M` | `pdqsort` (6.94 ms) | **2.13 ms** | **3.25×** | High |
| `int32 / heldout_clustered / N=1M` | `pdqsort` (23.61 ms) | **6.79 ms** | **3.47×** | High |
| `int32 / heldout_runs_noise / N=1M` | `std::stable_sort` (14.24 ms) | **6.72 ms** | **2.12×** | High |
| `int32 / scaling_random / N=100` | `pdqsort` (0.0004 ms) | **0.0003 ms** | **1.33×** | Low |
| `int32 / scaling_random / N=1K` | `pdqsort` (0.0066 ms) | **0.0030 ms** | **2.20×** | High |
| `int32 / scaling_random / N=10K` | `pdqsort` (0.2012 ms) | **0.0403 ms** | **4.99×** | High |
| `int32 / scaling_random / N=100K` | `pdqsort` (2.435 ms) | **0.535 ms** | **4.55×** | High |
| `int32 / scaling_random / N=1M` | `pdqsort` (27.94 ms) | **6.58 ms** | **4.25×** | High |
| `int32 / scaling_random / N=10M` | `pdqsort` (304.03 ms) | **78.35 ms** *(beats 40 MB `LSDRadix_11bit`!)* | **3.88×** | High |
| `int32 / scaling_random / N=100M` | `pdqsort` (3,270.7 ms) | **950.5 ms** *(beats 400 MB `LSDRadix_11bit`!)* | **3.44×** | High |
| `int64 / random_full64 / N=1M` | `pdqsort` (27.90 ms) | **13.37 ms** (`KEY`: **10.38 ms**, 2.69×!) | **2.09×** | High |
| `float / random_f32 / N=1M` | `pdqsort` (34.14 ms) | **8.26 ms** | **4.13×** | High |
| `double / random_f64 / N=1M` | `pdqsort` (34.22 ms) | **14.18 ms** | **2.41×** | High |

**Tier 1 Summary:** **PERFECT `24 / 24` CLEAN SWEEP (100% WIN RATE)** — **2.67× geometric mean speedup** across all 14 distributions at $N = 10^6$ (up from `2.09×` in `v2.1`!), including **3/3 held-out wins** and beating $O(N)$-RAM `LSDRadix_11bit` at both $N = 10^7$ and $N = 10^8$ strictly in-place!

---

## 3. Tier 2 — Key-Aware Strictly $O(1)$-Space Evaluation (`Final_SingularityKEY` v4.0.0)

- **Clean Sweep against In-Place `MSDSkaSort` ($O(1)$ space):** **21 / 21 wins (100%)**, from **`1.86×` to `43.14×`** (`26.74×` on `small_domain`, `19.90×` on `heldout_sparse_bits`, `2.42×` at $10^7$, `1.86×` at $10^8$).
- **14 / 14 (100%) Clean Sweep against $O(N)$-memory `LSDRadix_11bit` across ALL 14 $N = 10^6$ distributions** (`random_full32`: `5.78` vs `7.88 ms` = `1.36×`; `small_domain`: `0.568` vs `5.86 ms` = `10.31×`; `heldout_sparse_bits`: `0.983` vs `8.49 ms` = `8.64×`; `10M`: `84.90` vs `92.11 ms` = `1.08×`).
- **Honest Trade-off:** `Final_SingularityKEY` trails 400 MB-RAM `LSDRadix_11bit` at $N = 10^8$ (`1,129.6 ms` vs `974.0 ms`, `0.86×`) while using **200× less extra RAM** (fixed TLS scratch vs 400 MB), whereas `Final_SingularityCMP` (`950.5 ms`) beats `LSDRadix_11bit` outright at $N = 10^8$ in strictly $O(1)$ space!

---

## 4. Tier 3 — Strings & Strictly $O(1)$-Space 4-Thread Parallel Extensions

| Workload | Baseline | New Algorithm (`v4.0.0`) | Speedup | Confidence |
| :--- | :--- | :--- | :---: | :---: |
| `str16 / random_str16 / N=250K` | `pdqsort` (19.77 ms) | `Final_SingularitySTR16` (**12.38 ms**) | **1.60×** | High |
| `int32 / random_full32 / N=1M` (4T) | `pdqsort` 1T (27.94 ms) | `Final_ParallelCMP_4T` (**3.97 ms**, 252 ME/s) | **7.05×** | High |
| `int32 / random_full32 / N=10M` (4T) | `pdqsort` 1T (304.0 ms) | `Final_ParallelCMP_4T` (**40.83 ms**, 245 ME/s) | **7.45×** | High |
| `int32 / random_full32 / N=100M` (4T) | `pdqsort` 1T (3,270.7 ms) | `Final_ParallelKEY_4T` (**496.7 ms**, 201 ME/s) | **6.58×** | High |
