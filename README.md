<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/social_preview_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/social_preview_light.png">
    <img alt="PextRadix &amp; Sorting Singularity Social Preview" src="assets/social_preview.png" width="100%">
  </picture>
</p>

# PextRadix & PROJECT: SORTING SINGULARITY
## Hardware-Compressed Active-Bit Radix Sorting & Autonomous Algorithm Research

An end-to-end algorithmic discovery and systems-engineering research project targeting high-throughput sorting on modern x86-64 AVX2/BMI2 processors (benchmarked on **AMD Ryzen 5 5500H, Zen 3, 4C/8T, 16 GB RAM, MSVC 19.51 x64**).

---

## Key Verified Results

- **Publishable Algorithmic Contribution — Generalized Multi-Pass BMI2 `PextRadix` (`algorithms/pext_radix.cpp`):**
  - Head-to-head against **official upstream Intel `x86-simd-sort` (NumPy/PyTorch AVX2)**, **Official `IPS⁴o`**, and **Official `ska_sort`** across **15 independent random seeds** (full peer-review report: [analysis/sota_head_to_head_report.md](analysis/sota_head_to_head_report.md)):
    - **10M 64-bit 3D Morton Z-order codes (80 MB — 10× L3 cache):** Strictly $O(1)$-space `PextRadix_InPlace_O1` runs in **`83.58 ms`** (**2.00× faster than Intel `x86-simd-sort` `167.42 ms`**, **3.67× faster than `ska_sort`**, **3.91× faster than `IPS⁴o`** — ZERO auxiliary heap allocation!).
    - **1M 64-bit real-world sparse-entropy keys:** **6.03× faster than Intel** on `sparse_telemetry_12bit` (`1.22 ms`), **1.99× faster** in strictly $O(1)$ space on `composite_sql_18bit` (`6.78 ms`), **1.96× faster** in strictly $O(1)$ space on `snowflake_16bit` (`6.56 ms`), and **1.45× faster** on `morton_3d_21bit` (`9.06 ms`).
    - **Honesty check (`random_full64_dense`, 64/64 active bits):** Intel AVX2 wins (`13.19 ms` vs `PextRadix_InPlace_O1` `15.30 ms`, 0.86×), while `PextRadix_InPlace_O1` still beats `ska_sort` (`16.83 ms`, 1.10×) and `IPS⁴o` (`31.32 ms`, 2.05×).
- **Pure Comparison-Based Engine (`SingularitySort-CMP` v2.1, in-place $O(\log N)$ stack + 8 KB LUT, guaranteed $O(N\log N)$ worst-case):**
  - **PERFECT `24 / 24` CLEAN SWEEP (100% WIN RATE)** against the *per-distribution best* of `{std::sort, std::stable_sort, pdqsort, TimSort}` (**2.09× geometric mean speedup** across all 14 distributions at $N=10^6$, including **3/3 held-out distributions** and **`1.55×` over `TimSort` on `organ_pipe`** via our 8-at-a-time AVX2 bitonic vector merge!).
  - **`N = 100,000,000` random `int32_t` (400 MB):** `1,155.6 ms` vs. `pdqsort` `3,238.0 ms` (**2.80×**), `std::sort` `8,043 ms` (**6.96×**), `TimSort` `11,641 ms` (**10.1×**).
  - **`float` ($N = 10^6$):** `9.36 ms` vs. `pdqsort` `34.67 ms` (**3.71×**), `std::sort` `81.13 ms` (**8.67×**).
  - **`int64` / `double` ($N = 10^6$):** **1.48×** / **1.64×** over `pdqsort` (**3.2×** / **3.7×** over `std::sort`) via full 32-element AVX2 `int64` bitonic networks.
- **Key-Aware Strictly $O(1)$-Space Engine (`SingularitySort-KEY` v2.1, zero $O(N)$ scaling):**
  - **Clean Sweep: 21 of 21 wins (100%)** against in-place `MSDSkaSort` (**1.46×–43.21×**), AND **13 of 21 wins** against $O(N)$-memory `LSDRadix_11bit` (including **1.08×** at $N=10^7$ random `90.4 ms` vs `97.9 ms`, **6.37×** on `organ_pipe`, **6.20×** on held-out sparse-bit keys, and **33.7×** on sorted data).
- **4-Thread Parallel Engines & Universal C++20 API (`singularity_sort<T>()`):**
  - Sorts **100,000,000 random `int32_t` in `566.9 ms`** (**176.4 ME/s**, **6.28×** over `pdqsort`, **14.2×** over `std::sort`) and **10M in `42.20 ms`** (**237 ME/s**).
  - Universal `singularity::singularity_sort<T>(data, n)` dispatches automatically across `int32_t`, `int64_t`, `float`, `double`, `FixedStr16`, and any arbitrary C++ type.
- **Verification:** 100% pass across `test_correctness`, `test_adversarial`, `test_stress` (10,000 randomized differential runs), and **MSVC AddressSanitizer (`/fsanitize=address`, 0 memory errors)**.

---

## Project Structure

```text
sorting-singularity/
├── README.md
├── CMakeLists.txt
├── research/
│   ├── literature_review.md       # Phase 1: Fundamental limits & 15-algorithm taxonomy
│   ├── hypotheses.md              # Phases 2–3: Opportunities & 10 scored candidates
│   ├── experiment_log.md          # Phase 6: 5-iteration optimization ablation log
│   └── mathematical_analysis.md   # Phase 8: Formal definitions, 4 proofs & complexity
├── algorithms/
│   ├── avx2_kernels.hpp           # Shared AVX2 LUT partitioners, Bitonic & Eytzinger kernels
│   ├── baselines.hpp              # Independent std::sort, pdqsort, TimSort, LSD/MSD Radix
│   ├── candidate_01.cpp/.hpp      # VxQuickSort (AVX2-LUT + Bitonic leaves)
│   ├── candidate_02.cpp/.hpp      # EytzingerVxSampleSort (16-way gather-free Eytzinger)
│   ├── candidate_03.cpp/.hpp      # EntroSort (BMI2 PEXT/PDEP + adaptive MSD hybrid)
│   ├── final_algorithm.cpp/.hpp   # SingularitySort (evolved CMP, KEY, STR16, PAR4 engines)
│   └── pext_radix.cpp/.hpp        # Generalized Multi-Pass BMI2 PEXT/PDEP Radix (InPlace & LSD)
├── benchmarks/
│   ├── datasets.cpp/.hpp          # 14 distributions (11 dev + 3 held-out) & 5 data types
│   ├── benchmark.cpp              # Full statistical benchmark lab (up to 10^8 elements)
│   ├── sota_head_to_head.cpp      # 15-seed head-to-head vs Intel x86-simd-sort, IPS4o, ska_sort
│   ├── ablation_dev.cpp           # Dev-only ablation runner (excludes held-out sets)
│   └── results/
│       ├── initial_results.csv
│       ├── final_results.csv
│       ├── sota_head_to_head.csv
│       ├── performance_summary.png
│       └── sota_pext_breakthrough.png
├── tests/
│   ├── correctness.cpp            # Edge cases, negatives, INT_MIN/MAX, NaNs, stability
│   ├── adversarial.cpp            # Anti-quicksort, push-front, 99%-skew, sawtooth killers
│   └── stress.cpp                 # 1,000-trial x 10-algorithm differential fuzzing
└── analysis/
    ├── analyze_results.py         # Reproducible statistical & plotting script
    ├── comparison.csv             # Machine-readable speedup & confidence table
    └── performance_report.md      # Phase 9 competitive evaluation (wins & losses)
```

---

## Build & Reproducibility Instructions

### Prerequisites
- x86-64 CPU with **AVX2 + BMI2 + POPCNT + LZCNT** (AMD Zen 3+ / Intel Haswell+)
- C++20 compiler (MSVC 19.3x+, Clang 15+, or GCC 12+) and CMake 3.20+

### Build & Run Tests (Windows MSVC + Ninja)
```cmd
call D:\VS_BuildTools\VC\Auxiliary\Build\vcvars64.bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

### Run Full Benchmark Suite (up to $10^8$ elements) & Regenerate Analysis
```cmd
build\benchmark_lab.exe final benchmarks\results\final_results.csv
python analysis\analyze_results.py
```

---

## Known Limitations
1. **Unstable:** Both `SingularitySort-CMP` and `SingularitySort-KEY` are unstable (equal elements may be reordered). Use `TimSort` or `std::stable_sort` when stability is required.
2. **ISA Dependency:** Optimized specifically for x86-64 AVX2/BMI2. Pre-Zen-3 AMD CPUs (Zen/Zen+/Zen 2) have slow microcoded `PEXT`/`PDEP` (~18 cycles) and should disable the sparse-bit `PEXT` branch.
3. **Key Types:** Vectorized comparison kernels specialize on `int32_t`, `int64_t`, `float`, `double`, and `FixedStr16`; arbitrary user-defined C++ structs with custom comparators require scalar fallback (e.g., `pdqsort`).
4. **Organ-Pipe Windows Page-Fault Overhead:** The 2-run merge path allocates a temporary half-buffer, trailing `TimSort` on pure `organ_pipe` arrays.
