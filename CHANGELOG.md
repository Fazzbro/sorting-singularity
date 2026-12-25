# Changelog

All notable changes to `sorting-singularity` are documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [4.0.0] - 2026-12-25

### Headline Benchmark Result (Verified Across 5 Server CPU Microarchitectures)
- **Overall #1 Across 16-Workload SOTA Suite (Strictly $O(1)$ Space, 100% Single-Threaded):**
  - **1.40× (+40.1%) faster overall geometric mean than unmodified Google Highway `VQSort`** on Intel Xeon Platinum 8573C (Emerald Rapids, Full AVX-512, Run `#51764942992`), **1.41× (+41.2%)** on AMD EPYC 9V74 (Zen 4, Full AVX-512, Run `#51766205725`), **1.25× (+25%)** on AMD EPYC 9V45 (Zen 5 Turin, True 512-bit AVX-512, Run `#51763833273`), **1.32× (+32%)** on Intel Xeon 6975P-C (Granite Rapids, Run `#51761176101`), and **1.54× (+54.0%)** on AMD EPYC 7763 (Zen 3, AVX2, Run `#51762672139`).
  - **16/16 (100% Clean Sweep)** over official Intel `x86-simd-sort` on AMD Zen 5, AMD Zen 4, and Intel Ice Lake, plus **14/16–15/16 wins** on Intel's own Emerald Rapids and Granite Rapids Xeons (including dense `int32`, `float`, `int64`, and 10M!).
  - **6/6 (100% Clean Sweep)** on 64-bit Suite 2 — **including dense 64-bit uniform random (`9.98 ms` vs Google `11.09 ms` & Intel `10.70 ms`)** — on AMD EPYC 7763 (Zen 3) in strictly $O(1)$ space!
  - **Peak Single-Threaded Throughput:** **`3.21 billion elements/sec`** (`0.31 ms` for 1M `small_domain` on Zen 5), **`2.52 billion elements/sec`** (`heldout_sparse_bits`), **`2.16 billion elements/sec`** (`sparse_telemetry_12bit`), and **`688.2 ME/s`** on 40 MB (`14.53 ms` 4T strictly $O(1)$ parallel!).

### Added
- **Native 512-Bit AVX-512 `Singularity-VQ` Engine (`algorithms/avx512_kernels.hpp`):**
  - Register-resident zero-`memcpy` ZMM partitioner holding all 8 edge vectors (`e0..e7`) and 4 masked tail vectors (`t0..t3`) directly in ZMM registers (100% branchless from element `0` to `n - 1`).
  - Runtime `CPUID` microarchitecture dispatch: uses Intel's fused `_mm512_mask_compressstoreu_epi32/64` on both `w_lo` and `w_hi` on Intel Xeons while keeping AMD Zen 4/5 on fast 2-cycle register `_mm512_maskz_compress_*` + masked stores (avoiding Zen 4's 50-cycle memory-operand `vpcompressstore` cliff).
  - Fused `_mm512_mask_max_*` sorting networks (-25% vector instructions), 1-cycle zero-index-register `VPSHUFD`/`VSHUFI32X4`/`VSHUFI64X2` shuffles, `8×16` Green's column-sort for `65..128` `i32`, and zero-spill in-place `sort256_i32_zmm_regs` & `sort128_i64_zmm_regs` (17 ZMMs live).
  - Zero-stall register-extracted 9-ZMM median-of-medians pivot (`_mm512_extracti32x4_epi32`) and `TrackMinMax` template specialization (zero min/max overhead on dense random, $O(1)$ equal-run termination on duplicates/skew).
  - Native zero-bijection 512-bit AVX-512 `float` (`__m512`) sorting engine gated by a single read-only `NaN`/`-0.0f` scan (preserving 100% bit-exact IEEE-754 `-0.0`/`+0.0` semantics).
- **L1/L2 Key-Aware & Hybrid Breakthroughs (`algorithms/final_algorithm.cpp`):**
  - Single-pass speculative 4-way/8-bank odd-stride L1 counting (`c[8][80]`, zero L1D cache-set aliasing) and single-pass speculative `PEXT` counting fast paths.
  - Branchless 2-pass 12+12-bit L1/L2 Micro-LSD (`micro_lsd2_12bit_i32`, zero branches, zero final `memcpy`) and ZMM 64B-block `ips2ra_msd_i64` + 7-bit 128-way `micro_msd_l1_i64` (yielding a 6/6 64-bit clean sweep including dense random on AVX2!).
  - Strictly $O(1)$-space in-place 2-level quartile 4-thread parallel engines (`singularity_sort_parallel_i32` and `singularity_sort_parallel_key_i32`, zero heap allocation, up to `688.2 ME/s`).
- **Expanded Adversarial & Boundary Coverage:** Added `99.9% max mode + 0.1% min` infinite-loop regression test and exhaustive `n = 0..520` leaf boundary tests in `tests/v3_comprehensive.cpp`.

### Fixed
- Eliminated `99.9% max mode + 0.1% min` infinite-loop edge case in `likely_min` mode-stripping.
- Eliminated 15-cycle store-forwarding stalls in `r_buf`, `bbuf[8]` histogram extraction, and stack pivot extraction.
- Fixed signed wrap-around edge case on `INT32_MAX`/`INT32_MIN` boundaries in speculative counting by operating strictly in order-preserving unsigned (`^ 0x80000000u`) space.

## [3.0.0] - 2026-12-25

### Added
- **Public Library Layout & CMake Packaging:** Clean `include/singularity/` public headers (`types.hpp`, `cpu_dispatch.hpp`, `pext_radix.hpp`, `singularity_sort.hpp`) decoupled from benchmark internals, plus `singularity::singularity` CMake target export and `install()` / `find_package()` support.
- **Runtime CPUID Safety Dispatch:** Automatic runtime detection of AVX2, fast hardware BMI2 (explicitly excluding slow microcoded AMD Zen 1/2), and AVX-512, plus a portable scalar fallback preventing `SIGILL` crashes on older or non-x86 CPUs.
- **`PextRadix v3` Silicon Optimizations:**
  - AVX-512 single-instruction 32-bin `_mm512_cmpneq_epi16_mask` zero-skip in L1 `uint16_t` `PEXT/PDEP` leaves.
  - Adaptive 9-bit Pass-1 radix for $k \in [19, 21]$ to halve leaf histogram footprints from 16 KB to 8 KB.
  - Software-pipelined 2-way interleaved block-cycle chasing with prefetching in Phase B2.
  - Contiguous-mask fast path using single-cycle bit-shifts when $\Delta_p$ is contiguous.
- **`Singularity-VQ` Comparison Engine:** Bidirectional in-place block partitioner (AVX2 + AVX-512 `vpcompress`), Dutch-flag equal-to-pivot fast path for `many_duplicates`/`highly_skewed`, and unified entropy-aware hybrid router (`singularity::sort`).
- **Full Type Coverage & Parallel `PextRadix`:** `uint32_t`, `uint64_t`, IEEE-754 `float` and `double` (with NaN segregation), `(Key, Payload)` struct sorting (`pext_radix_kv_lsd` / `pext_radix_kv_inplace`), and multi-threaded `pext_radix_parallel_i64` / `_u64`.
- **Security & CI Hardening:** `LICENSE` (Apache-2.0), `CITATION.cff`, `SECURITY.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `.github/dependabot.yml`, multi-OS/multi-compiler `ci.yml`, ASan/UBSan/TSan/CodeQL `sanitizers.yml`, and pinned SOTA SHAs in `linux-sota-benchmark.yml`.
- **Publication & Real-World Benchmarks:** `benchmarks/real_world_datasets.*` (OSM Morton, TPC-H composite, Snowflake bursts, quantized IEEE-754 floats, adversarial killers), `benchmarks/perf_counters.sh`, LaTeX table exporter, and arXiv manuscript in `paper/pextradix.tex` + `paper/references.bib`.

### Fixed
- Removed hardcoded local paths in `analysis/analyze_results.py` and `analysis/sota_head_to_head_report.md`.
- Decoupled core headers from `benchmarks/datasets.hpp`.

## [2.1.0] - 2026-12-22

### Changed
- Verified multi-CPU Linux Google Highway `VQSort` (`VQSORT_ENABLED=1`) benchmarks: 5/5 clean sweep on AMD EPYC 7763 (AVX2) and 4/5 strictly $O(1)$-space wins on Intel Xeon 6973P-C Granite Rapids (AVX-512).
- A/B reverted slow 64 KB LSD buffer back to direct 4x-unrolled PEXT scatter (`PextRadix v2.1`).

## [2.0.0] - 2026-12-22

### Added
- `PextRadix v2`: Speculatively fused probe + 4x-unrolled PEXT histogram, branchless `tzcnt`/`blsr` L1 `uint16_t` PEXT/PDEP leaf, AVX-512 64B swaps, and Linux Clang/GCC portability with GitHub Actions SOTA workflow.

## [1.0.0] - 2026-12-22

### Added
- Initial release of `PextRadix` and `SingularitySort` with 4 CTest verification suites, 15-seed SOTA benchmark harness, and research methodology reports.
