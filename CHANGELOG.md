# Changelog

All notable changes to `sorting-singularity` are documented in this file following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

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
