# Contributing to `sorting-singularity`

We welcome algorithmic ideas, microarchitectural optimizations, real-world datasets, portability improvements (ARM SVE2/NEON, RISC-V RVV, macOS), and reproducibility reports!

## Scientific & Engineering Protocol

Every algorithmic change must follow our strict empirical workflow:

```text
HYPOTHESIS -> DESIGN -> IMPLEMENT -> VERIFY (CTest + ASan/UBSan/TSan) -> A/B BENCHMARK -> KEEP OR REVERT
```

1. **No Benchmark Overfitting:** Tune heuristics on development distributions and validate generalization on held-out and real-world workloads (`benchmarks/real_world_datasets.*`).
2. **Honest Apples-to-Apples Comparisons:** Never compare $O(N)$ out-of-place algorithms against $O(1)$ in-place algorithms without explicitly separating them into distinct columns/tiers. Never compare multi-threaded against single-threaded without labeling thread counts.
3. **Zero Memory / UB / Race Regressions:** Every PR must pass:
   - Full `ctest --output-on-failure` across Linux (Clang + GCC) and Windows (MSVC).
   - Portable scalar fallback build (`-DSINGULARITY_ENABLE_NATIVE_ARCH=OFF`).
   - **ASan + UBSan + TSan** sanitizer suites with zero warnings or errors.
4. **Document Every Experiment:** Log both wins and rejected hypotheses in `research/experiment_log.md` with exact median times and 95% confidence intervals.

## Local Development Workflow

```bash
# Configure & build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run all verification suites
ctest --test-dir build --output-on-failure
```

## Pull Request Checklist

- [ ] Code compiles cleanly with zero new warnings (`-Wall -Wextra` / `/W3`).
- [ ] All unit, adversarial, stress, torture, key-value, float, and parallel tests pass.
- [ ] Sanitizers (ASan/UBSan/TSan) pass with zero issues.
- [ ] No hardcoded machine paths (`C:\Users\...`, `/home/...`) anywhere in code, scripts, or Markdown.
- [ ] Performance claims include CPU model, compiler version, seed count, median, and 95% CI.
