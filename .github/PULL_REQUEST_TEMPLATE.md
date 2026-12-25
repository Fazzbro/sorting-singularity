## Summary

<!-- Describe what this PR changes and the algorithmic or engineering hypothesis behind it. -->

## Verification Checklist

- [ ] Built cleanly with zero new warnings (`-Wall -Wextra` / `/W3`)
- [ ] All CTest suites pass (`ctest --test-dir build --output-on-failure`)
- [ ] Sanitizers pass (`ASan + UBSan`, plus `TSan` if touching parallel code)
- [ ] Portable scalar fallback build passes (`-DSINGULARITY_ENABLE_NATIVE_ARCH=OFF`)
- [ ] No hardcoded local paths added
- [ ] Benchmark changes include CPU model, compiler, seed count, median, and 95% CI
