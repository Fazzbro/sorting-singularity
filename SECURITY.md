# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `3.x` (`main`) | Yes |
| `< 3.0` | No — upgrade to `3.x` (adds runtime CPUID guard, UBSan/TSan CI, and hardened input bounds) |

## Threat Model & Safety Guarantees

Sorting routines frequently process **untrusted, adversarially crafted inputs** (e.g., network telemetry, user-supplied query keys, database columns, and floating-point payloads). `sorting-singularity` enforces the following security invariants:

1. **Algorithmic Complexity DoS Resistance:**
   - Pure comparison and hybrid paths enforce pattern-defeating guards and a strict $O(N \log N)$ worst-case fallback (no quadratic quicksort degradation on killer inputs).
   - Speculative sampling (`sample_diff_*`) is **never trusted blindly**: the fused full-array probe computes the exact active-bit mask $\Delta$, and any late-occurring bit outside the 512-element sample cleanly triggers exact mask recomputation (`test_audit_torture` explicitly tests this attack vector).
2. **Memory Safety & Zero Undefined Behavior:**
   - Verified continuously under **AddressSanitizer (ASan)**, **UndefinedBehaviorSanitizer (UBSan)** with `-fno-sanitize-recover=all`, and **ThreadSanitizer (TSan)** for multi-threaded engines.
   - `uint16_t` histogram paths strictly enforce `n <= 65535` (overflow-proof by invariant $\sum c_i = n \le 2^{16} - 1$).
   - Signed integer bit-order bijections operate strictly on `uint32_t`/`uint64_t` via `std::bit_cast` / unsigned casts — zero signed-overflow UB.
   - IEEE-754 `float` / `double` paths segregate `NaN` values cleanly before order-preserving bit mapping so malformed or adversarial NaNs never violate strict weak ordering or corrupt partitions.
3. **Hardware Portability & `SIGILL` Prevention:**
   - Runtime `CPUID` dispatch verifies ISA capabilities (`AVX2`, fast hardware `BMI2`, `AVX-512F/DQ/VL/BW`) before invoking vector/BMI2 kernels and automatically falls back on pre-Zen-3 AMD (slow microcoded `PEXT`) or legacy CPUs.
4. **Supply-Chain Reproducibility:**
   - Third-party SOTA benchmark dependencies in GitHub Actions are pinned to exact commit SHAs, and workflows run with least-privilege `contents: read` permissions.

## Reporting a Vulnerability

If you discover a memory safety issue, undefined behavior, algorithmic denial-of-service input, or build/CI supply-chain issue:

1. **Do not** open a public GitHub Issue for undisclosed security vulnerabilities.
2. Report privately via **GitHub Security Advisories** (`Security` tab -> `Report a vulnerability`) on [Fazzbro/sorting-singularity](https://github.com/Fazzbro/sorting-singularity/security/advisories).
3. Include a minimal reproducer (input array or seed, compiler version, CPU model, and sanitizer trace if available).

We aim to acknowledge reports within **48 hours** and provide a verified fix + regression test in `tests/audit_torture.cpp`.
