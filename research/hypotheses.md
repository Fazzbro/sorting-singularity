# Phases 2 & 3: Algorithmic Hypotheses & 10 Original Candidate Designs

## 1. Fundamental Opportunity Analysis (Phase 2)

### A. Adaptive Distribution Recognition
A single AVX2 streaming pass over `int32_t[N]` runs at DRAM bandwidth (~25–35 GB/s, i.e., ~0.12–0.16 ns/element — under 2% of an $O(N\log N)$ sort). In that single branchless pass, we can simultaneously compute:
- `is_non_decreasing` and `is_non_increasing` flags (via `_mm256_cmpgt_epi32` on adjacent shifted vectors),
- `min_val` and `max_val`,
- `diff_mask = OR_i (a[i] ^ a[0])` (exact bit-entropy mask of which bit positions actually vary across the entire array!).
If `is_non_decreasing` is true: $O(N)$ instant exit. If `is_non_increasing`: $O(N)$ in-place reverse. If `diff_mask == 0`: all-equal instant exit. For key-aware sorting, `popcnt(diff_mask)` and `lzcnt`/`tzcnt` immediately determine the exact minimal number of radix passes (often 1 pass instead of 4!).

### B. Information-Theoretic vs. Speculative Optimizations
- **Theoretically Valid:**
  1. Skipping equal-to-pivot elements via 3-way / fat-equal partitioning achieves $O(N(1+H))$ on high-duplicate distributions (Munro–Spira bound).
  2. Reducing I/O passes via $k$-way partitioning reduces cache-line transfers by $\log_2 k$ (Aggarwal–Vitter bound).
  3. Compressing active bit-planes reduces key-based passes from $\lceil w/r \rceil$ to $\lceil b_{\text{eff}}/r \rceil$.
- **Speculative / Rejected Ideas:**
  - *Neural / ML learned CDF models for general integer sorting:* Inference overhead and non-monotonicity corrections typically exceed AVX2 bit-extraction or Eytzinger tree cost unless keys are massive or drawn from smooth analytic densities; moreover, adversarial point-mass distributions collapse bucket balance.

---

## 2. Ten Distinct Candidate Algorithm Architectures (Phase 3)

### Candidate 01: `VxQuickSort` — AVX2-LUT Double-Ended Vectorized Pattern-Defeating Quicksort
- **Core Mathematical Concept:** Combines Orson Peters' pattern-defeating worst-case guards with **AVX2 vectorized partitioning** via an 8 KB L1-resident 256-entry permutation lookup table (`_mm256_permutevar8x32_epi32`), double-ended unaligned streaming write buffers (preventing overwrite of unread elements in-place), and **in-register AVX2 bitonic sorting networks** for subarrays $n \le 64$.
- **Pseudocode:**
  ```text
  function VxQuickSort(A, lo, hi, bad_allowed, leftmost):
    while hi - lo > 64:
      if already_sorted_fast_check(A, lo, hi): return
      pivot = ninther_or_median3(A, lo, hi)
      if not leftmost and A[lo - 1] == pivot:
        lo = vx_partition_left_equal(A, lo, hi, pivot); continue
      (mid, already_part) = vx_partition_avx2_lut(A, lo, hi, pivot)
      if already_part and partial_insertion_sort(A, lo, mid) and partial_insertion_sort(A, mid+1, hi):
        return
      if unbalanced(mid - lo, hi - mid):
        if --bad_allowed == 0: heapsort(A, lo, hi); return
        defeat_patterns_shuffle(A, lo, mid, hi)
      recurse smaller side; tail-loop larger side
    avx2_bitonic_network_or_insertion(A, lo, hi)
  ```
- **Correctness:** Loop invariant maintains unread window `[r_lo, r_hi]` strictly inside write cursors `[w_lo, w_hi]` by pre-buffering one 8-element vector from each end before entering the double-ended loop. Heapsort fallback guarantees termination in $O(N \log N)$.
- **Complexity:** Best $O(N)$ (sorted/reverse/all-equal), Avg $O(N \log N)$ (or $O(N(1+H))$ on duplicates), Worst $O(N \log N)$. Space $O(\log N)$ stack + 8 KB static const LUT. Unstable.
- **Novelty Check:** Builds on `vqsort` (Wassenberg et al., 2022) and `pdqsort` (Peters, 2015), specifically optimizing the **AVX2 (non-AVX-512) double-ended LUT compress-partition + `pdqsort` adaptive pattern-defeating fusion** for Zen 3.
- **Anticipated Weakness:** Binary partitioning still performs $\log_2(N / L_2)$ DRAM passes at $N \ge 10^7$.

### Candidate 02: `EytzingerVxSampleSort` — Gather-Free Register-Resident 16-Way AVX2 Eytzinger Block Sample Sort
- **Core Mathematical Concept:** Eliminates BOTH the DRAM-pass bottleneck of binary Quicksort AND the scalar `cmov` bottleneck of `IPS⁴o`. Samples $O(\sqrt{n})$ or $128$ elements, selects $15$ splitters forming a **4-level complete binary search tree in Eytzinger layout**, and loads ALL 15 splitters into **two YMM registers**:
  - Level 0 (1 splitter): broadcast scalar $s_1$.
  - Level 1 (2 splitters): blend $s_2, s_3$ using level-0 comparison mask.
  - Level 2 (4 splitters): load `[s_4, s_5, s_6, s_7, ...]` in 1 YMM register and select per-lane via `_mm256_permutevar8x32_epi32`!
  - Level 3 (8 splitters): load `[s_8, ..., s_{15}]` in 1 YMM register and select per-lane via `_mm256_permutevar8x32_epi32`!
  This classifies **8 elements into 16 buckets simultaneously in ~15 AVX2 instructions with ZERO branches and ZERO gather instructions**! Elements are routed into 16 L1-resident 64-byte cache-line buffers (16 × 64B = 1 KB — tiny!), flushed in full cache lines into an in-place block-permuted or ping-pong partitioned layout, and recursed into `VxQuickSort` once subproblems fit in L2 cache!
- **Correctness:** Splitters are sorted ($s_1 \le s_2 \le \dots \le s_{15}$); Eytzinger tree navigation maps every key $x$ uniquely to bucket $b \in \{0, \dots, 15\}$ such that $s_b \le x < s_{b+1}$ (with equality-bucket detection when adjacent splitters are equal!).
- **Complexity:** Best $O(N)$, Avg $O(N \log N)$ with **$4\times$ fewer DRAM passes** ($\log_{16}(N/L_2)$), Worst $O(N \log N)$ via fallback. Space: $O(N)$ in ping-pong mode or $O(k B) = O(1)$ (16 KB) in in-place block-permutation mode! Unstable.
- **Novelty Check:** Distinct from `IPS⁴o` (which uses scalar `cmov` on $k=256$ splitters) and `vqsort` (binary partitioning): **gather-free 16-way YMM-register-resident Eytzinger classification** exploits AVX2 `vpermd` directly as a parallel 8-lane binary search engine.
- **Anticipated Weakness:** Heavy duplicates (when many splitters collapse to equal values) require explicit equality-bucket handling so recursion always shrinks.

### Candidate 03: `EntroSort` — Bit-Entropy-Compressing In-Place Cache-Line-Buffered Adaptive Radix-VxHybrid
- **Core Mathematical Concept:** Key-aware algorithm for `int32_t`, `uint32_t`, `int64_t`, `float`, `double`.
  1. Single AVX2 pass computes `is_sorted`, `is_reversed`, and exact active bit-mask `diff = OR_i (u_i ^ u_0)` (where $u_i$ is the order-preserving unsigned bijection of $a_i$).
  2. Identifies only the **non-zero-entropy radix windows** (skipping leading/trailing constant bits via `lzcnt`/`tzcnt`, and even packing sparse active bits via BMI2 `pext` when `popcnt(diff) <= 11` for a **single-pass counting sort**!).
  3. Uses **256-way MSD in-place cache-line-buffered American Flag / IPS²Ra block permutation**: 256 buffers × 16 `int32_t` (64B cache line each) = 16 KB (50% of L1d!). Each full buffer flushes an entire cache line via block-cycle permutation in-place — **zero $O(N)$ auxiliary allocation**!
  4. Buckets below $N \le 4096$ or showing extreme skew immediately dispatch to `VxQuickSort` + AVX2 Bitonic Networks!
- **Correctness:** Order-preserving unsigned bijection preserves total order for signed integers (`x ^ SIGN_BIT`) and IEEE-754 floats (flipping sign bit if positive, all bits if negative, with NaNs partitioned to the end first). Block-cycle permutation preserves the exact multiset.
- **Complexity:** Best $O(N)$ (1 pass on sorted/reverse/all-equal/$\le 11$-bit domain), Avg $O(N \cdot \lceil b_{\text{eff}}/8 \rceil)$, Worst $O(N \log N)$ (or $O(N \cdot w/8)$). Space: **$O(1)$ auxiliary** (fixed 16 KB–64 KB stack/static buffers, zero $O(N)$ heap buffer!). Unstable.
- **Novelty Check:** Combines concepts from `ska_sort`, `IPS²Ra` (Axtmann et al.), and `Spreadsort`, adding **AVX2 structural+bit-entropy pre-scan with BMI2 `pext` single-pass sparse-domain compression** + **AVX2 Bitonic/VxQuickSort leaf engine**.
- **Anticipated Weakness:** Non-comparison (limited to radix-transformable keys); on small $N \le 2048$, histogram overhead can exceed `VxQuickSort`.

### Candidate 04: `DriftVxMerge` — Stable Adaptive Run-Detecting Vectorized Bitonic-Merge Sort
- **Core Concept:** Natural run detection (like TimSort/Powersort) + AVX2 bitonic merge kernels for random segments.
- **Complexity:** Best $O(N)$, Avg/Worst $O(N\log N)$, Space $O(N)$, **Stable**.
- **Weakness:** Requires $O(N)$ memory and merge-step data movement is ~1.5–2× higher than in-place vectorized partitioning on random data.

### Candidate 05: `DualPivotVxSort` — AVX2 3-Way Dual-Pivot Quicksort
- **Core Concept:** Yaroslavskiy-style dual pivots ($p_1 \le p_2$) evaluated via 2 AVX2 comparisons per vector into 3 streams (`< p1`, `[p1, p2]`, `> p2`).
- **Complexity:** Avg $O(N\log N)$ ($\sim 1.9 n \ln n$ comparisons, fewer swaps than 2-way), Space $O(\log N)$, Unstable.
- **Weakness:** 3-way permutation in AVX2 requires 2 LUT lookups + 3 write streams per vector, slightly lower IPC than 2-way LUT or 16-way Eytzinger block buffering.

### Candidate 06: `LearnedCDFSort` — Piecewise-Linear Monotonic CDF Interpolation Sort
- **Core Concept:** Fits a monotone piecewise-linear empirical CDF (e.g., 256 quantiles) to map keys directly into $N / 16$ buckets in $O(1)$ arithmetic, finishing with insertion sort.
- **Complexity:** Avg $O(N)$ on smooth densities, Worst $O(N \log N)$ with fallback. Space $O(N)$.
- **Weakness:** Catastrophic bucket collisions on skewed / exponential / heavy-duplicate distributions; floating-point division/multiply latency exceeds bit-shift radix.

### Candidate 07: `FunnelVxSort` — Cache-Oblivious $k$-Funnel Vectorized Merge Sort
- **Core Concept:** Recursively merges $N^{1/3}$ sorted streams using binary-tree vector merge buffers.
- **Complexity:** Optimal $O(\frac{N}{B}\log_{M/B}\frac{N}{B})$ cache misses, Space $O(N)$, Stable.
- **Weakness:** High pointer/metadata overhead makes it empirically slower than cache-aware `EytzingerVxSampleSort` on fixed L1/L2/L3 hierarchies.

### Candidate 08: `SimdTimSort` — AVX2 Galloping & Vectorized Merge TimSort
- **Core Concept:** Accelerates TimSort's small-run creation with AVX2 bitonic networks and replaces scalar merge with AVX2 bitonic merge when galloping is inactive.
- **Complexity:** Best $O(N)$, Avg/Worst $O(N\log N)$, Space $O(N)$, Stable.
- **Weakness:** Still slower than unstable partitioning sorts on uniform random data.

### Candidate 09: `TwoPass11BitLSD` — Compressed 11-Bit 3-Pass Combined-Histogram LSD Radix
- **Core Concept:** Computes all 3 histograms (11+11+10 bits = 32 bits) in a single initial pass, skipping any pass where a single bin holds all $N$ elements.
- **Complexity:** $O(N)$ (3 passes for 32-bit, 1–2 for narrow domains), Space $O(N)$, Stable.
- **Weakness:** $O(N)$ extra RAM; 2048 buckets × 64B = 128 KB exceeds 32 KB L1d, causing L1 thrashing unless software write-combining is added! (Great baseline to benchmark against!)

### Candidate 10: `HybridParallelSingularity` — Work-Stealing Multi-Threaded `EytzingerVxSampleSort` + `EntroSort`
- **Core Concept:** Top-level parallel histogram/partitioning across 4–8 hardware threads, dispatching independent L2/L3-sized buckets to cores without lock contention.
- **Complexity:** $O(\frac{N\log N}{P})$ or $O(N/P)$ up to DRAM bandwidth ceiling.
- **Weakness:** Thread-spawn latency hurts $N < 10^5$; must be evaluated strictly in a separate parallel tier.

---

## 3. Transparent Candidate Evaluation Matrix

Each candidate is scored 1–10 across 6 research criteria (weighted sum out of 100):

| Candidate | Model | Theory / I/O (20%) | AVX2 / Zen-3 Fit (25%) | Adaptivity (15%) | Worst-Case Safety (15%) | Memory Efficiency (10%) | Novelty & Feasibility (15%) | **Total Score** | **Selected?** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **01. `VxQuickSort`** | Cmp | 8.0 | **9.5** | 9.0 | **9.5** | **9.5** | 8.5 | **89.8** | **YES (#1)** |
| **02. `EytzingerVxSampleSort`** | Cmp | **9.5** | **9.5** | 8.0 | 9.0 | 8.5 | **9.5** | **91.0** | **YES (#2)** |
| **03. `EntroSort`** | Key | **9.5** | 9.0 | **9.5** | 9.0 | **9.5** | **9.0** | **92.3** | **YES (#3)** |
| 04. `DriftVxMerge` | Cmp (Stab) | 8.0 | 7.5 | 9.5 | 9.5 | 5.0 | 7.0 | 78.8 | No |
| 05. `DualPivotVxSort` | Cmp | 8.5 | 7.5 | 8.0 | 9.0 | 9.5 | 7.5 | 82.0 | No |
| 06. `LearnedCDFSort` | Key | 7.0 | 6.0 | 5.5 | 6.0 | 5.0 | 8.0 | 63.3 | No |
| 07. `FunnelVxSort` | Cmp (Stab) | 9.0 | 6.5 | 6.0 | 9.5 | 5.0 | 7.0 | 73.0 | No |
| 08. `SimdTimSort` | Cmp (Stab) | 8.0 | 7.0 | 9.5 | 9.5 | 5.0 | 6.5 | 76.8 | No |
| 09. `TwoPass11BitLSD` | Key (Stab) | 8.5 | 7.0 | 7.5 | 9.0 | 5.0 | 6.0 | 73.3 | Baseline |
| 10. `ParallelSingularity` | Parallel | 9.0 | 9.0 | 8.0 | 9.0 | 7.5 | 8.0 | 85.5 | Phase 6 Ext. |

**Selected Top 3 Candidates for Implementation (Phase 4):**
1. **`candidate_01.cpp` — `VxQuickSort`** (Pure Comparison, In-Place, AVX2-LUT Partitioning + Register Bitonic Networks + Pattern-Defeating Guards)
2. **`candidate_02.cpp` — `EytzingerVxSampleSort`** (Pure Comparison, Gather-Free 16-Way Register-Resident AVX2 Eytzinger Tree + L1 Cache-Line Block Buffering)
3. **`candidate_03.cpp` — `EntroSort`** (Key-Aware, In-Place $O(1)$ Memory, AVX2 Bit-Entropy Compression + BMI2 `pext` Single-Pass + L1-Buffered American Flag + `VxQuickSort` Leaf Engine)
