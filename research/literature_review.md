# Phase 1: Literature Review & Fundamental Limits of Sorting

## 1. Target Hardware Profile (Experimental Platform)

All architectural analyses in this study are grounded in the physical parameters of our measured experimental platform:

| Hardware Parameter | Measured Specification | Algorithmic Implication |
| :--- | :--- | :--- |
| **Processor** | AMD Ryzen 5 5500H (Zen 3, Cezanne) | 6-wide dispatch, 19-stage pipeline, ~14–18 cycle branch misprediction penalty |
| **Cores / Threads** | 4 Physical Cores / 8 Logical Threads | Parallel scaling up to ~4× memory-bound / ~6× compute-bound |
| **Clock Speed** | 3.30 GHz base (~4.2 GHz boost) | High IPC achievable only when data dependencies and mispredicts are eliminated |
| **L1 Data Cache** | 32 KB per core (8-way, 64 B lines) | Ideal budget for LUTs, splitter trees, and buffered write blocks (≤ 16–24 KB active) |
| **L2 Cache** | 512 KB per core (2 MB total) | Subproblems of ≤ 128K `int32_t` fit entirely in L2 |
| **L3 Cache** | 8 MB shared | Arrays ≤ 2M `int32_t` fit in L3; $N = 10^7$ (40 MB) and $10^8$ (400 MB) are DRAM-bound |
| **Main Memory** | 16 GB DDR4 | Supports benchmarks up to $N = 10^8$ `int32_t` (400 MB) and `int64_t`/`double` (800 MB) |
| **SIMD / ISA** | AVX2 (256-bit YMM), BMI2, FMA, POPCNT, LZCNT | 8× `int32_t` or 4× `int64_t` per vector; **no AVX-512** (`vpcompressd` unavailable, requiring LUT-based `vpermd` emulation) |
| **Compiler** | MSVC 19.51.36252 x64 (`/O2 /arch:AVX2 /std:c++20`) | Auto-vectorization is limited on data-dependent loops; explicit AVX2 intrinsics are essential |

---

## 2. Mathematical & Information-Theoretic Lower Bounds

### 2.1 Comparison-Based Sorting Lower Bound
In the **comparison tree model**, an algorithm can only query the relative order of two elements ($a_i < a_j$). Since there are $n!$ distinct permutations of $n$ distinct keys and each binary comparison distinguishes at most $2$ branches, any deterministic (or randomized in expectation, by Yao's minimax principle) comparison sort requires height at least:
$$C(n) \;\ge\; \lceil \log_2(n!) \rceil \;=\; n \log_2 n - \frac{n}{\ln 2} + \frac{1}{2}\log_2(2\pi n) + O\!\left(\frac{1}{n}\right) \;\approx\; n\log_2 n - 1.4427\,n.$$

**Crucial subtleties often overlooked in textbook summaries:**
1. **Entropy-sensitive comparison lower bound (Munro–Spira, 1976):** If the multiset contains $k$ distinct values with multiplicities $n_1, \dots, n_k$ ($\sum n_i = n$), the information-theoretic lower bound drops to
   $$\log_2\!\left(\frac{n!}{n_1!\cdots n_k!}\right) \;=\; n\,H(p_1,\dots,p_k) - O(k \log n), \qquad H = -\sum_{i=1}^k \frac{n_i}{n}\log_2\frac{n_i}{n}.$$
   Algorithms with 3-way or fat-equal partitioning (`pdqsort`, dual-pivot quicksort, sample sort with equality buckets) can achieve $O(n(1 + H))$ instead of $\Theta(n \log n)$.
2. **Pre-sortedness & run-entropy lower bound (Mannila, 1985; Petersson–Moffat, 1995):** If the input consists of $r$ monotone runs of lengths $m_1, \dots, m_r$, the lower bound is $O\!\left(n + \sum_{i=1}^r m_i \log_2(n/m_i)\right)$. Adaptive merge sorts (`TimSort`, `Powersort`, `driftsort`) exploit this directly.
3. **Cache / External-Memory I/O lower bound (Aggarwal–Vitter, 1988):** On a memory hierarchy with fast cache size $M$ and cache-line block size $B$, sorting $N$ elements requires
   $$\Omega\!\left(\frac{N}{B}\log_{M/B}\frac{N}{B}\right)$$
   cache-line transfers. Notice the logarithm base is $M/B$ (hundreds to thousands), **not** $2$! Binary Quicksort and Binary MergeSort transfer $\Theta\!\left(\frac{N}{B}\log_2\frac{N}{M}\right)$ cache lines — a factor of $\log_2(M/B)$ worse than optimal! Multi-way partitioning (`IPS⁴o`, Sample Sort) directly bridges this theoretical gap.

### 2.2 Non-Comparison (Word-RAM / Transdichotomous) Sorting
When keys are fixed-width $w$-bit integers or IEEE-754 floats (order-preserving bijections into $w$-bit unsigned integers) in the Word-RAM model ($w \ge \log_2 n$), the comparison lower bound no longer applies:
- **Radix / Counting Sort:** Achieves $O(n \cdot \lceil w / r \rceil + 2^r)$ time by extracting $r$-bit digits directly via bit manipulation. For $r = 8$ or $11$ and $w = 32$, $w/r \in \{3, 4\}$, yielding linear $O(n)$ time for bounded word size.
- **Han–Thorup (2002):** Achieves $O(n \sqrt{\log\log n})$ randomized time in the general Word-RAM model (primarily of theoretical interest due to large constant factors).
- **Information-theoretic bit-entropy bound:** If only $b_{\text{eff}} \le w$ bit positions vary across the array (computed via bitwise `diff = OR_i (x_i ^ x_0)`), only $\lceil b_{\text{eff}} / r \rceil$ radix passes are needed.

---

## 3. Comprehensive Taxonomy of 15 Established Sorting Algorithms

| # | Algorithm | Model | Best | Average | Worst | Aux Space | Stable | Cache Efficiency | Branch Behavior | Parallelism | Distribution Sensitivity | Practical Zen-3 Bottleneck |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Quicksort (Lomuto/Hoare)** | Cmp | $n\log n$ | $n\log n$ | $n^2$ | $O(\log n)$ | No | Good (L1/L2) | **Poor** (~50% mispredict on random) | Good | High (sorted/dups) | Branch misprediction penalty (~15 cyc/elem) |
| 2 | **Merge Sort (Top/Bottom-Up)** | Cmp | $n\log n$ | $n\log n$ | $n\log n$ | $O(n)$ | Yes | Good (sequential) | Poor in merge inner loop | Excellent | Low | 2× DRAM traffic; scalar unpredictable merge branches |
| 3 | **Heapsort** | Cmp | $n\log n$ | $n\log n$ | $n\log n$ | $O(1)$ | No | **Very Poor** | Moderate | Poor | Low | Random L2/L3/DRAM pointer-chasing jumps |
| 4 | **TimSort / Powersort** | Cmp | $n$ | $n\log n$ | $n\log n$ | $O(n)$ | Yes | Good on runs | Poor on random merges | Moderate | **Excellent** (runs) | Slow on high-entropy random data vs Quicksort |
| 5 | **IntroSort (`std::sort`)** | Cmp | $n\log n$ | $n\log n$ | $n\log n$ | $O(\log n)$ | No | Good | **Poor** (scalar Hoare) | Good | Moderate (weak on dups) | Scalar branchy partition; no SIMD; weak fat-pivot |
| 6 | **LSD Radix Sort** | Key | $dn$ | $dn$ | $dn$ | $O(n + 2^r)$ | Yes | Moderate (256 streams) | **Excellent** (branchless) | Good | **Blind** (slow on sorted) | Full $d$ passes even on sorted; $O(n)$ copy; L1 conflict misses |
| 7 | **Counting Sort** | Key | $n+k$ | $n+k$ | $n+k$ | $O(n+k)$ | Yes | Good if $k \ll L2$ | **Excellent** | Good | Only small domain $k$ | Fails completely when range $k \gg n$ |
| 8 | **Bucket Sort** | Key | $n$ | $n$ | $n^2$ | $O(n+k)$ | Opt. | Moderate | Good | Good | Fails on skew | Dynamic allocation overhead; skew collapse |
| 9 | **Sample Sort (`IPS⁴o`)** | Cmp | $n\log n$ | $n\log n$ | $n\log n$* | $O(k B)$ | No | **Optimal** ($\log_k N$) | **Excellent** (Eytzinger `cmov`) | **Excellent** | Good (with eq-buckets) | Scalar Eytzinger traversal (~12–16 cyc/elem) |
| 10 | **Spreadsort** | Hybrid | $n$ | $n\sqrt{\frac{w}{\log n}}$ | $n\log n$ | $O(2^r \log n)$ | No | Good | Good | Moderate | Adaptive | Recursion overhead & bucket fragmentation |
| 11 | **Block Merge Sort (Grail/Wiki)** | Cmp | $n$ | $n\log n$ | $n\log n$ | $O(1)$ | Yes | Good | Poor | Moderate | Good on runs | High constant factor from in-place block swaps |
| 12 | **Parallel Sample/Radix** | Both | $n/p$ | $\frac{n\log n}{p}$ | $\frac{n\log n}{p}$ | $O(p k B)$ | Opt. | High bandwidth | Good | **Excellent** | Good | DRAM bandwidth saturation beyond ~4–6 threads |
| 13 | **Cache-Oblivious Funnel Sort** | Cmp | $n\log n$ | $n\log n$ | $n\log n$ | $O(n)$ | Yes | Asymptotically optimal | Poor | Moderate | Low | Large constant factor from merger tree overhead |
| 14 | **SIMD Sort (`vqsort` / `x86-simd-sort`)** | Cmp | $n\log n$ | $n\log n$ | $n\log n$ | $O(\log n)$ | No | Very Good | **Zero mispredicts** | Good | Needs adaptive guard | Binary partitioning still does $\log_2(N/L_3)$ DRAM passes |
| 15 | **`pdqsort` (Orson Peters)** | Cmp | $n$ | $n\log n$ | $n\log n$ | $O(\log n)$ | No | Very Good | **Excellent** (BlockQS) | Good | **Excellent** | Scalar partitioning (~1.5 elem/cyc); scalar insertion leaves |

---

## 4. Identified Bottlenecks & High-Leverage Research Opportunities

From the analysis above, **four concrete, physically grounded performance bottlenecks** remain unexploited on mainstream AVX2 (non-AVX-512) CPUs like AMD Zen 3:

1. **Bottleneck #1 — Scalar Block-Partitioning Overhead in `pdqsort` / `std::sort`:**
   `pdqsort` eliminates branch mispredictions via BlockQuicksort index buffers, but still executes scalar comparisons, scalar offset accumulation, and scalar element swaps (~4–6 instructions per element). On AVX2, an **L1-resident 256-entry permutation LUT (`8 KB`, fitting in 25% of L1d)** enables `vpermd`-based vectorized partitioning at **8 elements per vector step** with double-ended streaming writes and **zero branch mispredictions**, coupled with **in-register AVX2 bitonic sorting networks** for subarrays $\le 64$.
2. **Bottleneck #2 — Excessive DRAM Passes in Binary Partitioning at $N \ge 10^7$:**
   Even vectorized binary Quicksort must scan all 40 MB–400 MB of DRAM $\log_2(N / L_2)$ times ($\approx 7$–$10$ full DRAM passes!). Conversely, `IPS⁴o` reduces passes via a $k$-way Eytzinger tree, but evaluates the tree **scalarly** using `cmov`. **Key Insight:** For $k = 16$ buckets (15 splitters, 4 tree levels), the *entire* decision tree fits inside **two YMM registers** and can be traversed for **8 elements in parallel without a single memory load or gather instruction** using `vpcmpgtd` + `vpblendvb` + `vpermd`! This fuses **SIMD compute throughput** with **I/O-optimal multi-way cache efficiency**.
3. **Bottleneck #3 — Blind Full-Width Passes & $O(N)$ Memory Bloat in Radix Sort:**
   Standard LSD Radix Sort wastes full DRAM passes on constant/zero-entropy bit planes (e.g., small-domain, sorted, or skewed keys) and doubles memory footprint via an $O(N)$ auxiliary buffer. Conversely, naive in-place MSD Radix Sort (`ska_sort`) suffers L1 cache-set thrashing and write-combining stalls when scattering directly to 256 arbitrary memory addresses. **Key Insight:** Combining a **vectorized bit-entropy & order-structure scan** (computing exact active bit positions `diff = OR(x_i ^ x_0)` + sorted/reverse detection) with **L1-buffered in-place 64B cache-line block permutation** eliminates the $O(N)$ copy, skips zero-entropy bits, avoids L1 scatter thrashing, and falls back to vectorized comparison sorting on small or heavily skewed buckets.
4. **Bottleneck #4 — Comparison-vs-Distribution Dichotomy on Adversarial & Real-World Inputs:**
   Real-world datasets are rarely purely random or purely sorted. Cheap $O(N)$ vectorized pre-scans (costing $< 0.25$ ns/element — less than 3% of a full sort!) can detect already-sorted, reverse-sorted, all-equal, and low-entropy inputs deterministically, while maintaining strict $O(N \log N)$ worst-case complexity under adversarial inputs.
