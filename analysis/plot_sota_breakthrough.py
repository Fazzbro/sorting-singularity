import csv
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rows = []
with open("benchmarks/results/sota_head_to_head.csv", newline="") as f:
    for r in csv.DictReader(f):
        rows.append(r)

def lookup(suite, wl, alg):
    for r in rows:
        if r["suite"] == suite and r["workload"] == wl and r["algorithm"] == alg:
            return float(r["median_ms"]), float(r["ci_lo_ms"]), float(r["ci_hi_ms"]), float(r["me_per_sec"])
    return None

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=180)
fig.patch.set_facecolor("#FFFFFF")

# -----------------------------------------------------------------------------
# Panel A: 64-Bit Real-World Sparse-Entropy Breakthrough (Speedup vs Intel x86-simd-sort)
# -----------------------------------------------------------------------------
cases_a = [
    ("Suite2_i64", "sparse_telemetry_12bit", "Telemetry\n(12 active bits\n1M, 8 MB)"),
    ("Suite2_i64", "snowflake_16bit",        "Snowflake IDs\n(16 active bits\n1M, 8 MB)"),
    ("Suite2_i64", "composite_sql_18bit",    "Composite SQL\n(18 active bits\n1M, 8 MB)"),
    ("Suite2_i64", "morton_3d_21bit",        "Morton 3D\n(21 active bits\n1M, 8 MB)"),
    ("Suite3_10M", "morton_3d_21bit_i64",    "Morton 3D\n(21 active bits\n10M, 80 MB)"),
    ("Suite2_i64", "random_full64_dense",    "Dense Full-64\n(64 active bits\nHonesty Check)"),
]

algs_a = [
    ("Official_IPS4o_1T",      "Official IPS⁴o (1T)",        "#94A3B8"),
    ("Official_ska_sort",      "Official ska_sort (MSD)",    "#64748B"),
    ("Intel_x86simdsort_AVX2", "Intel x86-simd-sort (AVX2)", "#2563EB"),
    ("PextRadix_InPlace_O1",   "PextRadix In-Place O(1)",    "#059669"),
    ("PextRadix_LSD_Stable",   "PextRadix LSD Stable",       "#D97706"),
]

x = np.arange(len(cases_a))
w = 0.16

for idx, (alg, label, color) in enumerate(algs_a):
    vals = []
    for suite, wl, _ in cases_a:
        ref = lookup(suite, wl, "Intel_x86simdsort_AVX2")[0]
        cur = lookup(suite, wl, alg)[0]
        vals.append(ref / cur)  # Speedup relative to Intel x86-simd-sort (>1.0 = faster than Intel)
    bars = ax1.bar(x + (idx - 2) * w, vals, width=w, label=label, color=color, edgecolor="#0F172A", linewidth=0.5)
    if alg in ("PextRadix_InPlace_O1", "PextRadix_LSD_Stable"):
        for b, v in zip(bars, vals):
            if v >= 1.15 or (alg == "PextRadix_InPlace_O1" and v >= 0.8):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}×",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A", rotation=90 if v > 3 else 0)

ax1.axhline(1.0, color="#1D4ED8", linestyle="--", linewidth=1.2, alpha=0.85, label="Intel x86-simd-sort baseline (1.0×)")
ax1.set_xticks(x)
ax1.set_xticklabels([c[2] for c in cases_a], fontsize=8.5)
ax1.set_ylabel("Speedup vs. Intel x86-simd-sort (AVX2)  [Higher = Faster]", fontsize=10, fontweight="bold")
ax1.set_title("A. 64-Bit Real-World Sparse-Entropy Breakthrough (PextRadix vs. Official SOTA)\nRyzen 5 5500H (Zen 3, AVX2 + 3-cycle BMI2 PEXT/PDEP), 15 Seeds (5 at 10M)", fontsize=10.5, fontweight="bold", pad=10)
ax1.set_ylim(0, 7.1)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.legend(loc="upper right", fontsize=8, framealpha=0.95)

# -----------------------------------------------------------------------------
# Panel B: 32-Bit Head-to-Head Throughput (ME/s) vs Official SOTA (N=1M, 15 seeds)
# -----------------------------------------------------------------------------
cases_b = [
    ("random_full32",       "Random\nFull32"),
    ("nearly_sorted",       "Nearly\nSorted"),
    ("many_duplicates",     "Many\nDups"),
    ("small_domain",        "Small\nDomain"),
    ("highly_skewed",       "Highly\nSkewed"),
    ("organ_pipe",          "Organ\nPipe"),
    ("heldout_sparse_bits", "Sparse\nBits"),
]

algs_b = [
    ("Official_IPS4o_1T",      "Official IPS⁴o",             "#94A3B8"),
    ("Official_ska_sort",      "Official ska_sort",          "#64748B"),
    ("Intel_x86simdsort_AVX2", "Intel x86-simd-sort (AVX2)", "#2563EB"),
    ("SingularitySort_CMP",    "SingularitySort-CMP O(1)",   "#7C3AED"),
    ("SingularitySort_KEY",    "SingularitySort-KEY O(1)",   "#059669"),
]

xb = np.arange(len(cases_b))
wb = 0.16

for idx, (alg, label, color) in enumerate(algs_b):
    meps = [lookup("Suite1_i32", wl, alg)[3] for wl, _ in cases_b]
    ax2.bar(xb + (idx - 2) * wb, meps, width=wb, label=label, color=color, edgecolor="#0F172A", linewidth=0.5)

ax2.set_xticks(xb)
ax2.set_xticklabels([c[1] for c in cases_b], fontsize=8.5)
ax2.set_ylabel("Throughput (Million Elements / sec)  [Higher = Faster]", fontsize=10, fontweight="bold")
ax2.set_title("B. 32-Bit Head-to-Head vs. Official SOTA (N=1M, 15 Independent Seeds)\nHonest Mix: Beats Intel on Adaptive/Sparse; Intel Leads on Dense/Dup SIMD", fontsize=10.5, fontweight="bold", pad=10)
ax2.set_ylim(0, 1400)
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.legend(loc="upper right", fontsize=8, framealpha=0.95)

plt.tight_layout(pad=2.0)
plt.savefig("benchmarks/results/sota_pext_breakthrough.png", dpi=180)
print("Saved benchmarks/results/sota_pext_breakthrough.png")
