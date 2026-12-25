#!/usr/bin/env bash
# =============================================================================
# Sorting Singularity v3 — Bare-Metal Linux Microarchitectural Counter Harness
# Captures hardware PMU counters (cycles, instructions, IPC, branch-misses,
# L1-dcache-load-misses, LLC-load-misses, dTLB-load-misses) to empirically
# validate pass-count and memory-bandwidth reduction of PextRadix v3.
#
# Usage:
#   ./benchmarks/perf_counters.sh [path/to/binary]
# =============================================================================
set -euo pipefail

BIN="${1:-build/real_world_bench}"
OUT_DIR="benchmarks/results"
mkdir -p "$OUT_DIR"

if ! command -v perf >/dev/null 2>&1; then
    echo "ERROR: 'perf' not found. Install linux-tools-$(uname -r) on bare-metal Linux." >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    echo "ERROR: Benchmark binary '$BIN' not found or not executable. Build Release first." >&2
    exit 1
fi

echo "=== CPU & Kernel Info ==="
lscpu | grep -E "Model name|CPU\(s\):|L1d|L2|L3|Flags" || true
uname -a

EVENTS="cycles,instructions,branches,branch-misses,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses,dTLB-loads,dTLB-load-misses"
OUT_FILE="${OUT_DIR}/perf_counters_$(date +%Y%m%d_%H%M%S).txt"

echo "=== Running perf stat ($EVENTS) on $BIN ==="
perf stat -r 5 -e "$EVENTS" "$BIN" 2>&1 | tee "$OUT_FILE"
echo "Saved PMU counter report to: $OUT_FILE"
