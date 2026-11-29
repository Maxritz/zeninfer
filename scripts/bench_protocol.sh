#!/usr/bin/env bash
# Sweep driver for the shape bench.
#
# The bench binary now owns the statistics: it takes RUNS spaced samples per
# shape and prints the median, the min..max spread, an UNSTABLE flag and
# ffn_down/ffn_gate, which cancels a clock or power drop that moves every shape
# together. This script only walks token counts and keeps a log, so there is one
# implementation of the measurement rather than two.
#
# Why the ratio matters: ffn-down at T=512 has read 1.150, 1.274 and 1.460 ms on
# the same binary. Only numbers whose ranges do not overlap, or whose ratio moved
# while the gate did not, are worth comparing.
#
# Usage:
#   scripts/bench_protocol.sh                     # 128 256 384 512 640 768
#   TOKENS="512" scripts/bench_protocol.sh
#   RUNS=5 ITERS=3 REPS=20 BENCH_SPACING=15 scripts/bench_protocol.sh
#
# Env: BIN, TOKENS, RUNS, ITERS, REPS, BENCH_SPACING, OUTDIR

set -uo pipefail

BIN=${BIN:-./build-dx12/zen_d3d12_gemm_bench.exe}
TOKENS=${TOKENS:-"128 256 384 512 640 768"}
RUNS=${RUNS:-3}
ITERS=${ITERS:-3}
REPS=${REPS:-20}
export BENCH_SPACING=${BENCH_SPACING:-8}
OUTDIR=${OUTDIR:-bench-results}

if [ ! -x "$BIN" ]; then
    echo "bench binary not found: $BIN" >&2
    exit 1
fi

mkdir -p "$OUTDIR"
LOG="$OUTDIR/bench-$(date +%Y%m%d-%H%M%S).txt"

{
    echo "commit:  $(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "started: $(date -Is)"
    echo "points:  $TOKENS  runs=$RUNS iters=$ITERS reps=$REPS spacing=${BENCH_SPACING}s"
    echo
} | tee "$LOG"

for t in $TOKENS; do
    echo "=== tokens=$t ===" | tee -a "$LOG"
    "$BIN" "$t" "$ITERS" "$REPS" "$RUNS" | tee -a "$LOG"
    echo | tee -a "$LOG"
done

echo "log: $LOG"
