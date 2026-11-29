#!/usr/bin/env bash
# Repeatable GEMM bench protocol.
#
# Why this exists: the same binary measured ffn-down at T=512 as 1.150, 1.274
# and 1.460 ms on this machine. A single run cannot tell a code change from the
# machine's own state, so every number this script prints carries a spread and a
# control-shape check.
#
# What it does, per token count:
#   - RUNS spaced repetitions (default 3) of `zen_d3d12_gemm_bench <tokens> iters reps`
#   - writes every sample to bench-results/gemm-<stamp>.csv
#   - prints the median and the (min..max) spread per shape
#   - prints down/gate, a ratio that cancels clock drift, since ffn_gate is a
#     control shape whose kernel is unchanged by tile/K work
#   - warns when the control shape itself drifts more than CONTROL_TOL percent
#     across the run, which invalidates the comparison rather than the code
#
# Reading the output: only compare medians whose spreads overlap-free, and only
# when the control did not drift. Otherwise re-run the point.
#
# Usage:
#   scripts/bench_protocol.sh                     # 128 256 384 512 640 768
#   TOKENS="512" scripts/bench_protocol.sh
#   RUNS=5 SPACING=15 scripts/bench_protocol.sh
#
# Env: BIN, TOKENS, RUNS, SPACING, ITERS, REPS, OUTDIR, CONTROL_TOL

set -uo pipefail

BIN=${BIN:-./build-dx12/zen_d3d12_gemm_bench.exe}
TOKENS=${TOKENS:-"128 256 384 512 640 768"}
RUNS=${RUNS:-3}
SPACING=${SPACING:-8}
ITERS=${ITERS:-3}
REPS=${REPS:-20}
OUTDIR=${OUTDIR:-bench-results}
CONTROL_TOL=${CONTROL_TOL:-5}

if [ ! -x "$BIN" ]; then
    echo "bench binary not found: $BIN" >&2
    exit 1
fi

mkdir -p "$OUTDIR"
STAMP=$(date +%Y%m%d-%H%M%S)
# SUMMARY_OF re-summarises an existing CSV without benchmarking again.
CSV=${SUMMARY_OF:-"$OUTDIR/gemm-$STAMP.csv"}
HEAD="$OUTDIR/gemm-$STAMP-summary.txt"

if [ -z "${SUMMARY_OF:-}" ]; then
    echo "ts,tokens,run,shape,ms,tflops" > "$CSV"
fi

{
    echo "protocol: RUNS=$RUNS SPACING=${SPACING}s ITERS=$ITERS REPS=$REPS"
    echo "binary:   $BIN"
    echo "commit:   $(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "started:  $(date -Is)"
    echo "control:  ffn_gate, tolerance ${CONTROL_TOL}%"
    # GPU identity only; Windows exposes no GPU core clock through standard
    # counters, so the control shape is what detects a clock or power drop.
    powershell.exe -NoProfile -Command \
        "Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name" \
        2>/dev/null | tr -d '\r' | sed 's/^/gpu:      /'
    echo
} | tee "$HEAD"

run_point() {
    local tokens=$1 run=$2
    "$BIN" "$tokens" "$ITERS" "$REPS" 2>&1 | awk -v ts="$(date -Is)" -v tok="$tokens" -v rn="$run" -v csv="$CSV" '
        /kernel=/ {
            shape = $1
            ms = ""
            tfl = ""
            for (i = 1; i <= NF; ++i) {
                if ($i == "kernel=") { ms = $(i + 1) }
                if ($i ~ /^\(/) { gsub(/[()]/, "", $i); tfl = $i }
            }
            if (ms != "") {
                printf "%s,%s,%s,%s,%s,%s\n", ts, tok, rn, shape, ms, tfl >> csv
            }
        }'
}

if [ -z "${SUMMARY_OF:-}" ]; then
    for t in $TOKENS; do
        for r in $(seq 1 "$RUNS"); do
            run_point "$t" "$r"
            if [ "$r" -lt "$RUNS" ]; then sleep "$SPACING"; fi
        done
        # spacing between token counts too, so a point does not inherit the
        # previous point's thermal state
        sleep "$SPACING"
    done
fi

# Median and spread per (tokens, shape), plus the down/gate ratio.
awk -F, -v tol="$CONTROL_TOL" '
    NR == 1 { next }
    {
        key = $2 " " $4
        n[key]++
        v[key, n[key]] = $5 + 0
        order[++k] = key
    }
    function median(key,   i, j, t, c) {
        c = n[key]
        for (i = 1; i <= c; ++i) s[i] = v[key, i]
        for (i = 1; i <= c; ++i)
            for (j = i + 1; j <= c; ++j)
                if (s[j] < s[i]) { t = s[i]; s[i] = s[j]; s[j] = t }
        return (c % 2) ? s[(c + 1) / 2] : (s[c / 2] + s[c / 2 + 1]) / 2
    }
    END {
        printf "%-8s %-10s %9s %9s %9s %7s\n", "tokens", "shape", "median", "min", "max", "spread%"
        for (i = 1; i <= k; ++i) {
            key = order[i]
            if (seen[key]++) continue
            c = n[key]; lo = 1e9; hi = 0
            for (j = 1; j <= c; ++j) {
                if (v[key, j] < lo) lo = v[key, j]
                if (v[key, j] > hi) hi = v[key, j]
            }
            med[key] = median(key)
            spread = (med[key] > 0) ? 100.0 * (hi - lo) / med[key] : 0
            spread_of[key] = spread
            printf "%-8s %-10s %9.3f %9.3f %9.3f %6.1f%%\n", substr(key, 1, index(key, " ") - 1), substr(key, index(key, " ") + 1), med[key], lo, hi, spread
            tok = substr(key, 1, index(key, " ") - 1)
            if (!(tok in gate_med)) gate_med[tok] = 0
            if (substr(key, index(key, " ") + 1) == "ffn_gate") gate_med[tok] = med[key]
        }
        print ""
        printf "%-8s %-10s %9s %9s\n", "tokens", "ratio", "down/gate", "gate_ms"
        for (i = 1; i <= k; ++i) {
            key = order[i]
            if (substr(key, index(key, " ") + 1) != "ffn_down") continue
            tok = substr(key, 1, index(key, " ") - 1)
            if (ratio_done[tok]++) continue
            g = gate_med[tok]
            printf "%-8s %-10s %9.3f %9.3f\n", tok, "down/gate", (g > 0 ? med[key] / g : 0), g
            if (g > 0) {
                lo_r = med[order[i]] / g
                all_ratio[++nr] = lo_r
                ratio_tok[nr] = tok
            }
        }
        print ""
        bad = 0
        for (i = 1; i <= k; ++i) {
            key = order[i]
            if (substr(key, index(key, " ") + 1) != "ffn_gate") continue
            if (gate_done[key]++) continue
            tok = substr(key, 1, index(key, " ") - 1)
            if (!(key in spread_of)) continue
            sp = spread_of[key]
            if (sp > tol) {
                if (!bad) print "WARNING: control shape drifted more than " tol "% - re-run these points:"
                bad = 1
                printf "  T=%-6s ffn_gate spread %.1f%%\n", tok, sp
            }
        }
        if (!bad) print "control OK: ffn_gate spread within " tol "% at every point"
        print ""
        print "note: per-shape spread above " tol "% means the median is soft; compare only"
        print "      medians whose min..max ranges do not overlap, and prefer down/gate," 
        print "      which cancels a clock drop that moves every shape together."
    }
' "$CSV" | tee -a "$HEAD"

echo
echo "samples: $CSV"
echo "summary: $HEAD"
