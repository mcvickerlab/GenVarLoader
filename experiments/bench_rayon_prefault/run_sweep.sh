#!/usr/bin/env bash
# Sweep thread counts, one process per T (Rayon's pool is fixed per process).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=experiments/bench_rayon_prefault/results.csv
rm -f "$OUT"
# Fixed mmap threshold disables glibc's dynamic raise, so every large allocation is a
# fresh mmap (first-touch faults on each call) instead of reusing faulted heap pages.
export MALLOC_MMAP_THRESHOLD_=131072
uptime
for T in 1 2 4 8 16 32; do
  pixi run -e dev python experiments/bench_rayon_prefault/bench.py --threads "$T" --csv "$OUT"
done
uptime
