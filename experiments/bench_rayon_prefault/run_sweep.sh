#!/usr/bin/env bash
# Sweep thread counts, one process per T (Rayon's pool is fixed per process).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=experiments/bench_rayon_prefault/results.csv
rm -f "$OUT"
uptime
for T in 1 2 4 8 16 32; do
  pixi run -e dev python experiments/bench_rayon_prefault/bench.py --threads "$T" --csv "$OUT"
done
uptime
