#!/usr/bin/env bash
# Run under a GPU lock, from the repo root:
#   for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done
#   flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n bash experiments/bench_gpu_haplotypes/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES=N and hold /root/.locks/gpuN}"

{
  echo "date: $(date -Is)"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
} | tee "$HERE/gpu_load.txt"

if [ ! -f tests/data/1kg/filtered.bcf ]; then
  pixi run -e dev gen-1kg
fi

pixi run -e dev python "$HERE/bench.py" "$@" 2>&1 | tee "$HERE/run.log"
