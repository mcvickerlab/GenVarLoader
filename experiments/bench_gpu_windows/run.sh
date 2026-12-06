#!/usr/bin/env bash
# Run under a GPU lock, from the repo root:
#   for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done
#   flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n bash experiments/bench_gpu_windows/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES=N and hold /root/.locks/gpuN}"

# Record the pod load (shared pod: other cards may be busy).
{
  echo "date: $(date -Is)"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
} | tee "$HERE/gpu_load.txt"

if [ ! -d tests/data/1kg/phased_1kg.svar.gvl ]; then
  pixi run -e dev gen-1kg
fi

# Full hg38: the FASTA under /workspace is read-only for us, so symlink it into
# an ephemeral scratch dir and let gvl build its .gvlfa cache there.
HG38_SRC="${HG38_SRC:-/workspace/aster-scratch/aster_v1/ref/GRCh38.d1.vd1.fa}"
HG38_ARGS=()
if [ -f "$HG38_SRC" ]; then
  SCRATCH="${SCRATCH:-/root/gvl_bench_scratch}"
  mkdir -p "$SCRATCH"
  ln -sf "$HG38_SRC" "$SCRATCH/$(basename "$HG38_SRC")"
  if [ -f "$HG38_SRC.fai" ]; then
    ln -sf "$HG38_SRC.fai" "$SCRATCH/$(basename "$HG38_SRC").fai"
  fi
  HG38_ARGS=(--hg38 "$SCRATCH/$(basename "$HG38_SRC")")
fi

pixi run -e dev python "$HERE/bench.py" "${HG38_ARGS[@]}" "$@" 2>&1 | tee "$HERE/run.log"
