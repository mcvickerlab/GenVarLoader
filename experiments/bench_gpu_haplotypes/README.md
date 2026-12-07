# GPU SVAR3 haplotypes vs CPU DataLoader (Borzoi scale)

End-to-end batches/s of `to_dataloader(..., device="cuda")` (workers build
deferred `HapPayload`s, the main process gathers on the GPU) against a plain
`to_dataloader(num_workers=W)` whose batches are moved with `.to("cuda")`.

## How to run

From the repo root, holding a GPU lock for the whole run:

```bash
for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done
flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n bash experiments/bench_gpu_haplotypes/run.sh
```

`run.sh` refuses to run without `CUDA_VISIBLE_DEVICES`, records pod load in
`gpu_load.txt`, and runs `bench.py` (log in `run.log`). Outputs: `results.csv`
(`config,samples,W,L,cpu_bps,gpu_bps,speedup`), `system_info.json`.

## Setup

- Dataset: SVAR3 store from the 1kGP chr21/22 fixture (`filtered.bcf`, 5 samples,
  diploid), hg38 chr21/22 reference. 400 random 524,288 bp regions (seed 0) x 5
  samples = 2000 cells, `with_seqs("haplotypes").with_len(524288)` (fixed length).
- `samples` = `batch_size` (cells per batch); each cell is 2 haplotypes, so a
  batch holds `2 x samples x 524,288` bytes (2 MiB / 8 MiB / 16 MiB).
- Each config: one warm-up epoch, then 3 timed epochs of 60 batches
  (`drop_last=True`, no shuffle); median reported. The clock stops after
  `torch.cuda.synchronize()`. Every batch size is first checked byte-for-byte
  against the CPU output (all passed). Workers are forked fresh each epoch for
  both paths, so startup cost is in both numbers.
- Whole run took about 8 minutes, well inside the 45 minute budget.
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, card 4 (lock
  `/root/.locks/gpu4`). The pod is shared; other cards were busy (see
  `gpu_load.txt`). CPU: see `system_info.json`.

## Results

| samples | W | CPU b/s | GPU b/s | speedup |
|--------:|--:|--------:|--------:|--------:|
| 2  | 4 | 117.9 | 133.2 | 1.13x |
| 2  | 8 | 104.0 | 117.4 | 1.13x |
| 8  | 4 | 29.9  | 55.3  | 1.85x |
| 8  | 8 | 40.3  | 63.1  | 1.57x |
| 16 | 4 | 13.9  | 34.1  | 2.45x |
| 16 | 8 | 25.7  | 59.1  | 2.30x |

## Reading

Speedup is 1.1x to 2.5x, growing with batch size. The spec's 3x target is not
met in any config here; it is not a merge gate. At 2 cells per batch the
loader is dominated by per-batch overhead and the gain is marginal. The CPU
path's cost scales with bytes (each batch is built and copied to the device as
dense bytes), while the GPU path ships only copy segments, so the larger
batches gain the most. Larger batches and fewer workers show the biggest
gaps; with more workers the CPU path improves more than the GPU path, which is
limited by the single main-process gather loop. Numbers come from one run on a
shared pod with a 5-sample fixture, so expect run-to-run noise (the W=4 vs
W=8 ordering for the CPU path is not stable at 8 samples).
