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

The CPU baseline converts each `S1` batch to a uint8 tensor and copies it with
`.to("cuda")` (asserted to be a cuda tensor every batch), then the clock stops
after `torch.cuda.synchronize()`. `pin_memory` was not used on either path.
An earlier run of this benchmark skipped that copy (numpy `S1` batches were
left on the host); its numbers are superseded.

Card 3 this run (pod shared; see `gpu_load.txt`).

| samples | W | CPU b/s | GPU b/s | speedup |
|--------:|--:|--------:|--------:|--------:|
| 2  | 4 | 134.5 | 152.8 | 1.14x |
| 2  | 8 | 120.6 | 123.5 | 1.02x |
| 8  | 4 | 38.7  | 76.7  | 1.98x |
| 8  | 8 | 28.7  | 85.5  | 2.98x |
| 16 | 4 | 16.4  | 43.3  | 2.64x |
| 16 | 8 | 24.9  | 61.7  | 2.48x |

Against the best CPU worker count for each batch size, the best GPU config is
1.14x (2 samples), 2.21x (8; 85.5 vs 38.7) and 2.48x (16; 61.7 vs 24.9).

## Reading

- The spec's 3x target is not met against the best CPU config at any batch size
  (the single 2.98x cell compares GPU W=8 with a CPU W=8 that was slower than
  its own W=4). It is not a merge gate.
- At 2 samples per batch the two paths are within 2-14%, and both get slower
  at W=8 than W=4.
- The GPU path gains from W=4 to W=8 at 8 and 16 samples (76.7 to 85.5, and
  43.3 to 61.7 batches/s).
- The CPU path does not scale consistently from W=4 to W=8: it got slower at 8
  samples (38.7 to 28.7) and faster at 16 (16.4 to 24.9). At W=4 it processes
  roughly 270 (2), 310 (8) and 260 (16) cells/s, i.e. about flat per cell,
  which is consistent with the CPU path being saturated at 4 workers.
- Causes were not measured. One run per config on a shared pod with a 5-sample
  fixture: expect noise, particularly the CPU W=8 cells.
