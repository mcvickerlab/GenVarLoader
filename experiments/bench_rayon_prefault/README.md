# Rayon retest with a pre-faulted output buffer

## Question

An earlier investigation saw no Rayon speedup in the haplotype reconstruction kernel and
hypothesized that first-touch page faults on a freshly allocated output buffer dominate
and serialize the work. An older rebaseline also reported "no speedup", but its
`should_parallelize` 1 MiB floor kept every run serial, so Rayon was never exercised.
This benchmark passes `parallel` directly to Rust to test the hypothesis properly.

## Method

- Dataset: `tests/data/1kg/phased_1kg.svar.gvl` (100 regions x 5 samples), hg38 reference,
  `with_seqs("haplotypes")`, `rc_neg=False`, `with_len(10000)` (the requested 10,000 was
  accepted, so no fallback was used; length used = 10000). Batch = 1024 random
  (region, sample) pairs (seed 0), 20,480,000 output bytes.
- The kwargs of the real fused call (`reconstruct_haplotypes_fused`) are captured once by
  monkeypatching `_haps.reconstruct_haplotypes_fused`; `geno_offsets` is the read-only
  strided `(2, n)` view from Task 1.
- Three kernel/alloc rows, each with `parallel` in {False, True}, timed with
  `perf_counter_ns` around the FFI call only (5 warmup, 30 reps, min and median reported):
  - `fused / rust-uninit`: the original fused function (allocates inside Rust).
  - `core / fresh`: non-fused FFI, `np.empty` allocated inside the timed region each rep.
  - `core / prefault`: non-fused FFI, one buffer zero-filled before warmup and reused.
- `parallel` is a literal bool handed to Rust, never routed through `should_parallelize`.
- Correctness gate (once, before timing): core output (`parallel=False`) must equal the
  fused output byte for byte; the run aborts otherwise. It passed in every process.
- One process per thread count T in 1,2,4,8,16,32; `GVL_NUM_THREADS` and
  `RAYON_NUM_THREADS` are both set to T before importing genvarloader.
- `summarize.py` regenerates the table below from `results.csv`.

## Machine

- `os.cpu_count()` (recorded in `results.csv`): 128; shell `nproc` (affinity-limited) reported 120. Shared with other jobs. CPU: INTEL(R) XEON(R) PLATINUM 8562Y+.
- Load average (1 min) was high and uncontrolled: 50.9 to 59.8 during the sweep
  (`uptime` before: 62.43, after: 50.89). Treat absolute numbers at T=16/32 with caution.

## Results

| threads | kernel | alloc | parallel | min ms | GB/s |
|---|---|---|---|---|---|
| 1 | fused | rust-uninit | False | 1.391 | 14.73 |
| 1 | core | fresh | False | 1.282 | 15.98 |
| 1 | core | prefault | False | 1.202 | 17.04 |
| 1 | fused | rust-uninit | True | 1.398 | 14.65 |
| 1 | core | fresh | True | 1.228 | 16.68 |
| 1 | core | prefault | True | 1.200 | 17.07 |
| 2 | fused | rust-uninit | False | 1.297 | 15.79 |
| 2 | core | fresh | False | 1.158 | 17.69 |
| 2 | core | prefault | False | 1.115 | 18.37 |
| 2 | fused | rust-uninit | True | 0.723 | 28.31 |
| 2 | core | fresh | True | 0.630 | 32.49 |
| 2 | core | prefault | True | 0.617 | 33.20 |
| 4 | fused | rust-uninit | False | 1.337 | 15.32 |
| 4 | core | fresh | False | 1.188 | 17.24 |
| 4 | core | prefault | False | 1.157 | 17.69 |
| 4 | fused | rust-uninit | True | 0.391 | 52.32 |
| 4 | core | fresh | True | 0.330 | 62.15 |
| 4 | core | prefault | True | 0.326 | 62.75 |
| 8 | fused | rust-uninit | False | 1.348 | 15.19 |
| 8 | core | fresh | False | 1.194 | 17.15 |
| 8 | core | prefault | False | 1.167 | 17.55 |
| 8 | fused | rust-uninit | True | 0.317 | 64.62 |
| 8 | core | fresh | True | 0.246 | 83.37 |
| 8 | core | prefault | True | 0.233 | 87.94 |
| 16 | fused | rust-uninit | False | 1.317 | 15.55 |
| 16 | core | fresh | False | 1.167 | 17.55 |
| 16 | core | prefault | False | 1.144 | 17.91 |
| 16 | fused | rust-uninit | True | 0.207 | 99.13 |
| 16 | core | fresh | True | 0.149 | 137.18 |
| 16 | core | prefault | True | 0.158 | 130.02 |
| 32 | fused | rust-uninit | False | 1.960 | 10.45 |
| 32 | core | fresh | False | 1.242 | 16.49 |
| 32 | core | prefault | False | 1.139 | 17.97 |
| 32 | fused | rust-uninit | True | 0.281 | 72.85 |
| 32 | core | fresh | True | 0.172 | 118.86 |
| 32 | core | prefault | True | 0.166 | 123.17 |

Serial / parallel speedup (min ms), core kernel:

| T | prefault | fresh |
|---|---|---|
| 1 | 1.00x | 1.04x |
| 2 | 1.81x | 1.84x |
| 4 | 3.55x | 3.60x |
| 8 | 5.01x | 4.86x |
| 16 | 7.26x | 7.82x |
| 32 | 6.85x | 7.21x |

## Verdict: INCONCLUSIVE (hypothesis not supported)

Pre-set rule: Confirmed needs `core/prefault` parallel >= 1.5x serial at some T >= 4 AND
`core/fresh` parallel < 1.2x serial at that T; Refuted needs prefault parallel < 1.2x at
every T.

- Condition 1 holds: prefault parallel is 3.55x at T=4 (up to 7.26x at T=16).
- Condition 2 fails: fresh parallel is 3.60x at T=4 (and 4.86x to 7.82x at higher T), far
  above the 1.2x ceiling.
- Refuted does not apply, since prefault speedup is well above 1.2x.

So by the rule the outcome is Inconclusive, but the substance is clear: Rayon scales well
whether or not the buffer is pre-faulted, so first-touch page faults are not what hides
parallel speedup. Pre-faulting made little difference (fresh vs prefault within about 5%
at most T). The earlier "no speedup" result is explained by the size gate keeping runs serial.

Parallel-engaged check: parallel=True timings differ strongly between T=1 and T=32 (e.g.
core/prefault 1.200 ms vs 0.166 ms), so Rayon did engage; no caveat on that front.
Other caveats: heavy shared-machine load, and T=32 is slower than T=16 for several rows
(the fused kernel at T=32 serial also looks noisy, 1.96 ms vs about 1.35 ms at other T).
Fused is consistently slower than core at the same parallelism (e.g. T=16 parallel 0.207
vs 0.149 ms), likely the diff/offset computation and uninitialized allocation inside the
fused call; not investigated here.

Next step: the real-world serial-by-default gap is `should_parallelize`'s 1 MiB floor and
thresholds, so revisit that dispatch policy (parallel is a 3.5x to 7x win at 20 MB batches)
rather than reusing output buffers in the fused kernel.
