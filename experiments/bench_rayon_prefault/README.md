# Rayon retest with a pre-faulted output buffer

## Question

An earlier investigation saw no Rayon speedup in the haplotype reconstruction kernel and
hypothesized that first-touch page faults on a freshly allocated output buffer dominate
and serialize the work. An older rebaseline also reported "no speedup", but its
`should_parallelize` 1 MiB floor kept every run serial, so Rayon was never exercised.
This benchmark passes `parallel` directly to Rust to test the hypothesis properly.

## Revision

The first sweep's `core/fresh` arm was invalid: the freed 20 MB `np.empty` buffer was
reused by glibc (its dynamic mmap threshold rose after the first munmap), so after warmup
every timed rep touched already-faulted pages (0 minor faults). The sweep was re-run with a
fixed `MALLOC_MMAP_THRESHOLD_=131072` and per-rep fault counts; the verdict below uses
only the new data.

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
  - `core / fresh`: non-fused FFI, `np.empty` allocated inside the timed region each rep
    (with a fixed mmap threshold, see Revision, so each rep gets a new mapping).
  - `core / prefault`: non-fused FFI, one buffer zero-filled before warmup and reused.
- `parallel` is a literal bool handed to Rust, never routed through `should_parallelize`.
- Correctness gate (once, before timing): core output (`parallel=False`) must equal the
  fused output byte for byte; the run aborts otherwise. It passed in every process.
- One process per thread count T in 1,2,4,8,16,32; `GVL_NUM_THREADS` and
  `RAYON_NUM_THREADS` are both set to T before importing genvarloader.
- `run_sweep.sh` exports `MALLOC_MMAP_THRESHOLD_=131072` for every bench process. A fixed
  threshold disables glibc's dynamic raise, so each large `np.empty` and the fused kernel's
  Rust `Vec` get a fresh mmap (first-touch faults) per call.
- `minflt_per_rep`: mean `ru_minflt` delta per timed rep (`resource.getrusage`); `loadavg1`
  is sampled before each config's timing.
- `summarize.py` regenerates the table below from `results.csv`.

## Machine

- `os.cpu_count()` (recorded in `results.csv`): 128; shell `nproc` (affinity-limited) reported 120. Shared with other jobs. CPU: INTEL(R) XEON(R) PLATINUM 8562Y+.
- Load average (1 min) was high and uncontrolled: 36.0 to 39.8 during the sweep
  (`uptime` before: 39.76, after: 36.01). Treat absolute numbers at T=16/32 with caution.

## Results

| threads | kernel | alloc | parallel | min ms | GB/s | minflt/rep |
|---|---|---|---|---|---|---|
| 1 | fused | rust-uninit | False | 7.948 | 2.58 | 5001 |
| 1 | core | fresh | False | 2.540 | 8.06 | 402 |
| 1 | core | prefault | False | 1.208 | 16.95 | 0 |
| 1 | fused | rust-uninit | True | 10.050 | 2.04 | 5001 |
| 1 | core | fresh | True | 2.878 | 7.12 | 402 |
| 1 | core | prefault | True | 1.193 | 17.17 | 0 |
| 2 | fused | rust-uninit | False | 8.440 | 2.43 | 5002 |
| 2 | core | fresh | False | 2.464 | 8.31 | 402 |
| 2 | core | prefault | False | 1.249 | 16.40 | 0 |
| 2 | fused | rust-uninit | True | 5.344 | 3.83 | 5003 |
| 2 | core | fresh | True | 1.468 | 13.95 | 402 |
| 2 | core | prefault | True | 0.604 | 33.88 | 0 |
| 4 | fused | rust-uninit | False | 8.181 | 2.50 | 5001 |
| 4 | core | fresh | False | 2.404 | 8.52 | 402 |
| 4 | core | prefault | False | 1.192 | 17.18 | 0 |
| 4 | fused | rust-uninit | True | 3.284 | 6.24 | 5004 |
| 4 | core | fresh | True | 1.137 | 18.01 | 406 |
| 4 | core | prefault | True | 0.311 | 65.95 | 0 |
| 8 | fused | rust-uninit | False | 8.132 | 2.52 | 5003 |
| 8 | core | fresh | False | 2.441 | 8.39 | 402 |
| 8 | core | prefault | False | 1.183 | 17.31 | 0 |
| 8 | fused | rust-uninit | True | 2.396 | 8.55 | 5008 |
| 8 | core | fresh | True | 0.907 | 22.58 | 414 |
| 8 | core | prefault | True | 0.207 | 98.84 | 0 |
| 16 | fused | rust-uninit | False | 7.782 | 2.63 | 5001 |
| 16 | core | fresh | False | 2.163 | 9.47 | 402 |
| 16 | core | prefault | False | 1.124 | 18.22 | 0 |
| 16 | fused | rust-uninit | True | 1.562 | 13.11 | 5023 |
| 16 | core | fresh | True | 0.604 | 33.93 | 425 |
| 16 | core | prefault | True | 0.226 | 90.46 | 0 |
| 32 | fused | rust-uninit | False | 7.919 | 2.59 | 5001 |
| 32 | core | fresh | False | 2.571 | 7.97 | 402 |
| 32 | core | prefault | False | 1.161 | 17.64 | 0 |
| 32 | fused | rust-uninit | True | 1.893 | 10.82 | 5044 |
| 32 | core | fresh | True | 0.859 | 23.85 | 458 |
| 32 | core | prefault | True | 0.144 | 141.96 | 0 |

Serial / parallel speedup (min ms), core kernel:

| T | prefault | fresh |
|---|---|---|
| 1 | 1.01x | 0.88x |
| 2 | 2.07x | 1.68x |
| 4 | 3.84x | 2.11x |
| 8 | 5.71x | 2.69x |
| 16 | 4.97x | 3.58x |
| 32 | 8.05x | 2.99x |

Fault counts (`minflt_per_rep`): `core/prefault` is 0 (one row 0.3, one 0.1). `core/fresh`
is about 402 per rep, not the ~5000 expected for 20.48 MB of 4 KiB pages; numpy
madvises large allocations for transparent huge pages, so most of the buffer is faulted in
huge-page units. The faults are real (nonzero, with a clear time cost below), just
fewer and larger. `fused/rust-uninit` (system allocator, 4 KiB pages) shows about 5000
per rep. Parallel rows add a few to a few dozen extra faults from worker-thread stacks.

### Fault-cost

Direct cost of first-touch (core fresh minus prefault, min ms):

| T | serial fresh vs prefault | parallel fresh vs prefault |
|---|---|---|
| 1 | 2.540 vs 1.208 (+1.33) | 2.878 vs 1.193 (+1.69) |
| 2 | 2.464 vs 1.249 (+1.22) | 1.468 vs 0.604 (+0.86) |
| 4 | 2.404 vs 1.192 (+1.21) | 1.137 vs 0.311 (+0.83) |
| 8 | 2.441 vs 1.183 (+1.26) | 0.907 vs 0.207 (+0.70) |
| 16 | 2.163 vs 1.124 (+1.04) | 0.604 vs 0.226 (+0.38) |
| 32 | 2.571 vs 1.161 (+1.41) | 0.859 vs 0.144 (+0.71) |

First touch roughly doubles the serial kernel time (+1.0 to 1.4 ms on a ~1.2 ms kernel).
Under Rayon the fault cost shrinks only partly (+0.4 to +0.9 ms), so it becomes the
dominant term at high T (fresh parallel 0.6-0.9 ms vs prefault 0.14-0.23 ms).

## Verdict: INCONCLUSIVE (hypothesis partly supported)

Pre-set rule: **Confirmed** if `core/prefault/parallel=True` at some `T >= 4` is >= 1.5x
faster (min ms) than `core/prefault/parallel=False`, AND `core/fresh/parallel=True` at the
same `T` is < 1.2x faster than `core/fresh/parallel=False`. **Refuted** if
`core/prefault/parallel=True` is < 1.2x faster than serial at every `T`. **Inconclusive**
otherwise.

- Condition 1 holds: prefault parallel is 3.84x at T=4 (up to 8.05x at T=32).
- Condition 2 fails: fresh parallel is 2.11x at T=4 (2.69x, 3.58x, 2.99x at T=8, 16, 32),
  above the 1.2x ceiling at every T >= 4.
- Refuted does not apply: prefault speedup is well above 1.2x.

By the rule the outcome is Inconclusive. Substantively: Rayon still scales with a fresh
buffer (2x to 3.6x), so first-touch faults do not erase the parallel speedup, but they cost
roughly 1.2 ms serial and cap the scaling (prefault reaches 5x to 8x). The earlier "no
speedup" result is consistent with the `should_parallelize` size gate keeping runs serial
(per `docs/roadmaps/phase-5-w6-perf-rebaseline.md`, W6 Xeon rebaseline); the spec's M4 Pro
measurement was not re-checked here.

Parallel-engaged check: parallel=True timings differ strongly between T=1 and T=32 (e.g.
core/prefault 1.193 ms vs 0.144 ms), so Rayon did engage.

Caveats: heavy shared-machine load. The 1kg test dataset is small (inputs are
cache-resident), unlike calla-asca scale, so the compute-vs-memory balance differs at
production size. `fused/rust-uninit` is slower than `core/fresh` at the same
parallelism here (e.g. T=16 parallel 1.562 vs 0.604 ms), consistent with its 4 KiB-page
faults (about 5000 per rep vs 402 under numpy's huge-page-advised buffers); not investigated
further.

Next step: the real-world serial-by-default gap is `should_parallelize`'s 1 MiB floor and
thresholds, so revisit that dispatch policy (parallel is a 2x to 8x win at 20 MB batches)
and consider whether the fused kernel's output allocation should be huge-page-advised.
