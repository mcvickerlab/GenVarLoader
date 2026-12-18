# GPU variant windows vs CPU

Benchmark for the GPU build of `"variant-windows"` tokens (`gvl.GpuReference`,
`gvl.WindowPayload`, `gvl.build_windows`) against the CPU Rust path. Spec:
`docs/superpowers/specs/2026-12-06-gpu-reference-variant-windows-design.md`
(Success criteria).

## How to run

From the repo root, holding a GPU lock for the whole run:

```bash
for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done
flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n bash experiments/bench_gpu_windows/run.sh
```

`run.sh` records the pod's GPU load (`gpu_load.txt`), builds the 1kg fixture if
it is missing (`pixi run -e dev gen-1kg`), and runs `bench.py` (log in
`run.log`). If `/workspace/aster-scratch/aster_v1/ref/GRCh38.d1.vd1.fa` exists
(override with `HG38_SRC=`), it is symlinked into `/root/gvl_bench_scratch/` so
the `.gvlfa` cache is built there, never under `/workspace`.

Outputs: `results.csv` (`config,n_var,L,cpu_ms,gpu_ms,speedup`),
`reference.csv`, `system_info.json`, `gpu_load.txt`, `run.log`.

## Run conditions

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB). torch
  2.13.0+cu130, triton 3.7.1. The "before" numbers were taken on card 0 (held
  via `flock /root/.locks/gpu0`); the "after" numbers on card 1 (held via
  `flock /root/.locks/gpu1`, `CUDA_VISIBLE_DEVICES=1`).
- The measured card was idle at the start of each run (3 MiB used, 0 %). The
  pod is shared; other cards may be busy. See `gpu_load.txt` (after run).
- CPU: Intel Xeon Platinum 8562Y+, 128 logical CPUs, 1 TB RAM. The CPU window
  build (`assemble_variant_buffers`) is single-threaded, as in `ds[...]`.
- Median of 30 repetitions after 5 warm-ups. GPU times use `torch.cuda.Event`s;
  end-to-end times use wall clock with `torch.cuda.synchronize()`.
- Every configuration is checked byte-for-byte against the CPU oracle (tokens,
  token offsets, row offsets, and for end-to-end every field buffer and
  `.shape`) before it is timed. All passed.

## What is measured

**Build** (`ref="window"`, `alt="window"`, uint8 tokens): `n_var` variants
sampled from the real 1kg chr21/22 variant table (287,092 variants, real hg38
chr21/22 sequence), in rows of 0-30 variants. CPU is the Rust FFI
`_assemble_variant_buffers_rust`. Three GPU numbers:

- `build_kernel`: payload already on the device; times allocating the outputs
  and launching the Triton kernel(s). Before: two launches (ref_window,
  alt_window). After: one fused launch for every output. Includes the
  host-side Python/Triton launch cost. This is the spec's "payload already on
  the GPU" number.
- `build_graph`: the same launches replayed from a CUDA graph, i.e. device
  execution time without host launch overhead. A lower bound, not something the
  library does today.
- `build_staged`: the public `gvl.build_windows(payload, gpu_ref)` from a host
  payload: packs every payload array into a pinned buffer, one H2D copy, then
  the kernels.

**End-to-end** on the 1kg SVAR dataset (100 regions x 5 samples x 2 haplotypes,
10 kb regions): CPU is `ds[r, s]` eager plus copying every output buffer
(tokens, offsets, field arrays) with `.to(device)`. GPU is `ds[r, s]` deferred
plus `payload.to_device(gpu_ref)`. Batches are random instance subsets with
about 350 and 4096 variants (388 and 4173 actual), plus the whole dataset
(14,835 variants). `e2e_getitem` and `e2e_finish` split each path into the
`ds[...]` part and the device part.

## Results

"Before" is the first GPU-windows implementation (commit `f98aeb76`); "after"
is the low-overhead build (`perf(gpu): cut per-batch host overhead ...`). CPU
columns are from the after run; the before run's CPU numbers agree to within
noise at the e2e sizes (`git show f98aeb76:experiments/bench_gpu_windows/results.csv`).
The CPU build at 16,384 variants is the noisiest number here (1.7-3.9 ms
across runs on this shared pod).

### Build (ms, speedup = cpu / gpu)

| n_var | L | CPU | kernel before → after | x after | graph (device only) | x | build_windows (staged) before → after | x after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 350 | 16 | 0.024 | 0.050 → 0.039 | 0.6 | 0.009 | 2.7 | 0.239 → **0.139** | 0.17 |
| 350 | 128 | 0.058 | 0.050 → 0.039 | 1.5 | 0.009 | 6.3 | 0.238 → **0.141** | 0.41 |
| 4096 | 16 | 0.300 | 0.051 → 0.039 | 7.6 | 0.014 | 20.8 | 0.253 → **0.149** | 2.0 |
| 4096 | 128 | 0.870 | 0.058 → 0.059 | 14.8 | 0.036 | 24.2 | 0.250 → **0.149** | 5.8 |
| 16384 | 16 | 1.761 | 0.061 → 0.069 | 25.5 | 0.045 | 38.8 | 0.324 → **0.198** | 8.9 |
| 16384 | 128 | 6.934 | 0.140 → 0.154 | 45.0 | 0.131 | 53.0 | 0.342 → **0.291** | 23.8 |

### End-to-end (ms)

| n_var | L | CPU: eager + `.to` | GPU before → after | x before → after | getitem eager / deferred (after) | finish `.to` / `to_device` (after) |
|---:|---:|---:|---:|---:|---|---|
| 388 | 16 | 0.233 | 0.472 → **0.331** | 0.51 → **0.70** | 0.088 / 0.101 | 0.121 / 0.141 |
| 4173 | 16 | 0.515 | 0.621 → **0.465** | 0.86 → **1.11** | 0.307 / 0.181 | 0.146 / 0.147 |
| 14835 | 16 | 1.216 | 1.014 → **0.776** | 1.21 → **1.57** | 0.920 / 0.432 | 0.209 / 0.192 |
| 388 | 128 | 0.289 | 0.468 → **0.327** | 0.63 → **0.88** | 0.124 / 0.100 | 0.131 / 0.137 |
| 4173 | 128 | 1.102 | 0.627 → **0.457** | 1.75 → **2.41** | 0.743 / 0.179 | 0.278 / 0.148 |
| 14835 | 128 | 3.614 | 1.028 → **0.845** | 2.95 → **4.28** | 2.514 / 0.430 | 0.579 / 0.273 |

`to_device` alone went from 0.24-0.34 ms to 0.14-0.27 ms; the deferred
`ds[...]` from 0.11-0.55 ms to 0.10-0.43 ms.

### Reference

| reference | contigs | bases | `GpuReference.nbytes` | non-ACGT runs | pack (CPU) | `from_reference(cache=False)` |
|---|---:|---:|---:|---:|---:|---:|
| hg38 chr21+chr22 (fixture) | 2 | 97.5 M | 24.4 MB | 100 | 0.9-2.3 s | 0.9 s |
| GRCh38.d1.vd1 (full, with decoys/HLA/viral) | 2779 | 3.108 G | **0.777 GB** | 1019 | 27.2 s | 26.7 s |
| GRCh38 primary (chr1-22, X, Y, M) | 25 | 3.088 G | **0.772 GB** | 923 | 26.4 s | 26.1 s |

The full hg38 was measured directly from a FASTA on `/workspace` (read only),
so no scaling from chr21/22 was needed.

## Against the spec targets

- **Build >= 10x: partly met.** With the payload on the device, the build is
  15x at 4096 variants / L=128 and 25-45x at 16,384 variants. It misses at
  4096 / L=16 (7.6x) and at 350 variants (0.6x and 1.5x). At 350 variants the
  CPU build takes only 24-58 us, less than one Python-side Triton launch plus
  the output allocation (kernel 0.039 ms vs graph 0.009 ms), so 10x is out of
  reach for any launch-per-call design. Device execution alone (CUDA graph) is
  2.7-6.3x at 350 variants and 21-53x at 4096 and above. The public
  `build_windows` from a host payload now has a ~0.14 ms floor (was ~0.24 ms).
- **Net end-to-end gain at every size: missed at ~390 variants only.** The GPU
  path now wins at ~4.2k variants (1.11x at L=16, 2.41x at L=128) and on the
  whole dataset (1.57x / 4.28x). At ~390 variants it is still slower: 0.70x at
  L=16 and 0.88x at L=128 (was 0.51x / 0.63x). There the whole batch is
  ~0.33 ms of host-side Python, split evenly between the deferred `ds[...]`
  (~0.10 ms) and `to_device` (~0.14 ms), plus ~0.07-0.09 ms that only shows up
  when the two run back to back (CPU cache / interpreter warmth: each part is
  ~35 us slower when interleaved with the other than when looped alone).
- **Reference <= 0.8 GB for hg38: met.** 0.777 GB for the full GRCh38.d1.vd1
  (3.11 Gb, 2779 contigs), 0.772 GB for the primary assembly. Packing hg38 on
  the CPU takes ~27 s; with the default `cache=True` it is written once as
  `twobit-v1.npz` in the `.gvlfa` directory and reused.

## Single-process caveat

This benchmark is single-process: both paths run `ds[...]` and the device step
in one process, back to back. With DataLoader workers (`num_workers > 0`) the
two parts land on different processes. `ds[...]` runs in the workers, so the
deferred path also cuts worker CPU time: 0.54 ms per deferred `ds[...]` versus
2.37 ms eager at 14,835 variants / L=128 (the `getitem` column above). The
device step (`to_device`) is serial main-process cost on every batch, so its
fixed ~0.14-0.27 ms floor (was ~0.25-0.35 ms) is paid once per batch on the
training-loop thread.

## Where the GPU time goes, and what was tuned

Profiled at ~390 variants, L=16 (`time.perf_counter` around each phase of
`build_windows`, and cProfile over 2000 calls). Before tuning, `to_device` was
~0.34 ms wall + sync: ~0.155 ms in two Triton launches plus ~19 per-array
device views passed to them, ~0.03 ms H2D, ~0.03 ms field views, ~0.013 ms
staging. Changes, in order of payoff:

1. **One fused launch.** `window_tokens_kernel` writes every output (ref/alt
   window, flank tokens, REF/ALT alleles) over a `(n_variants, n_outputs)` grid.
   Inputs are found through an int64 header + per-output meta table at the start
   of the staging buffer, so the launch passes three dtype views of one buffer
   instead of a dozen sliced tensors. Indices live in device memory, not scalar
   arguments, so varying batch layouts never make Triton respecialize.
2. **One output allocation**, sliced per output, and per-dtype base views reused
   for every field tensor.
3. **Cheaper staging:** one `np.concatenate(..., out=pinned)`; host arrays that
   are the same object (row offsets shared by every field, start/ilen fields
   reused as kernel inputs) are staged once.
4. **Cheaper deferred `ds[...]`:** reuse the per-variant contigs and gathered
   start/ilen arrays already computed, and skip dummy-only work in
   `WindowPayload.from_arrays` when no dummy is inserted.

Tried or considered and not kept:

- **Manual pinned ring buffer guarded by CUDA events:** measured 21 us per call
  vs 15 us for a fresh pinned block from torch's caching host allocator, which
  already reuses a block only after the copies recorded on it complete. So the
  allocator gives reuse with the same safety for less.
- **CUDA graphs:** grid size and output sizes change with every batch, so a
  graph would need bucketing plus copying into static buffers; the kernel is
  already 9-131 us of device time and the remaining cost is host-side Python
  outside the launch, which a graph would not remove.
- **Prefetch/overlap in `DeviceDataLoader`:** the remaining cost is
  main-thread CPU work, not device waits (`build_windows` never syncs), so
  overlapping would need a second Python thread contending for the GIL.

The spec also names a calla-methyl shape (~180 pairs x 4 kb). It is not
measured here: the 1kg fixture has 10 kb regions with ~30 variants per
instance, so the n_var grid above (350 / 4096 / 16384) covers the variant counts.
