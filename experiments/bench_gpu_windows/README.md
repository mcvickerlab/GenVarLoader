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

- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB), card 0, held via
  `flock /root/.locks/gpu0` with `CUDA_VISIBLE_DEVICES=0`. torch 2.13.0+cu130,
  triton 3.7.1.
- Card 0 was idle at the start (3 MiB used, 0 %). The pod is shared: card 1
  was at 98 % utilization (44.6 GB) and card 5 had 857 MiB resident, both used
  by other sessions. See `gpu_load.txt`.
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
  and launching the two Triton kernels (ref_window, alt_window). Includes the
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

### Build (ms, speedup = cpu / gpu)

| n_var | L | CPU | kernel (on device) | x | graph (device only) | x | build_windows (staged) | x |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 350 | 16 | 0.024 | 0.050 | 0.5 | 0.009 | 2.6 | 0.239 | 0.10 |
| 350 | 128 | 0.058 | 0.050 | 1.2 | 0.013 | 4.5 | 0.238 | 0.24 |
| 4096 | 16 | 0.302 | 0.051 | 5.9 | 0.017 | 17.4 | 0.253 | 1.2 |
| 4096 | 128 | 0.891 | 0.058 | 15.3 | 0.034 | 26.1 | 0.250 | 3.6 |
| 16384 | 16 | 1.663 | 0.061 | 27.4 | 0.038 | 43.9 | 0.324 | 5.1 |
| 16384 | 128 | 3.648 | 0.140 | 26.1 | 0.117 | 31.2 | 0.342 | 10.7 |

### End-to-end (ms)

| n_var | L | CPU: eager + `.to` | GPU: deferred + `to_device` | x | getitem eager / deferred | finish `.to` / `to_device` |
|---:|---:|---:|---:|---:|---|---|
| 388 | 16 | 0.241 | 0.472 | **0.51** | 0.088 / 0.115 | 0.127 / 0.247 |
| 4173 | 16 | 0.537 | 0.621 | **0.86** | 0.312 / 0.210 | 0.153 / 0.261 |
| 14835 | 16 | 1.230 | 1.014 | 1.21 | 0.925 / 0.545 | 0.218 / 0.327 |
| 388 | 128 | 0.294 | 0.468 | **0.63** | 0.126 / 0.114 | 0.136 / 0.243 |
| 4173 | 128 | 1.099 | 0.627 | 1.75 | 0.737 / 0.213 | 0.284 / 0.265 |
| 14835 | 128 | 3.028 | 1.028 | 2.95 | 2.366 / 0.538 | 0.589 / 0.344 |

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
  15x at 4096 variants / L=128 and 26-27x at 16,384 variants. It misses at
  4096 / L=16 (5.9x) and at 350 variants (0.5x and 1.2x). At 350 variants the
  CPU build takes only 24-58 us, about the cost of two Python-side Triton
  launches (~20 us each; kernel 0.050 ms vs graph 0.009 ms), so 10x is out of reach for any launch-per-call
  design. Device execution alone (CUDA graph) is 2.6-4.5x at 350 variants and
  17-44x at 4096 and above. The public `build_windows` from a host payload has
  a ~0.24 ms floor (staging + launches) and reaches 10x only at the largest
  size.
- **Net end-to-end gain at every size: missed.** The GPU path is slower at
  ~350 variants (0.51x at L=16, 0.63x at L=128) and at ~4096 variants with
  L=16 (0.86x). It wins at 4096 / L=128 (1.75x) and on the whole dataset
  (1.21x at L=16, 2.95x at L=128). End-to-end gain is under 2x at every size
  except 14,835 variants / L=128. The deferred `ds[...]` is cheaper than the
  eager one once batches are large (it skips the CPU window build), but
  `to_device` costs ~0.24-0.34 ms per call regardless of size, versus
  0.13-0.59 ms for plain `.to(device)` copies of the CPU-built tokens. At small
  batches that fixed cost dominates.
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
fixed ~0.25-0.35 ms floor is paid once per batch on the training-loop thread.

## Where the GPU time goes (not tuned here)

The kernels themselves are fast (9-117 us). The per-call floor of
`to_device` / `build_windows` is host-side work in
`python/genvarloader/_gpu/_build.py`: allocating a pinned host buffer and
copying every payload and field array into it on each call, plus one Python
Triton launch per output. Likely levers, left for follow-up rather than tuned in
this task: reuse a pinned staging buffer across calls, fuse the ref_window and
alt_window launches into one, and capture the launches in a CUDA graph. These
were out of scope per the plan.

The spec also names a calla-methyl shape (~180 pairs x 4 kb). It is not
measured here: the 1kg fixture has 10 kb regions with ~30 variants per
instance, so the n_var grid above (350 / 4096 / 16384) covers the variant counts.
