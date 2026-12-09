# GPU reference + GPU variant windows — design

Status: draft for review, 2026-12-06. This is item 1 of the read-path acceleration work that follows PR #433. The ranked list is in that PR's thread; SVAR3 context is in d-laub/genoray#230.

## Intent

Real gvl workloads mostly train on **variant tokens**: `with_seqs("variant-windows", VarWindowOpt(...))`, plus the ride-along `flank_tokens` on `with_seqs("variants")`. Today these are built on the CPU, in `_dataset/_flat_flanks.py` and `src/variants/windows.rs`:
- a reference read `[start-L, end+L)` per variant;
- flank slicing;
- alt-window assembly `flank5 · ALT · flank3`;
- a 256-entry byte→token LUT.

In the round-3 profile, tokenize + slice_flanks + assemble_alt_window were about 61% of variant-windows time. Downstream code then moves the tokens to the GPU anyway.

This project keeps the whole reference genome on the GPU, packed at 2 bits per base, and builds those token buffers there with Triton kernels. A data-loader worker sends only a compact per-variant payload: positions, lengths, ALT bytes and offsets. The token windows are produced on the GPU in the training process.

It is also the foundation for later work, which this project does not include:
- (a) feeding the same kernels SVAR3 site ids instead of ALT bytes, once the genoray follow-up to #230 lands;
- (b) GPU haplotype reconstruction for seq2fun inference (Borzoi, ESM) over All of Us (1M WGS);
- (c) a GPU `RefDataset`.

The reference layout must already serve all three.

## Goals

1. **`GpuReference`**: an in-GPU copy of a `gvl.Reference`.
   - Bases packed 2 bits each (A=0, C=1, G=2, T=3, little-endian within a byte), so hg38 is about 775 MB.
   - Per-contig offsets, so any position in any contig can be read directly.
   - A sorted exception table of runs of non-ACGT bytes: `(global_start, length, byte)`. This covers N runs and any IUPAC codes, so decoding gives back exactly the bytes in `Reference.reference`.
   - Out-of-contig positions decode to `Reference.pad_char` (`N`), matching `padded_slice`.
   - Built from an existing `Reference`, either in memory or memmap. The packing runs once on the host, and the result can be cached next to the `.gvlfa/` cache.
2. **Triton kernels** that are byte-identical to the CPU path for `flank_source="reference"`:
   - `ref_window`: the tokenized read `[start-L, end+L)`, where `end = start - min(ilen,0) + 1`.
   - `alt_window`: tokenized `f5 · ALT · f3`, including the anchor re-insertion for empty-ALT pure deletions that `_anchor_empty_del_alts` does.
   - Bare `ref` / `alt` alleles (`"allele"` mode): a LUT gather over the given bytes. For `ref="allele"`, the payload carries the **stored REF allele bytes** that the CPU path gathers through `_gather_alleles`. They are not read from the reference, because stored REF can differ from the FASTA and parity is binding. (Settled after the builder check.)
   - Ride-along `flank_tokens`: `[f5 | f3]`, `2L` tokens per variant.
   - Output dtypes are the same as on the CPU: tokens are `uint8` if the max token ≤ 255, else `int32`; offsets are `int64`.
   - The output structure is the same as today: the same `_FlatVariantWindows` / `_FlatWindow` offsets layout, with buffers as CUDA `torch.Tensor`s.
   - `dummy_variant` rows (a run of `unknown_token`) behave as on the CPU.
3. **Placement:** the GPU step runs in the training process, never inside DataLoader workers, because CUDA is not fork-safe and calla-methyl runs 6 workers.
   - Workers produce a compact payload per batch (the `WindowPayload` of goal 4): `v_contigs:i32`, `starts:i32`, `ilens:i32`, `alt_bytes:u8` + `alt_offsets:i64`, `row_offsets:i64`, the scalar fields, and REF bytes only when requested.
   - The main process copies the payload to the GPU from pinned memory with `non_blocking=True`, then launches the kernels.
4. **Public API: a public payload, built in two steps (user decision, option A).**
   - **Step 1, CPU and any process.** `VarWindowOpt(..., build="deferred")` makes `ds[...]` return a `gvl.WindowPayload`:
     - a picklable, CPU-only batch object holding the compact payload from goal 3, together with the `VarWindowOpt`/LUT it was built for;
     - it works unchanged inside DataLoader workers, custom DataLoaders (calla's `PackingSampler`), user `transform`s and `collate_fn`s, because it never touches CUDA;
     - the same applies to ride-along `flank_tokens` via `with_settings(..., flank_build="deferred")`.
   - **Step 2, training process.** `payload.to_device(gpu_ref)`, or the equivalent `gvl.build_windows(payload, gpu_ref)`:
     - copies the payload to the GPU from pinned memory with `non_blocking=True`;
     - runs the kernels;
     - returns the device-backed `_FlatVariantWindows` / `_FlatVariants`.
   - **`gvl.GpuReference.from_reference(ref, device)`** builds the GPU reference once per process per device. Users hold it, and a dataset can cache one.
   - **Convenience paths.**
     - `VarWindowOpt(device=...)` on a direct `ds[...]` call (`num_workers=0`) does both steps and returns device windows. It must never be used inside a worker; that is documented, and it raises if CUDA would be initialized in a forked worker.
     - `Dataset.to_dataloader(..., device=...)` in the default `mode=None` sets `build="deferred"` for workers and runs step 2 in the main-process iterator. Any user `transform` sees the `WindowPayload`.
   - `to_dataloader(mode="buffered" | "double_buffered")` combined with deferred or device windows raises `NotImplementedError` in v1. Shared-memory support is a follow-up.
   - `WindowPayload` and `GpuReference` are new public symbols (`__all__`, `api.md`, skill).
   - The payload's field layout is documented as stable within a minor version. It is also the seam where SVAR3 site ids will later replace ALT bytes.
   - **Device output (my call, settled after the builder check):**
     - `device` requires `output_format="flat"` and raises otherwise. seqpro's `RaggedVariants` is numpy-only.
     - Every buffer of the returned `_FlatVariantWindows` / `_FlatVariants` moves to the device: tokens, both offset arrays, and the scalar `fields` (`start`, `ilen`, `dosage`, `info`).
     - The guaranteed device surface is attribute access to those tensors. The numpy-based helpers (`to_ragged`, `reshape`, `squeeze`, slicing, `fill_empty_groups`) raise a clear error on device-backed objects in v1 rather than silently copying to the host.
     - Tracks are not combined with device windows in v1 (raise).
5. **Packaging:**
   - torch and triton become an optional extra, `genvarloader[gpu]`.
   - A pixi feature/env adds them for development.
   - Importing gvl without them still works. Setting `device` without them raises a clear `ImportError`.

## Non-goals

- `flank_source="haplotype"` on the GPU. With `device` set it raises `NotImplementedError` naming the CPU path. It can be added later, using the same per-row haplotype walk the future haplotype kernel will need.
- SVAR3 site-id input. The input contract is designed so it can be swapped in later.
- GPU haplotype reconstruction, GPU `RefDataset`, splicing, reverse-complement (variant windows don't support RC today anyway), and jitter.
- Multi-GPU sharding of the reference. Each process holds its own copy on its own device.
- Any change to the CPU path's output or performance.

## Anti-goals (failure even if it "works")

- GPU tokens or offsets differ from the CPU path in any byte, for any input the CPU path accepts. That includes contig edges, out-of-bounds padding, N runs, IUPAC bytes, empty-ALT deletions, long ALTs, zero-variant rows and `dummy_variant`.
- torch or triton become required dependencies, or importing gvl initializes CUDA.
- CUDA gets initialized in a DataLoader worker.
- Tests need a GPU. Kernels must run under `TRITON_INTERPRET=1` on CPU in CI.
- Sampling is coupled to batch layout. Fully random (region, sample) sampling is a hard requirement for users.

## Constraints

- Triton (decided). Helion was considered and rejected: these kernels are memory-bound gathers, and its per-shape autotuning suits variable batch shapes poorly. Use `@triton.autotune` with a short config list keyed on bucketed sizes.
- torch >= 2 (already in the pixi `pytorch-gpu` feature, cu126 index). Triton comes in with that torch.
- GPU benchmarking on the pod must hold `flock /root/.locks/gpuN` with `CUDA_VISIBLE_DEVICES=N` on the launch line.
- Public API changes must update `skills/genvarloader/SKILL.md`, `docs/source/api.md` (in sync with `__all__`) and the relevant docs pages (`dataset.md`, `faq.md`), per CLAUDE.md.
- The existing CPU implementation is the oracle. Parity tests compare GPU and CPU outputs on the existing variant-windows test datasets, plus synthetic edge cases.

## Approaches considered

1. **Triton kernels (chosen).** Fused, fastest and CUDA-only. Testable on CPU through Triton's interpreter.
2. **Plain torch ops.** Vectorized index math and gathers, with no custom kernel. Simpler and runs on CPU, but materializes intermediate index tensors. It was my initial pick; the user chose Triton.
3. **CUDA inside the Rust extension (cudarc).** Rejected: it ties wheels to CUDA versions and makes builds and CI much heavier.
4. **Helion.** Rejected; see Constraints.

## Success criteria

- Parity: byte-identical to the CPU path across the parity suite, run under `TRITON_INTERPRET=1` in CI and on a real GPU locally.
- Speed, measured on a pod GPU with locks held, benchmark committed under `experiments/`:
  - window build time (payload already on the GPU) vs CPU `compute_windows` / Rust `assemble_windows_mode`, at flank 16 and 128, on realistic batch sizes (calla-asca ~350 items, calla-methyl ~180 pairs × 4 kb, aster 4096 variants);
  - end-to-end time from worker payload to device tokens, vs the CPU path followed by `.to(device)`.
  - Target: at least 10× on window build, and a net end-to-end gain at every measured size. If the end-to-end gain is under 2×, report it honestly rather than tune past the plan.
- GPU memory: reference ≤ 0.8 GB for hg38; per-batch scratch proportional to output size.

## Left to the builder

- Kernel tiling, grid layout, autotune configs, and whether to fuse ref_window and alt_window into one launch.
- How N/IUPAC exceptions are applied inside a window: binary search over run starts, then patch, is the expected approach.
- Exact module layout: a new `python/genvarloader/_gpu/` package is suggested.
- Where the packed reference cache is written. A sibling file in the `.gvlfa/` directory with a format version is suggested.
- Internal names, and whether the payload is a dataclass or a dict.

## Deviations as built

Recorded after the final whole-branch review; the shipped code differs from the text above in these deliberate ways.

- **`reshape` / `squeeze` work on device-backed objects.** Goal 3 lists them among the numpy helpers that raise on device-backed objects. As built they only rewrite `.shape` metadata and pass the buffers through untouched, so they are allowed on device objects (no host copy, no tensor op). `to_ragged`, `__getitem__` slicing, `fill_empty_groups` and `reverse_masked` still raise `TypeError`.
- **Fixed BLOCK, no `@triton.autotune`.** Constraints call for `@triton.autotune` with a short config list. As built, `build_windows` picks `BLOCK = next_power_of_2(longest output row)`, clamped to `[16, 512]`, per launch. Autotuning on variable batch shapes would re-benchmark on new keys during training; the kernels are memory-bound gathers where the fixed choice was sufficient for parity and the measured speedups.
- **Benchmark outcome** (`experiments/bench_gpu_windows/README.md`). Window build with the payload on device: 15x at 4096 variants / L=128 and 26-27x at 16,384 variants, but under 10x at smaller sizes. Net end-to-end gain was **missed** at small batches: 0.51x-0.63x at ~350 variants and 0.86x at ~4096 variants / L=16, because `to_device` has a fixed ~0.25-0.35 ms host cost per batch (pinned staging plus per-output launches). It wins at 4096 / L=128 (1.75x) and the whole 14.8k-variant dataset (1.21x at L=16, 2.95x at L=128). The feature therefore ships **opt-in** (default `build="eager"`, `device=None`), documented as paying off only for large batches and/or long flanks, with the host-cost reduction (reused pinned staging buffer, fused launches, CUDA graphs) left as a performance follow-up.
