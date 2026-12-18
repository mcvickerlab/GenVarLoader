# GPU Haplotypes (L2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build personalized DNA for SVAR3-backed datasets on the GPU, byte-identical to L1's CPU `ds[...]`. Deliver it through `ds[...]` with a device, through a picklable `HapPayload`, and through `to_dataloader(device=)`.

**Architecture:** DataLoader workers (no CUDA) query the SVAR3 store, as L1 does. A Rust planner then turns each output row into a CSR list of copy segments (REF / ALT / PAD). The planner shares `reconstruct_haplotype_core`'s rules through a sink trait, so it cannot drift from the CPU path. The main process stages the payload with one H2D copy, and one Triton gather kernel fills every output byte. REF bytes come from #436's 2-bit `GpuReference`. ALT bytes come from a small per-batch allele pool in the payload.

**Tech Stack:** Rust (pyo3, genoray_core @ d6b4fc6), Python, torch ≥2 + triton ≥3 (the `gpu` extra), numpy.

**Spec:** `docs/superpowers/specs/2026-12-06-svar3-gpu-haplotypes-design.md` (section L2). L1 = PR #439 (this branch's base), #436 = GPU reference + variant windows.

## Deviations from the spec (controller calls, flagged for user review)

1. **The payload carries ALT bytes. No device site table, no device key decode.** The planner writes each kept call's ALT allele into a per-batch `alt_pool`, and an ALT segment points into it.
   - Why:
     - `build_haplotypes(payload, gpu_ref)` stays self-contained, because the main process needs no store handle.
     - It removes the device port of the svar2 key decode. That decode's 2-bit order is A,C,T,G and `GpuReference`'s is A,C,G,T, which invites a silent bug.
     - It removes the append-renumbering cache on site ids.
   - Cost: about 1 byte per kept call per batch. At Borzoi scale (16 samples × 2 haps × ~2k calls) that is ~64 KB, against a 16.8 MB output.
   - The worker reuses L1's tested query path (`query_batch_overlap` plus `walk_keep_len`), not `query_batch_ids`.
2. **Staging reuses #436's `_Stager` (`_gpu/_build.py`).** The faster stager from #437 (`d4d6e54a`) is not on this branch. Rebasing #439 onto #437 would need a force-push, so L2 picks up #437's stager when the stacks merge.
3. **The token LUT stays internal.** If the dataset has a token LUT configured (`Haps.token_lut`, set by `with_tokens`), the kernel writes tokens through it. `build_token_lut` is not exported.

## Global Constraints

- **Parity:** device output is byte-identical to L1 `ds[...]` for the same dataset, index, settings and seed. That covers ragged, `"variable"` and fixed `output_length`; jitter; `rc_neg`; deterministic and random shifts (same single RNG draw); and spliced datasets.
- **Imports:** `import genvarloader` never imports torch or triton. New GPU symbols are lazy exports (`_LAZY_GPU`, `python/genvarloader/__init__.py:46`) and call `_require_gpu_extra()` (`_gpu/_deps.py`).
- **Workers:** no CUDA initialization in DataLoader workers. A device setting inside a worker raises `RuntimeError`, as for `flank_device` (`_impl.py:2130`).
- **`HapPayload`:** numpy-only, picklable, carries no torch objects. Nothing derived from the store layout is persisted to the dataset dir.
- **Scope:** `hap_build` / `hap_device` apply to `with_seqs("haplotypes")` on SVAR3 datasets only. On other backends they raise `NotImplementedError` naming SVAR3. Buffered and double-buffered loader modes with `device=` raise `NotImplementedError`, as in #436.
- **Rust:** after any `src/` change, run `pixi run -e dev maturin develop --release` before pytest. The CPU path's speed must not regress: the sink trait must monomorphize, with no `dyn` in the hot loop.
- **Style and docs:**
  - Google docstrings; `pixi run -e dev ruff check python/ tests/`, `pixi run -e dev typecheck` and `cargo test` clean.
  - Public API changes update `docs/source/api.md` (in sync with `__all__`), `skills/genvarloader/SKILL.md` and the GPU docs section (`grep -rn GpuReference docs/source`).
  - Run the full tree `pixi run -e dev pytest tests -q` before the last commit of each task.
- **GPU runs only under a held lock:** `for n in 0 1 2 3 4 5 6 7; do flock -n /root/.locks/gpu$n true && break; done; flock /root/.locks/gpu$n env CUDA_VISIBLE_DEVICES=$n GVL_TEST_CUDA=1 pixi run -e dev pytest tests/gpu -q`
- **Commits:** conventional; trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Regions starting before 0 or ending past the contig end:** leading pad, then right pad, the same bytes as CPU. Pinned by the Task 1 fuzz and the Task 3 `test_device_parity_edges`.
2. **A deletion spanning the region start, overlapping calls (first ALT wins), and a random shift that ends inside an allele:** same bytes as CPU. Pinned by the Task 1 fuzz with forced cases.
3. **Empty work:**
   - an empty batch;
   - cells with no calls;
   - a contig present in the dataset but absent from the store (`contig=None`, so all reference);
   - zero-length rows.

   The result is an empty or all-reference output, with no kernel launch error. Pinned in Tasks 2 and 3.
4. **A batch whose rows span several contigs, in unsorted order:** each row is placed at its original position. Pinned in Task 3.
5. **A `GpuReference` built from a different reference than the dataset's:** raises `ValueError` (`contig_lengths` mismatch), never wrong bytes. Pinned in Task 2.

---

### Task 1: Segment planner (Rust), sharing `reconstruct_haplotype_core` through a sink

**Files:**
- Modify: `src/reconstruct/mod.rs` (`reconstruct_haplotype_core`, line 39)
- Modify: `src/svar3/reconstruct.rs` (reuse `query_cells`, `walk_keep_len` and the provide closure)
- Modify: `src/ffi/mod.rs`, `src/lib.rs` (register the new FFI)
- Create: `src/svar3/plan.rs`
- Create: `python/genvarloader/_gpu/_hap_exec.py` (CPU executor, numpy only, no torch import)
- Test: Rust unit tests in `src/svar3/plan.rs`; `tests/dataset/test_svar3_plan.py`

**Interfaces:**
- Produces (Rust): a `HapSink` trait with `pad(n)`, `ref_copy(ref_pos: i64, n)` and `allele(call: usize, byte_off: usize, n)`. `reconstruct_haplotype_core` becomes generic over it.
  - The existing byte-writing behavior moves into `ByteSink`, which also keeps the annotation outputs. All current callers (SVAR1, SVAR2, SVAR3, VCF/PGEN paths) use `ByteSink` unchanged.
  - `SegmentSink` appends segments.
- Produces (FFI):

  ```
  plan_svar3_haplotype_segments(store, contig: Optional[str], regions i32[n,3], windows i32[n,3], haps u32[n,P], shifts i32[n,P], ref_ u8, ref_offsets i64, ref_global_offset: i64, pad_char: u8, output_length: i64, parallel: bool)
    -> dict[str, np.ndarray] {
         "seg_out": i64[m],   # byte offset within the row
         "seg_len": i32[m],
         "seg_kind": u8[m],   # 0 = REF, 1 = ALT, 2 = PAD
         "seg_src": i64[m],   # REF: ref_global_offset + contig-local pos; ALT: offset into alt_pool; PAD: 0
         "row_seg_offsets": i64[n*P+1],
         "row_len": i64[n*P],
         "alt_pool": u8[k],
       }
  ```

  The arguments mean the same as in `reconstruct_haplotypes_from_svar3` (`src/ffi/mod.rs:3078`).
  - Pure DELs: the allele is the anchor `ref[pos]`, as in L1's provide closure. It is emitted as an ALT segment over the 1 pooled anchor byte (or `pad_char` past the contig end).
  - Segments of one row are in output order and tile `[0, row_len)` exactly.
- Produces (Python): `execute_segments_cpu(plan: dict, ref_packed_bytes: NDArray[np.uint8], ref_global_offsets: NDArray[np.int64], pad_char: int) -> tuple[NDArray[np.uint8], NDArray[np.int64]]`. It returns flat bytes and row offsets. `ref_packed_bytes` is the concatenated plain (not 2-bit) reference, so `seg_src` indexes it directly.

- [ ] **Step 1: Write failing tests.**
  - Rust `#[test] fn segment_sink_matches_byte_sink_fuzz()`: 2,000 seeded random cases. Each case has a random contig ref (len 1–300, alphabet `ACGTN`), 0–12 sorted random calls (SNPs, inline insertions up to 20 bp, deletions up to 15 bp, some overlapping, one forced deletion spanning the region start every 10th case), region start in `[-20, len+20)`, length 0–150, and shift in `[0, 30]`. Assert that executing `SegmentSink`'s segments on the ref equals `ByteSink`'s bytes.
  - Python `test_plan_matches_svar3_cpu` (in `tests/dataset/test_svar3_plan.py`, using the `svar3` fixtures from `tests/dataset/test_svar3_dataset.py`): for every region × sample, `output_length` in {-1, fixed 50}, and random shifts with seed 0, assert `execute_segments_cpu(plan)` equals `reconstruct_haplotypes_from_svar3(...)` byte-for-byte. Add a case with `contig=None`.
- [ ] **Step 2:** Run `cargo test segment_sink` and `pixi run -e dev pytest tests/dataset/test_svar3_plan.py -q`. Expected: FAIL (compile error / ImportError).
- [ ] **Step 3:** Implement the trait refactor, `SegmentSink`, `plan.rs` and the FFI, plus `execute_segments_cpu`. Each row is planned independently with the same `query_cells` + `walk_keep_len` as L1, so parallelize per row like L1.
- [ ] **Step 4:** Rebuild. Run both tests, then the full tree and `cargo test`. Expected: all PASS, and the existing counts are unchanged (the refactor is behavior-neutral).
- [ ] **Step 5:** Run a quick CPU timing check: the existing `reconstruct_haplotypes_from_svar3` on the test fixture, before and after the refactor, 20 repeats, median. Report it, and expect it within noise (±5%).
- [ ] **Step 6:** Commit: `feat(svar3): plan haplotypes as copy segments sharing the CPU core`.

### Task 2: `HapPayload`, gather kernel, `build_haplotypes`

**Files:**
- Create: `python/genvarloader/_gpu/_hap_payload.py`, `python/genvarloader/_gpu/_hap_build.py`
- Modify: `python/genvarloader/_gpu/_kernels.py` (add `hap_gather_kernel`), `python/genvarloader/_gpu/__init__.py`, `python/genvarloader/__init__.py` (`_LAZY_GPU`, `__all__`)
- Test: `tests/gpu/test_hap_build.py`

**Interfaces:**
- Consumes: Task 1's plan dict and `execute_segments_cpu`; `GpuReference.kernel_args()` (`_gpu/_reference.py:150`) and `_decode` (`_gpu/_kernels.py:22`); `_Stager` (`_gpu/_build.py`).
- Produces: a `@dataclass(frozen=True) class HapPayload`, numpy-only. Fields:
  - the plan arrays: `seg_out`, `seg_len`, `seg_kind`, `seg_src`, `row_seg_offsets`, `alt_pool`;
  - `row_offsets: i64[rows+1]`, the output byte offsets;
  - `rc: bool[rows]`;
  - `shape: tuple[int, ...]`, the outer shape, e.g. `(b, P)` or `(n_transcripts, P)`;
  - `group_offsets: i64 | None`, the spliced regroup offsets, in L1's `SplicePlan` sense;
  - `fixed_length: int | None`;
  - `pad_char: int`;
  - `token_lut: u8 | i32[256] | None`;
  - `contig_lengths: i64[n_contigs]`.

  Its methods:
  - `from_plan(...)` (classmethod);
  - `to_device(self, gpu_ref) -> DeviceHaps`, which calls `_require_gpu_extra()` and imports `_hap_build` lazily;
  - `shape`-manipulating methods mirroring `WindowPayload` (`reshape`, `squeeze`, `reverse_masked`), whatever `_query._reshape_outer` and the unspliced RC step need. `reverse_masked` flips `rc` and does not move bytes.
- Produces: a `@dataclass(frozen=True) class DeviceHaps` with these fields:
  - `data: torch.Tensor` (uint8, or the token dtype); flat when ragged, `(*shape, L)` when `fixed_length` is set;
  - `offsets: torch.Tensor | None` (int64 `rows+1`, row-major over `shape`; for spliced data the per-transcript offsets after regrouping; `None` when fixed);
  - `shape: tuple[int, ...]`.

  For spliced data, `(data, offsets)` feeds `translate_on_device(seqs, offsets)` (L3) directly.
- Produces: `build_haplotypes(payload: HapPayload, gpu_ref: GpuReference) -> DeviceHaps`, exported lazily as `gvl.build_haplotypes`. `HapPayload` is exported lazily as `gvl.HapPayload`, and `DeviceHaps` as `gvl.DeviceHaps`. It raises `ValueError` if `gpu_ref.contig_lengths` differs from `payload.contig_lengths`, matching `build_windows` (`_gpu/_build.py:238`).
- Kernel: `hap_gather_kernel`, one program per `BLOCK`-byte tile of the flat output. Each program does the following:
  - binary-searches `row_offsets` for its row and `seg_out` within that row's CSR for its first segment;
  - writes REF via `_decode` on `seg_src + (i - seg_start)`, ALT from `alt_pool`, PAD as `pad_char`;
  - for rows with `rc`, writes the complement (`ACGTacgt ↔ TGCAtgca`, everything else unchanged, the same table as CPU `_COMP`) at the mirrored index;
  - applies `token_lut` last.

  `BLOCK` and the grid are the implementer's choice. Exactly one H2D copy (via `_Stager`) per `to_device`.

- [ ] **Step 1: Failing tests** in `tests/gpu/test_hap_build.py` (`device` fixture):
  - `test_gather_matches_cpu_executor_random`: 300 random plans, built by a test helper that emits valid segment CSRs over a random small `GpuReference` from the `ref` fixture. Include PAD, REF and ALT segments, rows of length 0, a row longer than 10× any plausible `BLOCK` (20,000 bytes), and random `rc`. Assert that the device bytes equal `execute_segments_cpu`, followed by host-side RC for `rc` rows.
  - `test_fixed_length_shape`: with `fixed_length=50` and shape `(3, 2)`, assert `data.shape == (3, 2, 50)` and `offsets is None`.
  - `test_empty_payload`: with 0 rows, assert `data.numel() == 0` and `offsets.tolist() == [0]`.
  - `test_token_lut_applied`: equals `token_lut[cpu_bytes]`.
  - `test_wrong_reference_raises`: a `gpu_ref` with different `contig_lengths` raises `ValueError`.
  - `test_payload_pickles`: a `pickle` round trip gives equal arrays.
  - `test_import_does_not_load_torch`: extend `tests/unit/test_import_hygiene.py` with `HapPayload`/`build_haplotypes` in the lazy set.
- [ ] **Step 2:** Run `pixi run -e dev pytest tests/gpu/test_hap_build.py -q`. Expected: FAIL (ImportError).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests under the interpreter, then on a real GPU (locked command). Expected: PASS in both. Run the `api.md` check and the import-hygiene tests.
- [ ] **Step 5:** Commit: `feat(gpu): gather haplotypes on device from a segment payload`.

### Task 3: Wire `with_settings(hap_build=, hap_device=)` and the DataLoader

**Files:**
- Modify: `python/genvarloader/_dataset/_impl.py` (`with_settings` near `:248` and `:488`; `_deferred_haps`/`_window_device`/`_as_deferred`/`_payloads_to_device`/`to_dataloader` near `:1889`–`:2209`)
- Modify: `python/genvarloader/_dataset/_haps.py` (settings fields next to `flank_*`, `:310`)
- Modify: `python/genvarloader/_dataset/_svar3_haps.py` (the deferred path in `__call__` and `_reconstruct_spliced`)
- Modify: `python/genvarloader/_dataset/_query.py` (`_reshape_outer` isinstance tuple; the unspliced RC step)
- Modify: `python/genvarloader/_gpu/_loader.py` (`DeviceDataLoader._to_device`/`_convert` recognize `HapPayload`)
- Modify: the docs (`docs/source/api.md`, the GPU docs section, `skills/genvarloader/SKILL.md`) and the `with_settings` / `to_dataloader` docstrings
- Test: `tests/gpu/test_hap_device_delivery.py`

**Interfaces:**
- Consumes: Task 1's FFI, and Task 2's `HapPayload`, `DeviceHaps` and `build_haplotypes`.
- Produces:
  - `Dataset.with_settings(hap_build: Literal["eager", "deferred"] | None = None, hap_device: str | None = None)`.
  - `"deferred"`: `ds[...]` returns a `HapPayload`.
  - `hap_device="cuda:N"`: `ds[...]` returns `DeviceHaps`.
  - `to_dataloader(device=)` on a haplotype-output SVAR3 dataset yields `DeviceHaps`, built in workers and converted in the main process.
  - A dataset that also returns tracks, or any non-haplotype seqs kind with `hap_*` set, raises `NotImplementedError`.
  - `hap_*` together with `flank_*` raises `ValueError`. `_as_deferred()` picks `hap_build` or `flank_build` from the active output kind.

- [ ] **Step 1: Failing tests** in `tests/gpu/test_hap_device_delivery.py` (reuse the SVAR3 dataset fixtures; build a tiny spliced dataset like `tests/dataset/test_svar3_dataset.py`'s splice BED):
  - `test_device_parity_matrix`, parametrized over:
    - `output_length` in {`"ragged"`, `"variable"`, 64};
    - `max_jitter` in {0, 3};
    - `rc_neg` in {True, False};
    - `deterministic` in {True, False} (seed 0).

    For every index slice used in the L1 parity tests, assert that `ds.with_settings(hap_device=device)[r, s]` copied to host equals the CPU `ds[r, s]` bytes, with the same shape after `to_padded`/reshape for the non-ragged modes.
  - `test_device_parity_spliced`: spliced, `rc_neg` both ways; per transcript, assert the device bytes equal CPU.
  - `test_device_parity_edges`: regions at contig start and end with jitter, an unsorted mixed-contig index, a contig absent from the store, and an empty index. Assert equality.
  - `test_deferred_payload_roundtrip`: `ds.with_settings(hap_build="deferred")[r, s]` is a `HapPayload`; `pickle` it, then `build_haplotypes(p, get_gpu_reference(ref, device))` equals the device path.
  - `test_dataloader_device`: `to_dataloader(batch_size=4, num_workers=2, device=device)` batches equal CPU batches. Skip `num_workers>0` under `TRITON_INTERPRET` if #436's delivery tests do.
  - `test_hap_settings_errors`:
    - SVAR1 dataset + `hap_build` → `NotImplementedError` naming SVAR3;
    - `hap_device` + `flank_device` → `ValueError`;
    - tracks + `hap_device` → `NotImplementedError`;
    - `mode="buffered"` + `device=` → `NotImplementedError`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
  - The worker side calls Task 1's planner once per contig group and assembles one `HapPayload`. Row order is the CPU row order: scatter the group's rows the way `get_haps_and_shifts` does. Shifts come from the same single RNG draw as CPU.
  - Unspliced RC sets `rc` flags instead of reversing bytes.
  - Spliced: plan per contig group in permuted order, with the per-element `to_rc` as `rc`, and keep `group_offsets` so `DeviceHaps.offsets` are per transcript.
  - `"variable"` mode: produce what the CPU path produces for `"variable"` (check `_query.getitem`'s `pad` path), using a fixed-length device output padded with `pad_char`.
  - Update the docs: the GPU docs section ("GPU haplotypes", with a minimal example for each delivery path and when it pays off, which is filled in after Task 4), `api.md` entries for `HapPayload`, `DeviceHaps` and `build_haplotypes`, and SKILL.md.
- [ ] **Step 4:** Run the interpreter, the real GPU (locked), the full tree, the `api.md` check, the docstring check, ruff and typecheck. Expected: all PASS.
- [ ] **Step 5:** Commit: `feat(gpu): deliver SVAR3 haplotypes on device via ds[...], payloads and DataLoader`.

### Task 4: Benchmark at Borzoi scale

**Files:**
- Create: `experiments/bench_gpu_haplotypes/{bench.py,run.sh,README.md}` and the result files `results.csv`, `system_info.json`, `gpu_load.txt`, mirroring `experiments/bench_gpu_windows/` (reuse `experiments/_sysinfo.py`)
- Modify: the GPU docs section (the "when it pays off" paragraph)

**Interfaces:**
- Consumes: Task 3's public API.

- [ ] **Step 1:** Write `bench.py`. Build an SVAR3 dataset at 524,288 bp windows from the 1kGP fixture (`pixi run -e dev gen-1kg` if missing, as `bench_gpu_windows/run.sh` does), sized so each config has ≥50 batches. Measure end-to-end batches/s for {2, 8, 16} samples × 2 haps:
  - **CPU:** `to_dataloader(num_workers=W)`, with W = 4 and 8, and tensors moved to the GPU with `.to("cuda")`.
  - **GPU:** `to_dataloader(num_workers=W, device="cuda")`.

  Run one warm-up epoch, then 3 timed repeats; report the median. Write `results.csv` with columns `config,samples,W,L,cpu_bps,gpu_bps,speedup`.
- [ ] **Step 2:** Run `run.sh` under the GPU lock (it must require `CUDA_VISIBLE_DEVICES` and hold `flock`, like `bench_gpu_windows/run.sh`).
- [ ] **Step 3:** Write `README.md` with the table, the hardware, and an honest reading against the spec's ≥3× target (it is not a merge gate). Update the docs' "when it pays off" paragraph with the measured numbers.
- [ ] **Step 4:** Commit: `perf(gpu): benchmark GPU haplotypes at Borzoi scale`.
