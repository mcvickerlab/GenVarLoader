# SVAR3 Variant Windows (Phase 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** SVAR3-backed datasets (`Dataset.from_svar3` and written datasets linked to a `.svar3`) produce `"variant-windows"` output (`VarWindowOpt`) and haplotype-source flanks (`flank_source="haplotype"`), matching SVAR1 byte for byte, modulo documented differences. Deferred/device window payloads also work.

**Architecture:** Phase 2's `svar3_variants_flat` already gathers SVAR3 calls into batch-ordered flat arrays (`rec`, `row_offsets`, `pos`, `ilen`, anchored `alt`, stored fields). Haplotype flanks need no reconstruct call: the shared Rust kernel `assemble_variant_buffers` (`src/variants/windows.rs`) computes them from a row's flat calls when `hap_flanks=True`.

Phase 3 therefore does three things:
- splits Phase 2's decode/gather prefix out into a reusable helper;
- adds a windows-mode kernel call (mode 1) that mirrors SVAR1's `get_variants_flat` windows branch;
- builds a `kind="windows"` `WindowPayload` for deferred/device output, mirroring SVAR1's `_windows_payload`.

No Rust changes.

**Tech Stack:** Python (numpy), existing Rust FFI (`svar3_variants`, `assemble_variant_buffers_u8/_i32`), Triton GPU window builder (`python/genvarloader/_gpu/`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-svar3-only-api-design.md`, section "Phase 3 — SVAR3 `"variant-windows"`". Goal G2 and Anti-goals also apply.

## Global Constraints

- genoray `>=6.2.0,<7` (PyPI); gvl's Rust links `genoray_core` at tag `6.2.0`. No genoray changes; if one is needed, file it on `d-laub/genoray`.
- Fork safety: every SVAR3 FFI that reaches genoray's batch queries goes through `crate::pool::with_parallelism`. Phase 3 adds no new FFI.
- G2: SVAR3 output parity for `"variant-windows"` (including `var_fields`, `var_filter="exonic"`, `dummy_variant`, `unphased_union`, deferred/GPU window payloads), byte-identical to SVAR1 on the same data, modulo documented differences.
- Anti-goal: no output may silently differ from SVAR1 on the same data without being documented.
- Anti-goal: no open-time step that scans the whole cohort.
- SVAR2/SVAR3 variant output requires a reference FASTA (Phase 2 D2). Deletions always carry the anchor base.
- Public API changes update `skills/genvarloader/SKILL.md`, `docs/source/api.md` (in sync with `__all__`), `dataset.md`, `faq.md`, `README.md`.
- Google-style docstrings. Run `pixi run -e dev maturin develop --release` after any `src/` edit (none planned). Run the full test tree (`pixi run -e dev pytest tests -q`) before each push. Run `pixi run -e dev ruff check python/ tests/` and `pixi run -e dev typecheck`.
- Conventional commits. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

### Decisions (controller, from the spec and the code)

- **P3-D1:** On SVAR3, `var_filter="exonic"` applies to variant windows, using Phase 2's `_exonic_keep`. SVAR1's windows path ignores it (`_flat_variants.py:951`). This extends Phase 2's documented difference #4 to windows.
- **P3-D2:** On SVAR3, a haplotype flank sees the calls in its own `(region, sample, ploid)` row: those overlapping the jitter-padded region, as in Phase 2 difference #3. SVAR1 rows can also hold calls that lie wholly before the region. Haplotype-flank correctness is therefore tested against the reconstructed-haplotype oracle in `tests/dataset/test_hap_flanks.py`, not against SVAR1, and the difference is documented.
- **P3-D3:** Deferred/device output combined with `flank_source="haplotype"` stays rejected on every backend. `_check_flank_source` in `_options.py` is unchanged, and `WindowPayload` has no haplotype-flank input. Deferred/device windows are reference-source only.
- **P3-D4:** Spliced + variant-windows stays rejected on every backend (`_impl.py:699`). Unphased union + haplotype flanks stays rejected (`_check_hap_flanks`).

## Review Focus

1. **A batch whose rows span several contigs.** `v_contigs` must hold real dataset contig indices so flanks fetch the right contig. Expected: identical to SVAR1. Test: Task 1, `test_svar3_windows_multi_contig_batch`.
2. **Buffered loaders.** `to_dataloader(mode="buffered")` and `"double_buffered"` on SVAR3 windows size their buffers with `_output_bytes_per_instance`. Expected: the same batches as direct indexing, with no buffer overflow. Test: Task 1, `test_svar3_windows_buffered_loader_matches_getitem`.
3. **`ref="allele"` together with `var_fields=["ref", ...]`.** SVAR1 drops `alt`/`ref` from window scalar fields, and ref allele bytes must come from the FASTA. Expected: identical to SVAR1. Test: Task 1's parity matrix includes `ref="allele"` with fields `["ref","ilen"]`.
4. **Empty rows with `dummy_variant` set.** This covers the eager windows, haplotype-flank windows and deferred payload paths. Expected: each empty group gets exactly one dummy window, the same as SVAR1. Tests: Task 1's matrix (dummy param), Task 2 `test_svar3_hap_flank_windows_dummy`, Task 3 GPU parity (dummy param).
5. **A deletion whose anchor base lies before the region start.** Its empty ALT must be anchored, and its ref window must fetch upstream bases. Expected: identical to SVAR1. Test: Task 1, `test_svar3_windows_fixture_has_deletions` asserts the parity fixture contains at least one deletion with `start < region_start + L`. If it has none, add such a region to that test's own BED rather than to shared fixtures.

---

### Task 1: SVAR3 eager variant windows (reference flanks)

**Files:**
- Modify: `python/genvarloader/_dataset/_svar3_variants.py`. Extract the gather prefix and add `svar3_variant_windows_flat`.
- Modify: `python/genvarloader/_dataset/_svar3_haps.py:522-523`. Route `_FlatVariantWindows` instead of calling `_unsupported`.
- Modify: `python/genvarloader/_dataset/_impl.py:1408-1411`. `_available_sequences` for `Svar3Haps` gains `"variant-windows"`.
- Test: create `tests/dataset/test_svar3_variant_windows.py`.
- Test: modify `tests/dataset/test_svar3_dataset.py:418-433`. `test_svar3_unsupported_modes_raise` no longer expects variant-windows to raise.

**Interfaces:**
- Consumes (Phase 2): `Svar3Haps._cells`, `_contig_groups`, `_windows_for`, `_ref_for_contig`, `_ds_to_store`, `var_field_dtype`, `token_lut`, `window_opt`, `dummy_variant`, `unknown_token`, `unphased_union`, `filter`; plus `svar3_variants` (FFI), `_take_cells`, `_exonic_keep`, `_ref_alleles`, `_cat`, `_assemble_variant_buffers_rust` (`_flat_variants.py:845`), `_FlatVariantWindows`, `_FlatWindow`, `_WINDOW_FIELD_NAMES`.
- Produces:
  - `@dataclass class _Svar3Records`, with fields:
    - `rec: NDArray[np.int32]` and `row_offsets: NDArray[np.int64]`. These are after the exonic filter and the union fold.
    - `eff_P: int`
    - `pos: NDArray[np.int32]` and `ilen: NDArray[np.int32]`. These hold all records, indexed by `rec`.
    - `alt: NDArray[np.uint8]` and `alt_offsets: NDArray[np.int64]`.
    - `ref: NDArray[np.uint8] | None` and `ref_offsets: NDArray[np.int64] | None`.
    - `fields: dict[str, NDArray]`. Stored INFO/FORMAT values for all records.
    - `v_contigs: NDArray[np.int32]`. The real dataset contig index per output call, length `len(rec)`.
  - `_gather_svar3_records(haps: Svar3Haps, idx, regions, *, want_ref: bool) -> _Svar3Records`. It contains Phase 2's loop, gather, exonic, union and `v_contigs` code, moved unchanged.
  - `svar3_variants_flat` is rewritten on top of `_gather_svar3_records`, with no behavior change.
  - `svar3_variant_windows_flat(haps: Svar3Haps, idx, regions) -> _FlatVariantWindows | WindowPayload`. In this task it is eager only. Task 3 adds the payload branch.

- [ ] **Step 1: Write the failing tests** in `tests/dataset/test_svar3_variant_windows.py`. Reuse `src`, `stores` and `written` from `test_svar3_dataset.py`, and the `_svar1` / `_svar3(which, ...)` helpers pattern from `tests/dataset/test_svar3_variants.py`. Compare windows with an `_assert_windows_equal(a, b)` helper: for each of `ref_window`, `alt_window`, `ref`, `alt`, presence must match and `data`, `seq_offsets`, `var_offsets` and `shape` must be equal; `fields` keys and values must be equal.

```python
@pytest.mark.parametrize("which", ["written", "from_svar3"])
@pytest.mark.parametrize("ref_mode,alt_mode", [("window","window"),("allele","window"),("window","allele"),("allele","allele")])
@pytest.mark.parametrize("union", [False, True])
@pytest.mark.parametrize("dummy", [None, gvl.DummyVariant()])
@pytest.mark.parametrize("fields", [None, ["ref", "ilen"]])
def test_svar3_windows_match_svar1(which, ref_mode, alt_mode, union, dummy, fields, written, stores):
    opt = gvl.VarWindowOpt(flank_length=8, token_alphabet="ACGT", unknown_token=4, ref=ref_mode, alt=alt_mode)
    # build ds1 (SVAR1) and ds3 (SVAR3) with .with_output_format("flat").with_seqs(opt)
    # .with_settings(unphased_union=union, dummy_variant=dummy, var_fields=fields if given)
    _assert_windows_equal(ds3[:, :], ds1[:, :])

def test_svar3_windows_multi_contig_batch(written, stores): ...
    # index a batch whose regions span every contig in _BED: one ds[[r_a, r_b, ...], :] call; equal to SVAR1

def test_svar3_windows_fixture_has_deletions(written, stores): ...
    # Review Focus 5: some window call has ilen < 0 and start < region_start + 8

def test_svar3_windows_exonic_matches_variants(written, stores):
    # P3-D1: with var_filter="exonic", window `start` field == VariantsOpt output `start` (same filter)

@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_svar3_windows_buffered_loader_matches_getitem(mode, written, stores): ...
    # concatenating the loader's batches equals ds3[:, :] for the same index order
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pixi run -e dev pytest tests/dataset/test_svar3_variant_windows.py -q`
Expected: FAIL with `ValueError: with_seqs('variant-windows') is not supported for SVAR3`.

- [ ] **Step 3: Implement `_gather_svar3_records` and rewrite `svar3_variants_flat` on top of it.** This is a pure refactor.

Run: `pixi run -e dev pytest tests/dataset/test_svar3_variants.py tests/dataset/test_svar3_dataset.py -q`
Expected: PASS, unchanged from Phase 2.

- [ ] **Step 4: Implement `svar3_variant_windows_flat` (eager)**

Call `_assemble_variant_buffers_rust` with these arguments:
- `mode=1`
- `v_idxs=rec`, `row_offsets`
- `alt` and `alt_offsets`
- `ref`/`ref_offsets` when `opt.ref == "allele"`, else `None`
- `want_ref_bytes=False`, `want_flank=False`
- `ref_mode = 1 if opt.ref == "window" else 2`, `alt_mode` likewise
- `L = opt.flank_length`, `haps.token_lut`
- `v_contigs`, `pos`, `ilen`
- the full `ref.reference` / `ref.offsets`, and `ref.pad_char`
- `hap_flanks=False`

Then build `_FlatVariantWindows` exactly as SVAR1 does (`_flat_variants.py:1103-1120`):
- scalar fields are `start`, `ilen` if requested, and stored fields, with no `alt`/`ref`;
- window shape is `(b, eff_P, None, None)`;
- finish with `fill_empty_groups(dummy, unk=..., flank_length=L)`.

`_gather_svar3_records` is called with `want_ref = opt.ref == "allele" or "ref" in var_fields`.

Route it from `Svar3Haps.__call__` and add `"variant-windows"` to `_available_sequences`. Update `test_svar3_unsupported_modes_raise` so it no longer expects variant-windows to raise.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `pixi run -e dev pytest tests/dataset/test_svar3_variant_windows.py tests/dataset/test_svar3_variants.py tests/dataset/test_svar3_dataset.py tests/unit -q`
Expected: PASS.

- [ ] **Step 6: Commit** with message `feat(svar3): variant-windows output with SVAR1 parity`.

---

### Task 2: Haplotype-source flanks on SVAR3 (windows and variants flank tokens)

**Files:**
- Modify: `python/genvarloader/_dataset/_svar3_variants.py`.
  - Remove the `flank_source="haplotype"` guard (`svar3_variants_flat`, around line 74) and its "Raises" docstring line.
  - Pass `hap_flanks=(haps.flank_source == "haplotype")` in both the variants call (mode 0) and the windows call (mode 1).
- Test: modify `tests/dataset/test_hap_flanks.py`.
  - Add an `"svar3"` dataset to the `_datasets` fixture: build a `.svar3` from the same source with genoray `SparseVar3.from_vcf` (or `from_svar1`), then `gvl.Dataset.from_svar3(..., reference=...)`.
  - Add `"svar3"` to the parametrize lists of `test_flank_tokens_match_haplotype` and `test_variant_windows_match_haplotype`.
- Test: modify `tests/dataset/test_svar3_variants.py`. Replace `test_svar3_variants_haplotype_flanks_raise` with `test_svar3_variants_haplotype_flanks_match_oracle`, or delete it if the `test_hap_flanks.py` parametrization covers it.
- Test: add to `tests/dataset/test_svar3_variant_windows.py`.

**Interfaces:**
- Consumes: `svar3_variant_windows_flat` and `_gather_svar3_records` (Task 1), `_check_hap_flanks` (`_impl.py:62`), `_check_flank_source` (`_options.py:183`).
- Produces: nothing new. The behavior change is that haplotype flanks are accepted on SVAR3.

- [ ] **Step 1: Write the failing tests.**
  - The `test_hap_flanks.py` parametrizations above. They assert equality to the existing `_expected` reconstructed-haplotype oracle (P3-D2).
  - `test_svar3_hap_flank_windows_dummy` (Review Focus 4): with `flank_source="haplotype"` and `dummy_variant=gvl.DummyVariant()`, the number of windows per group is ≥ 1, and the dummy window bytes equal SVAR1's dummy window for the same `L`.
  - `test_svar3_hap_flanks_union_rejected`: `with_settings(unphased_union=True)` plus a haplotype-source opt raises the same `ValueError` as on SVAR1.
  - `test_svar3_hap_flanks_device_rejected`: `VarWindowOpt(flank_source="haplotype", deferred=True)` raises at construction (P3-D3).

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pixi run -e dev pytest tests/dataset/test_hap_flanks.py tests/dataset/test_svar3_variant_windows.py -q`
Expected: the svar3 params FAIL with `VariantsOpt(flank_source='haplotype') is not supported` or with a mismatch (`hap_flanks` not passed yet).

- [ ] **Step 3: Implement.** Remove the guard and pass `hap_flanks` in both kernel calls.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pixi run -e dev pytest tests/dataset/test_hap_flanks.py tests/dataset/test_svar3_variants.py tests/dataset/test_svar3_variant_windows.py -q`
Expected: PASS.

- [ ] **Step 5: Commit** with message `feat(svar3): haplotype-source flanks for variants and variant windows`.

---

### Task 3: Deferred/device window payloads on SVAR3, and docs

**Files:**
- Modify: `python/genvarloader/_dataset/_svar3_variants.py`. Add `_svar3_windows_payload`, and add the `opt.on_device` branch in `svar3_variant_windows_flat`.
- Modify: `python/genvarloader/_dataset/_impl.py`.
  - The device property and its error text (around lines 2164-2231) and the dataloader device check (around lines 2366-2381) must list SVAR3 variant windows as device-capable.
  - Do not touch the generic payload-to-device helper (`_impl.py:2529`).
- Modify the docs:
  - `docs/source/faq.md:103`, `docs/source/dataset.md:62`, `docs/source/write.md:134`.
  - `skills/genvarloader/SKILL.md` lines 88, 120, 295 and 590: SVAR3 now supports variant windows and haplotype flanks.
  - Add the documented differences P3-D1 (exonic applies to windows) and P3-D2 (haplotype flanks see only the row's calls) to the existing "differences from SVAR1" lists in `dataset.md`, `faq.md` and `SKILL.md`.
  - Update the docstrings `_svar3_haps.py` (module docstring), `_options.py:129`, and `_impl.py:929-935` if it lists SVAR3 limits.
- Test: modify `tests/gpu/test_build_windows.py`. Add an SVAR3 `ds3` fixture (`from_svar3` over the same data as `phased_svar_gvl`, `.with_output_format("flat")`) and parametrize `test_dataset_parity` over `[ds, ds3]` via `request.getfixturevalue`.
- Test: modify `tests/gpu/test_device_delivery.py`. Add `test_svar3_dataloader_device_windows`, a copy of `test_dataloader_device_workers` on `ds3` with a `VarWindowOpt(device=device)`.

**Interfaces:**
- Consumes: `_Svar3Records` (Task 1), `WindowPayload.from_arrays(kind="windows", ...)` (`_gpu/_payload.py:85`), `_WINDOW_FIELD_NAMES`, `Haps.deferred_requested` (`_haps.py:350`).
- Produces: `_svar3_windows_payload(haps: Svar3Haps, opt: VarWindowOpt, recs: _Svar3Records, b: int) -> WindowPayload`. It mirrors SVAR1's `_windows_payload` (`_flat_variants.py:1222`):
  - scalar `wfields` are dummy-filled the same way;
  - `outputs` are in `_WINDOW_FIELD_NAMES` order;
  - `alt_bytes`/`alt_offsets` and, for `ref="allele"`, `ref_bytes`/`ref_offsets` are gathered by `rec` into contiguous per-call buffers;
  - `starts=pos[rec]`, `ilens=ilen[rec]`, `v_contigs=recs.v_contigs`, `contig_lengths=np.diff(ref.offsets)`.

- [ ] **Step 1: Write the failing tests.** The GPU parity parametrization, `test_svar3_dataloader_device_windows`, and `test_svar3_windows_deferred_payload_matches_svar1`. The last one goes in `tests/dataset/test_svar3_variant_windows.py`: with `deferred=True`, the SVAR3 payload's arrays (`starts`, `ilens`, `row_offsets`, `alt_bytes`, `alt_offsets`, `ref_bytes`, `ref_offsets`, `v_contigs`, `fields`) equal SVAR1's, for all four ref/alt modes.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pixi run -e dev pytest tests/gpu/test_build_windows.py tests/gpu/test_device_delivery.py tests/dataset/test_svar3_variant_windows.py -q`
Expected: the SVAR3 cases FAIL. The GPU tests run under the Triton interpreter on CPU (`tests/gpu/conftest.py`), so no GPU lock is needed.

- [ ] **Step 3: Implement** `_svar3_windows_payload`, the `on_device` branch, and the `_impl.py` device checks.

- [ ] **Step 4: Run the tests to verify they pass, then update the docs**

Run: `pixi run -e dev pytest tests/gpu tests/dataset/test_svar3_variant_windows.py -q`
Expected: PASS.

Then make the doc edits listed under Files, and run `python scripts/docstring_style.py --check python/genvarloader` and the api.md check from CLAUDE.md. Expected: clean; no public symbol is added.

- [ ] **Step 5: Full verification**

Run: `pixi run -e dev pytest tests -q && pixi run -e dev ruff check python/ tests/ && pixi run -e dev typecheck`
Expected: all pass, with no regressions from the Phase 2 baseline (1851 passed).

- [ ] **Step 6: Commit** with message `feat(svar3): deferred/device variant-window payloads; docs`.
