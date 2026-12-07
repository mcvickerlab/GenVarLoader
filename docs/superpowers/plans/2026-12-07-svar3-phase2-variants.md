# SVAR3 "variants" Output Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `with_seqs("variants")` / `VariantsOpt` works on SVAR3 datasets (`Dataset.from_svar3` and written `.svar3`), byte-identical to SVAR1 on the same data except for the documented differences, and `min_af`/`max_af` are deprecated.

**Architecture:** One Rust FFI, `svar3_variants`, returns flat CSR calls per `(row, ploid)` cell. It reuses the cell query the haplotype path already uses (`query_cells`: `query_batch_overlap` over `[fetch_start, fetch_end)`, truncated by `walk_keep_len`), extended to also fetch stored INFO/FORMAT fields. A sizes-only mode feeds buffer sizing. Python turns the CSR into the existing `_FlatVariants` with the shared `_assemble_variant_buffers_rust` kernel (identity `v_idxs`, mode 0, as `_svar2_haps._flat_from_decoded` does). Flank tokens, `fill_empty_groups`, RC and `to_ragged` then come from the existing code.

**Tech Stack:** Rust (PyO3, ndarray, rayon, `genoray_core` 6.2.0), Python 3.10+, numpy, seqpro `Ragged`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-svar3-only-api-design.md` — "Phase 2 — SVAR3 `"variants"` output" and "Documented differences from SVAR1".

## Global Constraints

- Work in `/root/.claude/jobs/abed7856/tmp/svar3-phase2` on branch `feat/svar3-variants` (off `origin/feat/gpu-haplotypes`, which contains Phase 1). Never push to `main`; never merge.
- genoray `>=6.2.0,<7`; Rust links `genoray_core` tag `6.2.0` (source: `/root/.cargo/git/checkouts/genoray-26e7da4241f8ed6f/e5954cd`). No genoray changes; if one is needed, stop and report it (it gets filed on `d-laub/genoray`).
- Every SVAR3 FFI that reaches genoray batch queries runs inside `py.detach(|| crate::pool::with_parallelism(parallel, ..))` (fork safety, #439).
- No `NotImplementedError` on any path this plan touches; invalid combinations raise `ValueError`.
- After editing anything under `src/`: `pixi run -e dev maturin develop --release` before pytest.
- Public API changes update `skills/genvarloader/SKILL.md`, `docs/source/api.md` (every `__all__` name present), `docs/source/dataset.md`, `docs/source/faq.md`, `docs/source/write.md`, `README.md`. Google-style docstrings (`python scripts/docstring_style.py --check python/genvarloader`).
- Documented differences from SVAR1 (spec, verbatim intent; go in dataset.md, faq.md and SKILL.md):
  - REF allele bytes are not stored in SVAR3; `var_fields=["ref"]` reads them from the reference FASTA, so it needs `reference=`.
  - INFO/FORMAT fields exist only if the store was converted with `info_fields=` / `format_fields=`.
  - Variant ids are per-contig SVAR3 site ids, not SVAR1 global indices (relevant only once ids are output; Phase 3b).
- Before each commit: `pixi run -e dev ruff check python/ tests/` and `pixi run -e dev ruff format python/ tests/`. Before the final push: full tree `pixi run -e dev pytest tests -q`, `pixi run -e dev cargo-test` (or `cargo test`), `pixi run -e dev typecheck`.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Conventional commits.

## Decisions this plan makes (spec leaves them to the builder)

- **D1. Which calls a cell returns.** Exactly the calls the haplotype reconstruction consumes for that cell: `Overlap::Variant` over `[fetch_start, fetch_end)`, truncated by `walk_keep_len(.., fetch_start, walk_end)`. Task 2's parity test is the oracle against SVAR1. SVAR1 stores calls from `p0`, the first site overlapping the jitter-padded region in *any* hap. So SVAR1 can also return a hap's calls in `[p0, fetch_start)` that overlap nothing. If the parity test shows only that difference, document it as a fourth difference ("calls that do not overlap the jitter-padded region are not returned") and pin it with a test. Any other mismatch is a bug.
- **D2. Deletions always carry their anchor base; SVAR2/SVAR3 variant output requires a reference (user decision 2026-12-07).** Every deletion needs its anchor base to be left-aligned and normalized. SVAR2/SVAR3 don't store it, because the normalization assumptions they rely on make it recoverable from the reference. So:
  - the FFI always substitutes `reference[pos]` as a pure deletion's ALT (as `CellCalls::provide` does for haplotypes), which gives parity with SVAR1;
  - `Dataset.from_svar3` makes `reference` **required**, so a reference-less SVAR3 dataset can't be built;
  - `Dataset.open` of a written SVAR2/SVAR3-backed dataset with no reference still opens, so tracks-only use keeps working, but `with_seqs("variants")` / `VariantsOpt` and the no-reference default sequence output raise `ValueError` naming `reference=`.
  - SVAR2's current `b""` pure-deletion ALT is a bug, fixed in Task 5.
  - `"ref"` is therefore always in an SVAR2/SVAR3 dataset's `available_var_fields` when variants output is possible.
- **D3. `var_filter="exonic"` on variants.** SVAR1's variants output ignores it (`_flat_variants.py:951-953`). SVAR3 applies the SVAR2 rule instead: keep only calls with `start >= row_start` and `start + max(-ilen,0) + 1 <= row_end`. This is a documented difference: SVAR1 variants silently ignored the filter.
- **D4. `unphased_union`.** Match SVAR1 exactly: fold ploids by concatenation in ploid order, no dedup (`row_offsets[::ploidy]`). The existing `tests/dataset/test_unphased_union.py` semantics are the oracle.
- **D5. Buffer sizing.** `measure_variant_payload` uses the same FFI in sizes-only mode (no allele/field copies). It returns exact post-walk counts. SVAR1 returns raw pre-filter counts; both are valid upper bounds for the exact output.
- **Out of scope (Phase 3):** `"variant-windows"` and `flank_source="haplotype"` on SVAR3. They keep raising, but as `ValueError` naming Phase 3 (`"... is not supported for SVAR3 (.svar3) datasets yet"`).

## Review Focus

1. **Subset or batch changes a record.** A `(region, sample)` must give identical variant records whatever the `samples=` subset, batch composition or `jitter` (within `max_jitter`). Test: Task 2 `test_svar3_variants_subset_invariant`.
2. **Edge calls.** Overlapping deletions on one hap, a deletion ending at the contig end, and a contig with no variants (fixture chr1 30/35, chr2 end, chr3) must not read out of bounds, and must give empty groups (or the dummy) where there are no calls. Test: Task 2 parity (covers all three) and Task 4 `test_svar3_dummy_variant_fills_empty`.
3. **Asking for a field that isn't there.** A field missing from the store raises `ValueError` listing the available fields at `with_settings` time, not at `ds[r, s]`. Test: Task 3 `test_svar3_var_fields_validation`.
4. **FORMAT missing values and dtypes.** A FORMAT value absent for a call must come out as the store's sentinel/default, and int vs float views must use the stored dtype. Test: Task 3 `test_svar3_format_fields_match_decode`.
5. **Negative strand with `rc_neg=True`.** ALT/REF bytes are reverse-complemented and record order matches SVAR1. Test: Task 2 parity is parametrized over `rc_neg`.

---

### Task 1: `svar3_variants` FFI and `Svar3Store.fields()`

**Files:**
- Create: `src/svar3/variants.rs` (register in `src/svar3/mod.rs`)
- Modify: `src/svar3/reconstruct.rs` (`query_cells`: take a `fields: &[usize]` argument, default empty at existing call sites), `src/svar3/store.rs` (pymethod `fields`), `src/ffi/mod.rs` (FFI), `src/lib.rs` (register)
- Test: `tests/dataset/test_svar3_variants_ffi.py`; Rust unit tests in `src/svar3/variants.rs`

**Interfaces:**
- Produces:
  - `Svar3Store.fields(self) -> list[tuple[str, str, str, float | None]]`: `(name, category "INFO"|"FORMAT", numpy dtype str e.g. "float32"/"int32", default)`, in `reader.fields()` order.
  - `genvarloader.genvarloader.svar3_variants(store, contig: str | None, windows: NDArray[int32] (n,3), haps: NDArray[uint32] (n,P), fields: list[str], ref_: NDArray[uint8], ref_offsets: NDArray[int64], parallel: bool) -> dict[str, NDArray]` with keys:
    - `"cell_offsets"`: int64 `(n*P+1,)`, cells row-major `(row, ploid)`;
    - `"pos"`: int32; `"ilen"`: int32;
    - `"alt_offsets"`: int64; `"alt"`: uint8. A pure-deletion ALT is always the anchor base `ref_[pos]` (D2).
    - one `uint8` raw byte array per requested field name (little-endian, `itemsize` from `Svar3Store.fields()`), keyed `"field:<name>"`.
  - `svar3_variant_sizes(store, contig, windows, haps, parallel) -> tuple[NDArray[int64], NDArray[int64], NDArray[int64]]`, each `(n,P)`: `n_calls`, `ref_span` = Σ(1+max(-ilen,0)), `alt_bytes` (pure DEL counted as 1 byte, the anchor). No allele or field copies.
  - Unknown field name: `ValueError(f"SVAR3 store has no field {name!r}; available: {names}")`.
- Consumes: `query_cells` semantics (D1), `crate::pool::with_parallelism`.

- [ ] **Step 1: Write the failing tests.** The oracle is genoray's `SparseVar3.decode(contig, regions, samples=, haplotypes=, regions_overlap="variant")` with `walk_keep_len` truncation re-implemented in the test (`pos`/`ilen` walk from `fetch_start`, keep while the running reference length is `< walk_end - fetch_start`; mirror `src/svar3/reconstruct.rs::walk_keep_len`).
  - `test_svar3_variants_matches_decode`, on the `test_svar3_dataset.py` fixture data. For every region × hap, `pos`, `ilen` and `alt` equal the oracle. Pure-DEL ALT is the anchor base `ref[pos]`, never `b""`.
  - `test_svar3_variant_sizes_match_variants`: sizes equal the counts and byte sums derived from `svar3_variants` output.
  - `test_svar3_store_fields_lists_stored`: a store converted with `info_fields=["AF"], format_fields=["DS"]` (from a small VCF built in the test file) lists `("AF","INFO","float32",…)` and `("DS","FORMAT","float32",…)`.
  - `test_svar3_variants_unknown_field_raises`: `pytest.raises(ValueError, match="no field 'XX'")`.
  - `test_svar3_variants_fork_safe`: call once in the parent, then in an `os.fork()` child (`parallel=True`) under `timeout`; the child exits 0 with identical output.
- [ ] **Step 2: Run, verify fail.** `pixi run -e dev pytest tests/dataset/test_svar3_variants_ffi.py -q` fails with `AttributeError ... svar3_variants`.
- [ ] **Step 3: Implement.**
  - Fields go into `query_cells` through `query_batch_overlap(.., fields, Overlap::Variant)`; slice field bytes with the same walk truncation as `pos`/`ilen`.
  - Parallelize over cells/rows as `reconstruct_haplotypes_from_svar3` does.
  - Wrap in `py.detach` + `with_parallelism`.
  - Add a Rust unit test of the anchor substitution and of the sizes/variants agreement on a tiny synthetic store, if the existing `src/svar3` tests build stores; otherwise Python covers it.
- [ ] **Step 4: Rebuild and verify pass.** `pixi run -e dev maturin develop --release && pixi run -e dev pytest tests/dataset/test_svar3_variants_ffi.py -q` passes, and `cargo test` passes.
- [ ] **Step 5: Commit.** `feat(svar3): svar3_variants FFI returns flat calls and stored fields per cell`

### Task 2: SVAR3 `"variants"` output (alt / ilen / start / ref) with SVAR1 parity

**Files:**
- Create: `python/genvarloader/_dataset/_svar3_variants.py`
- Modify: `python/genvarloader/_dataset/_svar3_haps.py` (`__call__` routing, `measure_variant_payload`, `ref_allele_bytes`, `has_ref_alleles`, `var_field_dtype`, `available_var_fields` in `__post_init__`, module docstring), `python/genvarloader/_dataset/_impl.py` (`_available_sequences`: SVAR3 adds `"variants"`)
- Test: `tests/dataset/test_svar3_variants.py`; update `tests/dataset/test_svar3_dataset.py::test_svar3_unsupported_modes_raise` (drop the variants case; keep annotated / variant-windows / min_af, now `ValueError`)

**Interfaces:**
- Consumes: Task 1 `svar3_variants`, `svar3_variant_sizes`; `_FlatVariants`, `_assemble_variant_buffers_rust` (`_flat_variants.py:845`), `DummyVariant`, `Svar3Haps._cells`, `_windows_for`, `_contig_groups`, `_ref_for_contig`.
- Produces:
  - `svar3_variants_flat(haps: Svar3Haps, idx: NDArray[np.intp], regions: NDArray[np.int32]) -> _FlatVariants`, with fields in SVAR1 order: alt, start, ilen, ref?, then the rest.
  - `svar3_variant_payload(haps, idx, regions) -> tuple[NDArray[int64], NDArray[int64], NDArray[int64]]`, summed over ploidy (or the folded cell under union).
  - `Svar3Haps.__call__` returns `svar3_variants_flat(...)` for `RaggedVariants` when `flat=True`, else its `.to_ragged()`.
  - `Svar3Haps.available_var_fields`: `["alt","ilen","start","ref"]`, plus `Svar3Store.fields()` names.
  - `ref` for a call: `reference[pos : pos + 1 + max(-ilen, 0)]`.

- [ ] **Step 1: Write the failing tests** in `tests/dataset/test_svar3_variants.py`, reusing `test_svar3_dataset.py`'s fixtures (move `src`/`stores`/`written` into `tests/dataset/conftest.py` if needed to share them; keep their names).
  - `test_svar3_variants_match_svar1`, parametrized over ploidy p1/p3 × `rc_neg` × `var_fields` (`["alt","ilen","start"]`, `["alt","ilen","start","ref"]`) × output path (ragged `ds[r, s]`, `ds[:, :]` flat). The written SVAR1 dataset and `from_svar3` on the SVAR3 store (same regions, `max_jitter=3`) give equal `alt`, `ilen`, `start` and `ref` per `(region, sample, ploid)`, compared by sample name. Apply D1: if the only mismatches are leading calls not overlapping the jitter-padded region, add `test_svar3_variants_skip_nonoverlapping_leading_calls`, pinning the documented difference, and assert equality on the rest.
  - `test_svar3_variants_written_equals_from_svar3`: written `.svar3` and `from_svar3` give identical variants.
  - `test_svar3_variants_subset_invariant` (Review Focus 1): records for `(r, "S1")` are identical under `samples=["S1"]`, `samples=["S2","S1"]`, `jitter=0` and `jitter=3`.
  - `test_svar3_reference_required` (D2):
    - `Dataset.from_svar3(store, bed)` with no reference raises `TypeError`, because `reference` is a required argument.
    - A written `.svar3` dataset opened without a reference opens; `with_seqs("variants")` and `ds[0, 0]` raise `ValueError(match="reference=")`.
    - Update `tests/dataset/test_from_svar3.py:78`, which asserts the no-reference `sequence_type == "variants"`, to the new behavior.
    - Every pure-DEL ALT in the parity fixture is a single anchor base equal to SVAR1's.
  - `test_svar3_variant_payload_upper_bounds`: `_output_bytes_per_instance` ≥ actual bytes for every instance, and `to_dataloader(mode="buffered")` / `"double_buffered"` epochs equal `ds[:, :]` (reuse the subprocess harness from `test_from_svar3_loaders.py`).
- [ ] **Step 2: Run, verify fail.** `pixi run -e dev pytest tests/dataset/test_svar3_variants.py -q` fails with `ValueError ... not supported for SVAR3`.
- [ ] **Step 3: Implement.**
  - Mirror `get_variants_flat`'s shape and field order.
  - Run the FFI per contig group, then scatter rows back to batch order. Use `_contig_groups` as `get_haps_and_shifts` does, with contig `None` when the store has a single contig.
  - Feed `_assemble_variant_buffers_rust` with identity `v_idxs` and mode 0 (see `_svar2_haps._flat_from_decoded`); its existing `want_ref_bytes`/reference inputs produce `ref`.
  - RC stays in `_query.py`.
- [ ] **Step 4: Verify pass.** The new file passes, and so do `tests/dataset/test_svar3_dataset.py tests/dataset/test_from_svar3.py tests/dataset/test_from_svar3_loaders.py`.
- [ ] **Step 5: Docs.** In faq.md:103, write.md:131-148, dataset.md:43 and the var_fields section, and SKILL.md :82-90/:113/:258: SVAR3 now supports variants output. Add D1 (if it applies) to "Documented differences". State D2: SVAR2/SVAR3 variant output needs `reference=` because the anchor base is recovered from it, and `from_svar3` requires `reference`. Keep the spec's REF-from-FASTA note. Update every `from_svar3(...)` example to pass `reference=`.
- [ ] **Step 6: Commit.** `feat(svar3): variants output on SVAR3 with SVAR1 parity`

### Task 3: INFO/FORMAT `var_fields` on SVAR3

**Files:**
- Modify: `_svar3_haps.py` (`prepare_var_fields`, `var_field_dtype`, `from_path`/`from_store` accept `var_fields`), `_svar3_variants.py` (gather requested fields), `_from_svar3.py` (accept `var_fields=` if `Dataset.open` does; mirror its signature)
- Test: `tests/dataset/test_svar3_variants.py`

**Interfaces:**
- Consumes: Task 1 `Svar3Store.fields()`, the `"field:<name>"` arrays; Task 2 `svar3_variants_flat`.
- Produces: `with_settings(var_fields=[..., "<INFO or FORMAT name>"])` works on SVAR3. Values are viewed with the stored dtype. `var_field_dtype(name)` returns that dtype.

- [ ] **Step 1: Write the failing tests.** Use a hand-built VCF (in the test module) with `##INFO=<ID=AF,Number=A,Type=Float>`, `##INFO=<ID=DP,Number=1,Type=Integer>` and `##FORMAT=<ID=DS,Number=1,Type=Float>`, where at least one sample lacks DS for one record. Convert it to SVAR3 with `info_fields=["AF","DP"], format_fields=["DS"]`.
  - `test_svar3_info_fields_match_decode`: AF (float32) and DP (int32) per call equal `SparseVar3.decode(...)` fields under the same walk truncation.
  - `test_svar3_format_fields_match_decode` (Review Focus 4): DS, including the missing value's sentinel/default, equals decode.
  - `test_svar3_var_fields_validation` (Review Focus 3): `with_settings(var_fields=["alt","XX"])` raises `ValueError` listing available fields. On a no-reference dataset, `["ref"]` raises `ValueError` mentioning `reference=`.
  - `test_svar3_var_fields_match_svar1` covers fields SVAR1 also carries from the same VCF (FORMAT DS via `SparseVar.from_vcf`); it compares values by sample name.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** `prepare_var_fields` validates against `available_var_fields` and returns `replace(self, var_fields=...)`, which removes `_unsupported("var_fields")` and the `from_path` guard.
- [ ] **Step 4: Verify pass.**
- [ ] **Step 5: Docs.** In dataset.md's var_fields section and SKILL.md :272-277: SVAR3 fields are what the store was converted with, discoverable via `ds.available_var_fields`.
- [ ] **Step 6: Commit.** `feat(svar3): INFO/FORMAT var_fields on SVAR3 variants`

### Task 4: exonic filter, dummy_variant, unphased_union, reference flanks, AF deprecation

**Files:**
- Modify: `_svar3_variants.py`, `_svar3_haps.py` (`_guard_unsupported`: drop exonic for variants output; AF becomes a `ValueError`), `_impl.py` (`with_settings` min_af/max_af and `Dataset.open` min_af/max_af go through `_utils.warn_deprecated`), `_open.py`, `_producer.py` / `_double_buffered_loader.py` (replay AF without re-warning in the worker: suppress `DeprecationWarning` around the replay)
- Test: `tests/dataset/test_svar3_variants.py`, `tests/unit/test_options.py` (deprecations)

**Interfaces:**
- Consumes: Task 2 `svar3_variants_flat`; `_FlatVariants.fill_empty_groups`; `VariantsOpt(flank_length, token_alphabet, unknown_token, flank_source="reference", device, deferred)`.
- Produces:
  - SVAR3 variants honor `var_filter="exonic"` (D3), `dummy_variant` and `unphased_union` (D4).
  - Reference-source flank tokens work, including deferred/device payloads if `get_variants_flat`'s `_flank_payload` path is reused unchanged.
  - `flank_source="haplotype"` on SVAR3 raises `ValueError` naming Phase 3.
  - `min_af`/`max_af` emit `DeprecationWarning` (`"min_af/max_af are deprecated and will be removed with SVAR1/SVAR2 support"`) on every backend; on SVAR3 they raise `ValueError`.

- [ ] **Step 1: Write the failing tests.**
  - `test_svar3_variants_exonic`: on a spliced `from_svar3` dataset, and on an unspliced one with `var_filter="exonic"`, each kept record lies within its row's `[start, end)` per D3. It equals the SVAR1 output filtered in the test by that rule.
  - `test_svar3_dummy_variant_fills_empty` (Review Focus 2): chr3 regions and empty cells hold exactly one dummy (`start=-1`, `ilen=0`, `alt=b"N"`, NaN/0 fields), equal to SVAR1 with `dummy_variant=True`.
  - `test_svar3_variants_unphased_union_matches_svar1`: ploidy folded, concatenated without dedup, equal to SVAR1 (mirror `test_unphased_union.py:169`).
  - `test_svar3_variants_reference_flanks_match_svar1`: `VariantsOpt(flank_length=4)` flank tokens equal SVAR1's. `flank_source="haplotype"` raises `ValueError`.
  - `test_min_max_af_deprecated`: `with_settings(min_af=0.1)` on SVAR1 warns, with the warning attributed to the test file. `Dataset.open(..., min_af=0.1)` warns. On SVAR3 it raises `ValueError`.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.** Express the exonic keep as a boolean mask over the flat calls before assembly, then compact (reuse `compact_keep_i32/f32` or numpy). Apply union and dummy after assembly, as `get_variants_flat` does.
- [ ] **Step 4: Verify pass.** Run the full tree: `pixi run -e dev pytest tests -q`, `cargo test`, `pixi run -e dev typecheck`, the docstring check and the api.md check.
- [ ] **Step 5: Docs.**
  - SKILL.md :66/:249: AF is deprecated. :260-266: dummy and union work on SVAR3.
  - dataset.md and faq.md: D3 goes under documented differences. Remove the remaining "variants not supported on SVAR3" claims everywhere (`grep -rn "variants" docs/source skills | grep -i svar3`).
- [ ] **Step 6: Commit.** `feat(svar3): exonic/dummy/union/flanks on SVAR3 variants; deprecate min_af/max_af`

### Task 5: SVAR2 variants carry the anchor base; reference required

**Files:**
- Modify: `python/genvarloader/_dataset/_svar2_haps.py` (`_flat_from_decoded` / `_reconstruct_variants`: substitute `reference[pos]` for empty pure-DEL ALT; `__call__`: variants without reference → `ValueError`; `measure_variant_payload`: count the anchor byte), and `skills/genvarloader/SKILL.md:139` (the `b"G"` vs `b""` note becomes "both give the anchor base")
- Test: `tests/dataset/test_svar2_readbound_variants.py`

**Interfaces:**
- Consumes: D2. Reuse the anchor-substitution helper if Task 2 put one in Python. Otherwise use a small numpy gather over the flat `alt_offsets`, shared from `_svar3_variants.py`.
- Produces:
  - SVAR2 pure-deletion ALT equals SVAR1's anchor base.
  - SVAR2 variants output without a reference raises `ValueError(match="reference=")`.

- [ ] **Step 1: Write the failing tests.**
  - `test_svar2_deletion_alt_is_anchor_base`: on the existing SVAR2 fixture, every record with `ilen < 0` and a 1-byte ALT has that ALT equal to `reference[start]`, and equals the SVAR1 output where the fixture has one.
  - `test_svar2_variants_require_reference`: the dataset without a reference raises `ValueError`.
  - Update any test asserting `b""` for SVAR2 deletions.
- [ ] **Step 2: Run, verify fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Verify pass.** Run the full tree (`pixi run -e dev pytest tests -q`).
- [ ] **Step 5: Docs.** Update SKILL.md :139 and any dataset.md/faq.md mention of the SVAR2 empty deletion ALT.
- [ ] **Step 6: Commit.** `fix(svar2): deletions carry the anchor base; variants output requires a reference`
