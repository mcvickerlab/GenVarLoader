# SVAR3 Written-Dataset Backend (L1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `gvl.write(..., variants=<store>.svar3)` makes a dataset whose `ds[r, s]` haplotypes are byte-identical to the same variants written through SVAR1.

**Architecture:** Writing links the `.svar3` store and saves SVAR1-identical extended regions. Reading opens one genoray `ContigReader3` per contig and calls `query_batch_overlap` per batch, with no range cache. The calls are fed through a provider closure into the existing `reconstruct_haplotype_core`, as the SVAR2 read-bound path already does. `Svar3Haps` implements the `Haps` role, modeled on `Svar2Haps`.

**Tech Stack:** Rust (pyo3, `genoray_core::svar3` at d-laub/genoray `1677af9`), Python, polars, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-svar3-gpu-haplotypes-design.md` (section L1).

## Global Constraints

- Branch `feat/svar3-dataset` (stack: `feat/gpu-variant-windows` ← `feat/svar3-dataset`). Worktree `/root/.claude/jobs/abed7856/tmp/gpu-haps`.
- genoray pin: both `genoray_core` and `svar2-codec` in `Cargo.toml` move to rev `1677af9dc9c498a8a6c60c80da9c082b047dd0c8`, keeping `default-features = false` on `genoray_core`. The Cargo.toml comment block (lines 22-37) is kept accurate, including the note to re-check the `gather_haps_readbound_impl` empty-range contract.
- The dev env installs genoray's Python package from the same rev (`genoray @ git+https://github.com/d-laub/genoray@1677af9dc9c498a8a6c60c80da9c082b047dd0c8`) so tests can build `.svar3` stores with `genoray.SparseVar3.from_vcf`. The runtime requirement stays `genoray>=6.0.1,<7`.
- Readers are per contig, and positions are contig-local. Rust does not normalize `chr` prefixes, so gvl maps dataset contig names to `Meta3.contigs` names once at write time and stores the map.
- Cell hap index = `store_sample_idx * ploidy + ploid`. Regions are 0-based half-open `u32`.
- Byte-identical to SVAR1 for: ragged, `"variable"` and fixed `output_length`; jitter; `rc_neg`; deterministic and random shifts with the same seed (same RNG draw order as `Svar1Haps._prepare_request`, `_haps.py:1105-1110`); spliced datasets.
- Fingerprint = content, not layout: store sample names, ploidy, contig names, per-contig site count. A re-converted store with the same data opens. An appended store raises `ValueError` telling the user to re-run `gvl.write`.
- Nothing derived from the store layout (chunk ids, run offsets) is persisted in the dataset dir.
- Not supported on SVAR3 in v1, each raising `NotImplementedError` with a message naming SVAR3: annotated haplotypes; `variants` / `variant-windows` outputs; tracks realignment; `min_af`/`max_af`; custom FORMAT fields (`var_fields`).
- After any `src/` edit: `pixi run -e dev maturin develop --release` before pytest. Google docstrings. `pixi run -e dev ruff check python/ tests/` and `pixi run -e dev typecheck` clean. Run the full tree (`pixi run -e dev pytest tests -q`) before the last commit.

## Review Focus

1. Dataset contigs with a `chr` prefix while the store has none, and the reverse → haplotypes still match SVAR1 (Task 3 test).
2. Dataset `samples=` a reordered subset of the store's samples → each row uses the right store haps (Task 4 test).
3. A deletion that runs to or past the contig end, and a region whose extended end passes the contig end → right padding matches SVAR1 (Task 4 test).
4. A BED contig with no sites in the store, and regions with zero variants → reference-only haplotypes, not an error (Task 4 test).
5. A store moved next to the dataset, and the same store re-converted with a different `tile_size` → opens. A store with an extra sample appended → `ValueError` (Task 3 test).

---

### Task 1: Bump genoray to `1677af9`

**Files:**
- Modify: `Cargo.toml:22-39`, `pixi.toml` (dev feature pypi deps), `pixi.lock`

**Interfaces:**
- Produces: `genoray_core::svar3::{meta::Meta3, reader::{ContigReader3, Overlap, BatchOut3, CallsCsr}}` available to `src/`. `genoray.SparseVar3` importable in the dev env.

- [ ] **Step 1:** Change both git revs in `Cargo.toml` to `1677af9dc9c498a8a6c60c80da9c082b047dd0c8` and update the comment block's version note.
- [ ] **Step 2:** Add the dev-env genoray git requirement to `pixi.toml` (dev feature only) and run `pixi install -e dev`. If the source build fails (it needs a Rust toolchain and libclang for hts-sys), report BLOCKED with the error. Do not work around it by vendoring.
- [ ] **Step 3:** `pixi run -e dev maturin develop --release`, then run `pixi run -e dev python -c "import genoray; print(genoray.SparseVar3)"`.
  Expected: prints the class.
- [ ] **Step 4:** Run the full tree: `pixi run -e dev pytest tests -q` and `pixi run -e dev cargo test`.
  Expected: same pass/skip counts as before the bump (record both in the report).
- [ ] **Step 5:** Commit: `build(deps): pin genoray 1677af9 (SVAR3 reader + site ids)`.

### Task 2: `Svar3Store` pyclass and SVAR3 test fixtures

**Files:**
- Create: `src/svar3/mod.rs`, `src/svar3/store.rs`; register in `src/lib.rs` (next to `Svar2Store`, `src/lib.rs:23`)
- Modify: `tests/dataset/conftest.py` (add `svar3_store` next to `svar1_store`/`svar2_store`, `:63-87`)
- Test: `tests/dataset/test_svar3_store.py`

**Interfaces:**
- Produces (Rust/pyo3): `Svar3Store(store_path: str, contigs: list[str])`. It loads `Meta3` once and opens `ContigReader3` per contig lazily, sharing them across threads. Python methods: `samples() -> list[str]`, `ploidy() -> int`, `contigs() -> list[str]`, `n_sites(contig: str) -> int`. Rust accessor: `reader(&self, contig: &str) -> PyResult<&ContigReader3>`; an unknown contig raises `KeyError`.
- Produces (fixture): `svar3_store(vcf_and_ref, tmp_path_factory) -> Path`, built with `genoray.SparseVar3.from_vcf(out, bcf, reference=fasta, samples=<same as svar1_store>)` from the same source as `svar1_store`.

- [ ] **Step 1: Failing tests:** `test_svar3_store_metadata` asserts `samples()`, `ploidy()` and `contigs()` equal `genoray.SparseVar3(path)`'s values. `test_svar3_store_unknown_contig` asserts that `n_sites("nope")` raises `KeyError`.
- [ ] **Step 2:** Run them. Expected: FAIL (ImportError `Svar3Store`).
- [ ] **Step 3:** Implement. Get `n_sites` from the reader's site count; if the reader exposes it, use the same count `query_batch_ids` uses (`n_site_ids()`).
- [ ] **Step 4:** Rebuild and run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(svar3): Svar3Store reader handle`.

### Task 3: Write path: `.svar3` dispatch, link + fingerprint, extended regions

**Files:**
- Create: `python/genvarloader/_dataset/_svar3_link.py`
- Create: `src/svar3/extend.rs` (FFI `svar3_max_ends`)
- Modify: `python/genvarloader/_dataset/_write.py` (dispatch `:242-245`, routing `:344-358`, `Metadata` `:94-104`, new `_write_from_svar3`)
- Test: `tests/dataset/test_write_svar3.py`

**Interfaces:**
- Produces: `Metadata.svar3_link: Svar3Link | None`.
- Produces: `Svar3Fingerprint{samples: list[str], ploidy: int, contigs: list[str], n_sites: dict[str, int]}` and `Svar3Link{relative_path, absolute_path, fingerprint}`, plus `make_svar3_link(gvl_path, store) -> Svar3Link`, `_resolve_svar3(gvl_path, link, override) -> Path` (order: override → relative → absolute → single sibling `*.svar3`), and `_verify_svar3_fingerprint(store_path, link) -> None`. Each mirrors its `_svar2_link.py` counterpart.
- Produces: `genotypes/svar3_meta.json` = `{"store_samples": [...], "ploidy": int, "contig_map": {dataset_contig: store_contig}}`.
- Produces (FFI): `svar3_max_ends(store: Svar3Store, contig: str, starts: i32[R], ends: i32[R], haps: u32[H]) -> i32[R]`, the extended `chromEnd` per region (rayon over regions).
- `gvl.write` raises `ValueError` for `.svar3` with `extend_to_length=False` (the SVAR2 precedent, `_write.py:1208`).

- [ ] **Step 1: Failing tests:**
  - `test_write_svar3_regions_match_svar1`: write the same BED with `svar1_store` and with `svar3_store`. Assert `np.array_equal` on `regions.npy`, and that metadata `samples`/`contigs`/`ploidy` match. Include a BED region that ends inside a deletion and one whose haplotypes need extension.
  - `test_write_svar3_chr_prefix`: the BED uses `chr1` while the store uses `1` (or the reverse, whichever the fixture does not already use). Assert `contig_map` and equal `regions.npy`.
  - `test_write_svar3_requires_extend_to_length`: assert `ValueError`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement `svar3_max_ends`** with the same semantics as SVAR1's `_find_starts_ends_with_length` (genoray SVAR1; see `_write.py:987-1094`). For each region and hap, include variants from `start` until the haplotype's length ≥ `end - start`. The region's new end is the max `v_end = pos - min(ilen, 0) + 1`-style end SVAR1 computes (`v_ends = POS - min(ILEN,0)` at `_write.py`), or `end` if no variant extends it. Extend the query window by the remaining deficit, re-query, and repeat until satisfied or the contig ends. The test against SVAR1's `regions.npy` decides the exact rule. If the two differ on any fixture region, match SVAR1, and record in the report where the rule came from.
- [ ] **Step 4:** Implement `_write_from_svar3`, the link, the fingerprint and `svar3_meta.json`. No per-region genotype arrays.
- [ ] **Step 5:** Rebuild, run the Task 3 tests, then `pixi run -e dev pytest tests/dataset -q -k "write"`. Expected: PASS.
- [ ] **Step 6:** Commit: `feat(svar3): write datasets backed by a .svar3 store`.

### Task 4: Read path: `Svar3Haps` + `reconstruct_haplotypes_from_svar3` (unspliced)

**Files:**
- Create: `python/genvarloader/_dataset/_svar3_haps.py`
- Create: `src/svar3/reconstruct.rs`; register FFI in `src/ffi/mod.rs`
- Modify: `python/genvarloader/_dataset/_open.py:179-228` (check `genotypes/svar3_meta.json` first), `OpenRequest` (add `svar3: Path | None = None` override, like `svar2`)
- Test: `tests/dataset/test_svar3_dataset.py`

**Interfaces:**
- Consumes: `Svar3Store`, `svar3_meta.json`, `_resolve_svar3`, `_verify_svar3_fingerprint` (Tasks 2–3).
- Produces (FFI): `svar3_hap_diffs(store, contig, regions: i32[n,2], haps: u32[n,P]) -> i32[n,P]`, wrapping `region_ilen_batch`.
- Produces (FFI): `reconstruct_haplotypes_from_svar3(store, contig, regions: i32[n,3], haps: u32[n,P], shifts: i32[n,P], out_offsets: i64[n*P+1], ref_, ref_offsets, pad_char: u8, output_length: i64, parallel: bool, keep: Optional[bool[]], keep_offsets: Optional[i64[]]) -> u8[]`. It calls `query_batch_overlap(cells, regions, false, &[], Overlap::Variant)` and gives each cell's calls to `reconstruct_haplotype_core` through a `provide` closure. For a pure DEL it substitutes the anchor `ref[pos..pos+1]` for the empty allele, exactly as `src/reconstruct/mod.rs:738-750` does.
- Produces: `Svar3Haps(Haps)` with `from_path(path, reference, samples, ploidy, svar3_link, svar3_override, contigs, min_af, max_af, max_jitter, var_fields) -> Svar3Haps`, implementing the `Haps` abstract members (`_haps.py:259`). Unsupported members and modes raise `NotImplementedError` naming SVAR3. Shifts use the formula and draw of `_haps.py:1105-1110` (`max_shift = diffs.clip(min=0) + (lengths-output_length).clip(min=0)[:,None]`; `rng.integers(0, max_shift+1, dtype=np.int32)`), drawn only when `not (deterministic or isinstance(output_length, str))`. Group cells by contig and use the stored `contig_map`.

- [ ] **Step 1: Failing tests,** modeled on `tests/dataset/test_svar2_dataset.py` (`_open_pair`, `:491`; `test_svar2_haplotypes_match_svar1`, `:504`). Each opens the same BED written via SVAR1 and via SVAR3 and asserts byte equality of `ds[r, s]` for all regions × samples:
  - `test_svar3_haplotypes_match_svar1`: parametrized over `output_length ∈ {"ragged", "variable", 50, 7}`, `jitter ∈ {0, 3}` (same `rng` seed on both), `deterministic ∈ {True, False}`, `rc_neg ∈ {True, False}`.
  - `test_svar3_sample_subset_reordered`: `with_samples(reversed subset)` on both.
  - `test_svar3_deletion_at_contig_end`, `test_svar3_region_without_sites`.
  - `test_svar3_unsupported_modes_raise`: `with_seqs("annotated")`, `with_seqs("variants")`, `min_af=0.1` and tracks each raise `NotImplementedError` matching "SVAR3".
  - Fingerprint: `test_svar3_store_reconverted_opens` (rebuild the store with a different `tile_size`, then open), `test_svar3_store_moved_opens` (move the store and dataset together; the relative path resolves), `test_svar3_store_appended_rejected` (store built with an extra sample → `ValueError` matching "re-run gvl.write").
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement the FFI functions, then `Svar3Haps`, then open dispatch.
- [ ] **Step 4:** Rebuild; run `pixi run -e dev pytest tests/dataset/test_svar3_dataset.py -q`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(svar3): read haplotypes from SVAR3-backed datasets`.

### Task 5: Spliced SVAR3 haplotypes

**Files:**
- Modify: `python/genvarloader/_dataset/_svar3_haps.py`, `src/svar3/reconstruct.rs` (spliced variant), `src/ffi/mod.rs`
- Test: `tests/dataset/test_svar3_dataset.py`

**Interfaces:**
- Consumes: `SplicePlan` (`_splice.py:164`) as `_getitem_spliced` (`_query.py:232`) builds it, the same way `Svar2Haps` consumes it (`get_haps_and_shifts(..., splice_plan=...)`).
- Produces (FFI): `reconstruct_haplotypes_spliced_from_svar3(...)`, which takes the arguments of `reconstruct_haplotypes_from_svar3` plus the plan's permutation and `permuted_out_offsets`, writes directly in spliced order, and applies RC per exon element, mirroring `reconstruct_haplotypes_spliced_fused` (`src/ffi/mod.rs:2180`).

- [ ] **Step 1: Failing test:** `test_svar3_spliced_match_svar1` writes a spliced dataset (GTF fixture used by the existing spliced tests; find it with `grep -rln splice_info tests/dataset`) through SVAR1 and SVAR3. Assert byte-equal spliced haplotypes for all transcripts × samples, with `rc_neg` True and False.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Rebuild; run the spliced test plus all of `tests/dataset/test_svar3_dataset.py`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(svar3): spliced haplotypes from SVAR3-backed datasets`.

### Task 6: Docs, skill, full-tree verification

**Files:**
- Modify: `docs/source/write.md`, `docs/source/format.md`, `docs/source/dataset.md`, `docs/source/faq.md` (as relevant), `README.md` (supported genotype formats), `skills/genvarloader/SKILL.md`, the `gvl.write` docstring (`variants` arg accepts a `.svar3` path)

- [ ] **Step 1:** Document the following.
  - `.svar3` input: a pre-built store; build it with `genoray.SparseVar3.from_vcf` / `from_pgen`.
  - Supported modes and the v1 `NotImplementedError` list.
  - The store must not be appended after `gvl.write`. A re-converted store is fine.
  - Haplotypes are queried at read time, with no range cache.
- [ ] **Step 2:** Run the `api.md` check from CLAUDE.md, `python scripts/docstring_style.py --check python/genvarloader`, ruff, typecheck, then the full tree `pixi run -e dev pytest tests -q` and `pixi run -e dev cargo test`. Expected: all clean; pass counts in the report.
- [ ] **Step 3:** Commit: `docs(svar3): SVAR3-backed datasets`.
