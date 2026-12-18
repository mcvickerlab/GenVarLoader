# SVAR3-only GenVarLoader: write-free open, output parity, typed output options

Status: draft for approval (2026-12-07). Branch `feat/svar3-parity`, stacked on
`feat/gpu-protein` (#442) → #441 → #439 → #436.

## Intent

GenVarLoader is about to be used in the All of Us environment (~1M individuals).
Before that, the public API should be small, and combinations that cannot work
should be impossible to write rather than runtime errors. Today:

- `Dataset.with_settings()` has 17 kwargs on `main` and 22 at the top of the GPU
  stack. The five new ones (`flank_build`, `flank_device`, `hap_build`,
  `hap_device`, `hap_translate`) each only work for some backend / output kind and
  raise `NotImplementedError` or `ValueError` otherwise.
- There are three written-dataset backends (SVAR1, SVAR2, SVAR3) with different
  feature sets, so every GPU feature has to say "SVAR3 only".

Decisions made by the user in conversation:

1. **SVAR3 becomes the only variant backend.** SVAR3 gains the outputs the All
   of Us work needs, then SVAR1 and SVAR2 are retired. With one backend, the
   "only on SVAR3" errors disappear instead of being moved.
2. **All of Us workload:** haplotypes, or variants / variant windows. **No
   tracks yet.**
3. **gvl does not produce SVAR files.** Converting VCF/PGEN to `.svar3` is
   genoray's job (`SparseVar3.from_vcf` / `from_pgen` / `from_svar1` /
   `from_svar2`, or the genoray CLI).
4. **SVAR3 needs no `gvl.write()`.** SVAR3 queries are fast enough to run at read
   time, so an SVAR3 dataset is opened directly from the store:
   **`gvl.Dataset.from_svar3(svar3, regions, reference=None, samples=None)`**,
   a separate constructor returning the normal `Dataset` (random access
   `ds[r, s]` kept). `Dataset.open(path)` keeps opening written datasets.
5. "Ship all obvious optimizations early", before All of Us work starts.
6. **Rebuild, then retire.** SVAR1/SVAR2 are removed only after SVAR3 covers
   what they do: track re-alignment, haplotype-to-variant annotation (redesign
   under discussion, see Phase 3b), `var_filter="exonic"` on haplotype output,
   and un-extended haplotypes (`extend_to_length=False`).
7. **Allele-frequency filtering (`min_af`/`max_af`) is dropped** from gvl
   entirely, for every backend.
8. **`from_svar3` datasets must work with every loader:** `to_dataloader`
   `mode="buffered"` / `"double_buffered"` and multi-worker PyTorch DataLoaders.
9. **Region-end extension is internal** and must never change user-facing
   output (verified, see "Fetch bound").

## Goals

- G1. `Dataset.from_svar3(...)`: write-free, random-access SVAR3 dataset.
- G2. SVAR3 output parity for `"variants"` and `"variant-windows"` (including
  `var_fields`, `var_filter="exonic"`, `dummy_variant`,
  `unphased_union`, deferred / GPU window payloads), byte-identical to SVAR1 on
  the same data, modulo documented differences below.
- G3. Output options are typed objects that *are* the output kind; device / build
  / translate settings live only on the kinds that support them. The five GPU
  kwargs never ship in `with_settings`.
- G4. SVAR3 parity for the remaining SVAR1-only features: track re-alignment,
  haplotype↔variant annotation, exonic filter on haplotypes, un-extended
  haplotypes. Then SVAR1 and SVAR2 are retired (deprecate, then remove).
- G4b. `min_af`/`max_af` removed from the public API (deprecation warning for
  one release, like other removals).
- G5. The deferred perf follow-ups from #441/#442 and a ~1M-sample scale
  benchmark land before All of Us work.

## Non-goals

- Tracks on `from_svar3` datasets. Track data is a query cache that
  `gvl.write` produces from BigWigs/tables, so track datasets stay written
  datasets: `gvl.write(bed, variants=<.svar3>, bigwigs=...)` + `Dataset.open`
  (the #439 path). Track re-alignment on SVAR3 is Phase 5a, not the All of Us
  critical path.
- gvl writing or converting SVAR stores (variant stores are genoray's job;
  `gvl.write` keeps writing track caches and linking a `.svar3`).
- The write-free `StreamingDataset` (iterable-only, VCF/PGEN/SVAR1/SVAR2) on the
  `streaming` branch. `from_svar3` is not the double-buffer engine and is not
  tracked on that board.

## Anti-goals

- An invalid combination that is still writable and fails later (e.g. a device
  on a CPU-only kind, `translate` without a device).
- Any output silently differing from SVAR1 on the same data without being
  documented.
- Any open-time step that scans the whole cohort.

## Constraints

- genoray `>=6.2.0,<7` (PyPI); gvl's Rust links `genoray_core` at tag `6.2.0`.
  No genoray changes are planned; if one turns out necessary it is filed on
  `d-laub/genoray`, not worked around.
- Fork safety: every SVAR3 FFI that reaches genoray's batch queries goes through
  `crate::pool::with_parallelism`, as #439 established.
- Public API changes update `skills/genvarloader/SKILL.md`, `docs/source/api.md`
  (in sync with `__all__`), `dataset.md`, `faq.md`, `README.md`.
- Google docstrings; `pixi run -e dev maturin develop --release` after Rust
  edits; full test tree before each push.
- No PyPI release may be cut from a state where the five GPU kwargs are in
  `with_settings` (i.e. #436 must not be released alone without Phase 1).

## Approaches considered

For the overall goal (from conversation):

1. **SVAR3 parity, then retire SVAR1/SVAR2 (chosen).** One backend; the
   backend checks are deleted, not moved. ~2–3 weeks.
2. Typed output options only, keep three backends. Cheap (1–2 days) but "GPU on
   SVAR1" stays a runtime error.
3. Both, staged. Rejected by the user in favour of 1.

For opening SVAR3 (from conversation):

1. **`Dataset.from_svar3(...)` constructor (chosen).** `open` keeps one meaning.
2. `Dataset.open(svar3_path, regions=...)` — overloads `open`'s first argument.
3. A separate `Svar3Dataset` class — type-level safety that becomes moot once
   SVAR1/SVAR2 are gone, at the cost of a second class forever.

## Design

### Phase 1 — Typed output options and `from_svar3` (≈3–5 days, incl. loaders)

**Output options are the kind.** `with_seqs` accepts either a string (defaults)
or an option object, and the object determines the kind:

```python
ds.with_seqs("haplotypes")                                   # CPU, eager
ds.with_seqs(gvl.HapOpt(device="cuda:0"))                    # DeviceHaps
ds.with_seqs(gvl.HapOpt(deferred=True))                      # HapPayload
ds.with_seqs(gvl.HapOpt(device="cuda:0", translate=True))    # protein
ds.with_seqs(gvl.VarWindowOpt(flank_length=..., ...))        # variant windows
ds.with_seqs(gvl.VariantsOpt(flank_length=..., device=...))  # variants + flank tokens
```

- `HapOpt` (new, frozen dataclass, `__all__`): `device: str | None = None`,
  `deferred: bool = False`, `translate: bool = False`. There is deliberately no
  `build` field, so "eager + device" cannot be written:
  `device=None, deferred=False` → CPU; `device="cuda:0"` → built on device now;
  `deferred=True` → `HapPayload`, gathered later (device chosen at
  `build_haplotypes` / `to_dataloader(device=)`). `deferred=True` with a device
  is a construction-time `ValueError` (the one remaining check, raised by the
  option object itself). `translate=True` requires `device` or `deferred`
  (construction-time `ValueError`). `device` stored as `str` (accepts
  `torch.device`); setting it checks the `gpu` extra (`ImportError`).
- `VarWindowOpt` keeps its fields; `build`/`device` get the same treatment as
  `HapOpt` (replace `build` + `device` with `device` + `deferred`). The old
  `with_seqs("variant-windows", window_opt)` form keeps working with a
  `DeprecationWarning`.
- `VariantsOpt` (new): moves `flank_length`, `token_alphabet`, `unknown_token`,
  `flank_source` and the deferred/device ride-along flank build off
  `with_settings`. The `with_settings` versions of the four pre-existing kwargs
  (on `main` today) keep working with a `DeprecationWarning`; `flank_build` /
  `flank_device` are deleted outright (never released).
- `with_settings` loses `flank_build`, `flank_device`, `hap_build`,
  `hap_device`, `hap_translate`. Back to 17 kwargs, 4 of them deprecated → 13.
- Error wording for non-SVAR3 backends during the deprecation window: a
  `ValueError` at `with_seqs` naming the backend and the genoray conversion
  command. No `NotImplementedError` anywhere on these paths.
- Typing: `with_seqs` overloads map `HapOpt` → `DeviceHaps | HapPayload |
  bytes` dataset types as today's `hap_*` combinations do.

**`Dataset.from_svar3(svar3, regions, reference=None, samples=None, *,
max_jitter=0, splice_info=None, region_names=None, rc_neg=True, ...)`**

- `svar3`: path or `genoray.SparseVar3`. `regions`: BED path or polars frame
  (same parsing as `gvl.write`). `samples`: subset/order, default all store
  samples. `reference`: path or `Reference` (required for haplotypes and
  variant windows; error at `with_seqs` if missing, as today).
- Implementation: a `Svar3Request` sibling of `OpenRequest` (`_open.py`) that
  builds metadata, `bed`, `regions` and the `DatasetIndexer` in memory and
  constructs `Svar3Haps` directly (reuse `Svar3Haps.from_path`'s body minus the
  file reads; `svar3_meta.json` content is computed from the store).
- Datasets written by #439's `gvl.write(svar3)` keep opening via `open`. Whether
  `gvl.write` still accepts a `.svar3` source after G4 is a builder-check item
  (the user said gvl.write shouldn't apply to SVAR3; default: `gvl.write` with an
  SVAR3 source raises, pointing at `from_svar3`).

**Fetch bound (formerly "extended region ends").** Verified in
`src/svar3/reconstruct.rs` (`query_cells`, `walk_keep_len`) and
`_svar3_haps.py`: the third `windows` column (the write-time `svar3_max_ends`
value stored in `regions.npy`) is only the right edge of the store query. Each
haplotype's calls are then truncated by `walk_keep_len` using only that
haplotype's own calls and `(start - max_jitter, end + max_jitter)`, and the
reference is read from the whole contig. So output is independent of the bound
as long as the bound is at least the haplotype's own need. Consequences:

- `from_svar3` computes the bound **per batch** from the batch's own haplotypes
  (`svar3_max_ends` over the batch's cells, or an equivalent per-cell bound). No
  cohort scan at open; output is byte-identical regardless of `samples=` subset
  or batch composition. Add a test that the same `(region, sample)` gives
  identical bytes when read alone, in a different batch, and from a different
  `samples=` subset.
- Rename the concept everywhere (Python + Rust + docs) to **`fetch_end`** with
  one doc comment stating "query bound only; never user-visible; per-haplotype
  truncation is `walk_keep_len`". `windows` column names follow
  (`fetch_start`, `walk_end`, `fetch_end`).
- Written SVAR3 datasets keep their stored bound (still valid, just no longer
  required).

**Loaders.** `from_svar3` datasets must work with `to_dataloader(mode=
"buffered" | "double_buffered")` and multi-worker DataLoaders. Today producers
rebuild via `Dataset.open(ds.path)` (`_producer.py`); `from_svar3` has no
directory. Give the dataset a picklable recipe (the `from_svar3` arguments +
current settings) that producers and workers use to rebuild; `Svar3Store` is
reopened per process (fork-safe, as #439 established). With the per-batch fetch
bound there is no cache to share between workers. Adds ~1–2 days to Phase 1.

### Phase 2 — SVAR3 `"variants"` output (≈4–6 days; critical path)

(`with_settings(min_af=, max_af=)` and `Dataset.open(min_af=, max_af=)` get a
`DeprecationWarning` here and are removed with SVAR1/SVAR2.)

- One Rust FFI in `src/ffi/` (wrapped in `with_parallelism`) returning flat CSR
  variants per `(region, sample, ploid)` cell: per-contig site id, pos, ilen, alt
  bytes, plus requested INFO/FORMAT fields, built on `genoray_core`'s
  `query_batch_ids`, `site_table`, `long_allele_lut`, `site_info_row`. Not the
  Python `SparseVar3.decode`.
- Wire into `get_variants_flat` / `measure_variant_payload` /
  `_output_bytes_per_instance` for `Svar3Haps`; `available_var_fields` from the
  store's stored fields.
- `var_filter="exonic"`: keep mask from site table + splice regions, fed to the
  existing `keep`/`keep_off` kernel inputs.
- `dummy_variant`, `unphased_union`: reuse `fill_empty_groups` and a site-id
  union over ploids.
- Parity oracle: SVAR1 dataset written from the same VCF vs `from_svar3` on the
  `from_vcf` store, byte-identical on every field listed under "Documented
  differences" as equal.

**Documented differences from SVAR1** (user-visible; go in docs + SKILL.md):

- Variant ids are **per-contig SVAR3 site ids**, not SVAR1 global indices.
  Annotated `var_idxs` (if ever added) and any user code mapping an index back
  to a variant table must use `(contig, site id)` → `site_table`.
- REF allele bytes are not stored in SVAR3; `var_fields=["ref"]` and
  `VarWindowOpt(ref="allele")` read them from the reference FASTA, so they need
  `reference=`.
- INFO/FORMAT fields exist only if the store was converted with
  `info_fields=` / `format_fields=`.

### Phase 3 — SVAR3 `"variant-windows"` (≈3–5 days)

- Reference-source windows on top of Phase 2's flat arrays (shared window
  kernels).
- `flank_source="haplotype"`: haplotype flanks from the shared window kernel's `hap_flanks` over the row's own calls (after `var_filter`), not the SVAR3 reconstruct core; see P3-D2.
- Deferred / device `WindowPayload` for SVAR3 (reuse the `_gpu` window payload
  path from #436/#437).

### Phase 4 — Optimizations and scale (≈2–3 days, can run alongside 2–3)

- Synthetic large SVAR3 store generator (genoray `from_vcf` on a simulated
  bgzipped VCF; ≥100k samples) checked in under `experiments/`, plus a
  benchmark of open, haplotypes (CPU/GPU) and variants at 1k/10k/100k samples.
- Deferred perf follow-ups from #441: `should_parallelize` fed a row count
  instead of bytes; haplotype diffs computed twice on the ragged/`"variable"`
  deferred path.
- From #442: cache the codon LUT per device; scratch-buffer view instead of an
  allocation; measure the extra host sync in `build_haplotypes`.
- The gather kernel's per-output-byte binary search (the main gap to #441's 3×
  target): search per segment block instead.
- Anything the 1M-scale benchmark shows scaling with total cohort size rather
  than batch size (e.g. sample-name lookup, `n_variants` placeholders).

### Phase 3b — Haplotype↔variant segment map (≈3–4 days)

Replaces SVAR1's per-base annotated haplotypes (two int32 per output base,
~9× the haplotype bytes). Goal (user): map haplotype positions to variants and
variants to haplotype positions, for post-hoc analysis with
sequence-to-function models. Chosen design (user): **a segment map per
haplotype**.

- Each output haplotype carries a short table of segments, one row per
  contiguous piece: `hap_start` (int32, offset in the output haplotype),
  `length` (int32), `kind` (uint8: REF / ALT / PAD), `ref_start` (int32,
  reference coordinate of the piece's first base; for ALT, the variant's POS;
  −1 for PAD), `variant_id` (int32 per-contig SVAR3 site id; −1 for REF/PAD).
  Ragged over `(region, sample, ploid)` like the haplotypes.
- Source: the SVAR3 segment planner from #441
  (`plan_svar3_haplotype_segments` / `HapSink`), which already emits REF/ALT/PAD
  segments and an annot id per ALT allele. CPU output uses the same planner, so
  CPU, deferred and device outputs share one map. Splicing, RC (`rc_neg`),
  jitter and every `output_length` mode must be reflected (RC reverses segment
  order and mirrors `hap_start`).
- API: a new output kind, e.g. `ds.with_seqs(gvl.HapOpt(segments=True))`
  returning haplotypes plus a `HapSegments` object (name left to the builder)
  with vectorized helpers: `variant_at(hap_pos)` (binary search → variant id or
  −1), `span_of(variant_id)` (→ `hap_start, hap_end` or none), and
  `to_per_base()` (→ the old `var_idxs` / `ref_coords` arrays, for
  compatibility). Works with `device=` (segments stay on host, or move with the
  haplotypes; builder's call).
- Variant ids map back to variants via `(contig, site id)` → the store's site
  table; document this next to the helpers.
- `with_seqs("annotated")` becomes a deprecated alias producing
  `to_per_base()` output on SVAR3, then is removed with SVAR1/SVAR2.
- Parity: `to_per_base()` must equal SVAR1 annotated output on the same data,
  except that `var_idxs` are site ids (documented difference).

### Phase 5a — Remaining SVAR1-only features on SVAR3

- Track re-alignment for written datasets linked to a `.svar3` (Rust
  realign kernel over SVAR3 calls, matching `walk_keep_len` truncation; reuse
  `_insertion_fill`). ≈4–6 days.
- `var_filter="exonic"` on haplotype output (keep mask into the existing
  `keep`/`keep_off` kernel inputs). ≈1–2 days.
- Un-extended haplotypes (`extend_to_length=False` equivalent; a `from_svar3`
  argument). ≈1 day.

### Phase 5b — Retire SVAR1 / SVAR2 (≈2 days)

- Release N: `Dataset.open` of an SVAR1/SVAR2-backed dataset and `gvl.write`
  from VCF/PGEN/`.svar`/`.svar2` emit a `DeprecationWarning` naming the genoray
  conversion command and `from_svar3`. `min_af`/`max_af` warn too.
- Release N+1: remove the SVAR1/SVAR2 read and write paths, their Rust
  kernels, `min_af`/`max_af`, and the backend checks. (Controller's call: one
  deprecation release, per the project's normal practice.)

## Delivery

Each phase is its own stacked PR on top of #442, in order 1 → 2 → 3 → 3b → 5a
→ 5b, with 4 as a sibling layer that can merge any time after 1. Phase 1 lands
before any PyPI release that includes #436. All of Us can start after Phases
1–4 (haplotypes, variants, variant windows, loaders, speedups).

## Left to the builder

- Exact module names for `HapOpt`/`VariantsOpt` (default: next to
  `VarWindowOpt` in `_flat_variants.py`, or a new `_options.py` if that file
  grows past readability).
- FFI signatures and CSR layout for Phase 2, as long as fork safety and parity
  hold.
- Benchmark fixture sizes beyond the floors above.
