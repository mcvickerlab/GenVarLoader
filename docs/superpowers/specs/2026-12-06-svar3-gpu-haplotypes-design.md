# SVAR3 datasets, GPU haplotypes, and GPU protein translation — design

Status: draft for approval (2026-12-06). Follows `2026-12-06-gpu-reference-variant-windows-design.md` (PR #436).

## Intent

Run seq2fun inference — Borzoi-style DNA models and ESM-style protein models — over biobank-scale cohorts (All of Us) by building personalized sequences on the GPU instead of on CPU workers. SVAR3 (d-laub/genoray) is gvl's primary genotype format going forward, so the GPU haplotype path reads SVAR3, and SVAR3 must first exist as a gvl written-dataset backend.

Three PRs, stacked:

```
feat/gpu-variant-windows (#436)
  ← feat/svar3-dataset      L1: SVAR3 genotype backend for written datasets (CPU)
  ← feat/gpu-haplotypes     L2: GPU haplotype reconstruction (DNA), shared core
       ← feat/gpu-protein   L3 (own stack, developed in parallel): GPU translation of spliced haplotypes
```

## Goals

- **L1** `gvl.write(..., variants=<path>.svar3)` produces a dataset whose `ds[r, s]` haplotypes are byte-identical to the same variants written via SVAR1, for ragged, `"variable"` and fixed `output_length`, jitter, `rc_neg`, deterministic and random shifts (same RNG stream), and spliced datasets.
- **L2** Personalized DNA built on GPU from `GpuReference` (#436) + SVAR3 site ids, byte-identical to L1's CPU output, delivered through the same three paths as #436: `ds[...]` with a device, a picklable payload converted in the main process, and `to_dataloader(device=)`.
- **L2** Pays off at Borzoi scale: 524,288 bp windows, batches of 2–16 samples × 2 haplotypes. Target: ≥3× end-to-end throughput vs the CPU path with the same worker count. *(My call)* As in #436 this is a goal that gets measured and reported honestly; it does not block merging, and the plan ends with the benchmark rather than an open-ended tuning phase.
- **L3** Protein sequences translated on GPU from spliced GPU haplotypes, identical to `seqpro.AA.translate` on the same DNA.

## Non-goals (v1)

- SVAR3 for: annotated haplotypes, `variants` / `variant-windows` outputs, tracks realignment, `min_af`/`max_af`, custom FORMAT fields. All raise `NotImplementedError` naming SVAR3 (the SVAR2 precedent). Follow-ups.
- Converting VCF/PGEN to SVAR3 inside `gvl.write`. v1 accepts a pre-built `.svar3` store; build stores with genoray (`SparseVar3.from_vcf` / `from_pgen`).
- GPU translation code in SeqPro. It lives in gvl first; may move to SeqPro later.
- Streaming (`StreamingDataset`) and direct-open (no `gvl.write`) SVAR3 paths.
- Buffered / double-buffered loader modes on the GPU path (same limit as #436).

## Anti-goals

- Any byte difference from the CPU oracle (L1 vs SVAR1; L2 vs L1; L3 vs seqpro).
- Persisting anything derived from the `.svar3` store's internal layout (chunk ids, run offsets) in the dataset dir: the coming genoray format-evo change forces store re-conversion and would silently invalidate it.
- Importing torch/triton on `import genvarloader`; CUDA initialization in DataLoader workers.

## Constraints

- genoray pin: `feat/svar3-gvl-ids` @ `1677af9` (#232, contains #230). Bump both `genoray_core` and `svar2-codec` git revs in `Cargo.toml` (currently 5.0.0 / `714f876`). genoray will ping a new rev when format-evo lands (stores re-convert; API stable). The dev pixi env installs genoray's Python package from the same rev so tests can build `.svar3` fixtures; the runtime Python requirement stays `genoray>=6.0.1,<7` unless the bump requires otherwise.
- Readers are per contig (`ContigReader3::open(store, contig, &Meta3)`); positions and site ids are contig-local; Rust does not normalize `chr` prefixes — gvl maps dataset contigs to `meta.contigs` names once at open.
- `hap = sample_idx_in_store * ploidy + ploid`; regions are 0-based half-open u32.
- Site ids renumber on append: any per-site cache is keyed on (store fingerprint, contig, `n_site_ids()`).
- `tile_size()`, `n_haps()` come from the store; never hard-coded.
- Repo rules (CLAUDE.md): Google docstrings, ruff/typecheck clean, rebuild Rust before pytest, SKILL.md + docs + `api.md` updated for public API changes, full test tree before push.

## Approaches considered

**L1 genotype access.**
- *(chosen)* **Query at read time, no range cache.** Measured by the genoray session on real 1kGP chr22 (6,404 haps) and synthetic 400k-hap width, 64 regions × both haps per batch: a write-time per-(region, hap) range cache would win at most 1.1–1.6× (search ≈1 µs/cell; SVAR3 locate is mostly O(1) arithmetic), while costing 41 GB per 100k regions on kgp22 (store: 155 MB) and 2.6 TB at biobank width, and it is invalidated by every re-convert. SVAR1 (write-time offsets) and SVAR2 (write-time `svar2_ranges/`) cache because their search is expensive; SVAR3's is not.
- *(rejected)* Write-time range cache à la SVAR2: above numbers; also needs a new genoray `locate`/`decode_from_ranges` API.
- *(rejected)* Materialize SVAR1 layout at write time: duplicates genotypes and discards site ids, the reason for SVAR3.

**L2 GPU kernel shape.**
- *(chosen)* **Host plans segments, GPU gathers.** The worker queries site ids, then a Rust planner turns each output row into a list of copy segments; the GPU fills every output byte in parallel.
- *(rejected)* One GPU program per haplotype walking its variants: serial over 524 kb per haplotype; poor occupancy at small batch sizes.

## Design

### L1 — `feat/svar3-dataset`

**Write.** `gvl.write` recognizes a directory with suffix `.svar3` (next to the `.svar` / `.svar2` dispatch, `_write.py:242`). It writes:
- `metadata.svar3_link: Svar3Link | None` — `relative_path`, `absolute_path`, `fingerprint`, mirroring `SvarLink`/`Svar2Link` (`_svar_link.py`, `_svar2_link.py`), with the same resolution order (override → relative → absolute → single sibling `*.svar3`) and a check at open. *(My call)* The fingerprint covers **content, not layout**: store sample names, ploidy, contig names, and per-contig site count. A re-converted store with the same data (e.g. after genoray's format-evo bump) is accepted. An appended store (new samples or sites) is rejected with an error telling the user to re-run `gvl.write`, because the stored region extension (below) was computed for the old content.
- `genotypes/svar3_meta.json` — marker for open dispatch (dispatch is file-based, `_open.py:179-225`) holding the store sample order, ploidy, and the dataset-contig → store-contig name map.
- No per-region genotype arrays.
- `regions.npy` with `chromEnd` extended exactly as SVAR1 does (`_write_from_svar`, `_write.py:337-370`): per region, until every selected sample's haplotypes reach the region length, using `region_ilen_batch` / `query_batch_overlap` over the store. *(My call, from the builder check)* This is content-derived, not layout-derived, so it survives re-conversion, and it makes ragged/`"variable"` lengths, the random-shift range, and `ds.regions` identical to SVAR1.

**Open.** `_build_seqs` checks `genotypes/svar3_meta.json` before the SVAR2/SVAR1 branches and constructs `Svar3Haps.from_path(...)` in a new `_dataset/_svar3_haps.py`, implementing the `Haps` role (`_haps.py`; precedent `_svar2_haps.py`).

**Read (Rust).** A `Svar3Store` pyclass (precedent `Svar2Store`) opens `Meta3` and one `ContigReader3` per contig lazily and is shared across calls. New FFI `reconstruct_haplotypes_from_svar3(store, contig groups, regions, shifts, out_offsets, output_length, ref, ref_offsets, pad_char, to_rc, splice args...)`:
1. For each contig group, build cells `(row_idx, hap)` and call `query_batch_overlap(cells, regions, want_missing=false, fields=&[], Overlap::Variant)`.
2. Feed each cell's calls (pos, ilen, ALT bytes from `CallsCsr`) to the existing `reconstruct_haplotype_core` through a provider closure, as the SVAR2 read-bound path does (`src/reconstruct/mod.rs:620`). Conventions already match: `pos` is the anchor base, deletions remove `[pos+1, pos+1-ilen)` with empty ALT.
3. Splicing and RC reuse the spliced-fused kernels' plan inputs unchanged.

**Hap lengths and shifts.** Hap lengths come from the stored (extended) regions plus `diffs` from the queried calls, and shifts use the same RNG draws as `Svar1Haps._prepare_request`, so ragged lengths and random-shift outputs match SVAR1 given the same seed.

**Parity tests.** One VCF fixture written three ways (SVAR1, SVAR3 via `genoray.SparseVar3.from_vcf`, and where useful SVAR2) → byte-identical haplotypes across the Goals matrix, including deletions spanning region starts, overlapping variants (first ALT wins), indels near contig ends, multi-contig batches, `chr`-prefix mismatch, and sample subsets.

### L2 — `feat/gpu-haplotypes`

**API** (mirrors #436's `flank_build` / `flank_device`):
- `ds.with_settings(hap_build: Literal["eager", "deferred"] | None, hap_device: str | None)` for `with_seqs("haplotypes")` on SVAR3 datasets.
- `"deferred"` makes `ds[...]` return a `gvl.HapPayload` (picklable, numpy only); `HapPayload.to_device(gpu_ref) -> device result`; `gvl.build_haplotypes(payload, gpu_ref)`.
- `hap_device="cuda:N"` makes `ds[...]` return device results directly; `to_dataloader(device=)` builds payloads in workers and converts in the main process (`DeviceDataLoader` learns `HapPayload`).
- Device result: flat `uint8` tensor + `int64` offsets (ragged) or `(b, p, L)` `uint8` tensor (fixed length); optional token LUT on device (reusing #436's `build_token_lut`) so Borzoi one-hot is one `torch.nn.functional.one_hot` away.

**Worker side (no CUDA).** For each contig group: `query_batch_ids(cells, regions, IdsQuery { want_missing: false, overlap: Variant, subset: true, sort_cells: false })`. The returned `SiteSubset` (site_id, pos, class, key, del_len) is enough to know every call's ilen without copying ALT bytes. A Rust **segment planner** (`plan_haplotype_segments`, sharing `reconstruct_haplotype_core`'s rules: left pad for negative starts, shift consumed from ref then allele prefix, deletion spanning start, first-ALT-wins on overlap, truncation at output length, right pad past contig end, splice element order, per-row RC flag) emits per output row a CSR of segments:

```
segment = (out_start: i64, len: i32, kind: u8 {REF, ALT, PAD}, src: i64, src_off: i32)
  REF: src = global 2-bit reference position (GpuReference coordinates)
  ALT: src = contig-local site id, src_off = byte offset into that allele (shift-consumed prefix)
  PAD: pad_char
```

The payload carries segments, row offsets, rc flags, contig ids, and the store fingerprint + `n_site_ids` per contig. No ALT bytes.

**Device side.**
- `GpuSiteTable` per (store fingerprint, contig, `n_site_ids`): `class` u8, `key` u32, and the long-allele LUT bytes + offsets, uploaded once and cached weakly per device (same cache policy as `get_gpu_reference`).
- One Triton gather kernel over output tiles of `BLOCK` bytes: each program binary-searches the flat segment `out_start` array for its first segment, walks segments overlapping its tile, and writes bytes: REF via #436's `_decode`; ALT via an on-device port of the SVAR2 key decode (SNP 2-bit code; indel key inline / pure-deletion / LUT row); PAD constant. RC rows write the complement at the mirrored index.
- Staging reuses #436's (and the speedup PR's) pinned staging and single H2D copy.

**Testing.** (1) The planner plus a CPU segment executor equals `reconstruct_haplotype_core` output byte-for-byte on adversarial random inputs (CPU-only, runs everywhere). (2) Triton kernel equals the CPU executor under `TRITON_INTERPRET=1` (existing CI job) and on a real GPU. (3) End-to-end: device output equals L1 `ds[...]` across the Goals matrix. (4) Benchmark in `experiments/bench_gpu_haplotypes/` at 524,288 bp × {2, 8, 16} samples × 2 haps, CPU vs GPU, under the GPU lock.

### L3 — `feat/gpu-protein` (own stack on L2)

- A Triton translation kernel: 64-entry standard codon LUT (SeqPro's `canonical_codons_to_aas`), frame 0, any non-ACGT base in a codon → `X` (SeqPro `unknown="X"`), case-insensitive, optional `truncate_stop` (cut after the first `*`, inclusive).
- `gvl.translate_on_device(seqs, offsets, *, truncate_stop=False) -> (aa, aa_offsets)` (floors partial codons) on device tensors, plus `with_settings(hap_translate=True)` for spliced SVAR3 datasets on the device path, producing per-transcript protein.
- Developed in parallel with L2 against arbitrary device DNA tensors; wired to haplotypes once L2's device result exists.
- Oracle: `seqpro.AA.translate` on the same DNA copied to CPU.

## Decisions (user, 2026-12-06)

1. **Partial codons:** translate `floor(len/3)` codons and drop the trailing 1–2 bases. The oracle is `seqpro.AA.translate` on the DNA trimmed to a multiple of 3. Combine with `truncate_stop` as usual.
2. **L3 entry point:** `ds.with_settings(hap_translate=True)` on spliced SVAR3 datasets, device path only in v1. CPU users call `seqpro.AA.translate` on haplotypes themselves. `hap_translate=True` without a device or a splice map raises `ValueError`.

## Left to the builder

File layout inside `_gpu/`; `BLOCK` and grid sizing; how the planner is shared with `reconstruct_haplotype_core` (shared helper vs a mirrored implementation with the executor as oracle); GpuSiteTable eviction policy; exact `HapPayload` field layout; the fingerprint's hash function.
