---
name: genvarloader
description: Use when writing or reading GenVarLoader (gvl) datasets — preparing VCF/PGEN/SVAR variant sources with bcftools/plink2, calling gvl.write, configuring gvl.Dataset for haplotype/reference/annotated/variants output modes, attaching BigWig or Table tracks, loading a sparse list of (region, sample) pairs, setting up spliced haplotypes from a GTF, choosing track insertion-fill strategies for indels, or filtering variants by allele frequency.
---

# GenVarLoader Public API

GenVarLoader (`gvl`) reconstructs personalized haplotypes and re-aligns functional genomic tracks on the fly from a reference + variants + BigWig/Table tracks, without writing personalized genomes to disk. Variable-length output is the norm (indels make lengths region- and sample-dependent).

This skill is a pointer-dense overview. Symbol names link to where to find the authoritative docstring or source.

## End-to-end shape

```python
import genvarloader as gvl

# 1. Preprocess variants outside Python (see "Variant preprocessing")
# 2. Write the dataset
gvl.write(
    path="ds.gvl",
    bed="rois.bed",
    variants="normed.bcf",  # or .pgen, or .svar directory
    tracks=[gvl.BigWigs.from_table("signal", "bw_table.tsv")],
    max_jitter=128,
)

# 3. Open and configure (chainable fluent API)
ds = (
    gvl.Dataset
    .open("ds.gvl", reference="ref.fa")
    .with_seqs("haplotypes")
    .with_tracks(["signal"])
    .with_insertion_fill(gvl.Repeat5pNormalized())
    .with_len(2048)  # or "ragged" / "variable"
    .with_settings(jitter=32, deterministic=False)
)

# 4. Eager indexing: dataset[region_idx, sample_idx]
batch = ds[0:8, :]  # shape depends on with_* state — see "Output shapes"
```

## Variant preprocessing requirements

Variants passed to `gvl.write` **must be** left-aligned, bi-allelic, atomized (no MNPs or compound MNP-indels), and **free of symbolic (`<DEL>`, `<INS>`, …) and breakend ALT alleles**. gvl expands every ALT into literal haplotype sequence and cannot reconstruct symbolic or breakend records — `gvl.write` raises `ValueError` (with per-class counts of multi-allelic, symbolic, and breakend variants) if any are present, for VCF, PGEN, and SVAR inputs alike. VCFs must be indexed.

```bash
# VCF/BCF
bcftools norm -f ref.fa \
    -a --atom-overlaps . \
    -m -any --multi-overlaps . \
    -O b -o normed.bcf in.vcf.gz
bcftools index normed.bcf

# PGEN
plink2 --make-bpgen --pfile in --out tmp
plink2 --make-pgen --normalize --ref-from-fa --fa ref.fa --bpfile tmp --out normed
```

See `docs/source/write.md` for the canonical recipe and BED/BigWig table layouts.

## When to use SVAR vs BCF/PGEN

`.svar` is a sparse columnar variant archive (from `genoray`). Pass it to `gvl.write(variants="x.svar")` exactly like a BCF or PGEN — the resulting dataset stores a back-reference instead of duplicating per-variant arrays.

Use SVAR when:
- You need **allele-frequency filtering at read time** (`Dataset.open(min_af=..., max_af=...)` is **deprecated**: it emits a `DeprecationWarning` and will be removed with SVAR1/SVAR2 support. It needs a cached `AF` column: `.svar` after `SparseVar.cache_afs()`, or a VCF/BCF source whose header declares `INFO/AF` **and** carries a single AF value per record — `gvl.write()` caches that column into the `.gvi` index automatically, see "AF filtering" below. PGEN has no AF path and always raises; a `.svar2`- or `.svar3`-backed dataset raises `ValueError`. Prefer filtering the VCF/BCF before conversion, e.g. `bcftools view -i 'AF>=0.1'`).
- Many datasets share the same variant source — SVAR avoids duplicating `variant_idxs.npy`/`dosages.npy`/`variants.arrow` into each `.gvl` directory.
- You're working at population scale and want compact on-disk variant storage.

Use BCF/PGEN directly when you have a one-off dataset and don't need AF filtering (a BCF/VCF source with `INFO/AF` gets AF filtering too, without needing a `.svar`).

Create an SVAR from a normalized VCF/PGEN with `genoray`:

```python
from genoray import VCF, SparseVar

SparseVar.from_vcf("normed.svar", VCF("normed.bcf"), max_mem="4g")  # writes a .svar/ directory
```

SVARs are resolved at `Dataset.open` time via `metadata.json` → caller `svar=` arg → recorded relative path → recorded absolute path → sibling `*.svar`. See `docs/source/format.md` ("SVAR resolution at open time") and `_dataset/_svar_link.py`. Legacy symlink-based SVAR layouts: run `gvl.migrate_svar_link(path)` once to upgrade.

## `.svar3` — haplotypes queried from a pre-built store

`.svar3` is genoray's SVAR3 store. Build it with `genoray.SparseVar3.from_vcf(out, source, reference=..., samples=..., ploidy=2, ...)` (or `SparseVar3.from_pgen(...)`); `SparseVar3` ships in genoray 6.2.0+, which gvl requires. Then call `gvl.write(path, bed, variants="cohort.svar3")`. `gvl.write` writes no genotype cache; it only computes the extended region ends and `genotypes/svar3_meta.json`, and haplotypes are queried from the store at read time. The dataset stores `metadata.json` → `svar3_link`, so the store must stay reachable.

`svar3` is resolved at `Dataset.open` time in this order: `svar3=` argument → recorded relative path → recorded absolute path → a single sibling `*.svar3`.

Supported: `with_seqs("haplotypes")`, plain and spliced, all `output_length` modes, jitter, `rc_neg`, sample subsets and `var_filter="exonic"` (CPU and `HapOpt(deferred=True)`), with a `reference`; byte-identical to `.svar`. Unspliced haplotypes can also return landmark positions (`with_landmarks`, see "Landmark positions" below). Haplotype-realigned tracks (`with_seqs("haplotypes").with_tracks(...)`, unspliced, every `output_length`, jitter, `rc_neg` and insertion fill) are byte-identical to `.svar` too. Also `with_seqs("variants")` (ragged and flat, every `to_dataloader()` mode) and variant windows (`with_seqs(VarWindowOpt(...))`, flat output; CPU, `deferred=True` or `device=`), with `available_var_fields == ["alt", "ilen", "start", "ref", *store_fields]` (store INFO/FORMAT fields: see `var_fields` below); it matches `.svar` except for the documented differences below. **`reference=` is required for `.svar3`**: haplotypes are built from it, and variants read each deletion's anchor base and the `ref` allele from it. `Dataset.open(path)` without it still opens (tracks-only use works), but `with_seqs("variants")` and indexing raise `ValueError` naming `reference=`. These raise `ValueError` ("... is not supported for SVAR3 (.svar3) datasets yet"): `with_seqs("annotated")`, spliced variant windows, spliced haplotypes with tracks, `var_filter="exonic"` with tracks, haplotype flanks with `unphased_union` or with a deferred/device build, and `min_af`/`max_af` (deprecated; on `.svar3` they raise at `Dataset.open` or `with_settings`). With `variants` output and variant windows, `var_filter="exonic"` (plain or spliced for variants), `dummy_variant`, `unphased_union=True` and flank tokens (`flank_source="reference"`, CPU or deferred/device builds; `flank_source="haplotype"`, CPU only) all work. `gvl.write(..., extend_to_length=False)` raises `ValueError`. `gvl.concat` raises `NotImplementedError` for `.svar3` datasets. `Dataset.n_variants()` returns zeros, as on `.svar2`.

Documented differences of `.svar3` variants output and variant windows vs `.svar`:
- Each `(region, sample, ploid)` returns exactly the calls its haplotype is built from. A call that does not overlap the jitter-padded region is never returned. `.svar` stores calls from the first site overlapping the padded region in *any* hap, so when one hap's deletion reaches into the region it can also return another hap's calls wholly before the region. Haplotypes are identical either way.
- REF bytes are not stored in SVAR3: `var_fields=["ref"]` reads `reference[start : start + 1 + max(-ilen, 0)]`. A pure deletion's `alt` is its anchor base read from the reference, as on `.svar`.
- INFO/FORMAT fields exist only if the store was converted with `info_fields=` / `format_fields=`; there is no `dosage` builtin (`.svar`'s `dosage` from FORMAT DS is the `.svar3` field `DS`).
- `var_filter="exonic"` filters `variants` output and variant windows on `.svar3`: a call is kept when it starts inside the region (or exon) and its reference span `start + max(-ilen, 0) + 1` ends inside it. `.svar` ignores the filter for both and returns every call.
- Haplotype flanks (`flank_source="haplotype"`) on `.svar3` see only the row's own calls (the calls its haplotype is built from, after `var_filter`); `.svar` builds them from the variants stored for the region. `unphased_union=True` matches `.svar` exactly (ploid rows concatenated in ploid order, no dedup).

Fingerprint: store sample names, ploidy, contig names and per-contig site count. A store re-converted from the same data opens. An appended store (new samples or sites) raises `ValueError` telling you to re-run `gvl.write`. Re-convert with the same command and options: a re-convert with different filters or merge options that keeps the same site counts is not detected, and write-time extended regions could be stale. Source: `python/genvarloader/_dataset/_svar3_link.py`, `_svar3_haps.py`.

## Open an SVAR3 store directly (`Dataset.from_svar3`)

No `gvl.write` step: open a `.svar3` store over BED regions and read haplotypes or variants straight away. This is the entry point for very large cohorts (opening does not scan the cohort; the store's per-region fetch bound is computed per batch at read time).

```python
ds = gvl.Dataset.from_svar3(
    "cohort.svar3",            # or a genoray.SparseVar3
    "rois.bed",                # BED path or polars DataFrame, parsed as gvl.write's bed
    reference="ref.fa",        # required (TypeError if omitted, ValueError if None)
    samples=None,              # subset + order; default: every store sample, store order
    max_jitter=128,            # as gvl.write's max_jitter
    region_names=None,         # BED column for string region indexing
    splice_info=None,          # as Dataset.open's splice_info
    var_fields=None,           # as Dataset.open's var_fields
    # jitter=0, rng=False, deterministic=True, rc_neg=True as in Dataset.open
).with_seqs("haplotypes").with_len(2048)
```

- Byte-identical to `gvl.write(path, bed, variants="cohort.svar3", max_jitter=...)` + `Dataset.open(path, reference=...)` with the same samples (note `gvl.write` sorts samples; `from_svar3` keeps store or `samples=` order). The same `(region, sample)` cell reads identically whatever `samples=` subset or batch it is in.
- BED contig names match store contigs with or without a `chr` prefix; regions on a contig the store lacks (but the reference has) yield the reference sequence.
- `samples=` with a name the store lacks or a duplicate raises `ValueError`.
- `jitter > max_jitter`, a negative `jitter` or a negative `max_jitter` raises `ValueError` at open (as `Dataset.open` does for `jitter`).
- No tracks. Same support matrix as a written `.svar3` dataset (haplotypes plain/spliced, all output lengths, jitter, `rc_neg`, `HapOpt` GPU paths; `variants` ragged/flat with `alt`/`ilen`/`start`/`ref` and the store's INFO/FORMAT fields; flat variant windows; `annotated` raises `ValueError`).
- `ds.path` is the store path, not a dataset directory: `gvl.update`/`write_transformed_track` do not apply.
- Loaders: every `to_dataloader()` mode works — `mode=None` with any `num_workers` (fork or spawn start method), `mode="buffered"`, `mode="double_buffered"`. The `double_buffered` producer rebuilds the dataset from its picklable recipe (`ds._recipe.open(reference)`, then replays settings, output length and subset); a spawned worker unpickles the dataset and `Svar3Haps` reopens its store. Deferred/device haplotype builds need `mode=None` (`ValueError` otherwise).
- Source: `python/genvarloader/_dataset/_from_svar3.py` (`Svar3OpenRequest`), `_recipe.py` (the picklable `Svar3Recipe` used to rebuild the dataset in other processes).

## Landmark positions (`Dataset.with_landmarks`, `.svar3` only)

Where genomic coordinates (splice sites, TSSs, polyA sites, QTL positions) fall in each haplotype, returned by the same read as the haplotype.

```python
ds = ds.with_landmarks("sites")  # integer, list or array of integers column of ds.regions
ds = ds.with_landmarks(array)    # (n_regions, K) integers, rows in ds.regions order
ds = ds.with_landmarks(None)     # off
haps, pos = ds[r_idx, s_idx]     # pos: int32, (batch, ploidy, K)
```

- **Input:** 0-based coordinates on the region's contig. A column covers every region (even on a subset); an array covers the current `ds.regions`, and regions outside it get `-1`, as do masked entries of a NumPy masked array. Values are read at call time. Add a column with `ds.with_region_columns(sites=pl.Series(...))`: one row per region of the full dataset, in `ds.to_full_dataset().regions` order.
- **Output order:** `pos` is the last data output, `(haps, pos)` or `(haps, tracks, pos)`; `to_dataloader(return_indices=True)` indices come after it, and `transform` receives it as an extra argument. `HapOpt(deferred=True / device=...)` gives `(HapPayload, pos)` / `(DeviceHaps, pos)`. Works in every `to_dataloader` mode the dataset otherwise supports.
- **`pos[..., p, k]`** is the index in haplotype `p` exactly as returned (after jitter, shifts, reverse-complement). A SNP or the anchor base of an indel maps to the ALT allele's first base. It indexes haplotype-realigned tracks too (not `realign_tracks=False` tracks).
- **`-1`** means the haplotype does not have that base (deleted, outside the returned window, cut off by a shift or fixed length, or off the contig), or the row has no `k`-th landmark.
- **Limits:** unspliced, untranslated `"haplotypes"` output only; anything else raises `ValueError` naming the setting, in either order of application.

## Sparse (region, sample) pairs (`gvl.PairDataset`)

A one-dimensional dataset over a list of pairs instead of the regions x samples grid. Element `i` is `dataset[r_idx[i], s_idx[i]]`.

```python
pairs = gvl.PairDataset.from_svar3(
    "cohort.svar3",            # or a genoray.SparseVar3
    "pairs.parquet",           # polars DataFrame, or csv/tsv/txt/parquet/arrow/ipc path
    "ref.fa",
    landmarks=None,            # a pairs column of integers or lists of integers
    # max_jitter=0, jitter=0, rng=False, deterministic=True, rc_neg=True, var_fields=None as in Dataset.from_svar3
)
pairs = gvl.PairDataset(ds, r_idx, s_idx, table=None)  # over any unspliced Dataset; indices into ds

pairs[0]                       # one instance, no batch dimension; also slices, integer arrays, boolean masks
loader = pairs.to_dataloader(batch_size=64, shuffle=True, return_indices=True)
for haps, idx in loader:       # (haps, pos, idx) with landmarks
    labels = pairs.table["label"][idx.numpy()]
```

- **Table columns:** `chrom`, `chromStart`, `chromEnd`, `sample`, optional `strand` (no aliases). Row order is kept, pairs may repeat, and the whole table with any extra columns is `pairs.table`. csv/tsv/txt files read `chrom` and `sample` as strings; list landmarks need a DataFrame, parquet or arrow. Missing columns, nulls in the columns above, non-integer coordinates, `chromEnd < chromStart`, a strand other than `+`, `-` or `.`, an empty table or a sample the store lacks raise `ValueError`.
- **Regions:** rows with the same coordinates, strand and landmarks share one region of `pairs.dataset`; only the named samples are opened. `pairs.r_idx` / `pairs.s_idx` index into `pairs.dataset`.
- **Pair indices:** `to_dataloader(return_indices=True)` appends *one* array of positions in the pairs (not `Dataset`'s `(r_idx, s_idx)`), and `transform` gets it last. A `sampler` yields positions in the pairs too. Otherwise `to_dataloader` has `Dataset.to_dataloader`'s arguments, modes and restrictions, including a fresh shuffle on every `iter(loader)`.
- **Configuring:** `with_len`, `with_seqs`, `with_tracks` and `with_settings` return a new `PairDataset`. There is no `with_landmarks`: use `landmarks=`, or call `Dataset.with_landmarks` (values per region) before wrapping. Spliced datasets and `splice_info` raise `ValueError`.

## `.svar2` — the read-bound sparse variant format

`.svar2` is genoray's newer sparse columnar variant store. Pass it to `gvl.write` exactly like a `.svar`, BCF, or PGEN — `gvl.write(path, bed, variants="cohort.svar2")` or `variants=SparseVar2("cohort.svar2")`. Like `.svar`, the dataset stores a back-reference (`metadata.json` → `svar2_link`) instead of duplicating per-variant arrays, so the `.svar2` store must remain accessible at read time.

Unlike `.svar` (whose read path builds an interval search tree + a per-read dense-union over the queried window), a `.svar2`-backed dataset reconstructs via a **read-bound** path: `gvl.write` caches the var-key window for each `(region, sample, ploid)` that holds a variant, under `<dataset>/genotypes/svar2_ranges/` (sized to the dataset's *selected* samples, not the full `.svar2` cohort) — as a sparse region-CSR table, 28 bytes per non-empty window, small at cohort scale (~504 MB for the All of Us chr22 grid; see the "Common gotchas" bullet below) — and at read time gvl gathers directly off that cache and calls all-Rust kernels — **no interval-search-tree build and no dense-union rebuild per read**. `.svar2` stores are also typically smaller on disk than `.svar`, especially for large cohorts. See `docs/source/faq.md`.

`.svar2` is resolved at `Dataset.open` time in the same order as `.svar`: caller `svar2=` arg → recorded relative path → recorded absolute path → sibling `*.svar2`. `Dataset.open(path, svar2=<override>)` mirrors `svar=`. See `docs/source/format.md` ("`.svar2` resolution at open time").

**Phase-1 scope — unsupported combinations raise an error (mostly `ValueError`; `NotImplementedError` for annotated haplotypes and haplotype-realigned tracks).** `.svar2`-backed datasets support all four output modes (`haplotypes`, `variants`, `variant-windows`, and haplotype-realigned `tracks`) byte-identical to the `.svar`/union-oracle backend (a pure deletion's ALT is its anchor base, read from the reference — see below), and `with_seqs("variant-windows")` (`ref="window"`, `alt ∈ {"window", "allele"}`), flat `"variants"` output (`with_output_format("flat")` → `FlatVariants`, with the ride-along `flank_tokens` byte-identical to `.svar`), `dummy_variant`, `unphased_union` (for both `"variants"` and `"variant-windows"` output), and `var_fields`-selected store INFO/FORMAT fields (also for both `"variants"` and `"variant-windows"`; see `var_fields` under `Dataset.open` below) are all fully wired for `.svar2`. Plain haplotype output also supports splicing, `var_filter="exonic"`, and automatic reverse-complementation of negative-strand regions. The following are still not yet wired and raise a clear error instead of silently mis-computing:
- Splicing with `variants`, `variant-windows`, or haplotype-realigned tracks.
- `var_filter="exonic"` with non-haplotype output or haplotype-realigned tracks.
- `min_af` / `max_af` filtering (deprecated; raises `ValueError` on `.svar2`).
- `annotated` haplotypes (`with_seqs("annotated")`).
- `VarWindowOpt(ref="allele")` (bare-allele REF mode; blocked upstream of `.svar2` too — REF alleles aren't stored).
- Reverse-complement with haplotype-realigned tracks.
- Fixed-length (integer `output_length`) haplotype-realigned **track** output (plain haplotype output at a fixed length is fine — only the track kernel is guarded).
- `variants` / `variant-windows` output on a dataset written with `max_jitter>0` or read with `jitter>0` (the read-bound decode does not right-clip to the post-jitter window; haplotypes and tracks are unaffected and support jitter fully).
- `gvl.write(..., extend_to_length=False)` for a `.svar2` variant source (write-time; raises `NotImplementedError` — `.svar2` sources must use the default `extend_to_length=True`).

(`FlankSample` insertion-fill for tracks spanning multiple contigs in one query is now supported and byte-identical to the `.svar` backend — issue #267.)

**Pure deletions carry the anchor base on both backends.** For a pure deletion (e.g. VCF `GTA>G`), `with_seqs("variants")` gives the anchor base as ALT (`b"G"`) on `.svar` and on `.svar2` alike: `.svar2` does not store it, so gvl reads `reference[start]`, and never emits an empty deletion ALT (ragged and flat output, and the bare `alt` of `VarWindowOpt(alt="allele")`). **`.svar2` variants output therefore needs `reference=`**: `Dataset.open(path)` still opens (tracks-only use works), but `with_seqs("variants")` and indexing raise `ValueError` naming `reference=`. `start`/`ilen`, `flank_tokens`, `ref_window`, `alt_window` and reconstructed **haplotypes are byte-identical** to `.svar`. See `docs/source/faq.md`.

Symbolic/breakend variants are rejected the same as `.svar`, but for `.svar2` the rejection happens **upstream, at `.svar2` conversion time** (the store format cannot represent them) — a `.svar2` must be built from an already-filtered source; gvl cannot re-filter a materialized `.svar2` any more than it can a materialized `.svar`.

## `gvl.write` — key arguments

```python
gvl.write(
    path,
    bed,
    variants=None,
    tracks=None,
    annot_tracks=None,
    samples=None,
    max_jitter=None,
    overwrite=False,
    max_mem="4g",
    extend_to_length=True,
)
```

Notable:
- `bed`: path or polars DataFrame with `chrom, chromStart, chromEnd` (0-based). Optional `strand` (`+`/`-`/`.`) controls reverse-complement on read. Extra columns are preserved on `Dataset.regions`.
- `tracks`: a `gvl.BigWigs` (or a list of them), or a `gvl.Table`. Each must have a unique `.name`. BigWigs need a sample→path mapping (dict or table with `sample`, `path` columns; see `BigWigs.from_table`). `gvl.Table` is a core interval-track source backed by a Rust COITrees overlap engine (zero-based half-open coordinates); pass it directly as a `tracks=` or `annot_tracks=` source in `gvl.write`. A `gvl.FigWigs` (see below) is one source of **several** tracks; track names must be unique across all sources.
- `gvl.FigWigs(paths, tracks={gvl_name: figwig_name} | [names], haps={gvl_name: (name_per_ploid, ...)}, where={attr: value}, sample_attr="sample", name_attr="name")` (extra: `pip install 'genvarloader[figwig]'`): reads every figwig file's track table and keys each track by `(track[sample_attr], track[name_attr])` after the `where` filter; file names are never used. Each gvl name becomes `<path>/intervals/<name>/`. Values are read in each track's own dtype and cast to float32 only if exact (integers `|v| <= 2**24`, float64 that round-trips), else `ValueError: ... cannot be cast exactly`. `FigWigs.from_table(table, ...)` takes a `path` column (a `sample` column is only a cross-check). Also accepted by `gvl.update`.
- `annot_tracks`: `dict[str, str | Path | pl.DataFrame | pl.LazyFrame] | None` — sample-independent annotation tracks, written to `<path>/annot_intervals/<name>/`. Each value is either a path to an interval table/bigWig file, or a polars DataFrame/LazyFrame with BED-like columns (`chrom`, `chromStart`, `chromEnd`, `score`); a missing `score` column (e.g. a 4-column BED) defaults to 1. Annotation tracks are sample-independent and can be read without a per-sample variant source.
- `max_jitter`: max read-time jitter; pads stored data on both sides of every region by this many bases so `Dataset.with_settings(jitter=j)` works for any `j <= max_jitter`.
- `extend_to_length=True` keeps reading past the BED end until every haplotype is ≥ the region length (matters when deletions would shorten output); set `False` for faster writes if shorter haps are acceptable. **Not supported for a `.svar2` variant source** — `extend_to_length=False` raises `NotImplementedError` there; only BCF/PGEN/`.svar` sources may disable it.
- `samples`: which samples to include; `None` (default) takes every sample available across `variants` and all `tracks`. Either way the dataset's sample order is the **lexicographic** sort of that selection, which is not the numeric order a phenotype table usually carries (`"1000"` sorts before `"999"`). Align external tables to `Dataset.samples` by name, never by position.
- Inner-joins samples across `variants` and all `tracks`.

**Parallelism:** `gvl.write` now parallelizes over write categories. Variants are processed first (serially). Then per-sample `tracks` and `annot_tracks` run concurrently (joblib loky backend). The `max_mem` budget is divided across the concurrently-running categories.

**`max_mem` and `.svar2`:** for a `.svar2` variant source, `max_mem` bounds the genoray chunk stream `gvl.write` reads while producing the genotype range cache — ranges are produced in per-sample chunks sized to fit the budget rather than a whole contig at once. It does **not** bound the per-contig entry accumulator, which peaks at roughly 60 bytes per entry on the largest contig (see "Common gotchas" below), nor the permanent `genotypes/svar2_ranges/` cache's on-disk size, which scales with variants observed inside regions (not `regions x samples x ploidy`) and is governed by disk space (see `format.md`).

Source: `python/genvarloader/_dataset/_write.py`.

**Atomic creation:** `gvl.write` builds into a private sibling temp directory and publishes via an atomic `os.replace`. A best-effort `filelock` avoids redundant rebuilds when parallel jobs share the same destination, but correctness relies on the rename — the lock is advisory only. **Datasets do not auto-rebuild**; if the on-disk artifact is missing or corrupt, re-run `gvl.write`.

**Out-of-scope:** `genoray` `.gvi` index files and `pysam` `.fai`/`.gzi` index files are created by those libraries and are **not** covered by gvl's atomic/locked creation. Concurrent jobs that trigger index creation for those files depend on the upstream libraries' behavior.

## `gvl.update` — add tracks to an existing dataset

```python
gvl.update(
    dataset,          # str | Path | Dataset
    tracks=None,      # BigWigs | Table | FigWigs | Sequence[BigWigs | Table | FigWigs] | None
    annot_tracks=None,  # dict[str, str | Path | pl.DataFrame | pl.LazyFrame] | None
    *,
    overwrite=False,
    max_mem="4g",
) -> None
```

Adds tracks to an **existing** on-disk GVL dataset without rewriting it from scratch.

- `dataset`: path to a dataset directory, or an opened `Dataset` (its `.path` is used). A live dataset can be read during `update`; it will not observe the new track until reopened.
- `tracks`: per-sample `BigWigs`, `Table` or `FigWigs` sources (a `FigWigs` adds one track per name; each track dir is atomic and none is published until all are written, but the set is not atomic: a crash between publishes can leave some, so re-run with `overwrite=True`). The track's sample set must match the dataset's **exactly** (no missing, no extra); samples are reordered to dataset order automatically. Written to `<path>/intervals/<track>/`.
- `annot_tracks`: sample-independent sources, identical to `gvl.write`'s `annot_tracks` (path to interval table, path to bigWig, or polars DataFrame/LazyFrame with BED-like columns). Written to `<path>/annot_intervals/<name>/`.
- `overwrite=True`: replace a same-named existing track; `False` (default) raises `FileExistsError` if the name already exists.
- `max_mem`: approximate memory budget, divided across concurrently-running categories.

Each track subdirectory is published **atomically** (built into a temp sibling, then `os.replace`d into place), so a reader can never see a half-written track.

Source: `python/genvarloader/_dataset/_write.py`.

## `gvl.concat` — merge on-disk datasets

```python
gvl.concat(
    path,              # str | Path — destination directory
    datasets,          # Sequence[str | Path | Dataset] — 2+ inputs
    axis,               # "regions" | "samples"
    *,
    overwrite=False,
    max_mem="4g",       # advisory; accepted for symmetry with gvl.write
) -> None
```

Merges datasets that all share **one variant source** — the same PGEN/VCF variant table (checked
via a content fingerprint, not just backend type) or the same `.svar`/`.svar2` store; merging
datasets built from different variant sources raises `ValueError`. Requires at least two inputs.

- `axis="regions"`: inputs must have **identical samples in identical order**; their regions are
  concatenated (sorted by contig/position) into the output.
- `axis="samples"`: inputs must have **identical regions** and **disjoint sample sets**; their
  samples are merged into sorted order.

Both axes merge per-sample tracks and annotation tracks alongside the genotypes. Supported
backends: PGEN/VCF, `.svar`, `.svar2`. For a PGEN/VCF source, `variants.arrow` is hardlinked from
the first input and a fingerprint is recorded on the merged `metadata.json`; `Dataset.open`
re-verifies it, so an out-of-band rewrite of the variant index raises instead of silently
misresolving.

**Cost:** `gvl.concat` streams bytes rather than re-deriving anything, so its cost tracks I/O, not
compute — it moves roughly the full size of the merged dataset. Planning is streaming — memory
scales with regions plus samples, not their product — so the resident cost is the merged offsets
array (one int64 per merged `(region, sample[, ploid])` slot) plus the inputs' own offsets arrays
(together roughly twice that figure, since the inputs partition the merged grid), not the merge
plan. Only worth it against the alternative of re-extracting genotypes from scratch, not as a
routine step. See "Merging datasets" in `docs/source/write.md` for the full cost discussion and the
`genoray.SparseVar2.concat` store-level alternative for contig-sharded `.svar2` workflows.

Source: `python/genvarloader/_dataset/_concat.py`, `_concat_validate.py`.

## `Dataset.open` — key arguments

```python
gvl.Dataset.open(
    path, reference=None, jitter=0, rng=None,
    deterministic=True, rc_neg=True,
    min_af=None, max_af=None,           # DEPRECATED; needs a cached AF column (.svar cache_afs(), or VCF/BCF with INFO/AF); RuntimeError w/o one, ValueError on .svar2/.svar3
    region_names=None,
    splice_info=None,                    # see "Spliced haplotypes"
    var_filter=None,                     # None | "exonic"
    var_fields=None,                     # list[str] | None — see below
    *, svar=None, svar2=None, svar3=None,
)
```

Without `reference=`, a genotypes-only dataset opens with the **`"variants"`** view by default (yielding `RaggedVariants`) — `Dataset.open(path)` just works, no `with_seqs` needed. (Not for a `.svar2` or `.svar3` source: their variants output reads deletion anchor bases (and, for `.svar3`, REF alleles) from the reference, so `with_seqs("variants")` and indexing without a reference raise `ValueError`; pass `reference=`.) The `"haplotypes"`, `"annotated"`, and `"reference"` views all require a reference; requesting one via `with_seqs` on a reference-less dataset raises a clear `ValueError`. `svar=` overrides the recorded SVAR location; `svar2=` and `svar3=` mirror it for a `.svar2`- or `.svar3`-backed dataset.

**`with_settings(dummy_variant=...)`** — inserts a `gvl.DummyVariant` into every **empty** `(region, sample, ploid)` variant group so that every group has at least one variant. Only fills groups that are empty; non-empty groups are unchanged. Valid for both `"variants"` and `"variant-windows"` output kinds; indexing raises `ValueError` if `dummy_variant` is set and the output kind is any other kind (`"haplotypes"`, `"annotated"`, `"reference"`, or no seqs) — the check is order-independent with `with_seqs`. `False` disables dummy padding; `None` (default) leaves the current setting unchanged. Setting `dummy_variant=False` when the output is an unsupported kind is a harmless no-op.

For **token outputs** (ride-along `FlatVariants.flank_tokens` and `"variant-windows"` fields `ref_window`/`alt_window`/bare `ref`/`alt`), each empty group's dummy entry is filled entirely with the configured `unknown_token` (the user-supplied integer that out-of-alphabet bytes map to — alphabet-agnostic, so `N` for DNA/RNA, `X` for amino acids tokenize to it). The `DummyVariant.ref`/`.alt` bytes only determine the dummy allele's byte-length, not the token value. Fill lengths per empty `(region, sample, ploid)` group: ride-along `flank_tokens` → `2·flank_length` unknown tokens; `ref_window`/`alt_window` → `2·flank_length + len(dummy allele)` unknown tokens; bare `ref`/`alt` → `len(dummy allele)` unknown tokens. (Default `b"N"` allele → length 1.)

Scalar fields (`start`/`ilen`/`dosage`/`info[...]`) are still filled from `DummyVariant` values as before. The dummy fill applies before reverse-complementing on the `"variants"`-output alleles only, so a non-`b"N"` dummy allele is reverse-complemented on negative-strand regions like any real allele — the default `b"N"` is rc-invariant. Flank tokens and the variant-window token buffers are reference-oriented and are NOT RC'd.

**`with_settings(unphased_union=...)`** — fold the stored diploid haplotypes onto a single haploid sequence: the union of called ALTs per `(region, sample)`. When `True`, `ds.ploidy` reports `1` (instead of the stored `2`); `n_variants(...)` reports a single ploidy slot (shape `(..., 1)`), with counts equal to the naive per-haplotype sum (a hom call appears twice — once per haplotype — with no dedup). `"variants"` and `"variant-windows"` output decode at ploidy `1`; ALT occurrences are concatenated across haplotypes with no sort and no dedup. Phase is discarded — intended for haploid somatic modeling of unphased somatic calls. Requires a dataset with genotypes (raises `ValueError` on reference-only datasets). Incompatible with `"haplotypes"` / `"annotated"` output — `with_seqs("haplotypes")` or `with_seqs("annotated")` (or setting this flag while one of those is the active output kind) raises `ValueError`. See issue #222.

**Format validation:** `Dataset.open` validates the dataset's `format_version` and structural integrity (file presence + sizes). A corrupt dataset raises a `ValueError` instructing regeneration with `gvl.write`. Datasets do **not** auto-rebuild.

**Format version gate (3.0):** the current on-disk format is **3.0.0**, which stores each track's intervals in a compact lossless encoding (`encoding.json`, `rows.npy`, `anchors.npy`, `gaps.bin`, `lengths.bin`, `values.bin`; about 3 to 4 bytes per interval instead of 12, values bit-identical; BigWig tracks also store intervals shared by overlapping regions only once per sample, clipped on read via `bounds.npy`; see `docs/source/format.md`). Format **2.0** datasets still open unchanged; `gvl.migrate(path)` re-encodes their tracks in place, and adding tracks with `gvl.update` also upgrades them to 3.0. Opening a dataset written by genvarloader **< 2.0** (or any unversioned dataset) raises a `ValueError` whose message points at `gvl.migrate(path)`; a dataset written by a *newer* major raises a `ValueError` telling you to upgrade genvarloader (so genvarloader versions before 3.0 support refuse 3.0 datasets). `gvl.migrate` is streaming (peak extra disk is one track's interval store), idempotent, and crash-safe (each track's `encoding.json` lands only after its encoded files are complete; metadata is bumped last). It converts the track-interval storage only; genotypes, regions, and reference are untouched.

- **`var_fields: list[str] | None`** — Variant fields to include on `RaggedVariants` output. Defaults to the minimum useful set `["alt", "ilen", "start"]`. Pass additional names (e.g. `"ref"`, `"dosage"`, or any numeric info column in the source variants table) to load them eagerly at open time. Must be a subset of `Dataset.available_var_fields`. Can be reconfigured later via `Dataset.with_settings(var_fields=...)`, which lazily loads any newly-requested columns. `"dosage"` must be requested explicitly — it is *not* added automatically even when `dosages.npy` exists on disk. Beyond the built-ins (`alt`, `start`, `ref`, `ilen`, `dosage`) and per-variant INFO columns, a genoray `.svar` may register arbitrary per-call (`Number=G`) FORMAT fields in `<svar>/metadata.json["fields"]`; these appear in `Dataset.available_var_fields` and can be requested via `Dataset.open(..., var_fields=[...])` or `with_settings(var_fields=[...])`. Each surfaces in `variants`, `variant-windows`, and `flat` outputs as a per-call ragged field aligned with the genotypes. A FORMAT field shadows a same-named INFO column.

  **On `.svar2`**, `available_var_fields` is `["alt", "ilen", "start", "ref"]` plus whatever store fields the
  `.svar2` was written with — `"ref"` is read from the reference (`reference[start : start + 1 + max(-ilen, 0)]`),
  so like all `.svar2` variants output it needs `reference=` (`ValueError` naming `reference=` otherwise);
  **`"dosage"` is not an available field for a `.svar2` source and requesting it raises**. Beyond that, `var_fields`
  additionally exposes the store's own scalar-numeric INFO/FORMAT fields — whichever ones the `.svar2` was written with via `genoray.SparseVar2.from_vcf(info_fields=[...], format_fields=[...])` (bare `str` names also work there). Only scalar-numeric fields can exist in a `.svar2` store at all — INFO/FORMAT `Type=Integer`/`Float` with `Number=1` or `Number=A`, plus INFO `Type=Flag` (stored as bool); anything else is rejected by genoray at write time and never reaches gvl. `gvl` only *reads* whatever the store already carries — it cannot add fields, and re-requesting a field the store doesn't have raises (it isn't in `available_var_fields`). `Dataset.available_var_fields` advertises each store field's key, sourced from `genoray.SparseVar2.available_fields`: the bare field name when it's unique across the store's INFO/FORMAT namespace, else `"INFO/<name>"` / `"FORMAT/<name>"`. A builtin name (`alt`/`start`/`ref`/`ilen`/`dosage`) always wins — a store field that happens to be named e.g. `alt` is never advertised and cannot shadow the builtin. Values keep the store's dtype exactly, with no widening (an `i32` field decodes `int32`, an `f32` field `float32`), and a VCF-missing entry carries the store's stored default verbatim (`NaN` for a float field declared with no default). Both entry points route to the same svar2 reconstructor: `gvl.Dataset.open(path, reference=..., var_fields=[...])` and `ds.with_seqs("variants")`/`.with_settings(var_fields=[...])`. Supported on both output modes: `"variants"` (the field appears on the returned `RaggedVariants`, e.g. `rv["AF"]`, sharing `alt`/`start`/`ilen`'s variant offsets) and `"variant-windows"` (the field appears in `win.fields["AF"]` alongside `start`/`ilen`). A FORMAT field's value is the value for the sample that row belongs to (not sample 0). Empty `(region, sample, ploid)` groups fill each store field via the same `DummyVariant.info[<key>]` mechanism as any other scalar field (see `with_settings(dummy_variant=...)` above): the user-supplied value if given, else `NaN` for a float column or `0` for an integer column.

  **On `.svar3`**, `available_var_fields` is `["alt", "ilen", "start", "ref"]` (`ref` read from the
  reference) followed by the store's INFO/FORMAT fields, in store order. Those exist only if the store
  was converted with them (`genoray.SparseVar3.from_vcf(..., info_fields=[...], format_fields=[...])`),
  so check `ds.available_var_fields`; there is no `dosage` builtin (use the FORMAT field, e.g. `DS`).
  Keys are the bare name, or `"INFO/<name>"` / `"FORMAT/<name>"` when a name is stored as both (or is a
  builtin name); the bare name of such a field raises `ValueError` listing the available fields.
  Values keep the stored dtype (genoray narrows `Integer` to the smallest dtype holding the values, e.g.
  `uint16`); a missing FORMAT value is the dtype's sentinel (`NaN` for floats) or the field's default,
  exactly as `SparseVar3.decode`. `"variants"` output and variant windows. A
  repeated name is emitted once. `Dataset.open(..., var_fields=...)`, `Dataset.from_svar3(...,
  var_fields=...)` and `with_settings(var_fields=...)` all validate the same way; `"ref"` on a
  dataset opened without `reference=` raises `ValueError` naming `reference=`.

## Output modes — `with_seqs` × `with_tracks`

`with_seqs(kind)` selects the sequence output channel:

| `kind`              | Returns                                    | Use when                                          |
|---------------------|--------------------------------------------|---------------------------------------------------|
| `"reference"`       | Reference sequence (`S1`)                  | Baseline / no personalization                     |
| `"haplotypes"`      | Personalized haplotypes with indels (`S1`); plus `pos` with `with_landmarks` (`.svar3`) | Standard variant-aware modeling                   |
| `"annotated"`       | `AnnotatedHaps` (haps + var_idxs + ref_coords) | Need to map back to variants/ref coords      |
| `"variants"`        | `RaggedVariants` (variants only, no seq)   | Variant-centric tasks                             |
| `"variant-windows"` | `FlatVariantWindows` (per-allele window/allele token buffers; flat mode only) | Tokenized model input around each variant |
| `None`              | No sequences                               | Tracks-only datasets                              |

`"variant-windows"` is selected by passing a `VarWindowOpt` as the kind (`with_seqs(gvl.VarWindowOpt(...))`) and needs `with_output_format("flat")` and a reference genome. It does **not** inherit flank settings from a `VariantsOpt`. The older `with_seqs("variant-windows", opt)` form still works but emits a `DeprecationWarning`.

**Output options are the kind.** `with_seqs` takes a string (defaults) or a typed option object that both selects the kind and carries its settings, so a setting can never be attached to an output it does not apply to: `gvl.HapOpt(...)` → `"haplotypes"`, `gvl.VariantsOpt(...)` → `"variants"` with ride-along `flank_tokens`, `gvl.VarWindowOpt(...)` → `"variant-windows"`. Each has `device: str | None` and `deferred: bool` (`deferred=True` with a device → `ValueError` at construction). A `with_seqs` call without a `VariantsOpt` turns any deferred/device flank-token build off (the flank settings stay); without a `HapOpt`, the haplotype build resets to `HapOpt()`.

`variant-windows` may be combined with tracks when `with_settings(realign_tracks=False)` is set; the returned tracks/intervals are reference-coordinate (as-is). Float tracks come back as `FlatRagged`, interval tracks as `FlatIntervals`.

`with_tracks(tracks=..., kind=...)` selects tracks:
- `tracks`: `None` (default), `False` (disable), a single name, or a list of names.
- `kind`: `"tracks"` (re-aligned numeric values) or `"intervals"` (raw interval representation).

Track **re-alignment** to haplotype coordinates is controlled by `with_settings(realign_tracks=True)` (default). Set `realign_tracks=False` for reference-coordinate ("as-is") tracks. `realign_tracks=False` is **required** for `kind="intervals"` with any variant-aware seq mode, and for `variant-windows` + tracks. `with_insertion_fill` requires `realign_tracks=True`.

**`with_settings(parallel=...)`** — parallelism policy for this dataset's reads. `True` forces the Rust kernels multithreaded, `False` forces them serial, `"auto"` (default) decides per batch from the output size. An explicit `True`/`False` **overrides** the deprecated `GVL_FORCE_PARALLEL` environment variable (still honoured for one release, with a `DeprecationWarning`; use `parallel=True` instead) — precedence is *explicit setting > environment > size gate* — so a script's parallelism can be read off the script rather than depending on ambient state. `"auto"` still defers to the environment, so datasets that never set it behave as before. The setting is per-dataset and travels with it into dataloader worker processes, except that in a **forked** process (e.g. a fork-start `to_dataloader(num_workers>0)` worker) gvl's Rust kernels, SVAR3 reads, and sequence padding/reverse-complement run serially, whatever the setting: rayon's pool does not survive a fork. genoray's SVAR2 batch gather (large batches) and seqpro's ragged `concatenate`/`to_packed` (>4 MB) can still go parallel there; `num_workers=0` is the always-safe choice. It governs *whether* to parallelize, not thread count: the worker count is fixed at import from `GVL_NUM_THREADS` because rayon reads it at global-pool init, so it cannot vary per dataset. See issue #352.

`with_len(L)` controls output shape:
- `"ragged"` (default): returns `gvl.Ragged` (variable length per item).
- `"variable"`: NumPy array right-padded to the batch's longest item (`N` for seqs, `0` for tracks).
- integer `L`: fixed length; jitter/random shift/truncate/pad-with-more-personalized-data combine to meet `L`. Must satisfy `L + 2·jitter ≤ min(region_length) + 2·max_jitter`.

Returns either a `RaggedDataset` or `ArrayDataset` (frozen dataclass views) based on `with_len`. See `docs/source/dataset.md` for diagrams.

`with_output_format(fmt)` selects the container type returned by eager indexing:

| `fmt`      | Container types returned                                                   | Default? |
|------------|----------------------------------------------------------------------------|----------|
| `"ragged"` | `Ragged` / `RaggedVariants` / `RaggedAnnotatedHaps` (all `seqpro._core.Ragged`-backed) | Yes |
| `"flat"`   | Pure-numpy `FlatRagged` / `FlatVariants` / `FlatAnnotatedHaps` / `FlatIntervals` | No       |

In `"flat"` mode the hot path is zero-awkward; the returned containers carry `.data` (flat numpy array) and `.offsets` (int64). Every flat type has `.to_ragged()` back to its `_core.Ragged`-backed form. Densification escape hatches vary by type: `FlatRagged` has `.to_fixed(length)` and `.to_padded(pad_value)`; `FlatAnnotatedHaps` has `.to_fixed(length)` and `.to_padded()` (no arg — uses per-field pad defaults); `FlatVariants`/`FlatAlleles` expose only `.to_ragged()` (plus `.reshape`/`.squeeze`).

```python
ds_flat = ds.with_output_format("flat")
result = ds_flat[0:8, :]   # FlatRagged or FlatAnnotatedHaps or FlatVariants
# direct tensorization — no awkward round-trip
import torch
t = torch.from_numpy(result.data)
# or convert back
ragged = result.to_ragged()
```

`with_output_format` is orthogonal to and composes with `with_len` and `subset_to`.

**Scope note:** In `"flat"` mode, `kind="intervals"` tracks return `FlatIntervals` (`.to_ragged()` → `RaggedIntervals`; fields `.starts`/`.ends`/`.values` are each a `FlatRagged`). Float (numeric) tracks return `FlatRagged` in flat mode. Seqs/haplotypes/annotated-haps/reference and variants outputs are also flattened as before.

**Flat variants extras — ride-along flank tokens and variant windows:**

```python
import seqpro as sp
import genvarloader as gvl

# Both paths need tracks disabled — the flat variants/windows channel is not
# produced when tracks are active (see gotchas).

# (a) ride-along flank tokens on the "variants" output
fv = (ds.with_tracks(False).with_output_format("flat")
        .with_seqs(gvl.VariantsOpt(flank_length=128, token_alphabet=sp.DNA.alphabet,
                                   unknown_token=len(sp.DNA))))[0:8]
fv.flank_tokens          # FlatRagged, shape (b, p, ~v, 2*128), or None if not configured

# (b) per-allele windows: ref as a flanked window, alt as a bare tokenized allele
fw = (ds.with_tracks(False).with_output_format("flat")
        .with_seqs(gvl.VarWindowOpt(flank_length=128, token_alphabet=sp.DNA.alphabet,
                                    unknown_token=len(sp.DNA), ref="window", alt="allele")))[0:8]
fw.ref_window            # flanked ref window tokens (two-level token buffer)
fw.alt                   # bare alt allele tokens (no flanks); fw.alt_window is None
fw.ref_window.shape      # the window buffer's own shape: (b, p, ~v, ~len)
```

**Ride-along `FlatVariants.flank_tokens`** (`with_seqs(gvl.VariantsOpt(flank_length=L, token_alphabet=..., unknown_token=..., flank_source="reference", device=None, deferred=False))`; the old `with_settings(flank_length=, token_alphabet=, unknown_token=, flank_source=)` kwargs still work but emit a `DeprecationWarning`): appends a `FlatRagged` of shape `(b, p, ~v, 2L)` to the returned `FlatVariants`. Per variant the buffer holds `[flank5 | flank3]` reference-context tokens (default; see `flank_source` below) (each `L` long). Coordinate rule: `flank5 = [start-L, start)`, `flank3 = [end, end+L)` where `end = start - min(ilen, 0) + 1`. `token_alphabet` (`str`, `bytes`, or `seqpro.NucleotideAlphabet` — e.g. `sp.alphabets.DNA` / `sp.DNA.alphabet`; normalized to `bytes` when the option is built) and `unknown_token` (int) together build a 256-entry byte→token LUT (seqpro-style): each alphabet byte → its 0-based index; every other byte (including `N` and out-of-bounds padding) → `unknown_token`. `flank_length=0` disables. Token dtype is `uint8` when max token id ≤ 255, else `int32`; offsets are `int64`. When `with_settings(dummy_variant=...)` is set, each empty `(region, sample, ploid)` group's `flank_tokens` row is a `2L`-long run of `unknown_token`.

**Haplotype ("personalized") flanks: `flank_source="haplotype"`** (on `VariantsOpt(...)` for the ride-along, or on `VarWindowOpt(...)` for windows; default `"reference"`). Flanks come from the haplotype that carries each variant instead of the reference, so neighbouring ALTs on the same haplotype appear in them. `flank5` is the `L` haplotype bases before the variant and `flank3` the `L` after its ALT. For windows, `alt_window` = the haplotype around the variant (`flank5 · ALT · flank3`) and `ref_window` = `flank5 · REF · flank3` (same haplotype context, focal variant reverted). It follows reconstruction semantics: greedy left-to-right, and a variant overlapping an earlier applied one is not on the haplotype; its flanks are the haplotype around its reference position. Flanks only see the variants in the query region; bases past the region come from the reference. Incompatible with `unphased_union=True` (raises `ValueError`). Cost is close to reference flanks: kernel benchmarks put it at 0.94–1.7× their time (the extra work is a short per-row haplotype buffer).

**`VarWindowOpt` / `FlatVariantWindows`** (`with_seqs(opt)`): each variant gets a fixed-length token buffer in two modes selected independently for ref and alt via `VarWindowOpt.ref` / `VarWindowOpt.alt` ∈ `{"window", "allele"}`:
- `"window"`: flanked + tokenized — ref-window = tokenized `[start-L, end+L)` reference read; alt-window = tokenized `flank5 · alt-allele · flank3` assembly.
- `"allele"`: the bare tokenized allele (ref or alt bases) with no flanks.

`FlatVariantWindows` sets exactly one of `.ref_window` / `.ref` (the other is `None`) and one of `.alt_window` / `.alt` (the other is `None`). `.fields` is a dict of scalar `FlatRagged` (`start`/`ilen`/`dosage`/info; raw byte alleles are dropped). Flanks and windows are **reference-oriented** — NOT reverse-complemented even when `rc_neg=True`. Splicing is not supported with `"variant-windows"`. When `with_settings(dummy_variant=...)` is set, each empty `(region, sample, ploid)` group is padded with one all-`unknown_token` entry: length `2·flank_length + len(dummy allele)` tokens for `ref_window`/`alt_window` (`"window"` mode), or `len(dummy allele)` tokens for bare `ref`/`alt` (`"allele"` mode).

## GPU variant windows

Optional (`pip install genvarloader[gpu]`: torch>=2, triton>=3; `import genvarloader` never imports them). Variant windows and ride-along flank tokens are built on a GPU from a 2-bit packed reference, byte-identical to the CPU path.

- `VarWindowOpt(deferred=True)` / `VariantsOpt(deferred=True)`: `ds[...]` returns a picklable CPU `gvl.WindowPayload` (needs neither torch nor triton). Flank-token deferral applies only when `flank_length` is non-zero; otherwise output is eager.
- `VarWindowOpt(device="cuda:0")` / `VariantsOpt(device="cuda:0")`: `ds[...]` builds on the device and returns device-backed outputs. `deferred=True` with a `device` → `ValueError`. The old `VarWindowOpt(build=...)` field and `with_settings(flank_build=/flank_device=)` kwargs are gone (`TypeError`).
- Raises `ValueError`: deferred/device with `flank_source="haplotype"` (at construction), with tracks, on `.svar2`, with `to_dataloader(mode="buffered"|"double_buffered")`, or with `with_output_format("ragged")` (at indexing).
- `payload.to_device(gpu_ref)` == `gvl.build_windows(payload, gpu_ref)`; `gpu_ref = gvl.GpuReference.from_reference(ds.reference, "cuda:0")` (~0.8 GB device for hg38; packed cache `twobit-v1.npz` next to the `.gvlfa` cache).
- `ds.to_dataloader(device="cuda:0")` returns a DataLoader-like iterable; workers build CPU payloads (a user `transform` receives `WindowPayload`, not tensors) and the main-process iterator converts them (payloads inside tuple/namedtuple/list/dict batches too).
- Batched indexing `ds[r_idxs, s_idxs]` returns ONE `WindowPayload` per batch: with a plain torch `DataLoader` use `batch_size=None` + `sampler=td.BatchSampler(...)` over `ds.to_torch_dataset(False, None)` (or a custom `collate_fn`), then `payload.to_device(gpu_ref)` in the main process.
- Without the extra, any device request (`VarWindowOpt(device=)`, `VariantsOpt(device=)`, `HapOpt(device=)`, `to_dataloader(device=)`, `GpuReference.from_reference`, `to_device`/`build_windows`) raises `ImportError` naming `genvarloader[gpu]` at setting time; `deferred=True` alone does not.
- When it pays off: batches of a few thousand+ variants (~1.1x end-to-end at ~4k variants / `flank_length=16`, ~2.4x at 128; 1.6x / 4.3x at ~15k), more so with large `flank_length`. At ~hundreds of variants per batch it is still slower end-to-end (~0.7x at L=16, ~0.9x at L=128; fixed ~0.14–0.27 ms host cost per batch). Numbers: `experiments/bench_gpu_windows/README.md`.
- `aa, aa_offsets = gvl.translate_on_device(seqs, offsets, truncate_stop=False)`: DNA -> protein on the input CUDA device (CPU raises `ValueError` unless `TRITON_INTERPRET=1`; 1-D `uint8` ASCII `seqs`, 1-D `int64` `offsets` of `n_rows + 1`, non-decreasing and within `seqs`, unchecked; returns `uint8` ASCII amino acids + `int64` offsets starting at 0). Byte-identical to `seqpro.AA.translate(unknown="X")` on rows trimmed to a multiple of 3: partial trailing codons are floored (dropped), standard table only, case-insensitive, any codon with a non-`ACGTacgt` byte -> `X`; `truncate_stop=True` keeps up to and including the first `*`.

```python
opt = gvl.VarWindowOpt(flank_length=128, token_alphabet=b"ACGT", unknown_token=4, deferred=True)
ds = ds.with_output_format("flat").with_seqs(opt)
gpu_ref = gvl.GpuReference.from_reference(ds.reference, "cuda:0")
for payload in ds.to_dataloader(batch_size=32, num_workers=4):
    win = payload.to_device(gpu_ref)
```

## GPU haplotypes (`.svar3` only)

Same `gpu` extra. For `with_seqs("haplotypes")` on an SVAR3-backed dataset, the CPU plans each haplotype as copy segments (REF run / ALT allele / pad) into a picklable `gvl.HapPayload` and a Triton kernel gathers the bytes from the `GpuReference`. Byte-identical to CPU `ds[...]` for `"ragged"`, `"variable"` and fixed lengths, jitter, `deterministic` (same RNG draw for the same seed), `rc_neg`, and spliced datasets.

- `with_seqs(gvl.HapOpt(deferred=True))`: `ds[...]` returns a `gvl.HapPayload` (numpy only; picklable). `payload.to_device(gpu_ref)` == `gvl.build_haplotypes(payload, gpu_ref)` → `gvl.DeviceHaps`.
- With `with_landmarks`, both return a tuple with `pos` last: `(HapPayload, pos)` / `(DeviceHaps, pos)`.
- `with_seqs(gvl.HapOpt(device="cuda:0"))`: `ds[...]` returns `gvl.DeviceHaps` directly. `ds.to_dataloader(device="cuda:0")` on a haplotype SVAR3 dataset yields `DeviceHaps` (workers build `HapPayload`s; a `transform` receives the payload).
- `DeviceHaps`: `.data` uint8 torch tensor, `.shape` = outer shape of the CPU output (e.g. `(b, ploidy)`), `.offsets` int64 (one per sequence, `prod(shape) + 1` entries; spliced: one whole spliced haplotype per (transcript, sample, ploid)) for ragged output, or `None` with `.data` shaped `(*shape, L)` for fixed / `"variable"` (right-padded with `N`, like CPU).
- `gvl.HapOpt(device=None, deferred=False, translate=False)` is a frozen dataclass that selects `"haplotypes"` output; `with_seqs("haplotypes")` == `with_seqs(gvl.HapOpt())` and turns any device/deferred build off (so does any other output kind). `HapOpt(device=..., deferred=True)` → `ValueError`. `device` is stored as `str` (accepts `torch.device`) and raises `ImportError` without the `gpu` extra. The old `with_settings(hap_build=/hap_device=/hap_translate=)` kwargs are gone (`TypeError`).
- `HapOpt(translate=True)` (with `device=` or `deferred=True`, else `ValueError` at construction: the CPU path does not translate): the device build translates each spliced haplotype to protein (standard code, `truncate_stop=False`: trailing partial codon dropped, stops `*` kept in place, non-`ACGTacgt` codons `X`; equals `seqpro.AA.translate(unknown="X")` on the CPU spliced hap trimmed to a multiple of 3). Output is still `DeviceHaps`: `.data` uint8 amino acids, `.offsets` int64 aa offsets, one per (transcript, sample, ploid) haplotype (`prod(shape) + 1`, row-major over `.shape`), `.shape` unchanged. Real protein only with CDS splice regions (e.g. `gvl.get_splice_bed`; UTR exons shift the frame) and `rc_neg=True` (default). Works with `HapOpt(device=...)`, `HapOpt(deferred=True)` (`HapPayload.translate` is set; `to_device`/`build_haplotypes` translate) and `to_dataloader(device=)` over a deferred dataset. Needs SVAR3 + splice map + `with_len("ragged")`, else `ValueError` naming the missing piece (from `with_seqs`, `with_settings(splice_info=False)` or `with_len`). `with_seqs("haplotypes")` turns it off.
- Raises: a non-default `HapOpt` on `.svar`/`.svar2` → `ValueError` from `with_seqs` (naming the backend and `genoray.SparseVar3.from_svar1`/`from_svar2`/`from_vcf`); tracks → `ValueError`; `to_dataloader(mode="buffered"|"double_buffered")` → `ValueError`; `HapOpt(device=...)` indexed inside a DataLoader worker → `RuntimeError`. A `token_alphabet` does not tokenize haplotypes (bytes, as on CPU).
- When it pays off: larger batches of long windows. At L=524,288, vs CPU DataLoader + unpinned `.to("cuda")`, against the best of W=4/8 CPU workers: ~1.1x at 2 cells/batch, ~2.2x at 8, ~2.5x at 16; below the 3x design target. Numbers: `experiments/bench_gpu_haplotypes/README.md`.

```python
ds = gvl.Dataset.open("cohort.gvl", reference="hg38.fa").with_seqs("haplotypes").with_len(2048)
for haps in ds.to_dataloader(batch_size=32, num_workers=4, device="cuda:0"):
    haps.data  # (32, 2, 2048) uint8 on cuda:0
```

## Track insertion fill (only when haps + tracks together)

Indels make track length differ from reference length. `Dataset.with_insertion_fill(fill)` controls what gets written into inserted positions. Only valid when the dataset returns **both** haplotypes and tracks — pure-ref and pure-hap datasets ignore it (raises if attempted).

| Strategy                       | Behavior                                                              |
|--------------------------------|-----------------------------------------------------------------------|
| `gvl.Repeat5p()` *(default)*   | Repeat the value at variant POS across the insertion.                 |
| `gvl.Repeat5pNormalized()`     | Repeat `track[POS] / (insertion_len + 1)`. Preserves sum.             |
| `gvl.Constant(value=nan)`      | Constant value (default NaN) across the insertion.                    |
| `gvl.FlankSample(flank_width=5)` | Resample with replacement from a 2·flank_width+1 window around POS. |
| `gvl.Interpolate(order=1)`     | Polynomial interp (order 1/2/3) between flanking reference values.    |

Pass a single strategy (applies to every track) or a `dict[track_name, strategy]` (missing tracks fall back to `Repeat5p`). Source: `python/genvarloader/_dataset/_insertion_fill.py`.

**`FlankSample` reproducibility is batching-dependent.** Its RNG mixes `base_seed` with the batch-local query index, so output is reproducible for a fixed batching configuration (same `batch_size` and index order) but **not** across different `batch_size` values, nor equal to single-cell `ds[r, s]` (always query index 0). This holds for written and streaming datasets alike; don't expect byte-parity across batch sizes.

## Spliced haplotypes

Splicing is opt-in at `Dataset.open` (or via `with_settings`). It groups the BED rows for one transcript and concatenates exon-level sequences/tracks per sample.

```python
splice_bed = gvl.get_splice_bed("annotation.gtf", transcript_support_level="1")
gvl.write(path="splice.gvl", bed=splice_bed, variants="normed.svar")

sds = gvl.Dataset.open(
    "splice.gvl",
    reference="ref.fa",
    splice_info=("transcript_id", "exon_number"),  # tuple = (group_col, order_col)
    var_filter="exonic",  # optional: drop intronic variants
)
```

`splice_info` accepts:
- a column name string (single grouping column, order inferred from BED row order), or
- a `(group_col, order_col)` tuple (explicit ordering, e.g. exon number).

`get_splice_bed` does GTF→BED with TSL filtering and an optional "CDS length multiple of 3" filter. To roll your own splice BED, just include `transcript_id` (or any grouping column) and `exon_number` columns on the BED. See `docs/source/splicing.ipynb`.

### RefDataset splicing

`gvl.RefDataset` accepts the same `splice_info` argument as `Dataset.open`. Pass either a transcript-ID column name (rows already in splice order) or a `(group_col, sort_col)` tuple to reorder exons. `with_settings(splice_info=False)` disables splicing on an existing `RefDataset`; pass a new value to re-enable. Splicing requires `output_length` in `{"ragged", "variable"}`, `jitter=0`, and `deterministic=True`. `subset_to(transcript_ids)` works the same as for `Dataset`.

```python
ref = gvl.Reference.from_path("hg38.fa.bgz")
bed = gvl.get_splice_bed("annotations.gtf")
ref_ds = gvl.RefDataset(ref, bed, splice_info="transcript_id")
seqs = ref_ds[:]  # Ragged[S1], one row per transcript
```

## Alternative splicing haplotypes (`with_alt_splicing` & `genvarloader.splicing`)

Dynamically reconstruct alternatively spliced haplotype sequences (dominant `k=1` or top-$k$ weighted `SplicedIsoforms`) on `Dataset` and `RefDataset` from any splicing predictor or precomputed source:

```python
import genvarloader as gvl

# Chain onto an unspliced Dataset (or RefDataset)
alt_ds = ds.with_alt_splicing(
    gtf_bed,                      # exon-level BED/DataFrame (or None to clear)
    predictions,                  # SplicePredictor, SplicePredictionSource, or Path
    condition=None,               # str, Sequence[str], or None for all conditions
    top_k=1,                      # 1 -> Ragged/FlatRagged; >1 -> SplicedIsoforms
    decoder=None,                 # defaults to gvl.ViterbiDecoder()
    transcript_col="transcript_id",
    exon_order_col="exon_number",
    region_id_col=None,
)
```

- **Path auto-dispatch:** `.svar3` → `Svar3SpliceSource`, `.vcf`/`.vcf.gz`/`.bcf` → `from_vcf`, `.spliceai2` → `from_spliceai2_tsv`, `.zarr` → `from_zarr`. For generic Parquet/TSV/CSV tables, pass `gvl.splicing.from_table(path, kind=..., metadata=...)` explicitly.
- **Lazy exports:** top-level `gvl.splicing`, `gvl.SplicedIsoforms`, `gvl.ViterbiDecoder`, `gvl.Svar3SpliceSource`; all optional predictor adapters (`GeneRegSplicePredictor`, `SpliceAI2Predictor`, `OpenSpliceAIPredictor`, `PangolinPredictor`, `MaxEntScanPredictor`) are lazy-imported under `genvarloader.splicing`.
- **Guards:** incompatible with static `splice_info`, active tracks, fixed integer `output_length`, `jitter > 0`, `deterministic=False`, `HapOpt(device=...)`/`HapOpt(deferred=True)`, and `to_dataloader(mode="double_buffered")`.
- **Narrow BED flanks (SVAR1/2):** outer flanks extending past the BED row are padded from `ds.reference` (with N-padding past contig bounds) and emit a one-time `UserWarning`.

## Site-only variants (e.g. ClinVar)

Use `gvl.sites_vcf_to_table(vcf)` → `pl.DataFrame` (bi-allelic SNPs only), then wrap an `ArrayDataset[AnnotatedHaps, ...]` with `gvl.DatasetWithSites(ds, sites, max_variants_per_region=1)`. Returns `(wt_haps, mut_haps, flags[, tracks])`; flags encode applied / deleted-overlap / already-existing. See `_variants/_sitesonly.py`.

## Prefetching dataloader (`mode=...` on `to_dataloader`)

`Dataset.to_dataloader()` accepts an optional `mode` to coarsen fetching: gvl's throughput scales with fetch size (internal multithreading amortizes overhead), so one big `dataset[r_idx, s_idx]` call sliced into mini-batches outperforms many small per-batch calls.

```python
loader = ds.to_dataloader(
    batch_size=32,
    mode="double_buffered",   # or "buffered", or None
    buffer_bytes=2 * 1024**3, # limits chunk output, not peak RAM; split across 2 slots in double mode
    copy=True,                # zero-copy opt-out (default True = safe)
    heartbeat_seconds=60.0,   # double_buffered: max wait per chunk before liveness check
)
```

Modes:

- `None` (default) — plain `torch.utils.data.DataLoader`; existing behavior.
- `"buffered"` — main process fetches one chunk per call (sized to `buffer_bytes`), slices into mini-batches. Refill latency visible but amortized over many batches.
- `"double_buffered"` — subprocess producer fills one shm slot while consumer drains the other; refill latency hidden. The producer rebuilds the dataset from its picklable recipe (`Dataset.open` or `Dataset.from_svar3` alike, keeping open-time `region_names` and store overrides) and replays its settings, output length and region/sample subset. The recipe also keeps open-time `splice_info`, but a currently-spliced dataset is still rejected (`ValueError`; use `mode="buffered"`); an unspliced view of it (`with_settings(splice_info=False)`) works — the producer replays `splice_info=False` after the rebuild.

**Flat output composes with buffered modes.** `ds.with_output_format("flat").to_dataloader(mode="buffered" | "double_buffered")` yields `Flat*` mini-batches (`FlatRagged` / `FlatVariants` / `FlatAnnotatedHaps` / `FlatVariantWindows`) instead of `Ragged` / `RaggedVariants`, with zero awkward on the transport path — the `double_buffered` producer writes flat buffers and the consumer reads them back without re-wrapping. Densify each batch with `.to_fixed(length)` / `.to_padded(pad)`, or wrap `batch.data` / `batch.offsets` with `torch.from_numpy` (offsets are int64; cast to int32 for a torch `Nested` tensor). Re-wrap to the `_core.Ragged`-backed types with `.to_ragged()` (element-identical to ragged mode). The mode's preconditions are unchanged: `double_buffered` works on any `Dataset.open` / `Dataset.from_svar3` dataset (not the in-memory dummy), still rejects spliced datasets and non-default `insertion_fill`, and haplotype/annotated output still needs `deterministic=True`. `"variant-windows"` output (`with_seqs("variant-windows", VarWindowOpt(...))`) and flat `"variants"` output carrying ride-along flank tokens (`with_settings(flank_length=...)`) are supported over **both** `mode="buffered"` and `mode="double_buffered"`, byte-identical to `mode=None` — including with `dummy_variant` set (the producer subprocess replays it, and the empty-group dummy fill is counted in the double_buffered slot sizing).

**Epochs, indices and transforms work the same in every mode.** Each `iter(loader)` draws a fresh order from the sampler, so `shuffle=True` reshuffles every epoch and `generator=` makes the sequence of epochs reproducible. `return_indices=True` appends `(r_idx, s_idx)` to each batch; on a `subset_to` view these are indices into the full dataset (`ds.to_full_dataset()`), not positions in the subset. Then `transform(*batch)` is applied (in the main process for the buffered modes). A `"double_buffered"` loader supports one active iterator at a time: a newer `iter(loader)` makes the older one raise `RuntimeError`.

**`sampler=`** (every mode) is iterated once per epoch and yields either:

- single indices (e.g. `RandomSampler`, or `gvl.StratifiedSampler(*ds.shape)`, which walks all samples of one region before the next, so batches span many samples): grouped by `batch_size` / `drop_last`. Even the default `batch_size=1` gives a leading batch dimension.
- index lists (e.g. `BatchSampler`): each list is one batch and `batch_size` is ignored. `drop_last` is ignored too with `mode=None`; the buffered modes use it to drop a short final batch. The buffered modes raise `ValueError` if batches differ in size, except a shorter final one; use `mode=None` for uneven batches.

Preconditions (all raise `ValueError` at construction unless noted):

- `with_seqs in {"haplotypes", "annotated"}` requires `deterministic=True` (set via `with_settings(deterministic=True)`). `reference` and `variants` modes have no determinism requirement.
- Spliced datasets are not supported.
- `num_workers > 0` is rejected — the new loader IS the concurrency strategy.
- `buffer_bytes` limits a chunk's output size, not total peak memory during reconstruction (multi-contig `.svar3` haplotype reads write directly to the output buffer at ~1.1x output memory, matching single-contig reads).
- A single mini-batch whose exact footprint exceeds the per-slot capacity raises with the offending size and remediation knobs (`batch_size↓`, `buffer_bytes↑`). This is checked at construction for the sequential order; with `shuffle=True` or a `sampler` it is checked at the start of each epoch, before any batch is yielded. A warning at construction says when an unlucky order could exceed the capacity.

Footprint is computed exactly via `Dataset._output_bytes_per_instance(...)` (uses `haplotype_lengths`, `n_variants`, and allele offset tables) — no Zipf-style worst-case slack. The exception is `with_len("variable")`: every row is charged at the longest row in the dataset (for a `PairDataset`, the longest among its pairs), because a chunk is padded to its longest row. One very long region therefore makes chunks smaller, or needs a larger `buffer_bytes`.

## `gvl.StreamingDataset` — write-free streaming (SVAR1 + SVAR2 + SVAR3 + VCF/BCF + PGEN + tracks)

`gvl.StreamingDataset(regions, reference=..., variants=..., tracks=...)` iterates haplotype and/or track batches directly off live sources — **no `gvl.write()` step, no on-disk `.gvl` dataset**. At least one of `variants=`/`tracks=` is required; `tracks=` accepts an `IntervalTrack` (`gvl.BigWigs` or `gvl.Table`) or a sequence of them, exactly like `gvl.write`'s `tracks=`, and works with or without `variants=` (see "Interval track streaming (`tracks=`)" below). `variants=` accepts a `.svar` (SparseVar/SVAR1) store directory, a `.svar2` (SparseVar2/SVAR2) store directory, a VCF/BCF path (`.vcf`, `.vcf.gz`/`.vcf.bgz`, `.bcf`; indexed, same as `gvl.write`), or a PGEN file-set (`.pgen` + sibling `.pvar` + `.psam`, same trio `gvl.write` expects; pass the `.pgen` path or a bare plink2 prefix). The VCF/BCF and PGEN read paths go through a shared Rust `RecordStreamEngine` (a generic detached-producer/consumer engine core); VCF/BCF decodes each window via genoray's Rust `VcfRecordSource → ChunkAssembler → DenseChunk` pipeline, PGEN via `PgenRecordSource → ChunkAssembler → DenseChunk` (same transpose downstream — `DenseChunk` is source-agnostic). Haplotype output is byte-identical to `gvl.write(...)` + `Dataset.open(...)[r, s]` at `jitter=0`, for all four backends. For the SVAR1, VCF, and PGEN backends, `with_len`, `with_settings(jitter=, rng=, deterministic=, min_af=, max_af=, var_fields=[...])`, `with_seqs("annotated")`, `with_seqs("variants")`, and `with_seqs("variant-windows", opt)` are all available — see "Output-mode breadth (Wave A, #277)", "`with_seqs("variants")` (Wave B PR-B1, #304)", "`with_seqs("variant-windows", opt)` (Wave B PR-B4, #304)", "`with_settings(var_fields=[...])` (Wave B PR-B3a, #304)", and "`with_settings(min_af=, max_af=)` (Wave B PR-B2, #317/#319)" below; the `.svar2` backend is currently `with_seqs("haplotypes")`-only, `jitter=0`, ragged output only. `.svar3` (SparseVar3/SVAR3) store directories are streamed too (`variants="cohort.svar3"`, reference required): each batch queries the store through the same reconstructor as `gvl.Dataset.from_svar3`, so haplotypes (ragged and `with_len(int)`), `with_seqs("variants")` (incl. `var_fields`), `with_seqs("variant-windows", opt)`, read-time `jitter` and haplotype-realigned `tracks=` (ragged, `with_len` and read-time `jitter`; `with_seqs("haplotypes")` only; the same `with_len` tail caveat as the other backends applies) are byte-identical to `from_svar3` / `gvl.write` + `Dataset.open` (run oracles with `rc_neg=False`: streaming never reverse-complements). Nothing is resident per window, so peak memory is set by `batch_size`, independent of cohort size. `with_seqs("annotated")` and `min_af`/`max_af` raise `ValueError` exactly as on a written `.svar3` dataset. Cold (compressed) `.svar3` stores (genoray's cold tier, genoray#239) are read the same way, byte-identical to their hot copy; one decoded-chunk cache (512 MiB) is shared by all contigs of a store. Write one with genoray's `SparseVar3.compress` (genoray >= 6.4.0, which gvl requires).

```python
sds = gvl.StreamingDataset(
    "rois.bed", reference="ref.fa", variants="normed.svar", max_mem="512MB"
).with_seqs("haplotypes")
# or: variants="normed.vcf.gz" / "normed.bcf" -- reads VCF/BCF directly, no on-disk .svar needed
# or: variants="normed.pgen" -- reads a plink2 file-set directly (biallelic only, see below)

for data, region_idxs, sample_idxs in sds.to_iter(batch_size=32):
    ...  # data: Ragged[S1], shape (batch, ploidy, ~length)
```

**htslib is now a hard runtime requirement.** The VCF/BCF path links `genoray_core`'s `conversion` feature (rust-htslib/C htslib), which is statically linked into the published wheel — no separate install step for users, but it means gvl's wheel now always bundles htslib rather than only needing it for `gvl.write`'s own VCF ingestion. For the VCF/BCF streaming path, genoray's `ChunkAssembler` applies **atomization (biallelic split) automatically on read**, but does **not** perform left-alignment or REF/FASTA check-ref, and does **not** validate the input — un-normalized or non-left-aligned VCF/BCF records are silently accepted (no `ValueError`) and will break byte-identical parity. Pre-normalize upstream with the same preprocessing `gvl.write` requires (left-aligned, non-symbolic, non-breakend, indexed — see "Variant preprocessing requirements" above); byte-identical parity is only defined against those normalized inputs.

**PGEN streaming is biallelic-only, and — unlike VCF/BCF — multiallelic input is rejected loudly, not silently mis-parity'd.** `PgenWindowFiller` omits pgenlib's `allele_idx_offsets` (only correct for biallelic PGEN); it scans the `.pvar` once at construction and raises immediately if any row's ALT column contains a comma (multiallelic), before any genotype decode: `"PgenWindowFiller: multiallelic variant at {chrom}:{pos} (ALT='{alt}'); PGEN streaming v1 requires biallelic (split) input -- run bcftools norm -m - / plink2 --make-pgen on split records first."` Produce a valid file-set with `bcftools norm -m - normed.vcf.gz | bcftools norm -f ref.fa -Ob -o normed.bcf` (same normalization `gvl.write` requires) then `plink2 --bcf normed.bcf --make-pgen --out normed`. PGEN is diploid-only by format (no on-disk ploidy field); a caller-supplied `ploidy != 2` for a PGEN source raises `ValueError` at engine construction rather than silently misindexing genotypes. Only plain-text `.pvar` is supported (`.pvar.zst` raises a clear error). Known v1 perf limitation (not a correctness issue): each window decodes its whole contig from the first variant (`var_start` is coarse, not narrowed to the window) — see the benchmark harness note below.

**Peak memory is cohort-independent, bounded by two separate knobs.** `max_mem`
(constructor arg, default `"512MB"`; `int` bytes or a size string like `"1g"`/`"2GiB"`)
bounds the READ window's offsets buffer (the `o_start`/`o_stop` CSR-index pair for
every `(region, sample, ploid)` cell in the window) -- `StreamingDataset` derives a
region/sample chunking of the window from it, so the buffer never grows with the
number of samples. Independently, `to_iter`'s `batch_size` bounds the GENERATION
granularity: the real SVAR1 backend (`_Svar1Backend`) reads a window's offsets once
via `read_window`, then reconstructs haplotypes one `batch_size` slice at a time via
`generate_batch` -- output is never materialized for a whole window at once (issue
#284). Peak memory is therefore `max_mem` (offsets) + `batch_size` (output), neither
of which scales with cohort size. `_window_regions`/`_window_samples` (derived from
`max_mem`) and `_max_mem_bytes` are internal, not user-set directly. (The SVAR2 backend
`_Svar2Backend` follows the same contract, but drives generation through a recycled
`Svar2ReconBuf` — reconstruct a coarse super-batch of window rows with
`_fill_super_batch`, then `_drain` `batch_size` slices out of it — rather than SVAR1's
per-batch `generate_batch`; each drained batch is still `(hi-lo)`-bounded.)

**Parallelism is internal to Rust, not `num_workers`.** For a `.svar2` source, the
super-batch (`_super_batch_rows`, the rayon dispatch grain, sized to a measured knee and
capped by `max_mem`) is reconstructed across all cores by a GIL-free Rust kernel
(`svar2_reconstruct_super_batch`), gated by `should_parallelize` so tiny tails stay
serial. A single iterator saturates the machine; `num_workers > 0` is **not** the
scaling path — worker-process sharding would only add per-worker RAM, IPC, and idle-core
overhead. Iteration order is deterministic regardless of core count.

**`with_settings(parallel=...)` (issue #359)** — the same per-dataset policy
`Dataset.with_settings(parallel=...)` takes (see its entry above), with the same accepted
values (`True` / `False` / `"auto"`, the default) and the same precedence: an explicit
`True`/`False` beats an ambient `gvl.parallel_policy(...)` block and the
deprecated `GVL_FORCE_PARALLEL` environment variable. `StreamingDataset.parallel` reports the current
setting. Two streaming-specific details:
- **It is established per batch, not for the whole iteration.** `to_iter` is a generator,
  and a generator shares its caller's context, so holding the policy across the `yield`
  would silently re-policy whatever the consumer does between batches — including reads of
  an unrelated `"auto"` dataset. The policy is therefore set around each advance of the
  stream and released before the batch is handed back; inside your `for` body the ambient
  policy is whatever it was outside the loop.
- **`"auto"` means "let the engine parallelize" for the SVAR1/VCF/PGEN record engines.**
  Those take a single `parallel: bool` when the engine is *built*, governing every batch it
  will produce, so there is no per-batch byte count to gate on — unlike the SVAR2
  super-batch and the track-realign kernels, which do consult the `should_parallelize` size
  gate per batch. An explicit `True`/`False` is honored by all of them.

**Output-mode breadth (Wave A, #277) — `with_len`, jitter, and `with_seqs("annotated")` (SVAR1, VCF, and PGEN backends):**
- `with_len(length: int | "ragged")` — `"ragged"` (default) yields per-hap actual length; a positive `int` yields exactly that many bases per hap. **No `"variable"`** (unlike `Dataset.with_len`) — `to_iter` always yields `Ragged` (there's no `ArrayDataset` analog), so `with_len("variable")` raises `NotImplementedError`; pad the ragged output yourself for a dense array. Byte-identical to `Dataset.with_len(L)` at `jitter=0`.
- `with_settings(*, jitter=, rng=, deterministic=, parallel=)` — mirrors `Dataset.with_settings`'s parameter names (`parallel=` is documented under "Parallelism is internal to Rust" above) (note **`rng`, not `seed`**). `jitter` non-negative int: each region's read window is translated by an offset drawn from `Uniform[-jitter, jitter]` (window size unchanged), clamped so the translated start stays `>= 0`; the translated end may run past the contig end (N-padded). `rng` (seed int or `numpy.random.Generator`) seeds those draws — one `Generator` is created per `to_iter()` call and drawn from once per region in sweep order, so a fixed `rng` reproduces the same translated windows across calls/runs. **`jitter>0` is a reproducible rng-seeded augmentation, NOT byte-parity** with a written `Dataset` — only `jitter=0` (the default) is byte-parity-gated. `jitter>0` currently only works with the default engine prefetch mode; combining it with `readahead` raises. `deterministic` is reserved for per-hap within-window sub-shifts on fixed-length output (the `deterministic=False` augmentation path) — **deferred in Wave A** (needs a Rust engine `shifts` API addition); it currently has no observable effect on `to_iter`'s output.
- `with_seqs("haplotypes" | "annotated")` — `"annotated"` returns `RaggedAnnotatedHaps` (haplotypes plus per-position `var_idxs`/`ref_coords`), byte-identical to `Dataset.with_seqs("annotated")` at `jitter=0`. `var_idxs` are dataset-global on SVAR1, PGEN and VCF alike, including narrowed windows and later contigs (issue #305). A VCF source builds its `.gvi` index on first use (as `gvl.write` does) and scans each contig once the first time a window touches it.
- `"variant-windows"` output is wired as of **Wave B PR-B4** (#304) for the SVAR1, VCF, and PGEN backends — see below. `"reference"` output remains a later follow-up — `with_seqs` raises `NotImplementedError` for `"reference"`. `"variants"` output is wired as of Wave B PR-B1, non-default `var_fields` as of Wave B PR-B3a (SVAR1's per-call `dosage`/custom FORMAT fields as of PR-B3b), and `min_af`/`max_af` filtering as of Wave B PR-B2 — see below.

**`with_seqs("variants")` (Wave B PR-B1, #304) — SVAR1, VCF, and PGEN backends:** returns `RaggedVariants` with the default field set (`alt`, `start`, `ilen`) — same defaults as the written `Dataset.open(...).with_seqs("variants")`. Variants are clipped to each region's read window (the same overlap-clip the written path applies), and output is byte-identical to `Dataset.open(...).with_seqs("variants")[r, s]` at `jitter=0`. Unlike the written path, streamed variant records carry no dataset-global variant id — each `RaggedVariants` entry is self-contained. The `.svar2` backend does not support `"variants"` streaming — it remains `with_seqs("haplotypes")`-only (see above).

**`with_seqs("variant-windows", opt)` (Wave B PR-B4, #304) — SVAR1, VCF, and PGEN backends:** `opt` (a `gvl.VarWindowOpt`) is **required** for this kind and rejected (`ValueError`) for every other `with_seqs` kind. Unlike the written path's `Dataset.with_seqs("variant-windows", opt)` (which returns a `FlatVariantWindows`), streaming returns a plain `dict[str, Ragged]` per BATCH — keys `start`/`ilen` (one ragged axis, `(b, p, ~v)`) plus whichever of `ref_window`/`alt_window` (mode `"window"`) or `ref`/`alt` (mode `"allele"`) `opt.ref`/`opt.alt` selected (two ragged axes, `(b, p, ~v, ~w)` — variant count AND per-variant window/allele length are both ragged). Token dtype (`uint8` or `int32`, from `build_token_lut`) is preserved exactly, never coerced. Byte-identical to `Dataset.open(...).with_output_format("flat").with_seqs("variant-windows", opt)[r_idx, s_idx].to_ragged()` at `jitter=0` (Task 10 parity gate: `tests/dataset/test_streaming_variants_parity.py::test_streaming_variant_windows_matches_written`, 3 backends × {ref, alt} ∈ {`"window"`, `"allele"`} × 2 token alphabets = 27 cases, plus `::test_variant_windows_empty_group_matches_written` for the empty-group path). The SVAR2 (`.svar2`) backend is **not** supported — `with_seqs("variant-windows", opt)` raises `NotImplementedError` immediately (at config time, not iterate time) for a `.svar2`-backed `StreamingDataset`. `var_fields` ride-alongs **are** supported for `"variant-windows"` as of issue [#328](https://github.com/mcvickerlab/GenVarLoader/issues/328): `with_settings(var_fields=[...])` adds the same scalar columns it adds to `"variants"` output — and omits `ilen` when it is not requested — matching the written `FlatVariantWindows.fields` byte-for-byte. `alt`/`ref` are not added as scalar columns in window mode (there they name token buffers selected by `VarWindowOpt`), and the token-buffer keys `ref_window`/`alt_window` (plus their `_offsets` variants) join the reserved-name set, so a same-named source column is never advertised in `available_var_fields`. `min_af`/`max_af` are still not combinable with `"variant-windows"` (same `NotImplementedError` guard as every other non-`"variants"` kind). **`unphased_union` and `dummy_variant` are not supported at all on the streaming path** — unlike `Dataset.with_settings`, which accepts both for `"variant-windows"` output, `StreamingDataset.with_settings` has no `unphased_union`/`dummy_variant` parameter, so passing either raises a plain `TypeError` (unexpected keyword argument), not a `NotImplementedError` guard.

**Measured, pre-existing `start`-dtype divergence (PGEN only, not a PR-B4 bug):** the written oracle's `start` column is `int64` for a PGEN-backed dataset specifically (it comes straight from `haps.variants.start`; SVAR1 and VCF are `int32`), while streaming always emits `int32` `start` for every backend. This is present identically on the already-merged `with_seqs("variants")` path — it was never caught there because that parity test compares via dtype-agnostic `np.testing.assert_array_equal`. The Task 10 parity test asserts dtype everywhere except PGEN's `start` column, where it still asserts full value equality (just not dtype).

**`with_settings(var_fields=[...])` (Wave B PR-B3a, #304) — SVAR1, VCF, and PGEN backends:** selects which extra per-variant fields ride along on `with_seqs("variants")` output, mirroring `Dataset.with_settings(var_fields=...)` but valid **only** for `with_seqs("variants")` — combining `var_fields` with any other output kind raises `NotImplementedError` (stricter than the written path, which also allows `var_fields` on `"variant-windows"`; streaming's `"variant-windows"` output, wired as of PR-B4 above, has no `var_fields`-equivalent knob of its own yet — `VarWindowOpt` doesn't carry one). `StreamingDataset.active_var_fields` reports the configured list (or the builtin default `["alt", "ilen", "start"]` when never set — reproduced byte-for-byte with the pre-`var_fields` default). The requestable set is **backend-derived** (there is no on-disk schema to scan):
  - **SVAR1 (`.svar`)** — `available_var_fields` is `alt`, `ilen`, `start`, every numeric index column except `POS`/`ILEN` (e.g. `AF`), `ref`, plus `dosage` (iff the store has a cached `dosages.npy`) and every genoray custom Number=G FORMAT column the store carries (Wave B PR-B3b, below).
  - **VCF/BCF** — `available_var_fields` is `alt`, `ilen`, `start`, every numeric INFO field the *live* VCF/BCF header declares, plus `ref`.
  - **PGEN** — `available_var_fields` is only `alt`, `ilen`, `start`, `ref` (no INFO path).

  **`dosage` and custom per-call FORMAT fields are SVAR1-only, on both the streaming and written paths** — `gvl.write()` never persists per-call dosage for a VCF/PGEN source, so a *written* dataset built from one can't serve `dosage` either; streaming declines it the same way, with the same `ValueError` (`"not available"`) a VCF/PGEN-backed `Dataset.with_settings(var_fields=[..., "dosage"])` raises (`"dosage"` is simply never in `available_var_fields` for those two backends).

  Field names colliding with the underlying FFI dict's fixed keys (`alt`, `alt_offsets`, `start`, `ilen`, `offsets`, `ref`, `ref_offsets`) are excluded from `available_var_fields` at the source, so they can never be requested.

  `available_var_fields` is not always fully **servable**: `StreamingDataset.servable_var_fields` narrows it to what the engine can actually gather today. On **SVAR1**, a numeric INDEX column like `AF` is advertised (it's a real on-disk numeric column) but not yet servable — requesting it via `with_settings(var_fields=[..., "AF"])` raises `NotImplementedError` immediately (still deferred follow-up work). `dosage`/custom per-call FORMAT fields ARE servable as of **Wave B PR-B3b** (#304): they live parallel to the store's sparse genotype CSR (`variant_idxs.npy`), so the Rust engine gathers them by CSR POSITION — the same position space `geno_v_idxs()` itself uses — not by variant id (the opposite of the INFO/index columns above, which ARE indexed by variant id; a call-level value like dosage can legitimately differ across two calls of the same variant, e.g. different samples). The registered dtype is preserved **exactly** (not coerced) for `float32`/`int32`/`int16` — the three dtypes genoray custom FORMAT fields actually use today (`dosage` is fixed `float32`; genoray's real custom field, `mutcat`, is fixed `int16`) — matching the written path byte-for-byte; a hypothetical field registered with any other dtype would be marked available-but-not-servable rather than silently truncated/coerced. On **VCF/BCF**, `servable_var_fields == available_var_fields` — the Rust `VcfWindowFiller` wires every declared numeric INFO field through directly. On **PGEN**, `servable_var_fields == available_var_fields` too (both are just `alt`/`ilen`/`start`/`ref`).

  **VCF/BCF asymmetry vs the written path (measured, not a bug):** `gvl.write()` only ever persists ONE numeric INFO column into a written dataset's queryable schema — `AF`, via `_attach_af_column` (Wave B PR-B2/#319). Any *other* declared numeric INFO field (e.g. an `Integer DP`) streaming can serve live, but the written path cannot expose at all — it stays buried in a nested `INFO` struct column (`variants.arrow`'s schema literally has `INFO: Struct({'AF': ..., 'DP': ...})`) that the written-path schema scan (`_Variants.available_info_fields`) never surfaces as a top-level field. Requesting it from a written `Dataset` raises `ValueError: Missing variant fields: ['DP']`. So for a VCF/BCF source, `written.available_var_fields ⊆ streaming.available_var_fields`, not equality — `tests/dataset/test_streaming_variants_parity.py::test_streaming_vcf_available_var_fields_superset_of_written` gates exactly this.

**`with_settings(min_af=, max_af=)` (Wave B PR-B2, #317/#319) — SVAR1, VCF, and PGEN backends:** inclusive AF bounds, mirroring `Dataset.with_settings(min_af=, max_af=)`, valid **only** for `with_seqs("variants")` output — any other output kind raises `NotImplementedError` at iterate time (fail-fast, matching the written path's `_haps.py` guard). AF source is per backend:
  - **SVAR (`.svar`)** — needs `SparseVar.cache_afs()` run on the store (AF read from the `.svar` index).
  - **VCF/BCF** — AF read live from the VCF/BCF `INFO/AF` header field, via a genoray `FieldSpec` staged into the record-stream decode (requested only when AF filtering is active, so the no-filter path pays no INFO-decode cost). AF is declined — same `RuntimeError` guard — when any record carries **more than one** AF value (ambiguous ALT→AF mapping, e.g. an un-subset `Number=.` field after `bcftools norm -m`), matching `gvl.write`'s `_attach_af_column` exactly (issue #324). The check reads the **data**, not the declared `Number=`, and is lazy: it costs a one-time INFO scan on the first AF-filtered iteration only. `gvl.write()` now caches this same `INFO/AF` field into the written `.gvi` index at index-build time (see `Dataset.open`'s `min_af`/`max_af` gotcha above and `docs/source/write.md`), so streaming and written stay byte-identical parity — both read the same field, ALT-resolved the same way.
  - **PGEN** — not supported; a PGEN record stream carries no INFO. `_PgenBackend.has_cached_af` is always `False`.

  When AF filtering is requested but unavailable (uncached SVAR, an AF-less VCF/BCF, or any PGEN source), streaming raises the **same** `RuntimeError` message as the written path: `"Either this dataset is not backed by an SVAR file, or the SVAR file has not had AFs cached yet. Doing this automatically is not yet supported."`

**The `.svar2` backend does not yet support these Wave A knobs.** It is currently `with_seqs("haplotypes")` only, `jitter=0` only (the default), and ragged output only — combining a `.svar2` source with `jitter>0`, `with_len(<int>)`, or `with_seqs("annotated")` raises `NotImplementedError` (SVAR2 Wave A support is a known follow-up).

**Interval track streaming (`tracks=`, issue #279):** `StreamingDataset(..., tracks=...)` reads `BigWigs`/`Table` intervals directly, no `gvl.write()` needed. `tracks=` accepts an `IntervalTrack` or a sequence of them, same as `gvl.write`. Given `tracks=` alone (no `variants=`), the dataset is tracks-only: `reference` is unnecessary, there is no ploidy axis, and calling `with_seqs` raises. **`annot_tracks={name: source}` (issue #377)** streams sample-independent annotation tracks (bigWig path, BED-like path, or `chrom/chromStart/chromEnd/score` frame, as in `gvl.write`) alongside `variants=` and/or `tracks=`; they are re-aligned like per-sample tracks, byte-identical to a written dataset, and sit after the per-sample tracks on the track axis (name-sorted among themselves). `annot_tracks=` alone raises `NotImplementedError` (no sample axis). **The per-sample track axis is ordered by track NAME (lexicographic sort), never `tracks=` argument order, and is never squeezed** — one track still yields a length-1 axis. Output shape is `(batch, n_tracks, ~length)` with no variant source or with `with_settings(realign_tracks=False)`; `(batch, n_tracks, ploidy, ~length)` with a variant source and the default `realign_tracks=True`. **With a variant source AND tracks, `to_iter()` yields a `(haplotypes, tracks)` pair** — the same 2-tuple, same order, a written `Dataset[r, s]` returns when both are configured (`for (haps, tracks), r_idx, s_idx in sds.to_iter(...)`). Tracks-only datasets (no `variants=`) yield the tracks alone, also matching the written path. **Mixed variants+tracks is supported on every variant backend** — `.svar` (SVAR1), `.svar2` (SVAR2), VCF/BCF and PGEN; tracks alone work on every backend too. **Parity note:** ragged output and any fixed `with_len(L)` at or below a haplotype's natural length match a written dataset regardless of `extend_to_length`/`max_jitter`; for larger `L` the re-aligned track tail past the region end is zero-filled by streaming, whereas a written dataset written with `extend_to_length=True` (the default) or `max_jitter>0` holds real signal out to its cohort-dependent stored extent (exact parity needs `extend_to_length=False, max_jitter=None`). `with_seqs` + tracks guards mirror the written path where it genuinely rejects a combination and raise `NotImplementedError` where streaming just hasn't wired it yet:
- `with_seqs("variant-windows")` + tracks + `realign_tracks=True` → `ValueError` (same as written — windows are reference-oriented, re-alignment is refused).
- `with_seqs("variant-windows")` + tracks + `realign_tracks=False` → `NotImplementedError` (written path supports this via `SeqsTracks`; streaming hasn't wired it).
- `with_seqs("variants")` + tracks, either `realign_tracks` → `NotImplementedError` (written path supports it; streaming hasn't wired it — NOT a `ValueError`, despite an earlier draft of the design spec claiming otherwise).
- `with_seqs("annotated")` + tracks, either `realign_tracks` → `NotImplementedError` (same reason).

Two new methods configure tracks, mirroring their `Dataset` namesakes: **`with_settings(realign_tracks=...)`** (`True` default: re-align to haplotype coordinates, needs a variant source; `False`: reference-coordinate tracks, no ploidy axis) and **`with_insertion_fill(fill)`** (per-track `InsertionFill` or `name -> InsertionFill` dict; raises `ValueError` if there are no tracks or if `realign_tracks=False`, matching `Dataset.with_insertion_fill`). **`iteration_order`** (`"auto" | "regions" | "samples"`, constructor arg) picks region-major vs sample-major sweeps but is a **no-op unless `max_mem` forces the sample axis to chunk** — the threshold depends on track count (each track adds 12 B per interval per cell, with density sampled from the real tracks at construction and `TRACK_BYTES_PER_CELL` = 768 B/cell as the fallback; roughly 8.4M samples with no tracks, ~340k with one, ~170k with two at the fallback density, at the default `max_mem`), so don't hand-compute it — check the `iteration_order_is_active` property instead. `"auto"` resolves from the source mix: variants-only → `"regions"`, tracks-only → `"samples"`, **variants+tracks → `"regions"`, which is deliberately non-optimal for the track axis** — pass `iteration_order="samples"` explicitly when track reads dominate. **Read-time jitter works with tracks** on tracks-only datasets and on SVAR1/VCF/PGEN variants+tracks (including `realign_tracks=True`): each region's window is translated by one per-region offset and the track read follows it, byte-identical to an un-jittered stream over the same regions translated by those offsets (not to a written `Dataset`'s per-row jitter draws). `.svar2` sources still reject `jitter>0`. Do not confuse this read-time `jitter=` with `gvl.write(..., max_jitter=)` — satisfying one says nothing about the other for parity. **v1 parity is gated on `gvl.write(..., extend_to_length=False, max_jitter=None)`** — `extend_to_length=True` (the `gvl.write` default) and `max_jitter>0` are not yet supported for streaming tracks (both need a whole-cohort write-time scan the write-free design doesn't do per-window).

**Everything else still raises rather than silently mis-computing:**
- Variant source: `.svar` (SparseVar/SVAR1), `.svar2` (SVAR2), VCF/BCF, or PGEN (biallelic only) — all four accepted.
- **Iterable-only, no random access** — `sds[r, s]` raises `TypeError`. `to_iter(batch_size=...)` is the one entry point; `to_torch_dataset()` and `to_dataloader()` are thin wrappers over it. There is no `__iter__`.
- `to_dataloader(num_workers=0)` only — `num_workers > 0` raises `ValueError` (worker-process sharding is a later plan).
- Variant preconditions differ by backend — this is the one place PGEN is stricter than VCF/BCF, not looser:
  - `.svar`: shares `gvl.write`'s preconditions (normalized, bi-allelic, non-symbolic, non-breakend, left-aligned/atomized) and is **validated (raises `ValueError`)** at store-build time, not fixed up here.
  - VCF/BCF: **atomization applied automatically on read** (genoray `ChunkAssembler`), but **left-alignment and REF/check-ref are not performed and not validated** — bad input is silently accepted (no error) and breaks parity instead of raising; pre-normalize upstream (see the htslib paragraph above).
  - PGEN: **multiallelic input is validated and rejected** (raises, at construction, before any decode — see the PGEN paragraph above), but like VCF/BCF, left-alignment is not independently re-checked at stream time; feed it a plink2 file-set converted from already-normalized (bcftools-norm'd, split) input.

**Iteration order:** region-major, batched so a single call never spans more than one contig (`_Svar1Backend.read_window`, which computes offsets, and `.generate_batch`, which materializes output, both require single-contig batches). `to_iter(..., return_indices=True)` (the default) yields `(data, region_idxs, sample_idxs)`; the indices are in the **caller's original BED-row order** (not sorted-storage order), matching `gvl.Dataset[r, s]` indexing. `sample_idxs` index into `sds.samples` — lexicographically-sorted sample names (matching `gvl.write()`'s convention), **not** the variant store's native (e.g. VCF column) order.

**Tradeoff vs a written dataset:** zero preprocessing and zero disk footprint, but slower per-epoch — each window re-reads the live `.svar` store rather than hitting a pre-indexed on-disk dataset. Prefer a written `gvl.Dataset` for repeated-epoch training; reach for `StreamingDataset` for one-shot/inference workloads or when you can't afford (or don't want) the `gvl.write()` step.

Source: `python/genvarloader/_dataset/_streaming.py`.

## Other public surface (one-liners)

- `gvl.Reference.from_path(fasta, contigs=None, in_memory=True)` — wrap a FASTA (path to a `.fa`/`.fa.bgz`, or a `.gvlfa` cache dir). Builds/reuses a sibling `.gvlfa` cache directory (self-describing, fingerprint-validated; legacy `.fa.gvl` caches auto-migrate). The cache is built atomically (temp + `os.replace`) under a best-effort lock, so concurrent builders sharing one reference are safe; the cache **auto-rebuilds** from its source when stale or missing. `in_memory=False` reads on-demand from a memory map (lower RAM) but **keeps FASTA contig order**, so `contigs` must be `None` or exactly the full FASTA order — reordering or subsetting `contigs` requires `in_memory=True` (otherwise raises `ValueError`).
- **Dataset introspection** (use these, not `ds._seqs` / `ds._idxer` / `ds._full_bed`): `ds.reference` (the `Reference` or `None`), `ds.has_genotypes`, `ds.regions` (BED rows of the current view), `ds.region_names` (`pl.Series` of the `region_names=` column in row order, aligned with `ds.regions`; `None` if opened without `region_names=`), `ds.is_subset` / `ds.is_region_subset` / `ds.is_sample_subset`, `ds.var_filter` (`"exonic"` or `None`). `ds.with_region_columns(*exprs, **named)` adds or replaces columns on the regions table: expressions run over **all** regions of the full dataset, ignoring `subset_to`: a Series needs one row per region of the full dataset, in the order of `ds.to_full_dataset().regions` (input order, not on-disk order, and not `ds.regions` on a region subset), so `pl.int_range(pl.len())` gives a stable row key; changing the row count or `chrom`/`chromStart`/`chromEnd`/`strand` raises `ValueError`.
- **Per-item variant measures** (no reconstruction): `ds.n_variants(regions, samples)` → `(..., ploidy)` int32, and `ds.n_allele_bases(regions, samples, alleles="ref+alt"|"ref"|"alt")` → int64 summed over haplotypes (REF = `1 + max(-ilen, 0)`, ALT = `1 + max(ilen, 0)` bases per variant). Both index like `ds[regions, samples]`: two equal-shape int arrays are **paired** items, not an outer product. `n_variants` returns zeros on `.svar2`/`.svar3` (#363); `n_allele_bases` decodes and is correct on every backend. Token budget for `VarWindowOpt(ref="window", alt="window", flank_length=L)`: `n_allele_bases(...) + 4 * L * n_variants`. Counts honour `min_af`/`max_af`, not `var_filter` or `dummy_variant`; spliced datasets raise `NotImplementedError`.
- `gvl.read_bedlike(path)` / `gvl.with_length(bed, L)` — BED helpers (re-exported from `seqpro`).
- `gvl.Ragged`, `gvl.RaggedAnnotatedHaps`, `gvl.RaggedVariants`, `gvl.RaggedIntervals` — ragged return containers. All are backed by `seqpro.rag.Ragged` (`_core.Ragged` Rust backend); **not** `awkward`. `RaggedVariants` is a **subclass** of `seqpro.rag.Ragged` (`class RaggedVariants(seqpro.rag.Ragged)`), so `isinstance(rv, Ragged) is True`. Structural methods — indexing, `reshape`, `squeeze`, `to_packed` — are inherited from the base and **preserve the `RaggedVariants` type** (positional/structural operations return `RaggedVariants`). A **string key** (`rv["start"]`) returns a bare `Ragged` field, not a `RaggedVariants`. `reshape` takes the new shape either as unpacked ints — e.g. `rv.reshape(1, 2, None)` — or as a single tuple `rv.reshape((1, 2, None))`; the base `Ragged` signature accepts both. `squeeze(axis=None)` is a real axis-squeeze (base semantics) — it squeezes any size-1 axis, **not** a fixed "drop axis 0". An int index collapses the leading axis (numpy-consistent); slice/array indexing preserves it. Indexing an **allele** field (`rv.alt[b][h]`, `rv.ref[b][h]`) yields the alleles of that haplotype **per variant**, aligned one-for-one with `rv.start[b][h]` / `rv.ilen[b][h]`, so `zip(rv.start[b][h], rv.alt[b][h])` pairs each position with its own allele. This requires **seqpro >= 0.22**; on older seqpro the same expression returned every allele of the group concatenated into a single `bytes`, which silently misaligned against the scalar fields for any group containing a multi-byte (indel) allele. Named properties (`.alt`, `.ref`, `.start`, `.ilen`, `.end`) are the primary access point; extra fields (e.g. `AF`, custom FORMAT fields) are also accessible via `rv["field"]` or `rv.field` (via `__getattr__`). `RaggedVariants` itself does not define `__eq__` (wrapper-level `==` is Python object-identity, not element-wise); to compare contents, compare individual fields — e.g. `rv["alt"] == other_alt` or `rv.start == other_start` — which use `seqpro.rag.Ragged`'s ufunc-based (element-wise) comparison. Domain methods retained on `RaggedVariants`: `.rc_()`, `.pad()`, `.to_nested_tensor_batch()`; derived read-only properties: `.ilen`, `.end`; fields: `.alt`, `.ref`, `.start`, `.dosage`.
- `gvl.FlatRagged` — flat analog of `Ragged`: `.data` (flat numpy array), `.offsets` (int64), `.shape`. Methods: `.to_ragged()`, `.to_fixed(length)`, `.to_padded(pad_value)`, `.reshape(shape)`, `.squeeze(axis)`. Source: `python/genvarloader/_flat.py`.
- `gvl.FlatIntervals` — flat-buffer interval container returned by `with_tracks(kind="intervals")` + `with_output_format("flat")`. Fields `.starts`/`.ends`/`.values` are `FlatRagged`; `.to_ragged()` → `RaggedIntervals`; `.reshape(...)`, `.squeeze(...)`, `.shape`. Source: `python/genvarloader/_ragged.py`.
- `gvl.FlatAnnotatedHaps` — flat analog of `RaggedAnnotatedHaps`: fields `.haps`, `.var_idxs`, `.ref_coords` (each a `FlatRagged`). Methods: `.to_ragged()`, `.to_fixed(length)`, `.to_padded()`, `.reshape(shape)`, `.squeeze(axis)`. Source: `python/genvarloader/_flat.py`.
- `gvl.FlatVariants` — flat analog of `RaggedVariants`: `.fields` dict mapping field names to `FlatRagged` (scalar fields: `start`/`ilen`/`dosage`/info) or `FlatAlleles` (`alt`/`ref`). `.shape` delegates to `fields["start"].shape`. `.flank_tokens`: optional ride-along `FlatRagged` of shape `(b, p, ~v, 2L)` (set when `with_seqs(gvl.VariantsOpt(flank_length=L, ...))` is configured; `None` otherwise). Methods: `.to_ragged()`, `.reshape(shape)`, `.squeeze(axis)`. Source: `python/genvarloader/_dataset/_flat_variants.py`.
- `gvl.FlatAlleles` — two-level flat bytestring for allele fields: `.byte_data` (uint8), `.seq_offsets` (per-variant byte offsets, int64), `.var_offsets` (per-(batch×ploidy)-row variant offsets, int64), `.shape`. Methods: `.to_ragged()`, `.reshape(shape)`, `.squeeze(axis)`. Source: `python/genvarloader/_dataset/_flat_variants.py`.
- `gvl.FlatVariantWindows` — returned by `with_seqs(VarWindowOpt(...))` in flat mode. `.fields`: dict of scalar `FlatRagged` (`start`/`ilen`/`dosage`/info; raw byte alleles are dropped). Per-allele token buffers — exactly one of `.ref_window` (flanked ref window, `"window"` mode) or `.ref` (bare ref allele tokens, `"allele"` mode) is set; same for `.alt_window` / `.alt`. Each non-None buffer is a two-level token buffer (`gvl.FlatWindow`: `.data`, `.seq_offsets`, `.var_offsets`, `.shape`; not a `FlatRagged`) of shape `(b, p, ~v, ~len)` with its own `.to_ragged()`. The container's `.shape` delegates to `fields["start"].shape`. Methods: `.to_ragged()` (returns dict of ragged parts), `.reshape(shape)`, `.squeeze(axis)`. Source: `python/genvarloader/_dataset/_flat_variants.py`.
- `gvl.VarWindowOpt` — frozen config dataclass passed as the kind to `with_seqs(opt)` (selects `"variant-windows"`). Fields: `flank_length` (int), `token_alphabet` (`str | bytes | sp.NucleotideAlphabet`, e.g. `sp.alphabets.DNA`; normalized to `bytes` on construction), `unknown_token` (int), `ref` ∈ `{"window","allele"}`, `alt` ∈ `{"window","allele"}`, `flank_source` ∈ `{"reference","haplotype"}` (default `"reference"`; `"haplotype"` takes window flanks from the carrying haplotype), `device` (`str | None`, e.g. `"cuda:0"`; build windows on a GPU) and `deferred` (bool, default `False`; `True` makes `ds[...]` return a CPU `gvl.WindowPayload`; `deferred=True` with a `device` → `ValueError`). See "GPU variant windows" below. `ref` and `alt` are chosen independently. `"window"` = flanked + tokenized reference read (ref) or flank·alt·flank assembly (alt); `"allele"` = bare tokenized allele with no flanks. Source: `python/genvarloader/_dataset/_flat_variants.py`.
- `gvl.DummyVariant` — frozen dataclass used with `with_settings(dummy_variant=...)`. Fields and defaults: `start: int = -1`, `ilen: int = 0`, `dosage: float = 0.0`, `ref: bytes = b"N"`, `alt: bytes = b"N"`, `info: dict = {}`. Unspecified `info` keys default to `0` for integer columns and `NaN` for float columns. Source: `python/genvarloader/_dataset/_flat_variants.py`.
- `gvl.migrate(path)` — upgrade a dataset's track intervals to format 3.0 **in place**: pre-2.0 array-of-structs are first converted to arrays, then every track under `intervals/<track>/` and `annot_intervals/<track>/` is re-encoded compactly and `metadata.json` is bumped. Streaming, idempotent, crash-safe. A no-op (with leftover cleanup) on an already-3.0 dataset. Source: `python/genvarloader/_dataset/_migrate.py`, `_track_codec.py`. (Distinct from `gvl.migrate_svar_link`, which upgrades legacy SVAR symlink layouts.)
- `gvl.to_nested_tensor(ragged)` — convert to a PyTorch nested tensor (requires `torch`).
- `gvl.StratifiedSampler(n_regions, n_samples, shuffle=False, seed=None)` — sampler for `to_dataloader(sampler=...)` that puts as many different samples as possible in each batch (requires `torch`). With `shuffle=True` every epoch draws a new order; `seed` makes the sequence of epochs reproducible.
- `gvl.get_dummy_dataset()` — small in-memory dataset for examples/tests.
- `gvl.RefDataset` — reference-only dataset (no genotypes).
- `gvl.Table` — core interval-track source backed by a Rust COITrees overlap engine. Zero-based half-open coordinates; positive-width intervals assumed. Usable directly as a `tracks=` or `annot_tracks=` source in `gvl.write` and `gvl.update`. No extra install required — ships as part of the core package. CI-covered via a brute-force numpy oracle + property tests.
- `gvl.data_registry.fetch(name)` — download public test/demo datasets.

Full list lives in `python/genvarloader/__init__.py` `__all__`.

## On-disk layout (quick reference)

```
ds.gvl/
├── metadata.json              # version, samples, contigs, ploidy, max_jitter, svar_link?
├── input_regions.arrow        # BED + region index map
├── genotypes/                 # variant_idxs.npy, dosages.npy, variants.arrow
│                              # (absent when sourced from .svar; see svar_link)
│                              # svar2_ranges/ present iff sourced from .svar2 (see svar2_link)
│                              # svar3_meta.json present iff sourced from .svar3 (see svar3_link)
├── intervals/<track>/         # per-sample track data (BigWigs / Table)
└── annot_intervals/<track>/   # sample-independent annotation track data
```

In **format 2.0**, each `intervals/<track>/` (and `annot_intervals/<track>/`) directory stores its intervals as **struct-of-arrays** — three contiguous files `starts.npy` (int32), `ends.npy` (int32), `values.npy` (float32), sharing one `offsets.npy` (int64) — replacing the format 1.x single `intervals.npy` record array. This lets the contiguous memmaps cross the Python→Rust boundary zero-copy. Upgrade a 1.x dataset with `gvl.migrate(path)` (see the format version gate above).

See `docs/source/format.md` for the full schema, versioning, and SVAR-link details.

## Where to look next

| For…                                  | Read…                                                  |
|---------------------------------------|--------------------------------------------------------|
| End-to-end RNA-seq example            | `docs/source/geuvadis.ipynb`                           |
| Splicing tutorial                     | `docs/source/splicing.ipynb`                           |
| Deep-learning eval pipeline           | `docs/source/basenji2_eval.ipynb`                      |
| BED / BigWig / bcftools recipes       | `docs/source/write.md`                                 |
| `Dataset` shapes, ragged/var/fixed    | `docs/source/dataset.md`                               |
| On-disk format + SVAR resolution      | `docs/source/format.md`                                |
| FAQ (`with_*` design, typing)         | `docs/source/faq.md`                                   |
| Auto-generated reference              | `docs/source/api.md` → https://genvarloader.readthedocs.io |
| `gvl.write` / `gvl.update` internals  | `python/genvarloader/_dataset/_write.py`               |
| Write-free `StreamingDataset` internals | `python/genvarloader/_dataset/_streaming.py`         |
| Streaming interval-track (`tracks=`) internals | `python/genvarloader/_dataset/_track_stream.py` |
| `gvl.concat` internals + preconditions | `python/genvarloader/_dataset/_concat.py`, `_concat_validate.py` |
| Sharded-build / merge workflow        | `docs/source/write.md` ("Merging datasets"), `docs/source/faq.md` |
| Track re-alignment internals          | `python/genvarloader/_dataset/_tracks.py`, `_reconstruct.py` |
| Insertion fill internals              | `python/genvarloader/_dataset/_insertion_fill.py`      |
| SVAR back-reference / migration       | `python/genvarloader/_dataset/_svar_link.py`           |
| `.svar3` back-reference / haplotype reads | `python/genvarloader/_dataset/_svar3_link.py`, `_svar3_haps.py` |
| Landmark positions (`with_landmarks`) | `python/genvarloader/_dataset/_landmarks.py`, `src/reconstruct/landmarks.rs`, `docs/source/dataset.md` ("Landmark positions") |
| `PairDataset` (sparse pairs) | `python/genvarloader/_dataset/_pairs.py`, `docs/source/dataset.md` ("Sparse pairs") |
| `Dataset.from_svar3` (write-free open, recipes) | `python/genvarloader/_dataset/_from_svar3.py`, `_recipe.py` |
| `.svar2` back-reference / read-bound wiring | `python/genvarloader/_dataset/_svar2_link.py`, `_svar2_haps.py` |
| `.svar2` sparse range-cache layout (write/read/concat) | `python/genvarloader/_dataset/_svar2_ranges.py` |
| Format 1.x → 2.0 migration internals  | `python/genvarloader/_dataset/_migrate.py`             |
| Flat-buffer ragged containers         | `python/genvarloader/_flat.py`                         |
| Flat variants + alleles types         | `python/genvarloader/_dataset/_flat_variants.py`       |
| Flank fetch + tokenization + windows  | `python/genvarloader/_dataset/_flat_flanks.py`         |
| GPU windows (payload, 2-bit ref, kernels, device loader) | `python/genvarloader/_gpu/`, `docs/source/dataset.md` ("GPU variant windows") |
| GPU haplotypes (`HapPayload`, `DeviceHaps`, `build_haplotypes`, SVAR3 planner) | `python/genvarloader/_gpu/_hap_*.py`, `python/genvarloader/_dataset/_svar3_haps.py`, `src/svar3/plan.rs`, `docs/source/dataset.md` ("GPU haplotypes") |

## Common gotchas

- **Pre-2.0 datasets must be migrated once before opening.** `Dataset.open` rejects any dataset written by genvarloader < 2.0 (or unversioned) with a `ValueError` pointing at `gvl.migrate(path)`. Run it once (in place, idempotent, crash-safe). A dataset written by a *newer* major raises a different `ValueError` asking you to upgrade genvarloader. Note `gvl.migrate` (format upgrade) is **not** the same as `gvl.migrate_svar_link` (SVAR symlink-layout upgrade).
- **`gvl.update` does not hot-reload open datasets.** A `Dataset` instance that was opened before `gvl.update` ran will not see the new track; reopen the dataset to pick it up. The update itself is safe to run while readers are active — each track is published atomically so a reader never sees a half-written track.
- **One `gvl.FigWigs` makes several tracks, and a missing track raises.** `tracks={"a": "total", "b": "unassigned"}` writes `intervals/a/` and `intervals/b/`; a name that collides with another source's (e.g. a `BigWigs("a", ...)`) raises `Duplicate track names`. A sample that has some but not all requested figwig tracks raises at construction (no zero-fill, no silent drop). For a multi-sample file whose track names are e.g. `S0.total`, give each track `sample` and `track` attributes and pass `name_attr="track"`, `tracks=["total"]`.
- **Per-haplotype tracks (`FigWigs(..., haps={"name": ("hap1", "hap2")})`, format 3.1).** `haps[name][i]` must be the signal of genotype ploid `i` (producer's contract; unchecked). Written to `hap_intervals/<name>/`, inactive after `open`: activate with `ds.with_seqs("haplotypes").with_tracks("name")`; each ploid row is realigned on its own haplotype. Anything else (no seqs, `"reference"`, `"variants"`, `realign_tracks=False`, `kind="intervals"`, `unphased_union=True`, splicing, ploidy mismatch) raises `ValueError: Per-haplotype track(s) ...`; `n_intervals`, `write_transformed_track` and `gvl.concat` raise `NotImplementedError`. A 3.0 genvarloader can still `update` a clashing per-sample name into, or `concat` away the hap tracks of, a 3.1 dataset. Limits: at fixed length a haplotype with a deletion reads 0 for its trailing bases (pre-existing, also true of per-sample tracks); SVAR2 refuses fixed-length output with tracks; SVAR2 and SVAR3 left-align indels (an insertion's anchor can shift one base, changing a `Repeat5p` fill).
- **`Dataset.write_annot_tracks` has been removed.** Use `gvl.update(dataset, annot_tracks={"name": source})` instead, or pass `annot_tracks=` to `gvl.write` at creation time.
- **`gvl.Table` is a core public API.** No extra install required. It uses a Rust COITrees overlap engine and is CI-covered. Import it as `gvl.Table` (re-exported from the top-level package).
- **Symbolic / breakend variants are rejected, not skipped.** Remove them before `gvl.write` — e.g. `bcftools view -e 'ALT~"<" || ALT~"\["'` (drop SVs and breakends), or construct the genoray reader with `filter=genoray.exprs.is_biallelic & ~genoray.exprs.is_symbolic & ~genoray.exprs.is_breakend`. SVAR inputs must be built from an already-filtered source, since gvl validates but cannot re-filter a materialized `.svar`. For `.svar2` the same variants are rejected **upstream at `.svar2` conversion time** (genoray), not at `gvl.write` time — the store format cannot represent them at all.
- **`.svar2` has a Phase-1 unsupported-combination matrix.** `min_af`/`max_af`, `annotated` haplotypes, `VarWindowOpt(ref="allele")`, splicing or `var_filter="exonic"` with non-haplotype/track output, reverse-complemented or fixed-length haplotype-realigned tracks, `variants`/`variant-windows` output with jitter (`max_jitter>0` at write or `jitter>0` at read), and `extend_to_length=False` at write time all raise on a `.svar2`-backed dataset (`ValueError`, except `NotImplementedError` for `annotated` haplotypes and haplotype-realigned tracks) instead of silently mis-computing. Plain haplotypes support splicing, exonic filtering, and negative-strand reverse-complementation. `with_seqs("variant-windows")`, flat `"variants"` output with ride-along `flank_tokens`, `dummy_variant`, `unphased_union`, `var_fields`-selected store INFO/FORMAT fields (on both `"variants"` and `"variant-windows"`), and multi-contig `FlankSample` track fills (issue #267) are also supported for `.svar2`. See "`.svar2` — the read-bound sparse variant format" above.
- **`.svar3` supports haplotypes, `variants` output and flat variant windows, and always needs `reference=`.** Haplotype-realigned tracks work (not spliced). `annotated`, spliced variant windows, spliced haplotypes with tracks, haplotype flanks with `unphased_union` or a deferred/device build, `min_af`/`max_af` and `var_filter="exonic"` with tracks raise `ValueError`; `var_filter="exonic"` on haplotypes (plain or spliced) is byte-identical to `.svar`. With `variants` output and variant windows, `var_filter="exonic"`, `dummy_variant`, `unphased_union` and flank tokens work; the exonic filter applies on `.svar3` but is ignored by `.svar`, and haplotype flanks see only the row's own calls (after `var_filter`). INFO/FORMAT `var_fields` are only those the store was converted with (`info_fields=` / `format_fields=`) (`gvl.concat` raises `NotImplementedError`). Variants output never returns calls that miss the jitter-padded region (a documented difference from `.svar`). Do not append to a `.svar3` after `gvl.write` (see "`.svar3`" above).
- **Landmark rows: an array and a `with_region_columns` column use different orders on a subset.** Array rows follow the current `ds.regions`, including its subset. A `with_region_columns` Series or expression follows the full dataset's input order (`ds.to_full_dataset().regions`), whatever the subset. Neither uses the on-disk (sorted) order. `pos == -1` means "not in this haplotype", so mask it before indexing with `pos` (`-1` would read the last base).
- **`Dataset.from_svar3` keeps sample order; `gvl.write` sorts it.** Index samples by name (`ds[:, "S0"]`) when comparing the two. Its `ds.path` is the store; every `to_dataloader` mode works on it (loader processes rebuild it from its recipe, not from `ds.path`).
- **`.svar` datasets written with genoray < 6.2.0 may need a rewrite.** If more than 16 regions on one contig shared their first overlapping variant, genoray's old batch range lookup (unstable sort, d-laub/genoray#233) could swap their extended ends. gvl now requires genoray >= 6.2.0; re-run `gvl.write` for such datasets.
- **Deletions always carry their anchor base.** `.svar2` and `.svar3` do not store it, so gvl reads it from the reference: a pure-deletion ALT is `reference[start]` (`b"G"` for `GTA>G`) on every backend, never `b""`. `.svar2` and `.svar3` variants output needs `reference=` (`ValueError` otherwise).
- Opening a genotypes-only dataset without a `reference=` defaults to the `"variants"` view (`RaggedVariants`), not `"haplotypes"`. Only `"variants"` is available without a reference, and only for `.svar`/BCF/PGEN sources (`.svar2` and `.svar3` variants need one for deletion anchor bases); `with_seqs("haplotypes" | "annotated" | "reference")` raises `ValueError` if no reference was provided.
- `with_insertion_fill` raises unless the dataset has both haplotypes AND tracks active.
- `FlankSample` output is reproducible only for a fixed batching configuration: the RNG mixes in the batch-local query index, so changing `batch_size` (or comparing against `ds[r, s]`) changes the sampled flank values even with the same `base_seed`.
- `min_af` / `max_af` are **deprecated** (`DeprecationWarning`: "min_af/max_af are deprecated and will be removed with SVAR1/SVAR2 support"); filter the VCF/BCF before building the store instead. While they remain, they need a cached `AF` column: `.svar` after `SparseVar.cache_afs()`, or a VCF/BCF source whose header declares `INFO/AF` **and** carries a single AF value per record (`gvl.write()` caches this automatically at index-build time, issue [#317](https://github.com/mcvickerlab/GenVarLoader/issues/317)/[#319](https://github.com/mcvickerlab/GenVarLoader/issues/319); a multi-value record makes the ALT→AF mapping ambiguous, so both written and streaming decline AF — issue [#324](https://github.com/mcvickerlab/GenVarLoader/issues/324)). PGEN has no AF path — always raises. Any AF-less source (uncached `.svar`, AF-less VCF/BCF, PGEN) raises `RuntimeError`; a `.svar2`- or `.svar3`-backed dataset raises `ValueError`. `StreamingDataset.with_settings(min_af=, max_af=)` mirrors the same per-source AF rules — see "`gvl.StreamingDataset`" below.
- `with_len(L)` requires `L + 2·jitter ≤ min(region_length) + 2·max_jitter` — set `max_jitter` accordingly at `write` time.
- Tracks must have unique `.name`; the on-disk layout is `intervals/<name>/`.
- BED `strand` of `.` is treated as `+`. Reverse-complement happens automatically when `rc_neg=True` (default) and `strand == "-"`.
- Splicing is a read-time setting on a *flat* BED of exons — do not pre-concatenate exons before `gvl.write`.
- `extend_to_length=False` at write time will produce haplotypes shorter than the BED region when deletions are present; downstream code must tolerate `<` region length. Not an option for a `.svar2` variant source — `gvl.write(..., variants=<.svar2>, extend_to_length=False)` raises `NotImplementedError`.
- Missing a `dosage` field on a `RaggedVariants` output you expected? Check `var_fields` — `dosage` must be requested explicitly even if `dosages.npy` exists on disk.
- **Allele fields index per-variant, and need `seqpro>=0.22`.** `rv.alt[b][h]` gives one allele per variant, matching `rv.start[b][h]`. On seqpro `<0.22` it returned the group's alleles concatenated as one `bytes` — a mismatch that is invisible for SNP-only data (every allele is 1 byte, so the counts coincide) and only appears once an indel is in the window. gvl requires `seqpro>=0.22`; if you see a concatenated blob, check the installed seqpro version first.
- `FlatRagged` / `FlatVariants` offsets are **int64**. PyTorch nested tensors require int32 offsets — cast with `.astype(np.int32)` or `tensor.to(torch.int32)` before passing to `torch.nested.narrow`.
- `kind="intervals"` cannot be re-aligned: combining it with a variant-aware seq mode (`haplotypes`/`annotated`/`variants`/`variant-windows`) raises unless `with_settings(realign_tracks=False)`. (Breaking change: `haplotypes`+`intervals` previously returned un-realigned intervals silently under the default.)
- `with_insertion_fill` raises when `realign_tracks=False`.
- Variant windows are selected with `with_seqs(gvl.VarWindowOpt(...))` and need `with_output_format("flat")` and a reference genome. Querying in `"ragged"` mode raises. They do **not** inherit flank settings from a `VariantsOpt`. `with_seqs("variant-windows", opt)` still works but warns (`DeprecationWarning`).
- Ride-along flank tokens are configured with `with_seqs(gvl.VariantsOpt(...))`. `with_settings(flank_length=, token_alphabet=, unknown_token=, flank_source=)` still works but warns (`DeprecationWarning`); `with_settings(flank_build=/flank_device=)` raises `TypeError`.
- **Flat ride-along flank tokens need tracks disabled.** `FlatVariants.flank_tokens` (ride-along on `"variants"` output) is only produced on the pure flat variants channel — with active tracks the variants output falls back to ragged `RaggedVariants` (no `flank_tokens`). Call `with_tracks(False)` for the ride-along. `"variant-windows"` may be combined with tracks via `with_settings(realign_tracks=False)` (tracks are returned reference-coordinate alongside the windows output).
- Flank tokens (`FlatVariants.flank_tokens`) and variant windows (`FlatVariantWindows`) are **reference-oriented** — they are NOT reverse-complemented even when `rc_neg=True`. Only the alt/ref allele fields of `FlatVariants` / `RaggedVariants` are RC'd (not their scalar fields, not flank tokens, not windows).
- Token dtype is `uint8` when max token id ≤ 255, else `int32`; offsets are `int64`.
- **Flanks are reference sequence by default.** Use `flank_source="haplotype"` (`VariantsOpt` for the ride-along, `VarWindowOpt` for windows) to get the carrying haplotype's flanks instead. It raises with `unphased_union=True`, and flank bases past the query region still come from the reference.
- **GPU variant windows v1 restrictions.** `device=` (`VarWindowOpt.device`, `VariantsOpt.device`) while indexing inside a DataLoader worker raises `RuntimeError` (use `deferred=True` + `payload.to_device(gpu_ref)`, or `to_dataloader(device=)`). `to_dataloader(mode="buffered"|"double_buffered")` with deferred/device raises `ValueError`, as do `flank_source="haplotype"`, tracks, and `.svar2` with deferred/device. Deferred/device needs `with_output_format("flat")` (`ValueError`). Device-backed outputs raise `TypeError` from `to_ragged`, slicing, `fill_empty_groups`, `reverse_masked`.
- **GPU haplotypes are SVAR3-only.** `with_seqs(gvl.HapOpt(deferred=True / device=... / translate=True))` raises `ValueError` on `.svar`/`.svar2`; with tracks or `to_dataloader(mode="buffered"|"double_buffered")` it raises `ValueError`. `HapOpt` is the kind, so it can never be attached to non-haplotype output; switching kind (or `with_seqs("haplotypes")`) resets it to `HapOpt()`. `HapOpt(translate=True)` also needs a splice map and ragged output (`ValueError`). Copies made by `with_settings(...)` share one RNG, so to compare CPU and device output under random shifts or jitter, open two datasets with the same `rng=` seed.
- `VarWindowOpt(ref="allele")` (bare allele mode) requires REF alleles on disk. `flank_length` ride-along on `FlatVariants` is configured in one `gvl.VariantsOpt(flank_length=, token_alphabet=, unknown_token=)`, which requires all three.
- `dummy_variant` padding applies to **both `"variants"` and `"variant-windows"`** outputs. Setting `dummy_variant=<DummyVariant>` and then indexing with any other kind (`"haplotypes"`, `"annotated"`, `"reference"`, or no seqs) raises `ValueError`. For token fields (`flank_tokens`, `ref_window`/`alt_window`, bare `ref`/`alt`), the dummy fill is all-`unknown_token` — the `DummyVariant.ref`/`.alt` bytes only set the dummy allele's byte-length, not the token value. `dummy_variant=False` with an unsupported output kind is silently ignored.
- A non-`b"N"` `DummyVariant.alt` (or `.ref`) **is reverse-complemented** on negative-strand regions, exactly like a real variant allele. The default `b"N"` is rc-invariant; use it if you want a strand-neutral sentinel.
- `unphased_union=True` + `with_seqs("haplotypes")` / `with_seqs("annotated")` raises — `unphased_union` only applies to `"variants"` / `"variant-windows"` output.
- **`gvl.StreamingDataset` is iterable-only.** `sds[r, s]` raises `TypeError` — use `sds.to_iter(...)` (or `to_dataloader(...)` for torch); there is no `__iter__`. `variants=` accepts `.svar`, `.svar2`, `.svar3`, VCF/BCF (`.vcf[.gz]`/`.bcf`), or PGEN (`.pgen`, biallelic only — multiallelic raises at construction). `with_seqs("variants")` is supported on the SVAR1, VCF, and PGEN backends as of Wave B PR-B1 (#304), byte-identical to the written path (see above); `with_seqs("variant-windows", opt)` is supported on the same three backends as of Wave B PR-B4 (#304), returning `dict[str, Ragged]` (see above); `with_settings(var_fields=[...])` is supported on the same three backends as of Wave B PR-B3a (#304), for BOTH `"variants"` and (as of #328) `"variant-windows"` output; `with_settings(min_af=, max_af=)` is supported on the same three backends as of Wave B PR-B2 (#317/#319) — see above. `with_seqs("reference")`, `with_len("variable")`, and `num_workers > 0` all raise `NotImplementedError`/`ValueError`. `with_len(int | "ragged")`, `with_settings(jitter=, rng=, deterministic=, min_af=, max_af=, var_fields=[...])`, `with_seqs("annotated")`, `with_seqs("variants")`, and `with_seqs("variant-windows", opt)` are supported for the SVAR1, VCF, and PGEN backends; the `.svar2` backend is currently `with_seqs("haplotypes")`-only, `jitter=0`, ragged output only (combining a `.svar2` source with `jitter>0`, `with_len(<int>)`, `with_seqs("annotated")`, `with_seqs("variants")`, `with_seqs("variant-windows", opt)`, or `min_af`/`max_af` raises `NotImplementedError`). **`unphased_union` and `dummy_variant` are not supported at all on `StreamingDataset`** — `StreamingDataset.with_settings` has no such parameters (unlike `Dataset.with_settings`, which supports both for `"variants"`/`"variant-windows"` output — see the `dummy_variant`/`unphased_union` gotchas above), so passing either raises a plain `TypeError`, not a `NotImplementedError` guard. See "`gvl.StreamingDataset` — write-free streaming (SVAR1 + SVAR2 + SVAR3 + VCF/BCF + PGEN + tracks)" above. `tracks=` is separate from `variants=` and works with or without it — see "Interval track streaming (`tracks=`, issue #279)" above for shape/ordering/guard rules, and note that `to_iter()` yields a `(haplotypes, tracks)` pair when a variant source and tracks are both active, tracks alone when there is no variant source.
- **`gvl.StreamingDataset(max_mem=...)` bounds read-window memory, not generation.** `max_mem` (default `"512MB"`) only sizes the offsets buffer for the read window; the per-batch haplotype output is bounded separately by `to_iter`'s `batch_size`. Both are cohort-size-independent, but they are two different budgets, not one.
- **The `.svar2` range-cache write-time accumulator is not bounded by `max_mem`.** `gvl.write`
  with a `.svar2` source builds the permanent `genotypes/svar2_ranges/` cache as a sparse
  region-CSR table — 28 bytes per non-empty `(region, sample, ploid)` window, ~504 MB for the
  All of Us chr22 grid, small at cohort scale (see `format.md`). The remaining memory surprise
  is at write time: `max_mem` bounds the genoray chunk stream but not the per-contig entry
  accumulator, which peaks at roughly 60 bytes per entry on the largest contig — the per-chunk
  `(region int32, cell int32, 24-byte entry)` blocks plus the merged `(cell, entry)` output live
  at the same time (~1.1 GB at chr22, low single-digit GB on the largest contigs).
- **`Dataset.samples` is sorted lexicographically, not numerically.** Cohorts with integer-like IDs of mixed digit counts come out in an order that differs from the numeric sort a phenotype table typically has (`"1000" < "999"` as strings). A positional join between the two is silently wrong; join on the sample name.
- **`gvl.concat` requires one shared variant source and at least two inputs.** Mismatched variant
  sources (checked by fingerprint, not just backend type), `axis="regions"` with differing sample
  sets/order, or `axis="samples"` with differing regions or overlapping samples all raise
  `ValueError` before any bytes move. It moves roughly the full merged-dataset size at
  sequential-IO speed — not a routine step.

## Maintaining this skill

Whenever a PR changes the **public API** (anything in `python/genvarloader/__init__.py` `__all__`, or the docstring/signature of `gvl.write`, `Dataset.open`, or any `Dataset.with_*` method), the author must also update this `SKILL.md`. New public symbols, removed symbols, renamed args, changed defaults, and new output modes are all in scope. CLAUDE.md enforces this as part of the contribution checklist.
