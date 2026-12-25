# FAQ

## Why does a Dataset return "Ragged" objects and what are they?

For why, see ["What's a `gvl.Dataset`?"](dataset.md). [`Ragged`](api.md#genvarloader.Ragged) arrays are similar to NumPy arrays except that the final axis is a variable size. For example, a 2D ragged array might look like:

:::{image} _static/ragged.svg
:alt: A 2D ragged array with 3 rows.
:align: center
:width: 150
:::

To store this, a [`Ragged`](api.md#genvarloader.Ragged) array minimally consists of two NumPy arrays: a 1D array `data` with shape `(size)` containing the values, and another 1- or 2-D array `offsets` with shape `(n_rows+1)` or `(2, n_rows)`, respectively, specifying the start and end position (exclusive) of every row's data in the `data` array. We could thus create the above example:

```python
data = np.array([1, 2, 3, 4, 5, 6])
offsets = np.array([0, 2, 3, 6])
shape = (3,)
ragged = gvl.Ragged.from_offsets(data, shape, offsets)
# [
#     [1, 2],
#     [3],
#     [4, 5, 6]
# ]
```

Ragged arrays are backed by [`seqpro`](https://github.com/ML4GLand/SeqPro)'s `Ragged` type (a Rust-backed `_core.Ragged`). GVL computes on the `data` and `offsets` buffers directly in Rust, which is relatively straightforward (i.e. iterating over the rows of `data` via the `offsets` array). (Earlier releases subclassed [Awkward Arrays](https://github.com/scikit-hep/awkward); GVL no longer depends on `awkward`.)

.. note::

    GVL Datasets can also return several other kinds of objects, see the [API reference](api.md#containers) for more details.

## I have multiple tracks per sample, how can I add them?

If you provide multiple BigWigs to [`gvl.write()`](api.md#genvarloader.write), all of them can be returned simultaneously from the resulting [`Dataset`](api.md#genvarloader.Dataset) and placed along the track axis, sorted by name. By default, a Dataset sets all tracks to active when opened. i.e. tracks have shape `(batch, tracks, [ploidy], length)`. For example:

```python
import genvarloader as gvl

pos_strand = gvl.BigWigs.from_table("pos", "pos_strand.tsv")
neg_strand = gvl.BigWigs.from_table("neg", "neg_strand.tsv")
gvl.write(
    "path/to/dataset.gvl", bed="path/to/regions.bed", tracks=[pos_strand, neg_strand]
)
```

## How does GVL handle negative stranded regions provided to [`gvl.write()`](api.md#genvarloader.write)?

By default, GVL will automatically reverse (and complement) negative stranded regions. You can modify this behavior using
[`gvl.Dataset.with_settings()`](api.md#genvarloader.Dataset.with_settings) and setting `rc_neg` to False.

## How does GVL handle unphased genotypes?

GVL assumes all genotypes are phased and will not warn you if any genotypes are unphased. Generally, unphased
genotypes cannot be resolved into haplotypes so we make this simplifying assumption. If you aren't sure whether your genotypes are phased, it is relatively easy to inspect from the CLI using [bcftools view](https://samtools.github.io/bcftools/bcftools.html#view) or [plink2](https://www.cog-genomics.org/plink/2.0/basic_stats#pgen_info):

```bash
# for VCF, -p filters for records where all samples are phased
bcftools view -Hp $vcf | wc -l
# returns number of phased records

# for PLINK
plink2 --pgen-info $prefix
```

## How do I control how many threads GVL uses?

GVL's read path (haplotype reconstruction and track re-alignment) is parallelized in Rust with [rayon](https://github.com/rayon-rs/rayon). By default it uses one worker per available CPU, detected from the Linux cgroup cpuset (`sched_getaffinity`) so it respects container limits, and falling back to `os.cpu_count()` elsewhere. Three environment variables tune this:

- **`GVL_NUM_THREADS`** — set the worker count explicitly (e.g. `GVL_NUM_THREADS=4`). Overrides cgroup detection. Resolved once, on first use, so set it before your first GVL call.
- **`GVL_FORCE_PARALLEL`** (**deprecated**; use `ds.with_settings(parallel=True)`, see below. Still honoured for one release, with a `DeprecationWarning`) — set to a truthy value (`1`, `true`, `yes`, `on`) to force the multithreaded paths even on small inputs. By default GVL runs a batch serially when its output is under 1 MiB, because thread overhead would dominate; this bypasses that size gate. Mainly useful for benchmarking. The gate is an **absolute** byte floor — it does not scale with `GVL_NUM_THREADS`, so raising the worker count never pushes a batch back onto the serial path. This variable sets the *default*; a dataset that states its own policy overrides it (see below).
- **`RAYON_NUM_THREADS`** — GVL **overwrites** this with its own resolved count so an inherited value (e.g. baked into a base image) can't defeat the cgroup-aware cap. To size the pool yourself, use `GVL_NUM_THREADS` instead.

### Setting parallelism in code instead of the environment

Environment variables configure a whole process, which means a script's parallelism can't be determined by reading the script — a value in a shell profile, a Dockerfile, or a SLURM template changes how it runs. To state the policy where a reader can see it, set it on the dataset:

```python
ds = ds.with_settings(parallel=False)   # True | False | "auto"
```

- `True` — always hand batches to rayon, whatever their size.
- `False` — always run serial.
- `"auto"` (default) — decide per batch from the output size, deferring to the deprecated `GVL_FORCE_PARALLEL`.

**An explicit `True`/`False` beats the deprecated `GVL_FORCE_PARALLEL`.** Precedence is *explicit setting > environment > size gate*, so a script that says `parallel=False` runs serial no matter what the environment says. Datasets that never set it stay on `"auto"` and behave exactly as before.

The setting is per-dataset and travels with it, including into dataloader worker processes. One exception: in a **forked** process, such as a worker of `ds.to_dataloader(num_workers=...)` under the default fork start method, gvl's own Rust kernels, SVAR3 reads, and the padding and reverse-complement of sequence outputs run serially, whatever the setting or `GVL_FORCE_PARALLEL`. Rayon's thread pool does not survive a fork, so a parallel call in a forked worker could hang; the worker processes already supply the parallelism.

A few kernels outside gvl's control can still go parallel in a forked worker:

- genoray's SVAR2 batch gather, on large batches (it applies its own size gate).
- seqpro's ragged `concatenate`, used when variant outputs fill empty groups, and seqpro's `to_packed` on buffers over 4 MB.

If workers hang in one of those, use `num_workers=0` (gvl's reads are already multithreaded) or a spawn start method.

`gvl.StreamingDataset.with_settings(parallel=...)` takes the same values with the same precedence, and `StreamingDataset.parallel` reports the current one. Two details are specific to streaming:

- **The policy is established per batch, not for the whole loop.** `to_iter` is a generator, and a generator shares its caller's context, so holding the policy across the `yield` would silently re-policy whatever you do between batches — including reads of an unrelated `"auto"` dataset. It is set around each advance of the stream and released before the batch is handed back, so inside your `for` body the ambient policy is whatever it was outside the loop.
- **Under `"auto"`, the `.svar`/VCF/PGEN engines stay parallel.** Those engines take a single parallel-or-not decision when the engine is built, which then governs every batch it produces, so there is no per-batch size to gate on. The `.svar2` super-batch and the track re-alignment kernels do apply the size gate per batch. An explicit `True`/`False` is honored by all of them.

```{note}
This governs *whether* to parallelize, not how many threads to use. The worker count is fixed at import from `GVL_NUM_THREADS`, because rayon reads it when its global thread pool initializes — so it cannot be varied per dataset.
```

## Can I use a `.svar3` store as my variant source?

Yes, for haplotypes, `variants` output and variant windows. `gvl.write(variants="cohort.svar3")` links the dataset to a pre-built genoray `.svar3` store and queries it at read time, with no write-time genotype cache. Haplotypes are byte-identical to a `.svar` dataset of the same data, including spliced haplotypes and `var_filter="exonic"`. `with_seqs("variants")` (ragged or flat, with `var_fields` drawn from `alt`, `ilen`, `start`, `ref` and whichever INFO/FORMAT fields the store was converted with via `info_fields=` / `format_fields=`; see `ds.available_var_fields`) matches a `.svar` dataset too, except that a call which does not overlap the jitter-padded region is never returned (see [dataset.md](dataset.md#variants-from-an-svar3-store)). `variants` output and variant windows (`with_seqs(gvl.VarWindowOpt(...))`, CPU, `deferred=True` or `device=`) also support `dummy_variant`, `unphased_union`, reference flank tokens, haplotype-source flanks (`flank_source="haplotype"`, CPU only) and `var_filter="exonic"`. Two differences from `.svar`: `.svar3` applies the exonic filter to `variants` output and to variant windows (a call is kept when its reference span lies inside the region or exon), while `.svar` ignores it there; and `.svar3` haplotype flanks see only that row's own calls (the calls its haplotype is built from, after `var_filter`). Haplotype-realigned tracks (`with_seqs("haplotypes").with_tracks(...)`) are supported and byte-identical to `.svar`, with every `output_length`, jitter, `rc_neg` and insertion-fill strategy, except with spliced haplotypes. Annotated haplotypes, spliced haplotypes with tracks, `var_filter="exonic"` with tracks, spliced variant windows, haplotype flanks combined with `unphased_union` or with `deferred=True` / `device=`, and `min_af`/`max_af` raise `ValueError`. `min_af`/`max_af` are deprecated on every backend (they emit a `DeprecationWarning` and will be removed with SVAR1/SVAR2 support): filter the VCF/BCF before conversion instead, e.g. `bcftools view -i 'AF>=0.1'`. `gvl.concat` does not support `.svar3` datasets yet. Open a `.svar3` dataset with `reference=`: haplotypes are built from it, and `variants` output reads each deletion's anchor base and the `ref` allele from it. Without one, indexing raises `ValueError`. Build the store with `genoray.SparseVar3` (genoray 6.4.0 or later, gvl's minimum, which also writes and reads compressed cold stores). Do not append samples or sites to the store after `gvl.write`: the dataset is then rejected on open and you must re-run `gvl.write`. See [write.md](write.md) for the details.

You can also skip `gvl.write` entirely: `gvl.Dataset.from_svar3("cohort.svar3", "rois.bed", reference="ref.fa")` opens the store directly over your regions and reads the same haplotypes and variants. `reference=` is required. Nothing is written and opening does not scan the cohort, so this is the recommended path for very large cohorts. See [dataset.md](dataset.md#opening-an-svar3-store-without-writing).

## Should I use `.svar` or `.svar2` as my variant source?

**Rewrite older `.svar` datasets with many regions per contig.** genoray before 6.2.0 could swap the extended ends of regions when more than 16 regions on one contig shared their first overlapping variant (an unstable sort in its batch range lookup, [d-laub/genoray#233](https://github.com/d-laub/genoray/issues/233)). gvl now requires genoray 6.2.0 or later. If you wrote a `.svar`-backed dataset with an older genoray and your BED has such regions, re-run `gvl.write`.

Both are sparse columnar variant archives from [`genoray`](https://github.com/mcvickerlab/genoray) that `gvl.write(variants=...)` accepts alongside BCF/PGEN; see [write.md](write.md) for how to build one. The two differ in their read-time behavior:

- **`.svar`** reconstructs by building an interval search tree over the queried window and a per-read dense union of the overlapping variants.
- **`.svar2`** reconstructs via a **read-bound** path: `gvl.write` caches the var-key window for each `(region, sample, ploid)` that holds a variant, at write time — small at cohort scale (~504 MB for the All of Us chr22 grid; see the layout and size details in `format.md`) — and `Dataset.__getitem__` gathers directly off that cache and calls all-Rust kernels — it builds **no interval search tree and no dense union per read**. `.svar2` stores are also typically smaller on disk than `.svar`, especially for large cohorts.

`.svar2` is Phase-1 scope: a handful of combinations (`annotated` haplotypes, `min_af`/`max_af`, `VarWindowOpt(ref="allele")`, fixed-length haplotype-realigned tracks, spliced `variant-windows`, and `variants`/`variant-windows` output with jitter) aren't wired yet and raise an error (`ValueError`, except `NotImplementedError` for `annotated` haplotypes and haplotype-realigned tracks) rather than silently mis-computing. Haplotype and `variants` output support splicing, `var_filter="exonic"`, and negative-strand reverse-complementation. `"variant-windows"` output, flat `"variants"` output (`with_output_format("flat")`, returning `FlatVariants` with the ride-along `flank_tokens`), `unphased_union` (for both `"variants"` and `"variant-windows"`), `dummy_variant`, and `var_fields`-selected store INFO/FORMAT fields (also for both, when the `.svar2` was written with them) are also supported. See the `genvarloader` skill's `.svar2` section or `docs/source/format.md` for the full list. Everything else — haplotypes, tracks, and variants/variant-windows at any supported jitter/output-length combination — is byte-identical between the two backends.

A pure deletion's ALT is its anchor base on both backends (e.g. `b"G"` for `GTA>G`). genoray's `.svar2` format stores the atomized empty ALT (`b""`), but gvl reads the anchor base from the reference and never emits an empty deletion ALT, in `RaggedVariants.alt` / `FlatVariants.fields["alt"]` from `with_seqs("variants")` and in the `alt` field of `"variant-windows"` with `VarWindowOpt(alt="allele")`. This is why `.svar2` variants output needs `reference=` at `Dataset.open`: without one, `Dataset.open` still succeeds (tracks-only use works), but `with_seqs("variants")` and indexing raise `ValueError` naming `reference=`. The variant's `start` and `ilen` are the same on both backends, so the ride-along `FlatVariants.flank_tokens` are byte-identical, as are the flanked windows (`alt_window` is the reference with that variant applied, e.g. `flank5 . G . flank3`) and reconstructed haplotypes.

## Where is my splice site in each haplotype?

Indels upstream of a site move it to a different index on each haplotype. On a `.svar3` dataset, [`Dataset.with_landmarks()`](api.md#genvarloader.Dataset.with_landmarks) takes the genomic coordinates of splice sites, TSSs or any other bases of interest, and each haplotype read also returns their indices (`-1` where the haplotype lacks the base). This needs unspliced `"haplotypes"` output, so use windows around the sites as regions rather than `splice_info`. See [Landmark positions](dataset.md#landmark-positions).

## How do I load only some (region, sample) pairs?

Use [`gvl.PairDataset`](api.md#genvarloader.PairDataset). `gvl.PairDataset.from_svar3("cohort.svar3", "pairs.parquet", "ref.fa")` reads a table with one row per pair (`chrom`, `chromStart`, `chromEnd`, `sample` and optionally `strand`) and opens only the regions and samples it names. `gvl.PairDataset(ds, r_idx, s_idx)` does the same over any unspliced `Dataset`, with labels in an optional `table=`. Both are indexed by pair and have a `to_dataloader()`; with `return_indices=True`, `pairs.table` gives the labels of each batch. If every region uses the same samples, `Dataset.subset_to()` is enough. See [Sparse pairs](dataset.md#sparse-pairs).

## Can variant flanks show the sample's haplotype instead of the reference?

Yes. By default the ride-along `FlatVariants.flank_tokens` and the `ref_window`/`alt_window` of `"variant-windows"` take their flanking bases from the reference genome. Set `flank_source="haplotype"` to take them from the haplotype that carries the variant instead, so neighbouring SNPs and indels on the same haplotype show up in the flanks:

```python
# ride-along flank tokens on flat "variants" output
fopt = gvl.VariantsOpt(
    flank_length=128, token_alphabet=b"ACGT", unknown_token=4, flank_source="haplotype"
)
fv = ds.with_output_format("flat").with_seqs(fopt)[0, 0]

# variant windows
opt = gvl.VarWindowOpt(
    flank_length=128, token_alphabet=b"ACGT", unknown_token=4, flank_source="haplotype"
)
win = ds.with_output_format("flat").with_seqs(opt)[0, 0]
```

With haplotype flanks, `alt_window` is exactly the haplotype around the variant (`flank5 . ALT . flank3`), and `ref_window` is the same haplotype context with only the focal variant reverted to REF. Flanks follow gvl's haplotype reconstruction: variants are applied left to right, and a variant that overlaps an earlier applied one is not on the haplotype. Such a variant's flanks are the haplotype around its reference position.

Notes:

- Flanks only see the variants returned for the query region. Flank bases that extend past the region use the reference, not variants outside the region.
- `flank_source="haplotype"` cannot be combined with `with_settings(unphased_union=True)`, because a union row mixes both haplotypes and has no single haplotype context. The combination raises a `ValueError`.
- Haplotype flanks cost about the same as reference flanks. In kernel benchmarks they take 0.94–1.7x the time of reference flanks; the extra work is building a short per-row haplotype buffer.

## Can I build a dataset in parallel shards and merge them?

Yes. Split your BED across jobs, `gvl.write` one dataset per shard, then merge with
[`gvl.concat(out, shards, axis="regions")`](api.md#genvarloader.concat). All shards must be
written from the same variant source (same PGEN/VCF table, or the same `.svar`/`.svar2` store)
and have identical samples in identical order. See "Merging datasets" in the
[write guide](write.md) for the cost model and the `axis="samples"` alternative (merging disjoint
cohorts over shared regions).

## How can I get personalized protein/spliced RNA sequences?

Write a dataset from an exon-level BED containing transcript and exon-order columns,
then open it with `splice_info`. Use `var_filter="exonic"` to
drop variants whose reference span crosses an exon boundary:

```python
ds = gvl.Dataset.open(
    "transcripts.gvl",
    reference="ref.fa",
    splice_info=("transcript_id", "exon_number"),
    var_filter="exonic",
).with_seqs("haplotypes")
```

This works with `.svar`, `.svar2` and `.svar3` variant sources. Negative-strand transcripts
are reverse-complemented automatically when the BED includes `strand="-"`. See
the [splicing guide](splicing.html) for BED construction and output shapes.

For protein, translate the spliced haplotypes. On an `.svar3` dataset,
`with_seqs(gvl.HapOpt(device=..., translate=True))` does this on the GPU (see "Spliced haplotypes as
protein" in the [dataset guide](dataset.md)). Either way the result is the real protein
only when the BED holds CDS segments (as `gvl.get_splice_bed` writes; UTRs shift the
reading frame) and `rc_neg=True` (the default) reverse-complements minus-strand transcripts.

Use `.with_seqs("variants")` on the same dataset to receive one complete
`RaggedVariants` cell per `(transcript, sample, phase)`. GVL performs the exon
queries, exonic filtering, decode, and transcript regrouping internally; callers
do not need to iterate over or concatenate exons.

<!-- Example of variable length regions

Example of spliced gvl.write() and enabling splicing

Example of SeqPro translate for RNA and AA -->

## Can I use gvl without writing a dataset first?

Yes, for haplotype output: [`gvl.StreamingDataset`](api.md#genvarloader.StreamingDataset) reconstructs haplotype batches directly from a live variant source, with no [`gvl.write()`](api.md#genvarloader.write) call and no `.gvl` directory written to disk. `variants=` accepts a `.svar` (SparseVar/SVAR1) store, a `.svar2` (SparseVar2/SVAR2) store, a VCF/BCF path (`.vcf`, `.vcf.gz`/`.vcf.bgz`, `.bcf`; indexed, same preprocessing requirements as `gvl.write` — see [write.md](write.md)), or a PGEN file-set (`.pgen` with sibling `.pvar`/`.psam`; **biallelic only**). The VCF/BCF and PGEN paths go through a shared Rust engine (`RecordStreamEngine`); VCF/BCF is decoded window-by-window via genoray's Rust `VcfRecordSource → ChunkAssembler → DenseChunk` pipeline, PGEN via `PgenRecordSource → ChunkAssembler → DenseChunk`. For the VCF/BCF path specifically, atomization (biallelic split) is applied automatically on read, but left-alignment and REF/check-ref are **not** performed and **not** validated — un-normalized input is silently accepted (no error) and will break byte-identical parity, so pre-normalizing with `bcftools norm` as `gvl.write` expects is on you. The `.svar`/`.svar2` paths, by contrast, are built from stores that were already validated at build time. The PGEN path sits in between: multiallelic input **is** validated and rejected loudly at construction (before any decode), but left-alignment is not independently re-checked — build the file-set from already bcftools-norm'd input with `plink2 --make-pgen`.

```python
sds = gvl.StreamingDataset(
    "rois.bed", reference="ref.fa", variants="normed.svar", max_mem="512MB"
).with_seqs("haplotypes")
# or: variants="normed.vcf.gz" / "normed.bcf" -- reads VCF/BCF directly, no .svar needed
# or: variants="normed.pgen" -- reads a plink2 file-set directly, biallelic only

for data, region_idxs, sample_idxs in sds.to_iter(batch_size=32):
    ...
```

Haplotype output — and `with_seqs("annotated")`/`with_seqs("variants")` output — is byte-identical to writing a dataset and indexing it (`gvl.write(...)` + `Dataset.open(...)[r, s]`, at `jitter=0`, on the SVAR1/VCF/PGEN backends; `.svar3` haplotype and variant output is byte-identical to `Dataset.from_svar3` and to a written `.svar3` dataset) — you're trading the write step for a slower per-epoch read, since `StreamingDataset` re-reads the live source on every window instead of hitting a pre-indexed on-disk dataset. It's a good fit for one-shot inference or when you can't afford (or don't want) the `gvl.write()` step; for repeated-epoch training, a written [`Dataset`](api.md#genvarloader.Dataset) is still faster. `with_len(int)` fixed-length output is also byte-parity-gated at `jitter=0`; `jitter>0` is a reproducible rng-seeded *augmentation*, not parity, with a written `Dataset` (see below).

**Streaming VCF/BCF requires htslib**, statically linked into gvl's wheel (genoray's `conversion` feature); no separate install step, but it means htslib is now a hard runtime requirement of the package, not just an internal detail of `gvl.write`'s own VCF ingestion.

`StreamingDataset` is currently narrower than `Dataset`: it accepts `.svar`, `.svar2`, `.svar3` (hot or cold/compressed stores), VCF/BCF, and PGEN (biallelic only) variant sources, and it's **iterable-only** — `sds[r, s]` raises `TypeError` because iteration order is fixed by the data layout. `sds.to_iter(...)` is the one entry point; `to_torch_dataset()` and `to_dataloader()` are thin wrappers over it. Iteration is region-major, read one window at a time so each read stays within one contig; `to_iter(..., return_indices=True)` (the default) rides along `(region_idxs, sample_idxs)` in your original BED-row order. `sample_idxs` index into `sds.samples` (lexicographically-sorted sample names, matching `gvl.write()`), not the variant source's native column order.

As of Wave A (issue [#277](https://github.com/mcvickerlab/GenVarLoader/issues/277)), output-mode breadth for the **SVAR1, VCF, and PGEN** backends includes:

- `with_len(length: int | "ragged")` — `"ragged"` (default) or a fixed positive `int`. Unlike `Dataset.with_len`, `"variable"` is **not** accepted — `to_iter` always yields `Ragged`, so pad the output yourself for a dense array.
- `with_settings(jitter=, rng=, deterministic=)` — read-time jitter, mirroring the relevant subset of `Dataset.with_settings` (note `rng`, not `seed`). `jitter>0` is a **reproducible rng-seeded augmentation** (translation-only window shift; not a per-hap sub-shift yet — `deterministic` is a documented Wave A deferral with no effect yet), **not byte-parity** with a written `Dataset`; only `jitter=0` is parity-gated. `jitter>0` requires the default engine prefetch mode (raises if combined with `readahead`).
- `with_seqs("haplotypes" | "annotated")` — `"annotated"` returns `RaggedAnnotatedHaps`. `var_idxs` are dataset-global on every record backend (SVAR1, PGEN, VCF), including narrowed windows and later contigs ([#305](https://github.com/mcvickerlab/GenVarLoader/issues/305)). For a VCF source the global ids come from the `.gvi` index (built on first use, like `gvl.write`) plus a one-time scan of each contig the first time a window touches it.

The **`.svar2`** backend does not yet support these Wave A knobs: it is currently `with_seqs("haplotypes")` only, `jitter=0` only, and ragged output only — combining a `.svar2` source with `jitter>0`, `with_len(<int>)`, or `with_seqs("annotated")` raises `NotImplementedError` (SVAR2 Wave A support is a known follow-up).

`with_seqs("variants")` returns `RaggedVariants` (default fields `alt`/`start`/`ilen`, region-clipped, byte-identical to the written path) on the SVAR1, VCF, and PGEN backends — `.svar2` remains `with_seqs("haplotypes")`-only. `"reference"` output is **not yet implemented** for `StreamingDataset` (later Wave B, issue [#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)); `with_seqs` raises `NotImplementedError` for `"reference"`. See the `genvarloader` skill for the full scope.

**`with_seqs("variant-windows", opt)`** (Wave B PR-B4, issue [#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)) is wired for the SVAR1, VCF, and PGEN backends too (`.svar2` raises `NotImplementedError` immediately, at `with_seqs` config time). It requires an `opt` (`gvl.VarWindowOpt`, same as the written path). Unlike the written path's `Dataset.with_seqs("variant-windows", opt)[r, s]`, which returns a `FlatVariantWindows`, streaming yields a plain `dict[str, Ragged]` per batch — `start`/`ilen` (one ragged axis) plus whichever of `ref_window`/`alt_window` or `ref`/`alt` `opt` selected (two ragged axes: variant count AND per-variant window length). Byte-identical to `Dataset.open(...).with_output_format("flat").with_seqs("variant-windows", opt)[r, s].to_ragged()` at `jitter=0`. `var_fields` ride-alongs are supported here as of issue [#328](https://github.com/mcvickerlab/GenVarLoader/issues/328) (same columns as `"variants"` output, `ilen` omitted when not requested). **Still not combinable with `min_af`/`max_af`, `unphased_union`, or `dummy_variant`**: AF filtering raises the same `NotImplementedError` guard as every other non-`"variants"` output kind; `unphased_union`/`dummy_variant` aren't parameters `StreamingDataset.with_settings` accepts **at all** (unlike the written `Dataset`, which supports both for `"variant-windows"` output), so passing either raises a plain `TypeError`, not a documented guard. See [dataset.md](dataset.md) for the full shape/dtype details.

**`var_fields` applies to the two variant output kinds** — `with_seqs("variants")` (Wave B PR-B3a/PR-B3b, issue [#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)) and `with_seqs("variant-windows", opt)` (issue [#328](https://github.com/mcvickerlab/GenVarLoader/issues/328)). Combining `with_settings(var_fields=[...])` with a haplotype or annotated output kind raises `NotImplementedError`, but not until **iterate time** (when `to_iter` is called); `with_settings` itself accepts the combination and only the subsequent iteration fails. The requestable set (`available_var_fields`) is backend-derived rather than read from an on-disk schema: SVAR1 offers its numeric index columns (e.g. `AF`) plus `ref`, plus `dosage` (iff the store has a cached `dosages.npy`) and any genoray custom per-call FORMAT column (e.g. `mutcat`); VCF/BCF offers every numeric INFO field the live header declares plus `ref`; PGEN offers only `ref` (no INFO path). Not everything advertised is servable yet — `servable_var_fields` narrows that set. On SVAR1, `dosage`/custom FORMAT columns **are** servable (Wave B PR-B3b): they ride the store's per-call CSR position, gathered element-for-element alongside `start`/`ilen`, and their native on-disk dtype (e.g. `mutcat`'s `int16`) is preserved exactly rather than coerced. What remains unservable on SVAR1 is a numeric **INDEX** column like `AF` — still deferred follow-up work, not part of PR-B3b's scope; unlike the output-kind guard above, this check DOES fire eagerly, at `with_settings` time, raising `NotImplementedError`. For a VCF/BCF source, streaming's `available_var_fields` can be a strict superset of a written `Dataset`'s for the same source: `gvl.write()` only ever persists one numeric INFO column (`AF`) into a queryable written schema, so any other declared numeric INFO field (e.g. an Integer `DP`) is streaming-only — requesting it from a written `Dataset` raises `ValueError`. See [dataset.md](dataset.md) for the full table and caveat.

**`min_af`/`max_af` filtering** (Wave B PR-B2, issue [#317](https://github.com/mcvickerlab/GenVarLoader/issues/317)) is wired for `with_seqs("variants")` via `with_settings(min_af=, max_af=)`, mirroring `Dataset.with_settings` (inclusive bounds; raises `NotImplementedError` for any other output kind). The AF source is per-backend:

| Backend | AF source | If unavailable |
|---|---|---|
| SVAR (`.svar`) | `.svar` index, after `SparseVar.cache_afs()` | `RuntimeError` |
| VCF/BCF | `INFO/AF` header field, read live (needs a **single** AF value per record) | `RuntimeError` |
| PGEN | not supported (no INFO in a PGEN record stream) | `RuntimeError` (always) |

The streaming guard raises the **same** `RuntimeError` message as the written `Dataset` path when AF isn't available. `gvl.write()` also now caches an `AF` column into a written `.gvi` index for any VCF/BCF source whose header declares `INFO/AF` (see [write.md](write.md)), so a written `Dataset` built from that same source can AF-filter too — streaming and written stay interchangeable because both read the same `INFO/AF` field. Both also apply the same **single-value** requirement: if any record's `INFO/AF` carries more than one value the ALT→AF mapping is ambiguous (e.g. a `bcftools norm -m` split that left a `Number=.` `AF` un-subset), so both decline AF and raise the guard — see [write.md](write.md) and issue [#324](https://github.com/mcvickerlab/GenVarLoader/issues/324). Streaming resolves this lazily, on the first AF-filtered iteration, so a stream that never AF-filters pays no scan. AF-less VCFs/BCFs, and PGEN sources, are unaffected on both sides.

**Peak memory does not scale with cohort size.** The `max_mem` constructor argument (default `"512MB"`; an int byte count or a size string like `"1g"`/`"2GiB"`) bounds the read window's offsets buffer, which `StreamingDataset` chunks over regions and samples so it stays within budget regardless of how many samples the dataset has. Generation is separately bounded by `to_iter`'s `batch_size`: each window is read once, then reconstructed one `batch_size` slice at a time, so haplotype output is never materialized for a whole window at once. Peak memory is therefore `max_mem` (offsets) + `batch_size` (output) — neither term grows with cohort size.

**Don't set `num_workers` to parallelize a `StreamingDataset`.** For a `.svar2` source, haplotype reconstruction is already parallelized *inside Rust* — each window's rows are reconstructed in coarse super-batches dispatched across all cores by a GIL-free kernel — so one iterator saturates the machine on its own. `to_dataloader(num_workers>0)` raises: worker-process sharding would just pile per-worker RAM, IPC, and idle-core overhead on top of work Rust already does. The super-batch is `max_mem`-bounded (no extra peak memory) and iteration order is fixed regardless of core count, so results are reproducible — the `(region_idxs, sample_idxs)` returned with each batch identify every row.

## Why aren't the methods `with_len()`, `with_seqs()`, etc. combined into `with_settings()`?

These methods modify the type of output returned by a `gvl.Dataset`. In order to allow type checkers like mypy and pyright to know how these settings modify state, they are given their own methods. As a result, if you use a type checker, you will have access to an improved developer workflow with compile-time errors for many common issues. For example, using an incompatible transform or unpacking return values into the wrong number of arguments.

## Why does `device=` raise a `RuntimeError` inside a DataLoader worker?

Setting `VarWindowOpt(device=...)`, `VariantsOpt(device=...)` or `gvl.HapOpt(device=...)` (all passed to `with_seqs`) makes `ds[...]` build tokens (or SVAR3 haplotypes) on the GPU. Indexing from inside a `torch.utils.data.DataLoader` worker would initialize CUDA in a forked or spawned worker process, which is unsafe, so gvl raises `RuntimeError` there. Keep the workers on the CPU and move only the final step to the GPU, in one of two ways:

- `ds.to_dataloader(device="cuda:0")` (or set the device on the options and call `to_dataloader()`): workers build CPU `WindowPayload` / `HapPayload` objects and the main-process iterator builds the device tensors.
- Set `deferred=True` on the option (`VarWindowOpt`, `VariantsOpt` or `gvl.HapOpt`), iterate your own `DataLoader` over the payloads, and call `payload.to_device(gpu_ref)` in the main process.

See the "GPU variant windows" and "GPU haplotypes" sections of `dataset.md`.
