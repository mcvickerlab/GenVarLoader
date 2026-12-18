# How to write a `Dataset`

Depending on your needs, you'll potentially need to normalize variants and prepare a mapping from sample names to BigWig files before you can write a [`Dataset`](api.md#genvarloader.Dataset).

## Preparing input data

### Normalizing variants

Before passing variants to GenVarLoader, they must be:
- left-aligned
- bi-allelic
- atomic (no MNPs or compound MNP-indels)
- for VCFs, indexed with `bcftools index` or `tabix`

In general, any VCF can be preprocessed to meet these requirements using [`bcftools norm`](https://samtools.github.io/bcftools/bcftools.html#norm), for example:

```bash
bcftools norm -f $reference \
    -a --atom-overlaps . \
    -m -any --multi-overlaps . \
    -O b -o $out $in
```

Alternatively, if your data is already in the PGEN format you can use PLINK 2.0:

```bash
plink2 --make-bpgen --pfile $input --out $intermediate
plink2 --make-pgen --normalize --ref-from-fa --fa reference.fa --bpfile $intermediate --out $normalized
```

See the PLINK 2.0 documentation for details.

### BigWig table

To process BigWig data, GenVarLoader needs a mapping from sample names to BigWig file paths. This can be provided either as a dictionary using [`BigWig()`](api.md#genvarloader.BigWigs.__init__) or a table using [`BigWig.from_table()`](api.md#genvarloader.BigWigs.from_table). If using a table, it must at least contain the columns `sample` and `path`, for example:

| sample |                    path |
|-------:|------------------------:|
|   Aang |   /data/bigwigs/aang.bw |
| Katara | /data/bigwigs/katara.bw |
|  Sokka |  /data/bigwigs/sokka.bw |

### Regions of interest (ROIs)

Whether you're working with variants, BigWigs, or both, you will need regions of interest specified in a BED-like table. This means your table must have the columns `chrom`, `chromStart`, and `chromEnd` as 0-based coordinates. You can also include a `strand` column consisting of `+`, `-`, and `.` (treated as `+`) which will let you [choose to reverse and/or reverse complement](api.md#genvarloader.Dataset.with_settings) data on negative strands. Any extra columns will be kept in the table and exist in [`Dataset.regions`](api.md#genvarloader.Dataset.regions) after writing. An example of a BED-like table:

| split | chrom | chromStart | chromEnd | strand |
|------:|------:|-----------:|---------:|-------:|
| train |  chr1 |          0 |        5 |      - |
|   val |  chr2 |          3 |        8 |      + |
|  test |  chr3 |         20 |       21 |      . |

## Writing data

Once your data is prepared, you can use [`gvl.write()`](api.md#genvarloader.write) to convert the data for regions of interest to a format that `gvl.Dataset` can open. You can include a single source of variants and/or any number of BigWig files. Some examples:

```python
import genvarloader as gvl

gvl.write(
    path="1000_genomes_haplotypes.gvl",
    bed="tiling_windows.bed",
    variants="all_chroms.bcf",
    # OR variants='all_chroms.pgen',
)
```

This dataset would have haplotypes available for all samples in `all_chroms.bcf`.

**Allele-frequency caching for VCF/BCF sources.** When `variants=` is a VCF/BCF whose header
declares an `INFO/AF` field, `gvl.write()` now caches an `AF` column into the written index at
index-build time. This is what lets a written `Dataset` open the VCF-sourced dataset and
AF-filter it (`Dataset.with_settings(min_af=, max_af=)`) the same way a `.svar` store does after
`SparseVar.cache_afs()` — see [dataset.md](dataset.md) (the `StreamingDataset` section) and the
[FAQ](faq.md) for the guard and per-source rules. VCFs with no `INFO/AF` field are unaffected
(no `AF` column is written, and AF filtering raises the same guard it always did). The cache is
only attached when `gvl.write()` builds a fresh `.gvi` index — if a *valid* `.gvi` index already
exists on disk without an `AF` column (e.g. built by an older gvl or by genoray directly), it is
not rewritten, so AF filtering keeps raising until the index is rebuilt. AF caching also needs a
single AF value per record: if a record's `INFO/AF` carries more than one value — an ambiguous
ALT→AF mapping, e.g. a `bcftools norm -m` split that left a `Number=.` `AF` un-subset so a
bi-allelic `G>A` record still lists `AF=0.333,0.667` — `gvl.write()` cannot tell which value the
kept ALT maps to, so it logs a warning and does **not** cache `AF` (the write still succeeds; AF
filtering then raises the usual guard). Normalize so each record carries a single per-ALT `AF`
(`bcftools norm -m -any`) to enable AF filtering.

```python
gvl.write(
    path="1000_genomes_lncRNA.gvl",
    bed="lncRNA.bed",  # can be varying length regions
    variants="all_chroms.bcf",
    tracks=[
        gvl.BigWigs.from_table("pos", "pos_strands.tsv"),
        gvl.BigWigs.from_table("neg", "pos_strands.tsv"),
    ],
)
```

This dataset would have both haplotypes and two tracks (`pos` and `neg`) available for samples that exist in both `all_chroms.bcf` and the BigWig tables (i.e. `gvl.write()` performs an inner join on samples).

## FigWig tracks

figwig files hold many tracks per file, each with attributes. [`gvl.FigWigs`](api.md#genvarloader.FigWigs) is one source that writes several gvl tracks, so `tracks=` takes it next to `BigWigs` and `Table`, in both `gvl.write()` and `gvl.update()`. It needs the optional extra:

```bash
pip install 'genvarloader[figwig]'
```

For example, with one `{sample}.atac.fw` file per sample whose float32 tracks are `hap1, hap2, unassigned, assignable, total`:

```python
from glob import glob

gvl.write(
    path="atac.gvl",
    bed="peaks.bed",
    variants="all_chroms.bcf",
    tracks=gvl.FigWigs(
        glob("*.atac.fw"),
        tracks={
            "atac_unassigned": "unassigned",
            "atac_total": "total",
            "atac_assignable": "assignable",
        },
        where={"assay": "atac"},
    ),
)
```

This writes three tracks, `intervals/atac_unassigned/`, `intervals/atac_total/` and `intervals/atac_assignable/`. `tracks=` maps gvl track names to figwig track names; a plain list such as `["total"]` keeps the figwig names.

**How tracks are matched to samples.** Every file's track table is read (metadata only). A track is keyed by `(track[sample_attr], track[name_attr])`, after the `where` filter (`str(track.get(k)) == v` for every item). File names are never used, so one-sample and multi-sample files are handled alike: for a file whose track names are `S0.total`, `S1.total`, ..., give each track a `sample` and a `track` attribute and pass `name_attr="track"`. [`FigWigs.from_table()`](api.md#genvarloader.FigWigs.from_table) takes a table with a `path` column; its optional `sample` column is only a cross-check. The source's contigs are those present in every file.

**Dtypes.** gvl stores float32 values (and narrows them losslessly on disk), so each figwig track is read in its own dtype and cast to float32 only if exact: float32 as is; integer tracks (such as `uint16` counts) if every value read has `|v| <= 2**24`; float64 tracks only if every value round-trips through float32. NaN (e.g. past a contig's end) becomes 0.

**Errors** (`ValueError` unless noted):

- at construction, listing every offender: both `tracks` and `haps` are empty; a name in both `tracks` and `haps`; `haps` tuples of unequal length, an empty tuple, or a tuple that repeats a figwig track (a plain string instead of a tuple is a `TypeError`); a selected track lacks `sample_attr`; a `(sample, track)` pair occurs more than once, within or across files; a sample has some but not all requested tracks (there is no zero-fill); files disagree on a contig's length;
- at write: a track name that is also another source's name (`Duplicate track names`); a region on a contig that is not in every file (`Contig ... not found in figwig source`); a value that `cannot be cast exactly` to float32; in `gvl.update()`, a sample set that differs from the dataset's.

### Per-haplotype tracks (`haps=`)

If each figwig file also holds one track per haplotype (e.g. allele-specific signal), `haps=` maps a gvl track name to one figwig track name per haplotype. The tuple order is the genotype ploid order: `haps[name][i]` is genotype ploid `i`, which is the producer's contract (gvl cannot check it). Each name becomes `hap_intervals/<name>/`, and the dataset's `format_version` becomes 3.1.0 (see [Dataset format](format.md)). `haps=` needs variants and one entry per ploid; a name may not also be a `tracks=` name.

```python
gvl.write(
    path="atac.gvl",
    bed="peaks.bed",
    variants="all_chroms.svar",
    tracks=gvl.FigWigs(
        glob("*.atac.fw"),
        tracks={"atac_unassigned": "unassigned"},
        haps={"atac": ("hap1", "hap2")},
        where={"assay": "atac"},
    ),
)
```

Read them realigned onto their own haplotype with `ds.with_seqs("haplotypes").with_tracks("atac")`; see [Per-haplotype tracks](dataset.md#per-haplotype-tracks). `gvl.update` accepts the same source.

## Variants from a genoray sparse store (`.svar` / `.svar2`)

Besides BCF/VCF and PGEN, `variants=` also accepts a genoray sparse columnar variant store — either the original `.svar` format or the newer `.svar2` format. Build one from a normalized VCF/BCF with `genoray`:

```python
from genoray import VCF, SparseVar, SparseVar2

# .svar (SVAR1): a VCF reader + a memory budget
SparseVar.from_vcf("all_chroms.svar", VCF("normed.bcf"), max_mem="4g")

# .svar2 (SVAR2): the VCF/BCF path + a reference FASTA (or no_reference=True)
SparseVar2.from_vcf("all_chroms.svar2", "normed.bcf", reference="ref.fa")
```

Then pass the resulting store to `gvl.write`:

```python
gvl.write(
    path="1000_genomes_haplotypes.gvl",
    bed="tiling_windows.bed",
    variants="all_chroms.svar2",  # or "all_chroms.svar", or a SparseVar/SparseVar2 instance
)
```

Both formats store a back-reference in the dataset's `metadata.json` instead of duplicating per-variant arrays, so the source store must remain accessible when the dataset is later opened with [`gvl.Dataset.open()`](api.md#genvarloader.Dataset.open) (override its location with `svar=`/`svar2=` if it has moved).

**Rewrite older `.svar` datasets with many regions per contig.** genoray before 6.2.0 could swap the extended ends of regions when more than 16 regions on one contig shared their first overlapping variant (an unstable sort in its batch range lookup, [d-laub/genoray#233](https://github.com/d-laub/genoray/issues/233)). gvl now requires genoray 6.2.0 or later. If you wrote a `.svar`-backed dataset with an older genoray and your BED has such regions, re-run `gvl.write`.

`.svar2` additionally produces a write-time cache under `<path>/genotypes/svar2_ranges/` and reads back through an all-Rust, read-bound path with no interval-search-tree build and no dense-union rebuild per read — see [the FAQ](faq.md) for the read-path and on-disk-size tradeoffs, and [the format reference](format.md) for the on-disk layout, including the size formula. This cache is small at cohort scale: ~504 MB for the All of Us chr22 grid, since it stores 28 bytes only for the `(region, sample, ploid)` windows that hold a variant. `max_mem` bounds the genoray chunk stream `gvl.write` reads while producing the cache, but **not** the per-contig entry accumulator: the per-chunk `(region int32, cell int32, 24-byte entry)` blocks and the merged `(cell, entry)` output it is sorted into live at the same time, peaking at roughly 60 bytes per entry on the largest contig — about 1.1 GB at All of Us chr22 and ~3.4 GB at chr19. The permanent range cache on disk is governed by disk space, not `max_mem` (see the format reference). `.svar2` currently has a Phase-1 scope: a handful of output combinations (`annotated` haplotypes, `min_af`/`max_af`, spliced variant-window/track outputs, etc.) aren't wired yet and raise `NotImplementedError` — see the `genvarloader` skill or the format reference for the full list. Haplotype and `variants` output support splicing and `var_filter="exonic"`.

## Variants from a `.svar3` store

`variants=` also accepts a genoray `.svar3` store, a pre-built sparse store whose haplotypes are queried at read time. Build the store from a normalized VCF/BCF or PGEN with `genoray`, then pass its path to `gvl.write`:

```python
from genoray import SparseVar3

SparseVar3.from_vcf("cohort.svar3", "normed.bcf", reference="ref.fa", ploidy=2)
# or, from a PGEN: SparseVar3.from_pgen("cohort.svar3", "normed.pgen", reference="ref.fa")

gvl.write(path="cohort.gvl", bed="tiling_windows.bed", variants="cohort.svar3")
```

`SparseVar3` ships in genoray 6.2.0 and later, which gvl already requires, so building a `.svar3` store needs no extra install. gvl reads the store through its own compiled reader.

`gvl.write` writes no genotype cache for a `.svar3` source. It only computes the extended end of each region (so deletions cannot leave a haplotype shorter than the region) and writes `genotypes/svar3_meta.json`. The haplotypes are then queried from the store on every read. The dataset stores a back-reference to the store in `metadata.json`, so the store must stay reachable when you call [`gvl.Dataset.open()`](api.md#genvarloader.Dataset.open). Override its location with `svar3=`. The store is found in this order: the `svar3=` argument, the recorded relative path, the recorded absolute path, then a single sibling `*.svar3`.

A `.svar3`-backed dataset supports:

- `with_seqs("haplotypes")`, plain and spliced, with every `output_length` mode, jitter, `rc_neg`, sample subsets and `var_filter="exonic"` (only the variants inside each region, or each exon when spliced, are applied), given a `reference`. Output is byte-identical to a `.svar`-backed dataset of the same data.
- `with_seqs("variants")`, ragged or flat (`with_output_format("flat")`), with `var_fields` drawn from `alt`, `ilen`, `start`, `ref` and the store's INFO/FORMAT fields, `rc_neg`, jitter, sample subsets, and every `to_dataloader()` mode. Output matches a `.svar`-backed dataset except for the differences listed in [dataset.md](dataset.md#variants-from-an-svar3-store). `variants` output also supports `var_filter="exonic"` (plain or spliced), `dummy_variant`, `unphased_union=True`, and flank tokens (`gvl.VariantsOpt(flank_length=...)`, reference or haplotype source).
- `with_seqs(gvl.VarWindowOpt(...))` (variant windows), flat output, on the CPU or with `deferred=True` / `device=` (reference-source flanks only on a device), with the same extras as `variants` output including `var_filter="exonic"`. Spliced variant windows raise `ValueError`.

Two differences from `.svar` apply to `variants` output and variant windows alike, besides those in [dataset.md](dataset.md#variants-from-an-svar3-store): `var_filter="exonic"` filters them on `.svar3` (a `.svar` dataset ignores it there), and haplotype flanks (`flank_source="haplotype"`) see only the row's own calls (after `var_filter`).

A `.svar3` dataset needs `reference=` at open time. Haplotypes are built from it, and `variants` output reads each deletion's anchor base and the `ref` allele from it. Without one, opening still succeeds, so a tracks-only view works, but `with_seqs("variants")` and indexing raise `ValueError` naming `reference=`. Haplotype-realigned tracks work as on `.svar` (spliced haplotypes with tracks raise `ValueError`).

These raise `ValueError` in this version:

- `with_seqs("annotated")`
- Spliced variant windows
- Spliced haplotypes with tracks (`with_seqs("haplotypes").with_tracks(...)` with `splice_info`)
- A `var_fields` name not in `ds.available_var_fields`. INFO/FORMAT fields exist only if the store was converted with them (`SparseVar3.from_vcf(..., info_fields=[...], format_fields=[...])`).
- Haplotype flanks (`flank_source="haplotype"`) with `unphased_union=True`, or with `deferred=True` / `device=`
- `var_filter="exonic"` with haplotype-realigned tracks
- `min_af` / `max_af` filtering (deprecated on every backend; filter the VCF/BCF before conversion instead)

`gvl.concat` raises `NotImplementedError` for `.svar3` datasets.

`extend_to_length=False` raises `ValueError` for a `.svar3` source. `Dataset.n_variants()` returns zeros, as it does for `.svar2`.

**Do not append to the store after `gvl.write`.** On open, gvl compares the store's sample names, ploidy, contig names and per-contig site count with the values recorded at write time. A store that was re-converted from the same data opens fine. A store that gained samples or sites is rejected with a `ValueError` that asks you to re-run `gvl.write`. Re-convert with the same command and options. A re-convert with different filters or merge options that happens to keep the same site counts is not detected, and the region extensions computed at write time could then be stale.

## Sample order

Whether you pass `samples=` or leave it `None`, `gvl.write` stores the selection in
**lexicographic** order, and [`Dataset.samples`](api.md#genvarloader.Dataset.samples) reports
that same order.

```{warning}
Lexicographic order is not numeric order. A cohort with integer-like IDs of mixed digit
counts sorts as `"1000" < "999"`, whereas the phenotype table you want to join against is
usually in numeric order. Align external tables to `Dataset.samples` **by name**, never by
position.
```

## Reusing a variant index across cohorts

If several cohorts are sample subsets of one parent PGEN, do **not** pre-split the
PGEN with `plink2 --keep`. Point `gvl.write` at the parent and pass `samples=`:

```python
gvl.write("cohort_A.gvl", bed, "parent.pgen", samples=cohort_A_samples)
gvl.write("cohort_B.gvl", bed, "parent.pgen", samples=cohort_B_samples)
```

genoray caches the parent PGEN's variant index on disk (`.pvar.gvi`, keyed by the `.pvar`'s
mtime); `samples=` only subsets at the genotype-extraction level and never touches that index, so
a second `gvl.write` against the same parent path reuses the cached index instead of rescanning
the PVAR — and gvl hardlinks that cached index file into each dataset's
`genotypes/variants.arrow`. Splitting the PGEN first (`plink2 --keep`) produces a distinct `.pvar`
per cohort, which forces the expensive per-cohort index rebuild.

## Merging datasets

[`gvl.concat()`](api.md#genvarloader.concat) merges datasets that were written from **one shared
variant source** (the same PGEN/VCF variant table, or the same `.svar`/`.svar2` store — merging
datasets built from different variant sources raises), along either axis:

```python
gvl.concat("merged.gvl", ["chr1.gvl", "chr2.gvl"], axis="regions")
gvl.concat("merged.gvl", ["cohortA.gvl", "cohortB.gvl"], axis="samples")
```

`axis="regions"` requires identical samples in identical order across every input, and
concatenates their regions. `axis="samples"` requires identical regions across every input and
disjoint sample sets, and merges the samples into sorted order. Both axes merge tracks and
annotation tracks alongside the genotypes, and require at least two input datasets.

`gvl.concat` streams data at the byte level rather than re-deriving anything from the source
variants, so its cost is dominated by I/O rather than computation. As an order-of-magnitude
expectation (not a measured figure — this hasn't been benchmarked), it moves roughly the full
size of the merged dataset at sequential-IO speed, so a merge of a very large dataset (e.g. on the
order of a terabyte) could plausibly take hours rather than minutes. It's worth doing against the
alternative of re-extracting genotypes from scratch, not as a routine step.

`gvl.concat`'s planning is streaming: it derives the merge plan from the sorted
merge order rather than building a map over every `(region, sample, ploid)` slot,
so its memory stays proportional to regions plus samples rather than to their
product. The merged `offsets.npy` it writes is still one int64 per merged
`(region, sample[, ploid])` slot — about 16 GB for per-sample tracks (no ploidy
axis) or 32 GB for diploid genotypes, at a 3,734-region by 535,662-sample grid —
and that is a property of the ragged on-disk format, not of the merge. Peak
resident memory during the copy is roughly double that figure: the copy also
holds each input's own offsets array for the duration, and since the inputs
partition the merged grid, their combined size is about the same as the merged
array itself — so about 32 GB for per-sample tracks or 64 GB for diploid
genotypes, at the same grid.

For contig-sharded `.svar2` workflows there is a cheaper path at the variant-store layer:
`genoray.SparseVar2.concat(output, sources, mode="copy")` merges disjoint-contig `.svar2` stores
that share identical samples/ploidy/fields, then a single `gvl.write` call over the merged store
only needs to populate `.svar2`'s small per-`(region, sample, ploid)` cache ranges rather than
touch the bulk variant data. This is a different operation from `gvl.concat`, which merges already
*written* `.gvl` dataset directories — `SparseVar2.concat` merges the upstream `.svar2` stores
before `gvl.write` ever runs.
