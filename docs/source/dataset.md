# What's a `gvl.Dataset`?

## How a `Dataset` represents data

In general, GenVarLoader Datasets represent a **lazy collection of ragged arrays** where sequences have shape `(regions, samples, [ploidy], length)` and tracks (e.g. read depth) have shape `(regions, samples, tracks, [ploidy], length)` where the length axis is always ragged (aka variable length). When the dataset is set to return personalized data, the ploidy axis is added to all output arrays.

For example, consider a personalized dataset with 4 regions and 4 samples.

:::{note}
You can create this dummy dataset using [`get_dummy_dataset()`](api.md#genvarloader.get_dummy_dataset):
```python
ds = gvl.get_dummy_dataset()
```
:::

:::{image} _static/personalized_length.svg
:alt: A personalized Dataset with 4 regions of length 3 but varying sequence lengths.
:align: center
:width: 600
:::

All of the sequences in this dataset have shape `(regions: 4, samples: 4, ploidy: 1, length: var)`.

:::{important}
Even though **all regions have a length of 3**, the personalized lengths can **differ because of indels**. Datasets can also represent variable length regions, in which case non-personalized data will also have different lengths.
:::

## Opening an SVAR3 store without writing

A dataset usually comes from [`gvl.write()`](api.md#genvarloader.write) followed by [`Dataset.open()`](api.md#genvarloader.Dataset.open). For a genoray `.svar3` variant store you can skip the write: [`Dataset.from_svar3()`](api.md#genvarloader.Dataset.from_svar3) opens the store directly over a set of BED regions.

```python
ds = gvl.Dataset.from_svar3(
    "cohort.svar3",
    "rois.bed",  # or a polars DataFrame
    reference="ref.fa",
    max_jitter=128,
).with_seqs("haplotypes")
```

Nothing is written to disk and opening does not scan the cohort, so it stays fast for very large cohorts. Reads are byte-identical to writing the same store and regions with `gvl.write` and opening the result. The regions are parsed exactly as `gvl.write` parses `bed`; extra columns are kept, so `region_names=` and `splice_info=` work as in `Dataset.open`. `samples=` selects and orders samples (by default every store sample, in store order; note that `gvl.write` sorts samples instead). As with `Dataset.open`, a `jitter` above `max_jitter` (or a negative `jitter` or `max_jitter`) raises `ValueError`. BED contig names match the store's with or without a `chr` prefix, and regions on a contig the store lacks return the reference sequence.

`reference=` is required: haplotypes are built from it, and `variants` output reads each deletion's anchor base and the `ref` allele from it. Omitting it raises `TypeError`, and `reference=None` raises `ValueError`. The dataset has no tracks, and its `path` is the store path. It supports the same outputs as a written `.svar3` dataset: haplotypes, `variants` and variant windows (see below). It works with every `to_dataloader()` mode: `mode=None` with any `num_workers` and either the fork or the spawn start method, `mode="buffered"`, and `mode="double_buffered"`. A loader process (the `double_buffered` producer, a spawned worker) reopens the store itself rather than sharing the parent's handle. Deferred and device builds (`HapOpt(deferred=True / device=...)`, `VarWindowOpt(deferred=True / device=...)`, `to_dataloader(device=...)`) need `mode=None`; with `mode="buffered"` or `"double_buffered"` they raise `ValueError`.

## Variants from an SVAR3 store

`with_seqs("variants")` works on a `.svar3` dataset, written or opened with `from_svar3`, in ragged and flat (`with_output_format("flat")`) output, with every `to_dataloader()` mode:

```python
ds = gvl.Dataset.from_svar3("cohort.svar3", "rois.bed", reference="ref.fa")
rv = ds.with_seqs("variants").with_settings(var_fields=["alt", "ilen", "start", "ref"])[0, 0]
```

`available_var_fields` is `["alt", "ilen", "start", "ref"]` plus the store's INFO/FORMAT fields (see "Variant fields" below). Each `(region, sample, ploid)` returns exactly the calls its haplotype is built from, so the records and the haplotype always agree. Output matches a `.svar`-backed dataset of the same data, with these documented differences:

- **Calls that do not overlap the jitter-padded region are not returned.** A `.svar` dataset stores calls from the first site that overlaps the padded region in *any* haplotype. When a deletion on one haplotype reaches into the region, a `.svar` dataset can also return another haplotype's calls that lie wholly before the region. A `.svar3` dataset does not. Haplotypes are byte-identical either way.
- **REF alleles are not stored in SVAR3.** `var_fields=["ref"]` reads them from the reference FASTA (`reference[start : start + 1 + max(-ilen, 0)]`), which is why `reference=` is required. A pure deletion's `alt` is its anchor base, also read from the reference, as on `.svar`.
- **INFO/FORMAT fields exist only if the store was converted with them** (`info_fields=` / `format_fields=` on `genoray.SparseVar3.from_vcf`). There is no `dosage` builtin: a `.svar` dataset's `dosage` (FORMAT DS) is the `.svar3` field `DS`, when the store was converted with `format_fields=["DS"]`.

- **`var_filter="exonic"` filters `variants` output and variant windows.** A call is kept when it starts inside the region (or, when spliced, the exon) and its reference span ends inside it: `start >= region_start` and `start + max(-ilen, 0) + 1 <= region_end`. A `.svar` dataset ignores `var_filter` for `variants` output and for variant windows, and returns every call.
- **Haplotype flanks see only the row's own calls (after `var_filter`).** With `flank_source="haplotype"`, the flank bases of a variant are taken from the haplotype built from the calls of that `(region, sample, ploid)` row. A `.svar` dataset builds them from the variants it stored for the region.

`dummy_variant`, `unphased_union=True` (identical to `.svar`: ploid rows concatenated in ploid order, no dedup) and flank tokens (`gvl.VariantsOpt(flank_length=...)`: reference source on the CPU or deferred to the GPU, haplotype source on the CPU only) work with `.svar3` `variants` output. Variant windows (`with_seqs(gvl.VarWindowOpt(...))`, flat output) work too, with the same extras and the same differences, on the CPU or with `deferred=True` / `device=` (a `WindowPayload` identical to the `.svar` one). Spliced variant windows, haplotype flanks with `unphased_union=True` or with `deferred=True` / `device=`, `var_filter="exonic"` with tracks, and `min_af`/`max_af` raise `ValueError` on `.svar3`. `var_filter="exonic"` on haplotypes (plain or spliced) works and is byte-identical to `.svar`. `min_af`/`max_af` are deprecated on every backend and will be removed with SVAR1/SVAR2 support.

## Landmark positions

An upstream indel moves a base to a different index on each haplotype. To read a model's output at a splice site, TSS or any other genomic coordinate, attach it to the region as a "landmark": each read then also returns where it fell in each haplotype, from the same pass that builds the haplotype.

```python
import genvarloader as gvl
import polars as pl

bed = pl.DataFrame(
    {
        "chrom": ["chr1", "chr1"],
        "chromStart": [0, 100],
        "chromEnd": [60, 160],
        "sites": [[10, 40], [120]],  # 0-based genomic coordinates on `chrom`
    }
)
ds = gvl.Dataset.from_svar3("cohort.svar3", bed, reference="ref.fa").with_seqs(
    "haplotypes"
)

ds = ds.with_landmarks("sites")  # integer, list or array of integers column of ds.regions
haps, pos = ds[0, 0]  # pos: int32, (ploidy, K=2)
haps, pos = ds[:, :]  # pos: int32, (regions, samples, ploidy, 2); region 1 has pos[..., 1] == -1

ds = ds.with_landmarks([[10, 40], [120, 130]])  # (n_regions, K) integers, in ds.regions order
ds = ds.with_landmarks(None)  # turn off
```

`pos` is a dense int32 array of shape `(batch, ploidy, K)`, with the leading dimensions shaped like the haplotypes'. It is the last data output, `(haps, pos)` or `(haps, tracks, pos)`, and any indices from `to_dataloader(return_indices=True)` come after it. A `transform` receives it as one more argument. `K` is the longest row of the column or array, so it is the same for every batch; shorter rows and nulls are padded with `-1`, and masked entries of a NumPy masked array give `-1`. The order within a row is kept and duplicates are allowed.

A column covers every region, even on a subset. An array covers the regions of `ds.regions` at the time of the call, so on a subset the other regions get all `-1`. [`with_region_columns()`](api.md#genvarloader.Dataset.with_region_columns) adds a column to a dataset you already have; it needs one row per region of the full dataset, in the order of `ds.to_full_dataset().regions`, even on a subset. Landmarks survive `subset_to` and `to_full_dataset`.

`pos[..., p, k]` indexes haplotype `p` exactly as returned. `-1` is also a valid NumPy index that reads the last base, so mask with `pos >= 0` before indexing.

| Landmark base | Result |
|---|---|
| Copied from the reference | Index of that base |
| Replaced by a SNP | Index of the ALT base |
| Anchor base of an insertion or deletion | Index of the allele's first base in reference orientation (its last, as returned, on a reverse-complemented row) |
| Removed by a deletion, including one starting before the window | `-1` |
| Outside the returned window, including cut off by a shift or a fixed length | `-1` |
| Outside the contig (padding) | `-1` |

- If a shift cuts off an allele's first base, the landmark is `-1`, even if later inserted bases remain.
- Inserted bases have no reference coordinate, so no landmark maps to them.
- Where variants overlap, the variants applied to the sequence decide the position.
- On reverse-complemented (negative strand) rows, `pos` indexes the reverse-complemented haplotype.
- Jitter moves the window, not the landmark: a landmark outside the BED region but inside the jittered window has a valid index.
- `var_filter="exonic"` applies to positions as it does to bases.
- Haplotype-realigned tracks share the haplotype's indices, so `pos` indexes them too. With `realign_tracks=False`, tracks stay in reference coordinates and `pos` does not index them.

Landmarks need a `.svar3` dataset (written, or opened with `from_svar3`) with unspliced, untranslated `"haplotypes"` output. Anything else (`.svar`, `.svar2`, VCF/PGEN-written datasets, other `with_seqs` kinds, `splice_info`, `HapOpt(translate=True)`) raises a `ValueError` naming the setting, whichever order the settings were applied in. They work with every `to_dataloader()` mode that the dataset otherwise supports. With `HapOpt(deferred=True)` or `HapOpt(device=...)`, a read returns `(HapPayload, pos)` or `(DeviceHaps, pos)`.

## Sparse pairs

A `Dataset` is a grid: every region with every sample. When only some cells matter, such as one gene per measured sample or a sampled set of training examples, [`gvl.PairDataset`](api.md#genvarloader.PairDataset) is a one-dimensional dataset over a list of (region, sample) pairs. [`PairDataset.from_svar3()`](api.md#genvarloader.PairDataset.from_svar3) builds one from a table and a `.svar3` store, without writing anything:

```python
import genvarloader as gvl
import polars as pl

pair_table = pl.DataFrame(
    {
        "chrom": ["chr1", "chr1", "chr2"],
        "chromStart": [0, 100, 20],
        "chromEnd": [60, 160, 80],
        "sample": ["NA12878", "HG00096", "NA12878"],
        "strand": ["+", "-", "+"],  # optional
        "sites": [[10, 40], [120], [50]],  # optional landmarks
        "label": [0.3, 1.2, -0.5],  # any other columns are kept
    }
)
pairs = gvl.PairDataset.from_svar3(
    "cohort.svar3", pair_table, "ref.fa", landmarks="sites"
)
len(pairs)  # 3, the rows of pair_table
haps, pos = pairs[:2]  # an int, slice, integer array or boolean mask
```

The table is a DataFrame or a path to a csv, tsv, txt, parquet, arrow or ipc file, with the columns `chrom`, `chromStart`, `chromEnd` and `sample`, and optionally `strand`. Row order is kept, pairs may repeat, and the whole table is available as `pairs.table`. Only the samples named in the table are opened, and rows with the same coordinates, strand and landmarks share one region. A missing column, a null or invalid coordinate or strand, a null sample, or a sample the store lacks raises a `ValueError`. In csv, tsv and txt files, `chrom` and `sample` are read as strings, so IDs like `007` keep their zeros. `landmarks=` names a column of [landmark positions](#landmark-positions); lists of landmarks need a DataFrame, parquet or arrow.

To pick pairs from any other unspliced dataset, for example one with tracks, pass region and sample indices into it. Element `i` is `ds[r_idx[i], s_idx[i]]`:

```python
ds = gvl.Dataset.open("dataset.gvl", reference="ref.fa").with_seqs("haplotypes")
pairs = gvl.PairDataset(ds, r_idx=[0, 0, 5], s_idx=[2, 7, 2])
```

Here `pairs.table` is `None`, unless you pass a DataFrame with one row per pair as `table=`.

`with_len`, `with_seqs`, `with_tracks` and `with_settings` work as on `Dataset` and return a new `PairDataset`. There is no `PairDataset.with_landmarks`: use `landmarks=` in `from_svar3`, or call `with_landmarks` on the dataset before wrapping it, with values per region rather than per pair. Splicing is not supported.

### Loading pairs with labels

[`PairDataset.to_dataloader()`](api.md#genvarloader.PairDataset.to_dataloader) takes the arguments of `Dataset.to_dataloader()` and supports the same modes. With `return_indices=True` each batch ends with one array of positions in the pairs, rather than region and sample indices, so it selects the batch's rows of `pairs.table`:

```python
loader = pairs.to_dataloader(batch_size=64, shuffle=True, return_indices=True)
for haps, pos, idx in loader:
    labels = pairs.table["label"][idx.numpy()]
```

A `transform` receives the indices last, so it can do the join itself:

```python
labels = pairs.table["label"].to_numpy()
loader = pairs.to_dataloader(
    batch_size=64,
    shuffle=True,
    return_indices=True,
    transform=lambda haps, pos, idx: (haps, pos, labels[idx]),
)
```

`shuffle=True` draws a new order of the pairs on every `iter(loader)`, in every mode. A `sampler` yields positions in the pairs. The buffered modes compute output sizes for the listed pairs only, never for the grid.

In the buffered modes, `buffer_bytes` (2 GiB by default) limits the size of a chunk's output, not peak memory. For a `PairDataset` and a plain `Dataset` alike, `.svar3` haplotypes of a chunk that spans several contigs need much more memory while they are assembled, and are slower to read. If you shuffle regions from several contigs, use a smaller buffer, such as 64 MiB:

```python
loader = pairs.to_dataloader(
    batch_size=64, shuffle=True, mode="buffered", buffer_bytes=64 * 2**20
)
```

### Pairs or the full grid?

Use a `Dataset` when you want all or most samples at every region, or need splicing. It addresses the grid without listing its cells, and [`subset_to()`](api.md#genvarloader.Dataset.subset_to) covers any selection that is itself a grid (some regions, each with the same samples). Use a `PairDataset` when the samples differ between regions, when pairs should repeat, or when each pair has its own label.

## Obtaining ragged, variable, or fixed length data

The [`Dataset.output_length`](api.md#genvarloader.Dataset.output_length) setting changes whether it returns ragged, variable, or fixed length data. For the ragged case, the data is returned exactly as it exists in the dataset. For example, suppose we define the personalized dataset from above:

```python
ds = gvl.get_dummy_dataset()
```

### Ragged

By default, the [`Dataset.output_length`](api.md#genvarloader.Dataset.output_length) is set to `"ragged"`. So, when we index it to get two sequences we will get a [`gvl.Ragged`](api.md#genvarloader.Ragged) object.

```python
haps = ds[0, :3]  # shape: (batch: 3, ploidy, length: var)
len(haps[0, 0])  # 3
len(haps[1, 0])  # 2
len(haps[2, 0])  # 4
```

### Variable

We can change the [`Dataset.output_length`](api.md#genvarloader.Dataset.output_length) to `"variable"` and each batch of data will be a NumPy array.

```python
ds = ds.with_len("variable")
haps = ds[0, :3]
haps.shape  # (3, ploidy, 4)
```

With variable length output, a batch of ragged data is converted to be rectilinear by right-padding each item to have the same length as the longest item in the batch.

:::{image} _static/var_pad.svg
:alt: A variable length batch of data is right-padded to match the longest length in the batch.
:align: center
:width: 150
:::

The pad value depends on the data type, for sequences it is `b'N'` and for tracks it is `0`. As a result, the length of any given batch will change depending on the longest item in the batch, hence the name, `"variable"`, for this setting.

### Fixed

Finally, we can also obtain fixed length NumPy arrays from a [`Dataset`](api.md#genvarloader.Dataset) by provided an integer:

```python
ds = ds.with_len(2)
haps = ds[0, :3]
haps.shape  # (3, ploidy, 2)
```

In this case, the personalized length may be either shorter or longer than the output length so the [`Dataset`](api.md#genvarloader.Dataset) can do a combination of padding, random shifting, and truncating to achieve the desired length. For example, suppose we have a personalized length $L = 10$ and an output length $L_{\text{out}} = 5$.

:::{image} _static/shift_trunc.svg
:alt: Personalized data that is too long is randomly shifted and truncated to the desired length.
:align: center
:width: 250
:::

[`Datasets`](api.md#genvarloader.Dataset) can either deterministically truncate the extra length or apply a random shift $s \sim U(0, L - L_{\text{out}})$ before truncating the rest.

:::{note}
[`Datasets`](api.md#genvarloader.Dataset) are deterministic by default ($s = 0$) but can be enabled via settings:

```python
ds = ds.with_settings(deterministic=False)
```

:::

Alternatively, we could have a personalized length $L = 3$ and an output length $L_{\text{out}} = 5$.

:::{image} _static/pad.svg
:alt: Personalized data that is too short is padded with personalized data to the desired length.
:align: center
:width: 150
:::

In this case, the personalized data is padded **with more personalized data** to the desired length.

:::{important}
[`Datasets`](api.md#genvarloader.Dataset) have a maximum fixed output length! The BED file given to [`gvl.write()`](api.md#genvarloader.write) specifies what data should exist in the [`Dataset`](api.md#genvarloader.Dataset) -- data outside of those regions cannot be generated by the [`Dataset`](api.md#genvarloader.Dataset)! This means the output length must be no more than the smallest region in the [`Dataset`](api.md#genvarloader.Dataset). i.e. $L_{\text{out}} \le \min(|\text{regions}|)$. However, [`Datasets`](api.md#genvarloader.Dataset) support jitter so the data in the [`Dataset`](api.md#genvarloader.Dataset) actually correspond to regions that have been expanded by `max_jitter` on either side. Thus, the full constraint on output length is:

$$L_{\text{out}} + 2 j \le \min(|\text{regions}|) + 2 j_{\text{max}}$$

where $j$ is the current jitter and $j_{\text{max}}$ is the maximum jitter allowed by the [`Dataset`](api.md#genvarloader.Dataset). If you try to use a value greater than this the [`Dataset`](api.md#genvarloader.Dataset) will raise an error.
:::

## Track re-alignment (`realign_tracks`)

When a [`Dataset`](api.md#genvarloader.Dataset) returns both haplotypes and tracks, indels cause the haplotype length to differ from the reference length. By default, track values are **re-aligned** to haplotype coordinates so that each base in the haplotype corresponds to the correct track value. This is controlled by `with_settings(realign_tracks=...)`.

| `realign_tracks` | Behavior |
|------------------|----------|
| `True` (default) | Track values are re-aligned to haplotype coordinates (indel-aware). Required when `with_insertion_fill` is configured. |
| `False`          | Track values are returned in reference coordinates (as-is, no indel re-alignment). |

Set `realign_tracks=False` in two cases:

1. **`kind="intervals"` with a variant-aware seq mode** (`"haplotypes"`, `"annotated"`, `"variants"`, `"variant-windows"`): interval tracks cannot be re-aligned, so `realign_tracks=False` is required. Combining `kind="intervals"` with a variant-aware seq mode without setting `realign_tracks=False` raises a `ValueError`.

2. **`"variant-windows"` + tracks**: tracks must be reference-coordinate when used alongside the variant-windows output.

```python
ds = gvl.get_dummy_dataset()

# Reference-coordinate float tracks alongside haplotypes
ds_ref_tracks = ds.with_seqs("haplotypes").with_tracks(["read-depth"]).with_settings(realign_tracks=False)

# Interval tracks alongside haplotypes (realign_tracks=False is required)
ds_itvs = (
    ds.with_seqs("haplotypes")
    .with_tracks(["read-depth"], kind="intervals")
    .with_settings(realign_tracks=False)
)
```

In `"flat"` output mode (`with_output_format("flat")`), float tracks return `FlatRagged` and interval tracks (`kind="intervals"`) return [`FlatIntervals`](api.md#genvarloader.FlatIntervals), which carries `.starts`, `.ends`, `.values` as `FlatRagged` fields and converts back via `.to_ragged()` → [`RaggedIntervals`](api.md#genvarloader.RaggedIntervals).

## Per-haplotype tracks

A track written with `FigWigs(..., haps=...)` has one signal per haplotype (`hap_intervals/`, see [Dataset format](format.md)). It is **inactive by default**: `Dataset.open` activates only per-sample and annotation tracks, so name it in `with_tracks`.

```python
ds = gvl.Dataset.open("atac.gvl", reference="ref.fa").with_seqs("haplotypes").with_tracks("atac")
haps, tracks = ds[0, 0]  # tracks: (tracks, ploidy, ~length), row p realigned onto haplotype p
```

Each haplotype's track is realigned along that haplotype's own indels, so the two rows differ. A per-haplotype track is served only when all of these hold; otherwise building the view or reading it raises `ValueError: Per-haplotype track(s) ... need haplotype-realigned output` (except as noted for splicing below):

- `with_seqs('haplotypes')` or `'annotated'` (not `None`, `'reference'`, `'variants'` or `'variant-windows'`);
- `realign_tracks=True` (the default);
- `kind='tracks'` (not `'intervals'`);
- `unphased_union=False` (the default);
- no splicing active (a `NotImplementedError`, raised upstream).

These are refused separately, each with a `NotImplementedError` naming per-haplotype tracks: `n_intervals()`, `write_transformed_track` and `gvl.concat`. A track whose stored ploidy differs from the dataset's raises a `ValueError` at `Dataset.open`, and so does a missing or corrupt `hap_intervals/<name>/meta.json`.

The producer contract: `haps[i]` in `FigWigs` is genotype ploid `i`. gvl pairs signal `i` with ploid `i` and cannot verify it.

**Limitations.**

- At fixed length (`with_len(n)`), a haplotype with a deletion reads 0 for its trailing bases, because the track is only stored through variants past the region end. This is pre-existing and affects per-sample tracks as well as per-haplotype tracks.
- SVAR2 refuses fixed-length output with tracks (use ragged or variable length).
- SVAR2 and SVAR3 stores left-align indels, so an insertion's anchor can sit one base earlier than in the source VCF, which changes which base a `Repeat5p` fill repeats.

## Variant fields (`var_fields`)

`Dataset.open(..., var_fields=[...])` (and `Dataset.with_settings(var_fields=[...])`) selects which
per-variant fields load onto `"variants"` and `"variant-windows"` output, beyond the default
`["alt", "ilen", "start"]`. Requested names must be a subset of `Dataset.available_var_fields`.

For a BCF/PGEN/`.svar`-backed dataset the available fields are the built-ins (`alt`, `start`,
`ref`, `ilen`, `dosage`) plus any per-variant INFO columns or per-call FORMAT fields the source
carries.

For a **`.svar2`-backed** dataset, `available_var_fields` is
`["alt", "ilen", "start", "ref"]` plus whichever scalar-numeric INFO/FORMAT fields the `.svar2` store was
written with (via `genoray.SparseVar2.from_vcf(info_fields=[...], format_fields=[...])`). `"ref"` is read
from the reference (`reference[start : start + 1 + max(-ilen, 0)]`), so it needs `reference=` like all
`.svar2` variants output (`ValueError` naming `reference=` otherwise). `"dosage"` is not a valid
`var_fields` entry for `.svar2` and requesting it raises.

For a **`.svar3`-backed** dataset, `available_var_fields` is `["alt", "ilen", "start", "ref"]`
followed by the store's INFO/FORMAT fields, in store order; `ref` is read from the reference FASTA
(see [Variants from an SVAR3 store](#variants-from-an-svar3-store)). The store fields are only those
the store was converted with (`genoray.SparseVar3.from_vcf(..., info_fields=[...], format_fields=[...])`),
so check `ds.available_var_fields`. Each is keyed by its bare name, or `"INFO/<name>"` /
`"FORMAT/<name>"` when the name is stored as both (or is a builtin name), as in genoray's
`SparseVar3.available_fields`. Values keep the stored dtype (genoray narrows an `Integer` field
to the smallest dtype that holds its values, e.g. `uint16`). An INFO value is the site's; a FORMAT
value is the sample's, and a missing one is the dtype's sentinel (`NaN` for floats) or the field's
default, as in `SparseVar3.decode`. `Dataset.from_svar3(..., var_fields=[...])` takes them at open
time, like `Dataset.open`. A repeated name is emitted once.

A requested `.svar2` store field shows up on both output kinds (on `.svar3`, `"variants"` only):

```python
ds = gvl.Dataset.open("ds.gvl", reference="ref.fa", var_fields=["AF"])

rv = ds.with_seqs("variants")[0, 0]
rv["AF"]  # per-variant AF values, aligned with rv.alt/.start/.ilen

win = ds.with_seqs(gvl.VarWindowOpt(...)).with_output_format("flat")[0, 0]
win.fields["AF"]  # same field, alongside win.fields["start"]/["ilen"]
```

Allele fields index per variant, aligned with the scalar fields on the same shared offsets:

```python
rv = ds.with_seqs("variants")[0, 0]

for pos, alt in zip(rv.start[0][0], rv.alt[0][0]):
    print(pos, alt)  # 10 b'A'  /  20 b'GG'
```

This requires **seqpro >= 0.22**. On earlier versions `rv.alt[0][0]` returned the
haplotype's alleles concatenated into one `bytes`, which misaligns against
`rv.start` as soon as a window contains an indel.

See the `genvarloader` skill's `.svar2` `var_fields` section for the field-provenance and
dummy-fill details.

## Skipping `gvl.write()` entirely: `StreamingDataset`

Everything above describes [`Dataset`](api.md#genvarloader.Dataset), which reads from an on-disk
directory produced by [`gvl.write()`](api.md#genvarloader.write). [`gvl.StreamingDataset`](api.md#genvarloader.StreamingDataset)
skips that step: it reconstructs haplotype batches directly from a live variant source, with no
`gvl.write()` call and no `.gvl` directory on disk. `variants=` accepts a `.svar`
(SparseVar/SVAR1) store, a VCF/BCF path (`.vcf`, `.vcf.gz`/`.vcf.bgz`, `.bcf`; indexed, normalized the same
way `gvl.write` requires — see [write.md](write.md)), or a PGEN file-set (`.pgen` with sibling
`.pvar`/`.psam`, same trio `gvl.write` expects; **biallelic only**). All three read paths go through
a shared Rust `RecordStreamEngine`, with VCF/BCF decoded window-by-window via genoray's Rust
`VcfRecordSource → ChunkAssembler → DenseChunk` pipeline and PGEN via `PgenRecordSource →
ChunkAssembler → DenseChunk`. **Streaming VCF/BCF makes htslib a hard runtime
requirement** (statically linked into gvl's wheel via genoray's `conversion` feature; no separate
install step).

`StreamingDataset` also accepts `tracks=`, mirroring `gvl.write`'s `IntervalTrack |
Sequence[IntervalTrack]` (a [`BigWigs`](api.md#genvarloader.BigWigs) or
[`Table`](api.md#genvarloader.Table), or a sequence of them) — see "Interval track streaming
(`tracks=`)" below. At least one of `variants=`/`tracks=` is required; `tracks=` alone builds a
tracks-only dataset with no `reference` and no ploidy axis.

For the VCF/BCF path, that normalization requirement is **not enforced**: genoray's
`ChunkAssembler` applies atomization (biallelic split) automatically on read, but does not
perform left-alignment or REF/FASTA check-ref, and does not validate the input at all —
un-normalized or non-left-aligned records are silently accepted (no error) and will break
byte-identical parity. Pre-normalize with `bcftools norm` as described in [write.md](write.md)
before streaming. The `.svar` path is unaffected — it reads from a store validated at build time.

The PGEN path is the opposite case: **multiallelic PGEN is validated and rejected**, loudly, at
construction time (before any genotype decode) — `PgenWindowFiller` requires biallelic (split)
input because it omits pgenlib's `allele_idx_offsets`, which is only correct for biallelic data.
Build a PGEN file-set with `bcftools norm` (as `gvl.write` requires) followed by
`plink2 --make-pgen`; a multiallelic ALT anywhere in the `.pvar` raises immediately rather than
silently misdecoding genotypes.

```python
sds = gvl.StreamingDataset(
    "rois.bed", reference="ref.fa", variants="normed.svar", max_mem="512MB"
).with_seqs("haplotypes")
# or: variants="normed.vcf.gz" / "normed.bcf" -- reads VCF/BCF directly, no .svar needed
# or: variants="normed.pgen" -- reads a plink2 file-set directly (biallelic only)

for data, region_idxs, sample_idxs in sds.to_iter(batch_size=32):
    ...  # data: Ragged[S1], shape (batch, ploidy, ~length)
```

`to_iter` is the one iteration entry point; `to_torch_dataset()` and `to_dataloader()`
are thin wrappers over it. There is no `__iter__` and no random access — `sds[r, s]`
raises `TypeError`, because iteration order is fixed by the data layout.

Peak memory is **independent of cohort size**. `max_mem` (default `"512MB"`, an int
byte count or a size string like `"1g"`/`"2GiB"`) bounds the read-window's offsets
buffer, which `StreamingDataset` derives into a region/sample chunking of the window
so it never grows with the number of samples. Separately, `to_iter`'s `batch_size`
bounds the per-batch haplotype *output* -- each window is read once, then generated
one `batch_size` slice at a time, so output is never materialized for a whole window
at once. Together, peak memory is bounded by `max_mem` (offsets) + `batch_size`
(output), regardless of how many samples or regions the dataset has.

Haplotype (and `with_seqs("annotated")`/`with_seqs("variants")`) output is byte-identical to
`gvl.write(...)` followed by `Dataset.open(...)[r, s]` (at `jitter=0`), on the SVAR1, VCF, and
PGEN backends (`with_seqs("variants")` is not yet wired for `.svar2`). It trades that write step for a slower per-epoch read,
since every window re-reads the live store instead of hitting a pre-indexed dataset — prefer a
written `Dataset` for repeated-epoch training, and `StreamingDataset` for one-shot/inference work
or when you'd rather not pay for the write.

A `.svar3` store is streamed too (`variants="cohort.svar3"`, reference required): each batch queries the store through the same reconstructor as `gvl.Dataset.from_svar3`, so haplotypes (ragged and `with_len(int)`), `with_seqs("variants")` (incl. `var_fields`), `with_seqs("variant-windows", opt)`, read-time `jitter` and haplotype-realigned `tracks=` (ragged, `with_len` and read-time `jitter`; `with_seqs("haplotypes")` only; the same `with_len` tail caveat as the other backends applies) are byte-identical to `from_svar3` / `gvl.write` + `Dataset.open` (run oracles with `rc_neg=False`: streaming never reverse-complements). Nothing is resident per window, so peak memory is set by `batch_size`, independent of cohort size. `with_seqs("annotated")` and `min_af`/`max_af` raise `ValueError` exactly as on a written `.svar3` dataset. Cold (compressed) `.svar3` stores (genoray's cold tier, genoray#239) are read the same way, byte-identical to their hot copy; one decoded-chunk cache (512 MiB) is shared by all contigs of a store. Write one with genoray's `SparseVar3.compress` (genoray >= 6.4.0, which gvl requires).

**Parallelism lives inside Rust, not in worker processes.** For a `.svar2` source, each
read window's haplotypes are reconstructed in coarse *super-batches* dispatched across
cores by a GIL-free Rust kernel — so a single `StreamingDataset` iterator saturates the
machine on its own. `num_workers > 0` is therefore **not** the scaling path (and
`to_dataloader(num_workers>0)` raises): sharding across worker processes would only add
per-worker RAM, IPC, and idle-core overhead on top of work Rust already parallelizes. The
super-batch is `max_mem`-bounded, so this costs no extra peak memory, and iteration order
stays fixed regardless of core count — the `(region_idxs, sample_idxs)` that ride along
with each batch identify every row.

### Output-mode breadth: `with_len`, jitter, `with_seqs("annotated")`, `with_seqs("variants")`, `with_seqs("variant-windows")`

`StreamingDataset` supports the following read-time knobs (issue
[#277](https://github.com/mcvickerlab/GenVarLoader/issues/277)), mirroring the same-named
`Dataset` methods. These Wave A knobs are wired for the **SVAR1, VCF, and PGEN** backends;
the `.svar2` backend does not yet support them (see the `.svar2` note below):

- **`with_len(length: int | "ragged")`** — `"ragged"` (the default) yields each hap's actual
  length; a positive `int` yields exactly that many bases per hap. Unlike `Dataset.with_len`,
  `"variable"` is **not** accepted — `to_iter` always yields `Ragged` (there is no `ArrayDataset`
  analog for a streaming source), so pad the ragged output yourself if you need a dense array.
  Fixed-length output is byte-identical to `Dataset.with_len(L)` at `jitter=0`.
- **`with_settings(*, jitter=, rng=, deterministic=)`** — mirrors the relevant subset of
  `Dataset.with_settings` (same parameter names, note `rng` rather than `seed`). `jitter` is a
  non-negative int: each region's read window is translated by an offset drawn from
  `Uniform[-jitter, jitter]` (window size unchanged), clamped so the translated start stays
  `>= 0` (the translated end may run past the contig end, N-padded). `rng` (a seed int or
  `numpy.random.Generator`) seeds those draws — one `Generator` is created per `to_iter()` call
  and drawn from once per region in sweep order, so a fixed `rng` reproduces the same translated
  windows across calls and runs. **`jitter>0` is a reproducible, rng-seeded *augmentation* — not
  byte-parity** with a written `Dataset`; only `jitter=0` (the default) is parity-gated.
  `jitter>0` currently requires the default engine prefetch mode (combining it with `readahead`
  raises). `deterministic` is reserved for per-hap within-window sub-shifts on fixed-length
  output; that path is a **documented Wave A deferral** (needs a Rust engine API addition) and
  currently has no observable effect.
- **`with_seqs("haplotypes" | "annotated")`** — `"annotated"` returns `RaggedAnnotatedHaps`
  (haplotypes plus per-position `var_idxs`/`ref_coords`), byte-identical to
  `Dataset.with_seqs("annotated")` at `jitter=0`. `var_idxs` are
  dataset-global on every backend (SVAR1, PGEN, VCF), including narrowed/partial-prefix windows
  and windows after the first contig in a multi-contig sweep (issue
  [#305](https://github.com/mcvickerlab/GenVarLoader/issues/305)). For a VCF source the global
  ids come from the `.gvi` index (built on first use, as `gvl.write` does) plus a one-time scan
  of each contig the first time a window touches it.
- **`with_seqs("variants")`** (Wave B PR-B1, issue
  [#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)) — returns `RaggedVariants`
  with the default field set (`alt`, `start`, `ilen`), the same defaults as the written
  `Dataset.with_seqs("variants")`. Variants are clipped to each region's read window (matching
  the written path's region-overlap clip), and output is byte-identical to
  `Dataset.open(...).with_seqs("variants")[r, s]` at `jitter=0`. Streamed variant records carry
  no dataset-global variant id (unlike `AnnotatedHaps.var_idxs`) — each `RaggedVariants` entry is
  self-contained. `min_af`/`max_af` filtering (Wave B PR-B2, below) is wired for this output
  kind; non-default `var_fields` (Wave B PR-B3a, below) selects which extra fields ride along.
- **`with_seqs("variant-windows", opt)`** (Wave B PR-B4, issue
  [#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)) — requires an `opt`
  ([`VarWindowOpt`](api.md#genvarloader.VarWindowOpt)), same as the written path.
  Unlike the written path's `Dataset.with_seqs("variant-windows", opt)[r, s]`, which returns a
  [`FlatVariantWindows`](api.md#genvarloader.FlatVariantWindows), `StreamingDataset` yields a
  plain `dict[str, Ragged]` per batch: keys `start`/`ilen` (one ragged axis, shape
  `(batch, ploidy, ~variants)`) plus whichever of `ref_window`/`alt_window` (`opt.ref`/`opt.alt
  == "window"`) or `ref`/`alt` (`== "allele"`) the options selected — those token buffers carry
  a SECOND ragged axis (`(batch, ploidy, ~variants, ~window_len)`, since window/allele length
  varies per variant). Token dtype (`uint8` or `int32`, from `build_token_lut`) is preserved
  exactly. Byte-identical to `Dataset.open(...).with_output_format("flat")
  .with_seqs("variant-windows", opt)[r, s].to_ragged()` at `jitter=0`, on the SVAR1, VCF, and
  PGEN backends (`.svar2` raises `NotImplementedError` immediately, at `with_seqs` config time).
`var_fields` ride-alongs **are** supported here as of issue
  [#328](https://github.com/mcvickerlab/GenVarLoader/issues/328) — `with_settings(var_fields=[...])` adds the same scalar columns it adds to
  `"variants"` output (and drops `ilen` when it isn't requested), matching the written
  `FlatVariantWindows.fields` exactly. **Still not combinable with `min_af`/`max_af`,
  `unphased_union`, or `dummy_variant`**: AF filtering raises `NotImplementedError` for any
  output kind but `"variants"`, and `StreamingDataset.with_settings` has no
  `unphased_union`/`dummy_variant` parameter at all (unlike `Dataset.with_settings`, which
  supports both for `"variant-windows"` output) — passing either raises a plain `TypeError`
  (unexpected keyword argument), not a documented `NotImplementedError` guard.

`"reference"` output remains **not yet implemented** for `StreamingDataset` — a later Wave B
follow-up (issue [#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)); `with_seqs`
raises `NotImplementedError` for `"reference"`.

#### Variant fields on streaming output (`var_fields`, Wave B PR-B3a)

`StreamingDataset.with_settings(var_fields=[...])` (issue
[#304](https://github.com/mcvickerlab/GenVarLoader/issues/304)) selects which per-variant fields
ride along on the two **variant** output kinds — `with_seqs("variants")` and, as of issue
[#328](https://github.com/mcvickerlab/GenVarLoader/issues/328), `with_seqs("variant-windows", opt)` — mirroring
`Dataset.with_settings(var_fields=...)` (see "Variant fields (`var_fields`)" above). Combining
`var_fields` with a haplotype or annotated output kind raises `NotImplementedError` (the written
path silently ignores it there; streaming fails fast). In window mode the ride-alongs join the
dict alongside `start`/`ilen` and the token buffers, exactly as they join
`FlatVariantWindows.fields` on the written path; `alt`/`ref` are **not** added as scalar columns
there, because in window mode those names denote token buffers selected by `VarWindowOpt`. The
requestable set is **backend-derived**, not read from an on-disk schema, since there is no
written artifact:

| Backend | `available_var_fields` |
|---|---|
| SVAR1 (`.svar`) | `alt`, `ilen`, `start`, every numeric index column except `POS`/`ILEN` (e.g. `AF`), `ref`, `dosage` (iff the store has a cached `dosages.npy`), every genoray custom Number=G FORMAT column the store carries |
| VCF/BCF | `alt`, `ilen`, `start`, every numeric INFO field the live header declares, `ref` |
| PGEN | `alt`, `ilen`, `start`, `ref` (a PGEN record stream has no INFO path) |

**`dosage` and custom per-call FORMAT fields are SVAR1-only**, on both the streaming and written
paths: `gvl.write()` never persists per-call dosage for a VCF/PGEN source, so a *written* dataset
built from one can't serve `dosage` either — streaming declines it with the same `ValueError`
(`"not available"`) a VCF/PGEN-backed `Dataset.with_settings(var_fields=[..., "dosage"])` raises.

Field names that collide with the underlying FFI dict's fixed keys (`alt`, `alt_offsets`, `start`,
`ilen`, `offsets`, `ref`, `ref_offsets`, and the window-mode token buffers `ref_window`,
`ref_window_offsets`, `alt_window`, `alt_window_offsets`) are never advertised — a same-named
source column simply cannot be requested via `var_fields`. The exclusion is uniform across output
kinds rather than conditional on `with_seqs`/`VarWindowOpt`: `available_var_fields` is a
construction-time property, and a field requestable only under some later configuration would be
a worse API than one that is uniformly unavailable.

`available_var_fields` is not always fully **servable**: `StreamingDataset.servable_var_fields`
narrows it to fields the streaming engine can actually gather today. On SVAR1, a numeric INDEX
column like `AF` is advertised (it is a real on-disk numeric column) but not yet servable — the
Rust engine doesn't gather arbitrary SVAR1 index columns yet (deferred follow-up work); requesting
it via `with_settings(var_fields=[..., "AF"])` raises `NotImplementedError` immediately, rather
than failing later at iterate time. `dosage` and custom per-call FORMAT fields ARE servable (Wave B
PR-B3b) — they live parallel to the store's sparse genotype CSR, so the Rust engine gathers them
the same way it gathers genotypes, by CSR position rather than variant id, and the field's
registered dtype is preserved **exactly** (not coerced) for `float32`/`int32`/`int16` — the three
dtypes genoray custom FORMAT fields use today — matching the written path byte-for-byte. On
VCF/BCF, every advertised field is servable (`servable_var_fields == available_var_fields`) — the
Rust `VcfWindowFiller` wires every declared numeric INFO field through directly.

`StreamingDataset.active_var_fields` reports the currently-configured list — the requested
`var_fields`, or the builtin default `["alt", "ilen", "start"]` when never set (reproduced
byte-for-byte so unconfigured streaming output matches `with_seqs("variants")`'s pre-`var_fields`
behavior).

```{caution}
For a VCF/BCF source, streaming's `available_var_fields` can be a **strict superset** of the
written path's: `gvl.write()` only ever persists one numeric INFO column into a written dataset's
queryable schema (`AF`, when the header declares it — see the AF-filtering section below). Any
*other* declared numeric INFO field (e.g. an `Integer DP`) is something streaming can serve live,
but the written path cannot expose at all (it stays buried in a nested `INFO` struct column that
the written-path schema scan never surfaces as a top-level field) — requesting it via
`Dataset.with_settings(var_fields=[..., "DP"])` raises `ValueError: Missing variant fields: ['DP']`.
This is a permanent asymmetry between the two paths for VCF/BCF sources, not a bug.
```

#### Allele-frequency filtering (`min_af`/`max_af`, Wave B PR-B2)

`StreamingDataset.with_settings(min_af=, max_af=)` (issue
[#317](https://github.com/mcvickerlab/GenVarLoader/issues/317)) mirrors
`Dataset.with_settings(min_af=, max_af=)`: inclusive AF bounds applied as a per-variant filter,
supported **only** for `with_seqs("variants")` output — combining `min_af`/`max_af` with any
other output kind (`"haplotypes"`, `"annotated"`, `"reference"`, `"variant-windows"`) raises
`NotImplementedError`, matching the written path. Where the AF comes from depends on the backend:

| Backend | AF source | If unavailable |
|---|---|---|
| SVAR (`.svar`) | The `.svar` index, after running `SparseVar.cache_afs()` on the store | `RuntimeError` |
| VCF/BCF | The VCF/BCF `INFO/AF` header field, read live per window | `RuntimeError` |
| PGEN | Not supported — a PGEN record stream carries no INFO | `RuntimeError` (always) |

When AF filtering is requested but unavailable (an uncached `.svar` store, a VCF/BCF with no
`INFO/AF` field, or any PGEN source), streaming raises the **same** `RuntimeError` message as the
written path ("Either this dataset is not backed by an SVAR file, or the SVAR file has not had
AFs cached yet..."), so the guard behaves identically on both sides.

**VCF/BCF AF now also flows into the written path.** `gvl.write()` caches an `AF` column into the
written `.gvi` index whenever the source VCF/BCF header declares `INFO/AF` (see
[write.md](write.md)), so a written `Dataset` opened from that same VCF/BCF can AF-filter it too
— streaming and written agree by construction, since both read the same `INFO/AF` field.
AF-less VCFs/BCFs are unaffected on both sides.

```{caution}
This VCF/BCF streaming⟺written AF agreement assumes a **single `AF` value per (bi-allelic)
record** — normalize with `bcftools norm -m -any` before writing. If a record's `INFO/AF` carries
multiple values (an ambiguous ALT→AF mapping, e.g. a `Number=.` `AF` left un-subset after a
`bcftools norm -m` split), the two paths diverge: `gvl.write()` **declines** to cache AF (written
filtering then raises the guard), while streaming reads AF **live** and resolves it to the first
value — so streaming may filter where the written path raises. Normalize so each record carries a
single per-ALT `AF` to keep the two byte-identical.
```

The **`.svar2` backend** does not yet support these knobs. It is currently
**`with_seqs("haplotypes")`-only, `jitter=0`, ragged output only**; combining a `.svar2` source
with `jitter>0`, `with_len(<int>)`, `with_seqs("annotated")`, or `with_seqs("variants")` raises
`NotImplementedError` (SVAR2 support is a known follow-up).

### Interval track streaming (`tracks=`)

`StreamingDataset(..., tracks=...)` reads `BigWigs`/`Table` interval data directly, the same way
it reads variants — no `gvl.write()` step. `tracks=` accepts an `IntervalTrack` (a
[`BigWigs`](api.md#genvarloader.BigWigs) or [`Table`](api.md#genvarloader.Table)) or a sequence
of them, exactly like `gvl.write`'s `tracks=`. Passing `tracks=` alone (no `variants=`) builds a
tracks-only dataset — `reference` is not needed, there is no ploidy axis, and `with_seqs` raises;
passing it alongside `variants=` attaches both sources to the same dataset.

```python
sds = gvl.StreamingDataset(
    "rois.bed", tracks=gvl.BigWigs.from_table("signal", "bw_table.tsv")
)  # tracks-only: no reference, no variants=

for tracks, region_idxs, sample_idxs in sds.to_iter(batch_size=32):
    ...  # tracks: Ragged[f32], shape (batch, n_tracks, ~length)
```

The track axis is ordered by track **name** (lexicographic sort), never by `tracks=` argument
order — this matches the written path's sorted `available_tracks`. Annotation tracks
(`annot_tracks=`, below) come after all per-sample tracks, name-sorted among themselves. The axis is **never
squeezed**: even a single track yields a length-1 axis, so shapes are always rank-4 (with a
ploidy axis) or rank-3 (without one), never rank-3/rank-2 for the one-track case.

**Annotation tracks (`annot_tracks=`).** `StreamingDataset(..., annot_tracks={name: source})`
streams the sample-independent tracks `gvl.write(annot_tracks=...)` stores in `annot_intervals/`.
`source` is a bigWig path, a BED-like path, or a BED-like frame
(`chrom, chromStart, chromEnd, score`; `score` defaults to 1 if absent, e.g. a 4-column BED). Each region's annotation intervals are read once and
shared by every sample, then re-aligned to haplotypes like any per-sample track; the output is
byte-identical to a written dataset built with the same `annot_tracks`. It composes with
`variants=` and/or `tracks=`; names must be unique across `tracks=` and `annot_tracks=`.
`annot_tracks=` alone raises `NotImplementedError` — with no per-sample source there is no
sample axis to stream over.

Output shape depends on whether the tracks are re-aligned to haplotype coordinates
(`realign_tracks`, default `True`, same meaning as `Dataset.with_settings(realign_tracks=)`):

| Case | Shape |
|---|---|
| No variant source, or `realign_tracks=False` | `(batch, n_tracks, ~length)` |
| Variant source + `realign_tracks=True` (default) | `(batch, n_tracks, ploidy, ~length)` |

````{important}
**With a variant source AND tracks, `to_iter()` yields a `(haplotypes, tracks)` pair**, the same
2-tuple (and the same order) a written `gvl.Dataset[r, s]` returns when both are configured.
Tracks-only datasets (no `variants=`) yield the tracks alone — again matching the written path,
which returns tracks alone when no sequences are active.

```python
sds = gvl.StreamingDataset("rois.bed", reference="ref.fa", variants="cohort.svar",
                           tracks=gvl.BigWigs.from_table("signal", "bw_table.tsv"))

for (haps, tracks), region_idxs, sample_idxs in sds.to_iter(batch_size=32):
    ...  # haps:   Ragged[S1],  shape (batch, ploidy, ~length)
    ...  # tracks: Ragged[f32], shape (batch, n_tracks, ploidy, ~length)
```
````

**Mixed variants + tracks is supported on every variant backend**: `.svar` (SVAR1), `.svar2`
(SVAR2), VCF/BCF and PGEN. Tracks alone (no `variants=`) work on every backend combination too,
since there is nothing to re-align against.

`with_seqs` combined with tracks only wires the default `"haplotypes"` kind; the written path
supports more, and streaming's gaps raise rather than silently degrade:

| `with_seqs(...)` + tracks | Written `Dataset` | `StreamingDataset` |
|---|---|---|
| `"variant-windows"`, `realign_tracks=True` | `ValueError` (windows are reference-oriented; re-alignment is refused) | same `ValueError` |
| `"variant-windows"`, `realign_tracks=False` | supported | `NotImplementedError` (not yet wired) |
| `"variants"` (either `realign_tracks`) | supported | `NotImplementedError` (not yet wired) |
| `"annotated"` (either `realign_tracks`) | supported | `NotImplementedError` (not yet wired) |

Two new methods configure track output, both mirroring their `Dataset` namesakes:

- **`with_settings(realign_tracks=...)`** — `True` (default) re-aligns tracks to haplotype
  coordinates (needs a variant source); `False` keeps reference coordinates and drops the ploidy
  axis. Only meaningful when `tracks=` was given.
- **`with_insertion_fill(fill)`** — sets the per-track insertion-fill strategy used while
  re-aligning (a single `InsertionFill` for every track, or a `dict[str, InsertionFill]` keyed by
  track name). Raises `ValueError` if the dataset has no tracks, or if `realign_tracks=False` (the
  setting would have no effect) — same guard as `Dataset.with_insertion_fill`.

  `FlankSample` caveat: its RNG mixes `base_seed` with the batch-local query index, so output is
  reproducible for a fixed batching configuration but **not** across different `batch_size`
  values (nor equal to single-cell `ds[r, s]`, which is always query index 0). This applies to
  every batched path, written or streaming.

**`iteration_order`** (`"auto" | "regions" | "samples"`, constructor arg) picks region-major vs
sample-major sweeps. `"auto"` resolves at construction from the source mix:

| Sources | `"auto"` resolves to | Why |
|---|---|---|
| variants only | `"regions"` | Variant stores are position-major; a region window is one contiguous span |
| tracks only | `"samples"` | `BigWigs` holds one file per sample; sample-major walks a single file front-to-back |
| variants + tracks | `"regions"` | Favours the variant axis — **deliberately non-optimal for the track axis** |

For a mixed variants + tracks dataset, `"auto"` therefore optimises the variant side at the track
side's expense. If track reads dominate your wall-clock, pass `iteration_order="samples"`
explicitly — that is the intended escape hatch, not a workaround.

Either way it is a **no-op unless `max_mem` forces the sample axis to chunk** —
below that threshold both orders visit the identical plan. The threshold depends on how many
tracks are attached and on their interval density (each track adds 12 B per interval per cell to the `max_mem` budget, with the density sampled from a small deterministic set of regions and samples at construction; if sampling is impossible a 768 B/cell/track fallback is used and logged), so don't compute it by
hand — check the `iteration_order_is_active` property instead:

```python
sds.iteration_order_is_active  # True iff iteration_order actually changes anything here
```

**Read-time jitter with tracks.** `with_settings(jitter=..., rng=...)` works with tracks-only
datasets and with variants + tracks (including the default `realign_tracks=True`) on the SVAR1,
VCF/BCF and PGEN backends. Each region's window is translated by one offset, and the track read
(including the deletion-extension query) follows the translated window, so the output is
byte-identical to an un-jittered stream over the same regions translated by those offsets. As with
variants-only streaming, jitter is a per-region translation, not a per-row draw, so it does not
reproduce a written `Dataset`'s random jitter bytes for a given `rng`. `.svar2` sources still do
not support `jitter>0`.

```{note}
Two different knobs are called "jitter" and both bear on parity. `with_settings(jitter=...)` is
**read-time** jitter on a `StreamingDataset`; `gvl.write(..., max_jitter=...)` is a **write-time**
parameter of the written dataset you compare against. Satisfying one says nothing about the other
— a streaming dataset at `jitter=0` still fails the parity gate below if its oracle was written
with `max_jitter>0`.
```

**Parity with `extend_to_length=True` / `max_jitter>0` writes.** Ragged output, and any fixed
`with_len(L)` that does not exceed a haplotype's natural (deletion-shrunk) length, is
byte-identical to the written dataset whichever way it was written. There is one deliberate
difference. When `L` exceeds a re-aligned haplotype's natural length its track tail reads
reference past the region end. A written dataset holds real signal there only out to its *stored
extent*, which `extend_to_length=True` (the `gvl.write` default) and `max_jitter` widen and which
depends on every sample in the cohort; a streaming window holds a sample chunk and does no
whole-cohort scan, so it zero-fills past the region end. With `extend_to_length=False,
max_jitter=None` the two agree for every `L`. To compare against a written dataset at such an `L`,
write the oracle that way. Measurements and the reasoning are in
`docs/superpowers/specs/2026-12-18-streaming-track-extension-parity.md`. **Exception — `.svar2`
sources:** `gvl.write` rejects `extend_to_length=False` for a `.svar2` variant source, so build a
`.svar2` mixed oracle with the default `extend_to_length=True`; SVAR2 mixed tracks are ragged-only
and exact against it.

`StreamingDataset` is otherwise more limited than `Dataset`: it accepts `.svar`, `.svar2`, VCF/BCF,
and PGEN (biallelic only) variant sources, and is **iterable-only** — `sds[r, s]` raises
`TypeError`; use `sds.to_iter(...)` (or `to_dataloader(...)` for torch). `sample_idxs` index into
`sds.samples` (lexicographically-sorted sample names, matching `gvl.write()`), not the variant
source's native column order. See the `genvarloader` skill for the
full list of what's not yet wired.

## GPU variant windows

`"variant-windows"` output and the ride-along `flank_tokens` of flat `"variants"` output can be assembled on a GPU instead of the CPU. The CPU workers only gather the per-variant inputs (positions, indel lengths, ALT bytes, precomputed offsets) into a small, picklable `WindowPayload`; a Triton kernel then reads a 2-bit packed copy of the reference on the device and writes the tokens. Results are byte-identical to the CPU path.

Install the extra (`torch>=2`, `triton>=3`):

```bash
pip install genvarloader[gpu]
```

Importing `genvarloader` never imports torch or triton, and `deferred=True` (the CPU payload) needs neither. Asking for a device build without the extra (a `device` on `VarWindowOpt` or `VariantsOpt`, `to_dataloader(device=)`, `GpuReference.from_reference`, or `payload.to_device`) raises an `ImportError` naming `genvarloader[gpu]` right away.

The GPU path pays off once batches reach a few thousand variants (about 1.1x end-to-end at ~4k variants with `flank_length=16`, 2.4x with `flank_length=128`), and the gain grows with batch size and flank length (1.6x and 4.3x at ~15k variants). At a few hundred variants per batch it is still somewhat slower end-to-end than the CPU path (about 0.7x at `flank_length=16`, 0.9x at 128), because each batch carries a fixed host-side cost of about 0.14–0.27 ms. See `experiments/bench_gpu_windows/README.md` for measurements.

The flow has two steps: (1) the dataset returns a CPU `WindowPayload` instead of the window output, and (2) `payload.to_device(gpu_ref)` (equivalently `gvl.build_windows(payload, gpu_ref)`) builds the tokens on the device using a `GpuReference`.

### With `to_dataloader(device=)`

The simplest route. Workers build payloads; the main-process iterator converts each batch to device tensors.

```python
import genvarloader as gvl

opt = gvl.VarWindowOpt(flank_length=128, token_alphabet=b"ACGT", unknown_token=4)
ds = ds.with_output_format("flat").with_seqs(opt)

dl = ds.to_dataloader(batch_size=32, num_workers=4, device="cuda:0")
for batch in dl:
    batch.alt_window  # device-backed token buffer
```

`to_dataloader(device=)` returns a DataLoader-like iterable that forwards `len()` and attributes to the wrapped `DataLoader`. A user `transform` runs in the workers and receives the CPU `WindowPayload`, not device tensors. The device conversion happens afterwards in the main process. For flank tokens use `with_seqs(gvl.VariantsOpt(flank_length=..., token_alphabet=..., unknown_token=..., device="cuda:0"))` instead, or pass `device=` to `to_dataloader`.

### With your own DataLoader

Set `deferred=True` so `ds[...]` returns a `WindowPayload`, then finish the build yourself. Indexing with a whole batch of instances (`ds[region_idxs, sample_idxs]`) already returns one `WindowPayload` for the batch, so a plain torch `DataLoader` must not collate per-instance items: pass `batch_size=None` and a `BatchSampler` as the `sampler` (or supply your own `collate_fn`). Then call `payload.to_device(gpu_ref)` in the main process, e.g. in the training loop.

```python
import torch.utils.data as td

opt = gvl.VarWindowOpt(
    flank_length=128, token_alphabet=b"ACGT", unknown_token=4, deferred=True
)
ds = ds.with_output_format("flat").with_seqs(opt)

gpu_ref = gvl.GpuReference.from_reference(ds.reference, "cuda:0")
tds = ds.to_torch_dataset(return_indices=False, transform=None)
sampler = td.BatchSampler(td.RandomSampler(tds), batch_size=32, drop_last=False)
dl = td.DataLoader(tds, batch_size=None, sampler=sampler, num_workers=4)
for payload in dl:  # one WindowPayload per batch, built in the workers
    win = payload.to_device(gpu_ref)  # same as gvl.build_windows(payload, gpu_ref)
```

`ds.to_dataloader(batch_size=32, num_workers=4)` (without `device=`) sets up the same batch sampling and also yields one `WindowPayload` per batch.

For ride-along flank tokens the equivalent is `with_seqs(gvl.VariantsOpt(..., deferred=True))`. Deferral applies only when `flank_length` is non-zero; otherwise the output is eager. Any later `with_seqs` call without a `VariantsOpt` turns the deferred/device flank-token build off again (the flank settings stay).

`GpuReference` holds the genome 2-bit packed on the device (about 0.8 GB for hg38; packing it the first time takes about 1.2 GB of host memory beyond the reference itself). The packed form is cached as `twobit-v1.npz` next to the `.gvlfa` reference cache. `gvl.GpuReference.from_reference(ref, device)` builds one; the `device=` paths reuse a process-wide cache so the genome is packed and uploaded once per device.

### Restrictions (v1)

- `device=` (on `VarWindowOpt` or `VariantsOpt`) cannot be used while indexing inside a DataLoader worker, because CUDA must not be initialized in workers; this raises `RuntimeError`. Use `deferred=True` plus `payload.to_device(...)`, or `to_dataloader(device=)`. See the [FAQ](faq.md).
- Deferred or device builds require `with_output_format("flat")` (`ValueError` otherwise).
- `deferred=True` together with a `device` is invalid (`ValueError` when the option is built).
- `to_dataloader(mode="buffered" | "double_buffered")` with a deferred or device setting raises `ValueError`.
- `flank_source="haplotype"`, tracks, and `.svar2` datasets combined with deferred or device builds raise `ValueError`.
- Device-backed outputs hold torch tensors, so the numpy helpers (`to_ragged`, slicing, `fill_empty_groups`, `reverse_masked`) raise `TypeError` on them.

## GPU haplotypes

Haplotypes from an SVAR3 (`.svar3`) dataset can be assembled on a GPU too. The CPU work shrinks to planning: the Rust core that writes haplotype bytes instead emits each haplotype as a short list of copy segments (a run of reference bases, an ALT allele, or padding) into a small, picklable `HapPayload`. A Triton kernel then gathers the bytes from the 2-bit packed `GpuReference` on the device. The result is byte-identical to the CPU `ds[...]` for every output length (`"ragged"`, `"variable"`, fixed), jitter, `deterministic` (random shifts use the same RNG draw for the same seed), `rc_neg`, and spliced datasets. It needs the same `gpu` extra as GPU variant windows. [Landmark positions](#landmark-positions) come back beside the payload or device result.

Device results are `DeviceHaps`. `data` is a uint8 torch tensor holding the haplotype bytes. `shape` is the outer shape the CPU output would have, e.g. `(batch, ploidy)`, or `(ploidy,)` for one cell. Ragged output is a flat `data` plus int64 `offsets`, one entry per sequence in row-major order over `shape` (`prod(shape) + 1` entries; when spliced each sequence is a whole spliced transcript haplotype, one per (transcript, sample, ploid)). Fixed and `"variable"` lengths give `data` of shape `(*shape, L)` and `offsets=None`; `"variable"` pads with `N` on the right, as the CPU path does.

The GPU path helps most with large batches of long windows. At 524,288 bp fixed-length windows (Borzoi scale), end-to-end DataLoader throughput against the CPU path plus an unpinned `.to("cuda")` of each batch was about 1.1x at 2 cells per batch, 2.2x at 8 and 2.5x at 16, each against the best of 4 or 8 CPU workers (up to 3x against a slower CPU worker count). That is short of the 3x design target. Compare your own batch size against the CPU path; see `experiments/bench_gpu_haplotypes/README.md`.

### Indexing on a device

```python
import genvarloader as gvl

ds = gvl.Dataset.open("cohort.gvl", reference="hg38.fa").with_seqs("haplotypes")
dev = ds.with_len(2048).with_seqs(gvl.HapOpt(device="cuda:0"))
haps = dev[region_idxs, sample_idxs]  # DeviceHaps, data: (b, ploidy, 2048) uint8
```

### With `to_dataloader(device=)`

```python
dl = ds.with_len(2048).to_dataloader(batch_size=32, num_workers=4, device="cuda:0")
for haps in dl:  # DeviceHaps; the workers built HapPayloads on the CPU
    x = haps.data
```

A user `transform` runs in the workers and receives the CPU `HapPayload`.

### With your own DataLoader

`with_seqs(gvl.HapOpt(deferred=True))` makes `ds[...]` return a `HapPayload`, which needs neither torch nor triton and pickles cheaply. Finish it in the main process with `payload.to_device(gpu_ref)` (equivalently `gvl.build_haplotypes(payload, gpu_ref)`). As with window payloads, one `ds[r_idxs, s_idxs]` call returns one payload for the whole batch, so a plain torch `DataLoader` needs `batch_size=None` and a `BatchSampler` as `sampler`.

```python
import torch.utils.data as td

ds = ds.with_len(2048).with_seqs(gvl.HapOpt(deferred=True))
gpu_ref = gvl.GpuReference.from_reference(ds.reference, "cuda:0")
tds = ds.to_torch_dataset(return_indices=False, transform=None)
sampler = td.BatchSampler(td.RandomSampler(tds), batch_size=32, drop_last=False)
for payload in td.DataLoader(tds, batch_size=None, sampler=sampler, num_workers=4):
    haps = payload.to_device(gpu_ref)  # same as gvl.build_haplotypes(payload, gpu_ref)
```

### Restrictions

- SVAR3 datasets only. `gvl.HapOpt(...)` selects haplotype output, so it cannot be attached to any other output kind; passing one with `device`, `deferred` or `translate` to `with_seqs` on an SVAR1/SVAR2 dataset raises `ValueError` (convert the variants with `genoray.SparseVar3.from_svar1` / `from_svar2` / `from_vcf`). `with_seqs("haplotypes")` (same as `gvl.HapOpt()`) or any other output kind turns it off again.
- `gvl.HapOpt(device=..., deferred=True)` is invalid (`ValueError`): `deferred` builds a CPU payload to finish later, `device` builds now.
- Tracks combined with a deferred or device haplotype build raise `ValueError`, as does `to_dataloader(mode="buffered" | "double_buffered")`.
- `HapOpt(device=...)` cannot be used while indexing inside a DataLoader worker (`RuntimeError`); use `HapOpt(deferred=True)` or `to_dataloader(device=)`. See the [FAQ](faq.md).
- A token alphabet set with `VariantsOpt(token_alphabet=...)` applies to flank tokens only; haplotypes stay bytes, matching the CPU output.

### Translating DNA to protein on the device

`gvl.translate_on_device(seqs, offsets, truncate_stop=False)` translates ragged DNA rows that are already on a CUDA device into protein without a round trip through the host. `seqs` is a 1-D `uint8` tensor of ASCII nucleotides and `offsets` a 1-D `int64` tensor of `n_rows + 1` row boundaries (non-decreasing and within `seqs`; this is not checked); it returns `(aa, aa_offsets)` on the same device, with `aa` as ASCII amino-acid bytes and `aa_offsets` starting at 0.

The output is byte-identical to `seqpro.AA.translate(..., unknown="X")` on the same rows trimmed to a multiple of 3:

- Each row is read in frame from its first base. A trailing partial codon (1 or 2 bases) is dropped, so a row of length `n` yields `n // 3` amino acids.
- Only the standard genetic code is supported (`seqpro.alphabets.canonical_codons_to_aas`); stops (`TAA`, `TAG`, `TGA`) become `*`.
- Translation is case-insensitive. A codon containing any byte outside `ACGTacgt` (`N`, IUPAC codes, `-`) becomes `X`.
- `truncate_stop=True` cuts each row right after its first `*` (the stop is kept).

It needs the `gpu` extra; without it the call raises `ImportError`. CPU tensors raise `ValueError` unless the Triton interpreter is enabled (`TRITON_INTERPRET=1`, for testing).

```python
aa, aa_offsets = gvl.translate_on_device(seqs, offsets, truncate_stop=True)
```

### Spliced haplotypes as protein: `HapOpt(translate=True)`

`with_seqs(gvl.HapOpt(device=..., translate=True))` (or `HapOpt(deferred=True, translate=True)`) runs that translation as the last step of the device build, so a spliced SVAR3 dataset yields each transcript haplotype as protein without the DNA ever leaving the GPU. The result is still a `DeviceHaps`: `data` holds the uint8 ASCII amino acids, `offsets` the int64 amino-acid offsets, one per (transcript, sample, ploid) haplotype (`prod(shape) + 1` entries, row-major over `shape`), and `shape` is unchanged, e.g. `(transcripts, samples, ploidy)`. Translation uses the rules above with `truncate_stop=False`: each spliced haplotype is read in frame from its first base, its trailing partial codon is dropped, and stops show as `*` without ending the protein. The protein equals `seqpro.AA.translate(..., unknown="X")` on the CPU spliced haplotype trimmed to a multiple of 3.

Because translation starts at the first base of each spliced haplotype, the output is the real protein only when the splice regions are CDS segments (as `gvl.get_splice_bed` writes; exon BEDs that include UTRs shift the frame) and `rc_neg=True` (the default), so minus-strand transcripts are reverse-complemented before translation. Otherwise the bytes still match seqpro but are not a meaningful protein.

```python
ds = gvl.Dataset.open(
    "cohort.gvl", reference="hg38.fa", splice_info=("transcript_id", "exon_number")
).with_seqs("haplotypes")
prot = ds.with_seqs(gvl.HapOpt(device="cuda:0", translate=True))[:, :]  # DeviceHaps of protein
tr = ds.with_seqs(gvl.HapOpt(deferred=True, translate=True))
for prot in tr.to_dataloader(batch_size=32, device="cuda:0"):
    aa, aa_offsets = prot.data, prot.offsets
```

It works on all three device paths: `HapOpt(device=...)`, `HapOpt(deferred=True)` (the `HapPayload` carries the flag, so `payload.to_device(gpu_ref)` and `gvl.build_haplotypes` return protein), and `to_dataloader(device=)` over a deferred dataset. Because the CPU path does not translate, `gvl.HapOpt(translate=True)` without `device` or `deferred` raises `ValueError` on construction. It also needs an SVAR3 dataset with a splice map and output length `"ragged"`; otherwise `with_seqs`, `with_settings(splice_info=False)` or `with_len` raises `ValueError` naming what is missing. `with_seqs("haplotypes")` turns it off.
