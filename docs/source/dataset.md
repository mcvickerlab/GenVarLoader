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

`dummy_variant`, `unphased_union=True` (identical to `.svar`: ploid rows concatenated in ploid order, no dedup) and flank tokens (`gvl.VariantsOpt(flank_length=...)`: reference source on the CPU or deferred to the GPU, haplotype source on the CPU only) work with `.svar3` `variants` output. Variant windows (`with_seqs(gvl.VarWindowOpt(...))`, flat output) work too, with the same extras and the same differences, on the CPU or with `deferred=True` / `device=` (a `WindowPayload` identical to the `.svar` one). Spliced variant windows, haplotype flanks with `unphased_union=True` or with `deferred=True` / `device=`, `var_filter="exonic"` with haplotype output, and `min_af`/`max_af` raise `ValueError` on `.svar3`. `min_af`/`max_af` are deprecated on every backend and will be removed with SVAR1/SVAR2 support.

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

Haplotypes from an SVAR3 (`.svar3`) dataset can be assembled on a GPU too. The CPU work shrinks to planning: the Rust core that writes haplotype bytes instead emits each haplotype as a short list of copy segments (a run of reference bases, an ALT allele, or padding) into a small, picklable `HapPayload`. A Triton kernel then gathers the bytes from the 2-bit packed `GpuReference` on the device. The result is byte-identical to the CPU `ds[...]` for every output length (`"ragged"`, `"variable"`, fixed), jitter, `deterministic` (random shifts use the same RNG draw for the same seed), `rc_neg`, and spliced datasets. It needs the same `gpu` extra as GPU variant windows.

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
