# Haplotype landmark positions and sparse pair datasets

Issues: [#480](https://github.com/mcvickerlab/GenVarLoader/issues/480) (landmarks, PR 1),
[#479](https://github.com/mcvickerlab/GenVarLoader/issues/479) (pairs, PR 2, stacked on PR 1).
Both target `main`.

## Intent

Base-resolution models (splicing, TSS/CAGE, polyA, base-level QTLs) read predictions out at specific
genomic landmarks. An upstream indel moves a landmark's index in the window differently on each
haplotype, so users currently re-implement haplotype reconstruction in Python to find it. That is slow
and gets indel edge cases wrong.

Allele-specific work also needs a sparse set of `(region, sample)` pairs. The motivating case is 1.2M
pairs over 28.7k junctions x 1,369 individuals, about 3% of the grid.
`Dataset.from_svar3(...)[r_idx, s_idx]` already reads arbitrary pairs without a written dataset, but
users must build the indices and a sampler themselves, and buffered loading sizes the whole grid.

## Goals

- Return each landmark's 0-based index in each returned haplotype, in the same read as the haplotype.
- Turn a table of pairs into a one-dimensional dataset with batching and shuffling, with no `.gvl`
  store and no pre-decode cache.

## Non-goals

- SVAR1/SVAR2 support (maintenance mode), and VCF/PGEN-written datasets, which store genotypes as SVAR1.
- `StreamingDataset` changes. Its "no pairwise reads" rule stands: the pair mode lives on `Dataset`.
- Landmarks in spliced or protein-translated output, or alongside variants, variant-windows,
  annotated or reference output.
- Fixing existing `Dataset.to_dataloader` behaviour: a plain `sampler` ignores `batch_size` when `mode=None`;
  buffered modes ignore `return_indices` and `transform`, and repeat one shuffled order every epoch.
- New loader combinations. Buffered modes still raise for `deterministic=False` haplotypes and for deferred or
  device builds.

## Anti-goals

- A second implementation of the indel rules. Positions must come from the routine that writes the bases.
- Slower reads when no landmarks are set.
- Memory that grows with `R x S` in the pair path.

## Approaches

**Landmarks**

| | Approach | Trade-off |
|---|---|---|
| **1A, chosen** | Attach landmarks to regions; each read returns positions | Correct under jitter, random shifts and reverse-complement; one new output for loaders to carry |
| 1B | Separate `map_positions(...)` call | Smaller, but reads variants twice and cannot match a randomly jittered or shifted sequence |
| 1C | Per-base reference coordinates for SVAR3 | Most general; 8 extra bytes per base, and users do the lookup |

**Pairs**

| | Approach | Trade-off |
|---|---|---|
| **2A, chosen** | One-dimensional `PairDataset` wrapping a `Dataset` | Natural batching and shuffling; one new public class |
| 2B | Helper returning regions and a sampler | Less API, but keeps the full-grid length and full-grid buffer sizing |

The user picked 1A and 2A, and chose `Dataset.from_svar3` over `StreamingDataset` as the home for pairs.
Everything below is the author's proposal unless it follows directly from those choices.

## PR 1: landmarks

### API

```python
ds = ds.with_landmarks("sites")   # integer or list-of-integer column of ds.regions
ds = ds.with_landmarks(array)     # (n_regions, K) integers, in ds.regions order
ds = ds.with_landmarks(None)      # turn off
haps, pos = ds[r_idx, s_idx]      # pos: int32, (batch, ploidy, K)
```

- Inputs are 0-based genomic coordinates on the region's contig.
- Works on `.svar3` datasets, written or opened with `from_svar3`, with `"haplotypes"` output. Any
  unsupported combination raises an error naming the setting, whichever order the settings were applied in.
- `pos` is a dense array. Rows with fewer than `K` landmarks are padded with `-1`; `K` is the longest row
  in the whole dataset, so it is constant across batches. Null entries also give `-1`.
- Input order within a row is kept. Duplicates are allowed.
- `pos` is the last data output: `(haps, pos)` or `(haps, tracks, pos)`. Where `return_indices` is
  supported (`mode=None`), its indices come after `pos`. Leading dimensions follow the haplotypes' reshape and squeeze rules.
- Landmarks survive `subset_to` and `to_full_dataset`. An array given to a subset dataset covers only that
  subset; regions outside it get all `-1`.

### Position rules

`pos[..., p, k]` indexes haplotype `p` exactly as returned.

| Landmark base | Result |
|---|---|
| Copied from the reference | Index of that base |
| Replaced by a SNP | Index of the ALT base |
| Anchor base of an insertion or deletion | Index of the allele's first base |
| Removed by a deletion, including one starting before the window | `-1` |
| Outside the returned window, including cut off by a shift or a fixed length | `-1` |
| Outside the contig (padding) | `-1` |

- If a shift cuts off an allele's first base, that landmark is `-1`, even if later inserted bases remain.
- Inserted bases have no reference coordinate, so no landmark maps to them.
- When variants overlap, the variants applied to the sequence are the ones that decide the position.
- With reverse-complement, a row of returned length `L` maps index `i` to `L - 1 - i`. `L` is the row's
  length before any batch padding from `with_len("variable")`.
- Jitter moves the window, not the landmark. A landmark outside the BED region but inside the jittered
  window gets a valid index.
- `var_filter="exonic"` applies to positions as it does to bases.
- For haplotype-realigned tracks, `pos` indexes the track too.

### How

- `reconstruct_haplotype_core` stays unchanged. It already reports its output to a `HapSink` as pad, reference
  and allele runs in order. A landmark-aware sink wraps the byte or segment sink and records the output
  index of each landmark.
- Only landmark reads use that sink, so ordinary reads compile to the current code.
- Deferred and device haplotypes (`HapOpt`) get positions from the same planning pass. `pos` stays a NumPy
  array beside the `HapPayload` or `DeviceHaps`.
- `to_dataloader` works in every combination `Dataset` supports today. For `double_buffered`, the producer replays the landmarks, and slot
  sizing adds `4 * ploidy * K` bytes per instance. `pos` uses the existing dense-array slot format.

## PR 2: `PairDataset`

### API

```python
pairs = gvl.PairDataset.from_svar3(
    "cohort.svar3", pair_table, "ref.fa", landmarks="sites", max_jitter=0,
)
len(pairs)               # rows in pair_table
haps, pos = pairs[:64]   # int, slice, integer array or boolean mask
loader = pairs.to_dataloader(batch_size=64, shuffle=True)

pairs = gvl.PairDataset(ds, r_idx, s_idx)   # from any unspliced Dataset
```

- `pair_table` is a DataFrame, or a path in a format `gvl.Table` reads (csv, tsv, txt, parquet, arrow/ipc).
  List-valued landmarks need a DataFrame, parquet or arrow. It has columns `chrom`, `chromStart`, `chromEnd`, `sample` and
  optional `strand`. These are gvl's BED names; the issue's `contig/start/end` are not aliased.
- Row order is preserved and repeated pairs are allowed. Extra columns are kept in `pairs.table`.
- `from_svar3` merges rows with the same coordinates, strand and landmarks into one region, and opens only the
  samples named in the table. Unknown samples or missing columns raise `ValueError`.
- `from_svar3` also takes `max_jitter`, `jitter`, `rng`, `deterministic`, `rc_neg` and `var_fields`,
  with `Dataset.from_svar3`'s meanings.
- `with_len`, `with_seqs`, `with_tracks` and `with_settings` forward to the wrapped dataset and return a new
  `PairDataset`. Turning on splicing raises.
- There is no `PairDataset.with_landmarks`, because pair-ordered and region-ordered values would be easy to
  confuse. Pass `landmarks=` (a `pair_table` column) to `from_svar3`, or call `with_landmarks` on the
  `Dataset` before wrapping it.
- `pairs.dataset`, `pairs.r_idx` and
  `pairs.s_idx` are public.
- An integer index returns one instance without the batch dimension.
- Every output kind of the wrapped dataset works, so landmarks are optional.

### Loading

- `to_dataloader` takes `Dataset.to_dataloader`'s arguments and supports the same
  mode and `device=` combinations.
- A `sampler` yields pair indices. A plain sampler is batched with `batch_size` and `drop_last`; a
  `BatchSampler` is used as is. Buffered modes cut batches at a fixed size, so they raise `ValueError` for a
  `BatchSampler` with uneven batches (a short final batch is fine).
- `return_indices=True` appends the pair indices, not region and sample indices. It and `transform` work in
  every mode, applied on the consumer side, because users need the indices to join labels.
- As on `Dataset`, `shuffle=True` draws a new order on every `iter(loader)`, in every mode. Buffered modes
  kept one order per loader until #481 was fixed.
- Buffered modes compute byte sizes for the listed pairs only. The chunk planner therefore accepts sizes per
  instance as well as the current grid.

## Testing

- **Rust:** randomized variants, windows, shifts and lengths, compared with a brute-force lookup over
  the annotated byte sink's per-base reference positions. The byte and segment sinks must agree.
  The oracle must skip allele bytes whose first base was cut off, since they carry the same position.
- **Hand-written cases:** each row of the position table, a SNP plus deletion at one position, a deletion spanning the window
  start, and both strands.
- **Python:** compare with SVAR1 `"annotated"` output (searching in reference orientation) on the same variants, with jitter,
  fixed length and random shifts under the same seed, and across contigs.
- **Unchanged output:** haplotype bytes are identical with and without landmarks.
- **Pairs:** each result equals `Dataset.from_svar3(...)[r, s]` for the same cell. Cover duplicates, shuffled
  tables, all loader modes, and a check that buffered mode never sizes the full grid.
- **Speed:** haplotype reads without landmarks show no regression in the existing benchmark.

## Docs

Update `api.md`, `dataset.md`, `faq.md`, `README.md` and `skills/genvarloader/SKILL.md` in the PR that adds each
feature. In the streaming roadmap, note that sparse pairs are served by `PairDataset`.

## Left to the builder

Sink structure, FFI signatures, how positions travel through the reconstructors, internal storage of
landmarks, and module layout.
