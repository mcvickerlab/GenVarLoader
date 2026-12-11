# FigWig track source and per-haplotype tracks — design

Status: revised after user review (2026-12-11). Branch `feat/figwig-hap-tracks` off `main`
d5f895af (after #451 SVAR3 realigned tracks and #454 shared track intervals).
Scope chosen by the user: (1) a native multi-track `FigWigs` source, then (2) per-haplotype
tracks. Ship as two PRs, (1) first.

## Intent

somatic-gene-reg (C3 contract) writes one `{sample}.{assay}.fw` per sample and assay with
float32 tracks `hap1`, `hap2`, `unassigned`, `assignable` and optional `total`, selected by
the `name` attribute (attributes: `name, dtype, sample, assay, kind`). A figwig file is
multi-track by design (and may hold several samples), so one source must yield several gvl
tracks. Allele-specific training needs each haplotype to see **its own** signal: today
`HapsTracks` realigns one per-sample reference track onto every haplotype of the sample
(`track_offsets[q]` is shared by all ploids in every realign kernel), so hap 1 and hap 2 get
the same values.

## Decisions (user, 2026-12-11)

1. Per-haplotype tracks are declared with a `haps=` argument (gvl name → per-ploid figwig
   names), not a ploid→name dict.
2. Per-haplotype tracks are stored in a sibling `hap_intervals/` dir; dataset format 3.1.
3. `figwig` is an optional extra, `genvarloader[figwig] = ["figwig>=0.3.2,<0.4"]`.
4. Correction: a `BigWigs(name, paths)`-style one-track-per-reader API does not fit figwig.
   One `FigWigs` reads many tracks from a set of files in one pass.

## Goals

1. `gvl.FigWigs`: one source over many `.fw` files that yields several gvl tracks, usable in
   `gvl.write(tracks=)` and `gvl.add_tracks`, reading each file once per region chunk.
2. Per-haplotype tracks: track ploid `p` holds haplotype `p`'s signal and is realigned only onto
   haplotype `p`, on SVAR1/SVAR2/SVAR3 haplotype datasets, through the existing Rust kernels.

## Non-goals

- Reading `.fw` at `__getitem__` time; datasets still store intervals (format 3 encoding).
- Phasing, unassigned-read redistribution, `total = hap1 + hap2 + unassigned` checks.
- Spliced haplotypes with tracks (already raise on SVAR3); per-hap annotation tracks.
- A Rust reader of the figwig byte format (possible later).

## Anti-goals

- **Never silently feed both haplotypes the same hap signal**, nor hap 1's signal to hap 2.
  A per-hap track used where there is no haplotype axis raises.
- No silent zero-fill for a missing (sample, track); no silent lossy dtype cast.
- No change to what existing datasets return; no numba import in gvl's own modules
  (`tests/parity/test_import_no_numba.py`; figwig is imported lazily).

## Recon (how gvl works today)

- Sources: `BigWigs` (`_bigwig.py:20`) and `Table` (`_table.py`) implement `IntervalTrack`
  (`_types.py:122`): **one `name`**, `samples`, `contigs`, `count_intervals`,
  `_intervals_from_offsets`.
- `gvl.write` assumes **one gvl track per source**: duplicate check on `t.name`
  (`_dataset/_write.py:220-225`); contig/sample intersection per source (`:289-300`); the job
  loop writes `path / "intervals" / tr.name` once per source (`:399-405`). `add_tracks` does the
  same: names `:485-489`, exact sample match `:492-500`, one `atomic_dir` per source
  (`:511-518`). `_write_track_legacy` dispatches by `isinstance` (`:1893`) to Rust writers, then
  `encode_track_dir` (`_track_codec.py`).
- On disk: `<ds>/intervals/<name>/`, one row per `(region, sample)`, region-major
  (`row = r * n_samples + s`, cf. `_impl.py:2252`); values f32 in the legacy layout, re-encoded
  losslessly (u8/i16-at-scale/f16/f32) by the format-3 codec. `Metadata.ploidy` exists
  (`_write.py:109`); `DATASET_FORMAT_VERSION = 3.0.0` (`:58`).
- **No track has a ploidy axis on input.** Output already does: `HapsTracks.__call__`
  (`_reconstruct.py:152`) returns `(b, t, p, l)` (`:286`), filled per track by
  `realigner.fill(o_idx=…)` with one `o_idx` row per query (`:266-277`). Realigners: SVAR1
  `_haps.py:1746` (fused FFI `src/ffi/mod.rs:2824`), SVAR2 `_svar2_haps.py:1942`, SVAR3
  `_svar3_haps.py:1216`. All kernels are **Rust** and read `track_offsets[q]`, `q = k / ploidy`:
  `src/tracks/mod.rs:589`, `:629`, `:781`, `src/svar3/tracks.rs:76`. The hap index already seeds
  insertion fills.
- figwig 0.3.2: `FigWigReader.read(chroms, starts, width, tracks=[...])` returns
  `(n, tracks, width)` for many tracks in one call, but **one width per call**, per-base only (no
  runs), NaN past a contig end, zeros not stored. Mixed track dtypes come back in the narrowest
  common type (float64 for float32 + int32). `fw.tracks` lists each track's attribute dict.

## API (step 1, extended by step 2)

```python
gvl.FigWigs(
    paths: str | Path | Sequence[str | Path],
    tracks: Mapping[str, str] | None = None,            # gvl name -> figwig track name
    haps: Mapping[str, Sequence[str]] | None = None,    # step 2: gvl name -> names per ploid
    where: Mapping[str, str] | None = None,             # extra attribute filter, e.g. {"assay": "atac"}
    sample_attr: str = "sample",
)
FigWigs.from_table(table, tracks=..., haps=..., where=...)  # columns: path (sample optional)
```

Example for C3 files:
`gvl.FigWigs(glob("*.atac.fw"), tracks={"atac_unassigned": "unassigned",
"atac_total": "total", "atac_assignable": "assignable"}, haps={"atac": ("hap1", "hap2")},
where={"assay": "atac"})`.

**Mapping samples to tracks: discovery from attributes (one rule).** On open, every file's
track table is read (`fw.tracks`, metadata only). A track is keyed by
`(track[sample_attr], track["name"])` after the `where` filter. This handles one-sample and
multi-sample files alike, and does not trust file names. A per-sample path dict was rejected:
it cannot express multi-sample files, and its key duplicates (and can contradict) the `sample`
attribute. `from_table` with a `sample` column is only a cross-check: a file's selected tracks
must carry that sample, else raise.

Errors (all `ValueError`, raised at construction, listing every offender):
- a selected track lacks `sample_attr` → raise (no guessing from file names);
- duplicate `(sample, name)` within or across files → raise;
- a sample has some but not all requested figwig names → raise listing missing pairs; there
  is no zero-fill option. `samples` = every sample that has all of them;
- a gvl name in both `tracks` and `haps`, or colliding with another source → raise (write-time
  name check, below); a `haps` tuple whose length ≠ dataset ploidy → raise at write.

**Dtypes.** gvl stores f32 values and the codec narrows them losslessly, so each track is
read in its own dtype (one `read` per dtype group per file) and cast to float32 only if exact:
float32 as is; integer tracks if every value read has `|v| <= 2**24`; float64 tracks only if
every value round-trips through float32. Otherwise raise naming the track. Count tracks then
land in u8/u16 encodings.

Attributes: `names: list[str]` (gvl track names, step 1), `hap_names: list[str]` (step 2),
`samples`, `contigs` (intersection of the files' `chrom_sizes`), `dtypes` per gvl name.

## Write path changes

New internal protocol `MultiTrackSource`: `names`, `hap_names`, `samples`, `contigs`, and
`_write_tracks(dirs: dict[str, Path], bed, samples, max_mem)`. `gvl.write` / `add_tracks`:
- flatten names with `_source_names(tr)` (`[tr.name]` or `tr.names + tr.hap_names`) for the
  duplicate check (`_write.py:220-225`, `:485-489`); contig/sample checks (`:289-300`,
  `:492-500`) work per source unchanged;
- the job loops (`:399-405`, `:511-518`) call `_write_source`: single-track sources go to
  `_write_track` as today; a `MultiTrackSource` gets one dir per name (in `add_tracks`, one
  `atomic_dir` per name inside an `ExitStack`) and writes them all in one pass.

`FigWigs._write_tracks`, per contig, in region chunks sized so that
`n_samples × n_tracks × width × 4 B` fits `max_mem`: group regions by width; for each file one
`read(..., tracks=[all selected track indices])` per dtype group (a multi-sample file serves
all its samples in that call); `nan_to_num`; dtype check; run-length encode each
`(region, sample, track)` row with gvl's Rust `tracks_to_intervals` (`src/ffi/mod.rs:2776`),
dropping zero-valued runs (lossless: painting fills 0); append rows region-major to each
name's legacy layout; then `encode_track_dir` per name. No cross-region interval sharing (#454)
in v1. Each file is opened once per writer (readers cached on the source, closed after).

## Per-haplotype tracks (step 2)

- `haps={"atac": ("hap1", "hap2")}`: tuple index = genotype ploid. Unassigned, total and
  assignable stay ordinary per-sample tracks (`tracks=`), realigned onto every haplotype as
  today. That file hap `i` equals GT ploid `i` of the variant source is a producer contract,
  stated in the docstring.
- On disk: `<ds>/hap_intervals/<name>/`, rows `(r * S + s) * P + p` (written by the same pass
  with `P` figwig names per row group), plus `meta.json`
  `{"ploidy": P, "source_names": [...]}`. Format **3.1.0**; older gvl scans only `intervals/`
  and `annot_intervals/` (`Tracks.from_path`, `_tracks.py:263`) so it ignores hap tracks.
- Read path: `TrackType.HAP` (`_tracks.py:208`), opened as `(n_regions, S * P, None)`
  (`_tracks.py:334`). In `HapsTracks.__call__` and `_interval_spans` (`_reconstruct.py:125`),
  HAP tracks use `o_idx = (idx[:, None] * P + arange(P)).ravel()` and per-`(q, p)` scratch
  offsets. `TrackRealigner.fill` (`_protocol.py:60`) gains `per_hap: bool`, passed by the three
  realigners. Rust: `t = if per_hap { k } else { q }` for `track_offsets[t]` at the four kernel
  sites above, plus a flag on the two FFI entries; `intervals_to_tracks` is already row-generic.
- Guards: a HAP track active without realigned haplotypes (`with_seqs(None|"reference"|
  "variants")`, `realign_tracks=False`, `kind="intervals"`, spliced, `unphased_union`) raises;
  `write_transformed_track` and concat reject HAP tracks in v1.

## Test plan

Step 1 (`tests/unit/test_figwig.py`, `tests/dataset/`; `pytest.importorskip("figwig")`):
- Round trip: same signal written as bigWigs and as `.fw` (zeros, runs, NaN past contig end,
  mixed region widths, two contigs); `gvl.write` with `BigWigs` vs `FigWigs` gives equal decoded
  tracks, reference-coordinate and haplotype-realigned.
- One source, three gvl tracks; one-sample and two-sample files give identical datasets; each
  file opened once (spy on `FigWigReader`).
- Errors: missing `sample` attr, duplicate `(sample, name)`, missing pair, name collision,
  inexact int/float64 cast; an exact uint16 count track is accepted.

Step 2 (`tests/dataset/test_hap_tracks.py`):
- Toy het indel: ploidy 2, a 3 bp deletion on hap 1 only, a 2 bp insertion on hap 2 only,
  different ramps for hap1/hap2; hand-computed expected output per ploid; swapping
  `("hap2", "hap1")` swaps the outputs.
- Parity: hap1 == hap2 gives byte-identical output to today's per-sample track across output
  lengths, jitter, `rc_neg`, every insertion-fill strategy, on SVAR1/SVAR2/SVAR3; Rust unit
  test of the `per_hap` index. Guards raise; a 3.0 reader ignores `hap_intervals/`.

## Dependency

`figwig` (MIT; numpy + numba, BSD) as the optional extra above, lazily imported with an install
hint; pixi `test` feature from bioconda. Risk to check first: gvl's py310 env pins numba 0.59.1
/ numpy 1.26 (`pixi.toml:91-99`); figwig has only been exercised here on numba 0.68 / numpy 2.x.

## Delivery

PR 1 `feat/figwig-tracks`: `FigWigs` (`tracks=`, `where=`), `MultiTrackSource` write path,
extra, step-1 tests, docs. PR 2 stacked `feat/hap-tracks`: `haps=`, format 3.1, `TrackType.HAP`,
kernel flag, guards, step-2 tests, changelog.

## Decided (maintainer, 2026-12-11)

1. `tracks=` also accepts a plain list (`["unassigned", "total"]`), shorthand for `{n: n}`.
2. A sample that lacks a requested track raises at construction (no drop, no zero-fill).
3. (builder check) figwig 0.3.2 round-trips exactly under gvl's py310 pins: checked 2026-12-11 in a
   py3.10 venv with numpy 1.26.4 and numba 0.59.1 (multi-track write, full read, read by track name).
   No py310 carve-out; the PR-1 first task re-runs this inside the pixi `py310` env (conda numba).
4. (builder check) C3 `hap1`/`hap2` (and every other C3 track) are in **reference coordinates**:
   haptracks counts reads aligned to the reference and labels each fragment hap1/hap2/unassigned.
   gvl realigns each hap track onto its own haplotype through the existing kernels (`per_hap` flag);
   no personal-coordinate path is needed.
