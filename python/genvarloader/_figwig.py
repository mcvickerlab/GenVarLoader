"""Multi-track figwig source: `gvl.FigWigs`.

figwig is an optional dependency (`pip install 'genvarloader[figwig]'`): this module never
imports it at import time, only through `_require_figwig` when a `FigWigs` is built or read.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import polars as pl
from numpy.typing import NDArray

__all__ = ["FigWigs"]


def _require_figwig() -> ModuleType:
    """Import figwig, or raise an ImportError naming the extra that provides it."""
    try:
        import figwig
    except ImportError as e:
        raise ImportError(
            "gvl.FigWigs needs the optional figwig package: pip install 'genvarloader[figwig]'"
        ) from e
    return figwig


def _chunks(
    widths: NDArray[np.int64], bytes_per_base: int, max_mem: int
) -> list[slice]:
    """Split consecutive regions greedily so each slice's bytes fit in `max_mem`.

    A slice's bytes are `widths[sl].sum() * bytes_per_base`. Every slice holds at least
    one region, so a single region larger than `max_mem` gets a slice of its own.
    """
    out: list[slice] = []
    start = 0
    acc = 0
    for i, w in enumerate(np.asarray(widths, dtype=np.int64).tolist()):
        cost = w * bytes_per_base
        if i > start and acc + cost > max_mem:
            out.append(slice(start, i))
            start = i
            acc = 0
        acc += cost
    n = len(widths)
    if start < n:
        out.append(slice(start, n))
    return out


def _to_f32_exact(values: NDArray, track: str) -> NDArray[np.float32]:
    """Cast `values` to float32 only if every value is exact in float32.

    NaN become 0 (`np.nan_to_num`) first. float32 is returned as is; integers when every
    `|v| <= 2**24`; float64 (and other floats) when every value round-trips through
    float32. Anything else raises a ValueError naming the track.
    """
    values = np.nan_to_num(values)
    dtype = values.dtype
    if dtype == np.float32:
        return values
    if dtype == np.bool_:
        return values.astype(np.float32)
    if np.issubdtype(dtype, np.integer):
        if values.size == 0 or (
            int(values.min()) >= -(2**24) and int(values.max()) <= 2**24
        ):
            return values.astype(np.float32)
        raise ValueError(
            f"track {track!r} ({dtype}) cannot be cast exactly to float32: it holds"
            f" integers beyond 2**24 (min {values.min()}, max {values.max()})."
        )
    if np.issubdtype(dtype, np.floating):
        with np.errstate(over="ignore", invalid="ignore"):
            f32 = values.astype(np.float32)
            exact = bool(np.all(f32.astype(dtype) == values))
        if exact:
            return f32
        raise ValueError(
            f"track {track!r} ({dtype}) cannot be cast exactly to float32: some values"
            " change when rounded to float32."
        )
    raise ValueError(
        f"track {track!r} ({dtype}) cannot be cast exactly to float32: unsupported dtype."
    )


_FIGWIG_MAX_DENSE_BYTES = 1 << 33
"""Largest dense `FigWigReader.read` output figwig allows without `out=` (8 GiB).

figwig 0.3.2 raises past this (`figwig.figwig._MAX_DENSE_BYTES`, private, so mirrored
here); `FigWigs._write_tracks` splits its reads to stay under it."""


class _LegacyAppender:
    """Append interval chunks to a legacy (unencoded) track directory.

    Writes raw (header-less) `starts.npy`, `ends.npy` (int32) and `values.npy`
    (float32), appended per chunk, and on `close` `offsets.npy` (int64, `n_rows + 1`):
    the byte layout of `_write_ragged_intervals`, which `encode_track_dir` reads.

    Args:
        out_dir: the track directory; it must exist.
    """

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self._files = {}
        try:
            for name in ("starts", "ends", "values"):
                self._files[name] = open(self.out_dir / f"{name}.npy", "wb")
        except BaseException:
            self.abort()
            raise
        self._counts: list[NDArray[np.int64]] = []

    def append(
        self,
        starts: NDArray[np.int32],
        ends: NDArray[np.int32],
        values: NDArray[np.float32],
        counts: NDArray[np.int64],
    ) -> None:
        """Append one chunk: intervals of `len(counts)` rows, `counts[i]` in row `i`."""
        np.ascontiguousarray(starts, dtype=np.int32).tofile(self._files["starts"])
        np.ascontiguousarray(ends, dtype=np.int32).tofile(self._files["ends"])
        np.ascontiguousarray(values, dtype=np.float32).tofile(self._files["values"])
        self._counts.append(np.asarray(counts, dtype=np.int64))

    def abort(self) -> None:
        """Close the streams without writing `offsets.npy` (on error)."""
        for f in self._files.values():
            f.close()

    def close(self) -> None:
        """Close the streams and write `offsets.npy`."""
        from ._utils import lengths_to_offsets

        for f in self._files.values():
            f.close()
        counts = np.concatenate(self._counts) if self._counts else np.empty(0, np.int64)
        lengths_to_offsets(counts, np.int64).tofile(self.out_dir / "offsets.npy")


class FigWigs:
    """Many tracks of many samples from figwig files, discovered by track attributes.

    Every file's track table is read on construction (metadata only). A track is keyed by
    `(track[sample_attr], track[name_attr])` after the `where` filter, so one-sample and
    multi-sample files are handled alike. File names are never trusted: a track's sample
    comes only from its `sample_attr` attribute, and a track without it is an error.

    Example, for somatic-gene-reg C3 files (one `{sample}.{assay}.fw` per sample and
    assay, with float32 tracks `hap1, hap2, unassigned, assignable[, total]`, each with
    attributes `name, dtype, sample, assay, kind`)::

        gvl.FigWigs(
            glob("*.atac.fw"),
            tracks={
                "atac_unassigned": "unassigned",
                "atac_total": "total",
                "atac_assignable": "assignable",
            },
            haps={"atac": ("hap1", "hap2")},
            where={"assay": "atac"},
        )

    Per-haplotype tracks (`haps`) are written to `<dataset>/hap_intervals/<name>/` and
    need a variant source of the same ploidy. That the figwig track at tuple index `p`
    holds the signal of genotype ploid `p` of the variant source is a contract of the
    producer of the files: it is not (and cannot be) checked here.

    Args:
        paths: one figwig file or several.
        tracks: gvl track name -> figwig track name, or a list of figwig track names used
            as their own gvl names. Each becomes a per-sample track.
        haps: gvl track name -> one figwig track name per haplotype, in genotype ploid
            order, e.g. `{"atac": ("hap1", "hap2")}`. Each becomes a per-haplotype track.
            Every tuple has the same length, the ploidy.
        where: extra attribute filter: a track is used only if `str(track.get(k)) == v`
            for every item, e.g. `{"assay": "atac"}`.
        sample_attr: the track attribute that names the sample.
        name_attr: the track attribute that names the track.

    Raises:
        ValueError: at construction, listing every offender, if both `tracks` and `haps`
            are empty; a gvl name is in both `tracks` and `haps`; the `haps` tuples
            differ in length, are empty, or repeat a figwig name; a selected track lacks
            `sample_attr`; a `(sample, track)` pair occurs more than once, within or
            across files; or a sample (the `sample_attr` of any track that passes
            `where`) lacks some requested track (there is no zero-fill).
        TypeError: at construction, if a `haps` value is a plain string rather than a
            tuple of figwig track names.

    Attributes:
        names: per-sample gvl track names, in `tracks` order.
        hap_names: per-haplotype gvl track names, in `haps` order.
        hap_ploidy: the length of the `haps` tuples, or None without `haps`.
        samples: sorted; every sample that has all requested tracks.
        contigs: contigs present in every file, with their lengths, in the first file's
            order.
        dtypes: gvl track name -> the common dtype (`np.result_type`) of the figwig
            tracks' declared dtypes across samples (and, for a per-haplotype track,
            across its tuple).
        paths: the figwig files.
    """

    names: list[str]
    hap_names: list[str]
    hap_ploidy: int | None
    samples: list[str]
    contigs: dict[str, int]
    dtypes: dict[str, np.dtype]
    paths: list[Path]
    _where: dict[tuple[str, str], tuple[int, int, np.dtype]]
    _tracks: dict[str, str]
    _haps: dict[str, tuple[str, ...]]
    _attr_filter: dict[str, str]

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        tracks: Mapping[str, str] | Sequence[str] | None = None,
        haps: Mapping[str, Sequence[str]] | None = None,
        where: Mapping[str, str] | None = None,
        sample_attr: str = "sample",
        name_attr: str = "name",
    ) -> None:
        figwig = _require_figwig()

        if isinstance(paths, (str, Path)):
            paths = [paths]
        self.paths = [Path(p) for p in paths]
        self.sample_attr = sample_attr
        self.name_attr = name_attr
        self._attr_filter = dict(where or {})

        if tracks is None:
            tracks = {}
        elif not isinstance(tracks, Mapping):
            tracks = list(tracks)
            dups = sorted({t for t in tracks if tracks.count(t) > 1})
            if dups:
                raise ValueError(f"duplicate names in `tracks`: {dups}")
            tracks = {t: t for t in tracks}
        if bad_haps := [k for k, v in (haps or {}).items() if isinstance(v, str)]:
            raise TypeError(
                f"`haps` values must be sequences of figwig track names, one per"
                f" haplotype, not a single string: {bad_haps}"
                " (e.g. ('hap1', 'hap2'))."
            )
        self._haps = {k: tuple(str(n) for n in v) for k, v in (haps or {}).items()}
        if not tracks and not self._haps:
            raise ValueError(
                "FigWigs needs at least one of `tracks` (a non-empty list or mapping of"
                " figwig track names) or `haps`."
            )
        if both := [n for n in tracks if n in self._haps]:
            raise ValueError(
                f"gvl track names in both `tracks` and `haps`: {both}. Each gvl name is"
                " either a per-sample or a per-haplotype track."
            )
        if self._haps:
            lengths = {k: len(v) for k, v in self._haps.items()}
            if len(set(lengths.values())) != 1:
                raise ValueError(
                    "every `haps` tuple must have the same length (the ploidy), got"
                    f" lengths {lengths}."
                )
            if empty := [k for k, n in lengths.items() if n == 0]:
                raise ValueError(f"empty `haps` tuples: {empty}.")
            if rep := {k: v for k, v in self._haps.items() if len(set(v)) != len(v)}:
                raise ValueError(
                    "a `haps` tuple repeats a figwig track name, which would feed the"
                    f" same signal to several haplotypes: {rep}."
                )
        self._tracks = dict(tracks)
        self.names = list(self._tracks)
        self.hap_names = list(self._haps)
        self.hap_ploidy = len(next(iter(self._haps.values()))) if self._haps else None
        wanted = set(self._tracks.values()) | {
            n for v in self._haps.values() for n in v
        }

        # Discovery: open each file once for its track table and chrom sizes; keep no reader.
        lacking: list[str] = []
        found: dict[tuple[str, str], list[tuple[int, int, np.dtype]]] = defaultdict(
            list
        )
        all_sizes: list[dict[str, int]] = []
        seen_samples: set[str] = set()
        for file_idx, p in enumerate(self.paths):
            reader = figwig.FigWigReader(p)
            file_tracks = list(reader.tracks)
            all_sizes.append(dict(reader.chrom_sizes))
            del reader
            for track_idx, t in enumerate(file_tracks):
                # 1. where filter
                if not all(str(t.get(k)) == v for k, v in self._attr_filter.items()):
                    continue
                # 2. keep requested names only (but remember the samples of the other
                # where-matching tracks, so a file with none of the names is reported)
                name = t.get(name_attr)
                if name not in wanted:
                    if sample_attr in t:
                        seen_samples.add(str(t[sample_attr]))
                    continue
                # 3. sample attribute required
                if sample_attr not in t:
                    lacking.append(f"{str(p)!r} track {track_idx} ({name!r})")
                    continue
                key = (str(t[sample_attr]), str(name))
                found[key].append((file_idx, track_idx, np.dtype(t["dtype"])))

        if lacking:
            raise ValueError(
                f"a selected figwig track lacks attribute {sample_attr!r} (file names are"
                f" never used to infer samples): {', '.join(lacking)}"
            )

        # 4. duplicate (sample, name) pairs
        dups = {k: v for k, v in found.items() if len(v) > 1}
        if dups:
            lines = [
                f"{k!r} in "
                + ", ".join(f"{str(self.paths[f])!r} track {i}" for f, i, _ in v)
                for k, v in sorted(dups.items())
            ]
            raise ValueError(
                "duplicate (sample, track) pairs across the selected figwig tracks"
                " (narrow them with `where`): " + "; ".join(lines)
            )
        self._where = {k: v[0] for k, v in found.items()}

        # 5. missing pairs
        by_sample: dict[str, set[str]] = {s: set() for s in seen_samples}
        for s, n in self._where:
            by_sample.setdefault(s, set())
            by_sample[s].add(n)
        if not self._where:
            raise ValueError(
                f"no figwig track matched the requested names {sorted(wanted)}"
                f" (name_attr={name_attr!r}, where={self._attr_filter})."
            )
        ordered = list(
            dict.fromkeys(
                [*self._tracks.values(), *(n for v in self._haps.values() for n in v)]
            )
        )
        missing = [
            (s, n) for s in sorted(by_sample) for n in ordered if n not in by_sample[s]
        ]
        if missing:
            raise ValueError(
                "missing (sample, figwig track) pairs; every sample needs every"
                f" requested track: {', '.join(map(repr, missing))}"
            )
        self.samples = sorted(by_sample)

        # dtypes per gvl name: the common dtype of the samples' declared dtypes (each
        # pair is still read in its own dtype and cast to float32 only if exact)
        self.dtypes = {
            gvl_name: np.result_type(
                *{self._where[(s, fw_name)][2] for s in self.samples}
            )
            for gvl_name, fw_name in self._tracks.items()
        }
        for gvl_name, fw_names in self._haps.items():
            self.dtypes[gvl_name] = np.result_type(
                *{self._where[(s, n)][2] for s in self.samples for n in fw_names}
            )

        # contigs: intersection, in the first file's order
        used_files = sorted({f for f, _, _ in self._where.values()})
        sizes = [all_sizes[f] for f in used_files]
        self.contigs = {}
        mismatched = []
        for c, n in sizes[0].items():
            if not all(c in s for s in sizes[1:]):
                continue
            if any(s[c] != n for s in sizes[1:]):
                mismatched.append(c)
                continue
            self.contigs[c] = int(n)
        if mismatched:
            raise ValueError(
                f"figwig files disagree on the length of contigs {mismatched}."
            )

    def _write_tracks(
        self,
        dirs: dict[str, Path],
        bed: pl.DataFrame,
        samples: list[str],
        max_mem: int,
    ) -> None:
        """Write each gvl track to `dirs[name]` as an encoded track directory.

        A per-sample track's directory gets one row per `(region, sample)`, region-major
        (`r * len(samples) + s`) in `bed` row order. A per-haplotype track's directory
        gets one row per `(region, sample, ploid)`, row `(r * len(samples) + s) * P + p`
        holding figwig track `haps[name][p]`, plus `meta.json`
        (`{"ploidy": P, "source_names": [...]}`). Zero-valued bases are not stored.
        Each used figwig file is opened once; regions are read in chunks that fit in
        `max_mem`, grouped by width, one read per file, dtype and width.

        Args:
            dirs: gvl track name -> existing output directory.
            bed: regions, with columns `chrom`, `chromStart` and `chromEnd`.
            samples: the samples to write, in dataset order.
            max_mem: approximate memory budget for the dense per-base buffers.

        Raises:
            ValueError: if a region's contig is not in every file, a sample has no
                tracks here, or a value cannot be cast exactly to float32.
        """
        from genoray._contigs import ContigNormalizer

        from ._dataset._intervals import tracks_to_intervals
        from ._dataset._track_codec import encode_track_dir
        from ._utils import lengths_to_offsets

        figwig = _require_figwig()

        if missing := (set(samples) - set(self.samples)):
            raise ValueError(f"Samples {missing} not found in figwig source.")
        names = [*self.names, *self.hap_names]
        n_samples = len(samples)
        ploidy = self.hap_ploidy or 0
        # rows per region of each gvl track
        stride = {n: n_samples for n in self.names} | {
            n: n_samples * ploidy for n in self.hap_names
        }

        cnorm = ContigNormalizer(list(self.contigs))
        bed_chroms = bed["chrom"].to_list()
        norm = cnorm.norm(bed_chroms)
        if any(c is None for c in norm):
            bad = next(c for n, c in zip(norm, bed_chroms) if n is None)
            files = ", ".join(str(p) for p in self.paths)
            raise ValueError(
                f"Contig {bad!r} not found in figwig source (files: {files})."
            )
        chroms = np.array([str(c) for c in norm])
        starts = bed["chromStart"].to_numpy().astype(np.int64)
        widths = bed["chromEnd"].to_numpy().astype(np.int64) - starts

        # (file, dtype) -> figwig track index -> the (gvl name, row within a region,
        # sample index) it fills
        groups: dict[tuple[int, np.dtype], dict[int, list[tuple[str, int, int]]]] = {}

        def _slot(name: str, fw_name: str, s_i: int, sub_row: int) -> None:
            f, t, dt = self._where[(samples[s_i], fw_name)]
            groups.setdefault((f, dt), {}).setdefault(t, []).append(
                (name, sub_row, s_i)
            )

        for name in self.names:
            for s_i in range(n_samples):
                _slot(name, self._tracks[name], s_i, s_i)
        for name in self.hap_names:
            for s_i in range(n_samples):
                for p, fw_name in enumerate(self._haps[name]):
                    _slot(name, fw_name, s_i, s_i * ploidy + p)
        group_keys = sorted(groups, key=lambda k: (k[0], k[1].str))
        readers = {
            f: figwig.FigWigReader(self.paths[f])
            for f in sorted({f for f, _ in groups})
        }

        # Budget per base of a chunk: the float32 output buffers plus the largest dense
        # figwig read (one (file, dtype) group, every track it serves, native dtype).
        read_bpb = max(len(groups[k]) * k[1].itemsize for k in group_keys)
        bytes_per_base = (
            n_samples
            * (len(self.names) + ploidy * len(self.hap_names))
            * np.dtype(np.float32).itemsize
            + read_bpb
        )
        # each single read also stays under figwig's own dense-output limit
        read_cap = max(1, min(max_mem, _FIGWIG_MAX_DENSE_BYTES))
        appenders: dict[str, _LegacyAppender] = {}
        try:
            for name in names:
                appenders[name] = _LegacyAppender(dirs[name])
            for sl in _chunks(widths, bytes_per_base, max_mem):
                c_chroms, c_starts, c_widths = chroms[sl], starts[sl], widths[sl]
                n_reg = len(c_widths)
                offs_by_k = {
                    k: lengths_to_offsets(np.repeat(c_widths, k), np.int64)
                    for k in set(stride.values())
                }
                row_offs = {name: offs_by_k[stride[name]] for name in names}
                bufs = {
                    name: np.zeros(int(row_offs[name][-1]), np.float32)
                    for name in names
                }
                for w in np.unique(c_widths).tolist():
                    if w <= 0:
                        continue
                    sel_w = np.flatnonzero(c_widths == w)
                    pos = np.arange(w)
                    for key in group_keys:
                        f, dt = key
                        slots = groups[key]
                        t_all = list(slots)
                        per_track = w * dt.itemsize
                        tb = int(min(len(t_all), max(1, read_cap // per_track)))
                        for t0 in range(0, len(t_all), tb):
                            t_idx = t_all[t0 : t0 + tb]
                            rb = max(1, read_cap // (per_track * len(t_idx)))
                            for r0 in range(0, len(sel_w), rb):
                                sel = sel_w[r0 : r0 + rb]
                                self._read_into(
                                    bufs,
                                    readers[f],
                                    f,
                                    slots,
                                    t_idx,
                                    c_chroms[sel],
                                    c_starts[sel],
                                    w,
                                    sel,
                                    stride,
                                    row_offs,
                                    pos,
                                    samples,
                                )
                regions_by_k = {}
                for k in offs_by_k:
                    regions = np.zeros((n_reg * k, 3), np.int32)
                    regions[:, 1] = np.repeat(c_starts, k)
                    regions[:, 2] = np.repeat(c_starts + c_widths, k)
                    regions_by_k[k] = regions
                for name in names:
                    s, e, v, off = tracks_to_intervals(
                        regions_by_k[stride[name]], bufs[name], row_offs[name]
                    )
                    keep = v != 0
                    cum = np.concatenate([[0], np.cumsum(keep, dtype=np.int64)])
                    counts = cum[off[1:]] - cum[off[:-1]]
                    appenders[name].append(s[keep], e[keep], v[keep], counts)
                del bufs
        except BaseException:
            for ap in appenders.values():
                ap.abort()
            raise
        del readers  # figwig 0.3.2's FigWigReader has no close()
        for name in names:
            appenders[name].close()
            encode_track_dir(dirs[name])
        for name in self.hap_names:
            (dirs[name] / "meta.json").write_text(
                json.dumps({"ploidy": ploidy, "source_names": list(self._haps[name])})
            )

    def _read_into(
        self,
        bufs: dict[str, NDArray[np.float32]],
        reader,
        file_idx: int,
        slots: dict[int, list[tuple[str, int, int]]],
        t_idx: list[int],
        chroms: NDArray[np.str_],
        starts: NDArray[np.int64],
        w: int,
        reg: NDArray[np.int64],
        stride: dict[str, int],
        row_offs: dict[str, NDArray[np.int64]],
        pos: NDArray[np.int64],
        samples: list[str],
    ) -> None:
        """Read one dense figwig block and scatter it into the float32 row buffers.

        Windows `[starts[j], starts[j] + w)` on `chroms[j]` of tracks `t_idx`. Window `j`
        is chunk region `reg[j]`; a slot `(name, sub_row, s_i)` puts it at buffer row
        `reg[j] * stride[name] + sub_row` of `bufs[name]`.
        """
        # figwig rejects windows that start before 0: read from 0, shift right
        rd_starts = np.maximum(starts, 0)
        pads = rd_starts - starts
        arr = reader.read(chroms, rd_starts, w, tracks=t_idx)
        arr = np.asarray(arr).reshape(len(starts), len(t_idx), w)
        for j in np.flatnonzero(pads).tolist():
            p = int(min(pads[j], w))
            arr[j, :, p:] = arr[j, :, : w - p].copy()
            arr[j, :, :p] = 0
        for k, t in enumerate(t_idx):
            for name, sub_row, s_i in slots[t]:
                try:
                    vals = _to_f32_exact(arr[:, k], name)
                except ValueError as e:
                    raise ValueError(
                        f"{e} (file {str(self.paths[file_idx])!r}, track index {t},"
                        f" sample {samples[s_i]!r})"
                    ) from e
                rows = reg * stride[name] + sub_row
                bufs[name][row_offs[name][rows][:, None] + pos] = vals

    @classmethod
    def from_table(
        cls,
        table: str | Path | pl.DataFrame,
        tracks: Mapping[str, str] | Sequence[str] | None = None,
        haps: Mapping[str, Sequence[str]] | None = None,
        where: Mapping[str, str] | None = None,
        sample_attr: str = "sample",
        name_attr: str = "name",
    ) -> FigWigs:
        """Build a FigWigs from a table of figwig paths.

        Args:
            table: a `.csv`, `.tsv` or `.txt` (tab-separated) file, or a DataFrame, with
                column `path`. An optional column `sample` is only a cross-check: a file
                whose selected tracks carry any other sample raises. A file with no
                selected tracks (e.g. filtered out by `where`) passes.
            tracks: as in `FigWigs`.
            haps: as in `FigWigs`.
            where: as in `FigWigs`.
            sample_attr: as in `FigWigs`.
            name_attr: as in `FigWigs`.
        """
        if isinstance(table, (str, Path)):
            table = Path(table)
            if table.suffix == ".csv":
                table = pl.read_csv(table)
            elif table.suffix in (".tsv", ".txt"):
                table = pl.read_csv(table, separator="\t")
            else:
                raise ValueError("Table should be a csv or tsv file.")
        if "path" not in table.columns:
            raise ValueError("FigWigs table needs a 'path' column.")
        paths = [str(p) for p in table["path"]]
        fw = cls(
            paths,
            tracks=tracks,
            haps=haps,
            where=where,
            sample_attr=sample_attr,
            name_attr=name_attr,
        )
        if "sample" in table.columns:
            per_file: dict[int, set[str]] = defaultdict(set)
            for (s, _), (f, _, _) in fw._where.items():
                per_file[f].add(s)
            bad = []
            for i, (p, s) in enumerate(zip(paths, table["sample"])):
                if s is None:
                    continue
                others = per_file[i] - {str(s)}
                if others:
                    bad.append(
                        f"row {i} {p!r}: table says {str(s)!r}, selected tracks also"
                        f" carry {sorted(others)}"
                    )
            if bad:
                raise ValueError(
                    "the table's 'sample' column disagrees with the files' track"
                    f" {sample_attr!r} attributes: " + "; ".join(bad)
                )
        return fw
