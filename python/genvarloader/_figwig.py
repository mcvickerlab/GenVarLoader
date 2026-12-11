"""Multi-track figwig source: `gvl.FigWigs`.

figwig is an optional dependency (`pip install 'genvarloader[figwig]'`): this module never
imports it at import time, only through `_require_figwig` when a `FigWigs` is built or read.
"""

from __future__ import annotations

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
            where={"assay": "atac"},
        )

    Args:
        paths: one figwig file or several.
        tracks: gvl track name -> figwig track name, or a list of figwig track names used
            as their own gvl names.
        where: extra attribute filter: a track is used only if `str(track.get(k)) == v`
            for every item, e.g. `{"assay": "atac"}`.
        sample_attr: the track attribute that names the sample.
        name_attr: the track attribute that names the track.

    Raises:
        ValueError: at construction, listing every offender, if `tracks` is empty; a
            selected track lacks `sample_attr`; a `(sample, track)` pair occurs more than
            once, within or across files; or a sample (the `sample_attr` of any track
            that passes `where`) lacks some requested track (there is no zero-fill).

    Attributes:
        names: gvl track names, in `tracks` order.
        hap_names: per-haplotype gvl track names (empty for now).
        hap_ploidy: ploidy of the per-haplotype tracks (None for now).
        samples: sorted; every sample that has all requested tracks.
        contigs: contigs present in every file, with their lengths, in the first file's
            order.
        dtypes: gvl track name -> the figwig track's declared dtype.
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
    _attr_filter: dict[str, str]

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        tracks: Mapping[str, str] | Sequence[str] | None = None,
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
        if not tracks:
            raise ValueError(
                "FigWigs needs at least one of `tracks` (a non-empty list or mapping of"
                " figwig track names)."
            )
        self._tracks = dict(tracks)
        self.names = list(self._tracks)
        self.hap_names = []
        self.hap_ploidy = None
        wanted = set(self._tracks.values())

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
        ordered = list(dict.fromkeys(self._tracks.values()))
        missing = [
            (s, n) for s in sorted(by_sample) for n in ordered if n not in by_sample[s]
        ]
        if missing:
            raise ValueError(
                "missing (sample, figwig track) pairs; every sample needs every"
                f" requested track: {', '.join(map(repr, missing))}"
            )
        self.samples = sorted(by_sample)

        # dtypes per gvl name: one declared dtype across samples
        self.dtypes = {}
        conflicts = []
        for gvl_name, fw_name in self._tracks.items():
            dts = {self._where[(s, fw_name)][2] for s in self.samples}
            if len(dts) > 1:
                conflicts.append(f"{fw_name!r}: {sorted(map(str, dts))}")
            else:
                self.dtypes[gvl_name] = dts.pop()
        if conflicts:
            raise ValueError(
                "figwig tracks declare different dtypes across samples: "
                + "; ".join(conflicts)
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

    @classmethod
    def from_table(
        cls,
        table: str | Path | pl.DataFrame,
        tracks: Mapping[str, str] | Sequence[str] | None = None,
        where: Mapping[str, str] | None = None,
        sample_attr: str = "sample",
        name_attr: str = "name",
    ) -> FigWigs:
        """Build a FigWigs from a table of figwig paths.

        Args:
            table: a `.csv`, `.tsv` or `.txt` (tab-separated) file, or a DataFrame, with
                column `path`. An optional column `sample` is only a cross-check: each
                file's selected tracks must all carry that sample, else raise.
            tracks: as in `FigWigs`.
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
                if per_file[i] != {str(s)}:
                    bad.append(
                        f"{p!r}: table says {str(s)!r}, selected tracks carry"
                        f" {sorted(per_file[i])}"
                    )
            if bad:
                raise ValueError(
                    "the table's 'sample' column disagrees with the files' track"
                    f" {sample_attr!r} attributes: " + "; ".join(bad)
                )
        return fw
