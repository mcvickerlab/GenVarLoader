"""Streaming read backend for interval-valued tracks (issue #279).

One backend serves every :class:`~genvarloader._types.IntervalTrack` -- both
:class:`~genvarloader.BigWigs` and :class:`~genvarloader.Table` -- because the
Protocol is the only surface this module touches. Nothing here branches on the
concrete class.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Union

import numpy as np
import polars as pl
import seqpro as sp
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._ragged import RaggedIntervals
from .._utils import lengths_to_offsets, normalize_contig_name

if TYPE_CHECKING:
    from .._types import IntervalTrack

AnnotSource = Union[str, Path, pl.DataFrame, pl.LazyFrame]
"""An annotation-track source, as accepted by ``gvl.write(annot_tracks=...)``: a
bigWig path (``.bw``/``.bigWig``), a BED-like path, or a BED-like frame with
``chrom, chromStart, chromEnd, score`` columns."""

_ANNOT_SAMPLE = "__annot__"
"""Sole pseudo-sample of an annotation track; mirrors the written path's
``_annot_intervals`` / ``annot_overlap``, which also model an annotation as a
one-sample interval source whose sample axis is then dropped."""


def _annot_as_interval_track(name: str, source: AnnotSource) -> "IntervalTrack | None":
    """Open an annotation source as a one-sample :class:`IntervalTrack`.

    Mirrors ``_write._annot_intervals``: a bigWig path becomes a single-sample
    :class:`~genvarloader.BigWigs`; anything else a single-sample
    :class:`~genvarloader.Table` over the BED-like frame. Reusing the interval
    readers (rather than a bespoke annotation reader) is what makes the output
    the same bytes the written path stores.

    Args:
        name: Track name.
        source: The annotation source.

    Returns:
        The one-sample track, or ``None`` for an annotation with no intervals
        (the written path stores empty rows for it).
    """
    from .._bigwig import BigWigs
    from .._table import Table

    if isinstance(source, (str, Path)) and Path(source).suffix.lower() in (
        ".bw",
        ".bigwig",
    ):
        return BigWigs(name, {_ANNOT_SAMPLE: str(source)})

    if isinstance(source, pl.LazyFrame):
        annot = source.collect()
    elif isinstance(source, pl.DataFrame):
        annot = source
    else:
        annot = sp.bed.read(str(source))
    if annot.height == 0:
        return None
    return Table(
        name,
        annot.select(
            pl.lit(_ANNOT_SAMPLE).alias("sample_id"),
            "chrom",
            pl.col("chromStart").alias("start"),
            pl.col("chromEnd").alias("end"),
            pl.col("score").alias("value"),
        ),
    )


def _empty_intervals(n_regions: int, n_samples: int) -> RaggedIntervals:
    """All-empty intervals of shape ``(n_regions, n_samples, None)``."""
    zero = np.zeros(n_regions * n_samples + 1, np.int64)
    shape = (n_regions, n_samples, None)
    return RaggedIntervals(
        Ragged.from_offsets(np.empty(0, np.int32), shape, zero),
        Ragged.from_offsets(np.empty(0, np.int32), shape, zero),
        Ragged.from_offsets(np.empty(0, np.float32), shape, zero),
    )


def _broadcast_samples(itvs: RaggedIntervals, n_samples: int) -> RaggedIntervals:
    """Repeat a sample-less ``(n_regions, 1, None)`` read across ``n_samples``.

    The per-region ``offset_idxs`` of an annotation track: window row
    ``(r, s)`` reads the annotation slice of region ``r`` whatever ``s`` is, so
    the gather index is ``repeat(arange(n_regions), n_samples)``.

    Args:
        itvs: One annotation read, shape ``(n_regions, 1, None)``.
        n_samples: Window sample count.

    Returns:
        Intervals of shape ``(n_regions, n_samples, None)``.
    """
    n_r = itvs.shape[0]
    offsets = np.asarray(itvs.starts.offsets, np.int64)
    lens = np.diff(offsets)
    row_src = np.repeat(np.arange(n_r, dtype=np.intp), n_samples)
    new_lens = lens[row_src]
    new_off = lengths_to_offsets(new_lens, np.int64)
    total = int(new_off[-1])
    if total:
        src = np.repeat(offsets[row_src] - new_off[:-1], new_lens) + np.arange(
            total, dtype=np.int64
        )
    else:
        src = np.empty(0, np.int64)
    shape = (n_r, n_samples, None)

    def _take(r: "Ragged") -> "Ragged":
        return Ragged.from_offsets(np.asarray(r.data)[src], shape, new_off)  # type: ignore[bad-argument-type]

    return RaggedIntervals(_take(itvs.starts), _take(itvs.ends), _take(itvs.values))


class _TrackBackend:
    """Window-granular interval reads over the ``IntervalTrack`` Protocol.

    The window (regions x sample-chunk) is the READ granularity, mirroring the
    variant backends' ``read_window``/``generate_batch`` split. Every call is
    single-contig, which ``_plan()``'s contig-run outer loop guarantees.

    Args:
        tracks: One or more interval tracks. Stored sorted by ``name`` -- the
            written path's track axis comes from a sorted directory listing
            (``_tracks.py:283``), NOT from argument order, so sorting here is
            what makes byte-parity hold.
        regions: ``(n_regions, 4)`` sorted regions, as held by
            ``StreamingDataset._regions``. Only columns 0-2 are read.
        contigs: Contig names indexed by ``regions[:, 0]``.
        samples: Dataset sample names in public (sorted) order.
        annot_tracks: Sample-independent annotation tracks, name -> source (see
            :data:`AnnotSource`). They follow every per-sample track on the
            track axis, name-sorted among themselves -- the written default
            order (``Tracks.from_path`` lists per-sample then annotation
            tracks), NOT a global name sort.

    Raises:
        ValueError: If two tracks share a name, if a track does not cover a
            contig the BED references, or if a track is missing a dataset
            sample.
    """

    def __init__(
        self,
        tracks: Sequence["IntervalTrack"],
        regions: NDArray[np.int32],
        contigs: list[str],
        samples: list[str],
        annot_tracks: "Mapping[str, AnnotSource] | None" = None,
    ) -> None:
        _tracks = list(tracks)
        names = [t.name for t in _tracks]
        _annots = dict(annot_tracks or {})
        if len(set(names) | set(_annots)) != len(names) + len(_annots):
            all_names = [*names, *_annots]
            dupes = sorted({n for n in all_names if all_names.count(n) > 1})
            raise ValueError(
                f"Duplicate track name(s) {dupes}. Track names must be unique:"
                " the written layout stores each track under intervals/<name>/,"
                " so duplicates are indistinguishable (this holds across"
                " `tracks=` and `annot_tracks=` too)."
            )
        # Name-sorted, matching the written path's `available_tracks.sort()`.
        order = sorted(range(len(_tracks)), key=lambda i: names[i])
        self._tracks = [_tracks[i] for i in order]
        annot_names = sorted(_annots)
        #: Annotation tracks after the per-sample ones; ``None`` = no intervals.
        self._annots = [_annot_as_interval_track(n, _annots[n]) for n in annot_names]
        self.names = [names[i] for i in order] + annot_names

        self._regions = regions
        self._contigs = contigs
        self._samples = samples

        # Contig coverage, validated ONCE. The two implementations fail
        # differently at read time -- BigWigs raises, Table silently returns
        # zeros (src/tables.rs:93-95) -- so neither is an acceptable guard.
        used = {contigs[i] for i in np.unique(regions[:, 0])}
        self._validate_annot_contigs(used)
        for track in self._tracks:
            missing = sorted(
                c for c in used if normalize_contig_name(c, track.contigs) is None
            )
            if missing:
                raise ValueError(
                    f"Track {track.name!r} does not cover contig(s) {missing},"
                    " which the BED references."
                )
            absent = sorted(set(samples) - set(track.samples))
            if absent:
                raise ValueError(
                    f"Sample(s) {absent} are not present in track"
                    f" {track.name!r}. Tracks may have extra samples, but must"
                    " cover every sample in the dataset."
                )

    def _validate_annot_contigs(self, contigs: set[str]) -> None:
        """Fail fast if a bigWig annotation lacks a referenced contig.

        The written path raises for a bigWig annotation (``_write_annot_track_rust``)
        but stores empty rows for a BED-like one, so only bigWigs are checked.
        """
        from .._bigwig import BigWigs

        for annot in self._annots:
            if isinstance(annot, BigWigs):
                missing = sorted(
                    c
                    for c in contigs
                    if normalize_contig_name(c, annot.contigs) is None
                )
                if missing:
                    raise ValueError(
                        f"Annotation track {annot.name!r} does not cover"
                        f" contig(s) {missing}, which the BED references."
                    )

    def read_window(
        self,
        r_idx: NDArray[np.intp],
        s_idx: NDArray[np.intp],
        starts: NDArray[np.int32] | None = None,
        ends: NDArray[np.int32] | None = None,
    ) -> list[RaggedIntervals]:
        """Read one window's intervals for every track, single-contig.

        Args:
            r_idx: Region indices, all on one contig.
            s_idx: Public sample indices (into the dataset's sorted samples).
            starts: Query starts overriding the stored region starts. Under
                `jitter > 0` the caller MUST pass the same translated bounds
                the variant engine got, or tracks and haplotypes silently
                disagree by up to `jitter` bases. `None` uses the regions.
            ends: Query ends, same contract as `starts`.

        Returns:
            One ``RaggedIntervals`` per track in ``self.names`` order, each of
            shape ``(len(r_idx), len(s_idx), None)``.

        Raises:
            ValueError: If the window spans more than one contig.
        """
        r_idx = np.asarray(r_idx, dtype=np.intp)
        s_idx = np.asarray(s_idx, dtype=np.intp)

        if r_idx.size == 0:
            raise ValueError(
                "_TrackBackend.read_window: r_idx is empty; there is no region to"
                " determine the contig from."
            )

        contig_idxs = self._regions[r_idx, 0]
        contig_idx = int(contig_idxs[0])
        if not np.all(contig_idxs == contig_idx):
            raise ValueError(
                "_TrackBackend.read_window: window spans multiple contigs;"
                " every track query must be single-contig."
            )
        contig = self._contigs[contig_idx]
        if starts is None:
            starts = self._regions[r_idx, 1]
        if ends is None:
            ends = self._regions[r_idx, 2]
        starts = np.ascontiguousarray(starts, np.int32)
        ends = np.ascontiguousarray(ends, np.int32)

        # Query by NAME, never by index: BigWigs.samples is dict-insertion
        # order (_bigwig.py:41) while Table.samples is sorted (_table.py:58),
        # so a positional index means different samples in the two classes.
        # This is the track-side analogue of _Svar1Backend._phys_sample_idx.
        names = [self._samples[int(i)] for i in s_idx]

        out: list[RaggedIntervals] = [
            self._read_track(track, contig, starts, ends, names)
            for track in self._tracks
        ]
        n_s = len(s_idx)
        for annot in self._annots:
            if annot is None:
                out.append(_empty_intervals(len(r_idx), n_s))
            else:
                # Read once per REGION, then fan out over the window's samples.
                one = self._read_track(
                    annot, contig, starts, ends, [_ANNOT_SAMPLE], missing_ok=True
                )
                out.append(_broadcast_samples(one, n_s))
        return out

    @staticmethod
    def _read_track(
        track: "IntervalTrack",
        contig: str,
        starts: NDArray[np.int32],
        ends: NDArray[np.int32],
        names: list[str],
        missing_ok: bool = False,
    ) -> RaggedIntervals:
        """Read one track's intervals for a single-contig window.

        Args:
            track: The interval track.
            contig: The window's contig, in the dataset's naming.
            starts: Query starts.
            ends: Query ends.
            names: Sample names to query, by NAME.
            missing_ok: Return empty intervals instead of failing when the track
                lacks ``contig``. Only annotation tables need this: the written
                path stores empty rows for a contig a BED-like annotation does
                not mention.

        Returns:
            Intervals of shape ``(len(starts), len(names), None)``.
        """
        # Clamp to the track's OWN contig length. `ends` may have been
        # extended past the region end to read ahead for deletions (issue
        # #279 spec section 3.2), and that extension can run off the contig.
        # The clamp cannot lose data: a track's header DEFINES its contig
        # lengths, so a query past the contig end has nothing to return --
        # only an out-of-bounds error (BigWigs raises; Table silently
        # returns zeros). NOTE: `gvl.write` does NOT clamp its bed --
        # `_prep_bed` (`_write.py:649-679`) only sorts, adds a strand
        # column, and EXPANDS by `max_jitter` -- so do not justify this by
        # appeal to the written path; the written path simply has no
        # intervals out there either, for the same header reason. Done per
        # track, not once per window, because two tracks may disagree about
        # a contig's length and each must be queried within its own bounds.
        t_contig = normalize_contig_name(contig, track.contigs)
        if t_contig is None:
            if missing_ok:
                return _empty_intervals(len(starts), len(names))
            raise AssertionError(  # pragma: no cover - validated in __init__
                f"track {track.name!r} lost contig {contig!r} after"
                " construction-time validation"
            )
        t_ends = np.minimum(ends, np.int32(track.contigs[t_contig]))
        # A region starting at or past the contig end would otherwise
        # produce an inverted query; keep the interval empty instead.
        t_ends = np.ascontiguousarray(np.maximum(t_ends, starts), np.int32)
        counts = track.count_intervals(contig, starts, t_ends, sample=names)
        offsets = lengths_to_offsets(np.asarray(counts).ravel())
        return track._intervals_from_offsets(
            contig, starts, t_ends, offsets, sample=names
        )
