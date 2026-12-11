from __future__ import annotations

import enum
import itertools
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar, cast

import numpy as np
from einops import repeat
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._flat import _Flat
from .._ragged import FlatIntervals, RaggedIntervals, RaggedTracks
from .._utils import lengths_to_offsets, track_major_to_query_major
from ._genotypes import _as_starts_stops
from ._indexing import DatasetIndexer
from ._insertion_fill import InsertionFill, Repeat5p
from ._intervals import intervals_to_tracks
from ._protocol import Reconstructor
from ._splice import SplicePlan
from ._track_codec import (
    EncodedIntervals,
    TrackIntervals,
    gather_rows,
    is_encoded,
    open_encoded,
)

if TYPE_CHECKING:
    from ._haps import Haps

# Strategy enum (mirrors _insertion_fill.py; duplicated to avoid Python-level
# imports inside @njit functions)
_REPEAT_5P = 0
_REPEAT_5P_NORM = 1
_CONSTANT = 2
_FLANK_SAMPLE = 3
_INTERPOLATE = 4


from ..genvarloader import (  # noqa: E402
    shift_and_realign_tracks_sparse as _shift_and_realign_tracks_sparse_rust,
)


def _shift_and_realign_tracks_sparse_rust_wrapper(
    out: NDArray[np.floating],
    out_offsets: NDArray[np.integer],
    regions: NDArray[np.integer],
    shifts: NDArray[np.integer],
    geno_offset_idx: NDArray[np.integer],
    geno_v_idxs: NDArray[np.integer],
    geno_offsets: NDArray[np.integer],
    v_starts: NDArray[np.integer],
    ilens: NDArray[np.integer],
    tracks: NDArray[np.floating],
    track_offsets: NDArray[np.integer],
    params: NDArray[np.float64],
    keep: NDArray[np.bool_] | None = None,
    keep_offsets: NDArray[np.integer] | None = None,
    strategy_id: int = 0,
    base_seed: np.uint64 = np.uint64(0),
    parallel: bool = False,
) -> None:
    """Rust wrapper: normalizes geno_offsets to (2, n) form then dispatches."""
    geno_offsets_2d = _as_starts_stops(geno_offsets)
    _shift_and_realign_tracks_sparse_rust(
        out=out,
        out_offsets=np.asarray(out_offsets, dtype=np.int64),
        regions=np.asarray(regions, dtype=np.int32),
        shifts=np.asarray(shifts, dtype=np.int32),
        geno_offset_idx=np.asarray(geno_offset_idx, dtype=np.int64),
        geno_v_idxs=np.asarray(geno_v_idxs, dtype=np.int32),
        geno_offsets=geno_offsets_2d,
        v_starts=np.asarray(v_starts, dtype=np.int32),
        ilens=np.asarray(ilens, dtype=np.int32),
        tracks=np.asarray(tracks, dtype=np.float32),
        track_offsets=np.asarray(track_offsets, dtype=np.int64),
        params=np.asarray(params, dtype=np.float64),
        keep=keep,
        keep_offsets=np.asarray(keep_offsets, dtype=np.int64)
        if keep_offsets is not None
        else None,
        strategy_id=int(strategy_id),
        base_seed=int(base_seed),
        parallel=parallel,
    )


# -----------------------------------------------------------------------------
# Ragged helper: stack (batch, None) Rageds along a new track axis -> (batch, n_tracks, None)
# -----------------------------------------------------------------------------


def _ragged_stack_tracks(tracks: "list[Ragged]") -> "Ragged":
    """Stack *n_tracks* ``(batch, None)`` Rageds into a single ``(batch, n_tracks, None)`` Ragged.

    Each input has canonical 1-D offsets after ``.to_packed()``.  We interleave the segments
    so that for region ``r`` the output has n_tracks consecutive ragged rows (one per track).

    Implementation is fully vectorized — no Python loop over batch elements and no
    per-element ``np.concatenate``.  The only loop is a bounded ``n_tracks`` pass to
    scatter each track's segments into the pre-allocated output buffer.

    Algorithm:

    1. Stack the per-track 1-D offsets into an ``(n_tracks, n_batch+1)`` matrix and derive
       a ``(n_tracks, n_batch)`` lengths matrix.
    2. Transpose to ``(n_batch, n_tracks)`` and flatten → interleaved lengths in C-order,
       which is the target segment order: [batch0_track0, batch0_track1, …, batchN_track(T-1)].
    3. Convert to offsets (cumsum) → ``out_offsets`` of length ``n_batch*n_tracks + 1``.
    4. Allocate ``out_data`` of size ``total_elements`` in one shot.
    5. For each track ``t`` (bounded loop over *n_tracks*, never over *n_batch*):
       - Compute the destination start positions for all ``n_batch`` segments of that
         track using the pre-computed ``out_offsets`` (index ``t, t+n_tracks, t+2*n_tracks, …``).
       - Compute the source lengths for those segments from the stacked lengths matrix.
       - Walk the batch dimension with a vectorised numpy repeat/arange gather, writing
         all of track ``t``'s elements into ``out_data`` in a single pass via a boolean
         mask or explicit index array — both O(total_data), no per-element call.
    """
    from seqpro.rag._core import Ragged as _CoreRagged, RaggedLayout

    if not tracks:
        raise ValueError("_ragged_stack_tracks: empty track list")

    n_tracks = len(tracks)
    n_batch = int(tracks[0].offsets.shape[0]) - 1

    if n_tracks == 1:
        # Single track: just promote (batch, None) -> (batch, 1, None) by
        # re-labelling the shape — no data copy needed.
        t = tracks[0]
        new_layout = RaggedLayout(
            data=t._rl.data,
            offsets=list(t._layout.offsets),
            shape=(n_batch, 1, None),
            str_offsets=t._rl.str_offsets,
        )
        return _CoreRagged(new_layout)

    # ------------------------------------------------------------------
    # 1. Vectorized lengths: (n_tracks, n_batch)
    # ------------------------------------------------------------------
    # Stack all per-track offsets into one matrix (n_tracks, n_batch+1).
    # np.diff over axis=1 gives lengths (n_tracks, n_batch).
    all_offsets = np.stack([t.offsets for t in tracks], axis=0)  # (n_tracks, n_batch+1)
    lengths_tk = np.diff(all_offsets, axis=1)  # (n_tracks, n_batch)

    # ------------------------------------------------------------------
    # 2. Interleaved lengths (n_batch, n_tracks) → flat, then offsets
    # ------------------------------------------------------------------
    # Transposing to (n_batch, n_tracks) and flattening gives the
    # segment order [batch0_track0, batch0_track1, …, batchN_track(T-1)],
    # which gives the interleaved segment order: [batch0_track0, batch0_track1, …].
    out_lengths = lengths_tk.T.ravel()  # (n_batch * n_tracks,)
    out_offsets = lengths_to_offsets(out_lengths)  # (n_batch*n_tracks + 1,)
    total = int(out_offsets[-1])

    # ------------------------------------------------------------------
    # 3. Allocate output buffer once
    # ------------------------------------------------------------------
    out_data = np.empty(total, dtype=tracks[0].data.dtype)

    # ------------------------------------------------------------------
    # 4. Scatter each track's data — loop is O(n_tracks), NOT O(n_batch)
    # ------------------------------------------------------------------
    # For track t, its segments land at flat indices t, t+n_tracks, …
    # out_offsets[t::n_tracks] are the destination starts for all n_batch
    # segments of track t.  We build a flat index array by repeating each
    # destination start length[r] times, giving us one output slot per
    # source element — fully vectorized via np.repeat + np.arange.
    for t_idx, t in enumerate(tracks):
        dst_starts = out_offsets[t_idx::n_tracks][
            :n_batch
        ]  # (n_batch,) destination starts
        seg_lens = lengths_tk[t_idx]  # (n_batch,) lengths

        # Build flat output indices for every element of track t_idx:
        # for segment r starting at dst_starts[r] with length seg_lens[r],
        # the output positions are dst_starts[r], dst_starts[r]+1, …
        # np.repeat(dst_starts, seg_lens) gives the base, and
        # np.arange over the cumulative offsets gives the per-element delta.
        seg_offsets_src = all_offsets[t_idx, :n_batch]  # source starts in t.data
        src_data_total = int(seg_lens.sum())
        if src_data_total == 0:
            continue

        # Intra-segment offset (0,1,2,…,len-1 repeated per segment)
        intra = np.arange(src_data_total, dtype=np.int64)
        intra -= np.repeat(np.concatenate(([0], seg_lens[:-1].cumsum())), seg_lens)

        dst_idx = np.repeat(dst_starts, seg_lens) + intra
        src_idx = np.repeat(seg_offsets_src, seg_lens) + intra

        out_data[dst_idx] = t.data[src_idx]

    return _CoreRagged.from_offsets(out_data, (n_batch, n_tracks, None), out_offsets)


# -----------------------------------------------------------------------------
# Tracks reconstructor.
# -----------------------------------------------------------------------------


class TrackType(enum.Enum):
    SAMPLE = enum.auto()
    """Per-sample track, ``intervals/<name>/``: row ``r * S + s``."""
    ANNOT = enum.auto()
    """Sample-independent track, ``annot_intervals/<name>/``: row ``r``."""
    HAP = enum.auto()
    """Per-haplotype track, ``hap_intervals/<name>/``: row ``(r * S + s) * P + p``."""


def _reject_hap_tracks(active_tracks: Mapping[str, TrackType]) -> None:
    """Refuse to read an active HAP track as if it were a per-sample or annotation track.

    Called on every track read path except :class:`HapsTracks`' realigned one.
    """
    if hap := [n for n, t in active_tracks.items() if t is TrackType.HAP]:
        raise NotImplementedError(
            f"Per-haplotype tracks {hap} can only be read realigned onto haplotypes:"
            " use with_seqs('haplotypes') with with_settings(realign_tracks=True) and"
            " with_tracks(kind='tracks'), or drop them with with_tracks(...)."
        )


_T = TypeVar("_T", RaggedTracks, RaggedIntervals)
_NewT = TypeVar("_NewT", RaggedTracks, RaggedIntervals)


@dataclass(slots=True)
class Tracks(Reconstructor[_T]):
    intervals: dict[str, TrackIntervals]
    """The intervals in the dataset. This is memory mapped."""
    active_tracks: dict[str, TrackType]
    available_tracks: dict[str, TrackType]
    kind: type[_T]
    n_regions: int
    n_samples: int
    insertion_fill: dict[str, InsertionFill] = field(default_factory=dict)
    """Per-track insertion fill strategy. Defaults to Repeat5p for every active track."""
    hap_ploidy: dict[str, int] = field(default_factory=dict)
    """Ploidy of each per-haplotype (:attr:`TrackType.HAP`) track."""

    def with_tracks(self, tracks: str | Iterable[str] | None) -> Tracks:
        if tracks is None:
            return replace(self, active_tracks={}, insertion_fill={})

        if isinstance(tracks, str):
            _tracks = [tracks]
        else:
            _tracks = tracks

        if missing := list(set(_tracks) - set(self.intervals)):
            raise ValueError(f"Missing tracks: {missing}")

        tracks = {t: self.available_tracks[t] for t in _tracks}
        fills = {t: self.insertion_fill.get(t, Repeat5p()) for t in _tracks}
        return replace(self, active_tracks=tracks, insertion_fill=fills)

    def with_insertion_fill(
        self,
        fill: InsertionFill | Mapping[str, InsertionFill],
    ) -> Tracks:
        """Configure the insertion-fill strategy for each active track.

        Args:
            fill: Either a single :class:`InsertionFill` strategy applied to every
                active track, or a mapping from track name to strategy. Track names
                not present in the mapping fall back to :class:`Repeat5p`.
        """
        if isinstance(fill, InsertionFill):
            fills = {name: fill for name in self.active_tracks}
        else:
            fills = {name: fill.get(name, Repeat5p()) for name in self.active_tracks}
        return replace(self, insertion_fill=fills)

    @classmethod
    def from_path(
        cls,
        path: Path,
        n_regions: int,
        n_samples: int,
        kind: type[_T] = RaggedTracks,
    ) -> Tracks[_T]:
        strack_dir = path / "intervals"
        atrack_dir = path / "annot_intervals"
        htrack_dir = path / "hap_intervals"

        def _is_track_dir(p: Path) -> bool:
            return (
                p.is_dir()
                and ".tmp." not in p.name
                and ".old." not in p.name
                and not p.name.endswith(".lock")
            )

        def _scan(d: Path) -> list[str]:
            names: list[str] = []
            if d.exists():
                for p in d.iterdir():
                    if not _is_track_dir(p):
                        continue
                    if len(list(p.iterdir())) == 0:
                        p.rmdir()
                    else:
                        names.append(p.name)
            return sorted(names)

        available_tracks = _scan(strack_dir)
        available_annots = _scan(atrack_dir)
        available_haps = _scan(htrack_dir)

        kinds = (
            ("sample", available_tracks),
            ("annotation", available_annots),
            ("per-haplotype", available_haps),
        )
        name_clash = {
            n: [k for k, names in kinds if n in names]
            for n in {*available_tracks, *available_annots, *available_haps}
        }
        if name_clash := {n: ks for n, ks in name_clash.items() if len(ks) > 1}:
            raise ValueError(
                "Found tracks of different kinds with the same name: "
                + ", ".join(
                    f"{n!r} ({' and '.join(ks)})" for n, ks in name_clash.items()
                )
            )

        intervals: dict[str, TrackIntervals] = {}

        for track in available_tracks:
            intervals[track] = cls._open_intervals(
                strack_dir / track, n_regions, n_samples
            )

        for track in available_annots:
            intervals[track] = cls._open_intervals(atrack_dir / track, n_regions, 0)

        hap_ploidy: dict[str, int] = {}
        for track in available_haps:
            meta = json.loads((htrack_dir / track / "meta.json").read_text())
            hap_ploidy[track] = int(meta["ploidy"])
            intervals[track] = cls._open_intervals(
                htrack_dir / track, n_regions, n_samples * hap_ploidy[track]
            )

        all_tracks = (
            dict(zip(available_tracks, itertools.repeat(TrackType.SAMPLE)))
            | dict(zip(available_annots, itertools.repeat(TrackType.ANNOT)))
            | dict(zip(available_haps, itertools.repeat(TrackType.HAP)))
        )

        insertion_fill = {name: Repeat5p() for name in all_tracks}
        return cls(
            intervals,
            all_tracks,
            all_tracks,
            kind,
            n_regions,
            n_samples,
            insertion_fill,
            hap_ploidy,
        )

    @staticmethod
    def _open_intervals(
        path: Path, n_regions: int, n_samples: int
    ) -> RaggedIntervals | EncodedIntervals:
        if n_samples == 0:
            shape = (n_regions, None)
        else:
            shape = (n_regions, n_samples, None)
        if is_encoded(path):
            return open_encoded(path, shape)
        starts_data = np.memmap(path / "starts.npy", dtype=np.int32, mode="r")
        ends_data = np.memmap(path / "ends.npy", dtype=np.int32, mode="r")
        values_data = np.memmap(path / "values.npy", dtype=np.float32, mode="r")
        offsets = np.memmap(path / "offsets.npy", dtype=np.int64, mode="r")
        starts = Ragged.from_offsets(starts_data, shape, offsets)
        ends = Ragged.from_offsets(ends_data, shape, offsets)
        values = Ragged.from_offsets(values_data, shape, offsets)
        return RaggedIntervals(starts, ends, values)

    def to_kind(self, kind: type[_NewT]) -> Tracks[_NewT]:
        t = replace(self, kind=kind)
        return cast(Tracks[_NewT], t)

    def __call__(
        self,
        idx: NDArray[np.integer],
        r_idx: NDArray[np.integer],
        regions: NDArray[np.int32],
        output_length: Literal["ragged", "variable"] | int,
        jitter: int,
        rng: np.random.Generator,
        deterministic: bool,
        splice_plan: SplicePlan | None = None,
        flat: bool = False,
        to_rc: "NDArray[np.bool_] | None" = None,
    ) -> _T:
        if splice_plan is not None and not issubclass(self.kind, RaggedTracks):
            raise NotImplementedError(
                "Splicing of RaggedIntervals tracks is not supported."
            )
        if issubclass(self.kind, RaggedTracks):
            out = self._call_float32(
                idx, r_idx, regions, output_length, splice_plan=splice_plan, to_rc=to_rc
            )
        else:
            out = self._call_intervals(idx, flat=flat)
        return cast(_T, out)

    def _call_float32(
        self,
        idx: NDArray[np.integer],
        r_idx: NDArray[np.integer],
        regions: NDArray[np.int32],
        output_length: Literal["ragged", "variable"] | int,
        splice_plan: SplicePlan | None = None,
        to_rc: "NDArray[np.bool_] | None" = None,
    ) -> RaggedTracks:
        _reject_hap_tracks(self.active_tracks)
        batch_size = len(idx)

        if isinstance(output_length, int):
            out_lengths = track_lengths = np.full(batch_size, output_length)
        else:
            lengths = regions[:, 2] - regions[:, 1]
            out_lengths = track_lengths = lengths

        if splice_plan is None:
            # (b [p])
            out_ofsts_per_t = lengths_to_offsets(out_lengths)
            track_ofsts_per_t = lengths_to_offsets(track_lengths)
            # caller accounts for ploidy
            n_per_track: int = out_ofsts_per_t[-1]
            # ragged (b t [p] l)
            out = np.empty(len(self.active_tracks) * n_per_track, np.float32)
            out_lens = repeat(out_lengths, "b -> b t", t=len(self.active_tracks))
            out_offsets = lengths_to_offsets(out_lens)

            for track_ofst, (name, tracktype) in enumerate(self.active_tracks.items()):
                # (b t l) ragged
                _out = out[track_ofst * n_per_track : (track_ofst + 1) * n_per_track]

                intervals, o_idx = gather_rows(
                    self.intervals[name],
                    idx if tracktype is TrackType.SAMPLE else r_idx,
                )

                intervals_to_tracks(
                    offset_idxs=o_idx,
                    starts=regions[:, 1],
                    itv_starts=intervals.starts.data,
                    itv_ends=intervals.ends.data,
                    itv_values=intervals.values.data,
                    itv_offsets=intervals.starts.offsets,
                    out=_out,
                    out_offsets=track_ofsts_per_t,
                )

            # Filled track-major above; offsets/shape are (b t l).
            out = track_major_to_query_major(
                out, out_ofsts_per_t, len(self.active_tracks)
            )
            out_shape = (len(idx), len(self.active_tracks), None)
            result = _Flat.from_offsets(out, out_shape, out_offsets)

            # Apply reversal in Python (intervals_to_tracks has no to_rc; no indel
            # realignment is needed here).  Each query's n_tracks rows share the
            # same to_rc value, so repeat across tracks.
            if to_rc is not None:
                n_tracks = len(self.active_tracks)
                to_rc_expanded = np.ascontiguousarray(
                    np.repeat(to_rc, n_tracks), np.bool_
                )
                result = result.reverse_masked(to_rc_expanded, comp=None)

            return cast(RaggedTracks, result)

        # ---- splice plan path ----
        assert not isinstance(output_length, int), (
            "splice plan path requires variable/ragged output"
        )
        # The plan was built with inner_fixed = (n_tracks,) so plan.permutation has
        # length B*T indexed in (query, track) C-order: k = query * T + track.
        # Each k_new in the permuted order targets one (query, track) pair; we
        # need to write its bytes into out_buf at plan.permuted_out_offsets[k_new].
        n_tracks = len(self.active_tracks)
        total = int(splice_plan.permuted_out_offsets[-1])
        out_buf = np.empty(total, np.float32)

        k_old = splice_plan.permutation  # length B*T
        track_of_k = k_old % n_tracks
        query_of_k = k_old // n_tracks

        for track_ofst, (name, tracktype) in enumerate(self.active_tracks.items()):
            mask = track_of_k == track_ofst
            if not mask.any():
                continue
            # k_new indices that target this track, in permuted order.
            k_new_idx = np.flatnonzero(mask)
            queries = query_of_k[k_new_idx]  # length M
            o_idx_full = idx if tracktype is TrackType.SAMPLE else r_idx
            intervals, sub_rows = gather_rows(self.intervals[name], o_idx_full[queries])
            sub_lengths = regions[queries, 2] - regions[queries, 1]
            sub_offsets = lengths_to_offsets(sub_lengths)
            scratch = np.empty(int(sub_offsets[-1]), np.float32)
            intervals_to_tracks(
                offset_idxs=sub_rows,
                starts=regions[queries, 1],
                itv_starts=intervals.starts.data,
                itv_ends=intervals.ends.data,
                itv_values=intervals.values.data,
                itv_offsets=intervals.starts.offsets,
                out=scratch,
                out_offsets=sub_offsets,
            )
            # Scatter scratch[m] into out_buf at the global permuted position.
            perm_out = splice_plan.permuted_out_offsets
            for m, k_new in enumerate(k_new_idx):
                s_dest = int(perm_out[k_new])
                e_dest = int(perm_out[k_new + 1])
                s_src = int(sub_offsets[m])
                e_src = int(sub_offsets[m + 1])
                out_buf[s_dest:e_dest] = scratch[s_src:e_src]

        # Per-element flat (caller rewraps with group_offsets via _regroup).
        out_shape = (splice_plan.permuted_lengths.shape[0], None)
        result_spliced = _Flat.from_offsets(
            out_buf, out_shape, splice_plan.permuted_out_offsets
        )

        # Apply per-element reversal in Python (no fused kernel with to_rc for
        # standalone tracks).  to_rc is already the permuted per-element mask
        # from _getitem_spliced.
        if to_rc is not None:
            result_spliced = result_spliced.reverse_masked(
                np.ascontiguousarray(to_rc, np.bool_), comp=None
            )

        return cast(RaggedTracks, result_spliced)

    def _call_intervals(
        self, idx: NDArray[np.integer], flat: bool = False
    ) -> RaggedIntervals | FlatIntervals:
        _reject_hap_tracks(self.active_tracks)
        r_idx, s_idx = np.unravel_index(idx, (self.n_regions, self.n_samples))

        if flat:
            return build_flat_intervals(
                self.active_tracks, self.intervals, r_idx, s_idx, self.n_samples
            )

        # out = (batch tracks ~itvs)
        # Collect per-track (batch, None) Rageds, then interleave into (batch, n_tracks, None).
        per_track_starts: list[Ragged] = []
        per_track_ends: list[Ragged] = []
        per_track_values: list[Ragged] = []

        for name, tracktype in self.active_tracks.items():
            # (regions [samples] ~itvs)
            intervals = self.intervals[name]
            if isinstance(intervals, EncodedIntervals):
                rows = (
                    r_idx * self.n_samples + s_idx
                    if tracktype is TrackType.SAMPLE
                    else r_idx
                )
                # decoded rows are already packed (batch ~itvs)
                itvs, _ = gather_rows(intervals, rows)
            elif tracktype is TrackType.SAMPLE:
                # (batch ~itvs)
                itvs = intervals[r_idx, s_idx].to_packed()
            else:
                # (batch ~itvs)
                itvs = intervals[r_idx].to_packed()
            per_track_starts.append(itvs.starts)
            per_track_ends.append(itvs.ends)
            per_track_values.append(itvs.values)

        # (batch tracks ~itvs) by interleaving n_tracks (batch, None) Rageds
        starts = _ragged_stack_tracks(per_track_starts)
        ends = _ragged_stack_tracks(per_track_ends)
        values = _ragged_stack_tracks(per_track_values)
        return RaggedIntervals(starts, ends, values)

    def write_transformed_track(
        self,
        new_track: str,
        existing_track: str,
        transform: Callable[
            [NDArray[np.intp], NDArray[np.intp], Ragged[np.float32]],
            Ragged[np.float32],
        ],
        path: Path,
        regions: NDArray[np.int32],
        max_jitter: int,
        idxer: DatasetIndexer,
        haps: Haps | None = None,
        max_mem: int = 2**30,
        overwrite: bool = False,
    ) -> Tracks:
        # The pre-Awkward-Ragged implementation lived here as a chunked
        # decompress -> user transform -> recompress loop; it did not survive
        # the migration of Ragged to its Awkward-backed form. See
        # `docs/superpowers/roadmap.md` for what would be needed to revive it,
        # and `git show 1f1b718:python/genvarloader/_dataset/_reconstruct.py`
        # for the previous implementation.
        raise NotImplementedError(
            "write_transformed_track is not implemented for the current "
            "Awkward-backed Ragged. See docs/superpowers/roadmap.md "
            '("Transformed track writing") for the revival plan.'
        )


def build_flat_intervals(
    active_tracks: dict[str, TrackType],
    intervals: "dict[str, TrackIntervals]",
    r_idx: NDArray[np.integer],
    s_idx: NDArray[np.integer],
    n_samples: int,
) -> FlatIntervals:
    """Pure-numpy gather of per-(region, sample, track) intervals into a :class:`FlatIntervals` of shape ``(batch, n_tracks, ~itvs)`` in C-order.

    (batch outer, track inner) — matching the interleaved segment order of
    :meth:`Tracks._call_intervals`.
    """
    B = len(r_idx)
    T = len(active_tracks)

    # Pass 1: gather each track's B groups in batch order (t, b layout).
    tb_starts: list[NDArray] = []
    tb_ends: list[NDArray] = []
    tb_values: list[NDArray] = []
    lengths_tb = np.empty((T, B), np.int64)
    for t, (name, tracktype) in enumerate(active_tracks.items()):
        if tracktype is TrackType.SAMPLE:
            g = r_idx * n_samples + s_idx
        else:
            g = r_idx
        itv, g = gather_rows(intervals[name], g)
        off = np.asarray(itv.starts.offsets)
        lo = off[g]
        lens = (off[g + 1] - lo).astype(np.int64)
        lengths_tb[t] = lens
        pt_off = lengths_to_offsets(lens)
        total = int(pt_off[-1])
        src = np.repeat(lo - pt_off[:-1], lens) + np.arange(total, dtype=np.int64)
        tb_starts.append(np.asarray(itv.starts.data)[src])
        tb_ends.append(np.asarray(itv.ends.data)[src])
        tb_values.append(np.asarray(itv.values.data)[src])

    data_starts = np.concatenate(tb_starts) if tb_starts else np.empty(0, np.int32)
    data_ends = np.concatenate(tb_ends) if tb_ends else np.empty(0, np.int32)
    data_values = np.concatenate(tb_values) if tb_values else np.empty(0, np.float32)
    offsets_tb = lengths_to_offsets(lengths_tb.ravel())  # (T*B + 1)

    # Pass 2: reorder groups (t, b) -> (b, t). For output group (b, t) the
    # source group in (t, b) layout is t*B + b.
    perm = (np.arange(T)[None, :] * B + np.arange(B)[:, None]).ravel()  # (B*T,)
    final_lengths = lengths_tb.ravel()[perm]
    final_offsets = lengths_to_offsets(final_lengths)
    total = int(final_offsets[-1])
    src = np.repeat(offsets_tb[perm] - final_offsets[:-1], final_lengths) + np.arange(
        total, dtype=np.int64
    )

    shape = (B, T, None)
    return FlatIntervals(
        starts=_Flat.from_offsets(data_starts[src], shape, final_offsets),
        ends=_Flat.from_offsets(data_ends[src], shape, final_offsets),
        values=_Flat.from_offsets(data_values[src], shape, final_offsets),
    )


def _xorshift64(x: int) -> int:
    """Single round of xorshift64 (pure Python). Safe and deterministic."""
    x = int(x) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 7) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    return x & 0xFFFFFFFFFFFFFFFF


def _hash4(a: int, b: int, c: int, d: int) -> int:
    """Hash four uint64 values into one (pure Python fallback)."""
    h = int(a) & 0xFFFFFFFFFFFFFFFF
    h = _xorshift64(h ^ (int(b) & 0xFFFFFFFFFFFFFFFF))
    h = _xorshift64(h ^ (int(c) & 0xFFFFFFFFFFFFFFFF))
    h = _xorshift64(h ^ (int(d) & 0xFFFFFFFFFFFFFFFF))
    return h


def _apply_insertion_fill(
    out,
    out_idx: int,
    writable_length: int,
    v_len: int,
    track,
    v_rel_pos: int,
    strategy_id: int,
    params,
    base_seed: int = 0,
    query: int = 0,
    hap: int = 0,
):
    """Write writable_length values at out[out_idx:] according to insertion-fill strategy.

    Pure Python fallback (no numba). Used by shift_and_realign_track_sparse.
    """
    import numpy as np

    track_len = len(track)

    if strategy_id == _REPEAT_5P:
        out[out_idx : out_idx + writable_length] = track[v_rel_pos]

    elif strategy_id == _REPEAT_5P_NORM:
        out[out_idx : out_idx + writable_length] = track[v_rel_pos] / v_len

    elif strategy_id == _CONSTANT:
        out[out_idx : out_idx + writable_length] = params[0]

    elif strategy_id == _FLANK_SAMPLE:
        width = int(params[0])
        pool_lo = max(0, v_rel_pos - width)
        pool_hi = min(track_len - 1, v_rel_pos + width)
        pool_size = pool_hi - pool_lo + 1
        for i in range(writable_length):
            seed = _hash4(base_seed, query, hap, out_idx + i)
            offset = seed % pool_size
            out[out_idx + i] = track[pool_lo + offset]

    elif strategy_id == _INTERPOLATE:
        order = int(params[0])
        k = (order + 1 + 1) // 2
        n_anchors = 2 * k
        xs = np.empty(n_anchors, dtype=np.float64)
        ys = np.empty(n_anchors, dtype=np.float64)
        for j in range(k):
            ref_idx = max(v_rel_pos - j, 0)
            xs[j] = -float(j)
            ys[j] = track[ref_idx]
        for j in range(k):
            ref_idx = min(v_rel_pos + 1 + j, track_len - 1)
            xs[k + j] = float(v_len) + float(j)
            ys[k + j] = track[ref_idx]
        for i in range(writable_length):
            x = float(i)
            acc = 0.0
            for a in range(n_anchors):
                term = float(ys[a])
                for b in range(n_anchors):
                    if b == a:
                        continue
                    term *= (x - xs[b]) / (xs[a] - xs[b])
                acc += term
            out[out_idx + i] = acc


def shift_and_realign_track_sparse(
    offset_idx: int,
    geno_v_idxs,
    geno_offsets,
    v_starts,
    ilens,
    shift: int,
    track,
    query_start: int,
    out,
    params,
    keep=None,
    strategy_id: int = 0,
    base_seed: int = 0,
    query: int = 0,
    hap: int = 0,
):
    """Shift and realign a single track to correspond to a haplotype.

    Pure Python fallback (no numba). Used directly by parity/unit tests.
    Use :func:`_shift_and_realign_tracks_sparse_rust_wrapper` for batched Rust path.
    """
    if geno_offsets.ndim == 1:
        o_s, o_e = int(geno_offsets[offset_idx]), int(geno_offsets[offset_idx + 1])
    else:
        o_s, o_e = int(geno_offsets[0, offset_idx]), int(geno_offsets[1, offset_idx])
    _variant_idxs = geno_v_idxs[o_s:o_e]
    length = len(out)
    n_variants = len(_variant_idxs)

    if n_variants == 0:
        out[:] = track[:length]
        return

    track_idx = 0
    out_idx = 0
    shifted = 0

    for v in range(n_variants):
        if keep is not None and not keep[v]:
            continue

        variant = int(_variant_idxs[v])
        v_rel_pos = int(v_starts[variant]) - query_start
        v_diff = int(ilens[variant])
        v_rel_end = v_rel_pos - min(0, v_diff) + 1

        if v_diff < 0 and v_rel_pos < 0 and v_rel_end >= 0:
            track_idx = v_rel_end
            continue

        if v_rel_pos < track_idx:
            continue

        v_len = max(0, v_diff) + 1

        if shifted < shift:
            ref_shift_dist = v_rel_pos - track_idx
            if shifted + ref_shift_dist + v_len < shift:
                continue
            elif shifted + ref_shift_dist >= shift:
                track_idx += shift - shifted
                shifted = shift
            else:
                allele_start_idx = shift - shifted - ref_shift_dist
                shifted = shift
                if allele_start_idx == v_len:
                    track_idx = v_rel_end
                    continue
                track_idx = v_rel_pos
                v_len -= allele_start_idx

        if v_diff == 0:
            continue

        track_len = v_rel_pos - track_idx
        if out_idx + track_len >= length:
            break
        out[out_idx : out_idx + track_len] = track[track_idx : track_idx + track_len]
        out_idx += track_len

        writable_length = min(v_len, length - out_idx)
        if v_diff > 0 and strategy_id != _REPEAT_5P:
            _apply_insertion_fill(
                out=out,
                out_idx=out_idx,
                writable_length=writable_length,
                v_len=v_len,
                track=track,
                v_rel_pos=v_rel_pos,
                strategy_id=strategy_id,
                params=params,
                base_seed=base_seed,
                query=query,
                hap=hap,
            )
        else:
            for i in range(writable_length):
                out[out_idx + i] = track[v_rel_pos]
        out_idx += writable_length
        track_idx = v_rel_end

        if out_idx >= length:
            break

    if shifted < shift:
        track_idx += shift - shifted
        track_idx = min(track_idx, len(track))
        shifted = shift

    unfilled_length = length - out_idx
    if unfilled_length > 0:
        writable_ref = max(0, min(unfilled_length, len(track) - track_idx))
        out_end_idx = out_idx + writable_ref
        ref_end_idx = track_idx + writable_ref
        out[out_idx:out_end_idx] = track[track_idx:ref_end_idx]

        if out_end_idx < length:
            out[out_end_idx:] = 0
