"""``StreamingDataset`` backend for ``.svar3`` stores (issue #463).

An SVAR3 store is queried per batch, so there is no per-window read to pipeline:
:class:`_Svar3Backend` wraps the same :class:`~._svar3_haps.Svar3Haps` reconstructor
that :meth:`Dataset.from_svar3 <genvarloader.Dataset.from_svar3>` uses and calls it
once per streamed batch. The ``(region, sample)`` windows of the streaming plan only
decide visit order; nothing is resident per window, so peak memory is bounded by the
batch size and independent of cohort size.

Output is byte-identical to ``Dataset.from_svar3`` (and to a ``gvl.write`` dataset)
queried with the same index arrays. The only streaming-specific behaviour is jitter,
which translates each region by one per-region offset drawn once per ``to_iter`` call,
exactly as the other streaming backends do.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import polars as pl
import seqpro as sp
from genoray._contigs import ContigNormalizer
from numpy.typing import NDArray

from .._flat import _Flat
from .._ragged import RaggedAnnotatedHaps, RaggedSeqs, RaggedTracks
from .._utils import lengths_to_offsets, track_major_to_query_major
from ..genvarloader import Svar3Store
from ._flat_variants import FlatVariantWindows, _FlatVariants
from ._insertion_fill import Repeat5p
from ._insertion_fill import lower as _lower_insertion_fills
from ._rag_variants import RaggedVariants
from ._reference import Reference
from ._svar3_haps import Svar3Haps, _unsupported, reject_af
from ._utils import bed_to_regions

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._streaming import StreamingDataset, _ItvArrays, _MixedRealign

_NO_SEQ_VAR_FIELDS_MSG = (
    'var_fields only applies to with_seqs("variants") and '
    'with_seqs("variant-windows") output; got with_seqs({kind!r}).'
)


class _Svar3Backend:
    """Streaming read backend over a live ``.svar3`` store.

    Attributes:
        contigs: The store's contigs followed by reference contigs it lacks; BED
            contigs are matched against these.
        n_samples: Number of samples.
        ploidy: The store's ploidy.
        available_var_fields: Variant fields the store can emit.
        servable_var_fields: Same as :attr:`available_var_fields`: SVAR3 reads
            serve every field on demand.
    """

    #: ``tracks=`` is served per iteration by :class:`_Svar3Mixed`, which
    #: :meth:`iter_batches` binds to the live reconstructor, so the backend itself
    #: carries no ``mixed_realign_window``.
    supports_mixed_tracks: ClassVar[bool] = False

    _default_strategy = "svar3"

    def __init__(
        self,
        svar3_path: str | Path,
        reference_path: str | Path,
        bed: pl.DataFrame | str | Path,
    ) -> None:
        """Open the store and build the reconstructor.

        Args:
            svar3_path: The ``.svar3`` store directory.
            reference_path: The reference FASTA.
            bed: The regions, as the :class:`StreamingDataset` was given them.

        Raises:
            ValueError: The store has duplicate sample names.
        """
        path = Path(svar3_path)
        self._store = Svar3Store(str(path))
        store_contigs = list(self._store.store_contigs())
        store_samples = list(self._store.samples())
        if len(set(store_samples)) != len(store_samples):
            raise ValueError(
                "The .svar3 store has duplicate sample names, so haplotypes cannot be"
                " assigned unambiguously."
            )
        # `gvl.write` sorts sample names, so `sample_idx` means "the i-th name in
        # sorted order", not the store's native order (same as the other backends).
        self._sample_names = sorted(store_samples)
        self.n_samples = len(self._sample_names)
        self.ploidy = int(self._store.ploidy())
        # Reference contigs the store lacks (e.g. a contig with no variants) stay
        # queryable: every haplotype there is the reference, as in a written dataset.
        in_store = set(store_contigs)
        extra = [
            c for c in Reference.from_path(reference_path).contigs if c not in in_store
        ]
        self.contigs: list[str] = [*store_contigs, *extra]
        self._store_contigs = store_contigs
        bed_df = bed if isinstance(bed, pl.DataFrame) else sp.bed.read(bed)
        self._regions = bed_to_regions(
            sp.bed.sort(bed_df), ContigNormalizer(self.contigs)
        )
        self._reference = Reference.from_path(reference_path, self.contigs)
        self._path = path
        # A cheap handle to read `available_var_fields` from before the per-iterate
        # `max_jitter` is known; the real reconstructor is built in `_haps`.
        probe = self._build(max_jitter=0)
        self.available_var_fields = list(probe.available_var_fields)
        self.servable_var_fields = list(probe.available_var_fields)

    def _build(self, max_jitter: int) -> Svar3Haps:
        """A haplotype reconstructor whose fetch windows cover ``max_jitter``."""
        return Svar3Haps.from_store(
            path=self._path,
            store=self._store,
            store_path=self._path,
            store_samples=list(self._store.samples()),
            contig_map={c: c for c in self._store_contigs},
            reference=self._reference,
            samples=self._sample_names,
            ploidy=self.ploidy,
            contigs=self.contigs,
            regions=np.ascontiguousarray(self._regions[:, :3], np.int32),
            windows=None,
            max_jitter=max_jitter,
        )

    def _haps(self, ds: "StreamingDataset") -> Svar3Haps:
        """The reconstructor configured for ``ds``'s output kind and settings.

        Raises:
            ValueError: ``min_af``/``max_af`` is set, or annotated output is requested.
            NotImplementedError: ``var_fields`` is set for a non-variant output kind.
        """
        reject_af(ds._min_af, ds._max_af)
        kind = ds._seq_kind
        if kind is RaggedAnnotatedHaps:
            _unsupported("with_seqs('annotated')")
        is_variants = kind is RaggedVariants
        is_windows = kind is dict
        if ds._var_fields is not None and not (is_variants or is_windows):
            raise NotImplementedError(
                _NO_SEQ_VAR_FIELDS_MSG.format(kind=ds._seq_kind.__name__)
            )
        haps = self._build(max_jitter=ds._jitter)
        if ds._var_fields is not None:
            haps = haps.prepare_var_fields(list(ds._var_fields))
        if is_windows:
            opt = ds._var_window_opt
            assert opt is not None and ds._var_window_lut is not None
            haps = replace(
                haps,
                token_lut=ds._var_window_lut,
                token_dtype=ds._var_window_lut_dtype,
                window_opt=opt,
                unknown_token=opt.unknown_token,
                token_alphabet=opt.token_alphabet,
            )
            return haps.to_kind(FlatVariantWindows)
        return haps.to_kind(RaggedVariants if is_variants else RaggedSeqs)

    def iter_batches(
        self, ds: "StreamingDataset", batch_size: int
    ) -> "Iterator[tuple[object, NDArray[np.intp], NDArray[np.intp]]]":
        """Drive ``ds``'s plan, querying the store once per batch.

        Args:
            ds: The streaming dataset (its plan, jitter, output kind and settings).
            batch_size: Cells per yielded batch.

        Yields:
            ``(data, region_idxs, sample_idxs)``, with region indices in the caller's
            original BED-row order.
        """
        from ._streaming import _SEQ_KIND_NAMES, _batch_bounds

        haps = self._haps(ds)
        tb = ds._track_backend
        if tb is not None:
            if ds._seq_kind is dict and ds._realign_tracks:
                raise ValueError(
                    "with_seqs('variant-windows') with tracks requires"
                    " with_settings(realign_tracks=False) (windows are"
                    " reference-oriented; re-alignment is not supported)."
                )
            if ds._seq_kind is not RaggedSeqs:
                raise NotImplementedError(
                    "StreamingDataset tracks= combined with "
                    f"with_seqs({_SEQ_KIND_NAMES.get(ds._seq_kind, ds._seq_kind)!r}) "
                    "is not yet wired for streaming (the written Dataset DOES "
                    "support this combination); use with_seqs('haplotypes') "
                    "(the default) with tracks=."
                )
            if ds._jitter > 0 and ds._realign_tracks:
                raise NotImplementedError(
                    "StreamingDataset read-time jitter (jitter>0) is not yet "
                    "supported together with tracks= re-alignment (realign_tracks="
                    "True, the default). Use jitter=0, or "
                    "with_settings(realign_tracks=False)."
                )
        mixed = _Svar3Mixed(haps, ds._regions, ds.n_samples, self.ploidy)
        flat = ds._seq_kind is dict  # variant windows need the flat output format
        rng = ds._rng_gen()
        region_offsets = ds._region_jitter_offsets(rng) if ds._jitter > 0 else None
        n_samples = ds.n_samples
        for r_idx, s_idx in ds._plan():
            n_s = len(s_idx)
            flat_r = np.repeat(r_idx, n_s)
            flat_s = np.tile(np.asarray(s_idx, np.intp), len(r_idx))
            pub_flat_r = ds._sort_order[flat_r]
            track_w = (
                ds._mixed_track_window(
                    tb, cast("_Svar3Mixed", mixed), r_idx, s_idx, region_offsets
                )
                if tb is not None
                else None
            )
            for lo, hi in _batch_bounds(0, len(flat_r), batch_size):
                rr, ss = flat_r[lo:hi], flat_s[lo:hi]
                regions = np.ascontiguousarray(ds._regions[rr, :3], np.int32)
                if region_offsets is not None:
                    starts, ends = ds._jitter_region_bounds(region_offsets, rr)
                    regions[:, 1], regions[:, 2] = starts, ends
                out = _to_public(
                    haps(
                        idx=rr * n_samples + ss,
                        r_idx=rr,
                        regions=regions,
                        output_length=ds._output_length,
                        jitter=0,
                        rng=rng,
                        # Streaming has no per-haplotype sub-shifts: a fixed length
                        # takes the first `L` bases, as the other backends do.
                        deterministic=True,
                        flat=flat,
                    )
                )
                pub_r = ds._sort_order[rr]
                if track_w is None:
                    yield out, pub_r, ss
                else:
                    lengths = np.asarray(out.lengths, np.int64)  # type: ignore[union-attr]
                    tracks = ds._mixed_tracks_batch(
                        track_w, lo, hi, pub_flat_r, flat_s, lengths
                    )
                    yield (out, tracks), pub_r, ss


@dataclass(slots=True)
class _Svar3Mixed:
    """Mixed-track hooks bound to one iteration's reconstructor.

    Satisfies :class:`~._streaming._MixedTracksBackend` for
    :meth:`StreamingDataset._mixed_track_window`. Bound per ``iter_batches`` call
    (not stored on :class:`_Svar3Backend`) because the reconstructor's fetch
    windows depend on the dataset's jitter.

    Attributes:
        haps: The iteration's reconstructor.
        regions: ``(R, 4)`` sorted regions ``(contig, start, end, strand)``.
        n_samples: Number of samples.
        ploidy: The store's ploidy.
    """

    haps: Svar3Haps
    regions: NDArray[np.int32]
    n_samples: int
    ploidy: int

    supports_mixed_tracks: ClassVar[bool] = True

    def mixed_realign_window(
        self,
        r_idx: NDArray[np.intp],
        s_idx: NDArray[np.intp],
        t_starts: NDArray[np.int32],
        t_ends: NDArray[np.int32],
        row_starts: NDArray[np.int32],
        row_ends: NDArray[np.int32],
        engine: object | None = None,
    ) -> "tuple[_MixedRealign, NDArray[np.int32]]":
        """One window's realign state and deletion-extended track ends.

        Args:
            r_idx: Region indices (sorted order) of the window.
            s_idx: Sample indices of the window.
            t_starts: Unused; the per-row ``row_starts`` carry the bounds.
            t_ends: Per-region track query ends, before extension.
            row_starts: ``(len(r_idx) * len(s_idx),)`` row starts, region-major.
            row_ends: Row ends, same layout.
            engine: Unused.

        Returns:
            The window's realigner and ``t_ends`` extended per region by the
            largest deletion over the window's samples.
        """
        del t_starts, engine
        r_idx = np.asarray(r_idx, np.intp)
        s_idx = np.asarray(s_idx, np.intp)
        rows_r = np.repeat(r_idx, len(s_idx))
        rows_s = np.tile(s_idx, len(r_idx))
        idx = rows_r * self.n_samples + rows_s
        regions = np.stack(
            [self.regions[rows_r, 0], row_starts, row_ends], axis=1
        ).astype(np.int32)
        diffs = self.haps._haplotype_diffs(idx, regions)
        region_max_del = (
            (-diffs.clip(max=0).min(1)).reshape(len(r_idx), len(s_idx)).max(1)
        )
        t_ends_ext = np.ascontiguousarray(
            t_ends.astype(np.int64) + region_max_del, np.int32
        )
        return _Svar3Realign(self.haps, idx, regions, diffs, self.ploidy), t_ends_ext


@dataclass(slots=True)
class _Svar3Realign:
    """One window's per-row state plus the SVAR3 track realign kernel.

    Attributes:
        haps: The iteration's reconstructor.
        idx: ``(rows,)`` flat ``(region, sample)`` indices into the sorted regions.
        regions: ``(rows, 3)`` contig/start/end of each row (jitter-translated).
        diffs: ``(rows, ploidy)`` haplotype length deltas of each row.
        ploidy: The store's ploidy.
    """

    haps: Svar3Haps
    idx: NDArray[np.intp]
    regions: NDArray[np.int32]
    diffs: NDArray[np.int32]
    ploidy: int

    def realign_batch(
        self,
        lo: int,
        hi: int,
        itvs: "list[_ItvArrays]",
        names: list[str],
        insertion_fill: "dict[str, object] | None",
        regions_batch: NDArray[np.int32],
        row_lengths: NDArray[np.int64],
        out_lengths: NDArray[np.int64],
        base_seed: int,
    ) -> RaggedTracks:
        """Realign window rows ``[lo, hi)`` to haplotype coordinates.

        Mirrors the written path's ``HapsTracks`` call: one realigner per batch,
        one fill per track, reordered from track-major to ``(row, track, hap)``.

        Args:
            lo: First window row.
            hi: One past the last window row.
            itvs: One window-wide :class:`~._streaming._ItvArrays` per track.
            names: Track names, in ``itvs`` order.
            insertion_fill: Per-track insertion-fill overrides, or ``None``.
            regions_batch: Unused; the window's own rows carry the contig.
            row_lengths: ``(hi - lo,)`` reference length of each row.
            out_lengths: ``(hi - lo, ploidy)`` output length of each haplotype.
            base_seed: Seed for seed-dependent insertion fills.

        Returns:
            Tracks of shape ``(hi - lo, n_tracks, ploidy, None)``.
        """
        del regions_batch
        n_tracks = len(itvs)
        b = hi - lo
        idx, regions = self.idx[lo:hi], self.regions[lo:hi]
        track_lengths = row_lengths - self.diffs[lo:hi].clip(max=0).min(1)
        out_ofsts_per_t = lengths_to_offsets(out_lengths)
        n_per_track = int(out_ofsts_per_t[-1])
        out = np.empty(n_tracks * n_per_track, np.float32)
        realigner = self.haps.track_realigner(
            idx=idx,
            regions=regions,
            shifts=np.zeros((b, self.ploidy), np.int32),
            geno_idx=idx,
            track_lengths=track_lengths,
            out_offsets=out_ofsts_per_t,
            keep=None,
            keep_offsets=None,
            to_rc=None,
            base_seed=base_seed,
        )
        fill_map = insertion_fill or {}
        strat_ids, strat_params = _lower_insertion_fills(
            [fill_map.get(name, Repeat5p()) for name in names]  # type: ignore[arg-type]
        )
        o_idx = np.arange(lo, hi, dtype=np.int64)
        for t, itv in enumerate(itvs):
            realigner.fill(
                out=out[t * n_per_track : (t + 1) * n_per_track],
                o_idx=o_idx,
                intervals=cast(
                    "object",
                    SimpleNamespace(
                        starts=SimpleNamespace(data=itv.starts, offsets=itv.offsets),
                        ends=SimpleNamespace(data=itv.ends),
                        values=SimpleNamespace(data=itv.values),
                    ),
                ),  # type: ignore[arg-type]
                params=strat_params[t],
                strategy_id=int(strat_ids[t]),
                per_hap=False,
            )
        out = track_major_to_query_major(out, out_ofsts_per_t[:: self.ploidy], n_tracks)
        out_lens = np.repeat(out_lengths[:, None, :], n_tracks, axis=1)
        flat = _Flat.from_offsets(
            out, (b, n_tracks, self.ploidy, None), lengths_to_offsets(out_lens)
        )
        return cast(RaggedTracks, flat.to_ragged())


def _to_public(out: object) -> object:
    """Convert a flat reconstructor output to the type ``to_iter`` yields."""
    if isinstance(out, (_Flat, _FlatVariants, FlatVariantWindows)):
        return out.to_ragged()
    return cast(object, out)
