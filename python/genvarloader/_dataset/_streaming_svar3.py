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

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, cast

import numpy as np
import polars as pl
import seqpro as sp
from genoray._contigs import ContigNormalizer
from numpy.typing import NDArray

from .._flat import _Flat
from .._ragged import RaggedAnnotatedHaps, RaggedSeqs
from ..genvarloader import Svar3Store
from ._flat_variants import FlatVariantWindows, _FlatVariants
from ._rag_variants import RaggedVariants
from ._reference import Reference
from ._svar3_haps import Svar3Haps, _unsupported, reject_af
from ._utils import bed_to_regions

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._streaming import StreamingDataset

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

    #: Mixed variants + tracks is not wired for this backend yet.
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
        from ._streaming import _batch_bounds

        haps = self._haps(ds)
        flat = ds._seq_kind is dict  # variant windows need the flat output format
        rng = ds._rng_gen()
        region_offsets = ds._region_jitter_offsets(rng) if ds._jitter > 0 else None
        n_samples = ds.n_samples
        for r_idx, s_idx in ds._plan():
            n_s = len(s_idx)
            flat_r = np.repeat(r_idx, n_s)
            flat_s = np.tile(np.asarray(s_idx, np.intp), len(r_idx))
            for lo, hi in _batch_bounds(0, len(flat_r), batch_size):
                rr, ss = flat_r[lo:hi], flat_s[lo:hi]
                regions = np.ascontiguousarray(ds._regions[rr, :3], np.int32)
                if region_offsets is not None:
                    starts, ends = ds._jitter_region_bounds(region_offsets, rr)
                    regions[:, 1], regions[:, 2] = starts, ends
                out = haps(
                    idx=rr * n_samples + ss,
                    r_idx=rr,
                    regions=regions,
                    output_length=ds._output_length,
                    jitter=0,
                    rng=rng,
                    # Streaming has no per-haplotype sub-shifts: a fixed length takes
                    # the first `L` bases, as the other backends do.
                    deterministic=True,
                    flat=flat,
                )
                yield _to_public(out), ds._sort_order[rr], ss


def _to_public(out: object) -> object:
    """Convert a flat reconstructor output to the type ``to_iter`` yields."""
    if isinstance(out, (_Flat, _FlatVariants, FlatVariantWindows)):
        return out.to_ragged()
    return cast(object, out)
