from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from seqpro.rag import Ragged

from ._ir import SpliceMetadata, SplicePrediction


@runtime_checkable
class SplicePredictor(Protocol):
    """Sequence-native predictor operating on unspliced haplotype sequences.

    Input ``seqs`` is a flat batch of ``N = B * S * P`` haplotypes in
    ``(region, sample, ploid)`` C-order, each already including
    ``context_flank`` bp on both sides of the scored transcript span.
    Returns ``list[SplicePrediction]`` of length ``N`` (1-to-1) whose
    haplotype-local coordinates are indexed relative to the inner scored
    transcript span ``[0, L_tx)`` (adapter trims ``context_flank``).
    """

    @property
    def metadata(self) -> SpliceMetadata: ...

    @property
    def context_flank(self) -> int: ...

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]: ...


@runtime_checkable
class SplicePredictionSource(Protocol):
    """Precomputed or custom prediction provider keyed by queried regions/samples.

    When ``is_sample_agnostic`` is ``True`` (e.g. site-level VCF/TSV/table
    sources), ``fetch`` returns ``list[SplicePrediction]`` of length ``B``
    (one per region). When ``False`` (e.g. ``Svar3SpliceSource`` with FORMAT
    fields, or per-haplotype Zarr), ``fetch`` returns length ``N = B * S * P``
    in ``(region, sample, ploid)`` C-order.
    """

    @property
    def metadata(self) -> SpliceMetadata: ...

    @property
    def is_sample_agnostic(self) -> bool: ...

    def fetch(
        self,
        regions: NDArray[np.int32],
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]: ...


@runtime_checkable
class SpliceDecoder(Protocol):
    """Decoder turning a single haplotype sequence and splice prediction into isoforms."""

    def decode(
        self,
        hap_seq: bytes,
        ref_exon_starts: NDArray[np.int32],
        ref_exon_ends: NDArray[np.int32],
        prediction: SplicePrediction,
        *,
        top_k: int = 1,
        condition_idx: int = 0,
    ) -> tuple[
        list[bytes],
        NDArray[np.float32],
        list[NDArray[np.int32]],
        list[NDArray[np.int32]],
    ]: ...
