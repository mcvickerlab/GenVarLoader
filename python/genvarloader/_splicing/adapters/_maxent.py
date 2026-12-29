from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._ir import (
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
)

_DONOR_EXON = 3
_DONOR_INTRON = 6
_DONOR_WINDOW = _DONOR_EXON + _DONOR_INTRON  # 9-mer: [-2, +7) around EXONIC_BOUNDARY
_ACCEPTOR_INTRON = 20
_ACCEPTOR_EXON = 3
_ACCEPTOR_WINDOW = _ACCEPTOR_INTRON + _ACCEPTOR_EXON  # 23-mer: [-20, +3)
_CONTEXT_FLANK = _ACCEPTOR_INTRON  # 20 bp on each side

_VALID_ACGT_BYTES: frozenset[int] = frozenset(b"ACGT")


def _lazy_import_maxent() -> tuple[Callable[[str], float], Callable[[str], float]]:
    """Lazy-import ``maxentpy.maxent_fast`` (falling back to ``maxentpy.maxent``)."""
    try:
        from maxentpy import maxent_fast as mod  # type: ignore[import-not-found]
    except ImportError:
        try:
            from maxentpy import maxent as mod  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "MaxEntScanPredictor requires the optional dependency 'maxentpy'. "
                "Install it with `pip install maxentpy` or pass explicit "
                "`score5_fn` and `score3_fn` callables."
            ) from exc
    return mod.score5, mod.score3


def _is_valid_acgt(window: bytes) -> bool:
    return all(b in _VALID_ACGT_BYTES for b in window)


def _iter_seqs(seqs: Sequence[bytes] | Ragged[np.bytes_]) -> list[bytes]:
    if isinstance(seqs, Ragged):
        out: list[bytes] = []
        for i in range(len(seqs)):
            row = seqs[i]
            out.append(bytes(np.asarray(row, dtype="S1").tobytes()))
        return out
    return [bytes(s) for s in seqs]


class MaxEntScanPredictor:
    """CPU sliding-window MaxEntScan predictor (9-mer 5'ss, 23-mer 3'ss).

    Lazy-imports ``maxentpy.maxent_fast`` (falling back to ``maxentpy.maxent``)
    when ``score5_fn`` or ``score3_fn`` is not explicitly provided. Windows
    containing any non-``ACGT`` base (``N``, IUPAC ambiguity codes) emit
    ``NaN`` without invoking ``maxentpy``, preventing upstream ``sys.exit()``
    calls.

    Coordinates are emitted in canonical ``SiteAnchor.EXONIC_BOUNDARY``
    convention over the inner transcript span ``[0, L_tx)`` after trimming
    ``context_flank=20`` bp from both ends.
    """

    def __init__(
        self,
        *,
        score5_fn: Callable[[str], float] | None = None,
        score3_fn: Callable[[str], float] | None = None,
        min_score: float | None = None,
        canonical_dinucleotides_only: bool = True,
    ) -> None:
        self._score5_fn = score5_fn
        self._score3_fn = score3_fn
        self._min_score = min_score
        self._canonical_only = canonical_dinucleotides_only
        self._metadata = SpliceMetadata(
            model_id="maxentscan",
            score_scale=ScoreScale.LOG2_ODDS,
            conditions=("agnostic",),
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def context_flank(self) -> int:
        return _CONTEXT_FLANK

    def _resolve_scorers(self) -> tuple[Callable[[str], float], Callable[[str], float]]:
        if self._score5_fn is None or self._score3_fn is None:
            default5, default3 = _lazy_import_maxent()
            if self._score5_fn is None:
                self._score5_fn = default5
            if self._score3_fn is None:
                self._score3_fn = default3
        return self._score5_fn, self._score3_fn

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        del strands  # Sequences are already 5'->3' when rc_neg=True.
        if conditions is not None:
            for c in conditions:
                if c != "agnostic":
                    raise ValueError(
                        f"MaxEntScanPredictor only supports condition 'agnostic', got {c!r}."
                    )

        score5_fn, score3_fn = self._resolve_scorers()
        flank = _CONTEXT_FLANK
        min_score = self._min_score
        canonical_only = self._canonical_only
        raw_seqs = _iter_seqs(seqs)

        predictions: list[SplicePrediction] = []
        for raw in raw_seqs:
            if len(raw) < 2 * flank:
                raise ValueError(
                    f"Input sequence length ({len(raw)}) must be at least "
                    f"2 * context_flank ({2 * flank})."
                )
            upper = raw.upper()
            l_tx = len(upper) - 2 * flank
            donor = np.full((1, l_tx), np.nan, dtype=np.float32)
            acceptor = np.full((1, l_tx), np.nan, dtype=np.float32)

            for p in range(l_tx):
                idx = flank + p

                # 5'ss (donor): EXONIC_BOUNDARY is last exonic base `idx`;
                # canonical GT is at [idx + 1 : idx + 3], 9-mer is [idx - 2 : idx + 7].
                if not canonical_only or upper[idx + 1 : idx + 3] == b"GT":
                    win5 = upper[idx - (_DONOR_EXON - 1) : idx + 1 + _DONOR_INTRON]
                    if len(win5) == _DONOR_WINDOW and _is_valid_acgt(win5):
                        val5 = float(score5_fn(win5.decode("ascii")))
                        if min_score is None or val5 >= min_score:
                            donor[0, p] = np.float32(val5)

                # 3'ss (acceptor): EXONIC_BOUNDARY is first exonic base `idx`;
                # canonical AG is at [idx - 2 : idx], 23-mer is [idx - 20 : idx + 3].
                if not canonical_only or upper[idx - 2 : idx] == b"AG":
                    win3 = upper[idx - _ACCEPTOR_INTRON : idx + _ACCEPTOR_EXON]
                    if len(win3) == _ACCEPTOR_WINDOW and _is_valid_acgt(win3):
                        val3 = float(score3_fn(win3.decode("ascii")))
                        if min_score is None or val3 >= min_score:
                            acceptor[0, p] = np.float32(val3)

            predictions.append(
                SplicePrediction(
                    metadata=self._metadata,
                    sites=SiteSignals(donor=donor, acceptor=acceptor),
                )
            )
        return predictions


__all__: list[Any] = ["MaxEntScanPredictor"]
