from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from seqpro.rag import Ragged

REQUIRED_DELTA_COLUMNS: tuple[str, ...] = (
    "chrom",
    "pos",
    "ref",
    "alt",
    "strand",
    "condition",
    "event_type",
    "delta_score",
    "delta_pos",
)

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "donor_gain",
        "donor_loss",
        "acceptor_gain",
        "acceptor_loss",
        "jxn_gain",
        "jxn_loss",
        "exon_psi",
    }
)


class SiteAnchor(Enum):
    """Coordinate anchor convention for splice donor/acceptor positions."""

    EXONIC_BOUNDARY = "exonic_boundary"
    INTRONIC_BOUNDARY = "intronic_boundary"


class ScoreScale(Enum):
    """Scale of splice scores carried in a :class:`SplicePrediction`."""

    PROBABILITY = "probability"
    LOGIT = "logit"
    LOG2_ODDS = "log2_odds"
    LOGIT_PSI = "logit_psi"
    USAGE = "usage"


@dataclass(frozen=True, slots=True)
class SpliceMetadata:
    """Header describing coordinate, anchor, scale, and condition conventions."""

    model_id: str
    score_scale: ScoreScale
    conditions: tuple[str, ...] = ("agnostic",)
    coord_space: Literal["haplotype", "genomic"] = "haplotype"
    site_anchor: SiteAnchor = SiteAnchor.EXONIC_BOUNDARY
    assembly: str | None = None
    annotation_version: str | None = None

    def __post_init__(self) -> None:
        if len(self.conditions) == 0:
            raise ValueError("SpliceMetadata.conditions must not be empty.")


@dataclass(frozen=True, slots=True)
class SiteSignals:
    """Dense per-base or sparse per-site splicing scores.

    All present arrays must share shape ``(C, L)`` (dense) or ``(C, S)``
    (sparse, paired with 1-D ``positions`` of length ``S``), where
    ``C = len(metadata.conditions)``.
    """

    donor: NDArray[np.float32] | None = None
    acceptor: NDArray[np.float32] | None = None
    splice_any: NDArray[np.float32] | None = None
    donor_usage: NDArray[np.float32] | None = None
    acceptor_usage: NDArray[np.float32] | None = None
    intron_retention: NDArray[np.float32] | None = None
    positions: NDArray[np.int32] | None = None

    def __post_init__(self) -> None:
        arrays = [
            arr
            for arr in (
                self.donor,
                self.acceptor,
                self.splice_any,
                self.donor_usage,
                self.acceptor_usage,
                self.intron_retention,
            )
            if arr is not None
        ]
        if not arrays:
            raise ValueError("SiteSignals requires at least one non-None signal array.")

        expected_shape = arrays[0].shape
        if len(expected_shape) != 2:
            raise ValueError(
                f"SiteSignals arrays must be 2-D (C, L), got shape {expected_shape}."
            )
        for arr in arrays[1:]:
            if arr.shape != expected_shape:
                raise ValueError(
                    f"All SiteSignals arrays must share the same shape; "
                    f"expected {expected_shape}, got {arr.shape}."
                )

        if self.positions is not None:
            if self.positions.ndim != 1:
                raise ValueError(
                    f"SiteSignals.positions must be 1-D, got shape {self.positions.shape}."
                )
            if self.positions.shape[0] != expected_shape[1]:
                raise ValueError(
                    f"SiteSignals.positions length ({self.positions.shape[0]}) must match "
                    f"signal length ({expected_shape[1]})."
                )

    @property
    def n_conditions(self) -> int:
        """Number of condition channels ``C``."""
        for arr in (
            self.donor,
            self.acceptor,
            self.splice_any,
            self.donor_usage,
            self.acceptor_usage,
            self.intron_retention,
        ):
            if arr is not None:
                return int(arr.shape[0])
        raise ValueError("SiteSignals has no non-None signal arrays.")


@dataclass(frozen=True, slots=True)
class JunctionEdges:
    """Sparse directed donor-to-acceptor intron spans with per-condition scores."""

    intron_starts: NDArray[np.int32]
    intron_ends: NDArray[np.int32]
    scores: NDArray[np.float32]

    def __post_init__(self) -> None:
        if self.intron_starts.ndim != 1 or self.intron_ends.ndim != 1:
            raise ValueError(
                "JunctionEdges intron_starts and intron_ends must be 1-D arrays."
            )
        if self.intron_starts.shape != self.intron_ends.shape:
            raise ValueError(
                f"JunctionEdges intron_starts ({self.intron_starts.shape}) and "
                f"intron_ends ({self.intron_ends.shape}) must have the same length."
            )
        if self.scores.ndim != 2:
            raise ValueError(
                f"JunctionEdges.scores must be 2-D (C, E), got shape {self.scores.shape}."
            )
        if self.scores.shape[1] != self.intron_starts.shape[0]:
            raise ValueError(
                f"JunctionEdges.scores edge count ({self.scores.shape[1]}) must match "
                f"intron_starts length ({self.intron_starts.shape[0]})."
            )
        if self.intron_starts.size > 0 and not bool(
            np.all(self.intron_ends > self.intron_starts)
        ):
            raise ValueError(
                "JunctionEdges requires intron_ends > intron_starts for every edge."
            )


@dataclass(frozen=True, slots=True)
class VariantDeltas:
    """Normalized per-variant or per-call splicing delta table."""

    table: pl.DataFrame

    def __post_init__(self) -> None:
        missing = [c for c in REQUIRED_DELTA_COLUMNS if c not in self.table.columns]
        if missing:
            raise ValueError(
                f"VariantDeltas.table is missing required columns: {missing}."
            )
        if self.table.height > 0:
            observed = set(self.table["event_type"].unique().to_list())
            invalid = sorted(str(v) for v in observed - VALID_EVENT_TYPES)
            if invalid:
                raise ValueError(
                    f"VariantDeltas.table contains invalid event_type values: {invalid}. "
                    f"Expected subset of {sorted(VALID_EVENT_TYPES)}."
                )


@dataclass(frozen=True, slots=True)
class SplicePrediction:
    """Bundle of metadata and at least one normalized splicing prediction primitive."""

    metadata: SpliceMetadata
    sites: SiteSignals | None = None
    junctions: JunctionEdges | None = None
    deltas: VariantDeltas | None = None

    def __post_init__(self) -> None:
        if self.sites is None and self.junctions is None and self.deltas is None:
            raise ValueError(
                "SplicePrediction requires at least one of sites, junctions, or deltas."
            )
        n_cond = len(self.metadata.conditions)
        if self.sites is not None and self.sites.n_conditions != n_cond:
            raise ValueError(
                f"SiteSignals has {self.sites.n_conditions} condition(s), "
                f"expected {n_cond} matching metadata.conditions."
            )
        if self.junctions is not None and self.junctions.scores.shape[0] != n_cond:
            raise ValueError(
                f"JunctionEdges has {self.junctions.scores.shape[0]} condition(s), "
                f"expected {n_cond} matching metadata.conditions."
            )


@dataclass(frozen=True, slots=True)
class SplicedIsoforms:
    """Top-k decoded spliced isoform sequences, weights, and exon coordinates."""

    seqs: Ragged[np.bytes_]
    weights: NDArray[np.float32]
    exon_starts: Ragged[np.int32]
    exon_ends: Ragged[np.int32]


def normalize_site_positions(
    positions: NDArray[np.int32],
    *,
    is_donor: bool,
    source_anchor: SiteAnchor,
    strand: int = 1,
) -> NDArray[np.int32]:
    """Convert splice site positions to canonical ``EXONIC_BOUNDARY`` anchor.

    In 5'->3' order on ``strand=+1``, ``INTRONIC_BOUNDARY`` donor shifts by
    ``-1`` and acceptor shifts by ``+1``. On ``strand=-1`` (genomic ``+``
    coordinates), the shifts are mirrored: donor ``+1``, acceptor ``-1``.

    Args:
        positions: 0-based splice site positions.
        is_donor: ``True`` for donor (5' splice site), ``False`` for acceptor
            (3' splice site).
        source_anchor: Anchor convention of ``positions``.
        strand: Transcript strand (``+1`` or ``-1``).

    Returns:
        Array of ``int32`` positions anchored at ``SiteAnchor.EXONIC_BOUNDARY``.
    """
    if strand not in (1, -1):
        raise ValueError(f"strand must be +1 or -1, got {strand}.")
    pos = np.asarray(positions, dtype=np.int32)
    if source_anchor is SiteAnchor.EXONIC_BOUNDARY:
        return pos.copy()
    delta = (-1 if is_donor else 1) * strand
    return (pos + np.int32(delta)).astype(np.int32, copy=False)
