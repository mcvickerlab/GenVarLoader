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


EV_DONOR_GAIN: int = 0
EV_DONOR_LOSS: int = 1
EV_ACCEPTOR_GAIN: int = 2
EV_ACCEPTOR_LOSS: int = 3
EV_JXN_GAIN: int = 4
EV_JXN_LOSS: int = 5
EV_EXON_PSI: int = 6

EVENT_TYPE_TO_CODE: dict[str, int] = {
    "donor_gain": EV_DONOR_GAIN,
    "donor_loss": EV_DONOR_LOSS,
    "acceptor_gain": EV_ACCEPTOR_GAIN,
    "acceptor_loss": EV_ACCEPTOR_LOSS,
    "jxn_gain": EV_JXN_GAIN,
    "jxn_loss": EV_JXN_LOSS,
    "exon_psi": EV_EXON_PSI,
}

CODE_TO_EVENT_TYPE: tuple[str, ...] = (
    "donor_gain",
    "donor_loss",
    "acceptor_gain",
    "acceptor_loss",
    "jxn_gain",
    "jxn_loss",
    "exon_psi",
)


@dataclass(frozen=True, slots=True)
class _CompiledDeltas:
    """Contiguous NumPy columnar view of ``VariantDeltas`` for zero-Polars hot paths."""

    pos: NDArray[np.int32]
    delta_pos: NDArray[np.int32]
    delta_score: NDArray[np.float32]
    event_code: NDArray[np.int8]
    cond_names: tuple[str, ...]
    cond_idx: NDArray[np.int32]
    donor_pos: NDArray[np.int32] | None = None
    acceptor_pos: NDArray[np.int32] | None = None
    ref_score: NDArray[np.float32] | None = None
    alt_score: NDArray[np.float32] | None = None

    @property
    def n_rows(self) -> int:
        return int(self.pos.shape[0])

    @classmethod
    def empty(cls) -> _CompiledDeltas:
        return cls(
            pos=np.empty(0, dtype=np.int32),
            delta_pos=np.empty(0, dtype=np.int32),
            delta_score=np.empty(0, dtype=np.float32),
            event_code=np.empty(0, dtype=np.int8),
            cond_names=(),
            cond_idx=np.empty(0, dtype=np.int32),
        )


_EMPTY_COMPILED_DELTAS = _CompiledDeltas.empty()


def _compile_deltas_df(df: pl.DataFrame) -> _CompiledDeltas:
    if df.height == 0:
        return _EMPTY_COMPILED_DELTAS
    pos = np.ascontiguousarray(df["pos"].to_numpy(), dtype=np.int32)
    delta_pos = np.ascontiguousarray(df["delta_pos"].to_numpy(), dtype=np.int32)
    delta_score = np.ascontiguousarray(df["delta_score"].to_numpy(), dtype=np.float32)

    ev_list = df["event_type"].to_list()
    event_code = np.fromiter(
        (EVENT_TYPE_TO_CODE[str(e)] for e in ev_list),
        dtype=np.int8,
        count=df.height,
    )

    cond_list = df["condition"].to_list()
    cond_map: dict[str, int] = {}
    cond_names_list: list[str] = []
    cond_idx = np.empty(df.height, dtype=np.int32)
    for i, c in enumerate(cond_list):
        cs = str(c)
        cid = cond_map.get(cs)
        if cid is None:
            cid = len(cond_names_list)
            cond_map[cs] = cid
            cond_names_list.append(cs)
        cond_idx[i] = cid

    donor_pos: NDArray[np.int32] | None = None
    acceptor_pos: NDArray[np.int32] | None = None
    if "donor_pos" in df.columns and "acceptor_pos" in df.columns:
        donor_pos = np.ascontiguousarray(
            df["donor_pos"].fill_null(-1).to_numpy(), dtype=np.int32
        )
        acceptor_pos = np.ascontiguousarray(
            df["acceptor_pos"].fill_null(-1).to_numpy(), dtype=np.int32
        )

    ref_score: NDArray[np.float32] | None = None
    if "ref_score" in df.columns:
        ref_score = np.ascontiguousarray(
            df["ref_score"].cast(pl.Float32).fill_null(np.nan).to_numpy(),
            dtype=np.float32,
        )

    alt_score: NDArray[np.float32] | None = None
    if "alt_score" in df.columns:
        alt_score = np.ascontiguousarray(
            df["alt_score"].cast(pl.Float32).fill_null(np.nan).to_numpy(),
            dtype=np.float32,
        )

    return _CompiledDeltas(
        pos=pos,
        delta_pos=delta_pos,
        delta_score=delta_score,
        event_code=event_code,
        cond_names=tuple(cond_names_list),
        cond_idx=cond_idx,
        donor_pos=donor_pos,
        acceptor_pos=acceptor_pos,
        ref_score=ref_score,
        alt_score=alt_score,
    )


def _compiled_to_df(cd: _CompiledDeltas) -> pl.DataFrame:
    n = cd.n_rows
    if n == 0:
        return pl.DataFrame(
            schema={
                "chrom": pl.String,
                "pos": pl.Int32,
                "ref": pl.String,
                "alt": pl.String,
                "strand": pl.String,
                "condition": pl.String,
                "event_type": pl.String,
                "delta_score": pl.Float32,
                "delta_pos": pl.Int32,
            }
        )
    cols: dict[str, pl.Series] = {
        "chrom": pl.Series([""] * n, dtype=pl.String),
        "pos": pl.Series(cd.pos, dtype=pl.Int32),
        "ref": pl.Series([""] * n, dtype=pl.String),
        "alt": pl.Series([""] * n, dtype=pl.String),
        "strand": pl.Series(["+"] * n, dtype=pl.String),
        "condition": pl.Series(
            [cd.cond_names[int(i)] for i in cd.cond_idx], dtype=pl.String
        ),
        "event_type": pl.Series(
            [CODE_TO_EVENT_TYPE[int(c)] for c in cd.event_code], dtype=pl.String
        ),
        "delta_score": pl.Series(cd.delta_score, dtype=pl.Float32),
        "delta_pos": pl.Series(cd.delta_pos, dtype=pl.Int32),
    }
    if cd.donor_pos is not None and cd.acceptor_pos is not None:
        cols["donor_pos"] = pl.Series(cd.donor_pos, dtype=pl.Int32)
        cols["acceptor_pos"] = pl.Series(cd.acceptor_pos, dtype=pl.Int32)
    if cd.ref_score is not None:
        cols["ref_score"] = pl.Series(cd.ref_score, dtype=pl.Float32)
    if cd.alt_score is not None:
        cols["alt_score"] = pl.Series(cd.alt_score, dtype=pl.Float32)
    return pl.DataFrame(cols)


class VariantDeltas:
    """Normalized per-variant or per-call splicing delta table."""

    __slots__ = ("_table", "_compiled")

    def __init__(self, table: pl.DataFrame) -> None:
        missing = [c for c in REQUIRED_DELTA_COLUMNS if c not in table.columns]
        if missing:
            raise ValueError(
                f"VariantDeltas.table is missing required columns: {missing}."
            )
        if table.height > 0:
            observed = set(table["event_type"].unique().to_list())
            invalid = sorted(str(v) for v in observed - VALID_EVENT_TYPES)
            if invalid:
                raise ValueError(
                    f"VariantDeltas.table contains invalid event_type values: {invalid}. "
                    f"Expected subset of {sorted(VALID_EVENT_TYPES)}."
                )
        object.__setattr__(self, "_table", table)
        object.__setattr__(self, "_compiled", None)

    @classmethod
    def from_compiled(cls, compiled: _CompiledDeltas) -> VariantDeltas:
        """Construct a ``VariantDeltas`` directly from pre-validated NumPy columns."""
        obj = cls.__new__(cls)
        object.__setattr__(obj, "_table", None)
        object.__setattr__(obj, "_compiled", compiled)
        return obj

    @property
    def table(self) -> pl.DataFrame:
        tbl: pl.DataFrame | None = self._table
        if tbl is None:
            cd: _CompiledDeltas = self._compiled
            tbl = _compiled_to_df(cd)
            object.__setattr__(self, "_table", tbl)
        return tbl

    def compiled(self) -> _CompiledDeltas:
        cd: _CompiledDeltas | None = self._compiled
        if cd is None:
            tbl: pl.DataFrame = self._table
            cd = _compile_deltas_df(tbl)
            object.__setattr__(self, "_compiled", cd)
        return cd

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("VariantDeltas is immutable.")

    def __repr__(self) -> str:
        n = self._compiled.n_rows if self._compiled is not None else self._table.height
        return f"VariantDeltas(n_rows={n})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, VariantDeltas):
            return NotImplemented
        return self.table.equals(other.table)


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
