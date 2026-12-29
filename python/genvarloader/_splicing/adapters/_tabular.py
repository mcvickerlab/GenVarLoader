from __future__ import annotations

import gzip
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from .._ir import (
    _EMPTY_COMPILED_DELTAS,
    REQUIRED_DELTA_COLUMNS,
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
    _CompiledDeltas,
)
from .._protocols import SplicePredictionSource

_SPLICEAI_EVENTS: tuple[tuple[str, int, int, float], ...] = (
    # (event_type, ds_idx, dp_idx, sign) in allele|symbol|DS_AG|DS_AL|DS_DG|DS_DL|DP_AG|DP_AL|DP_DG|DP_DL
    ("acceptor_gain", 2, 6, 1.0),
    ("acceptor_loss", 3, 7, -1.0),
    ("donor_gain", 4, 8, 1.0),
    ("donor_loss", 5, 9, -1.0),
)

_SITE_SIGNAL_COLUMNS: tuple[str, ...] = (
    "donor",
    "acceptor",
    "splice_any",
    "donor_usage",
    "acceptor_usage",
    "intron_retention",
)

_SPLICEAI2_SITE_RE = re.compile(r"^(donor|acceptor)_(gain|loss)_delta_score_(\d+)$")
_SPLICEAI2_JXN_RE = re.compile(r"^jxn_(gain|loss)_delta_score_(\d+)$")


def _parse_optional_float(raw: str | float | int | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return None if math.isnan(val) else val
    text = raw.strip()
    if not text or text == ".":
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return None if math.isnan(val) else val


def _parse_optional_int(raw: str | float | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, float):
        return None if math.isnan(raw) else int(raw)
    text = raw.strip()
    if not text or text == ".":
        return None
    try:
        return int(text)
    except ValueError:
        try:
            fval = float(text)
        except ValueError:
            return None
        return None if math.isnan(fval) else int(fval)


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return path.open("rt")


def _extract_info_value(info: str, key: str) -> str | None:
    prefix = f"{key}="
    for field in info.split(";"):
        if field.startswith(prefix):
            return field[len(prefix) :]
    return None


def _empty_deltas_df() -> pl.DataFrame:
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


def _deltas_from_rows(rows: list[dict[str, Any]]) -> pl.DataFrame:
    if not rows:
        return _empty_deltas_df()
    df = pl.DataFrame(rows)
    casts: dict[str, pl.DataType] = {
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
    exprs = [pl.col(k).cast(v) for k, v in casts.items() if k in df.columns]
    for opt in ("ref_score", "alt_score"):
        if opt in df.columns:
            exprs.append(pl.col(opt).cast(pl.Float32))
    for opt in ("donor_pos", "acceptor_pos"):
        if opt in df.columns:
            exprs.append(pl.col(opt).cast(pl.Int32))
    return df.with_columns(exprs)


def _filter_region(
    df: pl.DataFrame,
    chrom: str,
    start: int,
    end: int,
    *,
    pos_col: str = "pos",
    conditions: Sequence[str] | None = None,
) -> pl.DataFrame:
    mask = (
        (pl.col("chrom") == chrom)
        & (pl.col(pos_col) >= start)
        & (pl.col(pos_col) < end)
    )
    if conditions is not None and "condition" in df.columns:
        mask = mask & pl.col("condition").is_in(list(conditions))
    return df.filter(mask)


def _build_site_signals(
    sub: pl.DataFrame,
    conditions: Sequence[str],
) -> SiteSignals:
    n_cond = len(conditions)
    if sub.height == 0:
        empty = np.empty((n_cond, 0), dtype=np.float32)
        return SiteSignals(
            donor=empty,
            positions=np.empty((0,), dtype=np.int32),
        )

    present_cols = [c for c in _SITE_SIGNAL_COLUMNS if c in sub.columns]
    unique_pos = np.sort(sub["pos"].unique().to_numpy().astype(np.int32, copy=False))
    pos_to_idx = {int(p): i for i, p in enumerate(unique_pos)}
    cond_to_idx = {c: i for i, c in enumerate(conditions)}
    n_pos = unique_pos.shape[0]

    arrays: dict[str, NDArray[np.float32]] = {
        c: np.full((n_cond, n_pos), np.nan, dtype=np.float32) for c in present_cols
    }
    for row in sub.iter_rows(named=True):
        c_idx = cond_to_idx.get(str(row["condition"]))
        if c_idx is None:
            continue
        p_idx = pos_to_idx[int(row["pos"])]
        for col in present_cols:
            val = row[col]
            if val is not None:
                arrays[col][c_idx, p_idx] = np.float32(val)

    return SiteSignals(
        donor=arrays.get("donor"),
        acceptor=arrays.get("acceptor"),
        splice_any=arrays.get("splice_any"),
        donor_usage=arrays.get("donor_usage"),
        acceptor_usage=arrays.get("acceptor_usage"),
        intron_retention=arrays.get("intron_retention"),
        positions=unique_pos,
    )


def _build_junction_edges(
    sub: pl.DataFrame,
    conditions: Sequence[str],
) -> JunctionEdges:
    n_cond = len(conditions)
    if sub.height == 0:
        return JunctionEdges(
            intron_starts=np.empty((0,), dtype=np.int32),
            intron_ends=np.empty((0,), dtype=np.int32),
            scores=np.empty((n_cond, 0), dtype=np.float32),
        )

    cond_to_idx = {c: i for i, c in enumerate(conditions)}
    edge_pairs: list[tuple[int, int]] = []
    pair_to_idx: dict[tuple[int, int], int] = {}
    for row in sub.select(["intron_start", "intron_end"]).iter_rows():
        pair = (int(row[0]), int(row[1]))
        if pair not in pair_to_idx:
            pair_to_idx[pair] = len(edge_pairs)
            edge_pairs.append(pair)

    edge_pairs.sort()
    pair_to_idx = {p: i for i, p in enumerate(edge_pairs)}
    scores = np.full((n_cond, len(edge_pairs)), np.nan, dtype=np.float32)

    for row in sub.iter_rows(named=True):
        c_idx = cond_to_idx.get(str(row["condition"]))
        if c_idx is None:
            continue
        e_idx = pair_to_idx[(int(row["intron_start"]), int(row["intron_end"]))]
        val = row["score"]
        if val is not None:
            scores[c_idx, e_idx] = np.float32(val)

    starts = np.array([p[0] for p in edge_pairs], dtype=np.int32)
    ends = np.array([p[1] for p in edge_pairs], dtype=np.int32)
    return JunctionEdges(intron_starts=starts, intron_ends=ends, scores=scores)


def _slice_compiled_deltas(
    cd: _CompiledDeltas,
    lo: int,
    hi: int,
    allowed_cids: set[int] | None,
) -> _CompiledDeltas:
    if hi <= lo:
        return _EMPTY_COMPILED_DELTAS
    if allowed_cids is None:
        return _CompiledDeltas(
            pos=cd.pos[lo:hi],
            delta_pos=cd.delta_pos[lo:hi],
            delta_score=cd.delta_score[lo:hi],
            event_code=cd.event_code[lo:hi],
            cond_names=cd.cond_names,
            cond_idx=cd.cond_idx[lo:hi],
            donor_pos=None if cd.donor_pos is None else cd.donor_pos[lo:hi],
            acceptor_pos=None if cd.acceptor_pos is None else cd.acceptor_pos[lo:hi],
            ref_score=None if cd.ref_score is None else cd.ref_score[lo:hi],
            alt_score=None if cd.alt_score is None else cd.alt_score[lo:hi],
        )
    sub_ci = cd.cond_idx[lo:hi]
    mask = np.isin(sub_ci, list(allowed_cids))
    if not np.any(mask):
        return _EMPTY_COMPILED_DELTAS
    idx = np.flatnonzero(mask) + lo
    return _CompiledDeltas(
        pos=cd.pos[idx],
        delta_pos=cd.delta_pos[idx],
        delta_score=cd.delta_score[idx],
        event_code=cd.event_code[idx],
        cond_names=cd.cond_names,
        cond_idx=cd.cond_idx[idx],
        donor_pos=None if cd.donor_pos is None else cd.donor_pos[idx],
        acceptor_pos=None if cd.acceptor_pos is None else cd.acceptor_pos[idx],
        ref_score=None if cd.ref_score is None else cd.ref_score[idx],
        alt_score=None if cd.alt_score is None else cd.alt_score[idx],
    )


@dataclass(frozen=True, slots=True)
class _TabularSource:
    _metadata: SpliceMetadata
    _table: pl.DataFrame
    _kind: Literal["sites", "junctions", "deltas"]
    _is_sample_agnostic: bool = True
    _delta_chrom_index: dict[str, _CompiledDeltas] | None = None

    def _get_delta_chrom_index(self) -> dict[str, _CompiledDeltas]:
        idx = self._delta_chrom_index
        if idx is not None:
            return idx
        built: dict[str, _CompiledDeltas] = {}
        if self._table.height > 0:
            _ = VariantDeltas(self._table)
            for (chrom_val,), part in self._table.partition_by(
                "chrom", as_dict=True
            ).items():
                sorted_part = part.sort("pos")
                built[str(chrom_val)] = VariantDeltas(sorted_part).compiled()
        object.__setattr__(self, "_delta_chrom_index", built)
        return built

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def is_sample_agnostic(self) -> bool:
        return self._is_sample_agnostic

    def _build_prediction(
        self,
        sub: pl.DataFrame,
        meta: SpliceMetadata,
        active_conditions: tuple[str, ...],
    ) -> SplicePrediction:
        if self._kind == "deltas":
            return SplicePrediction(metadata=meta, deltas=VariantDeltas(sub))
        if self._kind == "sites":
            return SplicePrediction(
                metadata=meta,
                sites=_build_site_signals(sub, active_conditions),
            )
        return SplicePrediction(
            metadata=meta,
            junctions=_build_junction_edges(sub, active_conditions),
        )

    def fetch(
        self,
        regions: NDArray[np.int32],
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        active_conditions = (
            tuple(conditions) if conditions is not None else self._metadata.conditions
        )
        meta = (
            self._metadata
            if active_conditions == self._metadata.conditions
            else SpliceMetadata(
                model_id=self._metadata.model_id,
                score_scale=self._metadata.score_scale,
                conditions=active_conditions,
                coord_space=self._metadata.coord_space,
                site_anchor=self._metadata.site_anchor,
                assembly=self._metadata.assembly,
                annotation_version=self._metadata.annotation_version,
            )
        )

        if self._kind == "deltas" and self._is_sample_agnostic:
            chrom_idx = self._get_delta_chrom_index()
            cond_set = set(conditions) if conditions is not None else None
            preds: list[SplicePrediction] = []
            for i in range(regions.shape[0]):
                contig_i = int(regions[i, 0])
                start = int(regions[i, 1])
                end = int(regions[i, 2])
                chrom = contig_names[contig_i]
                cd = chrom_idx.get(chrom)
                if cd is None or cd.n_rows == 0:
                    preds.append(
                        SplicePrediction(
                            metadata=meta,
                            deltas=VariantDeltas.from_compiled(_EMPTY_COMPILED_DELTAS),
                        )
                    )
                    continue
                lo = int(np.searchsorted(cd.pos, start, side="left"))
                hi = int(np.searchsorted(cd.pos, end, side="left"))
                allowed_cids: set[int] | None = None
                if cond_set is not None:
                    allowed_cids = {
                        cid
                        for cid, cname in enumerate(cd.cond_names)
                        if cname in cond_set
                    }
                sliced = _slice_compiled_deltas(cd, lo, hi, allowed_cids)
                preds.append(
                    SplicePrediction(
                        metadata=meta, deltas=VariantDeltas.from_compiled(sliced)
                    )
                )
            return preds

        has_ploid = "ploid" in self._table.columns
        preds = []
        for i in range(regions.shape[0]):
            contig_idx = int(regions[i, 0])
            start = int(regions[i, 1])
            end = int(regions[i, 2])
            chrom = contig_names[contig_idx]

            if self._kind == "junctions":
                mask = (
                    (pl.col("chrom") == chrom)
                    & (pl.col("intron_start") >= start)
                    & (pl.col("intron_end") <= end)
                )
                if conditions is not None and "condition" in self._table.columns:
                    mask = mask & pl.col("condition").is_in(list(conditions))
                region_sub = self._table.filter(mask)
            else:
                region_sub = _filter_region(
                    self._table,
                    chrom,
                    start,
                    end,
                    pos_col="pos",
                    conditions=conditions,
                )

            if self._is_sample_agnostic:
                preds.append(
                    self._build_prediction(region_sub, meta, active_conditions)
                )
            else:
                for sample in samples:
                    sample_sub = region_sub.filter(pl.col("sample") == sample)
                    for ploid in range(ploidy):
                        sub = (
                            sample_sub.filter(pl.col("ploid") == ploid)
                            if has_ploid
                            else sample_sub
                        )
                        preds.append(
                            self._build_prediction(sub, meta, active_conditions)
                        )
        return preds


def from_vcf(
    path: str | Path,
    *,
    format: Literal["spliceai", "openspliceai", "pangolin"] = "openspliceai",
) -> SplicePredictionSource:
    """Load SpliceAI, OpenSpliceAI, or Pangolin VCF ``INFO`` records.

    Normalizes 1-based VCF ``POS`` to 0-based coordinates and enforces
    ``ALT - REF`` delta sign (``*_gain`` positive, ``*_loss`` negative) without
    masking raw scores.
    """
    if format not in ("spliceai", "openspliceai", "pangolin"):
        raise ValueError(
            f"Unsupported VCF format {format!r}; expected 'spliceai', 'openspliceai', or 'pangolin'."
        )

    vcf_path = Path(path)
    rows: list[dict[str, Any]] = []
    with _open_text(vcf_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                continue
            chrom = fields[0]
            pos_0 = int(fields[1]) - 1
            ref = fields[3]
            alt_col = fields[4]
            info = fields[7]

            if format in ("spliceai", "openspliceai"):
                tag_val = _extract_info_value(info, "SpliceAI")
                if tag_val is None:
                    continue
                for entry in tag_val.split(","):
                    parts = entry.split("|")
                    if len(parts) < 10:
                        continue
                    allele = parts[0] or alt_col
                    for event_type, ds_idx, dp_idx, sign in _SPLICEAI_EVENTS:
                        ds = _parse_optional_float(parts[ds_idx])
                        dp = _parse_optional_int(parts[dp_idx])
                        if ds is None or dp is None:
                            continue
                        rows.append(
                            {
                                "chrom": chrom,
                                "pos": pos_0,
                                "ref": ref,
                                "alt": allele,
                                "strand": ".",
                                "condition": "agnostic",
                                "event_type": event_type,
                                "delta_score": sign * abs(ds),
                                "delta_pos": dp,
                            }
                        )
            else:
                tag_val = _extract_info_value(info, "Pangolin")
                if tag_val is None:
                    continue
                for entry in tag_val.split(","):
                    parts = entry.split("|")
                    if len(parts) < 2:
                        continue
                    for token in parts[1:]:
                        if ":" not in token or token.startswith("Warnings:"):
                            continue
                        dp_str, ds_str = token.split(":", 1)
                        dp = _parse_optional_int(dp_str)
                        ds = _parse_optional_float(ds_str)
                        if dp is None or ds is None or ds == 0.0:
                            continue
                        event_type = "donor_gain" if ds > 0 else "donor_loss"
                        rows.append(
                            {
                                "chrom": chrom,
                                "pos": pos_0,
                                "ref": ref,
                                "alt": alt_col,
                                "strand": ".",
                                "condition": "agnostic",
                                "event_type": event_type,
                                "delta_score": ds,
                                "delta_pos": dp,
                            }
                        )

    metadata = SpliceMetadata(
        model_id=format,
        score_scale=ScoreScale.PROBABILITY,
        conditions=("agnostic",),
        coord_space="genomic",
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
    )
    return _TabularSource(
        _metadata=metadata,
        _table=_deltas_from_rows(rows),
        _kind="deltas",
        _is_sample_agnostic=True,
    )


def from_spliceai2_tsv(path: str | Path) -> SplicePredictionSource:
    """Load a ``.spliceai2`` TSV (including 260-column top-10 site/junction format).

    Normalizes 1-based ``pos`` to 0-based genomic coordinates and enforces
    ``ALT - REF`` delta sign (``*_gain`` positive, ``*_loss`` negative).
    """
    tsv_path = Path(path)
    df = pl.read_csv(tsv_path, separator="\t", infer_schema_length=1000)

    site_cols: list[tuple[str, str, str, str]] = []
    jxn_cols: list[tuple[str, str, str]] = []
    for col in df.columns:
        m_site = _SPLICEAI2_SITE_RE.match(col)
        if m_site:
            site_kind, polarity, rank = m_site.groups()
            site_cols.append((col, site_kind, polarity, rank))
            continue
        m_jxn = _SPLICEAI2_JXN_RE.match(col)
        if m_jxn:
            polarity, rank = m_jxn.groups()
            jxn_cols.append((col, polarity, rank))

    rows: list[dict[str, Any]] = []
    for rec in df.iter_rows(named=True):
        chrom = str(rec["chrom"])
        pos_0 = int(rec["pos"]) - 1
        ref = str(rec.get("ref", "."))
        alt = str(rec.get("alt", "."))
        strand = str(rec.get("strand", "."))

        for ds_col, site_kind, polarity, rank in site_cols:
            ds = _parse_optional_float(rec.get(ds_col))
            if ds is None:
                continue
            prefix = f"{site_kind}_{polarity}"
            dist = _parse_optional_int(rec.get(f"{prefix}_dist_{rank}"))
            ref_s = _parse_optional_float(rec.get(f"{prefix}_ref_score_{rank}"))
            alt_s = _parse_optional_float(rec.get(f"{prefix}_alt_score_{rank}"))
            sign = 1.0 if polarity == "gain" else -1.0
            rows.append(
                {
                    "chrom": chrom,
                    "pos": pos_0,
                    "ref": ref,
                    "alt": alt,
                    "strand": strand,
                    "condition": "agnostic",
                    "event_type": f"{site_kind}_{polarity}",
                    "delta_score": sign * abs(ds),
                    "delta_pos": 0 if dist is None else dist,
                    "ref_score": ref_s,
                    "alt_score": alt_s,
                    "donor_pos": None,
                    "acceptor_pos": None,
                }
            )

        for ds_col, polarity, rank in jxn_cols:
            ds = _parse_optional_float(rec.get(ds_col))
            if ds is None:
                continue
            prefix = f"jxn_{polarity}"
            d_dist = _parse_optional_int(rec.get(f"{prefix}_donor_dist_{rank}"))
            a_dist = _parse_optional_int(rec.get(f"{prefix}_acceptor_dist_{rank}"))
            ref_s = _parse_optional_float(rec.get(f"{prefix}_ref_score_{rank}"))
            alt_s = _parse_optional_float(rec.get(f"{prefix}_alt_score_{rank}"))
            sign = 1.0 if polarity == "gain" else -1.0
            rows.append(
                {
                    "chrom": chrom,
                    "pos": pos_0,
                    "ref": ref,
                    "alt": alt,
                    "strand": strand,
                    "condition": "agnostic",
                    "event_type": f"jxn_{polarity}",
                    "delta_score": sign * abs(ds),
                    "delta_pos": 0 if d_dist is None else d_dist,
                    "ref_score": ref_s,
                    "alt_score": alt_s,
                    "donor_pos": None if d_dist is None else pos_0 + d_dist,
                    "acceptor_pos": None if a_dist is None else pos_0 + a_dist,
                }
            )

    metadata = SpliceMetadata(
        model_id="spliceai2",
        score_scale=ScoreScale.PROBABILITY,
        conditions=("agnostic",),
        coord_space="genomic",
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
    )
    return _TabularSource(
        _metadata=metadata,
        _table=_deltas_from_rows(rows),
        _kind="deltas",
        _is_sample_agnostic=True,
    )


def _load_table(table: pl.DataFrame | pl.LazyFrame | str | Path) -> pl.DataFrame:
    if isinstance(table, pl.DataFrame):
        return table
    if isinstance(table, pl.LazyFrame):
        return table.collect()
    path = Path(table)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(path)
    if suffix in (".tsv", ".txt"):
        return pl.read_csv(path, separator="\t")
    if suffix == ".csv":
        return pl.read_csv(path)
    if suffix in (".ipc", ".arrow", ".feather"):
        return pl.read_ipc(path)
    raise ValueError(f"Unsupported table file format: {path.suffix!r}.")


def from_table(
    table: pl.DataFrame | pl.LazyFrame | str | Path,
    *,
    kind: Literal["sites", "junctions", "deltas"],
    metadata: SpliceMetadata,
    columns: Mapping[str, str] | None = None,
    one_based: bool = False,
) -> SplicePredictionSource:
    """Adapt a Polars DataFrame/LazyFrame or tabular file to ``SplicePredictionSource``.

    Args:
        table: DataFrame, LazyFrame, or path to Parquet/TSV/CSV/IPC file.
        kind: Primitive kind carried by the table (``"sites"``, ``"junctions"``, or ``"deltas"``).
        metadata: Explicit :class:`SpliceMetadata` describing anchor, scale, and conditions.
        columns: Optional rename mapping ``{source_col: canonical_col}``.
        one_based: If ``True``, subtract 1 from position columns to normalize to 0-based.
    """
    df = _load_table(table)
    if columns:
        df = df.rename(dict(columns))

    if kind == "deltas":
        missing = [c for c in REQUIRED_DELTA_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"from_table(kind='deltas') is missing required columns: {missing}."
            )
        pos_expr = pl.col("pos").cast(pl.Int32)
        if one_based:
            pos_expr = pos_expr - 1
        df = df.with_columns(pos_expr.alias("pos"))

        if metadata.site_anchor is SiteAnchor.INTRONIC_BOUNDARY and df.height > 0:
            strand_sign = (
                pl.when(pl.col("strand") == "-")
                .then(pl.lit(-1, dtype=pl.Int32))
                .otherwise(pl.lit(1, dtype=pl.Int32))
            )
            delta_shift = (
                pl.when(pl.col("event_type").is_in(["donor_gain", "donor_loss"]))
                .then(-strand_sign)
                .when(pl.col("event_type").is_in(["acceptor_gain", "acceptor_loss"]))
                .then(strand_sign)
                .otherwise(pl.lit(0, dtype=pl.Int32))
            )
            shift_exprs = [
                (pl.col("delta_pos").cast(pl.Int32) + delta_shift).alias("delta_pos")
            ]
            if "donor_pos" in df.columns:
                shift_exprs.append(
                    (pl.col("donor_pos").cast(pl.Int32) - strand_sign).alias(
                        "donor_pos"
                    )
                )
            if "acceptor_pos" in df.columns:
                shift_exprs.append(
                    (pl.col("acceptor_pos").cast(pl.Int32) + strand_sign).alias(
                        "acceptor_pos"
                    )
                )
            df = df.with_columns(shift_exprs)
    elif kind == "sites":
        required = ("chrom", "pos", "condition")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"from_table(kind='sites') is missing required columns: {missing}."
            )
        if not any(c in df.columns for c in _SITE_SIGNAL_COLUMNS):
            raise ValueError(
                f"from_table(kind='sites') requires at least one signal column from "
                f"{_SITE_SIGNAL_COLUMNS}."
            )
        pos_expr = pl.col("pos").cast(pl.Int32)
        if one_based:
            pos_expr = pos_expr - 1
        df = df.with_columns(pos_expr.alias("pos"))

        if metadata.site_anchor is SiteAnchor.INTRONIC_BOUNDARY and df.height > 0:
            strand_sign = (
                pl.when(pl.col("strand") == "-")
                .then(pl.lit(-1, dtype=pl.Int32))
                .otherwise(pl.lit(1, dtype=pl.Int32))
                if "strand" in df.columns
                else pl.lit(1, dtype=pl.Int32)
            )
            base_cols = [
                c
                for c in ("chrom", "pos", "condition", "strand", "sample", "ploid")
                if c in df.columns
            ]
            donor_cols = {"donor", "donor_usage"}
            acceptor_cols = {"acceptor", "acceptor_usage"}
            split_frames: list[pl.DataFrame] = []
            for col in _SITE_SIGNAL_COLUMNS:
                if col not in df.columns:
                    continue
                valid = (
                    pl.col(col).is_not_null()
                    & pl.col(col).cast(pl.Float64).is_not_nan()
                )
                sub = df.filter(valid).select([*base_cols, col])
                if sub.height == 0:
                    continue
                if col in donor_cols:
                    sub = sub.with_columns(
                        (pl.col("pos") - strand_sign).cast(pl.Int32).alias("pos")
                    )
                elif col in acceptor_cols:
                    sub = sub.with_columns(
                        (pl.col("pos") + strand_sign).cast(pl.Int32).alias("pos")
                    )
                split_frames.append(sub)
            df = (
                pl.concat(split_frames, how="diagonal_relaxed")
                if split_frames
                else df.clear()
            )
    elif kind == "junctions":
        required = ("chrom", "intron_start", "intron_end", "condition", "score")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(
                f"from_table(kind='junctions') is missing required columns: {missing}."
            )
        if one_based:
            df = df.with_columns(
                (pl.col("intron_start").cast(pl.Int32) - 1).alias("intron_start"),
                (pl.col("intron_end").cast(pl.Int32) - 1).alias("intron_end"),
            )
        else:
            df = df.with_columns(
                pl.col("intron_start").cast(pl.Int32),
                pl.col("intron_end").cast(pl.Int32),
            )
    else:
        raise ValueError(
            f"Unsupported kind {kind!r}; expected 'sites', 'junctions', or 'deltas'."
        )

    normalized_meta = (
        metadata
        if metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY
        else SpliceMetadata(
            model_id=metadata.model_id,
            score_scale=metadata.score_scale,
            conditions=metadata.conditions,
            coord_space=metadata.coord_space,
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
            assembly=metadata.assembly,
            annotation_version=metadata.annotation_version,
        )
    )
    return _TabularSource(
        _metadata=normalized_meta,
        _table=df,
        _kind=kind,
        _is_sample_agnostic="sample" not in df.columns,
    )


@dataclass(frozen=True, slots=True)
class _ZarrSource:
    _metadata: SpliceMetadata
    _group: Any
    _channels: tuple[str, ...]
    _is_sample_agnostic: bool
    _sample_names: tuple[str, ...] | None = None

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def is_sample_agnostic(self) -> bool:
        return self._is_sample_agnostic

    def fetch(
        self,
        regions: NDArray[np.int32],
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        del contig_names
        if conditions is not None:
            cond_idxs = [self._metadata.conditions.index(c) for c in conditions]
            active_conds = tuple(conditions)
        else:
            cond_idxs = list(range(len(self._metadata.conditions)))
            active_conds = self._metadata.conditions

        meta = (
            self._metadata
            if active_conds == self._metadata.conditions
            else SpliceMetadata(
                model_id=self._metadata.model_id,
                score_scale=self._metadata.score_scale,
                conditions=active_conds,
                coord_space=self._metadata.coord_space,
                site_anchor=self._metadata.site_anchor,
                assembly=self._metadata.assembly,
                annotation_version=self._metadata.annotation_version,
            )
        )

        positions = (
            np.asarray(self._group["positions"][:], dtype=np.int32)
            if "positions" in self._group
            else None
        )

        ref_shape = self._group[self._channels[0]].shape
        n_regions = regions.shape[0]
        preds: list[SplicePrediction] = []
        if self._is_sample_agnostic:
            if len(ref_shape) != 3:
                raise ValueError(
                    f"Sample-agnostic Zarr channel {self._channels[0]!r} must have "
                    f"shape (B, C, L), got {ref_shape}."
                )
            if n_regions > ref_shape[0]:
                raise ValueError(
                    f"Requested {n_regions} region(s) but Zarr store only has "
                    f"{ref_shape[0]}."
                )
            for r in range(n_regions):
                kwargs: dict[str, Any] = {}
                for ch in self._channels:
                    arr = np.asarray(self._group[ch][r, cond_idxs, :], dtype=np.float32)
                    kwargs[ch] = arr
                if positions is not None:
                    kwargs["positions"] = positions
                preds.append(
                    SplicePrediction(metadata=meta, sites=SiteSignals(**kwargs))
                )
        else:
            if len(ref_shape) != 5:
                raise ValueError(
                    f"Per-sample Zarr channel {self._channels[0]!r} must have "
                    f"shape (B, S, P, C, L), got {ref_shape}."
                )
            if n_regions > ref_shape[0]:
                raise ValueError(
                    f"Requested {n_regions} region(s) but Zarr store only has "
                    f"{ref_shape[0]}."
                )
            if ploidy > ref_shape[2]:
                raise ValueError(
                    f"Requested ploidy={ploidy} but Zarr store only has "
                    f"ploidy={ref_shape[2]}."
                )
            if self._sample_names is not None:
                sample_to_idx = {s: idx for idx, s in enumerate(self._sample_names)}
                sample_idxs: list[int] = []
                for s in samples:
                    if s not in sample_to_idx:
                        raise ValueError(
                            f"Sample {s!r} not found in Zarr store samples attr."
                        )
                    sample_idxs.append(sample_to_idx[s])
            else:
                if len(samples) > ref_shape[1]:
                    raise ValueError(
                        f"Requested {len(samples)} sample(s) but Zarr store only has "
                        f"{ref_shape[1]}."
                    )
                sample_idxs = list(range(len(samples)))
            for r in range(n_regions):
                for s_idx in sample_idxs:
                    for p in range(ploidy):
                        kwargs = {}
                        for ch in self._channels:
                            arr = np.asarray(
                                self._group[ch][r, s_idx, p, cond_idxs, :],
                                dtype=np.float32,
                            )
                            kwargs[ch] = arr
                        if positions is not None:
                            kwargs["positions"] = positions
                        preds.append(
                            SplicePrediction(metadata=meta, sites=SiteSignals(**kwargs))
                        )
        return preds


@dataclass(frozen=True, slots=True)
class _ColumnarZarrSource:
    """Reader for columnar Zarr groups produced by ``predict_splicing(..., format='zarr')``."""

    _metadata: SpliceMetadata
    _deltas: pl.DataFrame | None
    _sites: pl.DataFrame | None
    _junctions: pl.DataFrame | None
    _is_sample_agnostic: bool

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def is_sample_agnostic(self) -> bool:
        return self._is_sample_agnostic

    def _slice_cell(
        self,
        df: pl.DataFrame | None,
        region_pos: int,
        chrom: str,
        start: int,
        end: int,
        sample: str | None,
        ploid: int | None,
        conditions: Sequence[str] | None,
        *,
        is_junction: bool,
    ) -> pl.DataFrame | None:
        if df is None:
            return None
        if self._metadata.coord_space == "haplotype":
            if "region_start" in df.columns and "region_end" in df.columns:
                mask = (
                    (pl.col("chrom") == chrom)
                    & (pl.col("region_start") == start)
                    & (pl.col("region_end") == end)
                )
            elif "region_idx" in df.columns:
                mask = (pl.col("chrom") == chrom) & (pl.col("region_idx") == region_pos)
            else:
                mask = pl.col("chrom") == chrom
        elif is_junction:
            mask = (
                (pl.col("chrom") == chrom)
                & (pl.col("intron_start") >= start)
                & (pl.col("intron_end") <= end)
            )
        else:
            mask = (
                (pl.col("chrom") == chrom)
                & (pl.col("pos") >= start)
                & (pl.col("pos") < end)
            )
        if sample is not None and "sample" in df.columns:
            mask = mask & (pl.col("sample") == sample)
        if ploid is not None and "ploid" in df.columns:
            mask = mask & (pl.col("ploid") == ploid)
        if conditions is not None and "condition" in df.columns:
            mask = mask & pl.col("condition").is_in(list(conditions))
        return df.filter(mask)

    def fetch(
        self,
        regions: NDArray[np.int32],
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        active_conditions = (
            tuple(conditions) if conditions is not None else self._metadata.conditions
        )
        meta = (
            self._metadata
            if active_conditions == self._metadata.conditions
            else SpliceMetadata(
                model_id=self._metadata.model_id,
                score_scale=self._metadata.score_scale,
                conditions=active_conditions,
                coord_space=self._metadata.coord_space,
                site_anchor=self._metadata.site_anchor,
                assembly=self._metadata.assembly,
                annotation_version=self._metadata.annotation_version,
            )
        )

        preds: list[SplicePrediction] = []
        for i in range(regions.shape[0]):
            contig_idx = int(regions[i, 0])
            start = int(regions[i, 1])
            end = int(regions[i, 2])
            chrom = contig_names[contig_idx]
            if self._is_sample_agnostic:
                s_sub = self._slice_cell(
                    self._sites,
                    i,
                    chrom,
                    start,
                    end,
                    None,
                    None,
                    conditions,
                    is_junction=False,
                )
                j_sub = self._slice_cell(
                    self._junctions,
                    i,
                    chrom,
                    start,
                    end,
                    None,
                    None,
                    conditions,
                    is_junction=True,
                )
                d_sub = self._slice_cell(
                    self._deltas,
                    i,
                    chrom,
                    start,
                    end,
                    None,
                    None,
                    conditions,
                    is_junction=False,
                )
                preds.append(
                    SplicePrediction(
                        metadata=meta,
                        sites=(
                            _build_site_signals(s_sub, active_conditions)
                            if s_sub is not None
                            else None
                        ),
                        junctions=(
                            _build_junction_edges(j_sub, active_conditions)
                            if j_sub is not None
                            else None
                        ),
                        deltas=VariantDeltas(d_sub) if d_sub is not None else None,
                    )
                )
            else:
                for sample in samples:
                    for p in range(ploidy):
                        s_sub = self._slice_cell(
                            self._sites,
                            i,
                            chrom,
                            start,
                            end,
                            sample,
                            p,
                            conditions,
                            is_junction=False,
                        )
                        j_sub = self._slice_cell(
                            self._junctions,
                            i,
                            chrom,
                            start,
                            end,
                            sample,
                            p,
                            conditions,
                            is_junction=True,
                        )
                        d_sub = self._slice_cell(
                            self._deltas,
                            i,
                            chrom,
                            start,
                            end,
                            sample,
                            p,
                            conditions,
                            is_junction=False,
                        )
                        preds.append(
                            SplicePrediction(
                                metadata=meta,
                                sites=(
                                    _build_site_signals(s_sub, active_conditions)
                                    if s_sub is not None
                                    else None
                                ),
                                junctions=(
                                    _build_junction_edges(j_sub, active_conditions)
                                    if j_sub is not None
                                    else None
                                ),
                                deltas=(
                                    VariantDeltas(d_sub) if d_sub is not None else None
                                ),
                            )
                        )
        return preds


def _read_zarr_subgroup_df(grp: Any) -> pl.DataFrame:
    cols: dict[str, pl.Series] = {}
    for key in grp.keys():
        arr = np.asarray(grp[key][:])
        if arr.dtype.kind in ("U", "S", "O"):
            cols[key] = pl.Series(
                key,
                [
                    v.decode("utf-8", errors="replace")
                    if isinstance(v, bytes)
                    else str(v)
                    for v in arr.tolist()
                ],
                dtype=pl.String,
            )
        else:
            cols[key] = pl.Series(key, arr)
    return pl.DataFrame(cols)


def from_zarr(path: str | Path) -> SplicePredictionSource:
    """Open a Zarr group containing splicing predictions.

    Supports both:
    - Dense channel-array layout with arrays named from
      ``("donor", "acceptor", "splice_any", "donor_usage", "acceptor_usage",
      "intron_retention")`` shaped ``(B, S, P, C, L)`` (or ``(B, C, L)`` when
      ``group.attrs["is_sample_agnostic"]`` is ``True``).
    - Columnar layout written by :func:`predict_splicing` with subgroups
      ``deltas``, ``sites``, and/or ``junctions``.
    """
    try:
        import zarr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "from_zarr requires the optional dependency 'zarr'. "
            "Install it with `pip install zarr`."
        ) from exc

    grp = zarr.open_group(str(path), mode="r")
    if "metadata" not in grp.attrs:
        raise ValueError(f"Zarr group at {path} is missing 'metadata' attr.")

    raw_meta = grp.attrs["metadata"]
    if isinstance(raw_meta, str):
        raw_meta = json.loads(raw_meta)
    metadata = SpliceMetadata(
        model_id=str(raw_meta["model_id"]),
        score_scale=ScoreScale(raw_meta["score_scale"]),
        conditions=tuple(str(c) for c in raw_meta.get("conditions", ("agnostic",))),
        coord_space=raw_meta.get("coord_space", "haplotype"),
        site_anchor=SiteAnchor(raw_meta.get("site_anchor", "exonic_boundary")),
        assembly=raw_meta.get("assembly"),
        annotation_version=raw_meta.get("annotation_version"),
    )
    if metadata.site_anchor is SiteAnchor.INTRONIC_BOUNDARY:
        raise ValueError(
            f"Zarr group at {path} declares site_anchor='intronic_boundary'; "
            "convert arrays to canonical SiteAnchor.EXONIC_BOUNDARY before storing."
        )
    channels = tuple(ch for ch in _SITE_SIGNAL_COLUMNS if ch in grp)
    if channels:
        is_sample_agnostic = bool(grp.attrs.get("is_sample_agnostic", False))
        sample_names = (
            tuple(str(s) for s in grp.attrs["samples"])
            if "samples" in grp.attrs
            else None
        )
        return _ZarrSource(
            _metadata=metadata,
            _group=grp,
            _channels=channels,
            _is_sample_agnostic=is_sample_agnostic,
            _sample_names=sample_names,
        )

    deltas_df = _read_zarr_subgroup_df(grp["deltas"]) if "deltas" in grp else None
    sites_df = _read_zarr_subgroup_df(grp["sites"]) if "sites" in grp else None
    jxn_df = _read_zarr_subgroup_df(grp["junctions"]) if "junctions" in grp else None
    if deltas_df is None and sites_df is None and jxn_df is None:
        raise ValueError(
            f"Zarr group at {path} contains no recognized site signal arrays "
            "or columnar ('deltas', 'sites', 'junctions') subgroups."
        )
    has_sample = any(
        df is not None and "sample" in df.columns
        for df in (deltas_df, sites_df, jxn_df)
    )
    is_sample_agnostic = bool(grp.attrs.get("is_sample_agnostic", not has_sample))
    return _ColumnarZarrSource(
        _metadata=metadata,
        _deltas=deltas_df,
        _sites=sites_df,
        _junctions=jxn_df,
        _is_sample_agnostic=is_sample_agnostic,
    )


__all__: list[Any] = [
    "from_spliceai2_tsv",
    "from_table",
    "from_vcf",
    "from_zarr",
]
