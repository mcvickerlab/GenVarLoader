from __future__ import annotations

from dataclasses import dataclass, field

import numba as nb
import numpy as np
import polars as pl
from hirola import HashTable
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._dataset._indexing import s2i
from .._types import Idx, StrIdx

__all__ = ["AltSpliceMap", "lift_ref_to_hap"]


@nb.njit(cache=True)
def _compute_hap_len(
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    tx_start: int,
    tx_end: int,
) -> int:
    hap_len = tx_end - tx_start
    max_del_end = tx_start
    n_vars = var_starts.shape[0]
    for i in range(n_vars):
        il = int(var_ilens[i])
        if il == 0:
            continue
        s = int(var_starts[i])
        if il > 0:
            if tx_start <= s < tx_end:
                hap_len += il
        else:
            d_start = s + 1
            d_end = s + 1 - il
            if d_end <= tx_start or d_start >= tx_end:
                continue
            if d_start < tx_start:
                d_start = tx_start
            if d_end > tx_end:
                d_end = tx_end
            eff_start = d_start if d_start > max_del_end else max_del_end
            if d_end > eff_start:
                hap_len -= d_end - eff_start
                max_del_end = d_end
    return hap_len


@nb.njit(cache=True)
def _lift_sorted_kernel(
    ref_positions: NDArray[np.int32],
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    tx_start: int,
    tx_end: int,
    reverse: bool,
) -> NDArray[np.int32]:
    n_q = ref_positions.shape[0]
    out = np.empty(n_q, dtype=np.int32)
    if n_q == 0:
        return out

    hap_len = _compute_hap_len(var_starts, var_ilens, tx_start, tx_end)
    n_vars = var_starts.shape[0]
    v = 0
    cum_ilen = 0
    max_del_end = tx_start

    for q in range(n_q):
        p = int(ref_positions[q])
        if p < tx_start or p >= tx_end:
            out[q] = -1
            continue

        is_deleted = False
        while v < n_vars:
            il = int(var_ilens[v])
            if il == 0:
                v += 1
                continue
            s = int(var_starts[v])
            if il > 0:
                if s < tx_start or s >= tx_end:
                    v += 1
                    continue
                if s < p:
                    cum_ilen += il
                    v += 1
                else:
                    break
            else:
                d_start = s + 1
                d_end = s + 1 - il
                if d_end <= tx_start or d_start >= tx_end:
                    v += 1
                    continue
                if d_start < tx_start:
                    d_start = tx_start
                if d_end > tx_end:
                    d_end = tx_end
                if d_start <= p:
                    if p < d_end:
                        is_deleted = True
                        break
                    eff_start = d_start if d_start > max_del_end else max_del_end
                    if d_end > eff_start:
                        cum_ilen -= d_end - eff_start
                        max_del_end = d_end
                    v += 1
                else:
                    break

        if is_deleted:
            out[q] = -1
            continue

        pos = (p - tx_start) + cum_ilen
        if pos < 0 or pos >= hap_len:
            out[q] = -1
        elif reverse:
            out[q] = np.int32(hap_len - 1 - pos)
        else:
            out[q] = np.int32(pos)

    return out


@nb.njit(cache=True)
def _is_sorted_int32(arr: NDArray[np.int32]) -> bool:
    for i in range(arr.shape[0] - 1):
        if arr[i] > arr[i + 1]:
            return False
    return True


def lift_ref_to_hap(
    ref_positions: NDArray[np.int32],
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    tx_start: int,
    tx_end: int,
    *,
    reverse: bool = False,
) -> NDArray[np.int32]:
    """Lift 0-based reference coordinates into haplotype-local coordinates.

    Uses VCF-normalized ``(var_starts, var_ilens)`` semantics:
      - ``ilen == 0`` (SNP/MNV): no coordinate shift.
      - ``ilen > 0`` (insertion): inserts ``ilen`` bases after anchor ``start``;
        anchor maps to the first ALT base, positions ``> start`` shift by ``+ilen``.
      - ``ilen < 0`` (deletion): deletes ``[start + 1, start + 1 - ilen)``;
        deleted positions map strictly to ``-1``, downstream positions shift by ``ilen``.

    Positions outside ``[tx_start, tx_end)`` or deleted by a variant return ``-1``.
    When ``reverse=True``, valid positions are flipped to ``hap_len - 1 - pos``.
    """
    pos_arr = (
        ref_positions
        if isinstance(ref_positions, np.ndarray) and ref_positions.dtype == np.int32
        else np.asarray(ref_positions, dtype=np.int32)
    )
    vs = (
        var_starts
        if isinstance(var_starts, np.ndarray) and var_starts.dtype == np.int32
        else np.asarray(var_starts, dtype=np.int32)
    )
    vi = (
        var_ilens
        if isinstance(var_ilens, np.ndarray) and var_ilens.dtype == np.int32
        else np.asarray(var_ilens, dtype=np.int32)
    )
    if vs.shape != vi.shape:
        raise ValueError(
            f"var_starts and var_ilens must have matching shapes, got {vs.shape} and {vi.shape}."
        )
    if vs.shape[0] > 1 and not _is_sorted_int32(vs):
        v_order = np.argsort(vs, kind="mergesort")
        vs = vs[v_order]
        vi = vi[v_order]

    if pos_arr.shape[0] > 1 and not _is_sorted_int32(pos_arr):
        q_order = np.argsort(pos_arr, kind="mergesort")
        lifted_sorted = _lift_sorted_kernel(
            pos_arr[q_order], vs, vi, int(tx_start), int(tx_end), reverse
        )
        out = np.empty_like(lifted_sorted)
        out[q_order] = lifted_sorted
        return out

    return _lift_sorted_kernel(pos_arr, vs, vi, int(tx_start), int(tx_end), reverse)


def _encode_strands(values: pl.Series) -> NDArray[np.int8]:
    if values.dtype.is_numeric():
        cond_pos = values == 1
        cond_neg = values == -1
    else:
        str_vals = values.cast(pl.Utf8)
        cond_pos = str_vals == "+"
        cond_neg = str_vals == "-"
    return (
        pl.select(
            pl.when(cond_pos)
            .then(pl.lit(1, dtype=pl.Int8))
            .when(cond_neg)
            .then(pl.lit(-1, dtype=pl.Int8))
            .otherwise(pl.lit(0, dtype=pl.Int8))
            .alias("s")
        )["s"]
        .to_numpy()
        .astype(np.int8, copy=False)
    )


def _normalize_local_idx(
    r_idx_raw: Idx, n_items: int
) -> tuple[NDArray[np.intp], tuple[int, ...] | None, bool]:
    out_reshape: tuple[int, ...] | None = None
    squeeze = False

    if isinstance(r_idx_raw, (int, np.integer)):
        squeeze = True
        local = np.atleast_1d(np.asarray(r_idx_raw, dtype=np.intp))
    elif isinstance(r_idx_raw, slice):
        local = np.arange(n_items, dtype=np.intp)[r_idx_raw]
    else:
        arr = np.asarray(r_idx_raw)
        if arr.dtype == np.bool_:
            if arr.ndim != 1 or arr.shape[0] != n_items:
                raise IndexError(
                    f"Boolean mask must be 1-D of length {n_items}, got shape {arr.shape}."
                )
            local = np.flatnonzero(arr).astype(np.intp)
        else:
            if arr.ndim > 1:
                out_reshape = arr.shape
            local = arr.ravel().astype(np.intp)

    return local, out_reshape, squeeze


def _build_name_table(names: NDArray[np.str_]) -> HashTable:
    table = HashTable(max=max(len(names) * 2, 1), dtype=names.dtype)  # type: ignore[bad-argument-type]  # hirola HashTable.max typed as numpy.Number but accepts int
    if len(names) > 0:
        table.add(names)
    return table


def _check_required_cols(df: pl.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


@dataclass(frozen=True, slots=True)
class AltSpliceMap:
    """One-to-many mapping from transcripts to containing rows in ``region_bed``."""

    names: HashTable
    transcript_ids: NDArray[np.str_]
    tx_to_region: NDArray[np.intp]
    tx_spans: NDArray[np.int32]
    tx_strands: NDArray[np.int8]
    ref_exon_starts: Ragged[np.int32]
    ref_exon_ends: Ragged[np.int32]
    row_subset_idxs: NDArray[np.intp] | None = None
    _full: AltSpliceMap | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_gtf_bed(
        cls,
        gtf_bed: pl.DataFrame,
        region_bed: pl.DataFrame,
        *,
        transcript_col: str = "transcript_id",
        exon_order_col: str = "exon_number",
        region_id_col: str | None = None,
    ) -> AltSpliceMap:
        """Build an ``AltSpliceMap`` from an exon-level BED and a containing region BED.

        Each transcript is mapped to the first row in ``region_bed`` on the same contig
        that fully contains ``[tx_start, tx_end)`` (or matched by ``region_id_col`` when
        provided). Raises ``ValueError`` if any transcript has no containing region row.
        """
        req_gtf = {"chrom", "chromStart", "chromEnd", transcript_col}
        if region_id_col is not None:
            req_gtf.add(region_id_col)
        _check_required_cols(gtf_bed, req_gtf, "gtf_bed")

        req_reg = {"chrom", "chromStart", "chromEnd"}
        if region_id_col is not None:
            req_reg.add(region_id_col)
        _check_required_cols(region_bed, req_reg, "region_bed")

        aggs: list[pl.Expr] = [
            pl.col("chrom").first().alias("_tx_chrom"),
            pl.col("chromStart").min().cast(pl.Int32).alias("_tx_start"),
            pl.col("chromEnd").max().cast(pl.Int32).alias("_tx_end"),
        ]
        if "strand" in gtf_bed.columns:
            aggs.append(pl.col("strand").first().alias("_tx_strand"))
        else:
            aggs.append(pl.lit(".").alias("_tx_strand"))

        if region_id_col is not None:
            aggs.append(pl.col(region_id_col).first().alias("_tx_region_id"))

        if exon_order_col in gtf_bed.columns:
            aggs.append(
                pl.col("chromStart")
                .sort_by(exon_order_col)
                .cast(pl.Int32)
                .alias("_exon_starts")
            )
            aggs.append(
                pl.col("chromEnd")
                .sort_by(exon_order_col)
                .cast(pl.Int32)
                .alias("_exon_ends")
            )
        else:
            aggs.append(pl.col("chromStart").cast(pl.Int32).alias("_exon_starts"))
            aggs.append(pl.col("chromEnd").cast(pl.Int32).alias("_exon_ends"))

        tx_df = (
            gtf_bed.group_by(transcript_col, maintain_order=True)
            .agg(aggs)
            .with_row_index("_tx_idx")
        )

        reg_df = region_bed.with_row_index("_reg_idx").select(
            pl.col("_reg_idx"),
            pl.col("chrom").alias("_reg_chrom"),
            pl.col("chromStart").cast(pl.Int32).alias("_reg_start"),
            pl.col("chromEnd").cast(pl.Int32).alias("_reg_end"),
            *(
                [pl.col(region_id_col).alias("_reg_id")]
                if region_id_col is not None
                else []
            ),
        )

        if region_id_col is not None:
            matched = (
                tx_df.select(
                    "_tx_idx", "_tx_chrom", "_tx_start", "_tx_end", "_tx_region_id"
                )
                .join(
                    reg_df,
                    left_on="_tx_region_id",
                    right_on="_reg_id",
                    how="left",
                    maintain_order="left",
                )
                .filter(
                    pl.col("_reg_idx").is_not_null()
                    & (pl.col("_reg_chrom") == pl.col("_tx_chrom"))
                    & (pl.col("_reg_start") <= pl.col("_tx_start"))
                    & (pl.col("_tx_end") <= pl.col("_reg_end"))
                )
                .group_by("_tx_idx", maintain_order=True)
                .agg(pl.col("_reg_idx").min())
            )
        else:
            matched = (
                tx_df.select("_tx_idx", "_tx_chrom", "_tx_start", "_tx_end")
                .join(
                    reg_df,
                    left_on="_tx_chrom",
                    right_on="_reg_chrom",
                    how="left",
                    maintain_order="left",
                )
                .filter(
                    pl.col("_reg_idx").is_not_null()
                    & (pl.col("_reg_start") <= pl.col("_tx_start"))
                    & (pl.col("_tx_end") <= pl.col("_reg_end"))
                )
                .group_by("_tx_idx", maintain_order=True)
                .agg(pl.col("_reg_idx").min())
            )

        resolved = tx_df.select("_tx_idx", transcript_col).join(
            matched, on="_tx_idx", how="left", maintain_order="left"
        )
        missing_tx = resolved.filter(pl.col("_reg_idx").is_null())[
            transcript_col
        ].to_list()
        if missing_tx:
            raise ValueError(
                f"Transcripts not contained in any region_bed row: {missing_tx}"
            )

        transcript_ids = tx_df[transcript_col].to_numpy().astype(np.str_)
        tx_to_region = resolved["_reg_idx"].to_numpy().astype(np.intp)
        tx_spans = np.column_stack(
            [
                tx_df["_tx_start"].to_numpy().astype(np.int32),
                tx_df["_tx_end"].to_numpy().astype(np.int32),
            ]
        )
        tx_strands = _encode_strands(tx_df["_tx_strand"])

        exon_lengths = tx_df["_exon_starts"].list.len().to_numpy()
        ref_exon_starts = Ragged.from_lengths(
            tx_df["_exon_starts"].explode().to_numpy().astype(np.int32), exon_lengths
        )
        ref_exon_ends = Ragged.from_lengths(
            tx_df["_exon_ends"].explode().to_numpy().astype(np.int32), exon_lengths
        )

        return cls(
            names=_build_name_table(transcript_ids),
            transcript_ids=transcript_ids,
            tx_to_region=tx_to_region,
            tx_spans=tx_spans,
            tx_strands=tx_strands,
            ref_exon_starts=ref_exon_starts,
            ref_exon_ends=ref_exon_ends,
            row_subset_idxs=None,
            _full=None,
        )

    @property
    def n_transcripts(self) -> int:
        return int(len(self.transcript_ids))

    @property
    def _r_idx(self) -> NDArray[np.intp]:
        if self.row_subset_idxs is None:
            return np.arange(self.n_transcripts, dtype=np.intp)
        return self.row_subset_idxs

    def row2idx(self, rows: StrIdx) -> Idx:
        """Convert transcript names (or already-int indices) to local int indices."""
        return s2i(rows, self.names)

    def subset_to(self, rows: StrIdx | None) -> AltSpliceMap:
        """Return a new ``AltSpliceMap`` restricted to the given transcripts."""
        if rows is None:
            return self
        local, _, _ = _normalize_local_idx(self.row2idx(rows), self.n_transcripts)
        abs_idxs = self._r_idx[local]
        full_ref = self._full if self._full is not None else self
        sub_ids = full_ref.transcript_ids[abs_idxs]
        return AltSpliceMap(
            names=_build_name_table(sub_ids),
            transcript_ids=sub_ids,
            tx_to_region=full_ref.tx_to_region[abs_idxs],
            tx_spans=full_ref.tx_spans[abs_idxs],
            tx_strands=full_ref.tx_strands[abs_idxs],
            ref_exon_starts=full_ref.ref_exon_starts[abs_idxs],
            ref_exon_ends=full_ref.ref_exon_ends[abs_idxs],
            row_subset_idxs=abs_idxs,
            _full=full_ref,
        )

    def to_full(self) -> AltSpliceMap:
        """Reset to the un-subsetted ``AltSpliceMap``."""
        return self._full if self._full is not None else self

    def parse_rows(
        self, rows: Idx | StrIdx
    ) -> tuple[NDArray[np.intp], tuple[int, ...] | None, bool]:
        """Parse a transcript index into full transcript indices, reshape, and squeeze flag."""
        local, out_reshape, squeeze = _normalize_local_idx(
            self.row2idx(rows), self.n_transcripts
        )
        abs_idx = self._r_idx[local]
        return abs_idx, out_reshape, squeeze
