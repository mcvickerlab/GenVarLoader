from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ._ir import REQUIRED_DELTA_COLUMNS, SpliceMetadata, SplicePrediction
from ._protocols import SplicePredictor

if TYPE_CHECKING:
    from .._dataset._impl import Dataset


_EMPTY_MATERIALIZED_DELTA_SCHEMA: dict[str, Any] = {
    "chrom": pl.String,
    "pos": pl.Int32,
    "ref": pl.String,
    "alt": pl.String,
    "strand": pl.String,
    "condition": pl.String,
    "event_type": pl.String,
    "delta_score": pl.Float32,
    "delta_pos": pl.Int32,
    "region_idx": pl.Int32,
    "sample": pl.String,
    "ploid": pl.Int32,
}


def _flatten_ragged_bytes(haps: Any) -> list[bytes]:
    """Flatten a ``Ragged[np.bytes_]`` batch into C-order ``list[bytes]``."""
    data = haps.data
    offsets = np.asarray(haps.offsets, dtype=np.int64)
    n_seqs = int(offsets.shape[0]) - 1
    out: list[bytes] = []
    for i in range(n_seqs):
        s = int(offsets[i])
        e = int(offsets[i + 1])
        out.append(bytes(data[s:e]))
    return out


def _sites_to_frame(
    pred: SplicePrediction,
    *,
    region_idx: int,
    sample: str,
    ploid: int,
    chrom: str,
    strand_str: str,
) -> pl.DataFrame | None:
    sites = pred.sites
    if sites is None:
        return None
    conds = pred.metadata.conditions
    n_cond = len(conds)
    first = next(
        arr
        for arr in (
            sites.donor,
            sites.acceptor,
            sites.splice_any,
            sites.donor_usage,
            sites.acceptor_usage,
            sites.intron_retention,
        )
        if arr is not None
    )
    seq_len = int(first.shape[1])
    if sites.positions is not None:
        pos_arr = np.asarray(sites.positions, dtype=np.int32)
    else:
        pos_arr = np.arange(seq_len, dtype=np.int32)

    cols: dict[str, pl.Series] = {
        "region_idx": pl.Series(
            np.full(n_cond * seq_len, region_idx, dtype=np.int32), dtype=pl.Int32
        ),
        "sample": pl.Series([sample] * (n_cond * seq_len), dtype=pl.String),
        "ploid": pl.Series(
            np.full(n_cond * seq_len, ploid, dtype=np.int32), dtype=pl.Int32
        ),
        "chrom": pl.Series([chrom] * (n_cond * seq_len), dtype=pl.String),
        "pos": pl.Series(np.tile(pos_arr, n_cond), dtype=pl.Int32),
        "strand": pl.Series([strand_str] * (n_cond * seq_len), dtype=pl.String),
        "condition": pl.Series(
            [c for c in conds for _ in range(seq_len)], dtype=pl.String
        ),
    }
    for name in (
        "donor",
        "acceptor",
        "splice_any",
        "donor_usage",
        "acceptor_usage",
        "intron_retention",
    ):
        arr = getattr(sites, name)
        if arr is not None:
            cols[name] = pl.Series(
                np.asarray(arr, dtype=np.float32).reshape(-1), dtype=pl.Float32
            )
    return pl.DataFrame(cols)


def _write_zarr(
    out_path: Path,
    metadata: SpliceMetadata,
    delta_frames: list[pl.DataFrame],
    site_frames: list[pl.DataFrame],
) -> None:
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(
            "Writing format='zarr' requires the optional 'zarr' package. "
            "Install it (e.g. `pip install zarr`) or use format='parquet'."
        ) from exc

    root = zarr.open_group(str(out_path), mode="w")
    root.attrs["metadata"] = json.dumps(
        {
            "model_id": metadata.model_id,
            "score_scale": metadata.score_scale.value,
            "conditions": list(metadata.conditions),
            "coord_space": metadata.coord_space,
            "site_anchor": metadata.site_anchor.value,
            "assembly": metadata.assembly,
            "annotation_version": metadata.annotation_version,
        }
    )

    if delta_frames:
        df = pl.concat(delta_frames, how="vertical")
        grp = root.create_group("deltas")
        for col in df.columns:
            series = df[col]
            if series.dtype == pl.String:
                grp.create_dataset(
                    col,
                    data=np.asarray(series.to_list(), dtype=object),
                    object_codec=None,
                )
            else:
                grp.create_dataset(col, data=series.to_numpy())

    if site_frames:
        df = pl.concat(site_frames, how="vertical")
        grp = root.create_group("sites")
        for col in df.columns:
            series = df[col]
            if series.dtype == pl.String:
                grp.create_dataset(
                    col,
                    data=np.asarray(series.to_list(), dtype=object),
                    object_codec=None,
                )
            else:
                grp.create_dataset(col, data=series.to_numpy())


def predict_splicing(
    ds: Dataset,
    predictor: SplicePredictor,
    out_path: str | Path,
    *,
    format: Literal["parquet", "zarr"] = "parquet",
    batch_size: int = 32,
    conditions: Sequence[str] | None = None,
) -> Path:
    """Run a :class:`SplicePredictor` over an unspliced :class:`Dataset` and persist outputs.

    Args:
        ds: Unspliced ``Dataset`` with a reference / haplotype source.
        predictor: Sequence-native :class:`SplicePredictor`.
        out_path: Output Parquet file or Zarr store directory.
        format: ``"parquet"`` or ``"zarr"``.
        batch_size: Number of regions per prediction batch.
        conditions: Optional subset/ordering of predictor conditions.

    Returns:
        Resolved output :class:`Path`.
    """
    if format not in ("parquet", "zarr"):
        raise ValueError(
            f"Unsupported format {format!r}. Expected 'parquet' or 'zarr'."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if ds.is_spliced:
        raise ValueError("predict_splicing requires an unspliced Dataset.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    work_ds = ds.with_seqs("haplotypes").with_len("ragged")
    regions_df = work_ds.regions
    n_regions = int(work_ds.n_regions)
    samples = list(work_ds.samples)
    n_samples = len(samples)
    ploidy = int(work_ds.ploidy or 1)
    chroms = regions_df["chrom"].to_list()
    if "strand" in regions_df.columns:
        strand_strs = [str(s) for s in regions_df["strand"].to_list()]
        strand_vals: NDArray[np.int8] = np.array(
            [-1 if s == "-" else 1 for s in strand_strs], dtype=np.int8
        )
    else:
        strand_strs = ["+"] * n_regions
        strand_vals = np.ones(n_regions, dtype=np.int8)

    delta_frames: list[pl.DataFrame] = []
    site_frames: list[pl.DataFrame] = []
    last_meta = predictor.metadata

    for r_start in range(0, n_regions, batch_size):
        r_end = min(r_start + batch_size, n_regions)
        batch_haps = work_ds[r_start:r_end, :]
        flat_seqs = _flatten_ragged_bytes(batch_haps)
        batch_strands = np.repeat(
            strand_vals[r_start:r_end], n_samples * ploidy
        ).astype(np.int8)
        preds = predictor.predict(flat_seqs, batch_strands, conditions=conditions)
        expected = (r_end - r_start) * n_samples * ploidy
        if len(preds) != expected:
            raise ValueError(
                f"Predictor returned {len(preds)} predictions, expected {expected}."
            )

        for local_r in range(r_end - r_start):
            global_r = r_start + local_r
            chrom = chroms[global_r]
            strand_str = strand_strs[global_r]
            for s_idx, sample in enumerate(samples):
                for p_idx in range(ploidy):
                    flat_idx = (local_r * n_samples + s_idx) * ploidy + p_idx
                    pred = preds[flat_idx]
                    last_meta = pred.metadata
                    if pred.deltas is not None and pred.deltas.table.height > 0:
                        df = pred.deltas.table
                        h = df.height
                        delta_frames.append(
                            df.with_columns(
                                pl.Series(
                                    "region_idx",
                                    np.full(h, global_r, dtype=np.int32),
                                    dtype=pl.Int32,
                                ),
                                pl.Series("sample", [sample] * h, dtype=pl.String),
                                pl.Series(
                                    "ploid",
                                    np.full(h, p_idx, dtype=np.int32),
                                    dtype=pl.Int32,
                                ),
                            )
                        )
                    if pred.sites is not None:
                        s_df = _sites_to_frame(
                            pred,
                            region_idx=global_r,
                            sample=sample,
                            ploid=p_idx,
                            chrom=chrom,
                            strand_str=strand_str,
                        )
                        if s_df is not None and s_df.height > 0:
                            site_frames.append(s_df)

    if format == "parquet":
        if delta_frames:
            out_df = pl.concat(delta_frames, how="vertical")
        elif site_frames:
            out_df = pl.concat(site_frames, how="vertical")
        else:
            out_df = pl.DataFrame(schema=_EMPTY_MATERIALIZED_DELTA_SCHEMA)
        out_df.write_parquet(out)
    else:
        _write_zarr(out, last_meta, delta_frames, site_frames)

    return out


__all__ = ["REQUIRED_DELTA_COLUMNS", "predict_splicing"]
