from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import replace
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
    region_start: int,
    region_end: int,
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
        "region_start": pl.Series(
            np.full(n_cond * seq_len, region_start, dtype=np.int32), dtype=pl.Int32
        ),
        "region_end": pl.Series(
            np.full(n_cond * seq_len, region_end, dtype=np.int32), dtype=pl.Int32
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


_RC_TABLE = bytes.maketrans(
    b"ACGTNacgtn",
    b"TGCANtgcan",
)


def _revcomp_bytes(seq: bytes) -> bytes:
    return seq.translate(_RC_TABLE)[::-1]


def _extract_flank(reference: Any, chrom: str, start: int, end: int) -> bytes:
    """Extract ``[start, end)`` from ``reference``, N-padding outside contig bounds."""
    length = end - start
    if length <= 0:
        return b""
    if reference is None:
        return b"N" * length
    ref_contigs = list(reference.contigs)
    if chrom in ref_contigs:
        ci = ref_contigs.index(chrom)
    else:
        norm = reference.c_map.norm(chrom)
        if norm is not None and norm in ref_contigs:
            ci = ref_contigs.index(norm)
        else:
            return b"N" * length
    c_start = int(reference.offsets[ci])
    c_end = int(reference.offsets[ci + 1])
    c_len = c_end - c_start
    clamped_s = max(0, min(start, c_len))
    clamped_e = max(0, min(end, c_len))
    left_pad = max(0, clamped_s - start)
    right_pad = max(0, end - clamped_e)
    core = bytes(reference.reference[c_start + clamped_s : c_start + clamped_e])
    return (b"N" * left_pad) + core + (b"N" * right_pad)


def _pad_with_flanks(
    seqs: list[bytes],
    *,
    chroms: Sequence[str],
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    strand_vals: NDArray[np.int8],
    n_samples: int,
    ploidy: int,
    flank: int,
    reference: Any,
    rc_neg: bool,
) -> list[bytes]:
    if flank <= 0:
        return seqs
    per_hap = n_samples * ploidy
    out: list[bytes] = []
    for local_r, chrom in enumerate(chroms):
        reg_s = int(starts[local_r])
        reg_e = int(ends[local_r])
        left_f = _extract_flank(reference, chrom, reg_s - flank, reg_s)
        right_f = _extract_flank(reference, chrom, reg_e, reg_e + flank)
        if rc_neg and int(strand_vals[local_r]) == -1:
            left_f, right_f = _revcomp_bytes(right_f), _revcomp_bytes(left_f)
        base = local_r * per_hap
        for offset in range(per_hap):
            out.append(left_f + seqs[base + offset] + right_f)
    return out


def _junctions_to_frame(
    pred: SplicePrediction,
    *,
    region_idx: int,
    region_start: int,
    region_end: int,
    sample: str,
    ploid: int,
    chrom: str,
    strand_str: str,
) -> pl.DataFrame | None:
    jxn = pred.junctions
    if jxn is None or jxn.intron_starts.size == 0:
        return None
    conds = pred.metadata.conditions
    n_cond = len(conds)
    n_edges = int(jxn.intron_starts.shape[0])
    total = n_cond * n_edges
    return pl.DataFrame(
        {
            "region_idx": pl.Series(
                np.full(total, region_idx, dtype=np.int32), dtype=pl.Int32
            ),
            "region_start": pl.Series(
                np.full(total, region_start, dtype=np.int32), dtype=pl.Int32
            ),
            "region_end": pl.Series(
                np.full(total, region_end, dtype=np.int32), dtype=pl.Int32
            ),
            "sample": pl.Series([sample] * total, dtype=pl.String),
            "ploid": pl.Series(np.full(total, ploid, dtype=np.int32), dtype=pl.Int32),
            "chrom": pl.Series([chrom] * total, dtype=pl.String),
            "intron_start": pl.Series(
                np.tile(np.asarray(jxn.intron_starts, dtype=np.int32), n_cond),
                dtype=pl.Int32,
            ),
            "intron_end": pl.Series(
                np.tile(np.asarray(jxn.intron_ends, dtype=np.int32), n_cond),
                dtype=pl.Int32,
            ),
            "strand": pl.Series([strand_str] * total, dtype=pl.String),
            "condition": pl.Series(
                [c for c in conds for _ in range(n_edges)], dtype=pl.String
            ),
            "score": pl.Series(
                np.asarray(jxn.scores, dtype=np.float32).reshape(-1),
                dtype=pl.Float32,
            ),
        }
    )


def _write_zarr(
    out_path: Path,
    metadata: SpliceMetadata,
    delta_frames: list[pl.DataFrame],
    site_frames: list[pl.DataFrame],
    junction_frames: list[pl.DataFrame],
) -> None:
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(
            "Writing format='zarr' requires the optional 'zarr' package. "
            "Install it (e.g. `pip install zarr`) or use format='parquet'."
        ) from exc

    root = zarr.open_group(str(out_path), mode="w")
    root.attrs["metadata"] = {
        "model_id": metadata.model_id,
        "score_scale": metadata.score_scale.value,
        "conditions": list(metadata.conditions),
        "coord_space": metadata.coord_space,
        "site_anchor": metadata.site_anchor.value,
        "assembly": metadata.assembly,
        "annotation_version": metadata.annotation_version,
    }

    for group_name, frames in (
        ("deltas", delta_frames),
        ("sites", site_frames),
        ("junctions", junction_frames),
    ):
        if not frames:
            continue
        df = pl.concat(frames, how="vertical")
        grp = root.create_group(group_name)
        for col in df.columns:
            series = df[col]
            if series.dtype == pl.String:
                values = series.to_list()
                arr = (
                    np.asarray(values, dtype=str) if values else np.empty(0, dtype="U1")
                )
                grp.create_dataset(col, data=arr)
            else:
                grp.create_dataset(col, data=series.to_numpy())


def predict_splicing(
    ds: Dataset,
    predictor: SplicePredictor,
    out_path: str | Path,
    *,
    format: Literal["parquet", "zarr", "gvlsplice"] = "parquet",
    batch_size: int = 32,
    conditions: Sequence[str] | None = None,
    min_score: float | None = None,
    zstd_level: int = 3,
) -> Path:
    """Run a :class:`SplicePredictor` over an unspliced :class:`Dataset` and persist outputs.

    Args:
        ds: Unspliced ``Dataset`` with a reference / haplotype source.
        predictor: Sequence-native :class:`SplicePredictor`.
        out_path: Output Parquet file, Zarr store directory, or ``.gvlsplice`` store directory.
        format: ``"parquet"``, ``"zarr"``, or ``"gvlsplice"``.
        batch_size: Number of regions per prediction batch.
        conditions: Optional subset/ordering of predictor conditions.
        min_score: Optional score threshold below which sparse values are omitted
            when writing ``format="gvlsplice"``.
        zstd_level: Zstandard compression level used when writing ``format="gvlsplice"``.

    Returns:
        Resolved output :class:`Path`.
    """
    if format not in ("parquet", "zarr", "gvlsplice"):
        raise ValueError(
            f"Unsupported format {format!r}. Expected 'parquet', 'zarr', or 'gvlsplice'."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if ds.is_spliced or ds._alt_splice is not None:
        raise ValueError("predict_splicing requires an unspliced Dataset.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    base_ds = ds.with_tracks(False) if ds.active_tracks is not None else ds
    work_ds = base_ds.with_seqs("haplotypes").with_len("ragged")
    regions_df = work_ds.regions
    n_regions = int(work_ds.n_regions)
    samples = list(work_ds.samples)
    n_samples = len(samples)
    ploidy = int(work_ds.ploidy or 1)
    chroms = regions_df["chrom"].to_list()
    starts = regions_df["chromStart"].to_numpy().astype(np.int64)
    ends = regions_df["chromEnd"].to_numpy().astype(np.int64)
    flank = int(predictor.context_flank)
    rc_neg = bool(work_ds.rc_neg)
    reference = work_ds.reference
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
    junction_frames: list[pl.DataFrame] = []
    last_meta = predictor.metadata
    if n_regions == 0 and conditions is not None:
        last_meta = replace(last_meta, conditions=tuple(conditions))

    unique_contigs: list[str] = []
    reg_c = np.empty(0, dtype=np.int32)
    gvl_writer: Any = None
    gvl_kind: Literal["sites", "junctions"] = "sites"
    gvl_channels: list[str] = []
    gvl_writer_cls: Any = None
    site_channel_names: tuple[str, ...] = ()

    if format == "gvlsplice":
        from ..genvarloader import GvlSpliceCellWriter
        from .adapters._gvlsplice import _SITE_CHANNELS

        gvl_writer_cls = GvlSpliceCellWriter
        site_channel_names = _SITE_CHANNELS
        if out.exists():
            if out.is_dir():
                shutil.rmtree(out)
            else:
                out.unlink()

        contig_map: dict[str, int] = {}
        reg_c = np.empty(n_regions, dtype=np.int32)
        for i, c in enumerate(chroms):
            cid = contig_map.get(c)
            if cid is None:
                cid = len(unique_contigs)
                contig_map[c] = cid
                unique_contigs.append(c)
            reg_c[i] = np.int32(cid)

    for r_start in range(0, n_regions, batch_size):
        r_end = min(r_start + batch_size, n_regions)
        batch_haps = work_ds[r_start:r_end, :]
        flat_seqs = _flatten_ragged_bytes(batch_haps)
        if flank > 0:
            flat_seqs = _pad_with_flanks(
                flat_seqs,
                chroms=chroms[r_start:r_end],
                starts=starts[r_start:r_end],
                ends=ends[r_start:r_end],
                strand_vals=strand_vals[r_start:r_end],
                n_samples=n_samples,
                ploidy=ploidy,
                flank=flank,
                reference=reference,
                rc_neg=rc_neg,
            )
        batch_strands = np.repeat(
            strand_vals[r_start:r_end], n_samples * ploidy
        ).astype(np.int8)
        preds = predictor.predict(flat_seqs, batch_strands, conditions=conditions)
        expected = (r_end - r_start) * n_samples * ploidy
        if len(preds) != expected:
            raise ValueError(
                f"Predictor returned {len(preds)} predictions, expected {expected}."
            )

        if format == "gvlsplice":
            if preds:
                last_meta = preds[-1].metadata
            if gvl_writer is None and preds:
                has_sites = any(p.sites is not None for p in preds)
                has_jxns = any(p.junctions is not None for p in preds)
                n_cond = len(last_meta.conditions)
                if has_jxns and not has_sites:
                    gvl_kind = "junctions"
                    gvl_channels = []
                    gvl_writer = gvl_writer_cls(
                        out,
                        n_cond=n_cond,
                        n_channels=0,
                        min_score=min_score,
                        zstd_level=zstd_level,
                    )
                else:
                    gvl_kind = "sites"
                    gvl_channels = [
                        ch
                        for ch in site_channel_names
                        if any(
                            p.sites is not None and getattr(p.sites, ch) is not None
                            for p in preds
                        )
                    ]
                    gvl_writer = gvl_writer_cls(
                        out,
                        n_cond=n_cond,
                        n_channels=len(gvl_channels),
                        min_score=min_score,
                        zstd_level=zstd_level,
                    )
                for r in range(n_regions):
                    gvl_writer.add_region(int(reg_c[r]), int(starts[r]), int(ends[r]))

            if gvl_writer is not None:
                n_cond = len(last_meta.conditions)
                if gvl_kind == "junctions":
                    empty_i32 = np.empty(0, dtype=np.int32)
                    empty_f32 = np.empty((n_cond, 0), dtype=np.float32)
                    for pred in preds:
                        jxn = pred.junctions
                        if jxn is None or jxn.intron_starts.size == 0:
                            gvl_writer.append_junction_cell(
                                empty_i32, empty_i32, empty_f32
                            )
                        else:
                            j_starts = np.ascontiguousarray(
                                jxn.intron_starts, dtype=np.int32
                            )
                            j_ends = np.ascontiguousarray(
                                jxn.intron_ends, dtype=np.int32
                            )
                            j_scores = np.ascontiguousarray(
                                jxn.scores, dtype=np.float32
                            )
                            gvl_writer.append_junction_cell(j_starts, j_ends, j_scores)
                else:
                    empty_ch = np.empty((n_cond, 0), dtype=np.float32)
                    for pred in preds:
                        sites = pred.sites
                        if sites is None:
                            gvl_writer.append_site_cell(
                                0, [empty_ch for _ in gvl_channels], None
                            )
                            continue
                        first = next(
                            (
                                getattr(sites, ch)
                                for ch in gvl_channels
                                if getattr(sites, ch) is not None
                            ),
                            None,
                        )
                        if first is None:
                            gvl_writer.append_site_cell(
                                0, [empty_ch for _ in gvl_channels], None
                            )
                            continue
                        seq_len = int(first.shape[1])
                        ch_arrays: list[NDArray[np.float32]] = []
                        for ch in gvl_channels:
                            arr = getattr(sites, ch)
                            if arr is None:
                                ch_arrays.append(
                                    np.full((n_cond, seq_len), np.nan, dtype=np.float32)
                                )
                            else:
                                ch_arrays.append(
                                    np.ascontiguousarray(arr, dtype=np.float32)
                                )
                        pos_arr = (
                            np.ascontiguousarray(sites.positions, dtype=np.int32)
                            if sites.positions is not None
                            else None
                        )
                        gvl_writer.append_site_cell(seq_len, ch_arrays, pos_arr)
            continue

        for local_r in range(r_end - r_start):
            global_r = r_start + local_r
            chrom = chroms[global_r]
            reg_start = int(starts[global_r])
            reg_end = int(ends[global_r])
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
                                pl.Series(
                                    "region_start",
                                    np.full(h, reg_start, dtype=np.int32),
                                    dtype=pl.Int32,
                                ),
                                pl.Series(
                                    "region_end",
                                    np.full(h, reg_end, dtype=np.int32),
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
                            region_start=reg_start,
                            region_end=reg_end,
                            sample=sample,
                            ploid=p_idx,
                            chrom=chrom,
                            strand_str=strand_str,
                        )
                        if s_df is not None and s_df.height > 0:
                            site_frames.append(s_df)
                    if pred.junctions is not None:
                        j_df = _junctions_to_frame(
                            pred,
                            region_idx=global_r,
                            region_start=reg_start,
                            region_end=reg_end,
                            sample=sample,
                            ploid=p_idx,
                            chrom=chrom,
                            strand_str=strand_str,
                        )
                        if j_df is not None and j_df.height > 0:
                            junction_frames.append(j_df)

    if format == "gvlsplice":
        if gvl_writer is None:
            gvl_writer = gvl_writer_cls(
                out,
                n_cond=len(last_meta.conditions),
                n_channels=0,
                min_score=min_score,
                zstd_level=zstd_level,
            )
        header = {
            "format": "gvlsplice",
            "version": 2,
            "kind": gvl_kind,
            "is_sample_agnostic": False,
            "metadata": {
                "model_id": last_meta.model_id,
                "score_scale": last_meta.score_scale.value,
                "conditions": list(last_meta.conditions),
                "coord_space": last_meta.coord_space,
                "site_anchor": last_meta.site_anchor.value,
                "assembly": last_meta.assembly,
                "annotation_version": last_meta.annotation_version,
            },
            "contigs": unique_contigs,
            "cond_names": list(last_meta.conditions),
            "samples": samples,
            "ploidy": int(ploidy),
            "channels": gvl_channels,
            "min_score": min_score,
            "zstd_level": int(zstd_level),
            "block_size": 0,
        }
        gvl_writer.finish(json.dumps(header, indent=2))
    elif format == "parquet":
        parts = [
            pl.concat(fs, how="vertical")
            for fs in (delta_frames, site_frames, junction_frames)
            if fs
        ]
        if len(parts) == 1:
            out_df = parts[0]
        elif parts:
            out_df = pl.concat(parts, how="diagonal")
        else:
            out_df = pl.DataFrame(schema=_EMPTY_MATERIALIZED_DELTA_SCHEMA)
        out_df.write_parquet(out)
    else:
        _write_zarr(out, last_meta, delta_frames, site_frames, junction_frames)

    return out


__all__ = ["REQUIRED_DELTA_COLUMNS", "predict_splicing"]
