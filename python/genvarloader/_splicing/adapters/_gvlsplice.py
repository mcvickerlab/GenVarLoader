from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from genvarloader.genvarloader import (
    GvlSpliceCellReader,
    GvlSpliceCellWriter,
    GvlSpliceDeltaReader,
    GvlSpliceDeltaWriter,
)

from .._ir import (
    EVENT_TYPE_TO_CODE,
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
    _CompiledDeltas,
)

_FORMAT_NAME = "gvlsplice"
_FORMAT_VERSION = 2

_SITE_CHANNELS: tuple[str, ...] = (
    "donor",
    "acceptor",
    "splice_any",
    "donor_usage",
    "acceptor_usage",
    "intron_retention",
)


def _metadata_to_dict(meta: SpliceMetadata) -> dict[str, Any]:
    return {
        "model_id": meta.model_id,
        "score_scale": meta.score_scale.value,
        "conditions": list(meta.conditions),
        "coord_space": meta.coord_space,
        "site_anchor": meta.site_anchor.value,
        "assembly": meta.assembly,
        "annotation_version": meta.annotation_version,
    }


def _dict_to_metadata(d: dict[str, Any]) -> SpliceMetadata:
    return SpliceMetadata(
        model_id=str(d["model_id"]),
        score_scale=ScoreScale(str(d["score_scale"])),
        conditions=tuple(str(c) for c in d["conditions"]),
        coord_space=str(d["coord_space"]),  # type: ignore[arg-type]
        site_anchor=SiteAnchor(str(d["site_anchor"])),
        assembly=d.get("assembly"),
        annotation_version=d.get("annotation_version"),
    )


def _prepare_dir(out_path: str | Path, *, overwrite: bool) -> Path:
    out = Path(out_path)
    if out.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output path {out!r} already exists; pass overwrite=True to replace."
            )
        if out.is_dir():
            shutil.rmtree(out)
        else:
            out.unlink()
    out.mkdir(parents=True, exist_ok=True)
    return out


def _normalize_chrom_name(name: str) -> str:
    return name[3:] if name.startswith("chr") else name


def _build_header(
    *,
    kind: Literal["deltas", "sites", "junctions"],
    is_sample_agnostic: bool,
    metadata: SpliceMetadata,
    contigs: Sequence[str],
    cond_names: Sequence[str],
    samples: Sequence[str],
    ploidy: int,
    channels: Sequence[str],
    min_score: float | None,
    zstd_level: int,
    block_size: int,
) -> dict[str, Any]:
    return {
        "format": _FORMAT_NAME,
        "version": _FORMAT_VERSION,
        "kind": kind,
        "is_sample_agnostic": is_sample_agnostic,
        "metadata": _metadata_to_dict(metadata),
        "contigs": list(contigs),
        "cond_names": list(cond_names),
        "samples": list(samples),
        "ploidy": int(ploidy),
        "channels": list(channels),
        "min_score": min_score,
        "zstd_level": int(zstd_level),
        "block_size": int(block_size),
    }


def write_gvlsplice_deltas(
    out_path: str | Path,
    table: pl.DataFrame | VariantDeltas | str | Path,
    metadata: SpliceMetadata,
    *,
    block_size: int = 4096,
    zstd_level: int = 3,
    overwrite: bool = False,
) -> Path:
    """Write genomic variant splicing deltas to a compressed ``.gvlsplice`` v2 store.

    Args:
        out_path: Destination directory for the ``.gvlsplice`` store.
        table: Delta table as a Polars ``DataFrame``, ``VariantDeltas``, or CSV/TSV/Parquet path.
        metadata: Splicing metadata describing the model and conditions.
        block_size: Number of delta rows per zstd-compressed block.
        zstd_level: Zstandard compression level.
        overwrite: If ``True``, replace an existing store at ``out_path``.

    Returns:
        Path to the written ``.gvlsplice`` directory.
    """
    if isinstance(table, VariantDeltas):
        df = table.table
    elif isinstance(table, (str, Path)):
        p = Path(table)
        if p.name.lower().endswith(".parquet"):
            df = pl.read_parquet(p)
        else:
            df = pl.read_csv(p, separator="\t" if p.suffix.lower() == ".tsv" else ",")
    else:
        df = table

    out = _prepare_dir(out_path, overwrite=overwrite)
    writer = GvlSpliceDeltaWriter(out, block_size=block_size, zstd_level=zstd_level)

    if df.height == 0:
        contigs: list[str] = []
        cond_names: list[str] = list(metadata.conditions)
    else:
        df_sorted = df.sort(["chrom", "pos"], maintain_order=True)
        chrom_s = df_sorted["chrom"].cast(pl.String)
        pos_arr: NDArray[np.int32] = np.ascontiguousarray(
            df_sorted["pos"].cast(pl.Int32).to_numpy(), dtype=np.int32
        )
        dp_arr: NDArray[np.int32] = np.ascontiguousarray(
            df_sorted["delta_pos"].cast(pl.Int32).to_numpy(), dtype=np.int32
        )
        ds_arr: NDArray[np.float32] = np.ascontiguousarray(
            df_sorted["delta_score"].cast(pl.Float32).to_numpy(), dtype=np.float32
        )
        ev_arr: NDArray[np.int8] = np.ascontiguousarray(
            df_sorted["event_type"]
            .cast(pl.String)
            .replace_strict(EVENT_TYPE_TO_CODE, default=-1, return_dtype=pl.Int8)
            .to_numpy(),
            dtype=np.int8,
        )

        cond_s = df_sorted["condition"].cast(pl.String)
        cond_names = list(metadata.conditions)
        cond_to_id: dict[str, int] = {c: i for i, c in enumerate(cond_names)}
        for c in cond_s.unique(maintain_order=True).to_list():
            if c not in cond_to_id:
                cond_to_id[c] = len(cond_names)
                cond_names.append(c)
        ci_arr: NDArray[np.int16] = np.ascontiguousarray(
            cond_s.replace_strict(cond_to_id, return_dtype=pl.Int16).to_numpy(),
            dtype=np.int16,
        )

        def _optional_i32(col: str) -> NDArray[np.int32] | None:
            if col not in df_sorted.columns:
                return None
            series = df_sorted[col]
            if series.null_count() >= df_sorted.height:
                return None
            return np.ascontiguousarray(
                series.cast(pl.Int32).fill_null(-1).to_numpy(), dtype=np.int32
            )

        def _optional_f32(col: str) -> NDArray[np.float32] | None:
            if col not in df_sorted.columns:
                return None
            series = df_sorted[col]
            if series.null_count() >= df_sorted.height:
                return None
            return np.ascontiguousarray(
                series.cast(pl.Float32).fill_null(np.nan).to_numpy(), dtype=np.float32
            )

        d_pos_arr = _optional_i32("donor_pos")
        a_pos_arr = _optional_i32("acceptor_pos")
        rs_arr = _optional_f32("ref_score")
        as_arr = _optional_f32("alt_score")

        contigs = []
        offset = 0
        for run in chrom_s.rle().to_list():
            contig_name = str(run["value"])
            run_len = int(run["len"])
            end = offset + run_len
            contigs.append(contig_name)
            writer.append_contig(
                pos_arr[offset:end],
                dp_arr[offset:end],
                ds_arr[offset:end],
                ev_arr[offset:end],
                ci_arr[offset:end],
                donor_pos=d_pos_arr[offset:end] if d_pos_arr is not None else None,
                acceptor_pos=a_pos_arr[offset:end] if a_pos_arr is not None else None,
                ref_score=rs_arr[offset:end] if rs_arr is not None else None,
                alt_score=as_arr[offset:end] if as_arr is not None else None,
            )
            offset = end

    header = _build_header(
        kind="deltas",
        is_sample_agnostic=True,
        metadata=metadata,
        contigs=contigs,
        cond_names=cond_names,
        samples=(),
        ploidy=1,
        channels=(),
        min_score=None,
        zstd_level=zstd_level,
        block_size=block_size,
    )
    writer.finish(json.dumps(header, indent=2))
    return out


def write_gvlsplice_predictions(
    out_path: str | Path,
    preds: Sequence[SplicePrediction],
    metadata: SpliceMetadata,
    *,
    contigs: Sequence[str],
    region_contigs: NDArray[np.int32],
    region_starts: NDArray[np.int32],
    region_ends: NDArray[np.int32],
    samples: Sequence[str],
    ploidy: int,
    min_score: float | None = None,
    zstd_level: int = 3,
    overwrite: bool = False,
) -> Path:
    """Write per-haplotype ``SiteSignals`` or ``JunctionEdges`` predictions to ``.gvlsplice`` v2.

    Args:
        out_path: Destination directory for the ``.gvlsplice`` store.
        preds: Flat sequence of ``n_regions * n_samples * ploidy`` predictions.
        metadata: Splicing metadata describing the model and conditions.
        contigs: Contig names referenced by ``region_contigs``.
        region_contigs: Contig index for each region.
        region_starts: Start coordinate for each region.
        region_ends: End coordinate for each region.
        samples: Sample names in storage order.
        ploidy: Ploidy in storage order.
        min_score: Optional threshold for sparse site encoding.
        zstd_level: Zstandard compression level.
        overwrite: If ``True``, replace an existing store at ``out_path``.

    Returns:
        Path to the written ``.gvlsplice`` directory.
    """
    n_regions = int(region_starts.shape[0])
    n_samples = len(samples)
    expected = n_regions * n_samples * ploidy
    if len(preds) != expected:
        raise ValueError(
            f"Expected {expected} predictions ({n_regions}x{n_samples}x{ploidy}), got {len(preds)}."
        )

    out = _prepare_dir(out_path, overwrite=overwrite)
    n_cond = len(metadata.conditions)

    has_sites = any(p.sites is not None for p in preds)
    has_jxns = any(p.junctions is not None for p in preds)

    if has_jxns and not has_sites:
        kind: Literal["sites", "junctions"] = "junctions"
        present_channels: list[str] = []
    else:
        kind = "sites"
        present_channels = [
            ch
            for ch in _SITE_CHANNELS
            if any(
                p.sites is not None and getattr(p.sites, ch) is not None for p in preds
            )
        ]

    writer = GvlSpliceCellWriter(
        out,
        n_cond=n_cond,
        n_channels=len(present_channels) if kind == "sites" else 0,
        min_score=min_score,
        zstd_level=zstd_level,
    )

    for r in range(n_regions):
        writer.add_region(
            int(region_contigs[r]),
            int(region_starts[r]),
            int(region_ends[r]),
        )

    if kind == "junctions":
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_scores = np.empty((n_cond, 0), dtype=np.float32)
        for p in preds:
            if p.junctions is None:
                writer.append_junction_cell(empty_i32, empty_i32, empty_scores)
            else:
                writer.append_junction_cell(
                    np.ascontiguousarray(p.junctions.intron_starts, dtype=np.int32),
                    np.ascontiguousarray(p.junctions.intron_ends, dtype=np.int32),
                    np.ascontiguousarray(p.junctions.scores, dtype=np.float32),
                )
    else:
        has_positions = any(
            p.sites is not None and p.sites.positions is not None for p in preds
        )
        for p in preds:
            if p.sites is None:
                seq_len = 0
                ch_arrays = [
                    np.zeros((n_cond, 0), dtype=np.float32) for _ in present_channels
                ]
                pos_arr: NDArray[np.int32] | None = (
                    np.empty(0, dtype=np.int32) if has_positions else None
                )
            else:
                first_ch: NDArray[np.floating[Any]] | None = next(
                    (
                        getattr(p.sites, ch)
                        for ch in present_channels
                        if getattr(p.sites, ch) is not None
                    ),
                    None,
                )
                seq_len = int(first_ch.shape[1]) if first_ch is not None else 0
                ch_arrays = []
                for ch in present_channels:
                    arr = getattr(p.sites, ch)
                    if arr is None:
                        ch_arrays.append(np.zeros((n_cond, seq_len), dtype=np.float32))
                    else:
                        ch_arrays.append(np.ascontiguousarray(arr, dtype=np.float32))
                if not has_positions:
                    pos_arr = None
                elif p.sites.positions is not None:
                    pos_arr = np.ascontiguousarray(p.sites.positions, dtype=np.int32)
                elif seq_len > 0:
                    pos_arr = np.arange(seq_len, dtype=np.int32)
                else:
                    pos_arr = np.empty(0, dtype=np.int32)
            writer.append_site_cell(seq_len, ch_arrays, positions=pos_arr)

    header = _build_header(
        kind=kind,
        is_sample_agnostic=False,
        metadata=metadata,
        contigs=contigs,
        cond_names=metadata.conditions,
        samples=samples,
        ploidy=ploidy,
        channels=present_channels if kind == "sites" else (),
        min_score=min_score,
        zstd_level=zstd_level,
        block_size=0,
    )
    writer.finish(json.dumps(header, indent=2))
    return out


class GvlSpliceSource:
    """Memory-mapped parallel ``.gvlsplice`` v2 prediction source.

    Args:
        path: Path to a ``.gvlsplice`` v2 store directory.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        meta_path = self._path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Not a valid .gvlsplice store: missing {meta_path}"
            )
        header = json.loads(meta_path.read_text(encoding="utf-8"))
        if header.get("format") != _FORMAT_NAME:
            raise ValueError(
                f"Unsupported format {header.get('format')!r} in {meta_path}"
            )
        if int(header.get("version", -1)) != _FORMAT_VERSION:
            raise ValueError(
                f"Unsupported .gvlsplice version {header.get('version')!r} (expected {_FORMAT_VERSION})"
            )

        self._kind: str = str(header["kind"])
        self._is_sample_agnostic: bool = bool(header["is_sample_agnostic"])
        self._metadata: SpliceMetadata = _dict_to_metadata(header["metadata"])
        self._contigs: tuple[str, ...] = tuple(str(c) for c in header["contigs"])
        self._cond_names: tuple[str, ...] = tuple(
            str(c) for c in header.get("cond_names", self._metadata.conditions)
        )
        self._samples: tuple[str, ...] = tuple(
            str(s) for s in header.get("samples", ())
        )
        self._ploidy: int = int(header.get("ploidy", 1))
        self._present_channels: tuple[str, ...] = tuple(
            str(ch) for ch in header.get("channels", ())
        )

        # Contig lookup supporting both exact and chr-stripped names
        self._contig_to_idx: dict[str, int] = {}
        for idx, name in enumerate(self._contigs):
            self._contig_to_idx[name] = idx
            norm = _normalize_chrom_name(name)
            self._contig_to_idx.setdefault(norm, idx)
            self._contig_to_idx.setdefault(f"chr{norm}", idx)

        self._sample_to_idx: dict[str, int] = {
            s: i for i, s in enumerate(self._samples)
        }

        self._delta_reader: GvlSpliceDeltaReader | None = None
        self._cell_reader: GvlSpliceCellReader | None = None
        self._region_lookup: dict[tuple[int, int, int], int] = {}

        if self._kind == "deltas":
            self._delta_reader = GvlSpliceDeltaReader(self._path)
        elif self._kind in ("sites", "junctions"):
            self._cell_reader = GvlSpliceCellReader(
                self._path,
                n_cond=len(self._metadata.conditions),
                n_channels=len(self._present_channels) if self._kind == "sites" else 0,
            )
            self._region_lookup = {
                (int(c), int(s), int(e)): i
                for i, (c, s, e) in enumerate(self._cell_reader.regions())
            }
        else:
            raise ValueError(
                f"Unsupported .gvlsplice kind {self._kind!r} in {meta_path}"
            )

    @property
    def metadata(self) -> SpliceMetadata:
        """Return the store's ``SpliceMetadata``."""
        return self._metadata

    @property
    def is_sample_agnostic(self) -> bool:
        """Return whether predictions are shared across samples."""
        return self._is_sample_agnostic

    def _resolve_cond_indices(
        self, conditions: Sequence[str] | None
    ) -> tuple[SpliceMetadata, list[int]]:
        avail = self._metadata.conditions
        if conditions is None:
            return self._metadata, list(range(len(avail)))
        req = tuple(conditions)
        if req == avail:
            return self._metadata, list(range(len(avail)))
        idx_map = {c: i for i, c in enumerate(avail)}
        missing = [c for c in req if c not in idx_map]
        if missing:
            raise ValueError(
                f"Requested condition(s) {missing} not in store conditions {avail}."
            )
        meta = SpliceMetadata(
            model_id=self._metadata.model_id,
            score_scale=self._metadata.score_scale,
            conditions=req,
            coord_space=self._metadata.coord_space,
            site_anchor=self._metadata.site_anchor,
            assembly=self._metadata.assembly,
            annotation_version=self._metadata.annotation_version,
        )
        return meta, [idx_map[c] for c in req]

    def fetch(
        self,
        regions: NDArray[np.int32],
        contigs: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        """Fetch predictions for a batch of regions and samples.

        Args:
            regions: Array of shape ``(n_regions, 3)`` with ``(contig_idx, start, end)``.
            contigs: Contig names referenced by ``regions[:, 0]``.
            samples: Sample names to fetch.
            ploidy: Number of haplotypes per sample to fetch.
            conditions: Optional subset/reordering of metadata conditions.

        Returns:
            List of ``SplicePrediction`` objects.
        """
        meta, cond_idx_list = self._resolve_cond_indices(conditions)
        n_regions = int(regions.shape[0])

        if self._kind == "deltas":
            assert self._delta_reader is not None
            contig_idxs = np.empty(n_regions, dtype=np.int32)
            for r in range(n_regions):
                c_name = contigs[int(regions[r, 0])]
                c_id = self._contig_to_idx.get(c_name)
                contig_idxs[r] = -1 if c_id is None else c_id
            starts = np.ascontiguousarray(regions[:, 1], dtype=np.int32)
            ends = np.ascontiguousarray(regions[:, 2], dtype=np.int32)

            batch = self._delta_reader.fetch_batch(contig_idxs, starts, ends)

            empty_cd = _CompiledDeltas(
                pos=np.empty(0, dtype=np.int32),
                delta_pos=np.empty(0, dtype=np.int32),
                delta_score=np.empty(0, dtype=np.float32),
                event_code=np.empty(0, dtype=np.int8),
                cond_idx=np.empty(0, dtype=np.int16),
                cond_names=self._cond_names,
            )
            empty_pred = SplicePrediction(
                metadata=meta, deltas=VariantDeltas.from_compiled(empty_cd)
            )

            out: list[SplicePrediction] = []
            for pos, dp, ds, ev, ci, d_pos, a_pos, r_sc, a_sc in batch:
                if pos.size == 0:
                    out.append(empty_pred)
                    continue
                cd = _CompiledDeltas(
                    pos=pos,
                    delta_pos=dp,
                    delta_score=ds,
                    event_code=ev,
                    cond_idx=ci,
                    cond_names=self._cond_names,
                    donor_pos=d_pos,
                    acceptor_pos=a_pos,
                    ref_score=r_sc,
                    alt_score=a_sc,
                )
                out.append(
                    SplicePrediction(
                        metadata=meta, deltas=VariantDeltas.from_compiled(cd)
                    )
                )
            return out

        assert self._cell_reader is not None
        n_stored_s = len(self._samples)
        stored_p = self._ploidy
        cell_idxs: list[int] = []
        for r in range(n_regions):
            c_name = contigs[int(regions[r, 0])]
            c_id = self._contig_to_idx.get(c_name)
            r_s = int(regions[r, 1])
            r_e = int(regions[r, 2])
            reg_idx = (
                self._region_lookup.get((c_id, r_s, r_e)) if c_id is not None else None
            )
            for s_name in samples:
                s_idx = self._sample_to_idx.get(s_name)
                for p_i in range(ploidy):
                    if reg_idx is None or s_idx is None or p_i >= stored_p:
                        cell_idxs.append(-1)
                    else:
                        cell_idxs.append(
                            (reg_idx * n_stored_s + s_idx) * stored_p + p_i
                        )

        n_cond_out = len(meta.conditions)
        out = []
        if self._kind == "junctions":
            jxn_batch = self._cell_reader.fetch_junction_cells(cell_idxs, cond_idx_list)
            for cid, (j_starts, j_ends, j_scores) in zip(
                cell_idxs, jxn_batch, strict=True
            ):
                if cid == -1:
                    out.append(
                        SplicePrediction(
                            metadata=meta,
                            junctions=JunctionEdges(
                                intron_starts=np.empty(0, dtype=np.int32),
                                intron_ends=np.empty(0, dtype=np.int32),
                                scores=np.empty((n_cond_out, 0), dtype=np.float32),
                            ),
                        )
                    )
                else:
                    out.append(
                        SplicePrediction(
                            metadata=meta,
                            junctions=JunctionEdges(
                                intron_starts=j_starts,
                                intron_ends=j_ends,
                                scores=j_scores,
                            ),
                        )
                    )
            return out

        site_batch = self._cell_reader.fetch_site_cells(cell_idxs, cond_idx_list)
        empty_ch_name = self._present_channels[0] if self._present_channels else "donor"
        for cid, (positions, ch_arrays) in zip(cell_idxs, site_batch, strict=True):
            if cid == -1:
                out.append(
                    SplicePrediction(
                        metadata=meta,
                        sites=SiteSignals(
                            **{
                                empty_ch_name: np.empty(
                                    (n_cond_out, 0), dtype=np.float32
                                )
                            }
                        ),
                    )
                )
                continue
            kwargs: dict[str, Any] = {
                ch: arr
                for ch, arr in zip(self._present_channels, ch_arrays, strict=True)
            }
            if positions is not None:
                kwargs["positions"] = positions
            out.append(SplicePrediction(metadata=meta, sites=SiteSignals(**kwargs)))
        return out


def from_gvlsplice(path: str | Path) -> GvlSpliceSource:
    """Open a memory-mapped parallel ``.gvlsplice`` v2 prediction store.

    Args:
        path: Path to a ``.gvlsplice`` v2 store directory.

    Returns:
        An initialized ``GvlSpliceSource``.
    """
    return GvlSpliceSource(path)


__all__ = [
    "GvlSpliceSource",
    "from_gvlsplice",
    "write_gvlsplice_deltas",
    "write_gvlsplice_predictions",
]
