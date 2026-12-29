from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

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
_FORMAT_VERSION = 1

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


def _write_array(
    out_dir: Path,
    name: str,
    arr: NDArray[Any],
    arrays_meta: dict[str, dict[str, Any]],
) -> None:
    c_arr = np.ascontiguousarray(arr)
    (out_dir / f"{name}.bin").write_bytes(c_arr.tobytes())
    arrays_meta[name] = {
        "dtype": str(c_arr.dtype),
        "shape": list(c_arr.shape),
    }


def _open_memmap(
    store_dir: Path,
    name: str,
    arrays_meta: dict[str, dict[str, Any]],
) -> NDArray[Any]:
    info = arrays_meta[name]
    dtype = np.dtype(info["dtype"])
    shape = tuple(int(s) for s in info["shape"])
    if int(np.prod(shape)) == 0:
        return np.empty(shape, dtype=dtype)
    return np.memmap(
        store_dir / f"{name}.bin",
        dtype=dtype,
        mode="r",
        shape=shape,
    )


def _normalize_chrom_name(name: str) -> str:
    return name[3:] if name.startswith("chr") else name


def write_gvlsplice_deltas(
    out_path: str | Path,
    table: pl.DataFrame | VariantDeltas | str | Path,
    metadata: SpliceMetadata,
    *,
    overwrite: bool = False,
) -> Path:
    """Write genomic variant splicing deltas to a memory-mapped ``.gvlsplice`` store."""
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
    arrays_meta: dict[str, dict[str, Any]] = {}

    if df.height == 0:
        contigs: list[str] = []
        cond_names: list[str] = list(metadata.conditions)
        _write_array(out, "contig_offsets", np.zeros(1, dtype=np.int64), arrays_meta)
        _write_array(out, "pos", np.empty(0, dtype=np.int32), arrays_meta)
        _write_array(out, "delta_pos", np.empty(0, dtype=np.int32), arrays_meta)
        _write_array(out, "delta_score", np.empty(0, dtype=np.float32), arrays_meta)
        _write_array(out, "event_code", np.empty(0, dtype=np.int8), arrays_meta)
        _write_array(out, "cond_idx", np.empty(0, dtype=np.int16), arrays_meta)
    else:
        df_sorted = df.sort(["chrom", "pos"], maintain_order=True)
        chrom_col = df_sorted["chrom"].cast(pl.String)
        pos_arr = df_sorted["pos"].cast(pl.Int32).to_numpy()
        dp_arr = df_sorted["delta_pos"].cast(pl.Int32).to_numpy()
        ds_arr = df_sorted["delta_score"].cast(pl.Float32).to_numpy()

        ev_list = df_sorted["event_type"].cast(pl.String).to_list()
        ev_arr = np.fromiter(
            (EVENT_TYPE_TO_CODE.get(e, -1) for e in ev_list),
            dtype=np.int8,
            count=len(ev_list),
        )

        cond_list = df_sorted["condition"].cast(pl.String).to_list()
        cond_to_id: dict[str, int] = {c: i for i, c in enumerate(metadata.conditions)}
        cond_names = list(metadata.conditions)
        c_ids = np.empty(len(cond_list), dtype=np.int16)
        for i, c in enumerate(cond_list):
            cid = cond_to_id.get(c)
            if cid is None:
                cid = len(cond_names)
                cond_to_id[c] = cid
                cond_names.append(c)
            c_ids[i] = np.int16(cid)

        # Build contig offset table (df_sorted is grouped by chrom)
        chrom_list = chrom_col.to_list()
        contigs = []
        offsets_list: list[int] = [0]
        cur_c = chrom_list[0]
        contigs.append(cur_c)
        for idx in range(1, len(chrom_list)):
            c = chrom_list[idx]
            if c != cur_c:
                offsets_list.append(idx)
                contigs.append(c)
                cur_c = c
        offsets_list.append(len(chrom_list))
        contig_offsets = np.asarray(offsets_list, dtype=np.int64)

        _write_array(out, "contig_offsets", contig_offsets, arrays_meta)
        _write_array(out, "pos", pos_arr, arrays_meta)
        _write_array(out, "delta_pos", dp_arr, arrays_meta)
        _write_array(out, "delta_score", ds_arr, arrays_meta)
        _write_array(out, "event_code", ev_arr, arrays_meta)
        _write_array(out, "cond_idx", c_ids, arrays_meta)

        for opt_col, dtype in (
            ("donor_pos", np.int32),
            ("acceptor_pos", np.int32),
            ("ref_score", np.float32),
            ("alt_score", np.float32),
        ):
            if opt_col in df_sorted.columns:
                series = df_sorted[opt_col]
                if series.null_count() < df_sorted.height:
                    fill_val: Any = -1 if dtype is np.int32 else np.nan
                    arr = (
                        series.cast(pl.Int32 if dtype is np.int32 else pl.Float32)
                        .fill_null(fill_val)
                        .to_numpy()
                    )
                    _write_array(out, opt_col, arr, arrays_meta)

    header = {
        "format": _FORMAT_NAME,
        "version": _FORMAT_VERSION,
        "kind": "deltas",
        "is_sample_agnostic": True,
        "metadata": _metadata_to_dict(metadata),
        "contigs": contigs,
        "cond_names": cond_names,
        "samples": [],
        "ploidy": 1,
        "arrays": arrays_meta,
    }
    (out / "meta.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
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
    overwrite: bool = False,
) -> Path:
    """Write per-haplotype ``SiteSignals`` or ``JunctionEdges`` predictions to ``.gvlsplice``."""
    n_regions = int(region_starts.shape[0])
    n_samples = len(samples)
    expected = n_regions * n_samples * ploidy
    if len(preds) != expected:
        raise ValueError(
            f"Expected {expected} predictions ({n_regions}x{n_samples}x{ploidy}), got {len(preds)}."
        )

    out = _prepare_dir(out_path, overwrite=overwrite)
    arrays_meta: dict[str, dict[str, Any]] = {}
    n_cond = len(metadata.conditions)

    has_sites = any(p.sites is not None for p in preds)
    has_jxns = any(p.junctions is not None for p in preds)

    _write_array(
        out, "region_contigs", np.asarray(region_contigs, dtype=np.int32), arrays_meta
    )
    _write_array(
        out, "region_starts", np.asarray(region_starts, dtype=np.int32), arrays_meta
    )
    _write_array(
        out, "region_ends", np.asarray(region_ends, dtype=np.int32), arrays_meta
    )

    if has_jxns and not has_sites:
        kind: Literal["sites", "junctions"] = "junctions"
        offsets = np.zeros(expected + 1, dtype=np.int64)
        for i, p in enumerate(preds):
            n_e = (
                int(p.junctions.intron_starts.shape[0])
                if p.junctions is not None
                else 0
            )
            offsets[i + 1] = offsets[i] + n_e
        total_e = int(offsets[expected])
        j_starts = np.empty(total_e, dtype=np.int32)
        j_ends = np.empty(total_e, dtype=np.int32)
        j_scores = np.empty((n_cond, total_e), dtype=np.float32)
        for i, p in enumerate(preds):
            if p.junctions is None:
                continue
            s0 = int(offsets[i])
            s1 = int(offsets[i + 1])
            if s1 > s0:
                j_starts[s0:s1] = p.junctions.intron_starts
                j_ends[s0:s1] = p.junctions.intron_ends
                j_scores[:, s0:s1] = p.junctions.scores
        _write_array(out, "cell_offsets", offsets, arrays_meta)
        _write_array(out, "intron_starts", j_starts, arrays_meta)
        _write_array(out, "intron_ends", j_ends, arrays_meta)
        _write_array(out, "scores", j_scores, arrays_meta)
    else:
        kind = "sites"
        present_channels: list[str] = []
        for ch in _SITE_CHANNELS:
            if any(
                p.sites is not None and getattr(p.sites, ch) is not None for p in preds
            ):
                present_channels.append(ch)
        has_positions = any(
            p.sites is not None and p.sites.positions is not None for p in preds
        )

        offsets = np.zeros(expected + 1, dtype=np.int64)
        for i, p in enumerate(preds):
            if p.sites is None:
                length = 0
            else:
                first_ch = next(
                    (
                        getattr(p.sites, ch)
                        for ch in _SITE_CHANNELS
                        if getattr(p.sites, ch) is not None
                    ),
                    None,
                )
                length = int(first_ch.shape[1]) if first_ch is not None else 0
            offsets[i + 1] = offsets[i] + length
        total_len = int(offsets[expected])

        _write_array(out, "cell_offsets", offsets, arrays_meta)
        if has_positions:
            pos_buf = np.empty(total_len, dtype=np.int32)
            for i, p in enumerate(preds):
                s0 = int(offsets[i])
                s1 = int(offsets[i + 1])
                if s1 > s0 and p.sites is not None:
                    if p.sites.positions is not None:
                        pos_buf[s0:s1] = p.sites.positions
                    else:
                        pos_buf[s0:s1] = np.arange(s1 - s0, dtype=np.int32)
            _write_array(out, "positions", pos_buf, arrays_meta)

        for ch in present_channels:
            buf = np.full((n_cond, total_len), np.nan, dtype=np.float32)
            for i, p in enumerate(preds):
                s0 = int(offsets[i])
                s1 = int(offsets[i + 1])
                if s1 > s0 and p.sites is not None:
                    arr = getattr(p.sites, ch)
                    if arr is not None:
                        buf[:, s0:s1] = arr
            _write_array(out, ch, buf, arrays_meta)

    header = {
        "format": _FORMAT_NAME,
        "version": _FORMAT_VERSION,
        "kind": kind,
        "is_sample_agnostic": False,
        "metadata": _metadata_to_dict(metadata),
        "contigs": list(contigs),
        "cond_names": list(metadata.conditions),
        "samples": list(samples),
        "ploidy": int(ploidy),
        "arrays": arrays_meta,
    }
    (out / "meta.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
    return out


class GvlSpliceSource:
    """Zero-copy memory-mapped ``.gvlsplice`` prediction source."""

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
        self._arrays_meta: dict[str, dict[str, Any]] = header["arrays"]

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

        # Keep memmap objects alive for buffer lifetime, expose zero-copy plain
        # ndarray views so slicing skips np.memmap.__array_finalize__ overhead.
        self._mmap_refs: dict[str, NDArray[Any]] = {
            name: _open_memmap(self._path, name, self._arrays_meta)
            for name in self._arrays_meta
        }
        self._mmaps: dict[str, NDArray[Any]] = {
            name: np.asarray(mm) for name, mm in self._mmap_refs.items()
        }

        if self._kind in ("sites", "junctions"):
            rc = self._mmaps["region_contigs"]
            rs = self._mmaps["region_starts"]
            re = self._mmaps["region_ends"]
            self._region_lookup: dict[tuple[int, int, int], int] = {
                (int(rc[i]), int(rs[i]), int(re[i])): i for i in range(int(rs.shape[0]))
            }
            self._present_channels: tuple[str, ...] = tuple(
                ch for ch in _SITE_CHANNELS if ch in self._mmaps
            )
            self._has_positions: bool = "positions" in self._mmaps
        else:
            self._region_lookup = {}
            self._present_channels = ()
            self._has_positions = False

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def is_sample_agnostic(self) -> bool:
        return self._is_sample_agnostic

    def _resolve_cond_indices(
        self, conditions: Sequence[str] | None
    ) -> tuple[SpliceMetadata, NDArray[np.intp] | None]:
        if conditions is None:
            return self._metadata, None
        req = tuple(conditions)
        if req == self._metadata.conditions:
            return self._metadata, None
        avail = self._metadata.conditions
        idx_map = {c: i for i, c in enumerate(avail)}
        missing = [c for c in req if c not in idx_map]
        if missing:
            raise ValueError(
                f"Requested condition(s) {missing} not in store conditions {avail}."
            )
        idxs = np.array([idx_map[c] for c in req], dtype=np.intp)
        meta = SpliceMetadata(
            model_id=self._metadata.model_id,
            score_scale=self._metadata.score_scale,
            conditions=req,
            coord_space=self._metadata.coord_space,
            site_anchor=self._metadata.site_anchor,
            assembly=self._metadata.assembly,
            annotation_version=self._metadata.annotation_version,
        )
        return meta, idxs

    def fetch(
        self,
        regions: NDArray[np.int32],
        contigs: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        meta, cond_idxs = self._resolve_cond_indices(conditions)
        n_regions = int(regions.shape[0])

        if self._kind == "deltas":
            c_offs = self._mmaps["contig_offsets"]
            pos_all = self._mmaps["pos"]
            dp_all = self._mmaps["delta_pos"]
            ds_all = self._mmaps["delta_score"]
            ev_all = self._mmaps["event_code"]
            ci_all = self._mmaps["cond_idx"]
            d_pos_all = self._mmaps.get("donor_pos")
            a_pos_all = self._mmaps.get("acceptor_pos")
            rs_all = self._mmaps.get("ref_score")
            as_all = self._mmaps.get("alt_score")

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
            for r in range(n_regions):
                c_name = contigs[int(regions[r, 0])]
                c_id = self._contig_to_idx.get(c_name)
                if c_id is None:
                    out.append(empty_pred)
                    continue
                c_s = int(c_offs[c_id])
                c_e = int(c_offs[c_id + 1])
                if c_e <= c_s:
                    out.append(empty_pred)
                    continue
                q_s = int(regions[r, 1])
                q_e = int(regions[r, 2])
                c_pos = pos_all[c_s:c_e]
                lo = int(np.searchsorted(c_pos, q_s, side="left"))
                hi = int(np.searchsorted(c_pos, q_e, side="left"))
                if hi <= lo:
                    out.append(empty_pred)
                    continue
                g_lo = c_s + lo
                g_hi = c_s + hi
                cd = _CompiledDeltas(
                    pos=pos_all[g_lo:g_hi],
                    delta_pos=dp_all[g_lo:g_hi],
                    delta_score=ds_all[g_lo:g_hi],
                    event_code=ev_all[g_lo:g_hi],
                    cond_idx=ci_all[g_lo:g_hi],
                    cond_names=self._cond_names,
                    donor_pos=d_pos_all[g_lo:g_hi] if d_pos_all is not None else None,
                    acceptor_pos=(
                        a_pos_all[g_lo:g_hi] if a_pos_all is not None else None
                    ),
                    ref_score=rs_all[g_lo:g_hi] if rs_all is not None else None,
                    alt_score=as_all[g_lo:g_hi] if as_all is not None else None,
                )
                out.append(
                    SplicePrediction(
                        metadata=meta, deltas=VariantDeltas.from_compiled(cd)
                    )
                )
            return out

        # Per-haplotype sites or junctions
        cell_offs = self._mmaps["cell_offsets"]
        n_stored_s = len(self._samples)
        stored_p = self._ploidy
        out = []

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
                        if self._kind == "junctions":
                            out.append(
                                SplicePrediction(
                                    metadata=meta,
                                    junctions=JunctionEdges(
                                        intron_starts=np.empty(0, dtype=np.int32),
                                        intron_ends=np.empty(0, dtype=np.int32),
                                        scores=np.empty(
                                            (len(meta.conditions), 0), dtype=np.float32
                                        ),
                                    ),
                                )
                            )
                        else:
                            out.append(
                                SplicePrediction(
                                    metadata=meta,
                                    sites=SiteSignals(
                                        donor=np.empty(
                                            (len(meta.conditions), 0), dtype=np.float32
                                        )
                                    ),
                                )
                            )
                        continue

                    cell = (reg_idx * n_stored_s + s_idx) * stored_p + p_i
                    o0 = int(cell_offs[cell])
                    o1 = int(cell_offs[cell + 1])

                    if self._kind == "junctions":
                        sc = self._mmaps["scores"][:, o0:o1]
                        if cond_idxs is not None:
                            sc = sc[cond_idxs]
                        out.append(
                            SplicePrediction(
                                metadata=meta,
                                junctions=JunctionEdges(
                                    intron_starts=self._mmaps["intron_starts"][o0:o1],
                                    intron_ends=self._mmaps["intron_ends"][o0:o1],
                                    scores=sc,
                                ),
                            )
                        )
                    else:
                        kwargs: dict[str, Any] = {}
                        for ch in self._present_channels:
                            arr = self._mmaps[ch][:, o0:o1]
                            if cond_idxs is not None:
                                arr = arr[cond_idxs]
                            kwargs[ch] = arr
                        if self._has_positions:
                            kwargs["positions"] = self._mmaps["positions"][o0:o1]
                        out.append(
                            SplicePrediction(metadata=meta, sites=SiteSignals(**kwargs))
                        )
        return out


def from_gvlsplice(path: str | Path) -> GvlSpliceSource:
    """Open a memory-mapped ``.gvlsplice`` prediction store."""
    return GvlSpliceSource(path)


__all__ = [
    "GvlSpliceSource",
    "from_gvlsplice",
    "write_gvlsplice_deltas",
    "write_gvlsplice_predictions",
]
