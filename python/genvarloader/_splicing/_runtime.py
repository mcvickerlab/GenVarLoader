from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numba as nb
import numpy as np
import polars as pl
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._flat import _Flat as FlatRagged
from .._types import Idx, StrIdx
from ._coords import AltSpliceMap, _lift_sorted_kernel, lift_ref_to_hap
from ._decoder import ViterbiDecoder
from ._ir import (
    _EMPTY_COMPILED_DELTAS,
    EV_JXN_GAIN,
    EV_JXN_LOSS,
    JunctionEdges,
    SiteSignals,
    SplicedIsoforms,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
    _CompiledDeltas,
)
from ._protocols import SpliceDecoder, SplicePredictionSource, SplicePredictor

if TYPE_CHECKING:
    from .._dataset._query import QueryView

_RC_TABLE = bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")
_RC_LUT_U8 = np.frombuffer(bytes(range(256)).translate(_RC_TABLE), dtype=np.uint8)


@nb.njit(cache=True)
def _revcomp_u8_numba(
    src: NDArray[np.uint8], lut: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    n = src.shape[0]
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        out[i] = lut[src[n - 1 - i]]
    return out


def _revcomp_bytes(seq: bytes) -> bytes:
    if not seq:
        return b""
    return _revcomp_u8_numba(np.frombuffer(seq, dtype=np.uint8), _RC_LUT_U8).tobytes()


def _extract_ref_slice(
    reference: Any,
    contig_idx: int,
    start: int,
    end: int,
) -> bytes:
    """Extract ``[start, end)`` from ``reference`` at ``contig_idx``, N-padding out of bounds."""
    length = end - start
    if length <= 0:
        return b""
    if reference is None or contig_idx < 0 or contig_idx + 1 >= len(reference.offsets):
        return b"N" * length
    c_start = int(reference.offsets[contig_idx])
    c_end = int(reference.offsets[contig_idx + 1])
    c_len = c_end - c_start
    clamped_s = max(0, min(start, c_len))
    clamped_e = max(0, min(end, c_len))
    left_pad = max(0, clamped_s - start)
    right_pad = max(0, end - clamped_e)
    core = bytes(reference.reference[c_start + clamped_s : c_start + clamped_e])
    return (b"N" * left_pad) + core + (b"N" * right_pad)


@nb.njit(cache=True)
def _ref_boundary_to_hap_offset_numba(
    g: int,
    eff_s: int,
    eff_e: int,
    vs: NDArray[np.int32],
    vi: NDArray[np.int32],
    hap_len: int,
) -> int:
    """Numba-accelerated mapping of genomic boundary ``g`` to haplotype offset."""
    if g <= eff_s:
        return 0
    if g >= eff_e:
        return hap_len

    cum_ilen = 0
    max_del_end = eff_s
    n_vars = vs.shape[0]

    for i in range(n_vars):
        il = int(vi[i])
        if il == 0:
            continue
        s = int(vs[i])
        if il > 0:
            if s < eff_s or s >= eff_e:
                continue
            if s < g:
                cum_ilen += il
            else:
                break
        else:
            d_start = s + 1
            d_end = s + 1 - il
            if d_end <= eff_s or d_start >= eff_e:
                continue
            if d_start < eff_s:
                d_start = eff_s
            if d_end > eff_e:
                d_end = eff_e
            eff_del_s = d_start if d_start > max_del_end else max_del_end
            if d_start <= g < d_end:
                pos = (eff_del_s - eff_s) + cum_ilen
                if pos < 0:
                    return 0
                if pos > hap_len:
                    return hap_len
                return pos
            if d_end <= g:
                if d_end > eff_del_s:
                    cum_ilen -= d_end - eff_del_s
                    max_del_end = d_end
            else:
                break

    pos = (g - eff_s) + cum_ilen
    if pos < 0:
        return 0
    if pos > hap_len:
        return hap_len
    return pos


@nb.njit(cache=True)
def _is_sorted_i32(arr: NDArray[np.int32]) -> bool:
    for i in range(arr.shape[0] - 1):
        if arr[i] > arr[i + 1]:
            return False
    return True


def _ref_boundary_to_hap_offset(
    g: int,
    eff_s: int,
    eff_e: int,
    vs: NDArray[np.int32],
    vi: NDArray[np.int32],
    hap_len: int,
) -> int:
    """Map a genomic boundary coordinate ``g`` to its haplotype offset.

    Uses VCF-normalized ``(start, ilen)`` semantics for half-open ``[q_s, q_e)``
    within a haplotype spanning ``[eff_s, eff_e)``. A deletion covering ``g``
    collapses cleanly to the haplotype offset of that deletion's start, keeping
    adjacent half-open spans strictly contiguous and non-overlapping.
    """
    if g <= eff_s:
        return 0
    if g >= eff_e:
        return hap_len

    if vs.shape[0] > 1 and not _is_sorted_i32(vs):
        order = np.argsort(vs, kind="mergesort")
        vs = vs[order]
        vi = vi[order]

    return int(_ref_boundary_to_hap_offset_numba(g, eff_s, eff_e, vs, vi, hap_len))


def _slice_hap_span(
    reg_hap_bytes: bytes,
    vs: NDArray[np.int32],
    vi: NDArray[np.int32],
    eff_s: int,
    eff_e: int,
    q_s: int,
    q_e: int,
) -> bytes:
    """Slice genomic ``[q_s, q_e)`` out of a haplotype spanning ``[eff_s, eff_e)``."""
    if q_e <= q_s:
        return b""
    if q_s == eff_s and q_e == eff_e:
        return reg_hap_bytes
    hap_len = len(reg_hap_bytes)
    ls = _ref_boundary_to_hap_offset(q_s, eff_s, eff_e, vs, vi, hap_len)
    le = _ref_boundary_to_hap_offset(q_e, eff_s, eff_e, vs, vi, hap_len)
    if ls >= le:
        return b""
    return reg_hap_bytes[ls:le]


def dispatch_predictions(
    predictions: SplicePredictor | SplicePredictionSource | str | Path,
) -> tuple[SplicePredictor | None, SplicePredictionSource | None]:
    """Resolve a predictor, source, or file path into ``(predictor, source)``."""
    if isinstance(predictions, (str, Path)):
        path = Path(predictions)
        name = path.name.lower()
        from . import adapters

        if name.endswith(".svar3"):
            return None, adapters.Svar3SpliceSource(path)
        if name.endswith((".vcf", ".vcf.gz", ".bcf")):
            return None, adapters.from_vcf(path)
        if name.endswith(".spliceai2") or name.endswith(".spliceai2.tsv"):
            return None, adapters.from_spliceai2_tsv(path)
        if name.endswith(".zarr"):
            return None, adapters.from_zarr(path)
        if name.endswith(".gvlsplice"):
            return None, adapters.from_gvlsplice(path)
        raise ValueError(
            f"Cannot infer splicing prediction adapter for path {path!r}. "
            "Supported auto-dispatch extensions: .svar3, .vcf/.vcf.gz/.bcf, "
            ".spliceai2, .zarr, .gvlsplice. For generic Parquet/TSV/CSV tables, pass "
            "genvarloader.splicing.from_table(path, kind=..., metadata=...) explicitly."
        )

    if hasattr(predictions, "predict") and callable(predictions.predict):
        return predictions, None  # type: ignore[return-value]
    if hasattr(predictions, "fetch") and callable(predictions.fetch):
        return None, predictions  # type: ignore[return-value]
    raise TypeError(
        "predictions must be a SplicePredictor, SplicePredictionSource, or file path, "
        f"got {type(predictions).__name__}."
    )


def resolve_conditions(
    condition: str | Sequence[str] | None,
    available: tuple[str, ...],
) -> tuple[str, ...]:
    """Validate and normalize requested condition(s) against available metadata."""
    if condition is None:
        return available
    if isinstance(condition, str):
        req = (condition,)
    else:
        req = tuple(condition)
    if len(req) == 0:
        raise ValueError("condition must not be empty.")
    missing = [c for c in req if c not in available]
    if missing:
        raise ValueError(
            f"Requested condition(s) {missing} not in available conditions {list(available)}."
        )
    return req


@dataclass(frozen=True, slots=True)
class _AltSpliceState:
    """Immutable alternative-splicing configuration attached to a Dataset/RefDataset."""

    map: AltSpliceMap
    predictor: SplicePredictor | None
    source: SplicePredictionSource | None
    decoder: SpliceDecoder = field(default_factory=ViterbiDecoder)
    conditions: tuple[str, ...] = ("agnostic",)
    top_k: int = 1
    _warned_narrow_flank: list[bool] = field(
        default_factory=lambda: [False], repr=False, compare=False
    )

    @property
    def metadata_conditions(self) -> tuple[str, ...]:
        return self.conditions

    @property
    def context_flank(self) -> int:
        if self.predictor is not None:
            return int(self.predictor.context_flank)
        return 0

    def subset_to(self, rows: StrIdx | None) -> _AltSpliceState:
        if rows is None:
            return self
        return replace(self, map=self.map.subset_to(rows))

    def to_full(self) -> _AltSpliceState:
        return replace(self, map=self.map.to_full())


def build_alt_splice_state(
    gtf_bed: str | Path | pl.DataFrame,
    region_bed: pl.DataFrame,
    predictions: SplicePredictor | SplicePredictionSource | str | Path | None,
    *,
    condition: str | Sequence[str] | None = None,
    top_k: int = 1,
    decoder: SpliceDecoder | None = None,
    transcript_col: str = "transcript_id",
    exon_order_col: str = "exon_number",
    region_id_col: str | None = None,
) -> _AltSpliceState:
    """Build an :class:`_AltSpliceState` from a GTF BED, region BED, and predictor/source."""
    if predictions is None:
        raise ValueError("predictions must be provided when gtf_bed is not None.")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    if isinstance(gtf_bed, (str, Path)):
        from seqpro.bed import read as read_bedlike

        gtf_df = read_bedlike(gtf_bed)
    else:
        gtf_df = gtf_bed

    alt_map = AltSpliceMap.from_gtf_bed(
        gtf_df,
        region_bed,
        transcript_col=transcript_col,
        exon_order_col=exon_order_col,
        region_id_col=region_id_col,
    )
    predictor, source = dispatch_predictions(predictions)
    meta = predictor.metadata if predictor is not None else source.metadata  # type: ignore[union-attr]
    resolved_conds = resolve_conditions(condition, meta.conditions)
    use_decoder: SpliceDecoder = ViterbiDecoder() if decoder is None else decoder

    return _AltSpliceState(
        map=alt_map,
        predictor=predictor,
        source=source,
        decoder=use_decoder,
        conditions=resolved_conds,
        top_k=top_k,
    )


@nb.njit(cache=True)
def _lift_exon_boundaries_numba(
    ref_exon_starts: NDArray[np.int32],
    ref_exon_ends: NDArray[np.int32],
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    tx_start: int,
    tx_end: int,
    reverse: bool,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Single-call Numba lifting of ref exon boundaries to 5'->3' hap coords."""
    n_s = ref_exon_starts.shape[0]
    n_e = ref_exon_ends.shape[0]
    n_exons = n_s if n_s < n_e else n_e
    if n_exons == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    # Sort (start, end - 1) ascending by start if not already sorted
    s_sorted = np.empty(n_exons, dtype=np.int32)
    e_sorted = np.empty(n_exons, dtype=np.int32)
    for i in range(n_exons):
        s_sorted[i] = ref_exon_starts[i]
        e_sorted[i] = np.int32(ref_exon_ends[i] - 1)
    for i in range(1, n_exons):
        ks = s_sorted[i]
        ke = e_sorted[i]
        j = i - 1
        while j >= 0 and s_sorted[j] > ks:
            s_sorted[j + 1] = s_sorted[j]
            e_sorted[j + 1] = e_sorted[j]
            j -= 1
        s_sorted[j + 1] = ks
        e_sorted[j + 1] = ke

    lifted_starts = _lift_sorted_kernel(
        s_sorted, var_starts, var_ilens, tx_start, tx_end, reverse
    )
    # Check if e_sorted is sorted (always true for non-overlapping exons)
    e_is_sorted = True
    for i in range(n_exons - 1):
        if e_sorted[i] > e_sorted[i + 1]:
            e_is_sorted = False
            break
    if e_is_sorted:
        lifted_last = _lift_sorted_kernel(
            e_sorted, var_starts, var_ilens, tx_start, tx_end, reverse
        )
    else:
        e_order = np.argsort(e_sorted)
        e_tmp = np.empty(n_exons, dtype=np.int32)
        for i in range(n_exons):
            e_tmp[i] = e_sorted[e_order[i]]
        l_tmp = _lift_sorted_kernel(
            e_tmp, var_starts, var_ilens, tx_start, tx_end, reverse
        )
        lifted_last = np.empty(n_exons, dtype=np.int32)
        for i in range(n_exons):
            lifted_last[e_order[i]] = l_tmp[i]

    out_s = np.empty(n_exons, dtype=np.int32)
    out_e = np.empty(n_exons, dtype=np.int32)
    w = 0
    for i in range(n_exons):
        ls = int(lifted_starts[i])
        le = int(lifted_last[i])
        if ls < 0 or le < 0:
            continue
        if ls <= le:
            out_s[w] = np.int32(ls)
            out_e[w] = np.int32(le + 1)
        else:
            out_s[w] = np.int32(le)
            out_e[w] = np.int32(ls + 1)
        w += 1

    if w <= 1:
        return out_s[:w], out_e[:w]

    # Insertion sort by out_s (stable, n_exons is tiny ~5-30)
    res_s = out_s[:w]
    res_e = out_e[:w]
    for i in range(1, w):
        ks = res_s[i]
        ke = res_e[i]
        j = i - 1
        while j >= 0 and res_s[j] > ks:
            res_s[j + 1] = res_s[j]
            res_e[j + 1] = res_e[j]
            j -= 1
        res_s[j + 1] = ks
        res_e[j + 1] = ke
    return res_s, res_e


@nb.njit(cache=True)
def _lift_compiled_deltas_numba(
    pos_in: NDArray[np.int32],
    dp_in: NDArray[np.int32],
    ds_in: NDArray[np.float32],
    ev_in: NDArray[np.int8],
    ci_in: NDArray[np.int16],
    rs_in: NDArray[np.float32],
    as_in: NDArray[np.float32],
    has_rs: bool,
    has_as: bool,
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    tx_start: int,
    tx_end: int,
    hap_len: int,
    reverse: bool,
    filter_active: bool,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.float32],
    NDArray[np.int8],
    NDArray[np.int16],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    """Filter active variants + lift site delta targets + compact in one Numba pass."""
    n = pos_in.shape[0]
    nv = var_starts.shape[0]
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f32 = np.empty(0, dtype=np.float32)
    empty_i8 = np.empty(0, dtype=np.int8)
    empty_i16 = np.empty(0, dtype=np.int16)
    if n == 0 or (filter_active and nv == 0):
        return empty_i32, empty_f32, empty_i8, empty_i16, empty_f32, empty_f32

    # 1. Select active rows and build target_genomic = pos + dp
    sel_idx = np.empty(n, dtype=np.int32)
    targets = np.empty(n, dtype=np.int32)
    m = 0
    for i in range(n):
        p = pos_in[i]
        if filter_active:
            # Binary search p in sorted var_starts
            lo = 0
            hi = nv - 1
            found = False
            while lo <= hi:
                mid = (lo + hi) >> 1
                vm = var_starts[mid]
                if vm < p:
                    lo = mid + 1
                elif vm > p:
                    hi = mid - 1
                else:
                    found = True
                    break
            if not found:
                continue
        sel_idx[m] = np.int32(i)
        targets[m] = np.int32(p + dp_in[i])
        m += 1

    if m == 0:
        return empty_i32, empty_f32, empty_i8, empty_i16, empty_f32, empty_f32

    t_sub = targets[:m]
    is_sorted = True
    for i in range(m - 1):
        if t_sub[i] > t_sub[i + 1]:
            is_sorted = False
            break
    if is_sorted:
        lifted = _lift_sorted_kernel(
            t_sub, var_starts, var_ilens, tx_start, tx_end, reverse
        )
    else:
        order = np.argsort(t_sub)
        t_ord = np.empty(m, dtype=np.int32)
        for i in range(m):
            t_ord[i] = t_sub[order[i]]
        l_ord = _lift_sorted_kernel(
            t_ord, var_starts, var_ilens, tx_start, tx_end, reverse
        )
        lifted = np.empty(m, dtype=np.int32)
        for i in range(m):
            lifted[order[i]] = l_ord[i]

    # 2. Compact rows with 0 <= lifted[i] < hap_len
    k = 0
    for i in range(m):
        lp = lifted[i]
        if 0 <= lp < hap_len:
            k += 1
    if k == 0:
        return empty_i32, empty_f32, empty_i8, empty_i16, empty_f32, empty_f32

    out_pos = np.empty(k, dtype=np.int32)
    out_ds = np.empty(k, dtype=np.float32)
    out_ev = np.empty(k, dtype=np.int8)
    out_ci = np.empty(k, dtype=np.int16)
    out_rs = np.empty(k, dtype=np.float32) if has_rs else empty_f32
    out_as = np.empty(k, dtype=np.float32) if has_as else empty_f32
    w = 0
    for i in range(m):
        lp = lifted[i]
        if 0 <= lp < hap_len:
            src = int(sel_idx[i])
            out_pos[w] = lp
            out_ds[w] = ds_in[src]
            out_ev[w] = ev_in[src]
            out_ci[w] = ci_in[src]
            if has_rs:
                out_rs[w] = rs_in[src]
            if has_as:
                out_as[w] = as_in[src]
            w += 1
    return out_pos, out_ds, out_ev, out_ci, out_rs, out_as


def _lift_exon_boundaries(
    ref_exon_starts: NDArray[np.int32],
    ref_exon_ends: NDArray[np.int32],
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    tx_start: int,
    tx_end: int,
    *,
    reverse: bool,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Lift reference exon ``[start, end)`` boundaries into 5'->3' haplotype coords."""
    n_exons = min(ref_exon_starts.shape[0], ref_exon_ends.shape[0])
    if n_exons == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty

    vs = var_starts
    vi = var_ilens
    if vs.shape[0] > 1 and not _is_sorted_i32(vs):
        order = np.argsort(vs, kind="mergesort")
        vs = vs[order]
        vi = vi[order]
    return _lift_exon_boundaries_numba(
        ref_exon_starts, ref_exon_ends, vs, vi, tx_start, tx_end, reverse
    )


def _lift_genomic_prediction_to_hap(
    pred: SplicePrediction,
    tx_start: int,
    tx_end: int,
    var_starts: NDArray[np.int32],
    var_ilens: NDArray[np.int32],
    hap_len: int,
    *,
    reverse: bool,
    filter_active_variants: bool,
) -> SplicePrediction:
    """Lift a genomic-space ``SplicePrediction`` into 5'->3' haplotype coords ``[0, hap_len)``."""
    if pred.metadata.coord_space != "genomic":
        return pred

    new_deltas = pred.deltas
    if pred.deltas is not None:
        cd = pred.deltas.compiled()
        if cd.n_rows == 0 or (filter_active_variants and var_starts.size == 0):
            new_deltas = VariantDeltas.from_compiled(_EMPTY_COMPILED_DELTAS)
        elif cd.donor_pos is None or cd.acceptor_pos is None:
            vs = var_starts
            vi = var_ilens
            if vs.shape[0] > 1 and not _is_sorted_i32(vs):
                order = np.argsort(vs, kind="mergesort")
                vs = vs[order]
                vi = vi[order]
            empty_f32 = np.empty(0, dtype=np.float32)
            out_pos, out_ds, out_ev, out_ci, out_rs, out_as = (
                _lift_compiled_deltas_numba(
                    cd.pos,
                    cd.delta_pos,
                    cd.delta_score,
                    cd.event_code,
                    cd.cond_idx,
                    cd.ref_score if cd.ref_score is not None else empty_f32,
                    cd.alt_score if cd.alt_score is not None else empty_f32,
                    cd.ref_score is not None,
                    cd.alt_score is not None,
                    vs,
                    vi,
                    tx_start,
                    tx_end,
                    hap_len,
                    reverse,
                    filter_active_variants,
                )
            )
            if out_pos.shape[0] == 0:
                new_deltas = VariantDeltas.from_compiled(_EMPTY_COMPILED_DELTAS)
            else:
                new_deltas = VariantDeltas.from_compiled(
                    _CompiledDeltas(
                        pos=out_pos,
                        delta_pos=np.zeros(out_pos.shape[0], dtype=np.int32),
                        delta_score=out_ds,
                        event_code=out_ev,
                        cond_names=cd.cond_names,
                        cond_idx=out_ci,
                        ref_score=out_rs if cd.ref_score is not None else None,
                        alt_score=out_as if cd.alt_score is not None else None,
                    )
                )
        else:
            if filter_active_variants:
                vs_sorted = (
                    var_starts
                    if var_starts.size <= 1
                    or bool(np.all(var_starts[:-1] <= var_starts[1:]))
                    else np.sort(var_starts)
                )
                idx = np.searchsorted(vs_sorted, cd.pos)
                in_bounds = idx < vs_sorted.size
                idx_safe = np.where(in_bounds, idx, 0)
                active_mask = in_bounds & (vs_sorted[idx_safe] == cd.pos)
                if not np.any(active_mask):
                    new_deltas = VariantDeltas.from_compiled(_EMPTY_COMPILED_DELTAS)
                    sub_idx = None
                else:
                    sub_idx = np.flatnonzero(active_mask)
            else:
                sub_idx = None

            if not (filter_active_variants and sub_idx is None):
                pos_arr = cd.pos if sub_idx is None else cd.pos[sub_idx]
                dp_arr = cd.delta_pos if sub_idx is None else cd.delta_pos[sub_idx]
                ev_arr = cd.event_code if sub_idx is None else cd.event_code[sub_idx]
                ds_arr = cd.delta_score if sub_idx is None else cd.delta_score[sub_idx]
                ci_arr = cd.cond_idx if sub_idx is None else cd.cond_idx[sub_idx]
                rs_arr = (
                    None
                    if cd.ref_score is None
                    else (cd.ref_score if sub_idx is None else cd.ref_score[sub_idx])
                )
                as_arr = (
                    None
                    if cd.alt_score is None
                    else (cd.alt_score if sub_idx is None else cd.alt_score[sub_idx])
                )

                target_genomic = (pos_arr + dp_arr).astype(np.int32)
                lifted_site = lift_ref_to_hap(
                    target_genomic,
                    var_starts,
                    var_ilens,
                    tx_start,
                    tx_end,
                    reverse=reverse,
                )
                if cd.donor_pos is not None and cd.acceptor_pos is not None:
                    is_jxn = (ev_arr == EV_JXN_GAIN) | (ev_arr == EV_JXN_LOSS)
                    d_raw = cd.donor_pos if sub_idx is None else cd.donor_pos[sub_idx]
                    a_raw = (
                        cd.acceptor_pos if sub_idx is None else cd.acceptor_pos[sub_idx]
                    )
                    lifted_d = lift_ref_to_hap(
                        d_raw,
                        var_starts,
                        var_ilens,
                        tx_start,
                        tx_end,
                        reverse=reverse,
                    )
                    lifted_a = lift_ref_to_hap(
                        a_raw,
                        var_starts,
                        var_ilens,
                        tx_start,
                        tx_end,
                        reverse=reverse,
                    )
                    keep_jxn = (
                        is_jxn
                        & (lifted_d >= 0)
                        & (lifted_a >= 0)
                        & (lifted_d < lifted_a)
                        & (lifted_a < hap_len)
                    )
                    keep_site = (~is_jxn) & (lifted_site >= 0) & (lifted_site < hap_len)
                    keep = keep_jxn | keep_site
                    if not np.any(keep):
                        new_deltas = VariantDeltas.from_compiled(_EMPTY_COMPILED_DELTAS)
                    else:
                        new_pos_all = np.where(is_jxn, lifted_d, lifted_site).astype(
                            np.int32
                        )
                        kept_pos = new_pos_all[keep]
                        kept_d = np.where(is_jxn[keep], lifted_d[keep], -1).astype(
                            np.int32
                        )
                        kept_a = np.where(is_jxn[keep], lifted_a[keep], -1).astype(
                            np.int32
                        )
                        new_deltas = VariantDeltas.from_compiled(
                            _CompiledDeltas(
                                pos=kept_pos,
                                delta_pos=np.zeros(kept_pos.shape[0], dtype=np.int32),
                                delta_score=ds_arr[keep],
                                event_code=ev_arr[keep],
                                cond_names=cd.cond_names,
                                cond_idx=ci_arr[keep],
                                donor_pos=kept_d,
                                acceptor_pos=kept_a,
                                ref_score=None if rs_arr is None else rs_arr[keep],
                                alt_score=None if as_arr is None else as_arr[keep],
                            )
                        )
                else:
                    keep = (lifted_site >= 0) & (lifted_site < hap_len)
                    if not np.any(keep):
                        new_deltas = VariantDeltas.from_compiled(_EMPTY_COMPILED_DELTAS)
                    else:
                        lifted_kept = lifted_site[keep]
                        new_deltas = VariantDeltas.from_compiled(
                            _CompiledDeltas(
                                pos=lifted_kept,
                                delta_pos=np.zeros(
                                    lifted_kept.shape[0], dtype=np.int32
                                ),
                                delta_score=ds_arr[keep],
                                event_code=ev_arr[keep],
                                cond_names=cd.cond_names,
                                cond_idx=ci_arr[keep],
                                ref_score=None if rs_arr is None else rs_arr[keep],
                                alt_score=None if as_arr is None else as_arr[keep],
                            )
                        )

    new_sites = pred.sites
    if pred.sites is not None and pred.sites.positions is not None:
        sites = pred.sites
        assert sites.positions is not None
        lifted_pos = lift_ref_to_hap(
            sites.positions,
            var_starts,
            var_ilens,
            tx_start,
            tx_end,
            reverse=reverse,
        )
        keep_idx = np.flatnonzero((lifted_pos >= 0) & (lifted_pos < hap_len))
        if keep_idx.size > 0:
            order = keep_idx[np.argsort(lifted_pos[keep_idx], kind="mergesort")]
        else:
            order = keep_idx
        new_pos = lifted_pos[order].astype(np.int32, copy=False)
        new_sites = SiteSignals(
            donor=sites.donor[:, order] if sites.donor is not None else None,
            acceptor=sites.acceptor[:, order] if sites.acceptor is not None else None,
            splice_any=(
                sites.splice_any[:, order] if sites.splice_any is not None else None
            ),
            donor_usage=(
                sites.donor_usage[:, order] if sites.donor_usage is not None else None
            ),
            acceptor_usage=(
                sites.acceptor_usage[:, order]
                if sites.acceptor_usage is not None
                else None
            ),
            intron_retention=(
                sites.intron_retention[:, order]
                if sites.intron_retention is not None
                else None
            ),
            positions=new_pos,
        )

    new_junctions = pred.junctions
    if pred.junctions is not None:
        jxn = pred.junctions
        if jxn.intron_starts.size > 0:
            if reverse:
                gen_d = jxn.intron_ends.astype(np.int32, copy=False)
                gen_a = (jxn.intron_starts - np.int32(1)).astype(np.int32, copy=False)
            else:
                gen_d = (jxn.intron_starts - np.int32(1)).astype(np.int32, copy=False)
                gen_a = jxn.intron_ends.astype(np.int32, copy=False)
            lifted_d = lift_ref_to_hap(
                gen_d,
                var_starts,
                var_ilens,
                tx_start,
                tx_end,
                reverse=reverse,
            )
            lifted_a = lift_ref_to_hap(
                gen_a,
                var_starts,
                var_ilens,
                tx_start,
                tx_end,
                reverse=reverse,
            )
            new_s = (lifted_d + np.int32(1)).astype(np.int32, copy=False)
            new_e = lifted_a.astype(np.int32, copy=False)
            keep_j = (
                (lifted_d >= 0)
                & (lifted_a >= 0)
                & (new_s > 0)
                & (new_s < new_e)
                & (new_e < hap_len)
            )
            new_junctions = JunctionEdges(
                intron_starts=new_s[keep_j].copy(),
                intron_ends=new_e[keep_j].copy(),
                scores=jxn.scores[:, keep_j].copy(),
            )

    m_in = pred.metadata
    hap_meta = SpliceMetadata(
        model_id=m_in.model_id,
        score_scale=m_in.score_scale,
        conditions=m_in.conditions,
        coord_space="haplotype",
        site_anchor=m_in.site_anchor,
        assembly=m_in.assembly,
        annotation_version=m_in.annotation_version,
    )
    return SplicePrediction(
        metadata=hap_meta,
        sites=new_sites,
        junctions=new_junctions,
        deltas=new_deltas,
    )


def _extract_svar_hap_variants(
    haps: Any,
    flat_idx: NDArray[np.intp],
    regions_arr: NDArray[np.int32],
    is_svar3: bool,
    ploidy: int,
) -> tuple[list[NDArray[np.int32]], list[NDArray[np.int32]]]:
    """Extract per-query-haplotype ``(var_starts, var_ilens)`` arrays in C-order."""
    n_q = int(len(flat_idx))
    v_fields = list(haps.var_fields)
    for req in ("start", "ilen"):
        if req not in v_fields:
            v_fields.append(req)
    var_haps = replace(haps, var_fields=v_fields)

    if is_svar3:
        from .._dataset._svar3_variants import svar3_variants_flat

        fv = svar3_variants_flat(var_haps, flat_idx, regions_arr)
    else:
        from .._dataset._flat_variants import get_variants_flat

        fv = get_variants_flat(var_haps, flat_idx, regions_arr)

    start_flat = fv.fields["start"]
    ilen_flat = fv.fields["ilen"]
    starts_all = np.asarray(start_flat.data, dtype=np.int32)
    ilens_all = np.asarray(ilen_flat.data, dtype=np.int32)
    offsets = np.asarray(start_flat.offsets, dtype=np.int64).reshape(-1)

    starts_list: list[NDArray[np.int32]] = []
    ilens_list: list[NDArray[np.int32]] = []
    n_cells = n_q * ploidy
    for c in range(n_cells):
        s = int(offsets[c])
        e = int(offsets[c + 1])
        starts_list.append(starts_all[s:e])
        ilens_list.append(ilens_all[s:e])
    return starts_list, ilens_list


def _pack_ragged_bytes(
    seq_list: list[bytes],
    shape: tuple[int | None, ...],
    *,
    flat_output: bool,
) -> Ragged[np.bytes_] | FlatRagged:
    n = len(seq_list)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    if n > 0:
        lengths = np.fromiter((len(b) for b in seq_list), dtype=np.int64, count=n)
        np.cumsum(lengths, out=offsets[1:])
        total = int(offsets[n])
    else:
        total = 0
    data = np.empty(total, dtype=np.dtype("S1"))
    if total > 0:
        mv = memoryview(data).cast("B")
        pos = 0
        for b in seq_list:
            blen = len(b)
            if blen > 0:
                end = pos + blen
                mv[pos:end] = b
                pos = end
        mv.release()
    fr = FlatRagged.from_offsets(data, shape, offsets)  # type: ignore[arg-type]
    return fr if flat_output else fr.to_ragged()


def _pack_ragged_int32(
    arr_list: list[NDArray[np.int32]],
    shape: tuple[int | None, ...],
) -> Ragged[np.int32]:
    lengths = np.fromiter(
        (int(a.shape[0]) for a in arr_list), dtype=np.int64, count=len(arr_list)
    )
    offsets = np.empty(len(arr_list) + 1, dtype=np.int64)
    offsets[0] = 0
    if len(arr_list) > 0:
        np.cumsum(lengths, out=offsets[1:])
        data = np.concatenate(arr_list).astype(np.int32, copy=False)
    else:
        data = np.empty(0, dtype=np.int32)
    return Ragged.from_offsets(data, shape, offsets)


def _parse_sample_idx(
    idx_s: StrIdx,
    n_samples: int,
    s2i_map: Any = None,
    sample_subset_idxs: NDArray[np.integer] | None = None,
) -> tuple[NDArray[np.intp], tuple[int, ...] | None, bool]:
    from .._dataset._indexing import _stridx_uses_names, s2i

    scalar_str = isinstance(idx_s, str)
    if s2i_map is not None and _stridx_uses_names(idx_s, s2i_map):
        resolved = s2i(idx_s, s2i_map)
        if sample_subset_idxs is not None:
            from .._dataset._indexing import _global_input_idxs_to_subset_positions

            resolved = _global_input_idxs_to_subset_positions(
                resolved,
                sample_subset_idxs,
                int(len(s2i_map.keys)),
                "Sample",
            )
        if scalar_str:
            val = int(np.asarray(resolved).reshape(-1)[0])
            return np.array([val], dtype=np.intp), None, True
        idx_s = resolved

    if isinstance(idx_s, (int, np.integer)):
        val = int(idx_s)
        if val < 0:
            val += n_samples
        if val < 0 or val >= n_samples:
            raise IndexError(
                f"Sample index {int(idx_s)} out of bounds for axis with size {n_samples}."
            )
        return np.array([val], dtype=np.intp), None, True
    if isinstance(idx_s, slice):
        return np.arange(n_samples, dtype=np.intp)[idx_s], None, False
    arr = np.asarray(idx_s)
    if arr.dtype == np.bool_:
        if arr.ndim != 1 or arr.shape[0] != n_samples:
            raise IndexError(
                f"Boolean sample mask must be 1-D of length {n_samples}, got shape {arr.shape}."
            )
        return np.flatnonzero(arr).astype(np.intp), None, False
    reshape = arr.shape if arr.ndim > 1 else None
    flat = arr.ravel().astype(np.intp)
    flat = np.where(flat < 0, flat + n_samples, flat)
    if flat.size > 0 and (int(flat.min()) < 0 or int(flat.max()) >= n_samples):
        raise IndexError(f"Sample index out of bounds for axis with size {n_samples}.")
    return flat, reshape, False


def _run_alt_splice_decode(
    alt: _AltSpliceState,
    hap_seqs: list[bytes],
    full_seqs: list[bytes],
    strands: NDArray[np.int8],
    tx_starts: NDArray[np.int32],
    tx_ends: NDArray[np.int32],
    tx_contig_idxs: NDArray[np.int32],
    tx_contig_names: list[str],
    tx_ref_ex_s: list[NDArray[np.int32]],
    tx_ref_ex_e: list[NDArray[np.int32]],
    var_starts_per_hap: list[NDArray[np.int32]],
    var_ilens_per_hap: list[NDArray[np.int32]],
    samples: list[str],
    ploidy: int,
    *,
    rc_neg: bool,
) -> tuple[
    list[bytes], NDArray[np.float32], list[NDArray[np.int32]], list[NDArray[np.int32]]
]:
    n_tx = len(tx_starts)
    n_s = len(samples)
    conds = alt.conditions
    n_c = len(conds)
    k = alt.top_k

    # 1. Obtain predictions
    if alt.predictor is not None:
        preds_per_hap = alt.predictor.predict(
            full_seqs,
            np.repeat(strands, n_s * ploidy).astype(np.int8),
            conditions=conds,
        )
        full_seqs.clear()
        expected = n_tx * n_s * ploidy
        if len(preds_per_hap) != expected:
            raise ValueError(
                f"Predictor returned {len(preds_per_hap)} predictions, expected {expected}."
            )
    else:
        assert alt.source is not None
        regions_arr = np.column_stack(
            [tx_contig_idxs, tx_starts, tx_ends, strands.astype(np.int32)]
        ).astype(np.int32)
        fetched = alt.source.fetch(
            regions_arr,
            tx_contig_names,
            samples,
            ploidy,
            conditions=conds,
        )
        if alt.source.is_sample_agnostic:
            if len(fetched) != n_tx:
                raise ValueError(
                    f"Sample-agnostic source returned {len(fetched)} predictions, expected {n_tx}."
                )
            preds_per_hap = []
            for t in range(n_tx):
                base_pred = fetched[t]
                tx_s = int(tx_starts[t])
                tx_e = int(tx_ends[t])
                rev = rc_neg and int(strands[t]) == -1
                for s_i in range(n_s):
                    for p_i in range(ploidy):
                        h_idx = (t * n_s + s_i) * ploidy + p_i
                        if base_pred.metadata.coord_space == "genomic":
                            h_pred = _lift_genomic_prediction_to_hap(
                                base_pred,
                                tx_s,
                                tx_e,
                                var_starts_per_hap[h_idx],
                                var_ilens_per_hap[h_idx],
                                len(hap_seqs[h_idx]),
                                reverse=rev,
                                filter_active_variants=True,
                            )
                        else:
                            h_pred = base_pred
                        preds_per_hap.append(h_pred)
        else:
            expected = n_tx * n_s * ploidy
            if len(fetched) != expected:
                raise ValueError(
                    f"Per-haplotype source returned {len(fetched)} predictions, expected {expected}."
                )
            preds_per_hap = []
            for t in range(n_tx):
                tx_s = int(tx_starts[t])
                tx_e = int(tx_ends[t])
                rev = rc_neg and int(strands[t]) == -1
                for s_i in range(n_s):
                    for p_i in range(ploidy):
                        h_idx = (t * n_s + s_i) * ploidy + p_i
                        h_pred = fetched[h_idx]
                        if h_pred.metadata.coord_space == "genomic":
                            h_pred = _lift_genomic_prediction_to_hap(
                                h_pred,
                                tx_s,
                                tx_e,
                                var_starts_per_hap[h_idx],
                                var_ilens_per_hap[h_idx],
                                len(hap_seqs[h_idx]),
                                reverse=rev,
                                filter_active_variants=False,
                            )
                        preds_per_hap.append(h_pred)

    # 2. Decode each (tx, sample, ploid, cond)
    out_seqs: list[bytes] = []
    out_weights = np.zeros((n_tx, n_s, ploidy, n_c, k), dtype=np.float32)
    out_ex_s: list[NDArray[np.int32]] = []
    out_ex_e: list[NDArray[np.int32]] = []

    for t in range(n_tx):
        tx_s = int(tx_starts[t])
        tx_e = int(tx_ends[t])
        rev = rc_neg and int(strands[t]) == -1
        raw_ex_s = tx_ref_ex_s[t]
        raw_ex_e = tx_ref_ex_e[t]
        for s_i in range(n_s):
            for p_i in range(ploidy):
                h_idx = (t * n_s + s_i) * ploidy + p_i
                pred = preds_per_hap[h_idx]
                lifted_s, lifted_e = _lift_exon_boundaries(
                    raw_ex_s,
                    raw_ex_e,
                    var_starts_per_hap[h_idx],
                    var_ilens_per_hap[h_idx],
                    tx_s,
                    tx_e,
                    reverse=rev,
                )
                for c_i in range(n_c):
                    seqs_k, w_k, ex_s_k, ex_e_k = alt.decoder.decode(
                        hap_seqs[h_idx],
                        lifted_s,
                        lifted_e,
                        pred,
                        top_k=k,
                        condition_idx=c_i,
                    )
                    out_seqs.extend(seqs_k)
                    out_weights[t, s_i, p_i, c_i, :] = w_k
                    out_ex_s.extend(ex_s_k)
                    out_ex_e.extend(ex_e_k)

    return out_seqs, out_weights, out_ex_s, out_ex_e


def _wrap_alt_splice_output(
    out_seqs: list[bytes],
    out_weights: NDArray[np.float32],
    out_ex_s: list[NDArray[np.int32]],
    out_ex_e: list[NDArray[np.int32]],
    *,
    leading_shape: tuple[int, ...],
    n_c: int,
    top_k: int,
    flat_output: bool,
    squeeze_tx: bool,
    squeeze_s: bool,
    has_sample_axis: bool,
) -> Ragged[np.bytes_] | FlatRagged | SplicedIsoforms:
    if top_k == 1:
        seq_shape: tuple[int | None, ...] = (
            (*leading_shape, n_c, None) if n_c > 1 else (*leading_shape, None)
        )
        packed = _pack_ragged_bytes(out_seqs, seq_shape, flat_output=flat_output)
        if squeeze_tx:
            packed = packed.squeeze(0)  # type: ignore[assignment]
        if has_sample_axis and squeeze_s:
            ax = 0 if squeeze_tx else 1
            packed = packed.squeeze(ax)  # type: ignore[assignment]
        return packed

    full_shape: tuple[int | None, ...] = (
        (*leading_shape, n_c, top_k, None) if n_c > 1 else (*leading_shape, top_k, None)
    )
    w_shape: tuple[int, ...] = (
        (*leading_shape, n_c, top_k) if n_c > 1 else (*leading_shape, top_k)
    )
    seqs_rag = _pack_ragged_bytes(out_seqs, full_shape, flat_output=False)
    assert isinstance(seqs_rag, Ragged)
    ex_s_rag = _pack_ragged_int32(out_ex_s, full_shape)
    ex_e_rag = _pack_ragged_int32(out_ex_e, full_shape)
    weights = out_weights.reshape(w_shape)

    if squeeze_tx:
        seqs_rag = seqs_rag.squeeze(0)
        ex_s_rag = ex_s_rag.squeeze(0)
        ex_e_rag = ex_e_rag.squeeze(0)
        weights = np.squeeze(weights, axis=0)
    if has_sample_axis and squeeze_s:
        ax = 0 if squeeze_tx else 1
        seqs_rag = seqs_rag.squeeze(ax)
        ex_s_rag = ex_s_rag.squeeze(ax)
        ex_e_rag = ex_e_rag.squeeze(ax)
        weights = np.squeeze(weights, axis=ax)

    return SplicedIsoforms(
        seqs=seqs_rag,
        weights=weights,
        exon_starts=ex_s_rag,
        exon_ends=ex_e_rag,
    )


def getitem_alt_spliced(
    view: QueryView,
    idx: Any,
    alt: _AltSpliceState,
) -> Ragged[np.bytes_] | FlatRagged | SplicedIsoforms:
    """Execute an alt-spliced query on a :class:`Dataset`."""
    from .._dataset._haps import Haps
    from .._dataset._svar3_haps import Svar3Haps

    if isinstance(idx, tuple):
        if len(idx) == 1:
            r_raw, s_raw = idx[0], slice(None)
        elif len(idx) == 2:
            r_raw, s_raw = idx
        else:
            raise IndexError(f"Too many indices for Dataset: {len(idx)}")
    else:
        r_raw, s_raw = idx, slice(None)

    tx_abs_idxs, out_reshape_tx, squeeze_tx = alt.map.parse_rows(r_raw)
    all_samples = view.idxer.samples
    sample_subset = view.idxer.sample_subset_idxs
    s_local, _out_reshape_s, squeeze_s = _parse_sample_idx(
        s_raw,
        len(all_samples),
        s2i_map=view.idxer.s2i_map,
        sample_subset_idxs=sample_subset,
    )
    sel_samples = [all_samples[int(i)] for i in s_local]
    n_tx = int(len(tx_abs_idxs))
    n_s = len(sel_samples)

    haps = view.recon
    if not isinstance(haps, Haps):
        raise ValueError(
            "with_alt_splicing on Dataset requires a haplotype/genotype source."
        )
    reference = haps.reference
    if reference is None:
        raise ValueError("with_alt_splicing requires a reference genome.")
    is_svar3 = isinstance(haps, Svar3Haps)
    ploidy = int(haps.stored_ploidy)
    flank = alt.context_flank

    if n_tx == 0 or n_s == 0:
        lead_shape = (
            (*out_reshape_tx, n_s, ploidy)
            if out_reshape_tx is not None
            else (n_tx, n_s, ploidy)
        )
        n_c = len(alt.conditions)
        return _wrap_alt_splice_output(
            [],
            np.zeros((n_tx, n_s, ploidy, n_c, alt.top_k), dtype=np.float32),
            [],
            [],
            leading_shape=lead_shape,
            n_c=n_c,
            top_k=alt.top_k,
            flat_output=view.flat_output,
            squeeze_tx=squeeze_tx,
            squeeze_s=squeeze_s,
            has_sample_axis=True,
        )

    full_map = alt.map.to_full()
    tx_to_reg = full_map.tx_to_region[tx_abs_idxs]
    tx_spans = full_map.tx_spans[tx_abs_idxs]
    tx_strands = full_map.tx_strands[tx_abs_idxs]
    tx_starts = tx_spans[:, 0].astype(np.int32)
    tx_ends = tx_spans[:, 1].astype(np.int32)

    tx_ref_ex_s: list[NDArray[np.int32]] = []
    tx_ref_ex_e: list[NDArray[np.int32]] = []
    for t_abs in tx_abs_idxs:
        s_off = int(full_map.ref_exon_starts.offsets[int(t_abs)])
        e_off = int(full_map.ref_exon_starts.offsets[int(t_abs) + 1])
        tx_ref_ex_s.append(
            np.asarray(full_map.ref_exon_starts.data[s_off:e_off], dtype=np.int32)
        )
        s_off2 = int(full_map.ref_exon_ends.offsets[int(t_abs)])
        e_off2 = int(full_map.ref_exon_ends.offsets[int(t_abs) + 1])
        tx_ref_ex_e.append(
            np.asarray(full_map.ref_exon_ends.data[s_off2:e_off2], dtype=np.int32)
        )

    # Map input BED/sample indices through on-disk index tables.
    disk_reg = np.asarray(view.idxer.full_region_idxs[tx_to_reg], dtype=np.intp)
    abs_s_idxs = s_local if sample_subset is None else sample_subset[s_local]
    disk_s = np.asarray(view.idxer.full_sample_idxs[abs_s_idxs], dtype=np.intp)
    full_n_s = view.idxer.full_shape[1]
    reg_grid = np.repeat(disk_reg, n_s)
    s_grid = np.tile(disk_s, n_tx)
    flat_idx = (reg_grid * full_n_s + s_grid).astype(np.intp)
    reg_arr = view.full_regions[reg_grid].copy()

    # On SVAR3, expand the query window to cover [tx_start - flank, tx_end + flank)
    # clamped to [0, contig_len) so variants inside the flank are reconstructed.
    query_haps = haps
    if is_svar3 and flank > 0:
        exp_input = haps.input_regions.copy()
        for t in range(n_tx):
            dr = int(disk_reg[t])
            ci = int(view.full_regions[dr, 0])
            c_len = int(reference.offsets[ci + 1] - reference.offsets[ci])
            reg_s = int(view.full_regions[dr, 1])
            reg_e = int(view.full_regions[dr, 2])
            eff_s = max(0, min(reg_s, int(tx_starts[t]) - flank))
            eff_e = min(c_len, max(reg_e, int(tx_ends[t]) + flank))
            row_start = t * n_s
            row_end = row_start + n_s
            reg_arr[row_start:row_end, 1] = np.int32(eff_s)
            reg_arr[row_start:row_end, 2] = np.int32(eff_e)
            exp_input[dr, 1] = np.int32(min(int(exp_input[dr, 1]), eff_s))
            exp_input[dr, 2] = np.int32(max(int(exp_input[dr, 2]), eff_e))
        query_haps = replace(haps, input_regions=exp_input, windows=None)

    # Reconstruct containing region haplotypes in genomic '+' orientation (to_rc=None)
    raw_haps, *_ = query_haps.get_haps_and_shifts(
        idx=flat_idx,
        regions=reg_arr,
        output_length="ragged",
        rng=view.rng,
        deterministic=True,
        splice_plan=None,
        to_rc=None,
    )
    var_starts_per_hap, var_ilens_per_hap = _extract_svar_hap_variants(
        query_haps, flat_idx, reg_arr, is_svar3, ploidy
    )

    # Extract contig metadata (pass full contig table so regions_arr[:, 0] indexes cleanly)
    contigs = list(reference.contigs)
    tx_contig_idxs = view.full_regions[disk_reg, 0].astype(np.int32)

    # Slice transcript span [tx_start, tx_end) + variant-aware flanks from raw_data
    need_full_seqs = alt.predictor is not None
    raw_data = np.ascontiguousarray(raw_haps.data)
    raw_mv = memoryview(raw_data).cast("B")
    raw_offsets = np.asarray(raw_haps.offsets, dtype=np.int64).reshape(-1)
    hap_seqs: list[bytes] = []
    full_seqs: list[bytes] = []
    warned_this_call = False

    for t in range(n_tx):
        disk_reg_i = int(disk_reg[t])
        ci = int(tx_contig_idxs[t])
        orig_reg_s = int(view.full_regions[disk_reg_i, 1])
        orig_reg_e = int(view.full_regions[disk_reg_i, 2])
        eff_s = int(reg_arr[t * n_s, 1])
        eff_e = int(reg_arr[t * n_s, 2])
        tx_s = int(tx_starts[t])
        tx_e = int(tx_ends[t])
        rev = view.rc_neg and int(tx_strands[t]) == -1

        if (
            not is_svar3
            and flank > 0
            and (tx_s - flank < orig_reg_s or tx_e + flank > orig_reg_e)
            and not alt._warned_narrow_flank[0]
            and not warned_this_call
        ):
            warnings.warn(
                "One or more BED regions are narrower than [tx_start - context_flank, "
                "tx_end + context_flank); outer flanks were padded from ds.reference "
                "(with N-padding past contig bounds). For variant-aware flanks on "
                "SVAR1/2, widen the BED regions.",
                UserWarning,
                stacklevel=3,
            )
            alt._warned_narrow_flank[0] = True
            warned_this_call = True

        left_pad_ref = (
            _extract_ref_slice(reference, ci, tx_s - flank, eff_s)
            if need_full_seqs and flank > 0 and tx_s - flank < eff_s
            else b""
        )
        right_pad_ref = (
            _extract_ref_slice(reference, ci, eff_e, tx_e + flank)
            if need_full_seqs and flank > 0 and tx_e + flank > eff_e
            else b""
        )

        left_hap_s = max(eff_s, tx_s - flank)
        right_hap_e = min(eff_e, tx_e + flank)

        for s_i in range(n_s):
            q_idx = t * n_s + s_i
            for p_i in range(ploidy):
                cell = q_idx * ploidy + p_i
                b_s = int(raw_offsets[cell])
                b_e = int(raw_offsets[cell + 1])
                hap_len = b_e - b_s

                vs = var_starts_per_hap[cell]
                vi = var_ilens_per_hap[cell]
                if vs.shape[0] > 1 and not _is_sorted_i32(vs):
                    order = np.argsort(vs, kind="mergesort")
                    vs = vs[order]
                    vi = vi[order]

                if tx_s == eff_s and tx_e == eff_e:
                    ls_tx = 0
                    le_tx = hap_len
                else:
                    ls_tx = int(
                        _ref_boundary_to_hap_offset_numba(
                            tx_s, eff_s, eff_e, vs, vi, hap_len
                        )
                    )
                    le_tx = int(
                        _ref_boundary_to_hap_offset_numba(
                            tx_e, eff_s, eff_e, vs, vi, hap_len
                        )
                    )
                inner = (
                    bytes(raw_mv[b_s + ls_tx : b_s + le_tx]) if ls_tx < le_tx else b""
                )
                inner_5p = _revcomp_bytes(inner) if rev else inner
                hap_seqs.append(inner_5p)

                if need_full_seqs:
                    if flank > 0:
                        if left_hap_s < tx_s:
                            ls_l = int(
                                _ref_boundary_to_hap_offset_numba(
                                    left_hap_s, eff_s, eff_e, vs, vi, hap_len
                                )
                            )
                            left_hap_seq = (
                                bytes(raw_mv[b_s + ls_l : b_s + ls_tx])
                                if ls_l < ls_tx
                                else b""
                            )
                        else:
                            left_hap_seq = b""

                        if tx_e < right_hap_e:
                            le_r = int(
                                _ref_boundary_to_hap_offset_numba(
                                    right_hap_e, eff_s, eff_e, vs, vi, hap_len
                                )
                            )
                            right_hap_seq = (
                                bytes(raw_mv[b_s + le_tx : b_s + le_r])
                                if le_tx < le_r
                                else b""
                            )
                        else:
                            right_hap_seq = b""

                        left_flank_seq = left_pad_ref + left_hap_seq
                        right_flank_seq = right_hap_seq + right_pad_ref
                        if len(left_flank_seq) > flank:
                            left_flank_seq = left_flank_seq[-flank:]
                        elif len(left_flank_seq) < flank:
                            left_flank_seq = (
                                b"N" * (flank - len(left_flank_seq))
                            ) + left_flank_seq

                        if len(right_flank_seq) > flank:
                            right_flank_seq = right_flank_seq[:flank]
                        elif len(right_flank_seq) < flank:
                            right_flank_seq = right_flank_seq + (
                                b"N" * (flank - len(right_flank_seq))
                            )
                        if rev:
                            full_seq = (
                                _revcomp_bytes(right_flank_seq)
                                + inner_5p
                                + _revcomp_bytes(left_flank_seq)
                            )
                        else:
                            full_seq = left_flank_seq + inner_5p + right_flank_seq
                    else:
                        full_seq = inner_5p
                    full_seqs.append(full_seq)

    raw_mv.release()
    del raw_haps, raw_data, raw_mv

    out_seqs, out_weights, out_ex_s, out_ex_e = _run_alt_splice_decode(
        alt=alt,
        hap_seqs=hap_seqs,
        full_seqs=full_seqs,
        strands=tx_strands,
        tx_starts=tx_starts,
        tx_ends=tx_ends,
        tx_contig_idxs=tx_contig_idxs,
        tx_contig_names=contigs,
        tx_ref_ex_s=tx_ref_ex_s,
        tx_ref_ex_e=tx_ref_ex_e,
        var_starts_per_hap=var_starts_per_hap,
        var_ilens_per_hap=var_ilens_per_hap,
        samples=sel_samples,
        ploidy=ploidy,
        rc_neg=view.rc_neg,
    )

    lead_shape = (
        (*out_reshape_tx, n_s, ploidy)
        if out_reshape_tx is not None
        else (n_tx, n_s, ploidy)
    )
    return _wrap_alt_splice_output(
        out_seqs,
        out_weights,
        out_ex_s,
        out_ex_e,
        leading_shape=lead_shape,
        n_c=len(alt.conditions),
        top_k=alt.top_k,
        flat_output=view.flat_output,
        squeeze_tx=squeeze_tx,
        squeeze_s=squeeze_s,
        has_sample_axis=True,
    )


def getitem_ref_alt_spliced(
    ref_ds: Any,
    idx: Idx,
    alt: _AltSpliceState,
) -> Ragged[np.bytes_] | FlatRagged | SplicedIsoforms:
    """Execute an alt-spliced query on a :class:`RefDataset`."""
    tx_abs_idxs, out_reshape_tx, squeeze_tx = alt.map.parse_rows(idx)
    n_tx = int(len(tx_abs_idxs))
    reference = ref_ds.reference
    full_map = alt.map.to_full()
    tx_to_reg = full_map.tx_to_region[tx_abs_idxs]
    tx_spans = full_map.tx_spans[tx_abs_idxs]
    tx_strands = full_map.tx_strands[tx_abs_idxs]
    tx_starts = tx_spans[:, 0].astype(np.int32)
    tx_ends = tx_spans[:, 1].astype(np.int32)
    flank = alt.context_flank
    rc_neg = bool(ref_ds.rc_neg)

    from .._dataset._utils import bed_to_regions

    all_regions = bed_to_regions(ref_ds.full_bed, reference.c_map)
    tx_contig_idxs = all_regions[tx_to_reg, 0].astype(np.int32)
    contigs = list(reference.contigs)

    tx_ref_ex_s: list[NDArray[np.int32]] = []
    tx_ref_ex_e: list[NDArray[np.int32]] = []
    hap_seqs: list[bytes] = []
    full_seqs: list[bytes] = []
    empty_i32 = np.empty(0, dtype=np.int32)

    for i, t_abs in enumerate(tx_abs_idxs):
        s_off = int(full_map.ref_exon_starts.offsets[int(t_abs)])
        e_off = int(full_map.ref_exon_starts.offsets[int(t_abs) + 1])
        tx_ref_ex_s.append(
            np.asarray(full_map.ref_exon_starts.data[s_off:e_off], dtype=np.int32)
        )
        s_off2 = int(full_map.ref_exon_ends.offsets[int(t_abs)])
        e_off2 = int(full_map.ref_exon_ends.offsets[int(t_abs) + 1])
        tx_ref_ex_e.append(
            np.asarray(full_map.ref_exon_ends.data[s_off2:e_off2], dtype=np.int32)
        )

        ci = int(tx_contig_idxs[i])
        tx_s = int(tx_starts[i])
        tx_e = int(tx_ends[i])
        raw_inner = _extract_ref_slice(reference, ci, tx_s, tx_e)
        left_f = (
            _extract_ref_slice(reference, ci, tx_s - flank, tx_s) if flank > 0 else b""
        )
        right_f = (
            _extract_ref_slice(reference, ci, tx_e, tx_e + flank) if flank > 0 else b""
        )
        if rc_neg and int(tx_strands[i]) == -1:
            inner_5p = _revcomp_bytes(raw_inner)
            full_seq = _revcomp_bytes(right_f) + inner_5p + _revcomp_bytes(left_f)
        else:
            inner_5p = raw_inner
            full_seq = left_f + inner_5p + right_f
        hap_seqs.append(inner_5p)
        full_seqs.append(full_seq)

    out_seqs, out_weights, out_ex_s, out_ex_e = _run_alt_splice_decode(
        alt=alt,
        hap_seqs=hap_seqs,
        full_seqs=full_seqs,
        strands=tx_strands,
        tx_starts=tx_starts,
        tx_ends=tx_ends,
        tx_contig_idxs=tx_contig_idxs,
        tx_contig_names=contigs,
        tx_ref_ex_s=tx_ref_ex_s,
        tx_ref_ex_e=tx_ref_ex_e,
        var_starts_per_hap=[empty_i32] * n_tx,
        var_ilens_per_hap=[empty_i32] * n_tx,
        samples=["__ref__"],
        ploidy=1,
        rc_neg=rc_neg,
    )

    lead_shape = out_reshape_tx if out_reshape_tx is not None else (n_tx,)
    return _wrap_alt_splice_output(
        out_seqs,
        out_weights,
        out_ex_s,
        out_ex_e,
        leading_shape=lead_shape,
        n_c=len(alt.conditions),
        top_k=alt.top_k,
        flat_output=False,
        squeeze_tx=squeeze_tx,
        squeeze_s=False,
        has_sample_axis=False,
    )
