from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..genvarloader import (
    splicing_backtrack_to_exons as _backtrack_to_exons_rust,
    splicing_build_dense_ir_prefix as _build_dense_ir_prefix_rust,
    splicing_build_jxn_nodes_and_idx as _build_jxn_nodes_and_idx_rust,
    splicing_build_nodes_and_logits as _build_nodes_and_logits_rust,
    splicing_combine_site_deltas as _combine_site_deltas_rust,
    splicing_decode_dense_sites_fused as _decode_dense_sites_fused_rust,
    splicing_decode_junctions_fused as _decode_junctions_fused_rust,
    splicing_decode_site_deltas_fused as _decode_site_deltas_fused_rust,
    splicing_edges_to_csr as _edges_to_csr_rust,
    splicing_extract_ref_sites as _extract_ref_sites_rust,
    splicing_fill_junction_edges as _fill_junction_edges_rust,
    splicing_fill_site_edges_coo as _fill_site_edges_coo_rust,
    splicing_ir_mean as _ir_mean_rust,
    splicing_merge_dense_ref_sites as _merge_dense_ref_sites_rust,
    splicing_merge_sorted_site_probs as _merge_sorted_site_probs_rust,
    splicing_scan_dense_sites as _scan_dense_sites_rust,
    splicing_viterbi_topk_dp as _viterbi_topk_dp_rust,
    splicing_viterbi_topk_dp_csr as _viterbi_topk_dp_csr_rust,
)

from ._ir import (
    EV_EXON_PSI,
    EV_JXN_GAIN,
    EV_JXN_LOSS,
    ScoreScale,
    SiteSignals,
    SplicePrediction,
)

__all__ = ["ViterbiDecoder", "_viterbi_topk_dp"]

_EPS = 1e-6


def _viterbi_topk_dp(
    edge_scores: NDArray[np.float32],
    pass_scores: NDArray[np.float32],
    k: int,
) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.int32]]:
    """Compute top-k Viterbi paths through a directed splice DAG.

    Nodes are ordered ``0 .. M-1``. From node ``j - 1`` a pass edge transitions
    to ``j`` with weight ``pass_scores[j - 1]``. From any ``i < j`` an intron
    edge transitions to ``j`` with weight ``edge_scores[i, j]``. Non-existent
    edges have weight ``-inf``.

    In the returned backpointers:
      - Pass edge ``j - 1 -> j`` stores ``back_node[j, r] = j - 1`` and
        ``back_rank[j, r] = prev_r`` (non-negative).
      - Intron edge ``i -> j`` stores ``back_node[j, r] = i`` and
        ``back_rank[j, r] = -(prev_r + 1)`` (negative).
    """
    return _viterbi_topk_dp_rust(
        np.ascontiguousarray(edge_scores, dtype=np.float32),
        np.ascontiguousarray(pass_scores, dtype=np.float32),
        int(k),
    )


def _backtrack_topk(
    dp: NDArray[np.float32],
    back_node: NDArray[np.int32],
    back_rank: NDArray[np.int32],
    k: int,
) -> list[list[tuple[int, int]] | None]:
    """Reconstruct intron edge index pairs ``(node_i, node_j)`` for each rank."""
    m = dp.shape[0]
    if m == 0:
        return [None] * k
    out: list[list[tuple[int, int]] | None] = []
    for r0 in range(k):
        if not np.isfinite(dp[m - 1, r0]):
            out.append(None)
            continue
        introns: list[tuple[int, int]] = []
        cur_j = m - 1
        cur_r = r0
        while cur_j > 0:
            bn = int(back_node[cur_j, cur_r])
            br = int(back_rank[cur_j, cur_r])
            if bn < 0:
                introns = []
                break
            if br < 0:
                introns.append((bn, cur_j))
                cur_r = -br - 1
            else:
                cur_r = br
            cur_j = bn
        introns.reverse()
        out.append(introns)
    return out


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit_scalar(p: float) -> float:
    pc = min(max(p, _EPS), 1.0 - _EPS)
    return math.log(pc / (1.0 - pc))


def _scores_to_probs(
    values: NDArray[np.float32],
    scale: ScoreScale,
    *,
    log2_odds_offset: float,
    log2_odds_temp: float,
) -> NDArray[np.float32]:
    arr = np.asarray(values, dtype=np.float64)
    if scale in (ScoreScale.PROBABILITY, ScoreScale.USAGE):
        return np.clip(arr, 0.0, 1.0).astype(np.float32)
    if scale is ScoreScale.LOG2_ODDS:
        z = (arr - log2_odds_offset) / max(log2_odds_temp, _EPS)
    else:
        z = arr
    z_clip = np.clip(z, -60.0, 60.0)
    probs = 1.0 / (1.0 + np.exp(-z_clip))
    return probs.astype(np.float32)


def _softmax_finite(
    scores: NDArray[np.float32], temperature: float
) -> NDArray[np.float32]:
    if scores.size == 1:
        val = float(scores[0])
        return np.array([1.0 if math.isfinite(val) else 0.0], dtype=np.float32)
    weights = np.zeros(scores.shape, dtype=np.float32)
    finite = np.isfinite(scores)
    if not np.any(finite):
        return weights
    temp = max(float(temperature), _EPS)
    scaled = scores[finite].astype(np.float64) / temp
    scaled -= np.max(scaled)
    exp_s = np.exp(scaled)
    denom = float(np.sum(exp_s))
    if denom > 0.0 and math.isfinite(denom):
        weights[finite] = (exp_s / denom).astype(np.float32)
    else:
        weights[finite] = np.float32(1.0 / float(np.sum(finite)))
    return weights


def _extract_site_prob_map(
    signal: NDArray[np.float32],
    positions: NDArray[np.int32] | None,
    condition_idx: int,
    tx_len: int,
    scale: ScoreScale,
    *,
    log2_odds_offset: float,
    log2_odds_temp: float,
) -> tuple[dict[int, float], bool]:
    """Return ``(pos -> prob, is_dense)`` for one signal channel."""
    row = signal[condition_idx]
    probs = _scores_to_probs(
        row,
        scale,
        log2_odds_offset=log2_odds_offset,
        log2_odds_temp=log2_odds_temp,
    )
    if positions is None:
        return {}, True
    prob_map: dict[int, float] = {}
    for idx in range(positions.shape[0]):
        p = int(positions[idx])
        if 0 <= p < tx_len and np.isfinite(probs[idx]):
            prob_map[p] = float(probs[idx])
    return prob_map, False


def _combine_deltas(
    base_p: float,
    items: list[tuple[float, float | None, float | None]],
    mode: Literal["logit_sum", "prob_sum", "max_abs"],
) -> float:
    if not items:
        return base_p
    if mode == "prob_sum":
        return min(max(base_p + sum(d for d, _, _ in items), _EPS), 1.0 - _EPS)
    if mode == "max_abs":
        best_d = max(items, key=lambda x: abs(x[0]))[0]
        return min(max(base_p + best_d, _EPS), 1.0 - _EPS)
    # "logit_sum"
    base_logit = _logit_scalar(base_p)
    delta_logit = 0.0
    for d, ref_s, alt_s in items:
        if (
            ref_s is not None
            and alt_s is not None
            and math.isfinite(ref_s)
            and math.isfinite(alt_s)
        ):
            delta_logit += _logit_scalar(alt_s) - _logit_scalar(ref_s)
        else:
            shifted_p = min(max(base_p + d, _EPS), 1.0 - _EPS)
            delta_logit += _logit_scalar(shifted_p) - base_logit
    return min(max(_sigmoid_scalar(base_logit + delta_logit), _EPS), 1.0 - _EPS)


def _score_to_prob_scalar(
    val: float,
    scale: ScoreScale,
    log2_odds_offset: float,
    log2_odds_temp: float,
) -> float:
    if scale in (ScoreScale.PROBABILITY, ScoreScale.USAGE):
        return min(max(val, 0.0), 1.0)
    if scale is ScoreScale.LOG2_ODDS:
        z = (val - log2_odds_offset) / max(log2_odds_temp, _EPS)
    else:
        z = val
    if z > 60.0:
        z = 60.0
    elif z < -60.0:
        z = -60.0
    return _sigmoid_scalar(z)


class _IRMeanLookup:
    """Fast O(1) dense / O(log S) sparse intron-retention mean lookup."""

    __slots__ = (
        "_is_dense",
        "_prefix_sum",
        "_prefix_cnt",
        "_pos",
        "_ir_len",
        "_has_data",
    )

    def __init__(self, sites: SiteSignals | None, condition_idx: int) -> None:
        self._is_dense = False
        self._has_data = False
        self._prefix_sum: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._prefix_cnt: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._pos: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._ir_len = 0

        if sites is None or sites.intron_retention is None:
            return
        ir_row = np.ascontiguousarray(
            sites.intron_retention[condition_idx], dtype=np.float32
        )
        if sites.positions is None:
            self._is_dense = True
            self._has_data = True
            self._ir_len = int(ir_row.shape[0])
            self._prefix_sum, self._prefix_cnt = _build_dense_ir_prefix_rust(ir_row)
        else:
            pos = sites.positions
            finite = np.isfinite(ir_row)
            if np.any(finite):
                self._has_data = True
                p_f = pos[finite]
                v_f = ir_row[finite].astype(np.float64)
                order = np.argsort(p_f, kind="mergesort")
                self._pos = np.ascontiguousarray(p_f[order], dtype=np.int32)
                vals_sorted = v_f[order]
                self._prefix_sum = np.empty(vals_sorted.shape[0] + 1, dtype=np.float64)
                self._prefix_sum[0] = 0.0
                np.cumsum(vals_sorted, out=self._prefix_sum[1:])

    def mean(self, intron_start: int, intron_end: int) -> float:
        if not self._has_data:
            return 0.0
        return float(
            _ir_mean_rust(
                intron_start,
                intron_end,
                self._is_dense,
                self._ir_len,
                self._prefix_sum,
                self._prefix_cnt,
                self._pos,
            )
        )


def _compute_pass_scores(
    nodes: list[int],
    sites: SiteSignals | None,
    condition_idx: int,
    base_pass_score: float,
    ir_weight: float,
) -> NDArray[np.float32]:
    """Return flat pass-edge scores.

    IR modulation is applied directly as ``-ir_weight * mean_ir(intron)`` on
    intron edges in ``_build_graph`` so pass scores remain strictly invariant
    to internal candidate nodes and immune to multi-intron / background dilution.
    """
    del sites, condition_idx, ir_weight
    m = len(nodes)
    if m <= 1:
        return np.empty(0, dtype=np.float32)
    return np.full(m - 1, np.float32(base_pass_score), dtype=np.float32)


def _extract_ref_sites(
    ref_exon_starts: NDArray[np.int32],
    ref_exon_ends: NDArray[np.int32],
    tx_len: int,
) -> tuple[set[int], set[int], set[tuple[int, int]]]:
    """Extract valid EXONIC_BOUNDARY ref donors, acceptors, and intron pairs."""
    ref_donors: set[int] = set()
    ref_acceptors: set[int] = set()
    ref_junctions: set[tuple[int, int]] = set()
    n_exons = min(ref_exon_starts.shape[0], ref_exon_ends.shape[0])
    if n_exons <= 1 or tx_len <= 1:
        return ref_donors, ref_acceptors, ref_junctions

    for e in range(n_exons):
        if e < n_exons - 1:
            ee = int(ref_exon_ends[e])
            if 0 < ee <= tx_len:
                ref_donors.add(ee - 1)
        if e > 0:
            es = int(ref_exon_starts[e])
            if 0 <= es < tx_len:
                ref_acceptors.add(es)
        if e < n_exons - 1:
            ee = int(ref_exon_ends[e])
            next_es = int(ref_exon_starts[e + 1])
            if 0 < ee <= tx_len and 0 <= next_es < tx_len and ee - 1 < next_es:
                ref_junctions.add((ee - 1, next_es))
    return ref_donors, ref_acceptors, ref_junctions


def _introns_to_exons(
    nodes: list[int],
    introns: list[tuple[int, int]],
    tx_len: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Convert node-indexed intron edges ``(d_idx, a_idx)`` to 0-based exons."""
    starts: list[int] = []
    ends: list[int] = []
    cur = 0
    for d_idx, a_idx in introns:
        d_pos = nodes[d_idx]
        a_pos = nodes[a_idx]
        ex_end = d_pos + 1
        if ex_end > cur:
            starts.append(cur)
            ends.append(min(ex_end, tx_len))
        cur = max(a_pos, cur)
    if cur < tx_len:
        starts.append(cur)
        ends.append(tx_len)
    if not starts and tx_len > 0:
        starts.append(0)
        ends.append(tx_len)
    return np.asarray(starts, dtype=np.int32), np.asarray(ends, dtype=np.int32)


def _scale_to_code(scale: ScoreScale) -> int:
    if scale in (ScoreScale.PROBABILITY, ScoreScale.USAGE):
        return 0
    if scale is ScoreScale.LOG2_ODDS:
        return 2
    return 1


@dataclass(frozen=True, slots=True)
class ViterbiDecoder:
    """Reference-anchored top-k splice-graph Viterbi decoder."""

    anchor_to_reference: bool = True
    ref_anchor_bonus: float = 0.0
    site_threshold: float = 0.05
    delta_threshold: float = 0.1
    ref_site_prior: float = 0.95
    min_intron_len: int = 20
    max_intron_len: int = 500_000
    pass_score: float = 0.0
    ir_weight: float = 1.0
    temperature: float = 1.0
    delta_combine: Literal["logit_sum", "prob_sum", "max_abs"] = "logit_sum"
    log2_odds_offset: float = 4.0
    log2_odds_temp: float = 2.0
    exon_psi_weight: float = 1.0

    def decode(
        self,
        hap_seq: bytes,
        ref_exon_starts: NDArray[np.int32],
        ref_exon_ends: NDArray[np.int32],
        prediction: SplicePrediction,
        *,
        top_k: int = 1,
        condition_idx: int = 0,
    ) -> tuple[
        list[bytes],
        NDArray[np.float32],
        list[NDArray[np.int32]],
        list[NDArray[np.int32]],
    ]:
        """Decode top-k spliced isoforms for a single haplotype sequence.

        Returns ``(seqs, weights, exon_starts_list, exon_ends_list)`` each of
        length ``top_k``. Unused ranks (when fewer than ``top_k`` valid paths
        exist) receive ``b""``, weight ``0.0``, and empty ``int32`` exon arrays.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        n_cond = len(prediction.metadata.conditions)
        if not (0 <= condition_idx < n_cond):
            raise ValueError(
                f"condition_idx {condition_idx} out of range for {n_cond} condition(s)."
            )

        tx_len = len(hap_seq)
        if tx_len == 0:
            weights = np.zeros(top_k, dtype=np.float32)
            weights[0] = np.float32(1.0)
            empty = np.empty(0, dtype=np.int32)
            return (
                [b""] * top_k,
                weights,
                [empty.copy() for _ in range(top_k)],
                [empty.copy() for _ in range(top_k)],
            )

        ex_s_in = np.ascontiguousarray(ref_exon_starts, dtype=np.int32)
        ex_e_in = np.ascontiguousarray(ref_exon_ends, dtype=np.int32)

        # Single-dispatch fused fast paths (1 Rust call instead of ~10)
        fused_ok = False
        final_scores = np.empty(0, dtype=np.float32)
        valid = np.empty(0, dtype=np.bool_)
        ex_s_flat = np.empty(0, dtype=np.int32)
        ex_e_flat = np.empty(0, dtype=np.int32)
        ex_offsets = np.empty(0, dtype=np.int32)

        if prediction.junctions is not None and (
            prediction.sites is None or prediction.sites.positions is None
        ):
            jxn = prediction.junctions
            empty_f32 = np.empty(0, dtype=np.float32)
            has_ir_dense = (
                self.ir_weight != 0.0
                and prediction.sites is not None
                and prediction.sites.intron_retention is not None
            )
            ir_row = (
                np.ascontiguousarray(
                    prediction.sites.intron_retention[condition_idx],  # type: ignore[union-attr,index]
                    dtype=np.float32,
                )
                if has_ir_dense
                else empty_f32
            )
            final_scores, valid, ex_s_flat, ex_e_flat, ex_offsets = (
                _decode_junctions_fused_rust(
                    ex_s_in,
                    ex_e_in,
                    tx_len,
                    np.ascontiguousarray(jxn.intron_starts, dtype=np.int32),
                    np.ascontiguousarray(jxn.intron_ends, dtype=np.int32),
                    np.ascontiguousarray(jxn.scores[condition_idx], dtype=np.float32),
                    ir_row,
                    has_ir_dense,
                    _scale_to_code(prediction.metadata.score_scale),
                    self.log2_odds_offset,
                    self.log2_odds_temp,
                    self.anchor_to_reference,
                    self.ref_anchor_bonus,
                    self.min_intron_len,
                    self.max_intron_len,
                    self.pass_score,
                    self.ir_weight,
                    top_k,
                )
            )
            fused_ok = True
        elif (
            prediction.junctions is None
            and prediction.deltas is None
            and prediction.sites is not None
            and prediction.sites.positions is None
            and prediction.sites.splice_any is None
        ):
            sites = prediction.sites
            empty_f32 = np.empty(0, dtype=np.float32)
            has_d = sites.donor is not None
            has_a = sites.acceptor is not None
            has_ir_dense = self.ir_weight != 0.0 and sites.intron_retention is not None
            d_row = (
                np.ascontiguousarray(sites.donor[condition_idx], dtype=np.float32)  # type: ignore[index]
                if has_d
                else empty_f32
            )
            a_row = (
                np.ascontiguousarray(sites.acceptor[condition_idx], dtype=np.float32)  # type: ignore[index]
                if has_a
                else empty_f32
            )
            ir_row = (
                np.ascontiguousarray(
                    sites.intron_retention[condition_idx],  # type: ignore[index]
                    dtype=np.float32,
                )
                if has_ir_dense
                else empty_f32
            )
            final_scores, valid, ex_s_flat, ex_e_flat, ex_offsets = (
                _decode_dense_sites_fused_rust(
                    ex_s_in,
                    ex_e_in,
                    tx_len,
                    d_row,
                    has_d,
                    a_row,
                    has_a,
                    ir_row,
                    has_ir_dense,
                    _scale_to_code(prediction.metadata.score_scale),
                    self.site_threshold,
                    self.log2_odds_offset,
                    self.log2_odds_temp,
                    self.anchor_to_reference,
                    self.ref_anchor_bonus,
                    self.min_intron_len,
                    self.max_intron_len,
                    self.pass_score,
                    self.ir_weight,
                    top_k,
                )
            )
            fused_ok = True
        elif (
            prediction.junctions is None
            and prediction.sites is None
            and prediction.deltas is not None
        ):
            cd = prediction.deltas.compiled()
            cond_name = prediction.metadata.conditions[condition_idx]
            target_cid = -1
            if cond_name in cd.cond_names:
                target_cid = cd.cond_names.index(cond_name)
            elif "agnostic" in cd.cond_names:
                target_cid = cd.cond_names.index("agnostic")
            combine_mode = (
                1
                if self.delta_combine == "prob_sum"
                else (2 if self.delta_combine == "max_abs" else 0)
            )
            empty_f32 = np.empty(0, dtype=np.float32)
            ok, fs, v, esf, eef, eoff = _decode_site_deltas_fused_rust(
                ex_s_in,
                ex_e_in,
                tx_len,
                np.ascontiguousarray(cd.pos, dtype=np.int32),
                np.ascontiguousarray(cd.delta_pos, dtype=np.int32),
                np.ascontiguousarray(cd.delta_score, dtype=np.float32),
                np.ascontiguousarray(cd.event_code, dtype=np.int8),
                np.ascontiguousarray(cd.cond_idx, dtype=np.int32),
                np.ascontiguousarray(cd.ref_score, dtype=np.float32)
                if cd.ref_score is not None
                else empty_f32,
                np.ascontiguousarray(cd.alt_score, dtype=np.float32)
                if cd.alt_score is not None
                else empty_f32,
                cd.ref_score is not None,
                cd.alt_score is not None,
                target_cid,
                combine_mode,
                self.ref_site_prior,
                self.delta_threshold,
                self.site_threshold,
                self.anchor_to_reference,
                self.ref_anchor_bonus,
                self.min_intron_len,
                self.max_intron_len,
                self.pass_score,
                top_k,
            )
            if ok:
                final_scores, valid, ex_s_flat, ex_e_flat, ex_offsets = (
                    fs,
                    v,
                    esf,
                    eef,
                    eoff,
                )
                fused_ok = True

        if not fused_ok:
            ref_d, ref_a, ref_jxn_d, ref_jxn_a = _extract_ref_sites_rust(
                ex_s_in, ex_e_in, tx_len
            )
            nodes, in_offsets, in_src, in_score = self._build_graph_csr(
                hap_seq=hap_seq,
                tx_len=tx_len,
                ref_exon_starts=ex_s_in,
                ref_exon_ends=ex_e_in,
                ref_d=ref_d,
                ref_a=ref_a,
                ref_jxn_d=ref_jxn_d,
                ref_jxn_a=ref_jxn_a,
                prediction=prediction,
                condition_idx=condition_idx,
            )
            dp, back_node, back_rank = _viterbi_topk_dp_csr_rust(
                int(nodes.shape[0]),
                in_offsets,
                in_src,
                in_score,
                self.pass_score,
                top_k,
            )
            final_scores = dp[-1]
            valid, ex_s_flat, ex_e_flat, ex_offsets = _backtrack_to_exons_rust(
                nodes, dp, back_node, back_rank, tx_len, top_k
            )

        weights = _softmax_finite(final_scores, self.temperature)

        seqs: list[bytes] = []
        starts_out: list[NDArray[np.int32]] = []
        ends_out: list[NDArray[np.int32]] = []
        empty = np.empty(0, dtype=np.int32)

        for r0 in range(top_k):
            if not valid[r0]:
                seqs.append(b"")
                starts_out.append(empty.copy())
                ends_out.append(empty.copy())
                continue
            o0 = int(ex_offsets[r0])
            o1 = int(ex_offsets[r0 + 1])
            ex_s = ex_s_flat[o0:o1]
            ex_e = ex_e_flat[o0:o1]
            n_ex = o1 - o0
            if n_ex == 1 and int(ex_s[0]) == 0 and int(ex_e[0]) == tx_len:
                seqs.append(hap_seq)
            elif n_ex == 1:
                seqs.append(hap_seq[int(ex_s[0]) : int(ex_e[0])])
            else:
                seqs.append(
                    b"".join(hap_seq[int(ex_s[i]) : int(ex_e[i])] for i in range(n_ex))
                )
            starts_out.append(ex_s)
            ends_out.append(ex_e)

        return seqs, weights, starts_out, ends_out

    def _build_graph_csr(
        self,
        *,
        hap_seq: bytes,
        tx_len: int,
        ref_exon_starts: NDArray[np.int32],
        ref_exon_ends: NDArray[np.int32],
        ref_d: NDArray[np.int32],
        ref_a: NDArray[np.int32],
        ref_jxn_d: NDArray[np.int32],
        ref_jxn_a: NDArray[np.int32],
        prediction: SplicePrediction,
        condition_idx: int,
    ) -> tuple[
        NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]
    ]:
        ir_lookup = (
            _IRMeanLookup(prediction.sites, condition_idx)
            if self.ir_weight != 0.0
            else None
        )

        has_ir = ir_lookup is not None and ir_lookup._has_data
        ir_is_dense = ir_lookup._is_dense if has_ir and ir_lookup is not None else False
        ir_len = ir_lookup._ir_len if has_ir and ir_lookup is not None else 0
        ir_ps = (
            ir_lookup._prefix_sum
            if has_ir and ir_lookup is not None
            else np.empty(0, dtype=np.float64)
        )
        ir_pc = (
            ir_lookup._prefix_cnt
            if has_ir and ir_lookup is not None
            else np.empty(0, dtype=np.int32)
        )
        ir_sp_pos = (
            ir_lookup._pos
            if has_ir and ir_lookup is not None
            else np.empty(0, dtype=np.int32)
        )
        if self.ref_anchor_bonus == 0.0:
            jxn_d_in = np.empty(0, dtype=np.int32)
            jxn_a_in = np.empty(0, dtype=np.int32)
        else:
            jxn_d_in = ref_jxn_d
            jxn_a_in = ref_jxn_a

        # Mode 1: Junction-native (and hybrid with SiteSignals.intron_retention)
        if prediction.junctions is not None:
            jxn = prediction.junctions
            scale_code = _scale_to_code(prediction.metadata.score_scale)
            scores_row = np.ascontiguousarray(
                jxn.scores[condition_idx], dtype=np.float32
            )
            ed_d, ed_a, ed_sc = _fill_junction_edges_rust(
                np.ascontiguousarray(jxn.intron_starts, dtype=np.int32),
                np.ascontiguousarray(jxn.intron_ends, dtype=np.int32),
                scores_row,
                tx_len,
                scale_code,
                self.log2_odds_offset,
                self.log2_odds_temp,
                self.min_intron_len,
                self.max_intron_len,
                jxn_d_in,
                jxn_a_in,
                self.ref_anchor_bonus,
                has_ir,
                ir_is_dense,
                ir_len,
                ir_ps,
                ir_pc,
                ir_sp_pos,
                self.ir_weight,
            )
            nodes, di_arr, ai_arr = _build_jxn_nodes_and_idx_rust(
                ed_d, ed_a, ref_d, ref_a, self.anchor_to_reference, tx_len
            )
            m = int(nodes.shape[0])
            if ed_d.shape[0] > 0:
                in_offsets, in_src, in_score = _edges_to_csr_rust(
                    m, di_arr, ai_arr, ed_sc
                )
            else:
                in_offsets = np.zeros(m + 1, dtype=np.int32)
                in_src = np.empty(0, dtype=np.int32)
                in_score = np.empty(0, dtype=np.float32)
            return nodes, in_offsets, in_src, in_score

        # Mode 2 & 3: Site-only and/or Delta-only (array-native fast path)
        scale = prediction.metadata.score_scale
        scale_code = _scale_to_code(scale)
        d_pos = np.empty(0, dtype=np.int32)
        d_prob = np.empty(0, dtype=np.float64)
        a_pos = np.empty(0, dtype=np.int32)
        a_prob = np.empty(0, dtype=np.float64)

        if prediction.sites is not None:
            sites = prediction.sites
            if sites.donor is not None:
                if sites.positions is None:
                    d_row = np.ascontiguousarray(
                        sites.donor[condition_idx], dtype=np.float32
                    )
                    hit_pos, hit_prob = _scan_dense_sites_rust(
                        d_row,
                        tx_len,
                        self.site_threshold,
                        scale_code,
                        self.log2_odds_offset,
                        self.log2_odds_temp,
                    )
                    if self.anchor_to_reference and ref_d.shape[0] > 0:
                        d_pos, d_prob = _merge_dense_ref_sites_rust(
                            hit_pos,
                            hit_prob,
                            d_row,
                            ref_d,
                            scale_code,
                            self.log2_odds_offset,
                            self.log2_odds_temp,
                        )
                    else:
                        d_pos = hit_pos
                        d_prob = hit_prob.astype(np.float64)
                else:
                    ref_donors_set = set(ref_d.tolist())
                    d_map, _ = _extract_site_prob_map(
                        sites.donor,
                        sites.positions,
                        condition_idx,
                        tx_len,
                        scale,
                        log2_odds_offset=self.log2_odds_offset,
                        log2_odds_temp=self.log2_odds_temp,
                    )
                    kept_d = sorted(
                        (p, prob)
                        for p, prob in d_map.items()
                        if prob >= self.site_threshold
                        or (self.anchor_to_reference and p in ref_donors_set)
                    )
                    if kept_d:
                        d_pos = np.array([p for p, _ in kept_d], dtype=np.int32)
                        d_prob = np.array([pr for _, pr in kept_d], dtype=np.float64)

            if sites.acceptor is not None:
                if sites.positions is None:
                    a_row = np.ascontiguousarray(
                        sites.acceptor[condition_idx], dtype=np.float32
                    )
                    hit_pos, hit_prob = _scan_dense_sites_rust(
                        a_row,
                        tx_len,
                        self.site_threshold,
                        scale_code,
                        self.log2_odds_offset,
                        self.log2_odds_temp,
                    )
                    if self.anchor_to_reference and ref_a.shape[0] > 0:
                        a_pos, a_prob = _merge_dense_ref_sites_rust(
                            hit_pos,
                            hit_prob,
                            a_row,
                            ref_a,
                            scale_code,
                            self.log2_odds_offset,
                            self.log2_odds_temp,
                        )
                    else:
                        a_pos = hit_pos
                        a_prob = hit_prob.astype(np.float64)
                else:
                    ref_acceptors_set = set(ref_a.tolist())
                    a_map, _ = _extract_site_prob_map(
                        sites.acceptor,
                        sites.positions,
                        condition_idx,
                        tx_len,
                        scale,
                        log2_odds_offset=self.log2_odds_offset,
                        log2_odds_temp=self.log2_odds_temp,
                    )
                    kept_a = sorted(
                        (p, prob)
                        for p, prob in a_map.items()
                        if prob >= self.site_threshold
                        or (self.anchor_to_reference and p in ref_acceptors_set)
                    )
                    if kept_a:
                        a_pos = np.array([p for p, _ in kept_a], dtype=np.int32)
                        a_prob = np.array([pr for _, pr in kept_a], dtype=np.float64)

            if sites.splice_any is not None and (
                sites.donor is None or sites.acceptor is None
            ):
                ref_donors_set = set(ref_d.tolist())
                ref_acceptors_set = set(ref_a.tolist())
                if sites.positions is None:
                    any_row = np.ascontiguousarray(
                        sites.splice_any[condition_idx], dtype=np.float32
                    )
                    hit_pos, hit_prob = _scan_dense_sites_rust(
                        any_row,
                        tx_len,
                        self.site_threshold,
                        scale_code,
                        self.log2_odds_offset,
                        self.log2_odds_temp,
                    )
                    cand_map: dict[int, float] = {
                        int(hit_pos[idx]): float(hit_prob[idx])
                        for idx in range(hit_pos.shape[0])
                    }
                    if self.anchor_to_reference:
                        row_len = any_row.shape[0]
                        for p in ref_donors_set | ref_acceptors_set:
                            if 0 <= p < min(tx_len, row_len):
                                raw_v = float(any_row[p])
                                if math.isfinite(raw_v):
                                    cand_map[p] = _score_to_prob_scalar(
                                        raw_v,
                                        scale,
                                        self.log2_odds_offset,
                                        self.log2_odds_temp,
                                    )
                    iter_items = list(cand_map.items())
                else:
                    any_map, _ = _extract_site_prob_map(
                        sites.splice_any,
                        sites.positions,
                        condition_idx,
                        tx_len,
                        scale,
                        log2_odds_offset=self.log2_odds_offset,
                        log2_odds_temp=self.log2_odds_temp,
                    )
                    iter_items = [
                        (p, prob)
                        for p, prob in any_map.items()
                        if prob >= self.site_threshold
                        or (
                            self.anchor_to_reference
                            and (p in ref_donors_set or p in ref_acceptors_set)
                        )
                    ]

                gd_items: list[tuple[int, float]] = []
                ga_items: list[tuple[int, float]] = []
                for p, prob in iter_items:
                    in_ref_d = self.anchor_to_reference and p in ref_donors_set
                    in_ref_a = self.anchor_to_reference and p in ref_acceptors_set
                    is_d = in_ref_d
                    is_a = in_ref_a
                    if not is_d and not is_a:
                        if p + 3 <= tx_len and hap_seq[p + 1 : p + 3].upper() in (
                            b"GT",
                            b"GC",
                        ):
                            is_d = True
                        if p >= 2 and hap_seq[p - 2 : p].upper() == b"AG":
                            is_a = True
                    if is_d and sites.donor is None:
                        gd_items.append((p, prob))
                    if is_a and sites.acceptor is None:
                        ga_items.append((p, prob))
                if gd_items:
                    gd_items.sort()
                    d_pos, d_prob = _merge_sorted_site_probs_rust(
                        d_pos,
                        d_prob,
                        np.array([p for p, _ in gd_items], dtype=np.int32),
                        np.array([pr for _, pr in gd_items], dtype=np.float64),
                    )
                if ga_items:
                    ga_items.sort()
                    a_pos, a_prob = _merge_sorted_site_probs_rust(
                        a_pos,
                        a_prob,
                        np.array([p for p, _ in ga_items], dtype=np.int32),
                        np.array([pr for _, pr in ga_items], dtype=np.float64),
                    )
        else:
            # Delta-only initialization from reference priors
            if ref_d.shape[0] > 0:
                d_pos = ref_d
                d_prob = np.full(ref_d.shape[0], self.ref_site_prior, dtype=np.float64)
            if ref_a.shape[0] > 0:
                a_pos = ref_a
                a_prob = np.full(ref_a.shape[0], self.ref_site_prior, dtype=np.float64)

        exon_psi_deltas: dict[int, float] = {}
        jxn_deltas: dict[
            tuple[int, int], list[tuple[float, float | None, float | None]]
        ] = {}
        if prediction.deltas is not None:
            cd = prediction.deltas.compiled()
            if cd.n_rows > 0:
                cond_name = prediction.metadata.conditions[condition_idx]
                target_cid = -1
                if cond_name in cd.cond_names:
                    target_cid = cd.cond_names.index(cond_name)
                elif "agnostic" in cd.cond_names:
                    target_cid = cd.cond_names.index("agnostic")

                pos_arr = cd.pos
                dp_arr = cd.delta_pos
                ds_arr = cd.delta_score
                ev_arr = cd.event_code
                ci_arr = cd.cond_idx
                d_pos_arr = cd.donor_pos
                a_pos_arr = cd.acceptor_pos
                rs_arr = cd.ref_score
                as_arr = cd.alt_score

                combine_mode = (
                    1
                    if self.delta_combine == "prob_sum"
                    else (2 if self.delta_combine == "max_abs" else 0)
                )
                empty_f32 = np.empty(0, dtype=np.float32)

                up_d_pos, up_d_prob, up_a_pos, up_a_prob = _combine_site_deltas_rust(
                    np.ascontiguousarray(pos_arr, dtype=np.int32),
                    np.ascontiguousarray(dp_arr, dtype=np.int32),
                    np.ascontiguousarray(ds_arr, dtype=np.float32),
                    np.ascontiguousarray(ev_arr, dtype=np.int8),
                    np.ascontiguousarray(ci_arr, dtype=np.int32),
                    np.ascontiguousarray(rs_arr, dtype=np.float32)
                    if rs_arr is not None
                    else empty_f32,
                    np.ascontiguousarray(as_arr, dtype=np.float32)
                    if as_arr is not None
                    else empty_f32,
                    rs_arr is not None,
                    as_arr is not None,
                    target_cid,
                    tx_len,
                    combine_mode,
                    d_pos,
                    d_prob,
                    a_pos,
                    a_prob,
                    ref_d,
                    ref_a,
                    self.ref_site_prior,
                    self.delta_threshold,
                    self.site_threshold,
                )
                if up_d_pos.shape[0] > 0:
                    d_pos, d_prob = _merge_sorted_site_probs_rust(
                        d_pos, d_prob, up_d_pos, up_d_prob
                    )
                if up_a_pos.shape[0] > 0:
                    a_pos, a_prob = _merge_sorted_site_probs_rust(
                        a_pos, a_prob, up_a_pos, up_a_prob
                    )

                has_special = bool(
                    np.any(
                        (ev_arr == EV_JXN_GAIN)
                        | (ev_arr == EV_JXN_LOSS)
                        | (ev_arr == EV_EXON_PSI)
                    )
                )
                if has_special:
                    n_ex = min(ref_exon_starts.shape[0], ref_exon_ends.shape[0])
                    for r_i in range(cd.n_rows):
                        if target_cid >= 0 and int(ci_arr[r_i]) != target_cid:
                            continue
                        ev = int(ev_arr[r_i])
                        if ev == EV_JXN_GAIN or ev == EV_JXN_LOSS:
                            if d_pos_arr is not None and a_pos_arr is not None:
                                jd = int(d_pos_arr[r_i])
                                ja = int(a_pos_arr[r_i])
                                intron_len = ja - jd - 1
                                if (
                                    0 <= jd < ja < tx_len
                                    and self.min_intron_len
                                    <= intron_len
                                    <= self.max_intron_len
                                ):
                                    d_score = float(ds_arr[r_i])
                                    ref_s: float | None = None
                                    if rs_arr is not None:
                                        rv = float(rs_arr[r_i])
                                        if math.isfinite(rv):
                                            ref_s = rv
                                    alt_s: float | None = None
                                    if as_arr is not None:
                                        av = float(as_arr[r_i])
                                        if math.isfinite(av):
                                            alt_s = av
                                    jxn_deltas.setdefault((jd, ja), []).append(
                                        (d_score, ref_s, alt_s)
                                    )
                        elif ev == EV_EXON_PSI:
                            pos = int(pos_arr[r_i]) + int(dp_arr[r_i])
                            if 0 <= pos < tx_len:
                                d_score = float(ds_arr[r_i])
                                for e_idx in range(1, max(n_ex - 1, 1)):
                                    es_val = int(ref_exon_starts[e_idx])
                                    ee_val = int(ref_exon_ends[e_idx])
                                    if 0 <= es_val <= pos < ee_val <= tx_len:
                                        exon_psi_deltas[e_idx] = (
                                            exon_psi_deltas.get(e_idx, 0.0) + d_score
                                        )
                                        break

        if jxn_deltas:
            extra_pos = np.array(
                [p for pair in jxn_deltas for p in pair], dtype=np.int32
            )
        else:
            extra_pos = np.empty(0, dtype=np.int32)

        nodes, d_nidx_arr, d_logit_arr, a_nidx_arr, a_logit_arr = (
            _build_nodes_and_logits_rust(
                d_pos,
                d_prob,
                a_pos,
                a_prob,
                ref_d,
                ref_a,
                extra_pos,
                self.anchor_to_reference,
                tx_len,
            )
        )
        m = int(nodes.shape[0])
        if d_pos.shape[0] > 0 and a_pos.shape[0] > 0:
            coo_di, coo_ai, coo_sc = _fill_site_edges_coo_rust(
                d_pos,
                d_logit_arr,
                d_nidx_arr,
                a_pos,
                a_logit_arr,
                a_nidx_arr,
                jxn_d_in,
                jxn_a_in,
                self.ref_anchor_bonus,
                self.min_intron_len,
                self.max_intron_len,
                has_ir,
                ir_is_dense,
                ir_len,
                ir_ps,
                ir_pc,
                ir_sp_pos,
                self.ir_weight,
            )
        else:
            coo_di = np.empty(0, dtype=np.int32)
            coo_ai = np.empty(0, dtype=np.int32)
            coo_sc = np.empty(0, dtype=np.float32)

        if jxn_deltas or (exon_psi_deltas and self.exon_psi_weight != 0.0):
            pos_to_idx = {int(nodes[i]): i for i in range(m)}
            ref_junctions_set = {
                (int(ref_jxn_d[i]), int(ref_jxn_a[i]))
                for i in range(ref_jxn_d.shape[0])
            }
            edge_map: dict[tuple[int, int], float] = {
                (int(coo_di[k]), int(coo_ai[k])): float(coo_sc[k])
                for k in range(coo_di.shape[0])
            }
            for (jd, ja), items in jxn_deltas.items():
                di = pos_to_idx[jd]
                ai = pos_to_idx[ja]
                existing = edge_map.get((di, ai), -math.inf)
                is_ref = (jd, ja) in ref_junctions_set
                if math.isfinite(existing):
                    base_p = _sigmoid_scalar(existing)
                else:
                    base_p = self.ref_site_prior if is_ref else _EPS
                new_p = _combine_deltas(base_p, items, self.delta_combine)
                sum_abs = abs(sum(d for d, _, _ in items))
                if is_ref or math.isfinite(existing) or sum_abs >= self.delta_threshold:
                    sc = _logit_scalar(new_p)
                    if not math.isfinite(existing):
                        if is_ref:
                            sc += self.ref_anchor_bonus
                        if ir_lookup is not None:
                            sc -= self.ir_weight * ir_lookup.mean(jd + 1, ja)
                    edge_map[(di, ai)] = sc

            if exon_psi_deltas and self.exon_psi_weight != 0.0:
                n_ex = min(ref_exon_starts.shape[0], ref_exon_ends.shape[0])
                for e_idx, psi_delta in exon_psi_deltas.items():
                    if e_idx <= 0 or e_idx >= n_ex - 1:
                        continue
                    prev_ee = int(ref_exon_ends[e_idx - 1])
                    next_es = int(ref_exon_starts[e_idx + 1])
                    if 0 < prev_ee <= tx_len and 0 <= next_es < tx_len:
                        prev_d = prev_ee - 1
                        next_a = next_es
                        if prev_d in pos_to_idx and next_a in pos_to_idx:
                            di = pos_to_idx[prev_d]
                            ai = pos_to_idx[next_a]
                            cur_sc = edge_map.get((di, ai), -math.inf)
                            if math.isfinite(cur_sc):
                                edge_map[(di, ai)] = (
                                    cur_sc - self.exon_psi_weight * psi_delta
                                )

            if edge_map:
                coo_di = np.array([k[0] for k in edge_map], dtype=np.int32)
                coo_ai = np.array([k[1] for k in edge_map], dtype=np.int32)
                coo_sc = np.array(list(edge_map.values()), dtype=np.float32)
            else:
                coo_di = np.empty(0, dtype=np.int32)
                coo_ai = np.empty(0, dtype=np.int32)
                coo_sc = np.empty(0, dtype=np.float32)

        in_offsets, in_src, in_score = _edges_to_csr_rust(m, coo_di, coo_ai, coo_sc)
        return nodes, in_offsets, in_src, in_score
