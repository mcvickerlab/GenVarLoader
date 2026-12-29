from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numba as nb
import numpy as np
from numpy.typing import NDArray

from ._ir import ScoreScale, SiteSignals, SplicePrediction, VariantDeltas

__all__ = ["ViterbiDecoder", "_viterbi_topk_dp"]

_EPS = 1e-6


@nb.njit(cache=True)
def _insert_topk(
    best_scores: NDArray[np.float32],
    best_node: NDArray[np.int32],
    best_rank: NDArray[np.int32],
    k: int,
    cand_score: np.float32,
    cand_node: np.int32,
    cand_rank: np.int32,
) -> None:
    if cand_score <= best_scores[k - 1]:
        return
    pos = k - 1
    while pos > 0 and cand_score > best_scores[pos - 1]:
        best_scores[pos] = best_scores[pos - 1]
        best_node[pos] = best_node[pos - 1]
        best_rank[pos] = best_rank[pos - 1]
        pos -= 1
    best_scores[pos] = cand_score
    best_node[pos] = cand_node
    best_rank[pos] = cand_rank


@nb.njit(cache=True)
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
    m = edge_scores.shape[0]
    neg_inf = np.float32(-np.inf)
    dp = np.full((m, k), neg_inf, dtype=np.float32)
    back_node = np.full((m, k), np.int32(-1), dtype=np.int32)
    back_rank = np.full((m, k), np.int32(-1), dtype=np.int32)
    if m == 0 or k <= 0:
        return dp, back_node, back_rank

    dp[0, 0] = np.float32(0.0)
    best_scores = np.empty(k, dtype=np.float32)
    best_node = np.empty(k, dtype=np.int32)
    best_rank = np.empty(k, dtype=np.int32)

    for j in range(1, m):
        for r in range(k):
            best_scores[r] = neg_inf
            best_node[r] = np.int32(-1)
            best_rank[r] = np.int32(-1)

        ps = pass_scores[j - 1]
        if np.isfinite(ps):
            prev_j = np.int32(j - 1)
            for r in range(k):
                prev_sc = dp[j - 1, r]
                if not np.isfinite(prev_sc):
                    break
                _insert_topk(
                    best_scores,
                    best_node,
                    best_rank,
                    k,
                    np.float32(prev_sc + ps),
                    prev_j,
                    np.int32(r),
                )

        for i in range(j):
            es = edge_scores[i, j]
            if not np.isfinite(es):
                continue
            prev_i = np.int32(i)
            for r in range(k):
                prev_sc = dp[i, r]
                if not np.isfinite(prev_sc):
                    break
                _insert_topk(
                    best_scores,
                    best_node,
                    best_rank,
                    k,
                    np.float32(prev_sc + es),
                    prev_i,
                    np.int32(-(r + 1)),
                )

        for r in range(k):
            dp[j, r] = best_scores[r]
            back_node[j, r] = best_node[r]
            back_rank[j, r] = best_rank[r]

    return dp, back_node, back_rank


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


class _IRMeanLookup:
    """Fast O(1) dense / O(log S) sparse intron-retention mean lookup."""

    __slots__ = ("_is_dense", "_prefix_sum", "_prefix_cnt", "_pos", "_vals", "_ir_len")

    def __init__(self, sites: SiteSignals | None, condition_idx: int) -> None:
        self._is_dense = False
        self._prefix_sum: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._prefix_cnt: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        self._pos: NDArray[np.int32] = np.empty(0, dtype=np.int32)
        self._vals: NDArray[np.float64] = np.empty(0, dtype=np.float64)
        self._ir_len = 0

        if sites is None or sites.intron_retention is None:
            return
        ir_row = sites.intron_retention[condition_idx]
        if sites.positions is None:
            self._is_dense = True
            self._ir_len = int(ir_row.shape[0])
            finite = np.isfinite(ir_row)
            clean = np.where(finite, ir_row.astype(np.float64), 0.0)
            self._prefix_sum = np.empty(self._ir_len + 1, dtype=np.float64)
            self._prefix_sum[0] = 0.0
            np.cumsum(clean, out=self._prefix_sum[1:])
            self._prefix_cnt = np.empty(self._ir_len + 1, dtype=np.int64)
            self._prefix_cnt[0] = 0
            np.cumsum(finite.astype(np.int64), out=self._prefix_cnt[1:])
        else:
            pos = sites.positions
            finite = np.isfinite(ir_row)
            if np.any(finite):
                p_f = pos[finite]
                v_f = ir_row[finite].astype(np.float64)
                order = np.argsort(p_f, kind="mergesort")
                self._pos = p_f[order]
                self._vals = v_f[order]
                self._prefix_sum = np.empty(self._vals.shape[0] + 1, dtype=np.float64)
                self._prefix_sum[0] = 0.0
                np.cumsum(self._vals, out=self._prefix_sum[1:])

    def mean(self, intron_start: int, intron_end: int) -> float:
        if intron_end <= intron_start:
            return 0.0
        if self._is_dense:
            a = max(intron_start, 0)
            b = min(intron_end, self._ir_len)
            if b <= a:
                return 0.0
            cnt = int(self._prefix_cnt[b] - self._prefix_cnt[a])
            if cnt == 0:
                return 0.0
            return float((self._prefix_sum[b] - self._prefix_sum[a]) / float(cnt))
        if self._pos.shape[0] == 0:
            return 0.0
        lo = int(np.searchsorted(self._pos, intron_start, side="left"))
        hi = int(np.searchsorted(self._pos, intron_end, side="left"))
        if hi <= lo:
            return 0.0
        return float((self._prefix_sum[hi] - self._prefix_sum[lo]) / float(hi - lo))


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


def _filter_deltas_for_condition(
    deltas: VariantDeltas, condition_name: str
) -> list[dict[str, object]]:
    df = deltas.table
    if df.height == 0:
        return []
    conds = set(df["condition"].unique().to_list())
    if condition_name in conds:
        sub = df.filter(df["condition"] == condition_name)
    elif "agnostic" in conds:
        sub = df.filter(df["condition"] == "agnostic")
    else:
        sub = df
    return sub.to_dicts()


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

        ref_donors, ref_acceptors, ref_junctions = _extract_ref_sites(
            np.asarray(ref_exon_starts, dtype=np.int32),
            np.asarray(ref_exon_ends, dtype=np.int32),
            tx_len,
        )

        # Build candidate node set and edge score matrix.
        nodes, edge_scores = self._build_graph(
            hap_seq=hap_seq,
            tx_len=tx_len,
            ref_exon_starts=np.asarray(ref_exon_starts, dtype=np.int32),
            ref_exon_ends=np.asarray(ref_exon_ends, dtype=np.int32),
            ref_donors=ref_donors,
            ref_acceptors=ref_acceptors,
            ref_junctions=ref_junctions,
            prediction=prediction,
            condition_idx=condition_idx,
        )

        pass_scores = _compute_pass_scores(
            nodes,
            prediction.sites,
            condition_idx,
            self.pass_score,
            self.ir_weight,
        )

        dp, back_node, back_rank = _viterbi_topk_dp(edge_scores, pass_scores, top_k)
        final_scores = dp[-1]
        weights = _softmax_finite(final_scores, self.temperature)
        paths = _backtrack_topk(dp, back_node, back_rank, top_k)

        seqs: list[bytes] = []
        starts_out: list[NDArray[np.int32]] = []
        ends_out: list[NDArray[np.int32]] = []
        empty = np.empty(0, dtype=np.int32)

        for introns in paths:
            if introns is None:
                seqs.append(b"")
                starts_out.append(empty.copy())
                ends_out.append(empty.copy())
                continue
            ex_s, ex_e = _introns_to_exons(nodes, introns, tx_len)
            if ex_s.shape[0] == 1 and ex_s[0] == 0 and ex_e[0] == tx_len:
                seqs.append(hap_seq)
            else:
                seqs.append(
                    b"".join(hap_seq[int(s) : int(e)] for s, e in zip(ex_s, ex_e))
                )
            starts_out.append(ex_s)
            ends_out.append(ex_e)

        return seqs, weights, starts_out, ends_out

    def _build_graph(
        self,
        *,
        hap_seq: bytes,
        tx_len: int,
        ref_exon_starts: NDArray[np.int32],
        ref_exon_ends: NDArray[np.int32],
        ref_donors: set[int],
        ref_acceptors: set[int],
        ref_junctions: set[tuple[int, int]],
        prediction: SplicePrediction,
        condition_idx: int,
    ) -> tuple[list[int], NDArray[np.float32]]:
        node_set: set[int] = {0, tx_len - 1}
        if self.anchor_to_reference:
            node_set.update(ref_donors)
            node_set.update(ref_acceptors)

        ir_lookup = (
            _IRMeanLookup(prediction.sites, condition_idx)
            if self.ir_weight != 0.0
            else None
        )

        # Mode 1: Junction-native (and hybrid with SiteSignals.intron_retention)
        if prediction.junctions is not None:
            jxn = prediction.junctions
            scale = prediction.metadata.score_scale
            scores_row = jxn.scores[condition_idx]
            valid_edges: list[tuple[int, int, float]] = []
            for e in range(jxn.intron_starts.shape[0]):
                raw_sc = float(scores_row[e])
                if not math.isfinite(raw_sc):
                    continue
                if scale in (ScoreScale.PROBABILITY, ScoreScale.USAGE):
                    sc = _logit_scalar(raw_sc)
                elif scale is ScoreScale.LOG2_ODDS:
                    sc = (raw_sc - self.log2_odds_offset) / max(
                        self.log2_odds_temp, _EPS
                    )
                else:
                    sc = raw_sc
                d = int(jxn.intron_starts[e]) - 1
                a = int(jxn.intron_ends[e])
                intron_len = a - d - 1
                if not (0 <= d < a < tx_len):
                    continue
                if not (self.min_intron_len <= intron_len <= self.max_intron_len):
                    continue
                if (d, a) in ref_junctions:
                    sc += self.ref_anchor_bonus
                if ir_lookup is not None:
                    sc -= self.ir_weight * ir_lookup.mean(d + 1, a)
                node_set.add(d)
                node_set.add(a)
                valid_edges.append((d, a, sc))

            nodes = sorted(node_set)
            pos_to_idx = {p: i for i, p in enumerate(nodes)}
            m = len(nodes)
            edge_scores = np.full((m, m), -np.inf, dtype=np.float32)
            for d, a, sc in valid_edges:
                edge_scores[pos_to_idx[d], pos_to_idx[a]] = np.float32(sc)
            return nodes, edge_scores

        # Mode 2 & 3: Site-only and/or Delta-only
        donor_probs: dict[int, float] = {}
        acceptor_probs: dict[int, float] = {}
        scale = prediction.metadata.score_scale

        if prediction.sites is not None:
            sites = prediction.sites
            if sites.donor is not None:
                d_map, is_dense = _extract_site_prob_map(
                    sites.donor,
                    sites.positions,
                    condition_idx,
                    tx_len,
                    scale,
                    log2_odds_offset=self.log2_odds_offset,
                    log2_odds_temp=self.log2_odds_temp,
                )
                if is_dense:
                    probs = _scores_to_probs(
                        sites.donor[condition_idx],
                        scale,
                        log2_odds_offset=self.log2_odds_offset,
                        log2_odds_temp=self.log2_odds_temp,
                    )
                    hits = np.flatnonzero(probs >= self.site_threshold)
                    for idx in hits:
                        p = int(idx)
                        if 0 <= p < tx_len:
                            donor_probs[p] = float(probs[p])
                    if self.anchor_to_reference:
                        for p in ref_donors:
                            if p < probs.shape[0] and np.isfinite(probs[p]):
                                donor_probs[p] = float(probs[p])
                else:
                    for p, prob in d_map.items():
                        if prob >= self.site_threshold or (
                            self.anchor_to_reference and p in ref_donors
                        ):
                            donor_probs[p] = prob

            if sites.acceptor is not None:
                a_map, is_dense = _extract_site_prob_map(
                    sites.acceptor,
                    sites.positions,
                    condition_idx,
                    tx_len,
                    scale,
                    log2_odds_offset=self.log2_odds_offset,
                    log2_odds_temp=self.log2_odds_temp,
                )
                if is_dense:
                    probs = _scores_to_probs(
                        sites.acceptor[condition_idx],
                        scale,
                        log2_odds_offset=self.log2_odds_offset,
                        log2_odds_temp=self.log2_odds_temp,
                    )
                    hits = np.flatnonzero(probs >= self.site_threshold)
                    for idx in hits:
                        p = int(idx)
                        if 0 <= p < tx_len:
                            acceptor_probs[p] = float(probs[p])
                    if self.anchor_to_reference:
                        for p in ref_acceptors:
                            if p < probs.shape[0] and np.isfinite(probs[p]):
                                acceptor_probs[p] = float(probs[p])
                else:
                    for p, prob in a_map.items():
                        if prob >= self.site_threshold or (
                            self.anchor_to_reference and p in ref_acceptors
                        ):
                            acceptor_probs[p] = prob

            if sites.splice_any is not None and (
                sites.donor is None or sites.acceptor is None
            ):
                any_map, is_dense = _extract_site_prob_map(
                    sites.splice_any,
                    sites.positions,
                    condition_idx,
                    tx_len,
                    scale,
                    log2_odds_offset=self.log2_odds_offset,
                    log2_odds_temp=self.log2_odds_temp,
                )
                if is_dense:
                    probs = _scores_to_probs(
                        sites.splice_any[condition_idx],
                        scale,
                        log2_odds_offset=self.log2_odds_offset,
                        log2_odds_temp=self.log2_odds_temp,
                    )
                    cand_pos = set(
                        np.flatnonzero(probs >= self.site_threshold).tolist()
                    )
                    if self.anchor_to_reference:
                        cand_pos.update(ref_donors)
                        cand_pos.update(ref_acceptors)
                    iter_items = [
                        (p, float(probs[p]))
                        for p in cand_pos
                        if 0 <= p < min(tx_len, probs.shape[0])
                        and np.isfinite(probs[p])
                    ]
                else:
                    iter_items = [
                        (p, prob)
                        for p, prob in any_map.items()
                        if prob >= self.site_threshold
                        or (
                            self.anchor_to_reference
                            and (p in ref_donors or p in ref_acceptors)
                        )
                    ]

                for p, prob in iter_items:
                    in_ref_d = self.anchor_to_reference and p in ref_donors
                    in_ref_a = self.anchor_to_reference and p in ref_acceptors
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
                        donor_probs[p] = prob
                    if is_a and sites.acceptor is None:
                        acceptor_probs[p] = prob
        else:
            # Delta-only initialization from reference priors
            for p in ref_donors:
                donor_probs[p] = self.ref_site_prior
            for p in ref_acceptors:
                acceptor_probs[p] = self.ref_site_prior

        exon_psi_deltas: dict[int, float] = {}
        jxn_deltas: dict[
            tuple[int, int], list[tuple[float, float | None, float | None]]
        ] = {}
        if prediction.deltas is not None:
            cond_name = prediction.metadata.conditions[condition_idx]
            rows = _filter_deltas_for_condition(prediction.deltas, cond_name)
            site_deltas: dict[
                tuple[bool, int], list[tuple[float, float | None, float | None]]
            ] = {}
            for row in rows:
                ev = str(row["event_type"])
                d_score = float(row["delta_score"])  # type: ignore[arg-type]
                ref_s_raw = row.get("ref_score")
                alt_s_raw = row.get("alt_score")
                ref_s = (
                    float(ref_s_raw) if isinstance(ref_s_raw, (int, float)) else None
                )
                alt_s = (
                    float(alt_s_raw) if isinstance(alt_s_raw, (int, float)) else None
                )
                if ev in ("jxn_gain", "jxn_loss"):
                    dp_raw = row.get("donor_pos")
                    ap_raw = row.get("acceptor_pos")
                    if isinstance(dp_raw, (int, np.integer)) and isinstance(
                        ap_raw, (int, np.integer)
                    ):
                        jd = int(dp_raw)
                        ja = int(ap_raw)
                        intron_len = ja - jd - 1
                        if (
                            0 <= jd < ja < tx_len
                            and self.min_intron_len <= intron_len <= self.max_intron_len
                        ):
                            jxn_deltas.setdefault((jd, ja), []).append(
                                (d_score, ref_s, alt_s)
                            )
                    continue
                pos = int(row["pos"]) + int(row["delta_pos"])  # type: ignore[arg-type]
                if not (0 <= pos < tx_len):
                    continue
                if ev in ("donor_gain", "donor_loss"):
                    site_deltas.setdefault((True, pos), []).append(
                        (d_score, ref_s, alt_s)
                    )
                elif ev in ("acceptor_gain", "acceptor_loss"):
                    site_deltas.setdefault((False, pos), []).append(
                        (d_score, ref_s, alt_s)
                    )
                elif ev == "exon_psi":
                    n_ex = min(ref_exon_starts.shape[0], ref_exon_ends.shape[0])
                    for e_idx in range(1, max(n_ex - 1, 1)):
                        es_val = int(ref_exon_starts[e_idx])
                        ee_val = int(ref_exon_ends[e_idx])
                        if 0 <= es_val <= pos < ee_val <= tx_len:
                            exon_psi_deltas[e_idx] = (
                                exon_psi_deltas.get(e_idx, 0.0) + d_score
                            )
                            break

            for (is_donor, pos), items in site_deltas.items():
                target = donor_probs if is_donor else acceptor_probs
                is_ref = pos in (ref_donors if is_donor else ref_acceptors)
                base_p = target.get(pos, self.ref_site_prior if is_ref else _EPS)
                new_p = _combine_deltas(base_p, items, self.delta_combine)
                sum_abs = abs(sum(d for d, _, _ in items))
                if (
                    is_ref
                    or sum_abs >= self.delta_threshold
                    or new_p >= self.site_threshold
                ):
                    target[pos] = new_p

        donor_list = sorted(donor_probs.keys())
        acceptor_list = sorted(acceptor_probs.keys())
        node_set.update(donor_list)
        node_set.update(acceptor_list)
        for jd, ja in jxn_deltas:
            node_set.add(jd)
            node_set.add(ja)
        nodes = sorted(node_set)
        pos_to_idx = {p: i for i, p in enumerate(nodes)}
        m = len(nodes)
        edge_scores = np.full((m, m), -np.inf, dtype=np.float32)

        for d in donor_list:
            d_logit = _logit_scalar(donor_probs[d])
            di = pos_to_idx[d]
            for a in acceptor_list:
                if a <= d:
                    continue
                intron_len = a - d - 1
                if not (self.min_intron_len <= intron_len <= self.max_intron_len):
                    continue
                sc = d_logit + _logit_scalar(acceptor_probs[a])
                if (d, a) in ref_junctions:
                    sc += self.ref_anchor_bonus
                if ir_lookup is not None:
                    sc -= self.ir_weight * ir_lookup.mean(d + 1, a)
                edge_scores[di, pos_to_idx[a]] = np.float32(sc)

        # Apply jxn_gain / jxn_loss deltas directly onto intron edges.
        for (jd, ja), items in jxn_deltas.items():
            di = pos_to_idx[jd]
            ai = pos_to_idx[ja]
            existing = float(edge_scores[di, ai])
            is_ref = (jd, ja) in ref_junctions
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
                edge_scores[di, ai] = np.float32(sc)

        # Apply exon_psi deltas to skipping edges (prev_donor -> next_acceptor).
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
                        if np.isfinite(edge_scores[di, ai]):
                            edge_scores[di, ai] = np.float32(
                                float(edge_scores[di, ai])
                                - self.exon_psi_weight * psi_delta
                            )

        return nodes, edge_scores
