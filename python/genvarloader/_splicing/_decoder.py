from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numba as nb
import numpy as np
from numpy.typing import NDArray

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
def _edges_to_csr_numba(
    m: int,
    edge_di: NDArray[np.int32],
    edge_ai: NDArray[np.int32],
    edge_sc: NDArray[np.float32],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]]:
    """Build incoming-edge CSR arrays ``(in_offsets, in_src, in_score)`` in O(E + m)."""
    n_e = edge_di.shape[0]
    counts = np.zeros(m, dtype=np.int32)
    for e in range(n_e):
        ai = int(edge_ai[e])
        if 0 <= ai < m:
            counts[ai] += 1
    in_offsets = np.empty(m + 1, dtype=np.int32)
    acc = np.int32(0)
    for j in range(m):
        in_offsets[j] = acc
        acc = np.int32(acc + counts[j])
    in_offsets[m] = acc

    in_src = np.empty(int(acc), dtype=np.int32)
    in_score = np.empty(int(acc), dtype=np.float32)
    cursor = in_offsets[:m].copy()
    for e in range(n_e):
        ai = int(edge_ai[e])
        if 0 <= ai < m:
            pos = int(cursor[ai])
            in_src[pos] = edge_di[e]
            in_score[pos] = edge_sc[e]
            cursor[ai] = np.int32(pos + 1)

    out_offsets = np.empty(m + 1, dtype=np.int32)
    w = 0
    for j in range(m):
        out_offsets[j] = np.int32(w)
        lo = int(in_offsets[j])
        hi = int(in_offsets[j + 1])
        deg = hi - lo
        if deg == 0:
            continue
        if deg == 1:
            in_src[w] = in_src[lo]
            in_score[w] = in_score[lo]
            w += 1
            continue
        for p in range(lo + 1, hi):
            s_key = in_src[p]
            v_key = in_score[p]
            q = p - 1
            while q >= lo and in_src[q] > s_key:
                in_src[q + 1] = in_src[q]
                in_score[q + 1] = in_score[q]
                q -= 1
            in_src[q + 1] = s_key
            in_score[q + 1] = v_key
        p = lo
        while p < hi:
            s_cur = in_src[p]
            v_cur = in_score[p]
            while p + 1 < hi and in_src[p + 1] == s_cur:
                p += 1
                v_cur = in_score[p]
            in_src[w] = s_cur
            in_score[w] = v_cur
            w += 1
            p += 1
    out_offsets[m] = np.int32(w)
    return out_offsets, in_src[:w], in_score[:w]


@nb.njit(cache=True)
def _viterbi_topk_dp_csr(
    m: int,
    in_offsets: NDArray[np.int32],
    in_src: NDArray[np.int32],
    in_score: NDArray[np.float32],
    pass_score: float,
    k: int,
) -> tuple[NDArray[np.float32], NDArray[np.int32], NDArray[np.int32]]:
    """Compute top-k Viterbi paths in O((m + E) * k) using CSR incoming edges."""
    neg_inf = np.float32(-np.inf)
    dp = np.full((m, k), neg_inf, dtype=np.float32)
    back_node = np.full((m, k), np.int32(-1), dtype=np.int32)
    back_rank = np.full((m, k), np.int32(-1), dtype=np.int32)
    if m == 0 or k <= 0:
        return dp, back_node, back_rank

    dp[0, 0] = np.float32(0.0)
    ps = np.float32(pass_score)
    ps_finite = np.isfinite(ps)
    best_scores = np.empty(k, dtype=np.float32)
    best_node = np.empty(k, dtype=np.int32)
    best_rank = np.empty(k, dtype=np.int32)

    for j in range(1, m):
        for r in range(k):
            best_scores[r] = neg_inf
            best_node[r] = np.int32(-1)
            best_rank[r] = np.int32(-1)

        if ps_finite:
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

        lo = int(in_offsets[j])
        hi = int(in_offsets[j + 1])
        for e in range(lo, hi):
            es = in_score[e]
            if not np.isfinite(es):
                continue
            i = int(in_src[e])
            if i >= j:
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


@nb.njit(cache=True)
def _backtrack_to_exons_numba(
    nodes: NDArray[np.int32],
    dp: NDArray[np.float32],
    back_node: NDArray[np.int32],
    back_rank: NDArray[np.int32],
    tx_len: int,
    k: int,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    """Backtrack top-k paths and convert introns directly to 0-based exons."""
    m = dp.shape[0]
    valid = np.zeros(k, dtype=np.bool_)
    offsets = np.zeros(k + 1, dtype=np.int32)
    if m == 0 or k <= 0:
        return (
            valid,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            offsets,
        )

    tmp_d = np.empty(m, dtype=np.int32)
    tmp_a = np.empty(m, dtype=np.int32)
    total_ex = 0
    for r0 in range(k):
        if not math.isfinite(float(dp[m - 1, r0])):
            offsets[r0 + 1] = np.int32(total_ex)
            continue
        valid[r0] = True
        cur_j = m - 1
        cur_r = r0
        n_int = 0
        ok = True
        while cur_j > 0:
            bn = int(back_node[cur_j, cur_r])
            br = int(back_rank[cur_j, cur_r])
            if bn < 0:
                n_int = 0
                ok = False
                break
            if br < 0:
                tmp_d[n_int] = np.int32(bn)
                tmp_a[n_int] = np.int32(cur_j)
                n_int += 1
                cur_r = -br - 1
            else:
                cur_r = br
            cur_j = bn
        if not ok:
            n_int = 0
        cur = 0
        n_ex = 0
        for idx in range(n_int - 1, -1, -1):
            d_pos = int(nodes[int(tmp_d[idx])])
            a_pos = int(nodes[int(tmp_a[idx])])
            ex_end = d_pos + 1
            if ex_end > cur:
                n_ex += 1
            if a_pos > cur:
                cur = a_pos
        if cur < tx_len:
            n_ex += 1
        if n_ex == 0 and tx_len > 0:
            n_ex = 1
        total_ex += n_ex
        offsets[r0 + 1] = np.int32(total_ex)

    ex_s_flat = np.empty(total_ex, dtype=np.int32)
    ex_e_flat = np.empty(total_ex, dtype=np.int32)
    w = 0
    for r0 in range(k):
        if not valid[r0]:
            continue
        cur_j = m - 1
        cur_r = r0
        n_int = 0
        while cur_j > 0:
            bn = int(back_node[cur_j, cur_r])
            br = int(back_rank[cur_j, cur_r])
            if bn < 0:
                n_int = 0
                break
            if br < 0:
                tmp_d[n_int] = np.int32(bn)
                tmp_a[n_int] = np.int32(cur_j)
                n_int += 1
                cur_r = -br - 1
            else:
                cur_r = br
            cur_j = bn
        cur = 0
        start_w = w
        for idx in range(n_int - 1, -1, -1):
            d_pos = int(nodes[int(tmp_d[idx])])
            a_pos = int(nodes[int(tmp_a[idx])])
            ex_end = d_pos + 1
            if ex_end > cur:
                ex_s_flat[w] = np.int32(cur)
                ex_e_flat[w] = np.int32(ex_end if ex_end < tx_len else tx_len)
                w += 1
            if a_pos > cur:
                cur = a_pos
        if cur < tx_len:
            ex_s_flat[w] = np.int32(cur)
            ex_e_flat[w] = np.int32(tx_len)
            w += 1
        if w == start_w and tx_len > 0:
            ex_s_flat[w] = np.int32(0)
            ex_e_flat[w] = np.int32(tx_len)
            w += 1

    return valid, ex_s_flat, ex_e_flat, offsets


@nb.njit(cache=True)
def _extract_ref_sites_numba(
    ref_exon_starts: NDArray[np.int32],
    ref_exon_ends: NDArray[np.int32],
    tx_len: int,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    """Extract sorted unique ref donors, acceptors, and (donor, acceptor) pairs."""
    n_s = ref_exon_starts.shape[0]
    n_e = ref_exon_ends.shape[0]
    n_exons = n_s if n_s < n_e else n_e
    if n_exons <= 1 or tx_len <= 1:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, empty

    d_buf = np.empty(n_exons - 1, dtype=np.int32)
    a_buf = np.empty(n_exons - 1, dtype=np.int32)
    jd_buf = np.empty(n_exons - 1, dtype=np.int32)
    ja_buf = np.empty(n_exons - 1, dtype=np.int32)
    nd = 0
    na = 0
    nj = 0
    for e in range(n_exons):
        if e < n_exons - 1:
            ee = int(ref_exon_ends[e])
            if 0 < ee <= tx_len:
                d_buf[nd] = np.int32(ee - 1)
                nd += 1
        if e > 0:
            es = int(ref_exon_starts[e])
            if 0 <= es < tx_len:
                a_buf[na] = np.int32(es)
                na += 1
        if e < n_exons - 1:
            ee = int(ref_exon_ends[e])
            next_es = int(ref_exon_starts[e + 1])
            if 0 < ee <= tx_len and 0 <= next_es < tx_len and ee - 1 < next_es:
                jd_buf[nj] = np.int32(ee - 1)
                ja_buf[nj] = np.int32(next_es)
                nj += 1

    d_out = d_buf[:nd]
    if nd > 1:
        d_out.sort()
        w = 1
        for i in range(1, nd):
            if d_out[i] != d_out[w - 1]:
                d_out[w] = d_out[i]
                w += 1
        d_out = d_out[:w]

    a_out = a_buf[:na]
    if na > 1:
        a_out.sort()
        w = 1
        for i in range(1, na):
            if a_out[i] != a_out[w - 1]:
                a_out[w] = a_out[i]
                w += 1
        a_out = a_out[:w]

    return d_out, a_out, jd_buf[:nj], ja_buf[:nj]


@nb.njit(cache=True)
def _merge_sorted_site_probs_numba(
    p1: NDArray[np.int32],
    v1: NDArray[np.float64],
    p2: NDArray[np.int32],
    v2: NDArray[np.float64],
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Merge two sorted (pos, prob) arrays; p2 overwrites p1 on matching positions."""
    n1 = p1.shape[0]
    n2 = p2.shape[0]
    if n2 == 0:
        return p1, v1
    if n1 == 0:
        return p2, v2
    out_p = np.empty(n1 + n2, dtype=np.int32)
    out_v = np.empty(n1 + n2, dtype=np.float64)
    i = 0
    j = 0
    w = 0
    while i < n1 and j < n2:
        a = int(p1[i])
        b = int(p2[j])
        if a < b:
            out_p[w] = p1[i]
            out_v[w] = v1[i]
            i += 1
        elif b < a:
            out_p[w] = p2[j]
            out_v[w] = v2[j]
            j += 1
        else:
            out_p[w] = p2[j]
            out_v[w] = v2[j]
            i += 1
            j += 1
        w += 1
    while i < n1:
        out_p[w] = p1[i]
        out_v[w] = v1[i]
        i += 1
        w += 1
    while j < n2:
        out_p[w] = p2[j]
        out_v[w] = v2[j]
        j += 1
        w += 1
    return out_p[:w], out_v[:w]


@nb.njit(cache=True)
def _merge_dense_ref_sites_numba(
    hit_pos: NDArray[np.int32],
    hit_prob: NDArray[np.float32],
    row: NDArray[np.float32],
    ref_sites: NDArray[np.int32],
    scale_code: int,
    log2_odds_offset: float,
    log2_odds_temp: float,
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Merge finite ref-site probabilities from dense ``row`` into sorted hits."""
    n_ref = ref_sites.shape[0]
    row_len = row.shape[0]
    eps = 1e-6
    inv_temp = 1.0 / (log2_odds_temp if log2_odds_temp > eps else eps)

    r_pos = np.empty(n_ref, dtype=np.int32)
    r_prob = np.empty(n_ref, dtype=np.float64)
    nr = 0
    for i in range(n_ref):
        p = int(ref_sites[i])
        if 0 <= p < row_len:
            raw_v = float(row[p])
            if math.isfinite(raw_v):
                if scale_code == 0:
                    pr = raw_v
                    if pr < 0.0:
                        pr = 0.0
                    elif pr > 1.0:
                        pr = 1.0
                else:
                    z = (
                        raw_v
                        if scale_code == 1
                        else (raw_v - log2_odds_offset) * inv_temp
                    )
                    if z > 60.0:
                        z = 60.0
                    elif z < -60.0:
                        z = -60.0
                    if z >= 0.0:
                        pr = 1.0 / (1.0 + math.exp(-z))
                    else:
                        ez = math.exp(z)
                        pr = ez / (1.0 + ez)
                r_pos[nr] = np.int32(p)
                r_prob[nr] = pr
                nr += 1

    n_hit = hit_pos.shape[0]
    h_prob64 = np.empty(n_hit, dtype=np.float64)
    for i in range(n_hit):
        h_prob64[i] = float(hit_prob[i])
    if nr == 0:
        return hit_pos, h_prob64
    return _merge_sorted_site_probs_numba(hit_pos, h_prob64, r_pos[:nr], r_prob[:nr])


@nb.njit(cache=True)
def _build_nodes_and_logits_numba(
    d_pos: NDArray[np.int32],
    d_prob: NDArray[np.float64],
    a_pos: NDArray[np.int32],
    a_prob: NDArray[np.float64],
    ref_d: NDArray[np.int32],
    ref_a: NDArray[np.int32],
    extra_pos: NDArray[np.int32],
    anchor_to_reference: bool,
    tx_len: int,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.float64],
]:
    """Build sorted unique nodes, donor/acceptor node indices, and logits in Numba."""
    n_d = d_pos.shape[0]
    n_a = a_pos.shape[0]
    n_rd = ref_d.shape[0] if anchor_to_reference else 0
    n_ra = ref_a.shape[0] if anchor_to_reference else 0
    n_ex = extra_pos.shape[0]
    total = 2 + n_d + n_a + n_rd + n_ra + n_ex
    raw = np.empty(total, dtype=np.int32)
    raw[0] = np.int32(0)
    raw[1] = np.int32(tx_len - 1)
    w = 2
    for i in range(n_d):
        raw[w] = d_pos[i]
        w += 1
    for i in range(n_a):
        raw[w] = a_pos[i]
        w += 1
    for i in range(n_rd):
        raw[w] = ref_d[i]
        w += 1
    for i in range(n_ra):
        raw[w] = ref_a[i]
        w += 1
    for i in range(n_ex):
        raw[w] = extra_pos[i]
        w += 1
    raw.sort()
    u = 1
    for i in range(1, total):
        if raw[i] != raw[u - 1]:
            raw[u] = raw[i]
            u += 1
    nodes = raw[:u]

    eps = 1e-6
    one_m_eps = 1.0 - eps
    d_nidx = np.empty(n_d, dtype=np.int32)
    d_logit = np.empty(n_d, dtype=np.float64)
    ni = 0
    for i in range(n_d):
        p = d_pos[i]
        while nodes[ni] < p:
            ni += 1
        d_nidx[i] = np.int32(ni)
        pr = d_prob[i]
        if pr < eps:
            pr = eps
        elif pr > one_m_eps:
            pr = one_m_eps
        d_logit[i] = math.log(pr / (1.0 - pr))

    a_nidx = np.empty(n_a, dtype=np.int32)
    a_logit = np.empty(n_a, dtype=np.float64)
    ni = 0
    for i in range(n_a):
        p = a_pos[i]
        while nodes[ni] < p:
            ni += 1
        a_nidx[i] = np.int32(ni)
        pr = a_prob[i]
        if pr < eps:
            pr = eps
        elif pr > one_m_eps:
            pr = one_m_eps
        a_logit[i] = math.log(pr / (1.0 - pr))

    return nodes, d_nidx, d_logit, a_nidx, a_logit


@nb.njit(cache=True)
def _build_jxn_nodes_and_idx_numba(
    ed_d: NDArray[np.int32],
    ed_a: NDArray[np.int32],
    ref_d: NDArray[np.int32],
    ref_a: NDArray[np.int32],
    anchor_to_reference: bool,
    tx_len: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Build sorted unique nodes and edge (di, ai) node indices for JunctionEdges."""
    n_e = ed_d.shape[0]
    n_rd = ref_d.shape[0] if anchor_to_reference else 0
    n_ra = ref_a.shape[0] if anchor_to_reference else 0
    total = 2 + 2 * n_e + n_rd + n_ra
    raw = np.empty(total, dtype=np.int32)
    raw[0] = np.int32(0)
    raw[1] = np.int32(tx_len - 1)
    w = 2
    for i in range(n_e):
        raw[w] = ed_d[i]
        w += 1
        raw[w] = ed_a[i]
        w += 1
    for i in range(n_rd):
        raw[w] = ref_d[i]
        w += 1
    for i in range(n_ra):
        raw[w] = ref_a[i]
        w += 1
    raw.sort()
    u = 1
    for i in range(1, total):
        if raw[i] != raw[u - 1]:
            raw[u] = raw[i]
            u += 1
    nodes = raw[:u]

    di_arr = np.empty(n_e, dtype=np.int32)
    ai_arr = np.empty(n_e, dtype=np.int32)
    for i in range(n_e):
        target_d = ed_d[i]
        lo = 0
        hi = u - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            if nodes[mid] < target_d:
                lo = mid + 1
            elif nodes[mid] > target_d:
                hi = mid - 1
            else:
                di_arr[i] = np.int32(mid)
                break
        target_a = ed_a[i]
        lo = 0
        hi = u - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            if nodes[mid] < target_a:
                lo = mid + 1
            elif nodes[mid] > target_a:
                hi = mid - 1
            else:
                ai_arr[i] = np.int32(mid)
                break
    return nodes, di_arr, ai_arr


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


@nb.njit(cache=True)
def _scan_dense_sites_numba(
    row: NDArray[np.float32],
    tx_len: int,
    site_threshold: float,
    scale_code: int,  # 0=prob/usage, 1=logit, 2=log2_odds
    log2_odds_offset: float,
    log2_odds_temp: float,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Single-pass Numba scan over dense site scores without full-array copies."""
    n = row.shape[0]
    if tx_len < n:
        n = tx_len
    if n <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

    eps = 1e-6
    inv_temp = 1.0 / (log2_odds_temp if log2_odds_temp > eps else eps)
    if scale_code == 0:
        raw_thresh = site_threshold
    else:
        pc = site_threshold
        if pc < eps:
            pc = eps
        elif pc > 1.0 - eps:
            pc = 1.0 - eps
        logit_thresh = math.log(pc / (1.0 - pc))
        if scale_code == 1:
            raw_thresh = logit_thresh
        else:
            raw_thresh = (
                log2_odds_offset
                + (log2_odds_temp if log2_odds_temp > eps else eps) * logit_thresh
            )

    count = 0
    for i in range(n):
        v = float(row[i])
        if v >= raw_thresh and math.isfinite(v):
            count += 1
    out_pos = np.empty(count, dtype=np.int32)
    out_prob = np.empty(count, dtype=np.float32)
    if count == 0:
        return out_pos, out_prob

    k = 0
    for i in range(n):
        v = float(row[i])
        if v >= raw_thresh and math.isfinite(v):
            if scale_code == 0:
                p = v
                if p < 0.0:
                    p = 0.0
                elif p > 1.0:
                    p = 1.0
            else:
                z = v if scale_code == 1 else (v - log2_odds_offset) * inv_temp
                if z > 60.0:
                    z = 60.0
                elif z < -60.0:
                    z = -60.0
                if z >= 0.0:
                    p = 1.0 / (1.0 + math.exp(-z))
                else:
                    ez = math.exp(z)
                    p = ez / (1.0 + ez)
            out_pos[k] = np.int32(i)
            out_prob[k] = np.float32(p)
            k += 1
    return out_pos, out_prob


@nb.njit(cache=True)
def _build_dense_ir_prefix_numba(
    ir_row: NDArray[np.float32],
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Single-pass finite-aware prefix sum; omits count array when all values are finite."""
    n = ir_row.shape[0]
    ps = np.empty(n + 1, dtype=np.float64)
    ps[0] = 0.0
    acc_s = 0.0
    first_nonfinite = -1
    for i in range(n):
        v = float(ir_row[i])
        if math.isfinite(v):
            acc_s += v
            ps[i + 1] = acc_s
        else:
            first_nonfinite = i
            break
    if first_nonfinite < 0:
        return ps, np.empty(0, dtype=np.int32)

    pc = np.empty(n + 1, dtype=np.int32)
    for i in range(first_nonfinite + 1):
        pc[i] = np.int32(i)
    acc_c = np.int32(first_nonfinite)
    for i in range(first_nonfinite, n):
        v = float(ir_row[i])
        if math.isfinite(v):
            acc_s += v
            acc_c = np.int32(acc_c + 1)
        ps[i + 1] = acc_s
        pc[i + 1] = acc_c
    return ps, pc


@nb.njit(cache=True)
def _ir_mean_numba(
    intron_start: int,
    intron_end: int,
    is_dense: bool,
    ir_len: int,
    ps: NDArray[np.float64],
    pc: NDArray[np.int32],
    sp_pos: NDArray[np.int32],
) -> float:
    if intron_end <= intron_start:
        return 0.0
    if is_dense:
        a = intron_start if intron_start > 0 else 0
        b = intron_end if intron_end < ir_len else ir_len
        if b <= a:
            return 0.0
        if pc.shape[0] == 0:
            return (ps[b] - ps[a]) / float(b - a)
        cnt = int(pc[b]) - int(pc[a])
        if cnt == 0:
            return 0.0
        return (ps[b] - ps[a]) / float(cnt)
    n_sp = sp_pos.shape[0]
    if n_sp == 0:
        return 0.0
    lo = 0
    hi_b = n_sp
    while lo < hi_b:
        mid = (lo + hi_b) >> 1
        if sp_pos[mid] < intron_start:
            lo = mid + 1
        else:
            hi_b = mid
    hi = lo
    hi_b = n_sp
    while hi < hi_b:
        mid = (hi + hi_b) >> 1
        if sp_pos[mid] < intron_end:
            hi = mid + 1
        else:
            hi_b = mid
    if hi <= lo:
        return 0.0
    return (ps[hi] - ps[lo]) / float(hi - lo)


@nb.njit(cache=True)
def _fill_site_edges_coo_numba(
    donor_pos: NDArray[np.int32],
    donor_logit: NDArray[np.float64],
    donor_nidx: NDArray[np.int32],
    acceptor_pos: NDArray[np.int32],
    acceptor_logit: NDArray[np.float64],
    acceptor_nidx: NDArray[np.int32],
    ref_jxn_d: NDArray[np.int32],
    ref_jxn_a: NDArray[np.int32],
    ref_anchor_bonus: float,
    min_intron_len: int,
    max_intron_len: int,
    has_ir: bool,
    ir_is_dense: bool,
    ir_len: int,
    ir_ps: NDArray[np.float64],
    ir_pc: NDArray[np.int32],
    ir_sp_pos: NDArray[np.int32],
    ir_weight: float,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]]:
    """Build sparse COO edge list ``(di, ai, score)`` directly without O(m^2) matrix."""
    n_d = donor_pos.shape[0]
    n_a = acceptor_pos.shape[0]
    n_ref = ref_jxn_d.shape[0]

    total = 0
    a_start = 0
    for i in range(n_d):
        d = int(donor_pos[i])
        min_a = d + 1 + min_intron_len
        max_a = d + 1 + max_intron_len
        while a_start < n_a and int(acceptor_pos[a_start]) < min_a:
            a_start += 1
        j = a_start
        while j < n_a and int(acceptor_pos[j]) <= max_a:
            j += 1
        total += j - a_start

    out_di = np.empty(total, dtype=np.int32)
    out_ai = np.empty(total, dtype=np.int32)
    out_sc = np.empty(total, dtype=np.float32)
    if total == 0:
        return out_di, out_ai, out_sc

    k = 0
    a_start = 0
    for i in range(n_d):
        d = int(donor_pos[i])
        dl = donor_logit[i]
        di = donor_nidx[i]
        min_a = d + 1 + min_intron_len
        max_a = d + 1 + max_intron_len
        while a_start < n_a and int(acceptor_pos[a_start]) < min_a:
            a_start += 1
        for j in range(a_start, n_a):
            a = int(acceptor_pos[j])
            if a > max_a:
                break
            sc = dl + acceptor_logit[j]
            if ref_anchor_bonus != 0.0 and n_ref > 0:
                for r in range(n_ref):
                    if int(ref_jxn_d[r]) == d and int(ref_jxn_a[r]) == a:
                        sc += ref_anchor_bonus
                        break
            if has_ir:
                sc -= ir_weight * _ir_mean_numba(
                    d + 1, a, ir_is_dense, ir_len, ir_ps, ir_pc, ir_sp_pos
                )
            out_di[k] = di
            out_ai[k] = acceptor_nidx[j]
            out_sc[k] = np.float32(sc)
            k += 1
    return out_di, out_ai, out_sc


@nb.njit(cache=True)
def _combine_site_deltas_numba(
    pos_arr: NDArray[np.int32],
    dp_arr: NDArray[np.int32],
    ds_arr: NDArray[np.float32],
    ev_arr: NDArray[np.int8],
    ci_arr: NDArray[np.int32],
    rs_arr: NDArray[np.float32],
    as_arr: NDArray[np.float32],
    has_ref: bool,
    has_alt: bool,
    target_cid: int,
    tx_len: int,
    combine_mode: int,
    base_d_pos: NDArray[np.int32],
    base_d_prob: NDArray[np.float64],
    base_a_pos: NDArray[np.int32],
    base_a_prob: NDArray[np.float64],
    ref_d_sorted: NDArray[np.int32],
    ref_a_sorted: NDArray[np.int32],
    ref_site_prior: float,
    delta_threshold: float,
    site_threshold: float,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.float64],
]:
    """Aggregate and combine donor/acceptor VariantDeltas in Numba (no Python dicts)."""
    n_rows = pos_arr.shape[0]
    eps = 1e-6

    d_idx = np.empty(n_rows, dtype=np.int32)
    d_pos = np.empty(n_rows, dtype=np.int32)
    a_idx = np.empty(n_rows, dtype=np.int32)
    a_pos = np.empty(n_rows, dtype=np.int32)
    nd = 0
    na = 0
    for i in range(n_rows):
        if target_cid >= 0 and int(ci_arr[i]) != target_cid:
            continue
        ev = int(ev_arr[i])
        if ev == 0 or ev == 1:
            p = int(pos_arr[i]) + int(dp_arr[i])
            if 0 <= p < tx_len:
                d_idx[nd] = np.int32(i)
                d_pos[nd] = np.int32(p)
                nd += 1
        elif ev == 2 or ev == 3:
            p = int(pos_arr[i]) + int(dp_arr[i])
            if 0 <= p < tx_len:
                a_idx[na] = np.int32(i)
                a_pos[na] = np.int32(p)
                na += 1

    out_d_pos = np.empty(nd, dtype=np.int32)
    out_d_prob = np.empty(nd, dtype=np.float64)
    out_d_n = 0
    out_a_pos = np.empty(na, dtype=np.int32)
    out_a_prob = np.empty(na, dtype=np.float64)
    out_a_n = 0

    for side in range(2):
        cnt = nd if side == 0 else na
        if cnt == 0:
            continue
        s_pos = d_pos[:cnt] if side == 0 else a_pos[:cnt]
        s_idx = d_idx[:cnt] if side == 0 else a_idx[:cnt]
        b_pos = base_d_pos if side == 0 else base_a_pos
        b_prob = base_d_prob if side == 0 else base_a_prob
        r_pos = ref_d_sorted if side == 0 else ref_a_sorted
        order = np.argsort(s_pos)

        g_start = 0
        while g_start < cnt:
            p = int(s_pos[order[g_start]])
            g_end = g_start + 1
            while g_end < cnt and int(s_pos[order[g_end]]) == p:
                g_end += 1

            is_ref = False
            lo = 0
            hi = r_pos.shape[0]
            while lo < hi:
                mid = (lo + hi) >> 1
                v = int(r_pos[mid])
                if v < p:
                    lo = mid + 1
                elif v > p:
                    hi = mid
                else:
                    is_ref = True
                    break

            base_p = ref_site_prior if is_ref else eps
            lo = 0
            hi = b_pos.shape[0]
            while lo < hi:
                mid = (lo + hi) >> 1
                v = int(b_pos[mid])
                if v < p:
                    lo = mid + 1
                elif v > p:
                    hi = mid
                else:
                    base_p = b_prob[mid]
                    break

            sum_d = 0.0
            if combine_mode == 1:
                for q in range(g_start, g_end):
                    sum_d += float(ds_arr[s_idx[order[q]]])
                new_p = base_p + sum_d
                if new_p < eps:
                    new_p = eps
                elif new_p > 1.0 - eps:
                    new_p = 1.0 - eps
            elif combine_mode == 2:
                best_d = 0.0
                best_abs = -1.0
                for q in range(g_start, g_end):
                    dv = float(ds_arr[s_idx[order[q]]])
                    sum_d += dv
                    av = abs(dv)
                    if av > best_abs:
                        best_abs = av
                        best_d = dv
                new_p = base_p + best_d
                if new_p < eps:
                    new_p = eps
                elif new_p > 1.0 - eps:
                    new_p = 1.0 - eps
            else:
                bp = base_p
                if bp < eps:
                    bp = eps
                elif bp > 1.0 - eps:
                    bp = 1.0 - eps
                base_logit = math.log(bp / (1.0 - bp))
                delta_logit = 0.0
                for q in range(g_start, g_end):
                    row_i = int(s_idx[order[q]])
                    dv = float(ds_arr[row_i])
                    sum_d += dv
                    use_ra = False
                    if has_ref and has_alt:
                        rv = float(rs_arr[row_i])
                        av = float(as_arr[row_i])
                        if math.isfinite(rv) and math.isfinite(av):
                            use_ra = True
                            rc = rv
                            if rc < eps:
                                rc = eps
                            elif rc > 1.0 - eps:
                                rc = 1.0 - eps
                            ac = av
                            if ac < eps:
                                ac = eps
                            elif ac > 1.0 - eps:
                                ac = 1.0 - eps
                            delta_logit += math.log(ac / (1.0 - ac)) - math.log(
                                rc / (1.0 - rc)
                            )
                    if not use_ra:
                        sp = base_p + dv
                        if sp < eps:
                            sp = eps
                        elif sp > 1.0 - eps:
                            sp = 1.0 - eps
                        delta_logit += math.log(sp / (1.0 - sp)) - base_logit
                z = base_logit + delta_logit
                if z >= 0.0:
                    new_p = 1.0 / (1.0 + math.exp(-z))
                else:
                    ez = math.exp(z)
                    new_p = ez / (1.0 + ez)
                if new_p < eps:
                    new_p = eps
                elif new_p > 1.0 - eps:
                    new_p = 1.0 - eps

            if is_ref or abs(sum_d) >= delta_threshold or new_p >= site_threshold:
                if side == 0:
                    out_d_pos[out_d_n] = np.int32(p)
                    out_d_prob[out_d_n] = new_p
                    out_d_n += 1
                else:
                    out_a_pos[out_a_n] = np.int32(p)
                    out_a_prob[out_a_n] = new_p
                    out_a_n += 1

            g_start = g_end

    return (
        out_d_pos[:out_d_n],
        out_d_prob[:out_d_n],
        out_a_pos[:out_a_n],
        out_a_prob[:out_a_n],
    )


@nb.njit(cache=True)
def _fill_junction_edges_numba(
    intron_starts: NDArray[np.int32],
    intron_ends: NDArray[np.int32],
    scores_row: NDArray[np.float32],
    tx_len: int,
    scale_code: int,  # 0=prob/usage, 1=logit, 2=log2_odds
    log2_odds_offset: float,
    log2_odds_temp: float,
    min_intron_len: int,
    max_intron_len: int,
    ref_jxn_d: NDArray[np.int32],
    ref_jxn_a: NDArray[np.int32],
    ref_anchor_bonus: float,
    has_ir: bool,
    ir_is_dense: bool,
    ir_len: int,
    ir_ps: NDArray[np.float64],
    ir_pc: NDArray[np.int32],
    ir_sp_pos: NDArray[np.int32],
    ir_weight: float,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]]:
    n_e = intron_starts.shape[0]
    out_d = np.empty(n_e, dtype=np.int32)
    out_a = np.empty(n_e, dtype=np.int32)
    out_sc = np.empty(n_e, dtype=np.float32)
    eps = 1e-6
    inv_temp = 1.0 / (log2_odds_temp if log2_odds_temp > eps else eps)
    n_ref = ref_jxn_d.shape[0]
    k = 0
    for e in range(n_e):
        raw_sc = float(scores_row[e])
        if not math.isfinite(raw_sc):
            continue
        d = int(intron_starts[e]) - 1
        a = int(intron_ends[e])
        intron_len = a - d - 1
        if d < 0 or d >= a or a >= tx_len:
            continue
        if intron_len < min_intron_len or intron_len > max_intron_len:
            continue
        if scale_code == 0:
            pc = raw_sc
            if pc < eps:
                pc = eps
            elif pc > 1.0 - eps:
                pc = 1.0 - eps
            sc = math.log(pc / (1.0 - pc))
        elif scale_code == 2:
            sc = (raw_sc - log2_odds_offset) * inv_temp
        else:
            sc = raw_sc
        if ref_anchor_bonus != 0.0 and n_ref > 0:
            for r in range(n_ref):
                if int(ref_jxn_d[r]) == d and int(ref_jxn_a[r]) == a:
                    sc += ref_anchor_bonus
                    break
        if has_ir:
            sc -= ir_weight * _ir_mean_numba(
                d + 1, a, ir_is_dense, ir_len, ir_ps, ir_pc, ir_sp_pos
            )
        out_d[k] = np.int32(d)
        out_a[k] = np.int32(a)
        out_sc[k] = np.float32(sc)
        k += 1
    return out_d[:k], out_a[:k], out_sc[:k]


def _scale_to_code(scale: ScoreScale) -> int:
    if scale in (ScoreScale.PROBABILITY, ScoreScale.USAGE):
        return 0
    if scale is ScoreScale.LOG2_ODDS:
        return 2
    return 1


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
            self._prefix_sum, self._prefix_cnt = _build_dense_ir_prefix_numba(ir_row)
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
            _ir_mean_numba(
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


@nb.njit(cache=True)
def _decode_dense_sites_fused_numba(
    ex_s_in: NDArray[np.int32],
    ex_e_in: NDArray[np.int32],
    tx_len: int,
    d_row: NDArray[np.float32],
    has_donor: bool,
    a_row: NDArray[np.float32],
    has_acceptor: bool,
    ir_row: NDArray[np.float32],
    has_ir_dense: bool,
    scale_code: int,
    site_threshold: float,
    log2_odds_offset: float,
    log2_odds_temp: float,
    anchor_to_reference: bool,
    ref_anchor_bonus: float,
    min_intron_len: int,
    max_intron_len: int,
    pass_score: float,
    ir_weight: float,
    top_k: int,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    """Single-dispatch fused Numba decode for dense SiteSignals."""
    ref_d, ref_a, ref_jxn_d, ref_jxn_a = _extract_ref_sites_numba(
        ex_s_in, ex_e_in, tx_len
    )
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f64 = np.empty(0, dtype=np.float64)

    if has_ir_dense and ir_weight != 0.0 and ir_row.shape[0] > 0:
        ir_ps, ir_pc = _build_dense_ir_prefix_numba(ir_row)
        has_ir = True
        ir_len = ir_row.shape[0]
    else:
        ir_ps = empty_f64
        ir_pc = empty_i32
        has_ir = False
        ir_len = 0

    if has_donor:
        hit_pos, hit_prob = _scan_dense_sites_numba(
            d_row, tx_len, site_threshold, scale_code, log2_odds_offset, log2_odds_temp
        )
        if anchor_to_reference and ref_d.shape[0] > 0:
            d_pos, d_prob = _merge_dense_ref_sites_numba(
                hit_pos,
                hit_prob,
                d_row,
                ref_d,
                scale_code,
                log2_odds_offset,
                log2_odds_temp,
            )
        else:
            d_pos = hit_pos
            d_prob = hit_prob.astype(np.float64)
    else:
        d_pos = empty_i32
        d_prob = empty_f64

    if has_acceptor:
        hit_pos, hit_prob = _scan_dense_sites_numba(
            a_row, tx_len, site_threshold, scale_code, log2_odds_offset, log2_odds_temp
        )
        if anchor_to_reference and ref_a.shape[0] > 0:
            a_pos, a_prob = _merge_dense_ref_sites_numba(
                hit_pos,
                hit_prob,
                a_row,
                ref_a,
                scale_code,
                log2_odds_offset,
                log2_odds_temp,
            )
        else:
            a_pos = hit_pos
            a_prob = hit_prob.astype(np.float64)
    else:
        a_pos = empty_i32
        a_prob = empty_f64

    nodes, d_nidx, d_logit, a_nidx, a_logit = _build_nodes_and_logits_numba(
        d_pos,
        d_prob,
        a_pos,
        a_prob,
        ref_d,
        ref_a,
        empty_i32,
        anchor_to_reference,
        tx_len,
    )
    m = nodes.shape[0]
    if d_pos.shape[0] > 0 and a_pos.shape[0] > 0:
        jxn_d_in = ref_jxn_d if ref_anchor_bonus != 0.0 else empty_i32
        jxn_a_in = ref_jxn_a if ref_anchor_bonus != 0.0 else empty_i32
        coo_di, coo_ai, coo_sc = _fill_site_edges_coo_numba(
            d_pos,
            d_logit,
            d_nidx,
            a_pos,
            a_logit,
            a_nidx,
            jxn_d_in,
            jxn_a_in,
            ref_anchor_bonus,
            min_intron_len,
            max_intron_len,
            has_ir,
            True,
            ir_len,
            ir_ps,
            ir_pc,
            empty_i32,
            ir_weight,
        )
        in_offsets, in_src, in_score = _edges_to_csr_numba(m, coo_di, coo_ai, coo_sc)
    else:
        in_offsets = np.zeros(m + 1, dtype=np.int32)
        in_src = empty_i32
        in_score = np.empty(0, dtype=np.float32)

    dp, back_node, back_rank = _viterbi_topk_dp_csr(
        m, in_offsets, in_src, in_score, pass_score, top_k
    )
    valid, ex_s_flat, ex_e_flat, ex_offsets = _backtrack_to_exons_numba(
        nodes, dp, back_node, back_rank, tx_len, top_k
    )
    return dp[m - 1].copy(), valid, ex_s_flat, ex_e_flat, ex_offsets


@nb.njit(cache=True)
def _decode_junctions_fused_numba(
    ex_s_in: NDArray[np.int32],
    ex_e_in: NDArray[np.int32],
    tx_len: int,
    jxn_starts: NDArray[np.int32],
    jxn_ends: NDArray[np.int32],
    jxn_scores: NDArray[np.float32],
    ir_row: NDArray[np.float32],
    has_ir_dense: bool,
    scale_code: int,
    log2_odds_offset: float,
    log2_odds_temp: float,
    anchor_to_reference: bool,
    ref_anchor_bonus: float,
    min_intron_len: int,
    max_intron_len: int,
    pass_score: float,
    ir_weight: float,
    top_k: int,
) -> tuple[
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    """Single-dispatch fused Numba decode for JunctionEdges."""
    ref_d, ref_a, ref_jxn_d, ref_jxn_a = _extract_ref_sites_numba(
        ex_s_in, ex_e_in, tx_len
    )
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f64 = np.empty(0, dtype=np.float64)

    if has_ir_dense and ir_weight != 0.0 and ir_row.shape[0] > 0:
        ir_ps, ir_pc = _build_dense_ir_prefix_numba(ir_row)
        has_ir = True
        ir_len = ir_row.shape[0]
    else:
        ir_ps = empty_f64
        ir_pc = empty_i32
        has_ir = False
        ir_len = 0

    jxn_d_in = ref_jxn_d if ref_anchor_bonus != 0.0 else empty_i32
    jxn_a_in = ref_jxn_a if ref_anchor_bonus != 0.0 else empty_i32
    ed_d, ed_a, ed_sc = _fill_junction_edges_numba(
        jxn_starts,
        jxn_ends,
        jxn_scores,
        tx_len,
        scale_code,
        log2_odds_offset,
        log2_odds_temp,
        min_intron_len,
        max_intron_len,
        jxn_d_in,
        jxn_a_in,
        ref_anchor_bonus,
        has_ir,
        True,
        ir_len,
        ir_ps,
        ir_pc,
        empty_i32,
        ir_weight,
    )
    nodes, di_arr, ai_arr = _build_jxn_nodes_and_idx_numba(
        ed_d, ed_a, ref_d, ref_a, anchor_to_reference, tx_len
    )
    m = nodes.shape[0]
    if ed_d.shape[0] > 0:
        in_offsets, in_src, in_score = _edges_to_csr_numba(m, di_arr, ai_arr, ed_sc)
    else:
        in_offsets = np.zeros(m + 1, dtype=np.int32)
        in_src = empty_i32
        in_score = np.empty(0, dtype=np.float32)

    dp, back_node, back_rank = _viterbi_topk_dp_csr(
        m, in_offsets, in_src, in_score, pass_score, top_k
    )
    valid, ex_s_flat, ex_e_flat, ex_offsets = _backtrack_to_exons_numba(
        nodes, dp, back_node, back_rank, tx_len, top_k
    )
    return dp[m - 1].copy(), valid, ex_s_flat, ex_e_flat, ex_offsets


@nb.njit(cache=True)
def _decode_site_deltas_fused_numba(
    ex_s_in: NDArray[np.int32],
    ex_e_in: NDArray[np.int32],
    tx_len: int,
    pos_arr: NDArray[np.int32],
    dp_arr: NDArray[np.int32],
    ds_arr: NDArray[np.float32],
    ev_arr: NDArray[np.int8],
    ci_arr: NDArray[np.int16],
    rs_arr: NDArray[np.float32],
    as_arr: NDArray[np.float32],
    has_rs: bool,
    has_as: bool,
    target_cid: int,
    combine_mode: int,
    ref_site_prior: float,
    delta_threshold: float,
    site_threshold: float,
    anchor_to_reference: bool,
    ref_anchor_bonus: float,
    min_intron_len: int,
    max_intron_len: int,
    pass_score: float,
    top_k: int,
) -> tuple[
    bool,
    NDArray[np.float32],
    NDArray[np.bool_],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    """Single-dispatch fused Numba decode for delta-only predictions.

    Returns ``(ok, final_scores, valid, ex_s_flat, ex_e_flat, ex_offsets)``.
    If ``ok`` is ``False``, special junction/exon_psi events are present and
    the caller falls back to the general path.
    """
    n_rows = ev_arr.shape[0]
    for i in range(n_rows):
        ev = int(ev_arr[i])
        if ev == EV_JXN_GAIN or ev == EV_JXN_LOSS or ev == EV_EXON_PSI:
            return (
                False,
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.bool_),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )

    ref_d, ref_a, ref_jxn_d, ref_jxn_a = _extract_ref_sites_numba(
        ex_s_in, ex_e_in, tx_len
    )
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_f64 = np.empty(0, dtype=np.float64)

    if ref_d.shape[0] > 0:
        d_pos = ref_d
        d_prob = np.full(ref_d.shape[0], ref_site_prior, dtype=np.float64)
    else:
        d_pos = empty_i32
        d_prob = empty_f64
    if ref_a.shape[0] > 0:
        a_pos = ref_a
        a_prob = np.full(ref_a.shape[0], ref_site_prior, dtype=np.float64)
    else:
        a_pos = empty_i32
        a_prob = empty_f64

    if n_rows > 0:
        up_d_pos, up_d_prob, up_a_pos, up_a_prob = _combine_site_deltas_numba(
            pos_arr,
            dp_arr,
            ds_arr,
            ev_arr,
            ci_arr,
            rs_arr,
            as_arr,
            has_rs,
            has_as,
            target_cid,
            tx_len,
            combine_mode,
            d_pos,
            d_prob,
            a_pos,
            a_prob,
            ref_d,
            ref_a,
            ref_site_prior,
            delta_threshold,
            site_threshold,
        )
        if up_d_pos.shape[0] > 0:
            d_pos, d_prob = _merge_sorted_site_probs_numba(
                d_pos, d_prob, up_d_pos, up_d_prob
            )
        if up_a_pos.shape[0] > 0:
            a_pos, a_prob = _merge_sorted_site_probs_numba(
                a_pos, a_prob, up_a_pos, up_a_prob
            )

    nodes, d_nidx, d_logit, a_nidx, a_logit = _build_nodes_and_logits_numba(
        d_pos,
        d_prob,
        a_pos,
        a_prob,
        ref_d,
        ref_a,
        empty_i32,
        anchor_to_reference,
        tx_len,
    )
    m = nodes.shape[0]
    if d_pos.shape[0] > 0 and a_pos.shape[0] > 0:
        jxn_d_in = ref_jxn_d if ref_anchor_bonus != 0.0 else empty_i32
        jxn_a_in = ref_jxn_a if ref_anchor_bonus != 0.0 else empty_i32
        coo_di, coo_ai, coo_sc = _fill_site_edges_coo_numba(
            d_pos,
            d_logit,
            d_nidx,
            a_pos,
            a_logit,
            a_nidx,
            jxn_d_in,
            jxn_a_in,
            ref_anchor_bonus,
            min_intron_len,
            max_intron_len,
            False,
            True,
            0,
            empty_f64,
            empty_i32,
            empty_i32,
            0.0,
        )
        in_offsets, in_src, in_score = _edges_to_csr_numba(m, coo_di, coo_ai, coo_sc)
    else:
        in_offsets = np.zeros(m + 1, dtype=np.int32)
        in_src = empty_i32
        in_score = np.empty(0, dtype=np.float32)

    dp, back_node, back_rank = _viterbi_topk_dp_csr(
        m, in_offsets, in_src, in_score, pass_score, top_k
    )
    valid, ex_s_flat, ex_e_flat, ex_offsets = _backtrack_to_exons_numba(
        nodes, dp, back_node, back_rank, tx_len, top_k
    )
    return True, dp[m - 1].copy(), valid, ex_s_flat, ex_e_flat, ex_offsets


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

        ex_s_in = (
            ref_exon_starts
            if isinstance(ref_exon_starts, np.ndarray)
            and ref_exon_starts.dtype == np.int32
            else np.asarray(ref_exon_starts, dtype=np.int32)
        )
        ex_e_in = (
            ref_exon_ends
            if isinstance(ref_exon_ends, np.ndarray) and ref_exon_ends.dtype == np.int32
            else np.asarray(ref_exon_ends, dtype=np.int32)
        )

        # Single-dispatch fused fast paths (1 Numba call instead of ~10)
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
                _decode_junctions_fused_numba(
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
                _decode_dense_sites_fused_numba(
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
            ok, fs, v, esf, eef, eoff = _decode_site_deltas_fused_numba(
                ex_s_in,
                ex_e_in,
                tx_len,
                cd.pos,
                cd.delta_pos,
                cd.delta_score,
                cd.event_code,
                cd.cond_idx,
                cd.ref_score if cd.ref_score is not None else empty_f32,
                cd.alt_score if cd.alt_score is not None else empty_f32,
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
            ref_d, ref_a, ref_jxn_d, ref_jxn_a = _extract_ref_sites_numba(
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
            dp, back_node, back_rank = _viterbi_topk_dp_csr(
                int(nodes.shape[0]),
                in_offsets,
                in_src,
                in_score,
                self.pass_score,
                top_k,
            )
            final_scores = dp[-1]
            valid, ex_s_flat, ex_e_flat, ex_offsets = _backtrack_to_exons_numba(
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
            ed_d, ed_a, ed_sc = _fill_junction_edges_numba(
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
            nodes, di_arr, ai_arr = _build_jxn_nodes_and_idx_numba(
                ed_d, ed_a, ref_d, ref_a, self.anchor_to_reference, tx_len
            )
            m = int(nodes.shape[0])
            if ed_d.shape[0] > 0:
                in_offsets, in_src, in_score = _edges_to_csr_numba(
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
                    hit_pos, hit_prob = _scan_dense_sites_numba(
                        d_row,
                        tx_len,
                        self.site_threshold,
                        scale_code,
                        self.log2_odds_offset,
                        self.log2_odds_temp,
                    )
                    if self.anchor_to_reference and ref_d.shape[0] > 0:
                        d_pos, d_prob = _merge_dense_ref_sites_numba(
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
                    hit_pos, hit_prob = _scan_dense_sites_numba(
                        a_row,
                        tx_len,
                        self.site_threshold,
                        scale_code,
                        self.log2_odds_offset,
                        self.log2_odds_temp,
                    )
                    if self.anchor_to_reference and ref_a.shape[0] > 0:
                        a_pos, a_prob = _merge_dense_ref_sites_numba(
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
                    hit_pos, hit_prob = _scan_dense_sites_numba(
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
                    d_pos, d_prob = _merge_sorted_site_probs_numba(
                        d_pos,
                        d_prob,
                        np.array([p for p, _ in gd_items], dtype=np.int32),
                        np.array([pr for _, pr in gd_items], dtype=np.float64),
                    )
                if ga_items:
                    ga_items.sort()
                    a_pos, a_prob = _merge_sorted_site_probs_numba(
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

                up_d_pos, up_d_prob, up_a_pos, up_a_prob = _combine_site_deltas_numba(
                    pos_arr,
                    dp_arr,
                    ds_arr,
                    ev_arr,
                    ci_arr,
                    rs_arr if rs_arr is not None else empty_f32,
                    as_arr if as_arr is not None else empty_f32,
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
                    d_pos, d_prob = _merge_sorted_site_probs_numba(
                        d_pos, d_prob, up_d_pos, up_d_prob
                    )
                if up_a_pos.shape[0] > 0:
                    a_pos, a_prob = _merge_sorted_site_probs_numba(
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
            _build_nodes_and_logits_numba(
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
            coo_di, coo_ai, coo_sc = _fill_site_edges_coo_numba(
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

        in_offsets, in_src, in_score = _edges_to_csr_numba(m, coo_di, coo_ai, coo_sc)
        return nodes, in_offsets, in_src, in_score
