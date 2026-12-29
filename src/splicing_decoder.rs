//! Rust/PyO3 ports of the splicing Viterbi decoder kernels from
//! `genvarloader._splicing._decoder`.

#![allow(clippy::type_complexity)]

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

const EPS: f64 = 1e-6;
const EV_JXN_GAIN: i8 = 4;
const EV_JXN_LOSS: i8 = 5;
const EV_EXON_PSI: i8 = 6;

#[inline]
fn sigmoid_f64(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

#[inline]
fn score_to_prob_clamped(raw_v: f64, scale_code: i64, log2_odds_offset: f64, inv_temp: f64) -> f64 {
    if scale_code == 0 {
        raw_v.clamp(0.0, 1.0)
    } else {
        let z = if scale_code == 1 {
            raw_v
        } else {
            (raw_v - log2_odds_offset) * inv_temp
        };
        sigmoid_f64(z.clamp(-60.0, 60.0))
    }
}

#[inline]
fn insert_topk(
    best_scores: &mut [f32],
    best_node: &mut [i32],
    best_rank: &mut [i32],
    k: usize,
    cand_score: f32,
    cand_node: i32,
    cand_rank: i32,
) {
    if cand_score <= best_scores[k - 1] {
        return;
    }
    let mut pos = k - 1;
    while pos > 0 && cand_score > best_scores[pos - 1] {
        best_scores[pos] = best_scores[pos - 1];
        best_node[pos] = best_node[pos - 1];
        best_rank[pos] = best_rank[pos - 1];
        pos -= 1;
    }
    best_scores[pos] = cand_score;
    best_node[pos] = cand_node;
    best_rank[pos] = cand_rank;
}

fn edges_to_csr_impl(
    m: usize,
    edge_di: &[i32],
    edge_ai: &[i32],
    edge_sc: &[f32],
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let n_e = edge_di.len();
    let m_i32 = m as i32;
    let mut counts = vec![0i32; m];
    for &ai in edge_ai.iter().take(n_e) {
        if ai >= 0 && ai < m_i32 {
            counts[ai as usize] += 1;
        }
    }

    let mut in_offsets = vec![0i32; m + 1];
    let mut acc = 0i32;
    for j in 0..m {
        in_offsets[j] = acc;
        acc += counts[j];
    }
    in_offsets[m] = acc;

    let mut in_src = vec![0i32; acc as usize];
    let mut in_score = vec![0.0f32; acc as usize];
    let mut cursor = in_offsets[..m].to_vec();
    for e in 0..n_e {
        let ai = edge_ai[e];
        if ai >= 0 && ai < m_i32 {
            let ai_u = ai as usize;
            let pos = cursor[ai_u] as usize;
            in_src[pos] = edge_di[e];
            in_score[pos] = edge_sc[e];
            cursor[ai_u] = (pos + 1) as i32;
        }
    }

    let mut out_offsets = vec![0i32; m + 1];
    let mut w = 0usize;
    for j in 0..m {
        out_offsets[j] = w as i32;
        let lo = in_offsets[j] as usize;
        let hi = in_offsets[j + 1] as usize;
        let deg = hi - lo;
        if deg == 0 {
            continue;
        }
        if deg == 1 {
            in_src[w] = in_src[lo];
            in_score[w] = in_score[lo];
            w += 1;
            continue;
        }
        for p in (lo + 1)..hi {
            let s_key = in_src[p];
            let v_key = in_score[p];
            let mut q = p;
            while q > lo && in_src[q - 1] > s_key {
                in_src[q] = in_src[q - 1];
                in_score[q] = in_score[q - 1];
                q -= 1;
            }
            in_src[q] = s_key;
            in_score[q] = v_key;
        }
        let mut p = lo;
        while p < hi {
            let s_cur = in_src[p];
            let mut v_cur = in_score[p];
            while p + 1 < hi && in_src[p + 1] == s_cur {
                p += 1;
                v_cur = in_score[p];
            }
            in_src[w] = s_cur;
            in_score[w] = v_cur;
            w += 1;
            p += 1;
        }
    }
    out_offsets[m] = w as i32;
    in_src.truncate(w);
    in_score.truncate(w);
    (out_offsets, in_src, in_score)
}

fn viterbi_topk_dp_csr_impl(
    m: usize,
    in_offsets: &[i32],
    in_src: &[i32],
    in_score: &[f32],
    pass_score: f64,
    k: isize,
) -> (Array2<f32>, Array2<i32>, Array2<i32>) {
    let ku = if k <= 0 { 0 } else { k as usize };
    let mut dp = Array2::from_elem((m, ku), f32::NEG_INFINITY);
    let mut back_node = Array2::from_elem((m, ku), -1i32);
    let mut back_rank = Array2::from_elem((m, ku), -1i32);
    if m == 0 || ku == 0 {
        return (dp, back_node, back_rank);
    }

    dp[[0, 0]] = 0.0f32;
    let ps = pass_score as f32;
    let ps_finite = ps.is_finite();
    let mut best_scores = vec![f32::NEG_INFINITY; ku];
    let mut best_node = vec![-1i32; ku];
    let mut best_rank = vec![-1i32; ku];

    for j in 1..m {
        best_scores.fill(f32::NEG_INFINITY);
        best_node.fill(-1);
        best_rank.fill(-1);

        if ps_finite {
            let prev_j = (j - 1) as i32;
            for r in 0..ku {
                let prev_sc = dp[[j - 1, r]];
                if !prev_sc.is_finite() {
                    break;
                }
                insert_topk(
                    &mut best_scores,
                    &mut best_node,
                    &mut best_rank,
                    ku,
                    prev_sc + ps,
                    prev_j,
                    r as i32,
                );
            }
        }

        let lo = in_offsets[j] as usize;
        let hi = in_offsets[j + 1] as usize;
        for e in lo..hi {
            let es = in_score[e];
            if !es.is_finite() {
                continue;
            }
            let i_i32 = in_src[e];
            if i_i32 < 0 || (i_i32 as usize) >= j {
                continue;
            }
            let i = i_i32 as usize;
            for r in 0..ku {
                let prev_sc = dp[[i, r]];
                if !prev_sc.is_finite() {
                    break;
                }
                insert_topk(
                    &mut best_scores,
                    &mut best_node,
                    &mut best_rank,
                    ku,
                    prev_sc + es,
                    i_i32,
                    -((r as i32) + 1),
                );
            }
        }

        for r in 0..ku {
            dp[[j, r]] = best_scores[r];
            back_node[[j, r]] = best_node[r];
            back_rank[[j, r]] = best_rank[r];
        }
    }

    (dp, back_node, back_rank)
}

fn backtrack_to_exons_impl(
    nodes: &[i32],
    dp: &Array2<f32>,
    back_node: &Array2<i32>,
    back_rank: &Array2<i32>,
    tx_len: i32,
    k: isize,
) -> (Vec<bool>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let m = dp.nrows();
    let ku = if k <= 0 { 0 } else { k as usize };
    let mut valid = vec![false; ku];
    let mut offsets = vec![0i32; ku + 1];
    if m == 0 || ku == 0 {
        return (valid, Vec::new(), Vec::new(), offsets);
    }

    let mut tmp_d = vec![0i32; m];
    let mut tmp_a = vec![0i32; m];
    let mut total_ex = 0usize;
    for r0 in 0..ku {
        if !(dp[[m - 1, r0]] as f64).is_finite() {
            offsets[r0 + 1] = total_ex as i32;
            continue;
        }
        valid[r0] = true;
        let mut cur_j = m - 1;
        let mut cur_r = r0;
        let mut n_int = 0usize;
        let mut ok = true;
        while cur_j > 0 {
            let bn = back_node[[cur_j, cur_r]];
            let br = back_rank[[cur_j, cur_r]];
            if bn < 0 {
                n_int = 0;
                ok = false;
                break;
            }
            if br < 0 {
                tmp_d[n_int] = bn;
                tmp_a[n_int] = cur_j as i32;
                n_int += 1;
                cur_r = (-br - 1) as usize;
            } else {
                cur_r = br as usize;
            }
            cur_j = bn as usize;
        }
        if !ok {
            n_int = 0;
        }
        let mut cur = 0i32;
        let mut n_ex = 0usize;
        for idx in (0..n_int).rev() {
            let d_pos = nodes[tmp_d[idx] as usize];
            let a_pos = nodes[tmp_a[idx] as usize];
            let ex_end = d_pos + 1;
            if ex_end > cur {
                n_ex += 1;
            }
            if a_pos > cur {
                cur = a_pos;
            }
        }
        if cur < tx_len {
            n_ex += 1;
        }
        if n_ex == 0 && tx_len > 0 {
            n_ex = 1;
        }
        total_ex += n_ex;
        offsets[r0 + 1] = total_ex as i32;
    }

    let mut ex_s_flat = vec![0i32; total_ex];
    let mut ex_e_flat = vec![0i32; total_ex];
    let mut w = 0usize;
    for (r0, &is_valid) in valid.iter().enumerate().take(ku) {
        if !is_valid {
            continue;
        }
        let mut cur_j = m - 1;
        let mut cur_r = r0;
        let mut n_int = 0usize;
        while cur_j > 0 {
            let bn = back_node[[cur_j, cur_r]];
            let br = back_rank[[cur_j, cur_r]];
            if bn < 0 {
                n_int = 0;
                break;
            }
            if br < 0 {
                tmp_d[n_int] = bn;
                tmp_a[n_int] = cur_j as i32;
                n_int += 1;
                cur_r = (-br - 1) as usize;
            } else {
                cur_r = br as usize;
            }
            cur_j = bn as usize;
        }
        let mut cur = 0i32;
        let start_w = w;
        for idx in (0..n_int).rev() {
            let d_pos = nodes[tmp_d[idx] as usize];
            let a_pos = nodes[tmp_a[idx] as usize];
            let ex_end = d_pos + 1;
            if ex_end > cur {
                ex_s_flat[w] = cur;
                ex_e_flat[w] = if ex_end < tx_len { ex_end } else { tx_len };
                w += 1;
            }
            if a_pos > cur {
                cur = a_pos;
            }
        }
        if cur < tx_len {
            ex_s_flat[w] = cur;
            ex_e_flat[w] = tx_len;
            w += 1;
        }
        if w == start_w && tx_len > 0 {
            ex_s_flat[w] = 0;
            ex_e_flat[w] = tx_len;
            w += 1;
        }
    }

    (valid, ex_s_flat, ex_e_flat, offsets)
}

fn extract_ref_sites_impl(
    ref_exon_starts: &[i32],
    ref_exon_ends: &[i32],
    tx_len: i32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let n_exons = ref_exon_starts.len().min(ref_exon_ends.len());
    if n_exons <= 1 || tx_len <= 1 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }

    let mut d_out = Vec::with_capacity(n_exons - 1);
    let mut a_out = Vec::with_capacity(n_exons - 1);
    let mut jd_out = Vec::with_capacity(n_exons - 1);
    let mut ja_out = Vec::with_capacity(n_exons - 1);
    for e in 0..n_exons {
        if e < n_exons - 1 {
            let ee = ref_exon_ends[e];
            if ee > 0 && ee <= tx_len {
                d_out.push(ee - 1);
            }
        }
        if e > 0 {
            let es = ref_exon_starts[e];
            if es >= 0 && es < tx_len {
                a_out.push(es);
            }
        }
        if e < n_exons - 1 {
            let ee = ref_exon_ends[e];
            let next_es = ref_exon_starts[e + 1];
            if ee > 0 && ee <= tx_len && next_es >= 0 && next_es < tx_len && ee - 1 < next_es {
                jd_out.push(ee - 1);
                ja_out.push(next_es);
            }
        }
    }

    if d_out.len() > 1 {
        d_out.sort_unstable();
        d_out.dedup();
    }
    if a_out.len() > 1 {
        a_out.sort_unstable();
        a_out.dedup();
    }
    (d_out, a_out, jd_out, ja_out)
}

fn merge_sorted_site_probs_impl(
    p1: &[i32],
    v1: &[f64],
    p2: &[i32],
    v2: &[f64],
) -> (Vec<i32>, Vec<f64>) {
    let n1 = p1.len();
    let n2 = p2.len();
    if n2 == 0 {
        return (p1.to_vec(), v1.to_vec());
    }
    if n1 == 0 {
        return (p2.to_vec(), v2.to_vec());
    }
    let mut out_p = Vec::with_capacity(n1 + n2);
    let mut out_v = Vec::with_capacity(n1 + n2);
    let (mut i, mut j) = (0usize, 0usize);
    while i < n1 && j < n2 {
        let a = p1[i];
        let b = p2[j];
        if a < b {
            out_p.push(a);
            out_v.push(v1[i]);
            i += 1;
        } else if b < a {
            out_p.push(b);
            out_v.push(v2[j]);
            j += 1;
        } else {
            out_p.push(b);
            out_v.push(v2[j]);
            i += 1;
            j += 1;
        }
    }
    while i < n1 {
        out_p.push(p1[i]);
        out_v.push(v1[i]);
        i += 1;
    }
    while j < n2 {
        out_p.push(p2[j]);
        out_v.push(v2[j]);
        j += 1;
    }
    (out_p, out_v)
}

fn merge_dense_ref_sites_impl(
    hit_pos: &[i32],
    hit_prob: &[f32],
    row: &[f32],
    ref_sites: &[i32],
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
) -> (Vec<i32>, Vec<f64>) {
    let inv_temp = 1.0
        / if log2_odds_temp > EPS {
            log2_odds_temp
        } else {
            EPS
        };
    let row_len = row.len() as i32;
    let mut r_pos = Vec::with_capacity(ref_sites.len());
    let mut r_prob = Vec::with_capacity(ref_sites.len());
    for &p in ref_sites {
        if p >= 0 && p < row_len {
            let raw_v = row[p as usize] as f64;
            if raw_v.is_finite() {
                r_pos.push(p);
                r_prob.push(score_to_prob_clamped(
                    raw_v,
                    scale_code,
                    log2_odds_offset,
                    inv_temp,
                ));
            }
        }
    }
    let h_prob64: Vec<f64> = hit_prob.iter().map(|&x| x as f64).collect();
    if r_pos.is_empty() {
        return (hit_pos.to_vec(), h_prob64);
    }
    merge_sorted_site_probs_impl(hit_pos, &h_prob64, &r_pos, &r_prob)
}

#[allow(clippy::too_many_arguments)]
fn build_nodes_and_logits_impl(
    d_pos: &[i32],
    d_prob: &[f64],
    a_pos: &[i32],
    a_prob: &[f64],
    ref_d: &[i32],
    ref_a: &[i32],
    extra_pos: &[i32],
    anchor_to_reference: bool,
    tx_len: i32,
) -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<i32>, Vec<f64>) {
    let n_d = d_pos.len();
    let n_a = a_pos.len();
    let n_rd = if anchor_to_reference { ref_d.len() } else { 0 };
    let n_ra = if anchor_to_reference { ref_a.len() } else { 0 };
    let n_ex = extra_pos.len();

    let mut nodes = Vec::with_capacity(2 + n_d + n_a + n_rd + n_ra + n_ex);
    nodes.push(0);
    nodes.push(tx_len - 1);
    nodes.extend_from_slice(d_pos);
    nodes.extend_from_slice(a_pos);
    if anchor_to_reference {
        nodes.extend_from_slice(ref_d);
        nodes.extend_from_slice(ref_a);
    }
    nodes.extend_from_slice(extra_pos);
    nodes.sort_unstable();
    nodes.dedup();

    let one_m_eps = 1.0 - EPS;
    let mut d_nidx = Vec::with_capacity(n_d);
    let mut d_logit = Vec::with_capacity(n_d);
    let mut ni = 0usize;
    for i in 0..n_d {
        let p = d_pos[i];
        while nodes[ni] < p {
            ni += 1;
        }
        d_nidx.push(ni as i32);
        let pr = d_prob[i].clamp(EPS, one_m_eps);
        d_logit.push((pr / (1.0 - pr)).ln());
    }

    let mut a_nidx = Vec::with_capacity(n_a);
    let mut a_logit = Vec::with_capacity(n_a);
    ni = 0;
    for i in 0..n_a {
        let p = a_pos[i];
        while nodes[ni] < p {
            ni += 1;
        }
        a_nidx.push(ni as i32);
        let pr = a_prob[i].clamp(EPS, one_m_eps);
        a_logit.push((pr / (1.0 - pr)).ln());
    }

    (nodes, d_nidx, d_logit, a_nidx, a_logit)
}

fn build_jxn_nodes_and_idx_impl(
    ed_d: &[i32],
    ed_a: &[i32],
    ref_d: &[i32],
    ref_a: &[i32],
    anchor_to_reference: bool,
    tx_len: i32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let n_e = ed_d.len();
    let n_rd = if anchor_to_reference { ref_d.len() } else { 0 };
    let n_ra = if anchor_to_reference { ref_a.len() } else { 0 };
    let mut nodes = Vec::with_capacity(2 + 2 * n_e + n_rd + n_ra);
    nodes.push(0);
    nodes.push(tx_len - 1);
    for i in 0..n_e {
        nodes.push(ed_d[i]);
        nodes.push(ed_a[i]);
    }
    if anchor_to_reference {
        nodes.extend_from_slice(ref_d);
        nodes.extend_from_slice(ref_a);
    }
    nodes.sort_unstable();
    nodes.dedup();

    let mut di_arr = vec![0i32; n_e];
    let mut ai_arr = vec![0i32; n_e];
    for i in 0..n_e {
        if let Ok(idx) = nodes.binary_search(&ed_d[i]) {
            di_arr[i] = idx as i32;
        }
        if let Ok(idx) = nodes.binary_search(&ed_a[i]) {
            ai_arr[i] = idx as i32;
        }
    }
    (nodes, di_arr, ai_arr)
}

fn scan_dense_sites_impl(
    row: &[f32],
    tx_len: i32,
    site_threshold: f64,
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
) -> (Vec<i32>, Vec<f32>) {
    let n = if tx_len <= 0 {
        0
    } else {
        row.len().min(tx_len as usize)
    };
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let eff_temp = if log2_odds_temp > EPS {
        log2_odds_temp
    } else {
        EPS
    };
    let inv_temp = 1.0 / eff_temp;
    let raw_thresh = if scale_code == 0 {
        site_threshold
    } else {
        let pc = site_threshold.clamp(EPS, 1.0 - EPS);
        let logit_thresh = (pc / (1.0 - pc)).ln();
        if scale_code == 1 {
            logit_thresh
        } else {
            log2_odds_offset + eff_temp * logit_thresh
        }
    };

    let mut out_pos = Vec::new();
    let mut out_prob = Vec::new();
    for (i, &rv) in row.iter().take(n).enumerate() {
        let v = rv as f64;
        if v >= raw_thresh && v.is_finite() {
            let p = score_to_prob_clamped(v, scale_code, log2_odds_offset, inv_temp);
            out_pos.push(i as i32);
            out_prob.push(p as f32);
        }
    }
    (out_pos, out_prob)
}

fn build_dense_ir_prefix_impl(ir_row: &[f32]) -> (Vec<f64>, Vec<i32>) {
    let n = ir_row.len();
    let mut ps = vec![0.0f64; n + 1];
    let mut acc_s = 0.0f64;
    let mut first_nonfinite: Option<usize> = None;
    for (i, &rv) in ir_row.iter().enumerate() {
        let v = rv as f64;
        if v.is_finite() {
            acc_s += v;
            ps[i + 1] = acc_s;
        } else {
            first_nonfinite = Some(i);
            break;
        }
    }
    let Some(start) = first_nonfinite else {
        return (ps, Vec::new());
    };

    let mut pc = vec![0i32; n + 1];
    for (i, slot) in pc.iter_mut().enumerate().take(start + 1) {
        *slot = i as i32;
    }
    let mut acc_c = start as i32;
    for (i, &rv) in ir_row.iter().enumerate().skip(start) {
        let v = rv as f64;
        if v.is_finite() {
            acc_s += v;
            acc_c += 1;
        }
        ps[i + 1] = acc_s;
        pc[i + 1] = acc_c;
    }
    (ps, pc)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn ir_mean_impl(
    intron_start: i32,
    intron_end: i32,
    is_dense: bool,
    ir_len: i32,
    ps: &[f64],
    pc: &[i32],
    sp_pos: &[i32],
) -> f64 {
    if intron_end <= intron_start {
        return 0.0;
    }
    if is_dense {
        let a = intron_start.max(0);
        let b = intron_end.min(ir_len);
        if b <= a {
            return 0.0;
        }
        let au = a as usize;
        let bu = b as usize;
        if pc.is_empty() {
            return (ps[bu] - ps[au]) / (b - a) as f64;
        }
        let cnt = pc[bu] - pc[au];
        if cnt == 0 {
            return 0.0;
        }
        return (ps[bu] - ps[au]) / cnt as f64;
    }
    let n_sp = sp_pos.len();
    if n_sp == 0 {
        return 0.0;
    }
    let lo = sp_pos.partition_point(|&x| x < intron_start);
    let hi = lo + sp_pos[lo..].partition_point(|&x| x < intron_end);
    if hi <= lo {
        return 0.0;
    }
    (ps[hi] - ps[lo]) / (hi - lo) as f64
}

#[allow(clippy::too_many_arguments)]
fn fill_site_edges_coo_impl(
    donor_pos: &[i32],
    donor_logit: &[f64],
    donor_nidx: &[i32],
    acceptor_pos: &[i32],
    acceptor_logit: &[f64],
    acceptor_nidx: &[i32],
    ref_jxn_d: &[i32],
    ref_jxn_a: &[i32],
    ref_anchor_bonus: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    has_ir: bool,
    ir_is_dense: bool,
    ir_len: i32,
    ir_ps: &[f64],
    ir_pc: &[i32],
    ir_sp_pos: &[i32],
    ir_weight: f64,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let n_d = donor_pos.len();
    let n_a = acceptor_pos.len();
    let n_ref = ref_jxn_d.len();

    let mut total = 0usize;
    let mut a_start = 0usize;
    for &d in donor_pos.iter().take(n_d) {
        let min_a = d + 1 + min_intron_len;
        let max_a = d + 1 + max_intron_len;
        while a_start < n_a && acceptor_pos[a_start] < min_a {
            a_start += 1;
        }
        let mut j = a_start;
        while j < n_a && acceptor_pos[j] <= max_a {
            j += 1;
        }
        total += j - a_start;
    }

    let mut out_di = Vec::with_capacity(total);
    let mut out_ai = Vec::with_capacity(total);
    let mut out_sc = Vec::with_capacity(total);
    if total == 0 {
        return (out_di, out_ai, out_sc);
    }

    a_start = 0;
    for i in 0..n_d {
        let d = donor_pos[i];
        let dl = donor_logit[i];
        let di = donor_nidx[i];
        let min_a = d + 1 + min_intron_len;
        let max_a = d + 1 + max_intron_len;
        while a_start < n_a && acceptor_pos[a_start] < min_a {
            a_start += 1;
        }
        for j in a_start..n_a {
            let a = acceptor_pos[j];
            if a > max_a {
                break;
            }
            let mut sc = dl + acceptor_logit[j];
            if ref_anchor_bonus != 0.0 && n_ref > 0 {
                for r in 0..n_ref {
                    if ref_jxn_d[r] == d && ref_jxn_a[r] == a {
                        sc += ref_anchor_bonus;
                        break;
                    }
                }
            }
            if has_ir {
                sc -= ir_weight
                    * ir_mean_impl(d + 1, a, ir_is_dense, ir_len, ir_ps, ir_pc, ir_sp_pos);
            }
            out_di.push(di);
            out_ai.push(acceptor_nidx[j]);
            out_sc.push(sc as f32);
        }
    }
    (out_di, out_ai, out_sc)
}

#[allow(clippy::too_many_arguments)]
fn combine_site_deltas_impl(
    pos_arr: &[i32],
    dp_arr: &[i32],
    ds_arr: &[f32],
    ev_arr: &[i8],
    ci_arr: &[i32],
    rs_arr: &[f32],
    as_arr: &[f32],
    has_ref: bool,
    has_alt: bool,
    target_cid: i32,
    tx_len: i32,
    combine_mode: i64,
    base_d_pos: &[i32],
    base_d_prob: &[f64],
    base_a_pos: &[i32],
    base_a_prob: &[f64],
    ref_d_sorted: &[i32],
    ref_a_sorted: &[i32],
    ref_site_prior: f64,
    delta_threshold: f64,
    site_threshold: f64,
) -> (Vec<i32>, Vec<f64>, Vec<i32>, Vec<f64>) {
    let n_rows = pos_arr.len();
    let one_m_eps = 1.0 - EPS;

    let mut d_idx = Vec::new();
    let mut d_pos = Vec::new();
    let mut a_idx = Vec::new();
    let mut a_pos = Vec::new();
    for i in 0..n_rows {
        if target_cid >= 0 && ci_arr[i] != target_cid {
            continue;
        }
        let ev = ev_arr[i];
        if ev == 0 || ev == 1 {
            let p = pos_arr[i] + dp_arr[i];
            if p >= 0 && p < tx_len {
                d_idx.push(i);
                d_pos.push(p);
            }
        } else if ev == 2 || ev == 3 {
            let p = pos_arr[i] + dp_arr[i];
            if p >= 0 && p < tx_len {
                a_idx.push(i);
                a_pos.push(p);
            }
        }
    }

    let mut out_d_pos = Vec::new();
    let mut out_d_prob = Vec::new();
    let mut out_a_pos = Vec::new();
    let mut out_a_prob = Vec::new();

    for side in 0..2 {
        let (s_pos, s_idx, b_pos, b_prob, r_pos, dst_pos, dst_prob) = if side == 0 {
            (
                &d_pos,
                &d_idx,
                base_d_pos,
                base_d_prob,
                ref_d_sorted,
                &mut out_d_pos,
                &mut out_d_prob,
            )
        } else {
            (
                &a_pos,
                &a_idx,
                base_a_pos,
                base_a_prob,
                ref_a_sorted,
                &mut out_a_pos,
                &mut out_a_prob,
            )
        };
        let cnt = s_pos.len();
        if cnt == 0 {
            continue;
        }
        let mut order: Vec<usize> = (0..cnt).collect();
        order.sort_by_key(|&k| s_pos[k]);

        let mut g_start = 0usize;
        while g_start < cnt {
            let p = s_pos[order[g_start]];
            let mut g_end = g_start + 1;
            while g_end < cnt && s_pos[order[g_end]] == p {
                g_end += 1;
            }

            let is_ref = r_pos.binary_search(&p).is_ok();
            let base_p = match b_pos.binary_search(&p) {
                Ok(mid) => b_prob[mid],
                Err(_) => {
                    if is_ref {
                        ref_site_prior
                    } else {
                        EPS
                    }
                }
            };

            let mut sum_d = 0.0f64;
            let new_p = if combine_mode == 1 {
                for &ord in &order[g_start..g_end] {
                    sum_d += ds_arr[s_idx[ord]] as f64;
                }
                (base_p + sum_d).clamp(EPS, one_m_eps)
            } else if combine_mode == 2 {
                let mut best_d = 0.0f64;
                let mut best_abs = -1.0f64;
                for &ord in &order[g_start..g_end] {
                    let dv = ds_arr[s_idx[ord]] as f64;
                    sum_d += dv;
                    let av = dv.abs();
                    if av > best_abs {
                        best_abs = av;
                        best_d = dv;
                    }
                }
                (base_p + best_d).clamp(EPS, one_m_eps)
            } else {
                let bp = base_p.clamp(EPS, one_m_eps);
                let base_logit = (bp / (1.0 - bp)).ln();
                let mut delta_logit = 0.0f64;
                for &ord in &order[g_start..g_end] {
                    let row_i = s_idx[ord];
                    let dv = ds_arr[row_i] as f64;
                    sum_d += dv;
                    let mut use_ra = false;
                    if has_ref && has_alt {
                        let rv = rs_arr[row_i] as f64;
                        let av = as_arr[row_i] as f64;
                        if rv.is_finite() && av.is_finite() {
                            use_ra = true;
                            let rc = rv.clamp(EPS, one_m_eps);
                            let ac = av.clamp(EPS, one_m_eps);
                            delta_logit += (ac / (1.0 - ac)).ln() - (rc / (1.0 - rc)).ln();
                        }
                    }
                    if !use_ra {
                        let sp = (base_p + dv).clamp(EPS, one_m_eps);
                        delta_logit += (sp / (1.0 - sp)).ln() - base_logit;
                    }
                }
                sigmoid_f64(base_logit + delta_logit).clamp(EPS, one_m_eps)
            };

            if is_ref || sum_d.abs() >= delta_threshold || new_p >= site_threshold {
                dst_pos.push(p);
                dst_prob.push(new_p);
            }
            g_start = g_end;
        }
    }

    (out_d_pos, out_d_prob, out_a_pos, out_a_prob)
}

#[allow(clippy::too_many_arguments)]
fn fill_junction_edges_impl(
    intron_starts: &[i32],
    intron_ends: &[i32],
    scores_row: &[f32],
    tx_len: i32,
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    ref_jxn_d: &[i32],
    ref_jxn_a: &[i32],
    ref_anchor_bonus: f64,
    has_ir: bool,
    ir_is_dense: bool,
    ir_len: i32,
    ir_ps: &[f64],
    ir_pc: &[i32],
    ir_sp_pos: &[i32],
    ir_weight: f64,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let n_e = intron_starts.len();
    let mut out_d = Vec::with_capacity(n_e);
    let mut out_a = Vec::with_capacity(n_e);
    let mut out_sc = Vec::with_capacity(n_e);
    let inv_temp = 1.0
        / if log2_odds_temp > EPS {
            log2_odds_temp
        } else {
            EPS
        };
    let one_m_eps = 1.0 - EPS;
    let n_ref = ref_jxn_d.len();

    for e in 0..n_e {
        let raw_sc = scores_row[e] as f64;
        if !raw_sc.is_finite() {
            continue;
        }
        let d = intron_starts[e] - 1;
        let a = intron_ends[e];
        let intron_len = a - d - 1;
        if d < 0 || d >= a || a >= tx_len {
            continue;
        }
        if intron_len < min_intron_len || intron_len > max_intron_len {
            continue;
        }
        let mut sc = if scale_code == 0 {
            let pc = raw_sc.clamp(EPS, one_m_eps);
            (pc / (1.0 - pc)).ln()
        } else if scale_code == 2 {
            (raw_sc - log2_odds_offset) * inv_temp
        } else {
            raw_sc
        };
        if ref_anchor_bonus != 0.0 && n_ref > 0 {
            for r in 0..n_ref {
                if ref_jxn_d[r] == d && ref_jxn_a[r] == a {
                    sc += ref_anchor_bonus;
                    break;
                }
            }
        }
        if has_ir {
            sc -= ir_weight * ir_mean_impl(d + 1, a, ir_is_dense, ir_len, ir_ps, ir_pc, ir_sp_pos);
        }
        out_d.push(d);
        out_a.push(a);
        out_sc.push(sc as f32);
    }
    (out_d, out_a, out_sc)
}

#[pyfunction]
pub fn splicing_edges_to_csr<'py>(
    py: Python<'py>,
    m: usize,
    edge_di: PyReadonlyArray1<i32>,
    edge_ai: PyReadonlyArray1<i32>,
    edge_sc: PyReadonlyArray1<f32>,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let (off, src, sc) = edges_to_csr_impl(
        m,
        edge_di.as_slice()?,
        edge_ai.as_slice()?,
        edge_sc.as_slice()?,
    );
    Ok((
        off.into_pyarray(py),
        src.into_pyarray(py),
        sc.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_viterbi_topk_dp_csr<'py>(
    py: Python<'py>,
    m: usize,
    in_offsets: PyReadonlyArray1<i32>,
    in_src: PyReadonlyArray1<i32>,
    in_score: PyReadonlyArray1<f32>,
    pass_score: f64,
    k: isize,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<i32>>,
)> {
    let (dp, bn, br) = viterbi_topk_dp_csr_impl(
        m,
        in_offsets.as_slice()?,
        in_src.as_slice()?,
        in_score.as_slice()?,
        pass_score,
        k,
    );
    Ok((
        dp.into_pyarray(py),
        bn.into_pyarray(py),
        br.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_viterbi_topk_dp<'py>(
    py: Python<'py>,
    edge_scores: PyReadonlyArray2<f32>,
    pass_scores: PyReadonlyArray1<f32>,
    k: isize,
) -> PyResult<(
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray2<i32>>,
)> {
    let es_view = edge_scores.as_array();
    let ps_slice = pass_scores.as_slice()?;
    let m = es_view.nrows();
    let ku = if k <= 0 { 0 } else { k as usize };
    let mut dp = Array2::from_elem((m, ku), f32::NEG_INFINITY);
    let mut back_node = Array2::from_elem((m, ku), -1i32);
    let mut back_rank = Array2::from_elem((m, ku), -1i32);
    if m == 0 || ku == 0 {
        return Ok((
            dp.into_pyarray(py),
            back_node.into_pyarray(py),
            back_rank.into_pyarray(py),
        ));
    }

    dp[[0, 0]] = 0.0f32;
    let mut best_scores = vec![f32::NEG_INFINITY; ku];
    let mut best_node = vec![-1i32; ku];
    let mut best_rank = vec![-1i32; ku];

    for j in 1..m {
        best_scores.fill(f32::NEG_INFINITY);
        best_node.fill(-1);
        best_rank.fill(-1);

        let ps = ps_slice[j - 1];
        if ps.is_finite() {
            let prev_j = (j - 1) as i32;
            for r in 0..ku {
                let prev_sc = dp[[j - 1, r]];
                if !prev_sc.is_finite() {
                    break;
                }
                insert_topk(
                    &mut best_scores,
                    &mut best_node,
                    &mut best_rank,
                    ku,
                    prev_sc + ps,
                    prev_j,
                    r as i32,
                );
            }
        }

        for i in 0..j {
            let es = es_view[[i, j]];
            if !es.is_finite() {
                continue;
            }
            let prev_i = i as i32;
            for r in 0..ku {
                let prev_sc = dp[[i, r]];
                if !prev_sc.is_finite() {
                    break;
                }
                insert_topk(
                    &mut best_scores,
                    &mut best_node,
                    &mut best_rank,
                    ku,
                    prev_sc + es,
                    prev_i,
                    -((r as i32) + 1),
                );
            }
        }

        for r in 0..ku {
            dp[[j, r]] = best_scores[r];
            back_node[[j, r]] = best_node[r];
            back_rank[[j, r]] = best_rank[r];
        }
    }

    Ok((
        dp.into_pyarray(py),
        back_node.into_pyarray(py),
        back_rank.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_backtrack_to_exons<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray1<i32>,
    dp: PyReadonlyArray2<f32>,
    back_node: PyReadonlyArray2<i32>,
    back_rank: PyReadonlyArray2<i32>,
    tx_len: i32,
    k: isize,
) -> PyResult<(
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let (valid, ex_s, ex_e, offsets) = backtrack_to_exons_impl(
        nodes.as_slice()?,
        &dp.as_array().to_owned(),
        &back_node.as_array().to_owned(),
        &back_rank.as_array().to_owned(),
        tx_len,
        k,
    );
    Ok((
        valid.into_pyarray(py),
        ex_s.into_pyarray(py),
        ex_e.into_pyarray(py),
        offsets.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_extract_ref_sites<'py>(
    py: Python<'py>,
    ref_exon_starts: PyReadonlyArray1<i32>,
    ref_exon_ends: PyReadonlyArray1<i32>,
    tx_len: i32,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let (d, a, jd, ja) = extract_ref_sites_impl(
        ref_exon_starts.as_slice()?,
        ref_exon_ends.as_slice()?,
        tx_len,
    );
    Ok((
        d.into_pyarray(py),
        a.into_pyarray(py),
        jd.into_pyarray(py),
        ja.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_merge_sorted_site_probs<'py>(
    py: Python<'py>,
    p1: PyReadonlyArray1<i32>,
    v1: PyReadonlyArray1<f64>,
    p2: PyReadonlyArray1<i32>,
    v2: PyReadonlyArray1<f64>,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f64>>)> {
    let (op, ov) = merge_sorted_site_probs_impl(
        p1.as_slice()?,
        v1.as_slice()?,
        p2.as_slice()?,
        v2.as_slice()?,
    );
    Ok((op.into_pyarray(py), ov.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_merge_dense_ref_sites<'py>(
    py: Python<'py>,
    hit_pos: PyReadonlyArray1<i32>,
    hit_prob: PyReadonlyArray1<f32>,
    row: PyReadonlyArray1<f32>,
    ref_sites: PyReadonlyArray1<i32>,
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f64>>)> {
    let (op, ov) = merge_dense_ref_sites_impl(
        hit_pos.as_slice()?,
        hit_prob.as_slice()?,
        row.as_slice()?,
        ref_sites.as_slice()?,
        scale_code,
        log2_odds_offset,
        log2_odds_temp,
    );
    Ok((op.into_pyarray(py), ov.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_build_nodes_and_logits<'py>(
    py: Python<'py>,
    d_pos: PyReadonlyArray1<i32>,
    d_prob: PyReadonlyArray1<f64>,
    a_pos: PyReadonlyArray1<i32>,
    a_prob: PyReadonlyArray1<f64>,
    ref_d: PyReadonlyArray1<i32>,
    ref_a: PyReadonlyArray1<i32>,
    extra_pos: PyReadonlyArray1<i32>,
    anchor_to_reference: bool,
    tx_len: i32,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let (nodes, d_nidx, d_logit, a_nidx, a_logit) = build_nodes_and_logits_impl(
        d_pos.as_slice()?,
        d_prob.as_slice()?,
        a_pos.as_slice()?,
        a_prob.as_slice()?,
        ref_d.as_slice()?,
        ref_a.as_slice()?,
        extra_pos.as_slice()?,
        anchor_to_reference,
        tx_len,
    );
    Ok((
        nodes.into_pyarray(py),
        d_nidx.into_pyarray(py),
        d_logit.into_pyarray(py),
        a_nidx.into_pyarray(py),
        a_logit.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_build_jxn_nodes_and_idx<'py>(
    py: Python<'py>,
    ed_d: PyReadonlyArray1<i32>,
    ed_a: PyReadonlyArray1<i32>,
    ref_d: PyReadonlyArray1<i32>,
    ref_a: PyReadonlyArray1<i32>,
    anchor_to_reference: bool,
    tx_len: i32,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let (nodes, di, ai) = build_jxn_nodes_and_idx_impl(
        ed_d.as_slice()?,
        ed_a.as_slice()?,
        ref_d.as_slice()?,
        ref_a.as_slice()?,
        anchor_to_reference,
        tx_len,
    );
    Ok((
        nodes.into_pyarray(py),
        di.into_pyarray(py),
        ai.into_pyarray(py),
    ))
}

#[pyfunction]
pub fn splicing_scan_dense_sites<'py>(
    py: Python<'py>,
    row: PyReadonlyArray1<f32>,
    tx_len: i32,
    site_threshold: f64,
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
    let (pos, prob) = scan_dense_sites_impl(
        row.as_slice()?,
        tx_len,
        site_threshold,
        scale_code,
        log2_odds_offset,
        log2_odds_temp,
    );
    Ok((pos.into_pyarray(py), prob.into_pyarray(py)))
}

#[pyfunction]
pub fn splicing_build_dense_ir_prefix<'py>(
    py: Python<'py>,
    ir_row: PyReadonlyArray1<f32>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i32>>)> {
    let (ps, pc) = build_dense_ir_prefix_impl(ir_row.as_slice()?);
    Ok((ps.into_pyarray(py), pc.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_ir_mean(
    intron_start: i32,
    intron_end: i32,
    is_dense: bool,
    ir_len: i32,
    ps: PyReadonlyArray1<f64>,
    pc: PyReadonlyArray1<i32>,
    sp_pos: PyReadonlyArray1<i32>,
) -> PyResult<f64> {
    Ok(ir_mean_impl(
        intron_start,
        intron_end,
        is_dense,
        ir_len,
        ps.as_slice()?,
        pc.as_slice()?,
        sp_pos.as_slice()?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_fill_site_edges_coo<'py>(
    py: Python<'py>,
    donor_pos: PyReadonlyArray1<i32>,
    donor_logit: PyReadonlyArray1<f64>,
    donor_nidx: PyReadonlyArray1<i32>,
    acceptor_pos: PyReadonlyArray1<i32>,
    acceptor_logit: PyReadonlyArray1<f64>,
    acceptor_nidx: PyReadonlyArray1<i32>,
    ref_jxn_d: PyReadonlyArray1<i32>,
    ref_jxn_a: PyReadonlyArray1<i32>,
    ref_anchor_bonus: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    has_ir: bool,
    ir_is_dense: bool,
    ir_len: i32,
    ir_ps: PyReadonlyArray1<f64>,
    ir_pc: PyReadonlyArray1<i32>,
    ir_sp_pos: PyReadonlyArray1<i32>,
    ir_weight: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let (di, ai, sc) = fill_site_edges_coo_impl(
        donor_pos.as_slice()?,
        donor_logit.as_slice()?,
        donor_nidx.as_slice()?,
        acceptor_pos.as_slice()?,
        acceptor_logit.as_slice()?,
        acceptor_nidx.as_slice()?,
        ref_jxn_d.as_slice()?,
        ref_jxn_a.as_slice()?,
        ref_anchor_bonus,
        min_intron_len,
        max_intron_len,
        has_ir,
        ir_is_dense,
        ir_len,
        ir_ps.as_slice()?,
        ir_pc.as_slice()?,
        ir_sp_pos.as_slice()?,
        ir_weight,
    );
    Ok((
        di.into_pyarray(py),
        ai.into_pyarray(py),
        sc.into_pyarray(py),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_combine_site_deltas<'py>(
    py: Python<'py>,
    pos_arr: PyReadonlyArray1<i32>,
    dp_arr: PyReadonlyArray1<i32>,
    ds_arr: PyReadonlyArray1<f32>,
    ev_arr: PyReadonlyArray1<i8>,
    ci_arr: PyReadonlyArray1<i32>,
    rs_arr: PyReadonlyArray1<f32>,
    as_arr: PyReadonlyArray1<f32>,
    has_ref: bool,
    has_alt: bool,
    target_cid: i32,
    tx_len: i32,
    combine_mode: i64,
    base_d_pos: PyReadonlyArray1<i32>,
    base_d_prob: PyReadonlyArray1<f64>,
    base_a_pos: PyReadonlyArray1<i32>,
    base_a_prob: PyReadonlyArray1<f64>,
    ref_d_sorted: PyReadonlyArray1<i32>,
    ref_a_sorted: PyReadonlyArray1<i32>,
    ref_site_prior: f64,
    delta_threshold: f64,
    site_threshold: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let (dp, dpr, ap, apr) = combine_site_deltas_impl(
        pos_arr.as_slice()?,
        dp_arr.as_slice()?,
        ds_arr.as_slice()?,
        ev_arr.as_slice()?,
        ci_arr.as_slice()?,
        rs_arr.as_slice()?,
        as_arr.as_slice()?,
        has_ref,
        has_alt,
        target_cid,
        tx_len,
        combine_mode,
        base_d_pos.as_slice()?,
        base_d_prob.as_slice()?,
        base_a_pos.as_slice()?,
        base_a_prob.as_slice()?,
        ref_d_sorted.as_slice()?,
        ref_a_sorted.as_slice()?,
        ref_site_prior,
        delta_threshold,
        site_threshold,
    );
    Ok((
        dp.into_pyarray(py),
        dpr.into_pyarray(py),
        ap.into_pyarray(py),
        apr.into_pyarray(py),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_fill_junction_edges<'py>(
    py: Python<'py>,
    intron_starts: PyReadonlyArray1<i32>,
    intron_ends: PyReadonlyArray1<i32>,
    scores_row: PyReadonlyArray1<f32>,
    tx_len: i32,
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    ref_jxn_d: PyReadonlyArray1<i32>,
    ref_jxn_a: PyReadonlyArray1<i32>,
    ref_anchor_bonus: f64,
    has_ir: bool,
    ir_is_dense: bool,
    ir_len: i32,
    ir_ps: PyReadonlyArray1<f64>,
    ir_pc: PyReadonlyArray1<i32>,
    ir_sp_pos: PyReadonlyArray1<i32>,
    ir_weight: f64,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let (d, a, sc) = fill_junction_edges_impl(
        intron_starts.as_slice()?,
        intron_ends.as_slice()?,
        scores_row.as_slice()?,
        tx_len,
        scale_code,
        log2_odds_offset,
        log2_odds_temp,
        min_intron_len,
        max_intron_len,
        ref_jxn_d.as_slice()?,
        ref_jxn_a.as_slice()?,
        ref_anchor_bonus,
        has_ir,
        ir_is_dense,
        ir_len,
        ir_ps.as_slice()?,
        ir_pc.as_slice()?,
        ir_sp_pos.as_slice()?,
        ir_weight,
    );
    Ok((d.into_pyarray(py), a.into_pyarray(py), sc.into_pyarray(py)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_decode_dense_sites_fused<'py>(
    py: Python<'py>,
    ex_s_in: PyReadonlyArray1<i32>,
    ex_e_in: PyReadonlyArray1<i32>,
    tx_len: i32,
    d_row: PyReadonlyArray1<f32>,
    has_donor: bool,
    a_row: PyReadonlyArray1<f32>,
    has_acceptor: bool,
    ir_row: PyReadonlyArray1<f32>,
    has_ir_dense: bool,
    scale_code: i64,
    site_threshold: f64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
    anchor_to_reference: bool,
    ref_anchor_bonus: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    pass_score: f64,
    ir_weight: f64,
    top_k: isize,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let (ref_d, ref_a, ref_jxn_d, ref_jxn_a) =
        extract_ref_sites_impl(ex_s_in.as_slice()?, ex_e_in.as_slice()?, tx_len);

    let ir_slice = ir_row.as_slice()?;
    let (ir_ps, ir_pc, has_ir, ir_len) = if has_ir_dense && ir_weight != 0.0 && !ir_slice.is_empty()
    {
        let (ps, pc) = build_dense_ir_prefix_impl(ir_slice);
        (ps, pc, true, ir_slice.len() as i32)
    } else {
        (Vec::new(), Vec::new(), false, 0)
    };

    let (d_pos, d_prob) = if has_donor {
        let d_slice = d_row.as_slice()?;
        let (hit_pos, hit_prob) = scan_dense_sites_impl(
            d_slice,
            tx_len,
            site_threshold,
            scale_code,
            log2_odds_offset,
            log2_odds_temp,
        );
        if anchor_to_reference && !ref_d.is_empty() {
            merge_dense_ref_sites_impl(
                &hit_pos,
                &hit_prob,
                d_slice,
                &ref_d,
                scale_code,
                log2_odds_offset,
                log2_odds_temp,
            )
        } else {
            let dp64: Vec<f64> = hit_prob.iter().map(|&x| x as f64).collect();
            (hit_pos, dp64)
        }
    } else {
        (Vec::new(), Vec::new())
    };

    let (a_pos, a_prob) = if has_acceptor {
        let a_slice = a_row.as_slice()?;
        let (hit_pos, hit_prob) = scan_dense_sites_impl(
            a_slice,
            tx_len,
            site_threshold,
            scale_code,
            log2_odds_offset,
            log2_odds_temp,
        );
        if anchor_to_reference && !ref_a.is_empty() {
            merge_dense_ref_sites_impl(
                &hit_pos,
                &hit_prob,
                a_slice,
                &ref_a,
                scale_code,
                log2_odds_offset,
                log2_odds_temp,
            )
        } else {
            let ap64: Vec<f64> = hit_prob.iter().map(|&x| x as f64).collect();
            (hit_pos, ap64)
        }
    } else {
        (Vec::new(), Vec::new())
    };

    let (nodes, d_nidx, d_logit, a_nidx, a_logit) = build_nodes_and_logits_impl(
        &d_pos,
        &d_prob,
        &a_pos,
        &a_prob,
        &ref_d,
        &ref_a,
        &[],
        anchor_to_reference,
        tx_len,
    );
    let m = nodes.len();
    let (in_offsets, in_src, in_score) = if !d_pos.is_empty() && !a_pos.is_empty() {
        let (jxn_d_in, jxn_a_in): (&[i32], &[i32]) = if ref_anchor_bonus != 0.0 {
            (&ref_jxn_d, &ref_jxn_a)
        } else {
            (&[], &[])
        };
        let (coo_di, coo_ai, coo_sc) = fill_site_edges_coo_impl(
            &d_pos,
            &d_logit,
            &d_nidx,
            &a_pos,
            &a_logit,
            &a_nidx,
            jxn_d_in,
            jxn_a_in,
            ref_anchor_bonus,
            min_intron_len,
            max_intron_len,
            has_ir,
            true,
            ir_len,
            &ir_ps,
            &ir_pc,
            &[],
            ir_weight,
        );
        edges_to_csr_impl(m, &coo_di, &coo_ai, &coo_sc)
    } else {
        (vec![0i32; m + 1], Vec::new(), Vec::new())
    };

    let (dp, back_node, back_rank) =
        viterbi_topk_dp_csr_impl(m, &in_offsets, &in_src, &in_score, pass_score, top_k);
    let (valid, ex_s_flat, ex_e_flat, ex_offsets) =
        backtrack_to_exons_impl(&nodes, &dp, &back_node, &back_rank, tx_len, top_k);
    let final_scores = if m > 0 {
        dp.row(m - 1).to_owned()
    } else {
        Array1::zeros(0)
    };
    Ok((
        final_scores.into_pyarray(py),
        valid.into_pyarray(py),
        ex_s_flat.into_pyarray(py),
        ex_e_flat.into_pyarray(py),
        ex_offsets.into_pyarray(py),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn splicing_decode_junctions_fused<'py>(
    py: Python<'py>,
    ex_s_in: PyReadonlyArray1<i32>,
    ex_e_in: PyReadonlyArray1<i32>,
    tx_len: i32,
    jxn_starts: PyReadonlyArray1<i32>,
    jxn_ends: PyReadonlyArray1<i32>,
    jxn_scores: PyReadonlyArray1<f32>,
    ir_row: PyReadonlyArray1<f32>,
    has_ir_dense: bool,
    scale_code: i64,
    log2_odds_offset: f64,
    log2_odds_temp: f64,
    anchor_to_reference: bool,
    ref_anchor_bonus: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    pass_score: f64,
    ir_weight: f64,
    top_k: isize,
) -> PyResult<(
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let (ref_d, ref_a, ref_jxn_d, ref_jxn_a) =
        extract_ref_sites_impl(ex_s_in.as_slice()?, ex_e_in.as_slice()?, tx_len);

    let ir_slice = ir_row.as_slice()?;
    let (ir_ps, ir_pc, has_ir, ir_len) = if has_ir_dense && ir_weight != 0.0 && !ir_slice.is_empty()
    {
        let (ps, pc) = build_dense_ir_prefix_impl(ir_slice);
        (ps, pc, true, ir_slice.len() as i32)
    } else {
        (Vec::new(), Vec::new(), false, 0)
    };

    let (jxn_d_in, jxn_a_in): (&[i32], &[i32]) = if ref_anchor_bonus != 0.0 {
        (&ref_jxn_d, &ref_jxn_a)
    } else {
        (&[], &[])
    };
    let (ed_d, ed_a, ed_sc) = fill_junction_edges_impl(
        jxn_starts.as_slice()?,
        jxn_ends.as_slice()?,
        jxn_scores.as_slice()?,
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
        true,
        ir_len,
        &ir_ps,
        &ir_pc,
        &[],
        ir_weight,
    );
    let (nodes, di_arr, ai_arr) =
        build_jxn_nodes_and_idx_impl(&ed_d, &ed_a, &ref_d, &ref_a, anchor_to_reference, tx_len);
    let m = nodes.len();
    let (in_offsets, in_src, in_score) = if !ed_d.is_empty() {
        edges_to_csr_impl(m, &di_arr, &ai_arr, &ed_sc)
    } else {
        (vec![0i32; m + 1], Vec::new(), Vec::new())
    };

    let (dp, back_node, back_rank) =
        viterbi_topk_dp_csr_impl(m, &in_offsets, &in_src, &in_score, pass_score, top_k);
    let (valid, ex_s_flat, ex_e_flat, ex_offsets) =
        backtrack_to_exons_impl(&nodes, &dp, &back_node, &back_rank, tx_len, top_k);
    let final_scores = if m > 0 {
        dp.row(m - 1).to_owned()
    } else {
        Array1::zeros(0)
    };
    Ok((
        final_scores.into_pyarray(py),
        valid.into_pyarray(py),
        ex_s_flat.into_pyarray(py),
        ex_e_flat.into_pyarray(py),
        ex_offsets.into_pyarray(py),
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn splicing_decode_site_deltas_fused<'py>(
    py: Python<'py>,
    ex_s_in: PyReadonlyArray1<i32>,
    ex_e_in: PyReadonlyArray1<i32>,
    tx_len: i32,
    pos_arr: PyReadonlyArray1<i32>,
    dp_arr: PyReadonlyArray1<i32>,
    ds_arr: PyReadonlyArray1<f32>,
    ev_arr: PyReadonlyArray1<i8>,
    ci_arr: PyReadonlyArray1<i32>,
    rs_arr: PyReadonlyArray1<f32>,
    as_arr: PyReadonlyArray1<f32>,
    has_rs: bool,
    has_as: bool,
    target_cid: i32,
    combine_mode: i64,
    ref_site_prior: f64,
    delta_threshold: f64,
    site_threshold: f64,
    anchor_to_reference: bool,
    ref_anchor_bonus: f64,
    min_intron_len: i32,
    max_intron_len: i32,
    pass_score: f64,
    top_k: isize,
) -> PyResult<(
    bool,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
)> {
    let ev_slice = ev_arr.as_slice()?;
    for &ev in ev_slice {
        if ev == EV_JXN_GAIN || ev == EV_JXN_LOSS || ev == EV_EXON_PSI {
            return Ok((
                false,
                Vec::<f32>::new().into_pyarray(py),
                Vec::<bool>::new().into_pyarray(py),
                Vec::<i32>::new().into_pyarray(py),
                Vec::<i32>::new().into_pyarray(py),
                Vec::<i32>::new().into_pyarray(py),
            ));
        }
    }

    let (ref_d, ref_a, ref_jxn_d, ref_jxn_a) =
        extract_ref_sites_impl(ex_s_in.as_slice()?, ex_e_in.as_slice()?, tx_len);

    let mut d_pos = ref_d.clone();
    let mut d_prob = vec![ref_site_prior; ref_d.len()];
    let mut a_pos = ref_a.clone();
    let mut a_prob = vec![ref_site_prior; ref_a.len()];

    if !ev_slice.is_empty() {
        let (up_d_pos, up_d_prob, up_a_pos, up_a_prob) = combine_site_deltas_impl(
            pos_arr.as_slice()?,
            dp_arr.as_slice()?,
            ds_arr.as_slice()?,
            ev_slice,
            ci_arr.as_slice()?,
            rs_arr.as_slice()?,
            as_arr.as_slice()?,
            has_rs,
            has_as,
            target_cid,
            tx_len,
            combine_mode,
            &d_pos,
            &d_prob,
            &a_pos,
            &a_prob,
            &ref_d,
            &ref_a,
            ref_site_prior,
            delta_threshold,
            site_threshold,
        );
        if !up_d_pos.is_empty() {
            let (np, npr) = merge_sorted_site_probs_impl(&d_pos, &d_prob, &up_d_pos, &up_d_prob);
            d_pos = np;
            d_prob = npr;
        }
        if !up_a_pos.is_empty() {
            let (np, npr) = merge_sorted_site_probs_impl(&a_pos, &a_prob, &up_a_pos, &up_a_prob);
            a_pos = np;
            a_prob = npr;
        }
    }

    let (nodes, d_nidx, d_logit, a_nidx, a_logit) = build_nodes_and_logits_impl(
        &d_pos,
        &d_prob,
        &a_pos,
        &a_prob,
        &ref_d,
        &ref_a,
        &[],
        anchor_to_reference,
        tx_len,
    );
    let m = nodes.len();
    let (in_offsets, in_src, in_score) = if !d_pos.is_empty() && !a_pos.is_empty() {
        let (jxn_d_in, jxn_a_in): (&[i32], &[i32]) = if ref_anchor_bonus != 0.0 {
            (&ref_jxn_d, &ref_jxn_a)
        } else {
            (&[], &[])
        };
        let (coo_di, coo_ai, coo_sc) = fill_site_edges_coo_impl(
            &d_pos,
            &d_logit,
            &d_nidx,
            &a_pos,
            &a_logit,
            &a_nidx,
            jxn_d_in,
            jxn_a_in,
            ref_anchor_bonus,
            min_intron_len,
            max_intron_len,
            false,
            true,
            0,
            &[],
            &[],
            &[],
            0.0,
        );
        edges_to_csr_impl(m, &coo_di, &coo_ai, &coo_sc)
    } else {
        (vec![0i32; m + 1], Vec::new(), Vec::new())
    };

    let (dp, back_node, back_rank) =
        viterbi_topk_dp_csr_impl(m, &in_offsets, &in_src, &in_score, pass_score, top_k);
    let (valid, ex_s_flat, ex_e_flat, ex_offsets) =
        backtrack_to_exons_impl(&nodes, &dp, &back_node, &back_rank, tx_len, top_k);
    let final_scores = if m > 0 {
        dp.row(m - 1).to_owned()
    } else {
        Array1::zeros(0)
    };
    Ok((
        true,
        final_scores.into_pyarray(py),
        valid.into_pyarray(py),
        ex_s_flat.into_pyarray(py),
        ex_e_flat.into_pyarray(py),
        ex_offsets.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(splicing_edges_to_csr, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_viterbi_topk_dp_csr, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_viterbi_topk_dp, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_backtrack_to_exons, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_extract_ref_sites, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_merge_sorted_site_probs, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_merge_dense_ref_sites, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_build_nodes_and_logits, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_build_jxn_nodes_and_idx, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_scan_dense_sites, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_build_dense_ir_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_ir_mean, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_fill_site_edges_coo, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_combine_site_deltas, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_fill_junction_edges, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_decode_dense_sites_fused, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_decode_junctions_fused, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_decode_site_deltas_fused, m)?)?;
    Ok(())
}
