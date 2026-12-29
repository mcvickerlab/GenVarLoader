//! Rust/PyO3 kernels for `genvarloader._splicing._runtime`.
//!
//! Replaces the `@nb.njit` functions previously living in `_runtime.py` so that
//! genvarloader's own Python modules never import `numba`.

#![allow(clippy::type_complexity)]

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Reverse-complement lookup table mirroring `bytes.maketrans(b"ACGTNacgtn", b"TGCANtgcan")`.
const RC_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as u8;
        i += 1;
    }
    t[b'A' as usize] = b'T';
    t[b'C' as usize] = b'G';
    t[b'G' as usize] = b'C';
    t[b'T' as usize] = b'A';
    t[b'N' as usize] = b'N';
    t[b'a' as usize] = b't';
    t[b'c' as usize] = b'g';
    t[b'g' as usize] = b'c';
    t[b't' as usize] = b'a';
    t[b'n' as usize] = b'n';
    t
};

#[inline]
fn as_slice_err<'a, T: numpy::Element>(
    arr: &'a PyReadonlyArray1<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a contiguous 1-D array")))
}

/// Reverse-complement a byte sequence using `ACGTNacgtn -> TGCANtgcan`.
#[pyfunction]
fn splicing_revcomp_bytes<'py>(py: Python<'py>, seq: &[u8]) -> Bound<'py, PyBytes> {
    if seq.is_empty() {
        return PyBytes::new(py, &[]);
    }
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(RC_LUT[b as usize]);
    }
    PyBytes::new(py, &out)
}

/// Return `True` if `arr` is sorted in non-decreasing order.
#[pyfunction]
fn splicing_is_sorted_i32(arr: PyReadonlyArray1<'_, i32>) -> PyResult<bool> {
    let s = as_slice_err(&arr, "arr")?;
    Ok(s.windows(2).all(|w| w[0] <= w[1]))
}

#[inline]
fn compute_hap_len(var_starts: &[i32], var_ilens: &[i32], tx_start: i64, tx_end: i64) -> i64 {
    let mut hap_len = tx_end - tx_start;
    let mut max_del_end = tx_start;
    let n_vars = var_starts.len().min(var_ilens.len());
    for i in 0..n_vars {
        let il = var_ilens[i] as i64;
        if il == 0 {
            continue;
        }
        let s = var_starts[i] as i64;
        if il > 0 {
            if s >= tx_start && s < tx_end {
                hap_len += il;
            }
        } else {
            let mut d_start = s + 1;
            let mut d_end = s + 1 - il;
            if d_end <= tx_start || d_start >= tx_end {
                continue;
            }
            if d_start < tx_start {
                d_start = tx_start;
            }
            if d_end > tx_end {
                d_end = tx_end;
            }
            let eff_start = d_start.max(max_del_end);
            if d_end > eff_start {
                hap_len -= d_end - eff_start;
                max_del_end = d_end;
            }
        }
    }
    hap_len
}

/// Equivalent of `_coords.py::_lift_sorted_kernel`.
/// Requires `ref_positions` and `var_starts` to be sorted in non-decreasing order.
fn lift_sorted_kernel(
    ref_positions: &[i32],
    var_starts: &[i32],
    var_ilens: &[i32],
    tx_start: i64,
    tx_end: i64,
    reverse: bool,
) -> Vec<i32> {
    let n_q = ref_positions.len();
    if n_q == 0 {
        return Vec::new();
    }

    let hap_len = compute_hap_len(var_starts, var_ilens, tx_start, tx_end);
    let n_vars = var_starts.len().min(var_ilens.len());
    let mut v = 0usize;
    let mut cum_ilen = 0i64;
    let mut max_del_end = tx_start;
    let mut out = Vec::with_capacity(n_q);

    for &p_raw in ref_positions {
        let p = p_raw as i64;
        if p < tx_start || p >= tx_end {
            out.push(-1);
            continue;
        }

        let mut is_deleted = false;
        while v < n_vars {
            let il = var_ilens[v] as i64;
            if il == 0 {
                v += 1;
                continue;
            }
            let s = var_starts[v] as i64;
            if il > 0 {
                if s < tx_start || s >= tx_end {
                    v += 1;
                    continue;
                }
                if s < p {
                    cum_ilen += il;
                    v += 1;
                } else {
                    break;
                }
            } else {
                let mut d_start = s + 1;
                let mut d_end = s + 1 - il;
                if d_end <= tx_start || d_start >= tx_end {
                    v += 1;
                    continue;
                }
                if d_start < tx_start {
                    d_start = tx_start;
                }
                if d_end > tx_end {
                    d_end = tx_end;
                }
                if d_start <= p {
                    if p < d_end {
                        is_deleted = true;
                        break;
                    }
                    let eff_start = d_start.max(max_del_end);
                    if d_end > eff_start {
                        cum_ilen -= d_end - eff_start;
                        max_del_end = d_end;
                    }
                    v += 1;
                } else {
                    break;
                }
            }
        }

        if is_deleted {
            out.push(-1);
            continue;
        }

        let pos = (p - tx_start) + cum_ilen;
        if pos < 0 || pos >= hap_len {
            out.push(-1);
        } else if reverse {
            out.push((hap_len - 1 - pos) as i32);
        } else {
            out.push(pos as i32);
        }
    }

    out
}

/// Map a genomic boundary `g` to its haplotype offset within `[eff_s, eff_e)`.
/// Requires `vs` to be sorted in non-decreasing order.
#[pyfunction]
fn splicing_ref_boundary_to_hap_offset(
    g: i64,
    eff_s: i64,
    eff_e: i64,
    vs: PyReadonlyArray1<'_, i32>,
    vi: PyReadonlyArray1<'_, i32>,
    hap_len: i64,
) -> PyResult<i64> {
    if g <= eff_s {
        return Ok(0);
    }
    if g >= eff_e {
        return Ok(hap_len);
    }

    let vs_s = as_slice_err(&vs, "vs")?;
    let vi_s = as_slice_err(&vi, "vi")?;
    let n_vars = vs_s.len().min(vi_s.len());

    let mut cum_ilen = 0i64;
    let mut max_del_end = eff_s;

    for i in 0..n_vars {
        let il = vi_s[i] as i64;
        if il == 0 {
            continue;
        }
        let s = vs_s[i] as i64;
        if il > 0 {
            if s < eff_s || s >= eff_e {
                continue;
            }
            if s < g {
                cum_ilen += il;
            } else {
                break;
            }
        } else {
            let mut d_start = s + 1;
            let mut d_end = s + 1 - il;
            if d_end <= eff_s || d_start >= eff_e {
                continue;
            }
            if d_start < eff_s {
                d_start = eff_s;
            }
            if d_end > eff_e {
                d_end = eff_e;
            }
            let eff_del_s = d_start.max(max_del_end);
            if d_start <= g && g < d_end {
                let pos = (eff_del_s - eff_s) + cum_ilen;
                return Ok(pos.clamp(0, hap_len));
            }
            if d_end <= g {
                if d_end > eff_del_s {
                    cum_ilen -= d_end - eff_del_s;
                    max_del_end = d_end;
                }
            } else {
                break;
            }
        }
    }

    let pos = (g - eff_s) + cum_ilen;
    Ok(pos.clamp(0, hap_len))
}

/// Lift reference exon `[start, end)` boundaries into 5'->3' haplotype coords.
/// Requires `var_starts` to be sorted in non-decreasing order.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn splicing_lift_exon_boundaries<'py>(
    py: Python<'py>,
    ref_exon_starts: PyReadonlyArray1<'_, i32>,
    ref_exon_ends: PyReadonlyArray1<'_, i32>,
    var_starts: PyReadonlyArray1<'_, i32>,
    var_ilens: PyReadonlyArray1<'_, i32>,
    tx_start: i64,
    tx_end: i64,
    reverse: bool,
) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>)> {
    let rs = as_slice_err(&ref_exon_starts, "ref_exon_starts")?;
    let re = as_slice_err(&ref_exon_ends, "ref_exon_ends")?;
    let vs = as_slice_err(&var_starts, "var_starts")?;
    let vi = as_slice_err(&var_ilens, "var_ilens")?;

    let n_exons = rs.len().min(re.len());
    if n_exons == 0 {
        return Ok((Vec::new().into_pyarray(py), Vec::new().into_pyarray(py)));
    }

    // Stable sort (start, end - 1) ascending by start.
    let mut pairs: Vec<(i32, i32)> = (0..n_exons)
        .map(|i| (rs[i], re[i].wrapping_sub(1)))
        .collect();
    pairs.sort_by_key(|p| p.0);

    let s_sorted: Vec<i32> = pairs.iter().map(|p| p.0).collect();
    let e_sorted: Vec<i32> = pairs.iter().map(|p| p.1).collect();

    let lifted_starts = lift_sorted_kernel(&s_sorted, vs, vi, tx_start, tx_end, reverse);

    let lifted_last = if e_sorted.windows(2).all(|w| w[0] <= w[1]) {
        lift_sorted_kernel(&e_sorted, vs, vi, tx_start, tx_end, reverse)
    } else {
        let mut e_order: Vec<usize> = (0..n_exons).collect();
        e_order.sort_by_key(|&i| e_sorted[i]);
        let e_tmp: Vec<i32> = e_order.iter().map(|&i| e_sorted[i]).collect();
        let l_tmp = lift_sorted_kernel(&e_tmp, vs, vi, tx_start, tx_end, reverse);
        let mut out = vec![0i32; n_exons];
        for (idx, &orig) in e_order.iter().enumerate() {
            out[orig] = l_tmp[idx];
        }
        out
    };

    let mut out_pairs: Vec<(i32, i32)> = Vec::with_capacity(n_exons);
    for i in 0..n_exons {
        let ls = lifted_starts[i];
        let le = lifted_last[i];
        if ls < 0 || le < 0 {
            continue;
        }
        if ls <= le {
            out_pairs.push((ls, le.wrapping_add(1)));
        } else {
            out_pairs.push((le, ls.wrapping_add(1)));
        }
    }

    if out_pairs.len() > 1 {
        out_pairs.sort_by_key(|p| p.0);
    }

    let out_s: Vec<i32> = out_pairs.iter().map(|p| p.0).collect();
    let out_e: Vec<i32> = out_pairs.iter().map(|p| p.1).collect();
    Ok((out_s.into_pyarray(py), out_e.into_pyarray(py)))
}

/// Filter active variants, lift site delta targets, and compact in a single pass.
/// Requires `var_starts` to be sorted in non-decreasing order.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn splicing_lift_compiled_deltas<'py>(
    py: Python<'py>,
    pos_in: PyReadonlyArray1<'_, i32>,
    dp_in: PyReadonlyArray1<'_, i32>,
    ds_in: PyReadonlyArray1<'_, f32>,
    ev_in: PyReadonlyArray1<'_, i8>,
    ci_in: PyReadonlyArray1<'_, i16>,
    rs_in: PyReadonlyArray1<'_, f32>,
    as_in: PyReadonlyArray1<'_, f32>,
    has_rs: bool,
    has_as: bool,
    var_starts: PyReadonlyArray1<'_, i32>,
    var_ilens: PyReadonlyArray1<'_, i32>,
    tx_start: i64,
    tx_end: i64,
    hap_len: i64,
    reverse: bool,
    filter_active: bool,
) -> PyResult<(
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<i16>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
)> {
    let pos_s = as_slice_err(&pos_in, "pos_in")?;
    let dp_s = as_slice_err(&dp_in, "dp_in")?;
    let ds_s = as_slice_err(&ds_in, "ds_in")?;
    let ev_s = as_slice_err(&ev_in, "ev_in")?;
    let ci_s = as_slice_err(&ci_in, "ci_in")?;
    let rs_s = as_slice_err(&rs_in, "rs_in")?;
    let as_s = as_slice_err(&as_in, "as_in")?;
    let vs = as_slice_err(&var_starts, "var_starts")?;
    let vi = as_slice_err(&var_ilens, "var_ilens")?;

    let empty = || {
        (
            Vec::<i32>::new().into_pyarray(py),
            Vec::<f32>::new().into_pyarray(py),
            Vec::<i8>::new().into_pyarray(py),
            Vec::<i16>::new().into_pyarray(py),
            Vec::<f32>::new().into_pyarray(py),
            Vec::<f32>::new().into_pyarray(py),
        )
    };

    let n = pos_s.len();
    let nv = vs.len();
    if n == 0 || (filter_active && nv == 0) {
        return Ok(empty());
    }

    let mut sel_idx: Vec<usize> = Vec::with_capacity(n);
    let mut targets: Vec<i32> = Vec::with_capacity(n);
    for (i, &p) in pos_s.iter().enumerate() {
        if filter_active && vs.binary_search(&p).is_err() {
            continue;
        }
        sel_idx.push(i);
        targets.push(p.wrapping_add(dp_s[i]));
    }

    let m = targets.len();
    if m == 0 {
        return Ok(empty());
    }

    let lifted = if targets.windows(2).all(|w| w[0] <= w[1]) {
        lift_sorted_kernel(&targets, vs, vi, tx_start, tx_end, reverse)
    } else {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by_key(|&i| targets[i]);
        let t_ord: Vec<i32> = order.iter().map(|&i| targets[i]).collect();
        let l_ord = lift_sorted_kernel(&t_ord, vs, vi, tx_start, tx_end, reverse);
        let mut out = vec![0i32; m];
        for (idx, &orig) in order.iter().enumerate() {
            out[orig] = l_ord[idx];
        }
        out
    };

    let k = lifted
        .iter()
        .filter(|&&lp| lp >= 0 && (lp as i64) < hap_len)
        .count();
    if k == 0 {
        return Ok(empty());
    }

    let mut out_pos = Vec::with_capacity(k);
    let mut out_ds = Vec::with_capacity(k);
    let mut out_ev = Vec::with_capacity(k);
    let mut out_ci = Vec::with_capacity(k);
    let mut out_rs = if has_rs {
        Vec::with_capacity(k)
    } else {
        Vec::new()
    };
    let mut out_as = if has_as {
        Vec::with_capacity(k)
    } else {
        Vec::new()
    };

    for (i, &lp) in lifted.iter().enumerate() {
        if lp >= 0 && (lp as i64) < hap_len {
            let src = sel_idx[i];
            out_pos.push(lp);
            out_ds.push(ds_s[src]);
            out_ev.push(ev_s[src]);
            out_ci.push(ci_s[src]);
            if has_rs {
                out_rs.push(rs_s[src]);
            }
            if has_as {
                out_as.push(as_s[src]);
            }
        }
    }

    Ok((
        out_pos.into_pyarray(py),
        out_ds.into_pyarray(py),
        out_ev.into_pyarray(py),
        out_ci.into_pyarray(py),
        out_rs.into_pyarray(py),
        out_as.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(splicing_revcomp_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_is_sorted_i32, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_ref_boundary_to_hap_offset, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_lift_exon_boundaries, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_lift_compiled_deltas, m)?)?;
    Ok(())
}
