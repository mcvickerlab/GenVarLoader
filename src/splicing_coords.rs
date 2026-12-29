//! Rust-native coordinate lifting kernels for alternative splicing.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[inline]
fn compute_hap_len_impl(var_starts: &[i32], var_ilens: &[i32], tx_start: i64, tx_end: i64) -> i64 {
    let mut hap_len = tx_end - tx_start;
    let mut max_del_end = tx_start;
    for (&s_i32, &il_i32) in var_starts.iter().zip(var_ilens.iter()) {
        let il = il_i32 as i64;
        if il == 0 {
            continue;
        }
        let s = s_i32 as i64;
        if il > 0 {
            if tx_start <= s && s < tx_end {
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

#[inline]
fn lift_sorted_kernel_impl(
    ref_positions: &[i32],
    var_starts: &[i32],
    var_ilens: &[i32],
    tx_start: i64,
    tx_end: i64,
    reverse: bool,
) -> Vec<i32> {
    let n_q = ref_positions.len();
    let mut out = vec![0i32; n_q];
    if n_q == 0 {
        return out;
    }

    let hap_len = compute_hap_len_impl(var_starts, var_ilens, tx_start, tx_end);
    let n_vars = var_starts.len();
    let mut v = 0usize;
    let mut cum_ilen: i64 = 0;
    let mut max_del_end = tx_start;

    for (q, &p_i32) in ref_positions.iter().enumerate() {
        let p = p_i32 as i64;
        if p < tx_start || p >= tx_end {
            out[q] = -1;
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
            out[q] = -1;
            continue;
        }

        let pos = (p - tx_start) + cum_ilen;
        if pos < 0 || pos >= hap_len {
            out[q] = -1;
        } else if reverse {
            out[q] = (hap_len - 1 - pos) as i32;
        } else {
            out[q] = pos as i32;
        }
    }

    out
}

/// Compute haplotype length over `[tx_start, tx_end)` given sorted VCF-normalized variants.
#[pyfunction]
fn splicing_compute_hap_len(
    var_starts: PyReadonlyArray1<'_, i32>,
    var_ilens: PyReadonlyArray1<'_, i32>,
    tx_start: i64,
    tx_end: i64,
) -> PyResult<i64> {
    let vs = var_starts.as_slice()?;
    let vi = var_ilens.as_slice()?;
    if vs.len() != vi.len() {
        return Err(PyValueError::new_err(format!(
            "var_starts and var_ilens must have matching lengths, got {} and {}.",
            vs.len(),
            vi.len()
        )));
    }
    Ok(compute_hap_len_impl(vs, vi, tx_start, tx_end))
}

/// Lift sorted 0-based reference coordinates into haplotype-local coordinates.
#[pyfunction]
fn splicing_lift_sorted_kernel<'py>(
    py: Python<'py>,
    ref_positions: PyReadonlyArray1<'_, i32>,
    var_starts: PyReadonlyArray1<'_, i32>,
    var_ilens: PyReadonlyArray1<'_, i32>,
    tx_start: i64,
    tx_end: i64,
    reverse: bool,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let pos = ref_positions.as_slice()?;
    if pos.is_empty() {
        return Ok(Vec::<i32>::new().into_pyarray(py));
    }
    let vs = var_starts.as_slice()?;
    let vi = var_ilens.as_slice()?;
    if vs.len() != vi.len() {
        return Err(PyValueError::new_err(format!(
            "var_starts and var_ilens must have matching lengths, got {} and {}.",
            vs.len(),
            vi.len()
        )));
    }
    Ok(lift_sorted_kernel_impl(pos, vs, vi, tx_start, tx_end, reverse).into_pyarray(py))
}

/// Return `True` if a 1-D `int32` array is non-decreasing.
#[pyfunction]
fn splicing_is_sorted_int32(arr: PyReadonlyArray1<'_, i32>) -> PyResult<bool> {
    let s = arr.as_slice()?;
    Ok(s.windows(2).all(|w| w[0] <= w[1]))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(splicing_compute_hap_len, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_lift_sorted_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(splicing_is_sorted_int32, m)?)?;
    Ok(())
}
