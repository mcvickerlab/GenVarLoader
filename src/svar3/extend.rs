//! Fetch bound (`fetch_end`) of regions over an SVAR3 store.
//!
//! Two entry points share one length walk ([`walk_hap`]):
//!
//! - [`svar3_fetch_ends`] (write time) reproduces SVAR1's `_write_from_svar`
//!   region extension (genoray `_svar/_kernels.py::_find_starts_ends_with_length`
//!   and `_length_walk_n_keep`, then gvl's per-region max over the kept
//!   variants), so a `.svar3`-backed dataset stores the same `regions.npy` as a
//!   `.svar` one.
//! - [`svar3_fetch_ends_rows`] (read time, no stored bound) computes a bound
//!   per query row over just that row's haplotypes, with no contig-wide work.
//!
//! Write-time rule, per region `[qs, qe)`:
//! 1. `p0` = POS of the first store site (in position order) whose reference
//!    span `[pos, pos + 1 + del_len)` overlaps the region (SVAR1's
//!    `var_ranges` start). No such site: the region is left as is.
//! 2. For every selected hap, walk its calls with `pos >= p0` in reader order,
//!    exactly as `_length_walk_n_keep` does, keeping calls until the
//!    haplotype reaches `qe - qs` bases past `qe`. Calls are fetched in
//!    `Overlap::Pos` windows: `[p0, qe)` first (always kept), then
//!    `[cursor, last_v_end + qe - qs - written)` until the walk stops or a
//!    window adds nothing (no call at or past that bound can be kept).
//! 3. The region's end is `max(qe, v_end)` of the kept call with the greatest
//!    `(pos, v_end)` over all selected haps, `v_end = pos + 1 - min(ilen, 0)`
//!    (SVAR1's `POS - min(ILEN, 0)`, POS 1-based). SVAR1 takes the greatest
//!    variant INDEX; SVAR3 has no global index, and `(pos, v_end)` is the
//!    same order except between distinct variants sharing a POS.
//!
//! Step 3 takes the `v_end` of the greatest-POS call, not the greatest
//! `v_end`, so the result is not a max over haps: a SNP one hap keeps past
//! another hap's long deletion lowers the region's end below that deletion's
//! end. Step 1 matters for the same reason (a hap's calls in `[p0, qs)` that
//! do not overlap the region still compete in step 3), so the write path
//! needs the contig's site table.
//!
//! The read path does not need SVAR1's number, only a bound past every call
//! the reconstruct walk (`svar3::reconstruct::walk_keep_len`) keeps for each
//! of the row's haps. That walk only ever sees calls overlapping the read
//! window, so [`svar3_fetch_ends_rows`] walks the same calls: its first window
//! is `[qs, qe)` under `Overlap::Variant` (no `p0`, no site table), and its
//! result `max(qe, v_end)` of the greatest kept `(pos, v_end)` is past every
//! kept call's POS. It can differ from the write-time value in either
//! direction; output is identical either way.

use genoray_core::svar3::reader::{ContigReader3, HapOut, Overlap, ReadError};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use super::store::Svar3Store;

/// Site positions and exclusive reference-span ends of a contig, sorted by
/// position (site ids are position-ordered).
struct Sites {
    pos: Vec<u32>,
    end: Vec<u64>,
    max_span: u64,
}

impl Sites {
    fn load(reader: &ContigReader3) -> Result<Self, ReadError> {
        let n = reader.n_site_ids()?;
        let t = reader.site_table(0..n)?;
        let end: Vec<u64> = t
            .pos
            .iter()
            .zip(&t.del_len)
            .map(|(&p, &d)| p as u64 + 1 + d as u64)
            .collect();
        let max_span = t
            .pos
            .iter()
            .zip(&end)
            .map(|(&p, &e)| e - p as u64)
            .max()
            .unwrap_or(0);
        Ok(Sites {
            pos: t.pos,
            end,
            max_span,
        })
    }

    /// POS of the first site overlapping `[qs, qe)`, as SVAR1's `var_ranges`.
    fn first_overlap(&self, qs: u32, qe: u32) -> Option<u32> {
        let qs64 = qs as u64;
        let lo = self
            .pos
            .partition_point(|&p| p as u64 + self.max_span <= qs64);
        (lo..self.pos.len())
            .take_while(|&i| self.pos[i] < qe)
            .find(|&i| self.end[i] > qs64)
            .map(|i| self.pos[i])
    }
}

/// `(pos, v_end)` of the last call kept by SVAR1's length walk for `hap`, or
/// `None` if it keeps nothing. The walk keeps calls in reader order, so the
/// greatest kept `(pos, v_end)` is found by a running max.
///
/// The first window is `[first_lo, qe)` under `first_overlap`: `(p0,
/// Overlap::Pos)` at write time, `(max(qs, 0), Overlap::Variant)` at read time
/// (see the module doc). Later windows are `Overlap::Pos`.
fn walk_hap<'a>(
    reader: &'a ContigReader3,
    hap: u32,
    qs: i64,
    qe: u32,
    (first_lo, first_overlap): (u32, Overlap),
    out: &mut HapOut<'a>,
) -> Result<Option<(u32, u64)>, ReadError> {
    // `qs` is NOT clipped at 0 (a jittered start can be negative): SVAR1's
    // walk uses the raw start, only its overlap search clips.
    let (qs_i, qe_i) = (qs, qe as i64);
    let q_len = qe_i - qs_i;
    let mut last_v_end = qs_i;
    let mut written: i64 = 0;
    let mut best: Option<(u32, u64)> = None;
    let mut keep = |pos: u32, ilen: i32| {
        let v_end = pos as u64 + 1 + (-(ilen.min(0) as i64)) as u64;
        if best.is_none_or(|b| (pos, v_end) > b) {
            best = Some((pos, v_end));
        }
    };

    let (mut lo, mut hi, mut overlap) = (first_lo, qe, first_overlap);
    loop {
        reader.query_hap_overlap(hap, lo, hi, false, overlap, out)?;
        for c in &out.calls {
            let v_start = c.pos as i64;
            let ilen = c.ilen as i64;
            let add1 = (v_start >= qs_i) as i64;
            if v_start >= qs_i {
                let past = v_start >= qe_i;
                written += v_start - last_v_end;
                if past && written >= q_len {
                    return Ok(best); // exclude this call
                }
                written += ilen.max(0) + add1;
                keep(c.pos, c.ilen);
                if past && written >= q_len {
                    return Ok(best); // include this call
                }
            } else {
                keep(c.pos, c.ilen);
            }
            last_v_end = last_v_end.max(v_start - ilen.min(0) + add1);
        }
        // A call at `v_start >= last_v_end + q_len - written` (and >= qe) is
        // excluded, so the next window ends there.
        let bound = (last_v_end + q_len - written).clamp(0, u32::MAX as i64) as u32;
        if bound <= hi {
            return Ok(best);
        }
        (lo, hi, overlap) = (hi, bound, Overlap::Pos);
    }
}

/// `max(qe, v_end)` of the greatest `(pos, v_end)` call kept over `haps`.
fn end_over_haps(
    reader: &ContigReader3,
    qs: i32,
    qe: u32,
    first: (u32, Overlap),
    haps: &[u32],
) -> Result<i32, ReadError> {
    let mut scratch = HapOut::default();
    let mut best: Option<(u32, u64)> = None;
    for &h in haps {
        if let Some(b) = walk_hap(reader, h, qs as i64, qe, first, &mut scratch)? {
            best = best.max(Some(b));
        }
    }
    Ok(match best {
        Some((_, v_end)) => (v_end.max(qe as u64)).min(i32::MAX as u64) as i32,
        None => qe as i32,
    })
}

fn check_haps<'a>(reader: &ContigReader3, mut haps: impl Iterator<Item = &'a u32>) -> PyResult<()> {
    match haps.find(|&&h| h >= reader.n_haps()) {
        Some(&h) => Err(PyValueError::new_err(format!(
            "hap {h} out of range for a store with {} haplotypes",
            reader.n_haps()
        ))),
        None => Ok(()),
    }
}

/// Write-time `fetch_end` of each region `[starts[r], ends[r])` on `contig`:
/// the extended `chromEnd` SVAR1's write-time extension computes for the
/// haplotypes `haps` (`store_sample_idx * ploidy + ploid`). Loads the contig's
/// site table once per call. Regions run in parallel when `parallel`, else on
/// a private one-thread pool (fork safety; see `pool::with_parallelism`).
#[pyfunction]
#[pyo3(signature = (store, contig, starts, ends, haps, parallel=true))]
pub fn svar3_fetch_ends<'py>(
    py: Python<'py>,
    store: PyRef<'py, Svar3Store>,
    contig: &str,
    starts: PyReadonlyArray1<i32>,
    ends: PyReadonlyArray1<i32>,
    haps: PyReadonlyArray1<u32>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let starts = starts.as_array();
    let ends = ends.as_array();
    let haps = haps.as_slice()?;
    if starts.len() != ends.len() {
        return Err(PyValueError::new_err(format!(
            "starts ({}) and ends ({}) differ in length",
            starts.len(),
            ends.len()
        )));
    }
    let reader = store.reader(contig)?;
    check_haps(reader, haps.iter())?;
    let regions: Vec<(i32, i32)> = starts.iter().copied().zip(ends.iter().copied()).collect();

    let out = py.detach(|| {
        crate::pool::with_parallelism(parallel, || -> Result<Vec<i32>, ReadError> {
            let sites = Sites::load(reader)?;
            regions
                .par_iter()
                .map(|&(qs, qe)| {
                    if qe <= 0 {
                        return Ok(qe);
                    }
                    let qe = qe as u32;
                    let Some(p0) = sites.first_overlap(qs.max(0) as u32, qe) else {
                        return Ok(qe as i32);
                    };
                    end_over_haps(reader, qs, qe, (p0, Overlap::Pos), haps)
                })
                .collect()
        })
    })?;
    out.map(|v| v.into_pyarray(py))
        .map_err(|e| PyIOError::new_err(format!("svar3_fetch_ends {contig}: {e}")))
}

/// Read-time `fetch_end` of each query row `[starts[q], ends[q])` on `contig`
/// over that row's own haplotypes `haps[q, :]` (`(n, P)`): a store query bound
/// past every call the reconstruct walk keeps for those haps (see the module
/// doc). Reads only the tiles each `(row, hap)` walk touches; no site table.
/// Rows run in parallel when `parallel`, else on a private one-thread pool.
#[pyfunction]
#[pyo3(signature = (store, contig, starts, ends, haps, parallel=true))]
pub fn svar3_fetch_ends_rows<'py>(
    py: Python<'py>,
    store: PyRef<'py, Svar3Store>,
    contig: &str,
    starts: PyReadonlyArray1<i32>,
    ends: PyReadonlyArray1<i32>,
    haps: PyReadonlyArray2<u32>,
    parallel: bool,
) -> PyResult<Bound<'py, PyArray1<i32>>> {
    let starts = starts.as_array();
    let ends = ends.as_array();
    let haps = haps.as_array();
    let n = starts.len();
    if ends.len() != n || haps.nrows() != n {
        return Err(PyValueError::new_err(format!(
            "starts ({n}), ends ({}) and haps rows ({}) differ in length",
            ends.len(),
            haps.nrows()
        )));
    }
    let reader = store.reader(contig)?;
    check_haps(reader, haps.iter())?;
    let rows: Vec<(i32, i32, Vec<u32>)> = (0..n)
        .map(|q| (starts[q], ends[q], haps.row(q).to_vec()))
        .collect();

    let out = py.detach(|| {
        crate::pool::with_parallelism(parallel, || -> Result<Vec<i32>, ReadError> {
            rows.par_iter()
                .map(|&(qs, qe, ref row)| {
                    if qe <= 0 {
                        return Ok(qe);
                    }
                    let first = (qs.max(0) as u32, Overlap::Variant);
                    end_over_haps(reader, qs, qe as u32, first, row)
                })
                .collect()
        })
    })?;
    out.map(|v| v.into_pyarray(py))
        .map_err(|e| PyIOError::new_err(format!("svar3_fetch_ends_rows {contig}: {e}")))
}
