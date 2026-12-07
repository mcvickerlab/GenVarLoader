//! Fetch bound (`fetch_end`) of regions over an SVAR3 store.
//!
//! Reproduces SVAR1's `_write_from_svar` region extension (genoray
//! `_svar/_kernels.py::_find_starts_ends_with_length` +
//! `_length_walk_n_keep`, then gvl's per-region max over the kept variants),
//! so a `.svar3`-backed dataset stores the same `regions.npy` as a `.svar` one.
//! At read time the same bound ends each cell's store query (see
//! `svar3::reconstruct`); with no stored bound it is computed per batch over
//! just the batch's haplotypes. The walk is per haplotype, so a bound over a
//! subset of haplotypes still covers each of them.
//!
//! Per region `[qs, qe)`:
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

use genoray_core::svar3::reader::{ContigReader3, HapOut, Overlap, ReadError};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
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
fn walk_hap<'a>(
    reader: &'a ContigReader3,
    hap: u32,
    qs: i64,
    qe: u32,
    p0: u32,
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

    let (mut lo, mut hi) = (p0, qe);
    loop {
        reader.query_hap_overlap(hap, lo, hi, false, Overlap::Pos, out)?;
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
        (lo, hi) = (hi, bound);
    }
}

/// `fetch_end` of each region `[starts[r], ends[r])` on `contig`: the
/// extended `chromEnd` SVAR1's write-time extension computes for the
/// haplotypes `haps` (`store_sample_idx * ploidy + ploid`). Regions run in
/// parallel when `parallel`, else on a private one-thread pool (fork safety;
/// see `pool::with_parallelism`).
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
    if let Some(&h) = haps.iter().find(|&&h| h >= reader.n_haps()) {
        return Err(PyValueError::new_err(format!(
            "hap {h} out of range for a store with {} haplotypes",
            reader.n_haps()
        )));
    }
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
                    let mut scratch = HapOut::default();
                    let mut best: Option<(u32, u64)> = None;
                    for &h in haps {
                        if let Some(b) = walk_hap(reader, h, qs as i64, qe, p0, &mut scratch)? {
                            best = best.max(Some(b));
                        }
                    }
                    Ok(match best {
                        Some((_, v_end)) => (v_end.max(qe as u64)).min(i32::MAX as u64) as i32,
                        None => qe as i32,
                    })
                })
                .collect()
        })
    })?;
    out.map(|v| v.into_pyarray(py))
        .map_err(|e| PyIOError::new_err(format!("svar3_fetch_ends {contig}: {e}")))
}
