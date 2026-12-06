//! Read-time haplotype reconstruction from an SVAR3 store (unspliced).
//!
//! An SVAR3-backed dataset stores no per-region genotypes: each read queries
//! the store for every `(query, hap)` cell and feeds the calls to the shared
//! [`crate::reconstruct::reconstruct_haplotype_core`], exactly as the SVAR2
//! read-bound path does. Byte parity with SVAR1 needs the SAME calls SVAR1
//! would have stored for the region, not just the calls overlapping the read
//! window: SVAR1 stores, per hap, the calls its write-time length walk kept
//! (`_find_starts_ends_with_length` + `_length_walk_n_keep`), and the kernel
//! applies stored calls past the read window whenever the output needs more
//! bases than the window holds (a fixed `output_length` over a shortened hap).
//!
//! So each cell queries `[window_start, window_ext_end)` (the dataset's stored
//! `regions.npy` row: input start - max_jitter, and the write-time extended
//! end) with [`Overlap::Variant`], then truncates the calls where SVAR1's walk
//! over `[window_start, window_end)` (input end + max_jitter) stops, as
//! [`walk_keep_len`]. Calls the walk would see before the region that do not
//! overlap it are left out of the query; the kernel skips those anyway.

use std::borrow::Cow;

use genoray_core::svar3::reader::{ContigReader3, Overlap, ReadError};
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut1};
use rayon::prelude::*;

use crate::reconstruct::reconstruct_haplotype_core;

/// Number of leading calls SVAR1's write-time length walk keeps for one hap.
///
/// `pos`/`ilen` are the hap's calls in reader order (sorted by POS, SNP before
/// indel at a shared POS), covering at least every call with `pos >= p0` that
/// overlaps or follows `[qs, qe)`. Mirrors `walk_hap` in `extend.rs` (and
/// genoray's `_length_walk_n_keep`): calls are kept until the haplotype holds
/// `qe - qs` bases and the next call starts at or past `qe`. `qs` may be
/// negative (a jittered start): the walk uses the raw start.
pub fn walk_keep_len(pos: &[i32], ilen: &[i32], qs: i64, qe: i64) -> usize {
    let q_len = qe - qs;
    let mut last_v_end = qs;
    let mut written: i64 = 0;
    for (i, (&p, &l)) in pos.iter().zip(ilen).enumerate() {
        let v_start = p as i64;
        let l = l as i64;
        let add1 = (v_start >= qs) as i64;
        if v_start >= qs {
            let past = v_start >= qe;
            written += v_start - last_v_end;
            if past && written >= q_len {
                return i; // exclude this call
            }
            written += l.max(0) + add1;
            if past && written >= q_len {
                return i + 1; // include this call
            }
        }
        last_v_end = last_v_end.max(v_start - l.min(0) + add1);
    }
    pos.len()
}

/// `[start, end)` as the store's `u32` query bounds, clipping negatives to 0.
fn clip_region(start: i32, end: i32) -> (u32, u32) {
    let s = start.max(0) as u32;
    let e = end.max(0) as u32;
    (s, e.max(s))
}

/// Per-`(query, hap)` haplotype length deltas over `regions[q] = [start, end)`,
/// as SVAR1's `get_diffs_sparse` computes them (genoray `region_ilen`).
///
/// `haps` is `(n, P)` store hap indices. A negative start is clipped to 0,
/// which is equivalent for the delta (no call starts before 0).
pub fn hap_diffs(
    reader: &ContigReader3,
    regions: ArrayView2<i32>,
    haps: ArrayView2<u32>,
) -> Result<Array2<i32>, ReadError> {
    let (n, ploidy) = haps.dim();
    let qregions: Vec<(u32, u32)> = (0..n)
        .map(|q| clip_region(regions[[q, 0]], regions[[q, 1]]))
        .collect();
    let cells: Vec<(u32, u32)> = (0..n * ploidy)
        .map(|k| ((k / ploidy) as u32, haps[[k / ploidy, k % ploidy]]))
        .collect();
    let d = reader.region_ilen_batch(&cells, &qregions)?;
    Ok(Array2::from_shape_vec((n, ploidy), d)
        .expect("region_ilen_batch returns one value per cell"))
}

/// Why [`reconstruct_haplotypes`] failed.
#[derive(Debug)]
pub enum ReconError {
    /// The store read failed.
    Read(String),
    /// `keep`/`keep_offsets` do not match the cells' kept calls.
    Keep(String),
}

/// Per-cell calls handed to the kernel: CSR offsets plus the walk-kept count.
struct CellCalls {
    pos: Vec<i32>,
    ilen: Vec<i32>,
    allele_offsets: Vec<i64>,
    alleles: Vec<u8>,
    /// `(first call, n kept)` per cell `k = q * P + p`.
    spans: Vec<(usize, usize)>,
}

fn query_cells(
    reader: Option<&ContigReader3>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
) -> Result<CellCalls, ReadError> {
    let (n, ploidy) = haps.dim();
    let n_work = n * ploidy;
    let Some(reader) = reader else {
        return Ok(CellCalls {
            pos: vec![],
            ilen: vec![],
            allele_offsets: vec![0],
            alleles: vec![],
            spans: vec![(0, 0); n_work],
        });
    };
    let qregions: Vec<(u32, u32)> = (0..n)
        .map(|q| clip_region(windows[[q, 0]], windows[[q, 2]]))
        .collect();
    let cells: Vec<(u32, u32)> = (0..n_work)
        .map(|k| ((k / ploidy) as u32, haps[[k / ploidy, k % ploidy]]))
        .collect();
    let out = reader.query_batch_overlap(&cells, &qregions, false, &[], Overlap::Variant)?;
    let c = out.calls;
    let spans = (0..n_work)
        .map(|k| {
            let q = k / ploidy;
            let (lo, hi) = (c.offsets[k] as usize, c.offsets[k + 1] as usize);
            let kept = walk_keep_len(
                &c.pos[lo..hi],
                &c.ilen[lo..hi],
                windows[[q, 0]] as i64,
                windows[[q, 1]] as i64,
            );
            (lo, kept)
        })
        .collect();
    Ok(CellCalls {
        pos: c.pos,
        ilen: c.ilen,
        allele_offsets: c.allele_offsets,
        alleles: c.alleles,
        spans,
    })
}

/// Reconstruct every `(query, hap)` haplotype into a flat buffer laid out by
/// `out_offsets` (`n * P + 1`, row `k = q * P + p`).
///
/// - `reader`: the contig's reader, or `None` for a contig the store lacks
///   (every haplotype is then the reference).
/// - `regions`: `(n, 3)` `(contig index into ref_offsets, read start, read end)`;
///   the read start may be negative (leading pad).
/// - `windows`: `(n, 3)` `(stored start, walk end, stored extended end)`; see
///   the module doc.
/// - `haps`, `shifts`: `(n, P)` store hap indices and per-hap shifts.
/// - `keep`/`keep_offsets`: optional per-cell mask over that cell's kept calls
///   (`keep_offsets` is `n * P + 1`).
///
/// Errors on a store read failure or a malformed `keep`.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_haplotypes(
    reader: Option<&ContigReader3>,
    regions: ArrayView2<i32>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    shifts: ArrayView2<i32>,
    out_offsets: ArrayView1<i64>,
    ref_: ArrayView1<u8>,
    ref_offsets: ArrayView1<i64>,
    pad_char: u8,
    parallel: bool,
    keep: Option<ArrayView1<bool>>,
    keep_offsets: Option<ArrayView1<i64>>,
) -> Result<Vec<u8>, ReconError> {
    let (n, ploidy) = haps.dim();
    let n_work = n * ploidy;
    let calls = query_cells(reader, windows, haps).map_err(|e| ReconError::Read(e.to_string()))?;
    if let (Some(k), Some(ko)) = (keep.as_ref(), keep_offsets.as_ref()) {
        for (w, &(_, n_kept)) in calls.spans.iter().enumerate() {
            let (s, e) = (ko[w], ko[w + 1]);
            if s < 0 || e < s || e as usize > k.len() || (e - s) as usize != n_kept {
                return Err(ReconError::Keep(format!(
                    "keep_offsets[{w}..{}] = ({s}, {e}) does not cover the cell's {n_kept} calls",
                    w + 1
                )));
            }
        }
    }

    let total = out_offsets[n_work] as usize;
    let mut out = vec![0u8; total];
    let ref_s = ref_.as_slice().expect("ref_ must be contiguous");

    let do_work = |k: usize, out_chunk: &mut [u8]| {
        let q = k / ploidy;
        let c_idx = regions[[q, 0]] as usize;
        let (c_s, c_e) = (ref_offsets[c_idx] as usize, ref_offsets[c_idx + 1] as usize);
        let contig_ref = &ref_s[c_s..c_e];
        let (lo, n_kept) = calls.spans[k];
        let provide = |v: usize| {
            let i = lo + v;
            let pos = calls.pos[i];
            let (a_s, a_e) = (
                calls.allele_offsets[i] as usize,
                calls.allele_offsets[i + 1] as usize,
            );
            let alt = &calls.alleles[a_s..a_e];
            // A pure DEL has an empty ALT (genoray stores no anchor base); the
            // kernel replaces the ref span with the allele, so it needs the
            // anchor `ref[pos]`, exactly as the SVAR2 path substitutes it.
            let allele: Cow<[u8]> = if alt.is_empty() {
                let p = pos as usize;
                if p < contig_ref.len() {
                    Cow::Borrowed(&contig_ref[p..p + 1])
                } else {
                    Cow::Owned(vec![pad_char])
                }
            } else {
                Cow::Borrowed(alt)
            };
            (pos as i64, calls.ilen[i] as i64, allele, v as i32)
        };
        let keep_k = match (keep.as_ref(), keep_offsets.as_ref()) {
            (Some(kp), Some(ko)) => Some(kp.slice(ndarray::s![ko[k] as usize..ko[k + 1] as usize])),
            _ => None,
        };
        reconstruct_haplotype_core(
            n_kept,
            provide,
            shifts[[q, k % ploidy]] as i64,
            ArrayView1::from(contig_ref),
            regions[[q, 1]] as i64,
            ArrayViewMut1::from(out_chunk),
            pad_char,
            keep_k,
            None,
            None,
        );
    };

    // `out_offsets` is gap-free and non-decreasing: carve one disjoint slice per row.
    let mut chunks: Vec<(usize, &mut [u8])> = Vec::with_capacity(n_work);
    let mut rest = &mut out[..];
    for k in 0..n_work {
        let len = (out_offsets[k + 1] - out_offsets[k]) as usize;
        let (head, tail) = rest.split_at_mut(len);
        chunks.push((k, head));
        rest = tail;
    }
    if parallel {
        chunks
            .into_par_iter()
            .for_each(|(k, chunk)| do_work(k, chunk));
    } else {
        for (k, chunk) in chunks {
            do_work(k, chunk);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_keeps_everything_inside_region() {
        // SNPs only: the hap reaches q_len exactly at qe, so the first call
        // at or past qe is excluded.
        let pos = [2, 5, 10, 12];
        let ilen = [0, 0, 0, 0];
        assert_eq!(walk_keep_len(&pos, &ilen, 0, 10), 2);
    }

    #[test]
    fn walk_extends_past_a_deletion() {
        // DEL at 3 removes 4 bases, so the hap needs 4 more bases past qe=10:
        // the SNP at 11 is kept, the SNP at 20 is not.
        let pos = [3, 11, 20];
        let ilen = [-4, 0, 0];
        assert_eq!(walk_keep_len(&pos, &ilen, 0, 10), 2);
    }

    #[test]
    fn walk_insertion_past_qe_included_when_it_completes_length() {
        // DEL at 1 removes 2; INS at 10 (+3) is the call that completes the length.
        let pos = [1, 10, 11];
        let ilen = [-2, 3, 0];
        assert_eq!(walk_keep_len(&pos, &ilen, 0, 10), 2);
    }

    #[test]
    fn walk_negative_start_and_preceding_deletion() {
        // A raw negative start: the walk counts bases from qs = -2, not 0.
        let pos = [0, 4];
        let ilen = [-3, 0];
        assert_eq!(walk_keep_len(&pos, &ilen, -2, 6), 2);
        assert_eq!(walk_keep_len(&[], &[], -2, 6), 0);
    }

    #[test]
    fn clip_region_negative_and_inverted() {
        assert_eq!(clip_region(-5, 10), (0, 10));
        assert_eq!(clip_region(-5, -1), (0, 0));
        assert_eq!(clip_region(3, 10), (3, 10));
    }
}
