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
//! Each query carries a `windows` row `(fetch_start, walk_end, fetch_end)`:
//! `fetch_start` = input start - max_jitter, `walk_end` = input end +
//! max_jitter, and `fetch_end` >= the end of every call SVAR1's walk keeps for
//! the query's haplotypes: a written dataset stores it in `regions.npy`
//! ([`crate::svar3::extend::svar3_fetch_ends`], the write path), otherwise it
//! is computed per batch for just the rows read
//! ([`crate::svar3::extend::svar3_fetch_ends_rows`], the read path). Each cell queries `[fetch_start, fetch_end)` with
//! [`Overlap::Variant`], then truncates the calls where SVAR1's walk over
//! `[fetch_start, walk_end)` stops, as [`walk_keep_len`]. Calls the walk would
//! see before the region that do not overlap it are left out of the query; the
//! kernel skips those anyway.
//!
//! `fetch_end` is a store query bound only; it never changes output.
//! Per-haplotype truncation is `walk_keep_len`.

use std::borrow::Cow;

use genoray_core::svar3::reader::{ContigReader3, Overlap, ReadError};
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayViewMut1};
use rayon::prelude::*;

use crate::reconstruct::landmarks::{with_landmarks, CellLandmarks};
use crate::reconstruct::{reconstruct_haplotype_core, ByteSink};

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
///
/// With `filter_exonic` the delta sums only the calls [`is_exonic`] keeps, as
/// SVAR1's `get_diffs_sparse` does with the exonic keep mask.
pub fn hap_diffs(
    reader: &ContigReader3,
    regions: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    filter_exonic: bool,
) -> Result<Array2<i32>, ReadError> {
    let (n, ploidy) = haps.dim();
    if filter_exonic {
        return exonic_hap_diffs(reader, regions, haps);
    }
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

/// Whether a call at `pos` with indel length `ilen` lies inside `[start, end)`:
/// the `var_filter="exonic"` rule of SVAR1 (`choose_exonic_variants`) and SVAR2.
/// A call spans `[pos, pos + max(-ilen, 0) + 1)`.
pub fn is_exonic(pos: i32, ilen: i32, start: i32, end: i32) -> bool {
    let (pos, ilen) = (pos as i64, ilen as i64);
    // The span's last base, `pos - min(ilen, 0)`, is before `end`.
    pos >= start as i64 && pos - ilen.min(0) < end as i64
}

/// [`hap_diffs`] restricted to the calls inside each region ([`is_exonic`]).
///
/// The cells' calls come from [`query_cells`] with the window
/// `(start, end, end)`: its walk keeps every call starting before `end`, so
/// every call inside the region is among them.
fn exonic_hap_diffs(
    reader: &ContigReader3,
    regions: ArrayView2<i32>,
    haps: ArrayView2<u32>,
) -> Result<Array2<i32>, ReadError> {
    let (n, ploidy) = haps.dim();
    let windows = Array2::from_shape_fn((n, 3), |(q, j)| regions[[q, (j > 0) as usize]]);
    let calls = query_cells(Some(reader), windows.view(), haps, &[])?;
    Ok(Array2::from_shape_fn((n, ploidy), |(q, p)| {
        let (lo, n_kept) = calls.spans[q * ploidy + p];
        (lo..lo + n_kept)
            .filter(|&i| {
                is_exonic(
                    calls.pos[i],
                    calls.ilen[i],
                    regions[[q, 0]],
                    regions[[q, 1]],
                )
            })
            .map(|i| calls.ilen[i])
            .sum()
    }))
}

/// Why [`reconstruct_haplotypes`] failed.
#[derive(Debug)]
pub enum ReconError {
    /// The store read failed.
    Read(String),
    /// A malformed splice plan (spliced entry only).
    Plan(String),
}

/// Per-cell calls handed to the kernel: CSR offsets plus the walk-kept count.
pub(crate) struct CellCalls {
    pub(crate) pos: Vec<i32>,
    pub(crate) ilen: Vec<i32>,
    pub(crate) allele_offsets: Vec<i64>,
    pub(crate) alleles: Vec<u8>,
    /// Per requested field: `(itemsize, values)`, values parallel to `pos`
    /// (call `i`'s bytes are `values[i * itemsize..(i + 1) * itemsize]`).
    pub(crate) fields: Vec<(usize, Vec<u8>)>,
    /// `(first call, n kept)` per cell `k = q * P + p`.
    pub(crate) spans: Vec<(usize, usize)>,
}

impl CellCalls {
    /// The `var_filter="exonic"` keep mask over every cell's kept calls, and its
    /// `n * P + 1` offsets: call `i` of cell `k = q * P + p` is kept when it lies
    /// inside `regions[q] = (_, start, end)` ([`is_exonic`]).
    pub(crate) fn exonic_keep(
        &self,
        regions: ArrayView2<i32>,
        ploidy: usize,
    ) -> (Vec<bool>, Vec<i64>) {
        let mut keep = Vec::with_capacity(self.spans.iter().map(|s| s.1).sum());
        let mut offsets = Vec::with_capacity(self.spans.len() + 1);
        offsets.push(0i64);
        for (k, &(lo, n_kept)) in self.spans.iter().enumerate() {
            let q = k / ploidy;
            let (start, end) = (regions[[q, 1]], regions[[q, 2]]);
            keep.extend(
                (lo..lo + n_kept).map(|i| is_exonic(self.pos[i], self.ilen[i], start, end)),
            );
            offsets.push(keep.len() as i64);
        }
        (keep, offsets)
    }

    /// The kernel's `provide` closure for the cell whose calls start at `lo`:
    /// call `v` -> `(pos, ilen, allele, v)`.
    ///
    /// A pure DEL has an empty ALT (genoray stores no anchor base); the kernel
    /// replaces the ref span with the allele, so it gets the anchor
    /// `contig_ref[pos]` (or `[pad_char]` past the contig end), exactly as the
    /// SVAR2 path substitutes it.
    pub(crate) fn provide<'c>(
        &'c self,
        lo: usize,
        contig_ref: &'c [u8],
        pad_char: u8,
    ) -> impl Fn(usize) -> (i64, i64, Cow<'c, [u8]>, i32) + Copy + 'c {
        move |v: usize| {
            let i = lo + v;
            let pos = self.pos[i];
            let (a_s, a_e) = (
                self.allele_offsets[i] as usize,
                self.allele_offsets[i + 1] as usize,
            );
            let alt = &self.alleles[a_s..a_e];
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
            (pos as i64, self.ilen[i] as i64, allele, v as i32)
        }
    }
}

/// Query every `(query, hap)` cell's calls over its fetch window and truncate
/// each to SVAR1's walk (see the module doc). `reader = None` gives no calls.
///
/// `fields` are indices into the reader's `fields()`; their values come back
/// parallel to the calls (empty, with itemsize 0, when `reader` is `None`).
pub(crate) fn query_cells(
    reader: Option<&ContigReader3>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    fields: &[usize],
) -> Result<CellCalls, ReadError> {
    let (n, ploidy) = haps.dim();
    let n_work = n * ploidy;
    let Some(reader) = reader else {
        return Ok(CellCalls {
            pos: vec![],
            ilen: vec![],
            allele_offsets: vec![0],
            alleles: vec![],
            fields: fields.iter().map(|_| (0, vec![])).collect(),
            spans: vec![(0, 0); n_work],
        });
    };
    let qregions: Vec<(u32, u32)> = (0..n)
        .map(|q| clip_region(windows[[q, 0]], windows[[q, 2]]))
        .collect();
    let cells: Vec<(u32, u32)> = (0..n_work)
        .map(|k| ((k / ploidy) as u32, haps[[k / ploidy, k % ploidy]]))
        .collect();
    let out = reader.query_batch_overlap(&cells, &qregions, false, fields, Overlap::Variant)?;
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
        fields: c.fields,
        spans,
    })
}

/// Carve disjoint mutable row slices from `out` using `out_offsets`.
///
/// When `out_rows` is `None`, `out_offsets` has length `n_work + 1` and local
/// cell `k` gets `out[out_offsets[k]..out_offsets[k + 1]]`.
///
/// When `out_rows` is `Some(rows)` (length `n_work`), local cell `k` gets
/// `out[out_offsets[rows[k]]..out_offsets[rows[k] + 1]]`, leaving rows of
/// other contig groups untouched.
pub(crate) fn carve_row_chunks<'a, T>(
    out: &'a mut [T],
    out_offsets: ArrayView1<i64>,
    out_rows: Option<ArrayView1<i64>>,
    n_work: usize,
) -> Result<Vec<(usize, &'a mut [T])>, ReconError> {
    if out_offsets.is_empty() || out_offsets[0] != 0 {
        return Err(ReconError::Plan(
            "out_offsets must be non-empty and start at 0".into(),
        ));
    }
    let n_total = out_offsets.len() - 1;
    if out_offsets[n_total] as usize != out.len() {
        return Err(ReconError::Plan(format!(
            "out_offsets[-1] = {} != out.len() = {}",
            out_offsets[n_total],
            out.len()
        )));
    }
    if out_offsets.windows(2).into_iter().any(|w| w[1] < w[0]) {
        return Err(ReconError::Plan(
            "out_offsets must be non-decreasing".into(),
        ));
    }
    let mut chunks: Vec<(usize, &'a mut [T])> = Vec::with_capacity(n_work);
    let mut rest = &mut out[..];
    match out_rows {
        None => {
            if n_total != n_work {
                return Err(ReconError::Plan(format!(
                    "out_offsets must be ({n_work} + 1,), got ({},)",
                    out_offsets.len()
                )));
            }
            for k in 0..n_work {
                let len = (out_offsets[k + 1] - out_offsets[k]) as usize;
                let (head, tail) = rest.split_at_mut(len);
                chunks.push((k, head));
                rest = tail;
            }
        }
        Some(rows) => {
            if rows.len() != n_work {
                return Err(ReconError::Plan(format!(
                    "out_rows must be ({n_work},), got ({},)",
                    rows.len()
                )));
            }
            for (k, &r) in rows.iter().enumerate() {
                if r < 0 || (r as usize) >= n_total {
                    return Err(ReconError::Plan(format!(
                        "out_rows[{k}] = {r} out of range 0..{n_total}"
                    )));
                }
            }
            let strictly_increasing = rows.windows(2).into_iter().all(|w| w[1] > w[0]);
            let mut at = 0usize;
            if strictly_increasing {
                for (k, &r) in rows.iter().enumerate() {
                    let r = r as usize;
                    let (s, e) = (out_offsets[r] as usize, out_offsets[r + 1] as usize);
                    let (_, tail) = rest.split_at_mut(s - at);
                    let (head, tail) = tail.split_at_mut(e - s);
                    chunks.push((k, head));
                    rest = tail;
                    at = e;
                }
            } else {
                let mut dests: Vec<(usize, usize)> = rows
                    .iter()
                    .enumerate()
                    .map(|(k, &r)| (r as usize, k))
                    .collect();
                dests.sort_unstable();
                if dests.windows(2).any(|w| w[0].0 == w[1].0) {
                    return Err(ReconError::Plan(
                        "out_rows must not contain duplicate row indices".into(),
                    ));
                }
                for (r, k) in dests {
                    let (s, e) = (out_offsets[r] as usize, out_offsets[r + 1] as usize);
                    let (_, tail) = rest.split_at_mut(s - at);
                    let (head, tail) = tail.split_at_mut(e - s);
                    chunks.push((k, head));
                    rest = tail;
                    at = e;
                }
            }
        }
    }
    Ok(chunks)
}

/// Reconstruct every `(query, hap)` haplotype directly into `out`, laid out by
/// `out_offsets` and optional `out_rows`.
///
/// When `out_rows` is `Some(rows)`, local cell `k = q * P + p` is written to
/// global row `rows[k]` (`out[out_offsets[rows[k]]..out_offsets[rows[k] + 1]]`),
/// leaving other contig groups' bytes untouched. When `to_rc` is `Some`, marked
/// rows are reverse-complemented in place right after reconstruction (in the
/// same parallel task).
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_haplotypes_into(
    reader: Option<&ContigReader3>,
    regions: ArrayView2<i32>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    shifts: ArrayView2<i32>,
    out: &mut [u8],
    out_offsets: ArrayView1<i64>,
    out_rows: Option<ArrayView1<i64>>,
    to_rc: Option<ArrayView1<bool>>,
    ref_: ArrayView1<u8>,
    ref_offsets: ArrayView1<i64>,
    pad_char: u8,
    parallel: bool,
    filter_exonic: bool,
    landmarks: Option<(ArrayView2<i32>, &mut [i32])>,
) -> Result<(), ReconError> {
    let n_work = haps.len();
    let chunks = carve_row_chunks(out, out_offsets, out_rows, n_work)?;
    reconstruct_cells_into(
        reader,
        regions,
        windows,
        haps,
        shifts,
        ref_,
        ref_offsets,
        pad_char,
        parallel,
        filter_exonic,
        chunks,
        to_rc,
        landmarks,
    )
}

/// Reconstruct every `(query, hap)` haplotype into a flat buffer laid out by
/// `out_offsets` (`n * P + 1`, row `k = q * P + p`).
///
/// - `reader`: the contig's reader, or `None` for a contig the store lacks
///   (every haplotype is then the reference).
/// - `regions`: `(n, 3)` `(contig index into ref_offsets, read start, read end)`;
///   the read start may be negative (leading pad).
/// - `windows`: `(n, 3)` `(fetch_start, walk_end, fetch_end)`; see the
///   module doc.
/// - `haps`, `shifts`: `(n, P)` store hap indices and per-hap shifts.
/// - `filter_exonic`: apply only the calls inside each read region
///   ([`is_exonic`]), as SVAR1 does with `var_filter="exonic"`.
/// - `landmarks`: `(n, K)` contig coordinates and their `(n * P, K)` position
///   buffer (flat, row `k`), filled with each landmark's index in the haplotype
///   or -1 (see [`crate::reconstruct::landmarks`]).
///
/// Errors on a store read failure.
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
    filter_exonic: bool,
    landmarks: Option<(ArrayView2<i32>, &mut [i32])>,
) -> Result<Vec<u8>, ReconError> {
    let n_work = haps.len();
    let total = out_offsets[n_work] as usize;
    let mut out = vec![0u8; total];
    reconstruct_haplotypes_into(
        reader,
        regions,
        windows,
        haps,
        shifts,
        &mut out,
        out_offsets,
        None,
        None,
        ref_,
        ref_offsets,
        pad_char,
        parallel,
        filter_exonic,
        landmarks,
    )?;
    Ok(out)
}

/// Spliced counterpart of [`reconstruct_haplotypes`]: write each `(query, hap)`
/// row straight to its spliced address in `out` and reverse-complement the
/// rows `to_rc` marks.
///
/// `permutation` and `permuted_out_offsets` are the batch's splice plan
/// (`SplicePlan.permutation` / `.permuted_out_offsets`): permuted position `j`
/// holds kernel row `permutation[j]` (`k = q * P + p` over the WHOLE batch) at
/// `out[permuted_out_offsets[j]..permuted_out_offsets[j + 1]]`. This call
/// reconstructs only its own contig group: `qsel[i]` is the batch query index
/// of local query `i` (`regions`, `windows`, `haps`, `shifts` are local).
/// Rows of other groups are left untouched, so one `out` buffer is shared
/// across the per-contig calls. `to_rc` is in permuted order (length
/// `permutation.len()`), as `_getitem_spliced` builds it.
///
/// Mirrors `reconstruct_haplotypes_spliced_fused` (SVAR1) and the SVAR2
/// read-bound spliced scatter. Errors as [`reconstruct_haplotypes`] does, or
/// with [`ReconError::Plan`] on a malformed plan.
#[allow(clippy::too_many_arguments)]
pub fn reconstruct_haplotypes_spliced(
    reader: Option<&ContigReader3>,
    regions: ArrayView2<i32>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    shifts: ArrayView2<i32>,
    qsel: ArrayView1<i64>,
    permutation: ArrayView1<i64>,
    permuted_out_offsets: ArrayView1<i64>,
    out: &mut [u8],
    to_rc: Option<ArrayView1<bool>>,
    ref_: ArrayView1<u8>,
    ref_offsets: ArrayView1<i64>,
    pad_char: u8,
    parallel: bool,
    filter_exonic: bool,
) -> Result<(), ReconError> {
    let (n, ploidy) = haps.dim();
    let n_perm = permutation.len();
    let off = permuted_out_offsets;
    if off.len() != n_perm + 1 || off[0] != 0 || off[n_perm] as usize != out.len() {
        return Err(ReconError::Plan(format!(
            "permuted_out_offsets must be ({n_perm} + 1,), start at 0 and end at out.len() = {}",
            out.len()
        )));
    }
    if off.windows(2).into_iter().any(|w| w[1] < w[0]) {
        return Err(ReconError::Plan(
            "permuted_out_offsets must be non-decreasing".into(),
        ));
    }
    if to_rc.as_ref().is_some_and(|r| r.len() != n_perm) {
        return Err(ReconError::Plan(format!("to_rc must be ({n_perm},)")));
    }
    // dest_rank[k] = permuted position of batch kernel row k.
    let mut dest_rank = vec![usize::MAX; n_perm];
    for (j, &k) in permutation.iter().enumerate() {
        let k = usize::try_from(k)
            .ok()
            .filter(|&k| k < n_perm && dest_rank[k] == usize::MAX)
            .ok_or_else(|| {
                ReconError::Plan(format!("permutation is not a permutation (at {j})"))
            })?;
        dest_rank[k] = j;
    }
    // (permuted position, local cell) for this group, in address order.
    let mut dests: Vec<(usize, usize)> = Vec::with_capacity(n * ploidy);
    for (i, &q) in qsel.iter().enumerate() {
        for p in 0..ploidy {
            let k = usize::try_from(q)
                .ok()
                .map(|q| q * ploidy + p)
                .filter(|&k| k < n_perm)
                .ok_or_else(|| ReconError::Plan(format!("qsel[{i}] = {q} out of range")))?;
            dests.push((dest_rank[k], i * ploidy + p));
        }
    }
    dests.sort_unstable();
    // Carve one disjoint slice per row; other groups' bytes are skipped (gaps).
    let mut chunks: Vec<(usize, &mut [u8])> = Vec::with_capacity(dests.len());
    let mut rest = &mut out[..];
    let mut at = 0usize;
    for &(j, cell) in &dests {
        let (s, e) = (off[j] as usize, off[j + 1] as usize);
        let (_, tail) = rest.split_at_mut(s - at);
        let (head, tail) = tail.split_at_mut(e - s);
        chunks.push((cell, head));
        rest = tail;
        at = e;
    }
    reconstruct_cells_into(
        reader,
        regions,
        windows,
        haps,
        shifts,
        ref_,
        ref_offsets,
        pad_char,
        parallel,
        filter_exonic,
        chunks,
        None,
        None,
    )?;
    // RC per exon element, in place (matches `rc_flat_rows_inplace` in SVAR1's
    // fused spliced entry, restricted to this group's rows).
    if let Some(rc) = to_rc {
        for &(j, _) in dests.iter().filter(|&&(j, _)| rc[j]) {
            crate::reverse::rc_row(&mut out[off[j] as usize..off[j + 1] as usize]);
        }
    }
    Ok(())
}

/// Reconstruct each local cell `k` (`= q * P + p`) into its `chunks` slice.
#[allow(clippy::too_many_arguments)]
fn reconstruct_cells_into(
    reader: Option<&ContigReader3>,
    regions: ArrayView2<i32>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    shifts: ArrayView2<i32>,
    ref_: ArrayView1<u8>,
    ref_offsets: ArrayView1<i64>,
    pad_char: u8,
    parallel: bool,
    filter_exonic: bool,
    chunks: Vec<(usize, &mut [u8])>,
    to_rc: Option<ArrayView1<bool>>,
    landmarks: Option<(ArrayView2<i32>, &mut [i32])>,
) -> Result<(), ReconError> {
    let ploidy = haps.ncols();
    let calls =
        query_cells(reader, windows, haps, &[]).map_err(|e| ReconError::Read(e.to_string()))?;
    let exonic = filter_exonic.then(|| calls.exonic_keep(regions, ploidy));

    let ref_s = ref_.as_slice().expect("ref_ must be contiguous");

    let CellLandmarks { sorted, mut pos } = CellLandmarks::new(landmarks, haps.len());
    // `chunks` may be in any cell order: each takes its own cell's slots.
    let rows: Vec<_> = chunks
        .into_iter()
        .map(|(k, chunk)| (k, chunk, pos[k].take()))
        .collect();

    let do_work = |k: usize, out_chunk: &mut [u8], pos: Option<&mut [i32]>| {
        let q = k / ploidy;
        let c_idx = regions[[q, 0]] as usize;
        let (c_s, c_e) = (ref_offsets[c_idx] as usize, ref_offsets[c_idx + 1] as usize);
        let contig_ref = &ref_s[c_s..c_e];
        let (lo, n_kept) = calls.spans[k];
        let keep_k = exonic
            .as_ref()
            .map(|(kp, ko)| ArrayView1::from(&kp[ko[k] as usize..ko[k + 1] as usize]));
        let length = out_chunk.len() as i64;
        let sink = ByteSink::new(
            ArrayViewMut1::from(&mut *out_chunk),
            ArrayView1::from(contig_ref),
            pad_char,
            None,
            None,
        );
        let marks = pos.map(|pos| (sorted[q].as_slice(), pos));
        with_landmarks!(sink, marks, |s| reconstruct_haplotype_core(
            n_kept,
            calls.provide(lo, contig_ref, pad_char),
            shifts[[q, k % ploidy]] as i64,
            contig_ref.len() as i64,
            regions[[q, 1]] as i64,
            length,
            keep_k,
            s,
        ));
        if to_rc.is_some_and(|rc| rc[k]) {
            crate::reverse::rc_row(out_chunk);
        }
    };

    if parallel {
        rows.into_par_iter()
            .for_each(|(k, chunk, pos)| do_work(k, chunk, pos));
    } else {
        for (k, chunk, pos) in rows {
            do_work(k, chunk, pos);
        }
    }
    Ok(())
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
    fn spliced_writes_group_rows_to_plan_addresses() {
        use ndarray::{array, Array1};
        // Contig "ACGTACGTAC"; batch of 3 queries, P = 1. This call is the group
        // holding batch queries 0 and 2; query 1 belongs to another group, so its
        // bytes (the gap between ours in spliced order) must stay untouched.
        let ref_: Array1<u8> = Array1::from(b"ACGTACGTAC".to_vec());
        let ref_offsets = array![0i64, 10];
        let regions = array![[0i32, 0, 3], [0, 5, 7]]; // local q0 = batch 0, q1 = batch 2
        let windows = array![[0i32, 3, 3], [5, 7, 7]];
        let haps = array![[0u32], [0]];
        let shifts = array![[0i32], [0]];
        let qsel = array![0i64, 2];
        // Spliced order: batch row 2, then row 1 (other group), then row 0.
        let permutation = array![2i64, 1, 0];
        let off = array![0i64, 2, 6, 9];
        let mut out = vec![b'x'; 9];
        let to_rc = array![false, false, true];
        reconstruct_haplotypes_spliced(
            None,
            regions.view(),
            windows.view(),
            haps.view(),
            shifts.view(),
            qsel.view(),
            permutation.view(),
            off.view(),
            &mut out,
            Some(to_rc.view()),
            ref_.view(),
            ref_offsets.view(),
            b'N',
            false,
            false,
        )
        .unwrap();
        // row 2 = ref[5..7] "CG"; row 1 untouched; row 0 = rc("ACG") = "CGT".
        assert_eq!(&out, b"CGxxxxCGT");

        let bad = array![0i64, 0, 2];
        let err = reconstruct_haplotypes_spliced(
            None,
            regions.view(),
            windows.view(),
            haps.view(),
            shifts.view(),
            qsel.view(),
            bad.view(),
            off.view(),
            &mut out,
            None,
            ref_.view(),
            ref_offsets.view(),
            b'N',
            false,
            false,
        );
        assert!(matches!(err, Err(ReconError::Plan(_))));
    }

    #[test]
    fn exonic_rule_matches_svar1() {
        // [10, 20): a SNP at the edges, a DEL ending at the end, one crossing it,
        // one starting before the region, and an insertion at the last base.
        assert!(is_exonic(10, 0, 10, 20));
        assert!(is_exonic(19, 0, 10, 20));
        assert!(!is_exonic(20, 0, 10, 20));
        assert!(is_exonic(15, -4, 10, 20)); // spans [15, 20)
        assert!(!is_exonic(15, -5, 10, 20)); // spans [15, 21)
        assert!(!is_exonic(9, -2, 10, 20));
        assert!(is_exonic(19, 3, 10, 20));
    }

    #[test]
    fn clip_region_negative_and_inverted() {
        assert_eq!(clip_region(-5, 10), (0, 10));
        assert_eq!(clip_region(-5, -1), (0, 0));
        assert_eq!(clip_region(3, 10), (3, 10));
    }

    #[test]
    fn reconstruct_into_writes_selected_rows_with_rc_and_landmarks() {
        use ndarray::{array, Array1};
        let ref_: Array1<u8> = Array1::from(b"ACGTACGTAC".to_vec());
        let ref_offsets = array![0i64, 10];
        let regions = array![[0i32, 0, 3], [0, 5, 8]];
        let windows = array![[0i32, 3, 3], [5, 8, 8]];
        let haps = array![[0u32], [0]];
        let shifts = array![[0i32], [0]];
        let off = array![0i64, 3, 7, 10]; // row 1 (len 4) belongs to another group
        let to_rc = array![true, false];
        let lm = array![[1i32], [6]];

        // Strictly increasing out_rows (fast path) and unsorted out_rows (slow path).
        for (rows, expected) in [
            (array![0i64, 2], b"CGTxxxxCGT".as_slice()),
            (array![2i64, 0], b"CGTxxxxCGT".as_slice()),
        ] {
            let mut out = vec![b'x'; 10];
            let mut lm_pos = vec![-1i32; 2];
            reconstruct_haplotypes_into(
                None,
                regions.view(),
                windows.view(),
                haps.view(),
                shifts.view(),
                &mut out,
                off.view(),
                Some(rows.view()),
                Some(to_rc.view()),
                ref_.view(),
                ref_offsets.view(),
                b'N',
                false,
                false,
                Some((lm.view(), &mut lm_pos)),
            )
            .unwrap();
            assert_eq!(&out, expected);
            // Landmarks are recorded in forward coordinates (before RC).
            assert_eq!(lm_pos, vec![1, 1]);
        }

        // Duplicate row index is rejected.
        let mut out = vec![b'x'; 10];
        let dup = array![0i64, 0];
        let err = reconstruct_haplotypes_into(
            None,
            regions.view(),
            windows.view(),
            haps.view(),
            shifts.view(),
            &mut out,
            off.view(),
            Some(dup.view()),
            None,
            ref_.view(),
            ref_offsets.view(),
            b'N',
            false,
            false,
            None,
        );
        assert!(matches!(err, Err(ReconError::Plan(_))));
    }
}
