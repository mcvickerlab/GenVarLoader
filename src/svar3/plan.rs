//! SVAR3 haplotypes as copy segments, for a GPU gather.
//!
//! The planner runs the SAME per-cell query ([`query_cells`]: the stored-window
//! overlap query plus SVAR1's walk truncation), the SAME `provide` closure and
//! the SAME [`reconstruct_haplotype_core`] as the CPU path
//! ([`super::reconstruct::reconstruct_haplotypes`]), but with a [`SegmentSink`]
//! in place of the byte-writing sink. So executing a row's segments yields the
//! CPU haplotype byte for byte by construction.
//!
//! Each row `k = q * P + p` is planned independently (per-row CSR), so rows
//! can be permuted later (spliced ordering) without replanning. A segment is
//! one of:
//! - REF: `seg_len` reference bytes from `seg_src = ref_global_offset + contig-local pos`
//!   in the concatenated reference;
//! - ALT: `seg_len` bytes of `alt_pool` from `seg_src` (each applied allele's used
//!   bytes are pooled; a pure DEL's allele is its anchor base, or `pad_char` past
//!   the contig end);
//! - PAD: `seg_len` copies of `pad_char`, `seg_src = 0`.
//!
//! A row's segments are in output order, non-empty, and tile `[0, row_len)`.

use ndarray::{s, ArrayView1, ArrayView2};
use rayon::prelude::*;

use genoray_core::svar3::reader::ContigReader3;

use super::reconstruct::{hap_diffs, query_cells, ReconError};
use crate::reconstruct::landmarks::{with_landmarks, CellLandmarks};
use crate::reconstruct::{reconstruct_haplotype_core, Allele, HapSink};

/// `seg_kind` of a reference copy.
pub const SEG_REF: u8 = 0;
/// `seg_kind` of an `alt_pool` copy.
pub const SEG_ALT: u8 = 1;
/// `seg_kind` of a pad run.
pub const SEG_PAD: u8 = 2;

/// A [`HapSink`] that records one row's output as copy segments.
pub(crate) struct SegmentSink {
    pub(crate) seg_out: Vec<i64>,
    pub(crate) seg_len: Vec<i32>,
    pub(crate) seg_kind: Vec<u8>,
    pub(crate) seg_src: Vec<i64>,
    /// This row's pooled allele bytes; ALT `seg_src` is row-local until
    /// [`plan_haplotypes`] rebases it.
    pub(crate) alt_pool: Vec<u8>,
    ref_global_offset: i64,
    at: i64,
}

impl SegmentSink {
    pub(crate) fn new(ref_global_offset: i64) -> Self {
        Self {
            seg_out: Vec::new(),
            seg_len: Vec::new(),
            seg_kind: Vec::new(),
            seg_src: Vec::new(),
            alt_pool: Vec::new(),
            ref_global_offset,
            at: 0,
        }
    }

    #[inline]
    fn push(&mut self, kind: u8, src: i64, n: usize) {
        if n == 0 {
            return;
        }
        self.seg_out.push(self.at);
        self.seg_len.push(n as i32);
        self.seg_kind.push(kind);
        self.seg_src.push(src);
        self.at += n as i64;
    }
}

impl HapSink for SegmentSink {
    #[inline]
    fn pad(&mut self, n: usize, _trailing: bool) {
        self.push(SEG_PAD, 0, n);
    }

    #[inline]
    fn ref_copy(&mut self, ref_pos: i64, n: usize) {
        self.push(SEG_REF, self.ref_global_offset + ref_pos, n);
    }

    #[inline]
    fn allele(&mut self, _call: usize, byte_off: usize, n: usize, a: &Allele<'_>) {
        if n == 0 {
            return;
        }
        let src = self.alt_pool.len() as i64;
        self.alt_pool
            .extend_from_slice(&a.bytes[byte_off..byte_off + n]);
        self.push(SEG_ALT, src, n);
    }
}

/// A batch's segment plan (see the module doc). Row `k = q * P + p`'s segments
/// are `row_seg_offsets[k]..row_seg_offsets[k + 1]`.
pub struct HapPlan {
    pub seg_out: Vec<i64>,
    pub seg_len: Vec<i32>,
    pub seg_kind: Vec<u8>,
    pub seg_src: Vec<i64>,
    pub row_seg_offsets: Vec<i64>,
    pub row_len: Vec<i64>,
    pub alt_pool: Vec<u8>,
}

/// Plan every `(query, hap)` haplotype of one contig group as copy segments.
///
/// Inputs mean what they do for [`super::reconstruct::reconstruct_haplotypes`]
/// (`reader = None`: the store lacks the contig, every haplotype is the
/// reference), except that row lengths are computed here instead of taken from
/// `out_offsets`: `output_length >= 0` fixes every row to it; `-1` (ragged)
/// gives each row its haplotype length, `end - start` plus the store's length
/// delta over `[start, end)` (as `Svar3Haps` sizes the CPU output).
/// `ref_global_offset` is added to every REF `seg_src`. `filter_exonic` applies
/// (and counts in the row lengths) only the calls inside each read region.
/// `landmarks` is filled as `reconstruct_haplotypes` fills it.
///
/// Errors on a store read failure.
#[allow(clippy::too_many_arguments)]
pub fn plan_haplotypes(
    reader: Option<&ContigReader3>,
    regions: ArrayView2<i32>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    shifts: ArrayView2<i32>,
    ref_: ArrayView1<u8>,
    ref_offsets: ArrayView1<i64>,
    ref_global_offset: i64,
    pad_char: u8,
    output_length: i64,
    parallel: bool,
    filter_exonic: bool,
    landmarks: Option<(ArrayView2<i32>, &mut [i32])>,
) -> Result<HapPlan, ReconError> {
    let (n, ploidy) = haps.dim();
    let n_work = n * ploidy;
    let row_len: Vec<i64> = if output_length >= 0 {
        vec![output_length; n_work]
    } else {
        let diffs = match reader {
            Some(r) => Some(
                hap_diffs(r, regions.slice(s![.., 1..3]), haps, filter_exonic)
                    .map_err(|e| ReconError::Read(e.to_string()))?,
            ),
            None => None,
        };
        (0..n_work)
            .map(|k| {
                let q = k / ploidy;
                let d = diffs.as_ref().map_or(0, |d| d[[q, k % ploidy]] as i64);
                (regions[[q, 2]] - regions[[q, 1]]) as i64 + d
            })
            .collect()
    };

    let calls =
        query_cells(reader, windows, haps, &[]).map_err(|e| ReconError::Read(e.to_string()))?;
    let exonic = filter_exonic.then(|| calls.exonic_keep(regions, ploidy));
    let ref_s = ref_.as_slice().expect("ref_ must be contiguous");

    let CellLandmarks { sorted, pos } = CellLandmarks::new(landmarks, n_work);
    let plan_row = |(k, pos): (usize, Option<&mut [i32]>)| -> SegmentSink {
        let q = k / ploidy;
        let c_idx = regions[[q, 0]] as usize;
        let (c_s, c_e) = (ref_offsets[c_idx] as usize, ref_offsets[c_idx + 1] as usize);
        let contig_ref = &ref_s[c_s..c_e];
        let (lo, n_kept) = calls.spans[k];
        let marks = pos.map(|pos| (sorted[q].as_slice(), pos));
        with_landmarks!(SegmentSink::new(ref_global_offset), marks, |s| {
            reconstruct_haplotype_core(
                n_kept,
                calls.provide(lo, contig_ref, pad_char),
                shifts[[q, k % ploidy]] as i64,
                contig_ref.len() as i64,
                regions[[q, 1]] as i64,
                row_len[k],
                exonic
                    .as_ref()
                    .map(|(kp, ko)| ArrayView1::from(&kp[ko[k] as usize..ko[k + 1] as usize])),
                s,
            )
        })
    };
    let rows: Vec<SegmentSink> = if parallel {
        pos.into_par_iter().enumerate().map(plan_row).collect()
    } else {
        pos.into_iter().enumerate().map(plan_row).collect()
    };

    // Concatenate the rows (CSR) and rebase ALT sources into the batch pool.
    let n_seg: usize = rows.iter().map(|r| r.seg_out.len()).sum();
    let n_pool: usize = rows.iter().map(|r| r.alt_pool.len()).sum();
    let mut plan = HapPlan {
        seg_out: Vec::with_capacity(n_seg),
        seg_len: Vec::with_capacity(n_seg),
        seg_kind: Vec::with_capacity(n_seg),
        seg_src: Vec::with_capacity(n_seg),
        row_seg_offsets: Vec::with_capacity(n_work + 1),
        row_len,
        alt_pool: Vec::with_capacity(n_pool),
    };
    plan.row_seg_offsets.push(0);
    for r in rows {
        let base = plan.alt_pool.len() as i64;
        plan.seg_out.extend_from_slice(&r.seg_out);
        plan.seg_len.extend_from_slice(&r.seg_len);
        plan.seg_kind.extend_from_slice(&r.seg_kind);
        plan.seg_src
            .extend(r.seg_kind.iter().zip(&r.seg_src).map(|(&kind, &src)| {
                if kind == SEG_ALT {
                    src + base
                } else {
                    src
                }
            }));
        plan.alt_pool.extend_from_slice(&r.alt_pool);
        plan.row_seg_offsets.push(plan.seg_out.len() as i64);
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reconstruct::{reconstruct_haplotype_core, ByteSink};
    use ndarray::{ArrayView1, ArrayViewMut1};
    use std::borrow::Cow;

    /// splitmix64: a tiny seeded generator (no `rand` dependency).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        /// Uniform in `[lo, hi)`.
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            assert!(hi > lo);
            lo + (self.next() % (hi - lo) as u64) as i64
        }
    }

    /// Execute one row's segments against `global_ref`, checking they tile
    /// `[0, row_len)` in order with no empty segment.
    fn execute(sink: &SegmentSink, global_ref: &[u8], pad: u8, row_len: usize) -> Vec<u8> {
        let mut out = vec![0u8; row_len];
        let mut at = 0usize;
        for i in 0..sink.seg_out.len() {
            assert_eq!(sink.seg_out[i], at as i64, "segments out of order / gap");
            let n = sink.seg_len[i] as usize;
            assert!(n > 0, "empty segment");
            let src = sink.seg_src[i] as usize;
            match sink.seg_kind[i] {
                SEG_REF => out[at..at + n].copy_from_slice(&global_ref[src..src + n]),
                SEG_ALT => out[at..at + n].copy_from_slice(&sink.alt_pool[src..src + n]),
                SEG_PAD => {
                    assert_eq!(src, 0, "PAD seg_src must be 0");
                    out[at..at + n].fill(pad)
                }
                k => panic!("bad seg_kind {k}"),
            }
            at += n;
        }
        assert_eq!(at, row_len, "segments do not cover the row");
        out
    }

    #[test]
    fn segment_sink_matches_byte_sink_fuzz() {
        const ALPHA: &[u8] = b"ACGTN";
        const PAD: u8 = b'-';
        let mut rng = Rng(0x00C0_FFEE);
        let (mut n_lead, mut n_span, mut n_shift, mut n_tail_pad, mut n_alt) = (0, 0, 0, 0, 0);
        for case in 0..2000 {
            let len = rng.range(1, 301) as usize;
            let contig: Vec<u8> = (0..len).map(|_| ALPHA[rng.range(0, 5) as usize]).collect();
            // Embed the contig in a larger "genome" so ref_global_offset matters.
            let goff = rng.range(0, 10) as usize;
            let mut global = vec![b'x'; goff];
            global.extend_from_slice(&contig);
            global.extend_from_slice(b"yyyyy");

            let mut start = rng.range(-20, len as i64 + 20);
            let mut length = rng.range(0, 151);
            let shift = rng.range(0, 31);

            // (pos, diff, allele); a pos == len call exercises the past-end anchor.
            let anchor = |p: i64| {
                if (p as usize) < len {
                    contig[p as usize]
                } else {
                    PAD
                }
            };
            let mut calls: Vec<(i64, i64, Vec<u8>)> = Vec::new();
            for _ in 0..rng.range(0, 13) {
                let pos = rng.range(0, len as i64 + 1);
                match rng.range(0, 3) {
                    0 => calls.push((pos, 0, vec![b"ACGT"[rng.range(0, 4) as usize]])),
                    1 => {
                        let k = rng.range(1, 21);
                        let mut a = vec![anchor(pos)];
                        a.extend((0..k).map(|_| b"ACGT"[rng.range(0, 4) as usize]));
                        calls.push((pos, k, a));
                    }
                    _ => calls.push((pos, -rng.range(1, 16), vec![anchor(pos)])),
                }
            }
            if case % 10 == 0 {
                // A deletion spanning the region start.
                if start < 1 {
                    start = rng.range(1, len as i64 + 1);
                }
                let pos = rng.range((start - 15).max(0), start);
                let d = rng.range((start - pos - 1).max(1), 16);
                calls.push((pos, -d, vec![anchor(pos)]));
                n_span += 1;
            }
            calls.sort_by_key(|c| c.0);
            // The kernel requires the leading pad to fit in the output.
            if start < 0 {
                let need = -start - shift.min(-start);
                length = length.max(need);
            }
            let keep: Option<Vec<bool>> =
                (case % 3 == 1).then(|| calls.iter().map(|_| rng.range(0, 4) != 0).collect());

            let provide = |v: usize| {
                let (p, d, ref a) = calls[v];
                (p, d, Cow::Borrowed(a.as_slice()), v as i32)
            };
            let keep_v = keep.as_ref().map(|k| ArrayView1::from(k.as_slice()));

            let mut want = vec![0u8; length as usize];
            let mut bs = ByteSink::new(
                ArrayViewMut1::from(want.as_mut_slice()),
                ArrayView1::from(contig.as_slice()),
                PAD,
                None,
                None,
            );
            reconstruct_haplotype_core(
                calls.len(),
                provide,
                shift,
                len as i64,
                start,
                length,
                keep_v,
                &mut bs,
            );

            let mut ss = SegmentSink::new(goff as i64);
            reconstruct_haplotype_core(
                calls.len(),
                provide,
                shift,
                len as i64,
                start,
                length,
                keep_v,
                &mut ss,
            );
            let got = execute(&ss, &global, PAD, length as usize);
            assert_eq!(
                got, want,
                "case {case}: len={len} start={start} length={length} shift={shift} calls={calls:?}"
            );
            n_lead += (start < 0) as usize;
            n_shift += (shift > 0) as usize;
            n_tail_pad += (ss.seg_kind.last() == Some(&SEG_PAD) && start >= 0) as usize;
            n_alt += ss.seg_kind.contains(&SEG_ALT) as usize;
        }
        eprintln!(
            "fuzz coverage: lead_pad={n_lead} del_spanning={n_span} shift={n_shift} \
             tail_pad={n_tail_pad} with_alt={n_alt} of 2000"
        );
    }
}
