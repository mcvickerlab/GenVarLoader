//! Landmark positions: where given genomic coordinates land in a haplotype.
//!
//! [`LandmarkSink`] wraps another [`HapSink`] and watches the runs
//! [`super::reconstruct_haplotype_core`] emits, so positions come from the same
//! routine that writes the bases.
use ndarray::{ArrayView1, ArrayView2};

use super::{Allele, HapSink};

/// One query's landmarks, sorted by coordinate; `.1` is the input column.
pub(crate) fn sort_landmarks(row: ArrayView1<i32>) -> Vec<(i32, usize)> {
    let mut sorted: Vec<(i32, usize)> = row.iter().copied().zip(0..).collect();
    sorted.sort_unstable();
    sorted
}

/// Per-cell landmark state of one batch, for cells `k = q * P + p`.
pub(crate) struct CellLandmarks<'a> {
    /// Each query's row, sorted once and shared by its ploids.
    pub(crate) sorted: Vec<Vec<(i32, usize)>>,
    /// Where each cell writes its positions; `None` without landmarks.
    pub(crate) pos: Vec<Option<&'a mut [i32]>>,
}

impl<'a> CellLandmarks<'a> {
    /// `landmarks` is `(n, K)` with `K >= 1` and its position buffer
    /// `(n_cells, K)` flattened, or `None` to record nothing.
    pub(crate) fn new(landmarks: Option<(ArrayView2<i32>, &'a mut [i32])>, n_cells: usize) -> Self {
        match landmarks {
            Some((marks, pos)) => {
                debug_assert_eq!(pos.len(), n_cells * marks.ncols());
                Self {
                    sorted: marks.outer_iter().map(sort_landmarks).collect(),
                    pos: pos.chunks_mut(marks.ncols()).map(Some).collect(),
                }
            }
            None => Self {
                sorted: Vec::new(),
                pos: (0..n_cells).map(|_| None).collect(),
            },
        }
    }
}

/// Evaluate `$run` with `$s` bound to `&mut` `$sink`, wrapped in a
/// [`LandmarkSink`] when `$marks` is `Some((sorted, pos))`, and return the sink.
/// A macro so that each arm is monomorphized: cells without landmarks run the
/// bare sink.
macro_rules! with_landmarks {
    ($sink:expr, $marks:expr, |$s:ident| $run:expr) => {
        match $marks {
            None => {
                let mut bare = $sink;
                let $s = &mut bare;
                $run;
                bare
            }
            Some((sorted, pos)) => {
                let mut wrapped =
                    $crate::reconstruct::landmarks::LandmarkSink::new($sink, sorted, pos);
                let $s = &mut wrapped;
                $run;
                wrapped.into_inner()
            }
        }
    };
}
pub(crate) use with_landmarks;

/// A [`HapSink`] that forwards to `inner` and records each landmark's output
/// index. A landmark gets one when its reference base is copied, or when an
/// allele that replaces it (a SNP's ALT, an indel's anchor) keeps its first byte.
pub(crate) struct LandmarkSink<'a, S: HapSink> {
    inner: S,
    sorted: &'a [(i32, usize)],
    pos: &'a mut [i32],
    at: usize,
}

impl<'a, S: HapSink> LandmarkSink<'a, S> {
    /// `pos` has one slot per input column and is filled with -1 here.
    pub(crate) fn new(inner: S, sorted: &'a [(i32, usize)], pos: &'a mut [i32]) -> Self {
        pos.fill(-1);
        Self {
            inner,
            sorted,
            pos,
            at: 0,
        }
    }

    pub(crate) fn into_inner(self) -> S {
        self.inner
    }

    /// The next output bytes are the reference coordinates `[start, start + n)`.
    #[inline]
    fn record(&mut self, start: i64, n: usize) {
        let end = start + n as i64;
        let first = self.sorted.partition_point(|&(c, _)| i64::from(c) < start);
        for &(c, col) in &self.sorted[first..] {
            if i64::from(c) >= end {
                break;
            }
            self.pos[col] = (self.at + (i64::from(c) - start) as usize) as i32;
        }
    }
}

impl<S: HapSink> HapSink for LandmarkSink<'_, S> {
    #[inline]
    fn pad(&mut self, n: usize, trailing: bool) {
        self.inner.pad(n, trailing);
        self.at += n;
    }

    #[inline]
    fn ref_copy(&mut self, ref_pos: i64, n: usize) {
        self.inner.ref_copy(ref_pos, n);
        self.record(ref_pos, n);
        self.at += n;
    }

    #[inline]
    fn allele(&mut self, call: usize, byte_off: usize, n: usize, a: &Allele<'_>) {
        self.inner.allele(call, byte_off, n, a);
        // Only the allele's first byte has a reference coordinate.
        if byte_off == 0 && n > 0 {
            self.record(a.pos, 1);
        }
        self.at += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reconstruct::{reconstruct_haplotype_core, ByteSink};
    use crate::svar3::plan::SegmentSink;
    use ndarray::{ArrayView1, ArrayViewMut1};
    use std::borrow::Cow;

    const PAD: u8 = b'-';

    /// A call as `(pos, ilen, alt)`.
    type Call<'a> = (i64, i64, &'a [u8]);

    fn run(
        vars: &[Call<'_>],
        ref_len: usize,
        ref_start: i64,
        shift: i64,
        length: usize,
        landmarks: &[i32],
    ) -> Vec<i32> {
        let contig = vec![b'G'; ref_len];
        let sorted = sort_landmarks(ArrayView1::from(landmarks));
        let mut pos = vec![0; landmarks.len()];
        let mut out = vec![0u8; length];
        let bytes = ByteSink::new(
            ArrayViewMut1::from(out.as_mut_slice()),
            ArrayView1::from(contig.as_slice()),
            PAD,
            None,
            None,
        );
        let mut sink = LandmarkSink::new(bytes, &sorted, &mut pos);
        reconstruct_haplotype_core(
            vars.len(),
            |v| {
                let (p, d, a) = vars[v];
                (p, d, Cow::Borrowed(a), v as i32)
            },
            shift,
            ref_len as i64,
            ref_start,
            length as i64,
            None,
            &mut sink,
        );
        pos
    }

    #[test]
    fn reference_and_outside() {
        let got = run(&[], 20, 5, 0, 5, &[4, 5, 9, 10, -1]);
        assert_eq!(got, [-1, 0, 4, -1, -1]);
    }

    #[test]
    fn snp() {
        assert_eq!(run(&[(7, 0, b"T")], 20, 5, 0, 5, &[7, 8]), [2, 3]);
    }

    #[test]
    fn insertion() {
        assert_eq!(run(&[(7, 2, b"ATT")], 20, 5, 0, 8, &[7, 8]), [2, 5]);
    }

    #[test]
    fn deletion() {
        let got = run(&[(7, -2, b"A")], 20, 5, 0, 5, &[7, 8, 9, 10]);
        assert_eq!(got, [2, -1, -1, 3]);
    }

    #[test]
    fn deletion_spans_start() {
        let got = run(&[(3, -4, b"A")], 20, 5, 0, 5, &[5, 7, 8]);
        assert_eq!(got, [-1, -1, 0]);
    }

    #[test]
    fn snp_and_deletion_same_pos() {
        let got = run(&[(7, 0, b"T"), (7, -2, b"A")], 20, 5, 0, 5, &[7, 8]);
        assert_eq!(got, [2, 3]);
    }

    #[test]
    fn shift_cuts_allele_start() {
        assert_eq!(run(&[(5, 2, b"ATT")], 20, 5, 1, 4, &[5, 6]), [-1, 2]);
    }

    #[test]
    fn padding() {
        let got = run(&[], 8, -2, 0, 12, &[-2, 0, 7, 8]);
        assert_eq!(got, [-1, 2, 9, -1]);
    }

    #[test]
    fn unsorted_duplicates_nulls() {
        let got = run(&[], 20, 5, 0, 5, &[8, -1, 6, 8]);
        assert_eq!(got, [3, -1, 1, 3]);
    }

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

    #[test]
    fn landmarks_match_annotated_bytes() {
        let mut rng = Rng(0x001A_4D3A);
        let (mut n_lead, mut n_tail, mut n_cut, mut n_ins, mut n_deleted) = (0, 0, 0, 0, 0);
        for case in 0..2000 {
            let len = rng.range(1, 101);
            let contig: Vec<u8> = (0..len)
                .map(|_| b"ACGTN"[rng.range(0, 5) as usize])
                .collect();
            let start = rng.range(-10, len);
            let shift = rng.range(0, 21);
            let length = rng.range(0, 121) as usize;

            // The first byte of every allele is `a`, later bytes are `b`, so the
            // output tells whether an allele kept its first base.
            let mut calls: Vec<(i64, i64, Vec<u8>)> = Vec::new();
            for _ in 0..rng.range(0, 13) {
                let pos = match calls.last() {
                    Some(c) if rng.range(0, 4) == 0 => c.0,
                    _ => rng.range(0, len),
                };
                let (ilen, alt_len) = match rng.range(0, 3) {
                    0 => (0, 1),
                    1 => {
                        let k = rng.range(1, 11);
                        (k, k + 1)
                    }
                    _ => (-rng.range(1, 11), 1),
                };
                let mut alt = vec![b'b'; alt_len as usize];
                alt[0] = b'a';
                calls.push((pos, ilen, alt));
            }
            calls.sort_by_key(|c| c.0);
            let provide = |v: usize| {
                let (p, d, ref a) = calls[v];
                (p, d, Cow::Borrowed(a.as_slice()), v as i32)
            };

            // Every coordinate around the contig, shuffled (Fisher-Yates).
            let mut landmarks: Vec<i32> = (-3..len as i32 + 3).collect();
            for i in (1..landmarks.len()).rev() {
                landmarks.swap(i, rng.range(0, i as i64 + 1) as usize);
            }
            let sorted = sort_landmarks(ArrayView1::from(landmarks.as_slice()));

            macro_rules! reconstruct {
                ($sink:expr) => {
                    reconstruct_haplotype_core(
                        calls.len(),
                        provide,
                        shift,
                        len,
                        start,
                        length as i64,
                        None,
                        $sink,
                    )
                };
            }
            macro_rules! byte_sink {
                ($out:expr, $v_idxs:expr, $ref_pos:expr) => {
                    ByteSink::new(
                        ArrayViewMut1::from($out.as_mut_slice()),
                        ArrayView1::from(contig.as_slice()),
                        PAD,
                        $v_idxs,
                        $ref_pos,
                    )
                };
            }

            let mut want = vec![0u8; length];
            let mut v_idxs = vec![0i32; length];
            let mut ref_pos = vec![0i32; length];
            reconstruct!(&mut byte_sink!(
                want,
                Some(ArrayViewMut1::from(v_idxs.as_mut_slice())),
                Some(ArrayViewMut1::from(ref_pos.as_mut_slice()))
            ));

            let oracle: Vec<i32> = landmarks
                .iter()
                .map(|&g| {
                    if g < 0 || i64::from(g) >= len {
                        return -1;
                    }
                    let mut hits = (0..length)
                        .filter(|&i| ref_pos[i] == g && (v_idxs[i] == -1 || want[i] == b'a'));
                    let hit = hits.next().map_or(-1, |i| i as i32);
                    assert_eq!(hits.next(), None, "case {case}: two bases for {g}");
                    hit
                })
                .collect();
            let context = format!(
                "case {case}: len={len} start={start} length={length} shift={shift} calls={calls:?}"
            );

            let mut out = vec![0u8; length];
            let mut pos = vec![0i32; landmarks.len()];
            let mut sink = LandmarkSink::new(byte_sink!(out, None, None), &sorted, &mut pos);
            reconstruct!(&mut sink);
            assert_eq!(pos, oracle, "byte sink, {context}");
            assert_eq!(out, want, "bytes, {context}");

            let mut plain = SegmentSink::new(7);
            reconstruct!(&mut plain);
            let mut seg_pos = vec![0i32; landmarks.len()];
            let mut sink = LandmarkSink::new(SegmentSink::new(7), &sorted, &mut seg_pos);
            reconstruct!(&mut sink);
            let wrapped = sink.into_inner();
            assert_eq!(seg_pos, oracle, "segment sink, {context}");
            assert_eq!(wrapped.seg_out, plain.seg_out, "{context}");
            assert_eq!(wrapped.seg_len, plain.seg_len, "{context}");
            assert_eq!(wrapped.seg_kind, plain.seg_kind, "{context}");
            assert_eq!(wrapped.seg_src, plain.seg_src, "{context}");
            assert_eq!(wrapped.alt_pool, plain.alt_pool, "{context}");

            n_lead += (start < 0 && length > 0) as usize;
            n_tail += (ref_pos.last() == Some(&i32::MAX)) as usize;
            n_cut += (0..length).any(|i| want[i] == b'b' && (i == 0 || v_idxs[i - 1] != v_idxs[i]))
                as usize;
            n_ins += want.windows(2).any(|w| w == b"ab") as usize;
            n_deleted += (0..len as i32).any(|g| {
                let before = ref_pos.iter().any(|&p| (0..g).contains(&p));
                let after = ref_pos.iter().any(|&p| p > g && p != i32::MAX);
                before && after && !ref_pos.contains(&g)
            }) as usize;
        }
        for (name, n) in [
            ("leading pad", n_lead),
            ("right pad", n_tail),
            ("cut allele", n_cut),
            ("insertion", n_ins),
            ("deleted base", n_deleted),
        ] {
            assert!(
                n > 50,
                "weak fuzz coverage: {name} in only {n} of 2000 cases"
            );
        }
    }
}
