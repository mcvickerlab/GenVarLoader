//! Decoder for the compact on-disk track encoding (dataset format 3).
//!
//! See `python/genvarloader/_dataset/_track_codec.py` for the layout. Columns
//! arrive as raw little-endian bytes plus an element width; the kernel is
//! monomorphised per width combination. 1- and 2-byte value columns decode
//! through a caller-built lookup table (exact by construction, and it covers
//! scaled integers and f16 alike); 4-byte value columns are raw f32.

use rayon::prelude::*;

/// Fixed-width little-endian unsigned element reader.
trait Width {
    const W: usize;
    const MAX: u32;
    /// # Safety
    /// `b` must hold at least `(i + 1) * W` bytes.
    unsafe fn read(b: &[u8], i: usize) -> u32;
}

struct W1;
struct W2;
struct W4;

impl Width for W1 {
    const W: usize = 1;
    const MAX: u32 = u8::MAX as u32;
    #[inline(always)]
    unsafe fn read(b: &[u8], i: usize) -> u32 {
        unsafe { *b.get_unchecked(i) as u32 }
    }
}

impl Width for W2 {
    const W: usize = 2;
    const MAX: u32 = u16::MAX as u32;
    #[inline(always)]
    unsafe fn read(b: &[u8], i: usize) -> u32 {
        unsafe {
            (b.as_ptr().add(2 * i) as *const u16)
                .read_unaligned()
                .to_le() as u32
        }
    }
}

impl Width for W4 {
    const W: usize = 4;
    const MAX: u32 = u32::MAX;
    #[inline(always)]
    unsafe fn read(b: &[u8], i: usize) -> u32 {
        unsafe {
            (b.as_ptr().add(4 * i) as *const u32)
                .read_unaligned()
                .to_le()
        }
    }
}

/// An unsigned integer column; entries equal to the width's max are sentinels
/// whose true value is looked up in `(exc_idx, exc_val)` (sorted by index).
pub struct IntColumn<'a> {
    pub bytes: &'a [u8],
    pub width: usize,
    pub exc_idx: &'a [i64],
    pub exc_val: &'a [i64],
}

/// A value column: 1/2-byte codes mapped through `lut`, or raw 4-byte f32.
pub struct ValueColumn<'a> {
    pub bytes: &'a [u8],
    pub width: usize,
    pub lut: &'a [f32],
}

#[inline(always)]
fn exception(col: &IntColumn, i: usize, raw: u32) -> i64 {
    match col.exc_idx.binary_search(&(i as i64)) {
        Ok(p) => col.exc_val[p],
        Err(_) => raw as i64,
    }
}

/// Decode one row. Safety: every index in `lo..lo + starts.len()` must be in
/// bounds for all three columns, and `lut` must cover every 1/2-byte code.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn decode_row<G: Width, L: Width, V: Width>(
    lo: usize,
    anchor: i64,
    gaps: &IntColumn,
    lengths: &IntColumn,
    values: &ValueColumn,
    clip: (i64, i64),
    starts: &mut [i32],
    ends: &mut [i32],
    vals: &mut [f32],
) {
    let mut prev_end = 0i64;
    for k in 0..starts.len() {
        let i = lo + k;
        let l = unsafe { L::read(lengths.bytes, i) };
        let l = if l == L::MAX {
            exception(lengths, i, l)
        } else {
            l as i64
        };
        // a row's first interval starts at its anchor; its stored gap belongs
        // to whatever precedes it in the shared stream and is ignored
        let s = if k == 0 {
            anchor
        } else {
            let g = unsafe { G::read(gaps.bytes, i) };
            let g = if g == G::MAX {
                exception(gaps, i, g)
            } else {
                g as i64
            };
            prev_end + g
        };
        let e = s + l;
        starts[k] = s.max(clip.0) as i32;
        ends[k] = e.min(clip.1) as i32;
        let code = unsafe { V::read(values.bytes, i) };
        vals[k] = if V::W == 4 {
            f32::from_bits(code)
        } else {
            unsafe { *values.lut.get_unchecked(code as usize) }
        };
        prev_end = e;
    }
}

type Job<'a> = (
    usize,
    i64,
    (i64, i64),
    &'a mut [i32],
    &'a mut [i32],
    &'a mut [f32],
);

fn run_jobs<G: Width, L: Width, V: Width>(
    jobs: Vec<Job>,
    gaps: &IntColumn,
    lengths: &IntColumn,
    values: &ValueColumn,
    parallel: bool,
) {
    // SAFETY: decode_rows validated column lengths and the lut size
    let run = |(lo, anchor, clip, s, e, v): Job| unsafe {
        decode_row::<G, L, V>(lo, anchor, gaps, lengths, values, clip, s, e, v)
    };
    if parallel {
        jobs.into_par_iter().for_each(run);
    } else {
        jobs.into_iter().for_each(run);
    }
}

fn dispatch_v<G: Width, L: Width>(
    jobs: Vec<Job>,
    g: &IntColumn,
    l: &IntColumn,
    v: &ValueColumn,
    par: bool,
) {
    match v.width {
        1 => run_jobs::<G, L, W1>(jobs, g, l, v, par),
        2 => run_jobs::<G, L, W2>(jobs, g, l, v, par),
        _ => run_jobs::<G, L, W4>(jobs, g, l, v, par),
    }
}

fn dispatch_l<G: Width>(jobs: Vec<Job>, g: &IntColumn, l: &IntColumn, v: &ValueColumn, par: bool) {
    match l.width {
        1 => dispatch_v::<G, W1>(jobs, g, l, v, par),
        2 => dispatch_v::<G, W2>(jobs, g, l, v, par),
        _ => dispatch_v::<G, W4>(jobs, g, l, v, par),
    }
}

/// Batches with at least this many intervals decode in parallel.
const PAR_MIN_INTERVALS: usize = 1 << 18;

/// Decode `rows` into packed `(starts, ends, values, out_offsets)`.
///
/// `row_ranges` is the track's flattened `(n_rows, 2)` `[lo, hi)` slices into
/// the interval stream. When `clip` is non-empty it holds one `[start, end)`
/// per requested row (flattened) and every decoded interval is clipped to it.
/// Returns `Err` on malformed inputs (bad widths, short columns, bad rows).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn decode_rows(
    rows: &[i64],
    row_ranges: &[i64],
    anchors: &[i32],
    gaps: &IntColumn,
    lengths: &IntColumn,
    values: &ValueColumn,
    clip: &[i32],
    parallel: bool,
) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>, Vec<i64>), String> {
    for (name, w) in [
        ("gaps", gaps.width),
        ("lengths", lengths.width),
        ("values", values.width),
    ] {
        if !matches!(w, 1 | 2 | 4) {
            return Err(format!("unsupported {name} width {w}"));
        }
    }
    if values.width < 4 && values.lut.len() < 1 << (8 * values.width) {
        return Err("value lookup table too short".into());
    }
    if gaps.exc_idx.len() != gaps.exc_val.len() || lengths.exc_idx.len() != lengths.exc_val.len() {
        return Err("exception index/value lengths differ".into());
    }
    if !clip.is_empty() && clip.len() != 2 * rows.len() {
        return Err("clip must hold one [start, end) per row".into());
    }
    let n_rows = row_ranges.len() / 2;
    if anchors.len() < n_rows {
        return Err("anchors shorter than rows".into());
    }
    let n_itv = (gaps.bytes.len() / gaps.width)
        .min(lengths.bytes.len() / lengths.width)
        .min(values.bytes.len() / values.width) as i64;

    let mut out_off = Vec::with_capacity(rows.len() + 1);
    out_off.push(0i64);
    let mut total = 0i64;
    for &r in rows {
        if r < 0 || r as usize >= n_rows {
            return Err(format!("row {r} out of bounds for {n_rows} rows"));
        }
        let r = r as usize;
        let (lo, hi) = (row_ranges[2 * r], row_ranges[2 * r + 1]);
        if lo < 0 || hi < lo || hi > n_itv {
            return Err(format!("corrupt row range at row {r}"));
        }
        total += hi - lo;
        out_off.push(total);
    }
    let total = total as usize;
    let mut starts = vec![0i32; total];
    let mut ends = vec![0i32; total];
    let mut vals = vec![0f32; total];

    let mut jobs: Vec<Job> = Vec::with_capacity(rows.len());
    {
        let (mut s_rest, mut e_rest, mut v_rest) = (&mut starts[..], &mut ends[..], &mut vals[..]);
        for (j, &r) in rows.iter().enumerate() {
            let n = (out_off[j + 1] - out_off[j]) as usize;
            let (s, sr) = s_rest.split_at_mut(n);
            let (e, er) = e_rest.split_at_mut(n);
            let (v, vr) = v_rest.split_at_mut(n);
            s_rest = sr;
            e_rest = er;
            v_rest = vr;
            if n > 0 {
                let r = r as usize;
                let c = if clip.is_empty() {
                    (i64::MIN, i64::MAX)
                } else {
                    (clip[2 * j] as i64, clip[2 * j + 1] as i64)
                };
                jobs.push((row_ranges[2 * r] as usize, anchors[r] as i64, c, s, e, v));
            }
        }
    }
    let par = parallel && total >= PAR_MIN_INTERVALS;
    match gaps.width {
        1 => dispatch_l::<W1>(jobs, gaps, lengths, values, par),
        2 => dispatch_l::<W2>(jobs, gaps, lengths, values, par),
        _ => dispatch_l::<W4>(jobs, gaps, lengths, values, par),
    }
    Ok((starts, ends, vals, out_off))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col<'a>(b: &'a [u8], exc_idx: &'a [i64], exc_val: &'a [i64]) -> IntColumn<'a> {
        IntColumn {
            bytes: b,
            width: 1,
            exc_idx,
            exc_val,
        }
    }

    #[test]
    fn decodes_rows_with_exceptions() {
        // row 0: [10,20) [25, 25+300) ; row 1: empty ; row 2: [5,6)
        let ranges = [0i64, 2, 2, 2, 2, 3];
        let anchors = [10i32, 0, 5];
        let gap_bytes = [0u8, 5, 0];
        let len_bytes = [10u8, 255, 1];
        let lut: Vec<f32> = (0..256).map(|q| q as f32 / 10.0).collect();
        let vb = [1u8, 2, 3];
        let values = ValueColumn {
            bytes: &vb,
            width: 1,
            lut: &lut,
        };
        let (g, l) = (col(&gap_bytes, &[], &[]), col(&len_bytes, &[1], &[300]));
        let (s, e, v, off) =
            decode_rows(&[2, 1, 0], &ranges, &anchors, &g, &l, &values, &[], false).unwrap();
        assert_eq!(off, vec![0, 1, 1, 3]);
        assert_eq!(s, vec![5, 10, 25]);
        assert_eq!(e, vec![6, 20, 325]);
        assert_eq!(v, vec![0.3, 0.1, 0.2]);
        assert!(decode_rows(&[3], &ranges, &anchors, &g, &l, &values, &[], false).is_err());
    }

    #[test]
    fn shared_stream_rows_ignore_leading_gap_and_clip() {
        // stream: [0,10) [12,20) [20,30); row 0 = [0,3), row 1 = [1,3) anchored at 12
        let ranges = [0i64, 3, 1, 3];
        let anchors = [0i32, 12];
        let gb = [0u8, 2, 0];
        let lb = [10u8, 8, 10];
        let lut: Vec<f32> = (0..256).map(|q| q as f32).collect();
        let vb = [1u8, 2, 3];
        let values = ValueColumn {
            bytes: &vb,
            width: 1,
            lut: &lut,
        };
        let (g, l) = (col(&gb, &[], &[]), col(&lb, &[], &[]));
        let (s, e, v, off) = decode_rows(
            &[1, 0],
            &ranges,
            &anchors,
            &g,
            &l,
            &values,
            &[15, 25, 5, 100],
            false,
        )
        .unwrap();
        assert_eq!(off, vec![0, 2, 5]);
        assert_eq!(s, vec![15, 20, 5, 12, 20]);
        assert_eq!(e, vec![20, 25, 10, 20, 30]);
        assert_eq!(v, vec![2.0, 3.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn rejects_bad_inputs() {
        let ranges = [0i64, 2];
        let anchors = [0i32];
        let one = [0u8];
        let two = [0u8, 0];
        let lut = vec![0f32; 256];
        let ok = col(&two, &[], &[]);
        let short = col(&one, &[], &[]);
        let v = ValueColumn {
            bytes: &two,
            width: 1,
            lut: &lut,
        };
        assert!(decode_rows(&[0], &ranges, &anchors, &short, &ok, &v, &[], false).is_err());
        let small_lut = ValueColumn {
            bytes: &two,
            width: 1,
            lut: &lut[..10],
        };
        assert!(decode_rows(&[0], &ranges, &anchors, &ok, &ok, &small_lut, &[], false).is_err());
        assert!(decode_rows(&[0], &ranges, &anchors, &ok, &ok, &v, &[0], false).is_err());
        assert!(decode_rows(&[0], &ranges, &anchors, &ok, &ok, &v, &[], true).is_ok());
    }
}
