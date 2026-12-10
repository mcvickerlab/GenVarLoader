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
    starts: &mut [i32],
    ends: &mut [i32],
    vals: &mut [f32],
) {
    let mut prev_end = anchor;
    for k in 0..starts.len() {
        let i = lo + k;
        let g = unsafe { G::read(gaps.bytes, i) };
        let g = if g == G::MAX {
            exception(gaps, i, g)
        } else {
            g as i64
        };
        let l = unsafe { L::read(lengths.bytes, i) };
        let l = if l == L::MAX {
            exception(lengths, i, l)
        } else {
            l as i64
        };
        // the first interval's gap is stored as 0 so it starts at the anchor
        let s = prev_end + g;
        let e = s + l;
        starts[k] = s as i32;
        ends[k] = e as i32;
        let code = unsafe { V::read(values.bytes, i) };
        vals[k] = if V::W == 4 {
            f32::from_bits(code)
        } else {
            unsafe { *values.lut.get_unchecked(code as usize) }
        };
        prev_end = e;
    }
}

type Job<'a> = (usize, i64, &'a mut [i32], &'a mut [i32], &'a mut [f32]);

fn run_jobs<G: Width, L: Width, V: Width>(
    jobs: Vec<Job>,
    gaps: &IntColumn,
    lengths: &IntColumn,
    values: &ValueColumn,
    parallel: bool,
) {
    // SAFETY: decode_rows validated column lengths and the lut size
    let run = |(lo, anchor, s, e, v): Job| unsafe {
        decode_row::<G, L, V>(lo, anchor, gaps, lengths, values, s, e, v)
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
/// Returns `Err` on malformed inputs (bad widths, short columns, row out of bounds).
#[allow(clippy::type_complexity)]
pub fn decode_rows(
    rows: &[i64],
    offsets: &[i64],
    anchors: &[i32],
    gaps: &IntColumn,
    lengths: &IntColumn,
    values: &ValueColumn,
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
    let n_rows = offsets.len().saturating_sub(1);
    let n_itv = offsets.last().copied().unwrap_or(0);
    if n_itv < 0
        || anchors.len() < n_rows
        || gaps.bytes.len() < n_itv as usize * gaps.width
        || lengths.bytes.len() < n_itv as usize * lengths.width
        || values.bytes.len() < n_itv as usize * values.width
        || gaps.exc_idx.len() != gaps.exc_val.len()
        || lengths.exc_idx.len() != lengths.exc_val.len()
    {
        return Err("encoded track columns are inconsistent with offsets".into());
    }

    let mut out_off = Vec::with_capacity(rows.len() + 1);
    out_off.push(0i64);
    let mut total = 0i64;
    for &r in rows {
        if r < 0 || r as usize >= n_rows {
            return Err(format!("row {r} out of bounds for {n_rows} rows"));
        }
        let r = r as usize;
        let (lo, hi) = (offsets[r], offsets[r + 1]);
        if lo < 0 || hi < lo || hi > n_itv {
            return Err(format!("corrupt offsets at row {r}"));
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
                jobs.push((offsets[r] as usize, anchors[r] as i64, s, e, v));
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

    #[test]
    fn decodes_rows_with_exceptions() {
        // row 0: [10,20) [25, 25+300) ; row 1: empty ; row 2: [5,6)
        let offsets = [0i64, 2, 2, 3];
        let anchors = [10i32, 0, 5];
        let gap_bytes = [0u8, 5, 0];
        let len_bytes = [10u8, 255, 1];
        let gaps = IntColumn {
            bytes: &gap_bytes,
            width: 1,
            exc_idx: &[],
            exc_val: &[],
        };
        let lengths = IntColumn {
            bytes: &len_bytes,
            width: 1,
            exc_idx: &[1],
            exc_val: &[300],
        };
        let lut: Vec<f32> = (0..256).map(|q| q as f32 / 10.0).collect();
        let vb = [1u8, 2, 3];
        let values = ValueColumn {
            bytes: &vb,
            width: 1,
            lut: &lut,
        };
        let (s, e, v, off) = decode_rows(
            &[2, 1, 0],
            &offsets,
            &anchors,
            &gaps,
            &lengths,
            &values,
            false,
        )
        .unwrap();
        assert_eq!(off, vec![0, 1, 1, 3]);
        assert_eq!(s, vec![5, 10, 25]);
        assert_eq!(e, vec![6, 20, 325]);
        assert_eq!(v, vec![0.3, 0.1, 0.2]);
        assert!(decode_rows(&[3], &offsets, &anchors, &gaps, &lengths, &values, false).is_err());
    }

    #[test]
    fn rejects_short_columns_and_lut() {
        let offsets = [0i64, 2];
        let anchors = [0i32];
        let one = [0u8];
        let two = [0u8, 0];
        let lut = vec![0f32; 256];
        let ok = IntColumn {
            bytes: &two,
            width: 1,
            exc_idx: &[],
            exc_val: &[],
        };
        let short = IntColumn {
            bytes: &one,
            width: 1,
            exc_idx: &[],
            exc_val: &[],
        };
        let v = ValueColumn {
            bytes: &two,
            width: 1,
            lut: &lut,
        };
        assert!(decode_rows(&[0], &offsets, &anchors, &short, &ok, &v, false).is_err());
        let small_lut = ValueColumn {
            bytes: &two,
            width: 1,
            lut: &lut[..10],
        };
        assert!(decode_rows(&[0], &offsets, &anchors, &ok, &ok, &small_lut, false).is_err());
        assert!(decode_rows(&[0], &offsets, &anchors, &ok, &ok, &v, true).is_ok());
    }
}
