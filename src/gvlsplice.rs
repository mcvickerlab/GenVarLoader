//! Rust-native, SVAR3-style block-compressed & streaming `.gvlsplice` v2 codec.
//!
//! Layout on disk (directory `<name>.gvlsplice`):
//! - `meta.json`: format header, `SpliceMetadata`, contig/sample/channel tables.
//! - `blocks.bin`: concatenated zstd-compressed blocks (streamed on write, `mmap`'d on read).
//! - For `kind == "deltas"`:
//!   - `contig_blocks.bin`: `u64[n_contigs + 1]` block offset per contig.
//!   - `delta_blocks.bin`: flat 32-byte `DeltaBlockIdx` entries (`first_pos`, `last_pos`,
//!     `n_rows`, `flags`, `byte_offset`, `byte_len`).
//! - For `kind == "sites"` or `"junctions"`:
//!   - `region_index.bin`: flat 12-byte `(contig_idx: i32, start: i32, end: i32)` entries.
//!   - `cell_index.bin`: flat 20-byte `(byte_offset: u64, byte_len: u32, elem_len: u32, flags: u32)` entries.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyFileNotFoundError, PyIOError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

const FLAG_PACKED_EV_COND: u32 = 1 << 0;
const FLAG_HAS_DONOR_POS: u32 = 1 << 1;
const FLAG_HAS_ACCEPTOR_POS: u32 = 1 << 2;
const FLAG_HAS_REF_SCORE: u32 = 1 << 3;
const FLAG_HAS_ALT_SCORE: u32 = 1 << 4;

const CELL_FLAG_SPARSE_ZERO: u32 = 1 << 0;
const CELL_FLAG_EXPLICIT_POS: u32 = 1 << 1;

// ---------------------------------------------------------------------------
// Low-level varint + byte-shuffle primitives
// ---------------------------------------------------------------------------

#[inline(always)]
fn zigzag_encode(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline(always)]
fn zigzag_decode(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

#[inline(always)]
fn push_uvarint(buf: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

#[inline(always)]
fn read_uvarint(src: &[u8], cur: &mut usize) -> Result<u32, String> {
    let mut result: u32 = 0;
    let mut shift: u32 = 0;
    loop {
        if *cur >= src.len() {
            return Err("unexpected EOF while decoding uvarint".to_string());
        }
        let b = src[*cur];
        *cur += 1;
        result |= ((b & 0x7F) as u32) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 35 {
            return Err("corrupt uvarint overflow".to_string());
        }
    }
}

/// Byte-shuffle (transpose) `f32` slice into 4 byte planes for higher zstd ratio.
#[inline]
fn shuffle_f32_into(vals: &[f32], out: &mut Vec<u8>) {
    let n = vals.len();
    let base = out.len();
    out.resize(base + n * 4, 0);
    let dst = &mut out[base..];
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    for (i, &v) in vals.iter().enumerate() {
        let b = v.to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
    }
}

/// Unshuffle 4 byte planes back into `f32` values.
#[inline]
fn unshuffle_f32_from(
    src: &[u8],
    cur: &mut usize,
    n: usize,
    out: &mut Vec<f32>,
) -> Result<(), String> {
    let need = n * 4;
    if *cur + need > src.len() {
        return Err("unexpected EOF while unshuffling f32".to_string());
    }
    let slice = &src[*cur..*cur + need];
    *cur += need;
    let p0 = &slice[0..n];
    let p1 = &slice[n..2 * n];
    let p2 = &slice[2 * n..3 * n];
    let p3 = &slice[3 * n..4 * n];
    out.reserve(n);
    for i in 0..n {
        out.push(f32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Index record structs (fixed-size LE binary serialization)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct DeltaBlockIdx {
    first_pos: i32,
    last_pos: i32,
    n_rows: u32,
    flags: u32,
    byte_offset: u64,
    byte_len: u32,
}

const DELTA_BLOCK_IDX_BYTES: usize = 28;

impl DeltaBlockIdx {
    fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.first_pos.to_le_bytes());
        out.extend_from_slice(&self.last_pos.to_le_bytes());
        out.extend_from_slice(&self.n_rows.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.byte_offset.to_le_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
    }

    #[inline(always)]
    fn read_le(buf: &[u8], idx: usize) -> Self {
        let off = idx * DELTA_BLOCK_IDX_BYTES;
        Self {
            first_pos: i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()),
            last_pos: i32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()),
            n_rows: u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
            flags: u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
            byte_offset: u64::from_le_bytes(buf[off + 16..off + 24].try_into().unwrap()),
            byte_len: u32::from_le_bytes(buf[off + 24..off + 28].try_into().unwrap()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CellIdx {
    byte_offset: u64,
    byte_len: u32,
    elem_len: u32,
    flags: u32,
}

const CELL_IDX_BYTES: usize = 20;

impl CellIdx {
    fn write_le(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.byte_offset.to_le_bytes());
        out.extend_from_slice(&self.byte_len.to_le_bytes());
        out.extend_from_slice(&self.elem_len.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
    }

    #[inline(always)]
    fn read_le(buf: &[u8], idx: usize) -> Self {
        let off = idx * CELL_IDX_BYTES;
        Self {
            byte_offset: u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()),
            byte_len: u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap()),
            elem_len: u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap()),
            flags: u32::from_le_bytes(buf[off + 16..off + 20].try_into().unwrap()),
        }
    }
}

fn mmap_file(path: &Path) -> PyResult<Option<Mmap>> {
    let f = File::open(path).map_err(|e| PyIOError::new_err(format!("{path:?}: {e}")))?;
    let meta = f
        .metadata()
        .map_err(|e| PyIOError::new_err(format!("{path:?}: {e}")))?;
    if meta.len() == 0 {
        return Ok(None);
    }
    let mm =
        unsafe { Mmap::map(&f) }.map_err(|e| PyIOError::new_err(format!("mmap {path:?}: {e}")))?;
    Ok(Some(mm))
}

#[inline]
fn is_identity_conds(cond_idxs: &[usize], stored_n_cond: usize) -> bool {
    cond_idxs.len() == stored_n_cond && cond_idxs.iter().enumerate().all(|(i, &c)| i == c)
}

#[inline]
fn decompress_into(
    dec: &mut zstd::bulk::Decompressor<'_>,
    compressed: &[u8],
    out: &mut Vec<u8>,
    fallback_max: usize,
) -> Result<(), String> {
    let cap = match zstd::zstd_safe::get_frame_content_size(compressed) {
        Ok(Some(sz)) => sz as usize,
        _ => fallback_max,
    };
    if out.len() < cap {
        out.resize(cap, 0);
    }
    let n = dec
        .decompress_to_buffer(compressed, &mut out[..cap])
        .map_err(|e| format!("zstd decompress: {e}"))?;
    out.truncate(n);
    Ok(())
}

// ---------------------------------------------------------------------------
// Delta block encode / decode
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn encode_delta_block(
    pos: &[i32],
    dp: &[i32],
    ds: &[f32],
    ev: &[i8],
    ci: &[i16],
    donor_pos: Option<&[i32]>,
    acceptor_pos: Option<&[i32]>,
    ref_score: Option<&[f32]>,
    alt_score: Option<&[f32]>,
    comp: &mut zstd::bulk::Compressor<'_>,
    raw_buf: &mut Vec<u8>,
) -> Result<(Vec<u8>, u32), String> {
    let n = pos.len();
    raw_buf.clear();
    let mut flags: u32 = 0;

    let can_pack_ev_cond =
        ci.iter().all(|&c| (0..32).contains(&c)) && ev.iter().all(|&e| (0..8).contains(&e));
    if can_pack_ev_cond {
        flags |= FLAG_PACKED_EV_COND;
    }
    if donor_pos.is_some() {
        flags |= FLAG_HAS_DONOR_POS;
    }
    if acceptor_pos.is_some() {
        flags |= FLAG_HAS_ACCEPTOR_POS;
    }
    if ref_score.is_some() {
        flags |= FLAG_HAS_REF_SCORE;
    }
    if alt_score.is_some() {
        flags |= FLAG_HAS_ALT_SCORE;
    }

    // 1. pos: first i32 LE + monotonic deltas as uvarint
    if n > 0 {
        raw_buf.extend_from_slice(&pos[0].to_le_bytes());
        let mut prev = pos[0];
        for &p in &pos[1..] {
            let diff = p.wrapping_sub(prev) as u32;
            push_uvarint(raw_buf, diff);
            prev = p;
        }
    }

    // 2. delta_pos: zigzag uvarint
    for &d in dp {
        push_uvarint(raw_buf, zigzag_encode(d));
    }

    // 3. ev + ci
    if can_pack_ev_cond {
        raw_buf.reserve(n);
        for i in 0..n {
            let packed = ((ev[i] as u8) & 0x07) | (((ci[i] as u8) & 0x1F) << 3);
            raw_buf.push(packed);
        }
    } else {
        raw_buf.reserve(n * 3);
        for &e in ev {
            raw_buf.push(e as u8);
        }
        for &c in ci {
            raw_buf.extend_from_slice(&c.to_le_bytes());
        }
    }

    // 4. delta_score: byte-shuffled f32
    shuffle_f32_into(ds, raw_buf);

    // 5. optional columns
    if let Some(d_arr) = donor_pos {
        for i in 0..n {
            let d = d_arr[i];
            let enc = if d < 0 {
                0u32
            } else {
                zigzag_encode(d.wrapping_sub(pos[i])).wrapping_add(1)
            };
            push_uvarint(raw_buf, enc);
        }
    }
    if let Some(a_arr) = acceptor_pos {
        for i in 0..n {
            let a = a_arr[i];
            let enc = if a < 0 {
                0u32
            } else {
                zigzag_encode(a.wrapping_sub(pos[i])).wrapping_add(1)
            };
            push_uvarint(raw_buf, enc);
        }
    }
    if let Some(rs) = ref_score {
        shuffle_f32_into(rs, raw_buf);
    }
    if let Some(as_) = alt_score {
        shuffle_f32_into(as_, raw_buf);
    }

    let compressed = comp
        .compress(raw_buf)
        .map_err(|e| format!("zstd compress: {e}"))?;
    Ok((compressed, flags))
}

struct DecodedDeltaBlock {
    pos: Vec<i32>,
    dp: Vec<i32>,
    ds: Vec<f32>,
    ev: Vec<i8>,
    ci: Vec<i16>,
    donor_pos: Option<Vec<i32>>,
    acceptor_pos: Option<Vec<i32>>,
    ref_score: Option<Vec<f32>>,
    alt_score: Option<Vec<f32>>,
}

fn decode_delta_block(
    compressed: &[u8],
    n: usize,
    flags: u32,
    dec: &mut zstd::bulk::Decompressor<'_>,
    raw: &mut Vec<u8>,
) -> Result<DecodedDeltaBlock, String> {
    decompress_into(dec, compressed, raw, n * 36 + 256)?;
    let mut cur = 0usize;

    let mut pos = Vec::with_capacity(n);
    if n > 0 {
        if raw.len() < 4 {
            return Err("corrupt delta block: truncated pos[0]".to_string());
        }
        let mut p = i32::from_le_bytes(raw[0..4].try_into().unwrap());
        cur = 4;
        pos.push(p);
        for _ in 1..n {
            let diff = read_uvarint(raw, &mut cur)?;
            p = p.wrapping_add(diff as i32);
            pos.push(p);
        }
    }

    let mut dp = Vec::with_capacity(n);
    for _ in 0..n {
        let z = read_uvarint(raw, &mut cur)?;
        dp.push(zigzag_decode(z));
    }

    let mut ev = Vec::with_capacity(n);
    let mut ci = Vec::with_capacity(n);
    if (flags & FLAG_PACKED_EV_COND) != 0 {
        if cur + n > raw.len() {
            return Err("corrupt delta block: truncated packed ev/cond".to_string());
        }
        for &b in &raw[cur..cur + n] {
            ev.push((b & 0x07) as i8);
            ci.push(((b >> 3) & 0x1F) as i16);
        }
        cur += n;
    } else {
        if cur + n * 3 > raw.len() {
            return Err("corrupt delta block: truncated unpacked ev/cond".to_string());
        }
        for &b in &raw[cur..cur + n] {
            ev.push(b as i8);
        }
        cur += n;
        for i in 0..n {
            let c = i16::from_le_bytes(raw[cur + i * 2..cur + i * 2 + 2].try_into().unwrap());
            ci.push(c);
        }
        cur += n * 2;
    }

    let mut ds = Vec::with_capacity(n);
    unshuffle_f32_from(raw, &mut cur, n, &mut ds)?;

    let donor_pos = if (flags & FLAG_HAS_DONOR_POS) != 0 {
        let mut out = Vec::with_capacity(n);
        for &p in &pos {
            let enc = read_uvarint(raw, &mut cur)?;
            out.push(if enc == 0 {
                -1
            } else {
                p.wrapping_add(zigzag_decode(enc - 1))
            });
        }
        Some(out)
    } else {
        None
    };

    let acceptor_pos = if (flags & FLAG_HAS_ACCEPTOR_POS) != 0 {
        let mut out = Vec::with_capacity(n);
        for &p in &pos {
            let enc = read_uvarint(raw, &mut cur)?;
            out.push(if enc == 0 {
                -1
            } else {
                p.wrapping_add(zigzag_decode(enc - 1))
            });
        }
        Some(out)
    } else {
        None
    };

    let ref_score = if (flags & FLAG_HAS_REF_SCORE) != 0 {
        let mut out = Vec::with_capacity(n);
        unshuffle_f32_from(raw, &mut cur, n, &mut out)?;
        Some(out)
    } else {
        None
    };

    let alt_score = if (flags & FLAG_HAS_ALT_SCORE) != 0 {
        let mut out = Vec::with_capacity(n);
        unshuffle_f32_from(raw, &mut cur, n, &mut out)?;
        Some(out)
    } else {
        None
    };

    Ok(DecodedDeltaBlock {
        pos,
        dp,
        ds,
        ev,
        ci,
        donor_pos,
        acceptor_pos,
        ref_score,
        alt_score,
    })
}

// ---------------------------------------------------------------------------
// Site & Junction cell encode / decode
// ---------------------------------------------------------------------------

fn encode_site_cell(
    seq_len: usize,
    n_cond: usize,
    channels: &[&[f32]], // each len = n_cond * seq_len
    positions: Option<&[i32]>,
    min_score: Option<f32>,
    comp: &mut zstd::bulk::Compressor<'_>,
    raw_buf: &mut Vec<u8>,
) -> Result<(Vec<u8>, u32), String> {
    raw_buf.clear();
    let n_ch = channels.len();
    if seq_len == 0 || n_ch == 0 {
        let flags = if positions.is_some() {
            CELL_FLAG_EXPLICIT_POS
        } else {
            0
        };
        return Ok((Vec::new(), flags));
    }

    if let Some(pos_slice) = positions {
        // Explicit sparse positions
        let flags = CELL_FLAG_EXPLICIT_POS;
        raw_buf.extend_from_slice(&(pos_slice.len() as u32).to_le_bytes());
        if !pos_slice.is_empty() {
            raw_buf.extend_from_slice(&pos_slice[0].to_le_bytes());
            let mut prev = pos_slice[0];
            for &p in &pos_slice[1..] {
                push_uvarint(raw_buf, zigzag_encode(p.wrapping_sub(prev)));
                prev = p;
            }
        }
        for ch in channels {
            shuffle_f32_into(ch, raw_buf);
        }
        let compressed = comp
            .compress(raw_buf)
            .map_err(|e| format!("zstd compress sparse site cell: {e}"))?;
        return Ok((compressed, flags));
    }

    // Dense site cell: count non-zero (or >= min_score) positions across all channels & conditions
    let thresh = min_score.unwrap_or(0.0);
    let mut active_pos: Vec<u32> = Vec::new();
    for pos in 0..seq_len {
        let mut keep = false;
        'outer: for ch in channels {
            for c in 0..n_cond {
                let v = ch[c * seq_len + pos];
                if !v.is_finite()
                    || (min_score.is_none() && v != 0.0)
                    || (min_score.is_some() && v.abs() >= thresh)
                {
                    keep = true;
                    break 'outer;
                }
            }
        }
        if keep {
            active_pos.push(pos as u32);
        }
    }

    // Use sparse zero-suppressed lossless encoding when <= 25% of positions are active
    if active_pos.len() * 4 <= seq_len {
        let flags = CELL_FLAG_SPARSE_ZERO;
        let nnz = active_pos.len();
        raw_buf.extend_from_slice(&(nnz as u32).to_le_bytes());
        if nnz > 0 {
            raw_buf.extend_from_slice(&active_pos[0].to_le_bytes());
            let mut prev = active_pos[0];
            for &p in &active_pos[1..] {
                push_uvarint(raw_buf, p - prev);
                prev = p;
            }
            let mut tmp_vals: Vec<f32> = Vec::with_capacity(nnz);
            for ch in channels {
                for c in 0..n_cond {
                    tmp_vals.clear();
                    let row_off = c * seq_len;
                    for &p in &active_pos {
                        tmp_vals.push(ch[row_off + p as usize]);
                    }
                    shuffle_f32_into(&tmp_vals, raw_buf);
                }
            }
        }
        let compressed = comp
            .compress(raw_buf)
            .map_err(|e| format!("zstd compress zero-suppressed site cell: {e}"))?;
        Ok((compressed, flags))
    } else {
        let flags = 0u32;
        if let Some(t) = min_score {
            let mut tmp_vals: Vec<f32> = Vec::with_capacity(n_cond * seq_len);
            for ch in channels {
                tmp_vals.clear();
                for &v in *ch {
                    tmp_vals.push(if !v.is_finite() || v.abs() >= t {
                        v
                    } else {
                        0.0
                    });
                }
                shuffle_f32_into(&tmp_vals, raw_buf);
            }
        } else {
            for ch in channels {
                shuffle_f32_into(ch, raw_buf);
            }
        }
        let compressed = comp
            .compress(raw_buf)
            .map_err(|e| format!("zstd compress dense site cell: {e}"))?;
        Ok((compressed, flags))
    }
}

struct DecodedSiteCell {
    seq_len: usize,
    positions: Option<Vec<i32>>,
    channels: Vec<Vec<f32>>, // n_ch vecs, each length = out_n_cond * seq_len
}

#[allow(clippy::too_many_arguments)]
fn decode_site_cell(
    compressed: &[u8],
    seq_len: usize,
    flags: u32,
    n_ch: usize,
    stored_n_cond: usize,
    cond_idxs: &[usize],
    dec: &mut zstd::bulk::Decompressor<'_>,
    raw: &mut Vec<u8>,
) -> Result<DecodedSiteCell, String> {
    let out_n_cond = cond_idxs.len();
    if seq_len == 0 || n_ch == 0 {
        let channels = (0..n_ch).map(|_| Vec::new()).collect();
        let positions = if (flags & CELL_FLAG_EXPLICIT_POS) != 0 {
            Some(Vec::new())
        } else {
            None
        };
        return Ok(DecodedSiteCell {
            seq_len: 0,
            positions,
            channels,
        });
    }

    let max_raw = n_ch * stored_n_cond * seq_len * 4 + seq_len * 5 + 256;
    decompress_into(dec, compressed, raw, max_raw)?;
    let mut cur = 0usize;
    let id_conds = is_identity_conds(cond_idxs, stored_n_cond);

    if (flags & CELL_FLAG_EXPLICIT_POS) != 0 {
        let n_pos = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        cur = 4;
        let mut pos = Vec::with_capacity(n_pos);
        if n_pos > 0 {
            let mut p = i32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
            cur += 4;
            pos.push(p);
            for _ in 1..n_pos {
                let d = zigzag_decode(read_uvarint(raw, &mut cur)?);
                p = p.wrapping_add(d);
                pos.push(p);
            }
        }
        let mut channels = Vec::with_capacity(n_ch);
        let mut full_ch = Vec::with_capacity(stored_n_cond * n_pos);
        for _ in 0..n_ch {
            full_ch.clear();
            unshuffle_f32_from(raw, &mut cur, stored_n_cond * n_pos, &mut full_ch)?;
            let mut out = Vec::with_capacity(out_n_cond * n_pos);
            for &ci in cond_idxs {
                out.extend_from_slice(&full_ch[ci * n_pos..(ci + 1) * n_pos]);
            }
            channels.push(out);
        }
        return Ok(DecodedSiteCell {
            seq_len: n_pos,
            positions: Some(pos),
            channels,
        });
    }

    if (flags & CELL_FLAG_SPARSE_ZERO) != 0 {
        let nnz = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
        cur = 4;
        let mut active_pos = Vec::with_capacity(nnz);
        if nnz > 0 {
            let mut p = u32::from_le_bytes(raw[cur..cur + 4].try_into().unwrap());
            cur += 4;
            active_pos.push(p as usize);
            for _ in 1..nnz {
                let d = read_uvarint(raw, &mut cur)?;
                p += d;
                active_pos.push(p as usize);
            }
        }
        let mut channels: Vec<Vec<f32>> = (0..n_ch)
            .map(|_| vec![0.0f32; out_n_cond * seq_len])
            .collect();
        if nnz > 0 {
            let mut tmp = Vec::with_capacity(nnz);
            for ch_out in &mut channels {
                for c in 0..stored_n_cond {
                    tmp.clear();
                    unshuffle_f32_from(raw, &mut cur, nnz, &mut tmp)?;
                    for (out_ci, &req_c) in cond_idxs.iter().enumerate() {
                        if req_c == c {
                            let row = &mut ch_out[out_ci * seq_len..(out_ci + 1) * seq_len];
                            for (k, &pos) in active_pos.iter().enumerate() {
                                row[pos] = tmp[k];
                            }
                        }
                    }
                }
            }
        }
        Ok(DecodedSiteCell {
            seq_len,
            positions: None,
            channels,
        })
    } else {
        let mut channels = Vec::with_capacity(n_ch);
        if id_conds {
            for _ in 0..n_ch {
                let mut out = Vec::with_capacity(stored_n_cond * seq_len);
                unshuffle_f32_from(raw, &mut cur, stored_n_cond * seq_len, &mut out)?;
                channels.push(out);
            }
        } else {
            let mut full_ch = Vec::with_capacity(stored_n_cond * seq_len);
            for _ in 0..n_ch {
                full_ch.clear();
                unshuffle_f32_from(raw, &mut cur, stored_n_cond * seq_len, &mut full_ch)?;
                let mut out = Vec::with_capacity(out_n_cond * seq_len);
                for &ci in cond_idxs {
                    out.extend_from_slice(&full_ch[ci * seq_len..(ci + 1) * seq_len]);
                }
                channels.push(out);
            }
        }
        Ok(DecodedSiteCell {
            seq_len,
            positions: None,
            channels,
        })
    }
}

fn encode_junction_cell(
    starts: &[i32],
    ends: &[i32],
    scores: &[f32], // len = n_cond * n_edges
    comp: &mut zstd::bulk::Compressor<'_>,
    raw_buf: &mut Vec<u8>,
) -> Result<Vec<u8>, String> {
    let n = starts.len();
    raw_buf.clear();
    if n == 0 {
        return Ok(Vec::new());
    }
    raw_buf.extend_from_slice(&starts[0].to_le_bytes());
    let mut prev = starts[0];
    for &s in &starts[1..] {
        push_uvarint(raw_buf, zigzag_encode(s.wrapping_sub(prev)));
        prev = s;
    }
    for i in 0..n {
        push_uvarint(raw_buf, zigzag_encode(ends[i].wrapping_sub(starts[i])));
    }
    shuffle_f32_into(scores, raw_buf);
    comp.compress(raw_buf)
        .map_err(|e| format!("zstd compress junction cell: {e}"))
}

struct DecodedJunctionCell {
    starts: Vec<i32>,
    ends: Vec<i32>,
    scores: Vec<f32>,
}

fn decode_junction_cell(
    compressed: &[u8],
    n_edges: usize,
    stored_n_cond: usize,
    cond_idxs: &[usize],
    dec: &mut zstd::bulk::Decompressor<'_>,
    raw: &mut Vec<u8>,
) -> Result<DecodedJunctionCell, String> {
    let out_n_cond = cond_idxs.len();
    if n_edges == 0 {
        return Ok(DecodedJunctionCell {
            starts: Vec::new(),
            ends: Vec::new(),
            scores: Vec::new(),
        });
    }
    let max_raw = n_edges * (10 + stored_n_cond * 4) + 256;
    decompress_into(dec, compressed, raw, max_raw)?;
    let mut starts = Vec::with_capacity(n_edges);
    let mut s = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let mut cur = 4usize;
    starts.push(s);
    for _ in 1..n_edges {
        let d = zigzag_decode(read_uvarint(raw, &mut cur)?);
        s = s.wrapping_add(d);
        starts.push(s);
    }

    let mut ends = Vec::with_capacity(n_edges);
    for &st in &starts {
        let len = zigzag_decode(read_uvarint(raw, &mut cur)?);
        ends.push(st.wrapping_add(len));
    }

    let scores = if is_identity_conds(cond_idxs, stored_n_cond) {
        let mut out = Vec::with_capacity(stored_n_cond * n_edges);
        unshuffle_f32_from(raw, &mut cur, stored_n_cond * n_edges, &mut out)?;
        out
    } else {
        let mut full_scores = Vec::with_capacity(stored_n_cond * n_edges);
        unshuffle_f32_from(raw, &mut cur, stored_n_cond * n_edges, &mut full_scores)?;
        let mut out = Vec::with_capacity(out_n_cond * n_edges);
        for &ci in cond_idxs {
            out.extend_from_slice(&full_scores[ci * n_edges..(ci + 1) * n_edges]);
        }
        out
    };
    Ok(DecodedJunctionCell {
        starts,
        ends,
        scores,
    })
}

// ---------------------------------------------------------------------------
// PyO3 Streaming Writers
// ---------------------------------------------------------------------------

#[pyclass]
pub struct GvlSpliceDeltaWriter {
    dir: PathBuf,
    block_size: usize,
    comp: zstd::bulk::Compressor<'static>,
    blocks_file: Option<BufWriter<File>>,
    bytes_written: u64,
    contig_block_offsets: Vec<u64>,
    block_indices: Vec<DeltaBlockIdx>,
    raw_buf: Vec<u8>,
    finished: bool,
}

#[pymethods]
impl GvlSpliceDeltaWriter {
    #[new]
    #[pyo3(signature = (path, block_size=4096, zstd_level=3))]
    fn new(path: PathBuf, block_size: usize, zstd_level: i32) -> PyResult<Self> {
        if block_size == 0 {
            return Err(PyValueError::new_err("block_size must be >= 1"));
        }
        fs::create_dir_all(&path)
            .map_err(|e| PyIOError::new_err(format!("create_dir_all {path:?}: {e}")))?;
        let f = File::create(path.join("blocks.bin"))
            .map_err(|e| PyIOError::new_err(format!("create blocks.bin: {e}")))?;
        let comp = zstd::bulk::Compressor::new(zstd_level)
            .map_err(|e| PyIOError::new_err(format!("zstd compressor init: {e}")))?;
        Ok(Self {
            dir: path,
            block_size,
            comp,
            blocks_file: Some(BufWriter::with_capacity(256 * 1024, f)),
            bytes_written: 0,
            contig_block_offsets: vec![0u64],
            block_indices: Vec::new(),
            raw_buf: Vec::with_capacity(64 * 1024),
            finished: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (pos, dp, ds, ev, ci, donor_pos=None, acceptor_pos=None, ref_score=None, alt_score=None))]
    fn append_contig(
        &mut self,
        pos: PyReadonlyArray1<'_, i32>,
        dp: PyReadonlyArray1<'_, i32>,
        ds: PyReadonlyArray1<'_, f32>,
        ev: PyReadonlyArray1<'_, i8>,
        ci: PyReadonlyArray1<'_, i16>,
        donor_pos: Option<PyReadonlyArray1<'_, i32>>,
        acceptor_pos: Option<PyReadonlyArray1<'_, i32>>,
        ref_score: Option<PyReadonlyArray1<'_, f32>>,
        alt_score: Option<PyReadonlyArray1<'_, f32>>,
    ) -> PyResult<()> {
        if self.finished {
            return Err(PyValueError::new_err("writer already finished"));
        }
        let pos_s = pos.as_slice()?;
        let dp_s = dp.as_slice()?;
        let ds_s = ds.as_slice()?;
        let ev_s = ev.as_slice()?;
        let ci_s = ci.as_slice()?;
        let d_pos_s = donor_pos.as_ref().map(|a| a.as_slice()).transpose()?;
        let a_pos_s = acceptor_pos.as_ref().map(|a| a.as_slice()).transpose()?;
        let rs_s = ref_score.as_ref().map(|a| a.as_slice()).transpose()?;
        let as_s = alt_score.as_ref().map(|a| a.as_slice()).transpose()?;

        let n = pos_s.len();
        let writer = self
            .blocks_file
            .as_mut()
            .ok_or_else(|| PyIOError::new_err("blocks.bin not open"))?;

        let mut start = 0usize;
        while start < n {
            let end = (start + self.block_size).min(n);
            let (compressed, flags) = encode_delta_block(
                &pos_s[start..end],
                &dp_s[start..end],
                &ds_s[start..end],
                &ev_s[start..end],
                &ci_s[start..end],
                d_pos_s.map(|s| &s[start..end]),
                a_pos_s.map(|s| &s[start..end]),
                rs_s.map(|s| &s[start..end]),
                as_s.map(|s| &s[start..end]),
                &mut self.comp,
                &mut self.raw_buf,
            )
            .map_err(PyIOError::new_err)?;

            let byte_offset = self.bytes_written;
            let byte_len = compressed.len() as u32;
            writer
                .write_all(&compressed)
                .map_err(|e| PyIOError::new_err(format!("write blocks.bin: {e}")))?;
            self.bytes_written += compressed.len() as u64;
            self.block_indices.push(DeltaBlockIdx {
                first_pos: pos_s[start],
                last_pos: pos_s[end - 1],
                n_rows: (end - start) as u32,
                flags,
                byte_offset,
                byte_len,
            });
            start = end;
        }
        self.contig_block_offsets
            .push(self.block_indices.len() as u64);
        Ok(())
    }

    fn finish(&mut self, meta_json: &str) -> PyResult<()> {
        if self.finished {
            return Ok(());
        }
        if let Some(mut w) = self.blocks_file.take() {
            w.flush()
                .map_err(|e| PyIOError::new_err(format!("flush blocks.bin: {e}")))?;
        }
        let mut cb_bytes = Vec::with_capacity(self.contig_block_offsets.len() * 8);
        for &off in &self.contig_block_offsets {
            cb_bytes.extend_from_slice(&off.to_le_bytes());
        }
        fs::write(self.dir.join("contig_blocks.bin"), &cb_bytes)
            .map_err(|e| PyIOError::new_err(format!("write contig_blocks.bin: {e}")))?;

        let mut bi_bytes = Vec::with_capacity(self.block_indices.len() * DELTA_BLOCK_IDX_BYTES);
        for b in &self.block_indices {
            b.write_le(&mut bi_bytes);
        }
        fs::write(self.dir.join("delta_blocks.bin"), &bi_bytes)
            .map_err(|e| PyIOError::new_err(format!("write delta_blocks.bin: {e}")))?;

        fs::write(self.dir.join("meta.json"), meta_json.as_bytes())
            .map_err(|e| PyIOError::new_err(format!("write meta.json: {e}")))?;
        self.finished = true;
        Ok(())
    }
}

#[pyclass]
pub struct GvlSpliceCellWriter {
    dir: PathBuf,
    n_cond: usize,
    n_channels: usize,
    min_score: Option<f32>,
    comp: zstd::bulk::Compressor<'static>,
    blocks_file: Option<BufWriter<File>>,
    bytes_written: u64,
    region_index: Vec<u8>,
    cell_indices: Vec<CellIdx>,
    raw_buf: Vec<u8>,
    finished: bool,
}

#[pymethods]
impl GvlSpliceCellWriter {
    #[new]
    #[pyo3(signature = (path, n_cond, n_channels, min_score=None, zstd_level=3))]
    fn new(
        path: PathBuf,
        n_cond: usize,
        n_channels: usize,
        min_score: Option<f32>,
        zstd_level: i32,
    ) -> PyResult<Self> {
        fs::create_dir_all(&path)
            .map_err(|e| PyIOError::new_err(format!("create_dir_all {path:?}: {e}")))?;
        let f = File::create(path.join("blocks.bin"))
            .map_err(|e| PyIOError::new_err(format!("create blocks.bin: {e}")))?;
        let comp = zstd::bulk::Compressor::new(zstd_level)
            .map_err(|e| PyIOError::new_err(format!("zstd compressor init: {e}")))?;
        Ok(Self {
            dir: path,
            n_cond,
            n_channels,
            min_score,
            comp,
            blocks_file: Some(BufWriter::with_capacity(256 * 1024, f)),
            bytes_written: 0,
            region_index: Vec::new(),
            cell_indices: Vec::new(),
            raw_buf: Vec::with_capacity(64 * 1024),
            finished: false,
        })
    }

    fn add_region(&mut self, contig_idx: i32, start: i32, end: i32) -> PyResult<()> {
        if self.finished {
            return Err(PyValueError::new_err("writer already finished"));
        }
        self.region_index
            .extend_from_slice(&contig_idx.to_le_bytes());
        self.region_index.extend_from_slice(&start.to_le_bytes());
        self.region_index.extend_from_slice(&end.to_le_bytes());
        Ok(())
    }

    #[pyo3(signature = (seq_len, channels, positions=None))]
    fn append_site_cell(
        &mut self,
        seq_len: usize,
        channels: Vec<PyReadonlyArray2<'_, f32>>,
        positions: Option<PyReadonlyArray1<'_, i32>>,
    ) -> PyResult<()> {
        if self.finished {
            return Err(PyValueError::new_err("writer already finished"));
        }
        if channels.len() != self.n_channels {
            return Err(PyValueError::new_err(format!(
                "expected {} channels, got {}",
                self.n_channels,
                channels.len()
            )));
        }
        let mut ch_slices: Vec<&[f32]> = Vec::with_capacity(self.n_channels);
        for ch in &channels {
            ch_slices.push(ch.as_slice()?);
        }
        let pos_s = positions.as_ref().map(|p| p.as_slice()).transpose()?;
        let (compressed, flags) = encode_site_cell(
            seq_len,
            self.n_cond,
            &ch_slices,
            pos_s,
            self.min_score,
            &mut self.comp,
            &mut self.raw_buf,
        )
        .map_err(PyIOError::new_err)?;

        let byte_offset = self.bytes_written;
        let byte_len = compressed.len() as u32;
        if !compressed.is_empty() {
            let writer = self
                .blocks_file
                .as_mut()
                .ok_or_else(|| PyIOError::new_err("blocks.bin not open"))?;
            writer
                .write_all(&compressed)
                .map_err(|e| PyIOError::new_err(format!("write blocks.bin: {e}")))?;
            self.bytes_written += compressed.len() as u64;
        }
        self.cell_indices.push(CellIdx {
            byte_offset,
            byte_len,
            elem_len: seq_len as u32,
            flags,
        });
        Ok(())
    }

    fn append_junction_cell(
        &mut self,
        intron_starts: PyReadonlyArray1<'_, i32>,
        intron_ends: PyReadonlyArray1<'_, i32>,
        scores: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        if self.finished {
            return Err(PyValueError::new_err("writer already finished"));
        }
        let s_sl = intron_starts.as_slice()?;
        let e_sl = intron_ends.as_slice()?;
        let sc_sl = scores.as_slice()?;
        let n_edges = s_sl.len();
        let compressed = encode_junction_cell(s_sl, e_sl, sc_sl, &mut self.comp, &mut self.raw_buf)
            .map_err(PyIOError::new_err)?;

        let byte_offset = self.bytes_written;
        let byte_len = compressed.len() as u32;
        if !compressed.is_empty() {
            let writer = self
                .blocks_file
                .as_mut()
                .ok_or_else(|| PyIOError::new_err("blocks.bin not open"))?;
            writer
                .write_all(&compressed)
                .map_err(|e| PyIOError::new_err(format!("write blocks.bin: {e}")))?;
            self.bytes_written += compressed.len() as u64;
        }
        self.cell_indices.push(CellIdx {
            byte_offset,
            byte_len,
            elem_len: n_edges as u32,
            flags: 0,
        });
        Ok(())
    }

    fn finish(&mut self, meta_json: &str) -> PyResult<()> {
        if self.finished {
            return Ok(());
        }
        if let Some(mut w) = self.blocks_file.take() {
            w.flush()
                .map_err(|e| PyIOError::new_err(format!("flush blocks.bin: {e}")))?;
        }
        fs::write(self.dir.join("region_index.bin"), &self.region_index)
            .map_err(|e| PyIOError::new_err(format!("write region_index.bin: {e}")))?;

        let mut ci_bytes = Vec::with_capacity(self.cell_indices.len() * CELL_IDX_BYTES);
        for c in &self.cell_indices {
            c.write_le(&mut ci_bytes);
        }
        fs::write(self.dir.join("cell_index.bin"), &ci_bytes)
            .map_err(|e| PyIOError::new_err(format!("write cell_index.bin: {e}")))?;

        fs::write(self.dir.join("meta.json"), meta_json.as_bytes())
            .map_err(|e| PyIOError::new_err(format!("write meta.json: {e}")))?;
        self.finished = true;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// PyO3 Memory-Mapped Parallel Readers
// ---------------------------------------------------------------------------

type DeltaRegionArrays<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<i16>>,
    Option<Bound<'py, PyArray1<i32>>>,
    Option<Bound<'py, PyArray1<i32>>>,
    Option<Bound<'py, PyArray1<f32>>>,
    Option<Bound<'py, PyArray1<f32>>>,
);

#[pyclass]
pub struct GvlSpliceDeltaReader {
    blocks_mmap: Option<Mmap>,
    contig_block_offsets: Vec<u64>,
    block_idx_mmap: Option<Mmap>,
    n_blocks: usize,
}

#[pymethods]
impl GvlSpliceDeltaReader {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        let cb_path = path.join("contig_blocks.bin");
        if !cb_path.is_file() {
            return Err(PyFileNotFoundError::new_err(format!("missing {cb_path:?}")));
        }
        let cb_bytes =
            fs::read(&cb_path).map_err(|e| PyIOError::new_err(format!("read {cb_path:?}: {e}")))?;
        let n_off = cb_bytes.len() / 8;
        let mut contig_block_offsets = Vec::with_capacity(n_off);
        for i in 0..n_off {
            contig_block_offsets.push(u64::from_le_bytes(
                cb_bytes[i * 8..i * 8 + 8].try_into().unwrap(),
            ));
        }
        let block_idx_mmap = mmap_file(&path.join("delta_blocks.bin"))?;
        let n_blocks = block_idx_mmap
            .as_ref()
            .map(|m| m.len() / DELTA_BLOCK_IDX_BYTES)
            .unwrap_or(0);
        let blocks_mmap = mmap_file(&path.join("blocks.bin"))?;
        Ok(Self {
            blocks_mmap,
            contig_block_offsets,
            block_idx_mmap,
            n_blocks,
        })
    }

    /// Fetch genomic deltas for a batch of `(contig_idx, start, end)` queries.
    /// Releases the GIL and decodes overlapping zstd blocks in parallel with rayon.
    fn fetch_batch<'py>(
        &self,
        py: Python<'py>,
        contig_idxs: PyReadonlyArray1<'py, i32>,
        starts: PyReadonlyArray1<'py, i32>,
        ends: PyReadonlyArray1<'py, i32>,
    ) -> PyResult<Vec<DeltaRegionArrays<'py>>> {
        let c_sl = contig_idxs.as_slice()?;
        let s_sl = starts.as_slice()?;
        let e_sl = ends.as_slice()?;
        let n_q = c_sl.len();
        let queries: Vec<(i32, i32, i32)> = (0..n_q).map(|i| (c_sl[i], s_sl[i], e_sl[i])).collect();

        let blocks_bytes: &[u8] = self.blocks_mmap.as_deref().unwrap_or(&[]);
        let idx_bytes: &[u8] = self.block_idx_mmap.as_deref().unwrap_or(&[]);
        let cb_offs = &self.contig_block_offsets;
        let n_blocks = self.n_blocks;

        let decode_one = |(dec, raw): &mut (zstd::bulk::Decompressor<'_>, Vec<u8>),
                          &(cid, q_s, q_e): &(i32, i32, i32)|
         -> Result<DecodedDeltaBlock, String> {
            let empty = || DecodedDeltaBlock {
                pos: Vec::new(),
                dp: Vec::new(),
                ds: Vec::new(),
                ev: Vec::new(),
                ci: Vec::new(),
                donor_pos: None,
                acceptor_pos: None,
                ref_score: None,
                alt_score: None,
            };
            if cid < 0 || (cid as usize + 1) >= cb_offs.len() || q_e <= q_s {
                return Ok(empty());
            }
            let b_lo = cb_offs[cid as usize] as usize;
            let b_hi = (cb_offs[cid as usize + 1] as usize).min(n_blocks);
            if b_lo >= b_hi {
                return Ok(empty());
            }

            // Binary search for first block with last_pos >= q_s
            let mut lo = b_lo;
            let mut hi = b_hi;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let rec = DeltaBlockIdx::read_le(idx_bytes, mid);
                if rec.last_pos < q_s {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if lo >= b_hi {
                return Ok(empty());
            }

            let mut out = empty();
            let mut b = lo;
            while b < b_hi {
                let rec = DeltaBlockIdx::read_le(idx_bytes, b);
                if rec.first_pos >= q_e {
                    break;
                }
                let bo = rec.byte_offset as usize;
                let bl = rec.byte_len as usize;
                let dec_blk = decode_delta_block(
                    &blocks_bytes[bo..bo + bl],
                    rec.n_rows as usize,
                    rec.flags,
                    dec,
                    raw,
                )?;

                let r_lo = dec_blk.pos.partition_point(|&p| p < q_s);
                let r_hi = dec_blk.pos.partition_point(|&p| p < q_e);
                if r_lo < r_hi {
                    out.pos.extend_from_slice(&dec_blk.pos[r_lo..r_hi]);
                    out.dp.extend_from_slice(&dec_blk.dp[r_lo..r_hi]);
                    out.ds.extend_from_slice(&dec_blk.ds[r_lo..r_hi]);
                    out.ev.extend_from_slice(&dec_blk.ev[r_lo..r_hi]);
                    out.ci.extend_from_slice(&dec_blk.ci[r_lo..r_hi]);
                    if let Some(ref d) = dec_blk.donor_pos {
                        out.donor_pos
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(&d[r_lo..r_hi]);
                    }
                    if let Some(ref a) = dec_blk.acceptor_pos {
                        out.acceptor_pos
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(&a[r_lo..r_hi]);
                    }
                    if let Some(ref r) = dec_blk.ref_score {
                        out.ref_score
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(&r[r_lo..r_hi]);
                    }
                    if let Some(ref a) = dec_blk.alt_score {
                        out.alt_score
                            .get_or_insert_with(Vec::new)
                            .extend_from_slice(&a[r_lo..r_hi]);
                    }
                }
                b += 1;
            }
            Ok(out)
        };

        let results: Result<Vec<DecodedDeltaBlock>, String> = py.detach(|| {
            if n_q >= 8 {
                queries
                    .par_iter()
                    .map_init(
                        || {
                            (
                                zstd::bulk::Decompressor::new().expect("zstd decompressor"),
                                Vec::<u8>::with_capacity(64 * 1024),
                            )
                        },
                        decode_one,
                    )
                    .collect()
            } else {
                let mut state = (
                    zstd::bulk::Decompressor::new().map_err(|e| e.to_string())?,
                    Vec::<u8>::with_capacity(64 * 1024),
                );
                queries.iter().map(|q| decode_one(&mut state, q)).collect()
            }
        });
        let decoded = results.map_err(PyIOError::new_err)?;

        let mut py_out = Vec::with_capacity(n_q);
        for d in decoded {
            py_out.push((
                d.pos.into_pyarray(py),
                d.dp.into_pyarray(py),
                d.ds.into_pyarray(py),
                d.ev.into_pyarray(py),
                d.ci.into_pyarray(py),
                d.donor_pos.map(|v| v.into_pyarray(py)),
                d.acceptor_pos.map(|v| v.into_pyarray(py)),
                d.ref_score.map(|v| v.into_pyarray(py)),
                d.alt_score.map(|v| v.into_pyarray(py)),
            ));
        }
        Ok(py_out)
    }
}

type SiteCellArrays<'py> = (
    Option<Bound<'py, PyArray1<i32>>>,
    Vec<Bound<'py, PyArray2<f32>>>,
);

type JunctionCellArrays<'py> = (
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray2<f32>>,
);

#[pyclass]
pub struct GvlSpliceCellReader {
    blocks_mmap: Option<Mmap>,
    cell_idx_mmap: Option<Mmap>,
    n_cells: usize,
    n_cond: usize,
    n_channels: usize,
    region_triples: Vec<(i32, i32, i32)>,
}

#[pymethods]
impl GvlSpliceCellReader {
    #[new]
    fn new(path: PathBuf, n_cond: usize, n_channels: usize) -> PyResult<Self> {
        let reg_bytes = fs::read(path.join("region_index.bin"))
            .map_err(|e| PyIOError::new_err(format!("read region_index.bin: {e}")))?;
        let n_reg = reg_bytes.len() / 12;
        let mut region_triples = Vec::with_capacity(n_reg);
        for i in 0..n_reg {
            let off = i * 12;
            let c = i32::from_le_bytes(reg_bytes[off..off + 4].try_into().unwrap());
            let s = i32::from_le_bytes(reg_bytes[off + 4..off + 8].try_into().unwrap());
            let e = i32::from_le_bytes(reg_bytes[off + 8..off + 12].try_into().unwrap());
            region_triples.push((c, s, e));
        }
        let cell_idx_mmap = mmap_file(&path.join("cell_index.bin"))?;
        let n_cells = cell_idx_mmap
            .as_ref()
            .map(|m| m.len() / CELL_IDX_BYTES)
            .unwrap_or(0);
        let blocks_mmap = mmap_file(&path.join("blocks.bin"))?;
        Ok(Self {
            blocks_mmap,
            cell_idx_mmap,
            n_cells,
            n_cond,
            n_channels,
            region_triples,
        })
    }

    fn regions(&self) -> Vec<(i32, i32, i32)> {
        self.region_triples.clone()
    }

    fn fetch_site_cells<'py>(
        &self,
        py: Python<'py>,
        cell_idxs: Vec<i64>,
        cond_idxs: Vec<usize>,
    ) -> PyResult<Vec<SiteCellArrays<'py>>> {
        let blocks_bytes: &[u8] = self.blocks_mmap.as_deref().unwrap_or(&[]);
        let idx_bytes: &[u8] = self.cell_idx_mmap.as_deref().unwrap_or(&[]);
        let n_cells = self.n_cells;
        let n_ch = self.n_channels;
        let stored_n_cond = self.n_cond;
        let out_n_cond = cond_idxs.len();

        let decode_one = |(dec, raw): &mut (zstd::bulk::Decompressor<'_>, Vec<u8>),
                          &cid: &i64|
         -> Result<DecodedSiteCell, String> {
            if cid < 0 || (cid as usize) >= n_cells {
                return Ok(DecodedSiteCell {
                    seq_len: 0,
                    positions: None,
                    channels: (0..n_ch).map(|_| Vec::new()).collect(),
                });
            }
            let rec = CellIdx::read_le(idx_bytes, cid as usize);
            let bo = rec.byte_offset as usize;
            let bl = rec.byte_len as usize;
            decode_site_cell(
                &blocks_bytes[bo..bo + bl],
                rec.elem_len as usize,
                rec.flags,
                n_ch,
                stored_n_cond,
                &cond_idxs,
                dec,
                raw,
            )
        };

        let results: Result<Vec<DecodedSiteCell>, String> = py.detach(|| {
            if cell_idxs.len() >= 8 {
                cell_idxs
                    .par_iter()
                    .map_init(
                        || {
                            (
                                zstd::bulk::Decompressor::new().expect("zstd decompressor"),
                                Vec::<u8>::with_capacity(64 * 1024),
                            )
                        },
                        decode_one,
                    )
                    .collect()
            } else {
                let mut state = (
                    zstd::bulk::Decompressor::new().map_err(|e| e.to_string())?,
                    Vec::<u8>::with_capacity(64 * 1024),
                );
                cell_idxs
                    .iter()
                    .map(|cid| decode_one(&mut state, cid))
                    .collect()
            }
        });
        let decoded = results.map_err(PyIOError::new_err)?;

        let mut py_out = Vec::with_capacity(decoded.len());
        for d in decoded {
            let pos_py = d.positions.map(|v| v.into_pyarray(py));
            let mut ch_py = Vec::with_capacity(n_ch);
            for ch_vec in d.channels {
                let arr = ch_vec
                    .into_pyarray(py)
                    .reshape([out_n_cond, d.seq_len])
                    .map_err(|e| PyValueError::new_err(format!("reshape site array: {e}")))?;
                ch_py.push(arr);
            }
            py_out.push((pos_py, ch_py));
        }
        Ok(py_out)
    }

    fn fetch_junction_cells<'py>(
        &self,
        py: Python<'py>,
        cell_idxs: Vec<i64>,
        cond_idxs: Vec<usize>,
    ) -> PyResult<Vec<JunctionCellArrays<'py>>> {
        let blocks_bytes: &[u8] = self.blocks_mmap.as_deref().unwrap_or(&[]);
        let idx_bytes: &[u8] = self.cell_idx_mmap.as_deref().unwrap_or(&[]);
        let n_cells = self.n_cells;
        let stored_n_cond = self.n_cond;
        let out_n_cond = cond_idxs.len();

        let decode_one = |(dec, raw): &mut (zstd::bulk::Decompressor<'_>, Vec<u8>),
                          &cid: &i64|
         -> Result<DecodedJunctionCell, String> {
            if cid < 0 || (cid as usize) >= n_cells {
                return Ok(DecodedJunctionCell {
                    starts: Vec::new(),
                    ends: Vec::new(),
                    scores: Vec::new(),
                });
            }
            let rec = CellIdx::read_le(idx_bytes, cid as usize);
            let bo = rec.byte_offset as usize;
            let bl = rec.byte_len as usize;
            decode_junction_cell(
                &blocks_bytes[bo..bo + bl],
                rec.elem_len as usize,
                stored_n_cond,
                &cond_idxs,
                dec,
                raw,
            )
        };

        let results: Result<Vec<DecodedJunctionCell>, String> = py.detach(|| {
            if cell_idxs.len() >= 8 {
                cell_idxs
                    .par_iter()
                    .map_init(
                        || {
                            (
                                zstd::bulk::Decompressor::new().expect("zstd decompressor"),
                                Vec::<u8>::with_capacity(64 * 1024),
                            )
                        },
                        decode_one,
                    )
                    .collect()
            } else {
                let mut state = (
                    zstd::bulk::Decompressor::new().map_err(|e| e.to_string())?,
                    Vec::<u8>::with_capacity(64 * 1024),
                );
                cell_idxs
                    .iter()
                    .map(|cid| decode_one(&mut state, cid))
                    .collect()
            }
        });
        let decoded = results.map_err(PyIOError::new_err)?;

        let mut py_out = Vec::with_capacity(decoded.len());
        for d in decoded {
            let n_e = d.starts.len();
            let sc_arr = d
                .scores
                .into_pyarray(py)
                .reshape([out_n_cond, n_e])
                .map_err(|e| PyValueError::new_err(format!("reshape junction scores: {e}")))?;
            py_out.push((d.starts.into_pyarray(py), d.ends.into_pyarray(py), sc_arr));
        }
        Ok(py_out)
    }
}
