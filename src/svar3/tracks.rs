//! Read-time haplotype realignment of tracks from an SVAR3 store (unspliced).
//!
//! The track counterpart of [`super::reconstruct::reconstruct_haplotypes`]:
//! each `(query, hap)` cell runs the SAME store query and SVAR1 walk
//! truncation ([`query_cells`]) as haplotype reconstruction, then feeds the
//! kept calls' `(pos, ilen)` to the shared
//! [`crate::tracks::shift_and_realign_track_core`] that the SVAR1 and SVAR2
//! track paths use. So a realigned track lines up base for base with the
//! haplotype the same cell reconstructs, and matches SVAR1's track for the
//! same calls.

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1};
use rayon::prelude::*;

use genoray_core::svar3::reader::ContigReader3;

use super::reconstruct::{query_cells, ReconError};
use crate::tracks::shift_and_realign_track_core;

/// Realign one track for every `(query, hap)` cell into `out`, laid out by
/// `out_offsets` (`n * P + 1`, row `k = q * P + p`).
///
/// - `reader`: the contig's reader, or `None` for a contig the store lacks
///   (every row is then the reference track).
/// - `regions`: `(n, 3)` `(contig, read start, read end)`; the realign walk
///   starts at the read start, as the reference-space `tracks` window does.
/// - `windows`, `haps`, `shifts`: as for
///   [`super::reconstruct::reconstruct_haplotypes`].
/// - `tracks` / `track_offsets`: one reference-space track window per query
///   (`n + 1` offsets), shared by the query's haplotypes.
/// - `params`, `strategy_id`, `base_seed`: the insertion-fill strategy.
/// - `query_seed`: optional `(n,)` global batch row per local query, used as
///   the seed-dependent fills' `query` component (GenVarLoader #267), so a
///   per-contig-group call matches one call over the whole batch.
///
/// Errors on a store read failure.
#[allow(clippy::too_many_arguments)]
pub fn realign_tracks(
    reader: Option<&ContigReader3>,
    regions: ArrayView2<i32>,
    windows: ArrayView2<i32>,
    haps: ArrayView2<u32>,
    shifts: ArrayView2<i32>,
    tracks: &[f32],
    track_offsets: ArrayView1<i64>,
    out: &mut [f32],
    out_offsets: ArrayView1<i64>,
    params: ArrayView1<f64>,
    strategy_id: i64,
    base_seed: u64,
    query_seed: Option<ArrayView1<i64>>,
    parallel: bool,
) -> Result<(), ReconError> {
    let ploidy = haps.ncols();
    let n_work = haps.len();
    let calls =
        query_cells(reader, windows, haps, &[]).map_err(|e| ReconError::Read(e.to_string()))?;

    // `out_offsets` is gap-free and non-decreasing: carve one disjoint slice per row.
    let mut chunks: Vec<(usize, &mut [f32])> = Vec::with_capacity(n_work);
    let mut rest = &mut out[..];
    for k in 0..n_work {
        let len = (out_offsets[k + 1] - out_offsets[k]) as usize;
        let (head, tail) = rest.split_at_mut(len);
        chunks.push((k, head));
        rest = tail;
    }

    let do_work = |k: usize, out_chunk: &mut [f32]| {
        let q = k / ploidy;
        let hap = k % ploidy;
        let q_seed = match query_seed {
            Some(qs) => qs[q] as u64,
            None => q as u64,
        };
        let (t_s, t_e) = (track_offsets[q] as usize, track_offsets[q + 1] as usize);
        let (lo, n_kept) = calls.spans[k];
        let pos = &calls.pos[lo..lo + n_kept];
        let ilen = &calls.ilen[lo..lo + n_kept];
        let mut row = ArrayViewMut1::from(out_chunk);
        shift_and_realign_track_core(
            n_kept,
            |v| (pos[v] as i64, ilen[v] as i64),
            shifts[[q, hap]] as i64,
            ArrayView1::from(&tracks[t_s..t_e]),
            regions[[q, 1]] as i64,
            &mut row,
            params,
            None,
            strategy_id,
            base_seed,
            q_seed,
            hap as u64,
        );
    };

    if parallel {
        chunks.into_par_iter().for_each(|(k, c)| do_work(k, c));
    } else {
        for (k, c) in chunks {
            do_work(k, c);
        }
    }
    Ok(())
}
