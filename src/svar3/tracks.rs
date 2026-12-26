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

use super::reconstruct::{carve_row_chunks, query_cells, ReconError};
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
///   (`n + 1` offsets), shared by the query's haplotypes; or, when `per_hap`,
///   one window per `(query, hap)` row (`n * P + 1` offsets, row `k`).
/// - `params`, `strategy_id`, `base_seed`: the insertion-fill strategy.
/// - `query_seed`: optional `(n,)` global batch row per local query, used as
///   the seed-dependent fills' `query` component (GenVarLoader #267), so a
///   per-contig-group call matches one call over the whole batch.
/// - `per_hap`: row `k = q * P + p` reads track window `k` instead of `q`.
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
    out_rows: Option<ArrayView1<i64>>,
    to_rc: Option<ArrayView1<bool>>,
    params: ArrayView1<f64>,
    strategy_id: i64,
    base_seed: u64,
    query_seed: Option<ArrayView1<i64>>,
    per_hap: bool,
    parallel: bool,
) -> Result<(), ReconError> {
    let ploidy = haps.ncols();
    let n_work = haps.len();
    let calls =
        query_cells(reader, windows, haps, &[]).map_err(|e| ReconError::Read(e.to_string()))?;

    let chunks = carve_row_chunks(out, out_offsets, out_rows, n_work)?;

    let do_work = |k: usize, out_chunk: &mut [f32]| {
        let q = k / ploidy;
        let hap = k % ploidy;
        let q_seed = match query_seed {
            Some(qs) => qs[q] as u64,
            None => q as u64,
        };
        let t = if per_hap { k } else { q };
        let (t_s, t_e) = (track_offsets[t] as usize, track_offsets[t + 1] as usize);
        let (lo, n_kept) = calls.spans[k];
        let pos = &calls.pos[lo..lo + n_kept];
        let ilen = &calls.ilen[lo..lo + n_kept];
        let mut row = ArrayViewMut1::from(&mut *out_chunk);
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
        if to_rc.is_some_and(|rc| rc[k]) {
            out_chunk.reverse();
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array1};

    /// One query, ploidy 2, a contig the store lacks (`reader = None`, so no
    /// calls and each row is its reference window), region [0, 4).
    fn run(tracks: &[f32], track_offsets: &[i64], per_hap: bool, parallel: bool) -> Vec<f32> {
        let regions = array![[0i32, 0, 4]];
        let windows = array![[0i32, 4, 4]];
        let haps = array![[0u32, 1]];
        let shifts = array![[0i32, 0]];
        let track_offsets = Array1::from(track_offsets.to_vec());
        let out_offsets = array![0i64, 4, 8];
        let params = array![0.0f64];
        let mut out = vec![0f32; 8];
        realign_tracks(
            None,
            regions.view(),
            windows.view(),
            haps.view(),
            shifts.view(),
            tracks,
            track_offsets.view(),
            &mut out,
            out_offsets.view(),
            None,
            None,
            params.view(),
            0,
            0,
            None,
            per_hap,
            parallel,
        )
        .unwrap();
        out
    }

    /// `per_hap` makes hap `p` of query `q` read track window `q * P + p`;
    /// without it both haps share the query's window.
    #[test]
    fn per_hap_reads_own_window_svar3() {
        let tracks = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        for parallel in [false, true] {
            assert_eq!(
                run(&tracks, &[0, 4, 8], true, parallel),
                [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
                "per_hap=true, parallel={parallel}"
            );
            assert_eq!(
                run(&tracks[..4], &[0, 4], false, parallel),
                [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
                "per_hap=false, parallel={parallel}"
            );
        }
    }

    /// Two queries, ploidy 2, four distinct windows: row `k = q * P + p` reads
    /// window `k`. A `t = hap` regression would give windows 0, 1, 0, 1 and a
    /// hap-major layout (`t = p * n + q`) 0, 2, 1, 3.
    #[test]
    fn per_hap_two_queries_four_windows_svar3() {
        let tracks: Vec<f32> = (1..=4)
            .flat_map(|w| (0..4).map(move |i| (10 * w + i) as f32))
            .collect();
        for parallel in [false, true] {
            let regions = array![[0i32, 0, 4], [0, 0, 4]];
            let windows = array![[0i32, 4, 4], [0, 4, 4]];
            let haps = array![[0u32, 1], [0, 1]];
            let shifts = array![[0i32, 0], [0, 0]];
            let track_offsets = array![0i64, 4, 8, 12, 16];
            let out_offsets = array![0i64, 4, 8, 12, 16];
            let params = array![0.0f64];
            let mut out = vec![0f32; 16];
            realign_tracks(
                None,
                regions.view(),
                windows.view(),
                haps.view(),
                shifts.view(),
                &tracks,
                track_offsets.view(),
                &mut out,
                out_offsets.view(),
                None,
                None,
                params.view(),
                0,
                0,
                None,
                true,
                parallel,
            )
            .unwrap();
            assert_eq!(out, tracks, "parallel={parallel}");
        }
    }

    #[test]
    fn realign_tracks_selected_rows_and_rc() {
        let tracks = [1.0f32, 2.0, 3.0, 10.0, 20.0];
        let regions = array![[0i32, 0, 3], [0, 0, 2]];
        let windows = array![[0i32, 3, 3], [0, 2, 2]];
        let haps = array![[0u32], [0]];
        let shifts = array![[0i32], [0]];
        let track_offsets = array![0i64, 3, 5];
        let out_offsets = array![0i64, 3, 5, 7]; // row 1 belongs to another group
        let out_rows = array![0i64, 2];
        let to_rc = array![true, false];
        let params = array![0.0f64];
        let mut out = vec![-1.0f32; 7];
        realign_tracks(
            None,
            regions.view(),
            windows.view(),
            haps.view(),
            shifts.view(),
            &tracks,
            track_offsets.view(),
            &mut out,
            out_offsets.view(),
            Some(out_rows.view()),
            Some(to_rc.view()),
            params.view(),
            0,
            0,
            None,
            false,
            false,
        )
        .unwrap();
        assert_eq!(out, vec![3.0, 2.0, 1.0, -1.0, -1.0, 10.0, 20.0]);
    }
}
