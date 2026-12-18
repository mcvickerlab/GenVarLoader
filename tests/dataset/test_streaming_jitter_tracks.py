"""Streaming read-time jitter combined with tracks (issue #383).

Streaming jitter is a per-REGION translation of the read window (see
`StreamingDataset.to_iter`), so a jittered stream must be byte-identical to an
UNJITTERED run over the same regions translated by the drawn offsets -- and
an unjittered run is itself byte-parity-gated against a written
`gvl.Dataset`. These tests build that translated-bed oracle from the stream's
own offset draw (`_region_jitter_offsets`) so no rng internals are
re-implemented, and compare cell-by-cell on original bed row.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl

from tests.dataset._mixed_assertions import _assert_cell_equal, _assert_haps_cell_equal

JITTER = 6


def _translated_bed(bed: pl.DataFrame, sds: "gvl.StreamingDataset") -> pl.DataFrame:
    """The bed translated by the offsets `sds` will draw, in ORIGINAL row order.

    Mirrors `_jitter_region_bounds`: the offset is clamped so the start stays
    non-negative; the end is not clamped.
    """
    sorted_off = sds._region_jitter_offsets(sds._rng_gen())
    off = np.empty(len(sorted_off), np.int64)
    off[sds._sort_order] = sorted_off
    starts = bed["chromStart"].to_numpy().astype(np.int64)
    off = np.maximum(off, -starts)
    return bed.with_columns(
        pl.Series("chromStart", starts + off),
        pl.Series("chromEnd", bed["chromEnd"].to_numpy().astype(np.int64) + off),
    )


def _cells(sds, batch_size=4):
    out = {}
    for data, r_idx, s_idx in sds.to_iter(batch_size=batch_size, return_indices=True):
        for i in range(len(r_idx)):
            out[(int(r_idx[i]), int(s_idx[i]))] = (data, i)
    return out


def test_tracks_only_jitter_matches_translated_regions(streaming_tracks_fixture):
    f = streaming_tracks_fixture
    tracks = [f.table, f.bigwigs]
    sds = gvl.StreamingDataset(f.bed, tracks=tracks).with_settings(jitter=JITTER, rng=3)
    oracle = gvl.StreamingDataset(_translated_bed(f.bed, sds), tracks=tracks)
    got, exp = _cells(sds), _cells(oracle)
    assert got.keys() == exp.keys() and len(got) > 0
    # jitter must actually move something, or this test proves nothing
    plain = _cells(gvl.StreamingDataset(f.bed, tracks=tracks))
    assert any(
        not np.array_equal(
            np.asarray(got[k][0][got[k][1]]), np.asarray(plain[k][0][plain[k][1]])
        )
        for k in got
    )
    for k in got:
        _assert_cell_equal(got[k][0][got[k][1]], exp[k][0][exp[k][1]], ctx=f"{k}: ")


@pytest.mark.parametrize("window", [(1, 1), (1, 64), (3, 1)])
@pytest.mark.parametrize("order", ["regions", "samples"])
def test_tracks_only_jitter_independent_of_windowing(
    streaming_tracks_fixture, window, order
):
    """The per-region offset must not depend on window/sample-chunk layout."""
    f = streaming_tracks_fixture
    tracks = [f.table, f.bigwigs]
    base = gvl.StreamingDataset(f.bed, tracks=tracks, iteration_order=order)
    sds = base.with_settings(jitter=JITTER, rng=11)
    object.__setattr__(sds, "_window_samples", window[0])
    object.__setattr__(sds, "_window_regions", window[1])
    oracle = gvl.StreamingDataset(_translated_bed(f.bed, sds), tracks=tracks)
    got, exp = _cells(sds), _cells(oracle)
    assert got.keys() == exp.keys()
    for k in got:
        _assert_cell_equal(got[k][0][got[k][1]], exp[k][0][exp[k][1]], ctx=f"{k}: ")


def test_tracks_only_jitter_fixed_length(streaming_tracks_fixture):
    f = streaming_tracks_fixture
    sds = (
        gvl.StreamingDataset(f.bed, tracks=f.bigwigs)
        .with_len(12)
        .with_settings(jitter=JITTER, rng=5)
    )
    oracle = gvl.StreamingDataset(
        _translated_bed(f.bed, sds), tracks=f.bigwigs
    ).with_len(12)
    got, exp = _cells(sds), _cells(oracle)
    assert got.keys() == exp.keys()
    for k in got:
        np.testing.assert_array_equal(
            np.asarray(got[k][0][got[k][1]]), np.asarray(exp[k][0][exp[k][1]])
        )


def test_tracks_only_jitter_matches_written_dataset(streaming_tracks_fixture, tmp_path):
    """End-to-end oracle: a `gvl.Dataset` written over the translated bed."""
    f = streaming_tracks_fixture
    tracks = [f.table, f.bigwigs]
    sds = gvl.StreamingDataset(f.bed, tracks=tracks).with_settings(jitter=JITTER, rng=3)
    out = tmp_path / "shifted.gvl"
    gvl.write(
        out,
        _translated_bed(f.bed, sds),
        tracks=tracks,
        extend_to_length=False,
        max_jitter=None,
    )
    written = gvl.Dataset.open(out).with_seqs(None).with_settings(realign_tracks=False)
    got = _cells(sds)
    assert len(got) == written.shape[0] * written.shape[1]
    for (r, s), (data, i) in got.items():
        np.testing.assert_array_equal(
            np.asarray(data[i]), np.asarray(written[r, s]), err_msg=f"({r},{s})"
        )


def test_jitter_reproducible_and_rng_sensitive(streaming_tracks_fixture):
    f = streaming_tracks_fixture

    def run(seed):
        sds = gvl.StreamingDataset(f.bed, tracks=f.bigwigs).with_settings(
            jitter=JITTER, rng=seed
        )
        cells = _cells(sds)
        return np.concatenate(
            [np.asarray(cells[k][0][cells[k][1]]).ravel() for k in sorted(cells)]
        )

    np.testing.assert_array_equal(run(0), run(0))
    assert not np.array_equal(run(0), run(1))


# --- mixed (variants + tracks) + jitter + realign_tracks=True ---------------


def _mixed_case(request, backend):
    """`(bed, reference, variants, tracks)` for one mixed backend."""
    if backend == "svar1":
        f = request.getfixturevalue("streaming_tracks_fixture")
        return f.bed, f.reference_path, f.svar_path, [f.table, f.bigwigs]
    if backend == "svar2":
        f = request.getfixturevalue("streaming_svar2_tracks_fixture")
        return f.bed, f.reference_path, f.svar2_path, [f.table, f.bigwigs]
    f = request.getfixturevalue("streaming_record_tracks_fixture")(backend)
    return f.bed, f.reference_path, f.variants_path, [f.table, f.bigwigs]


@pytest.mark.parametrize("backend", ["svar1", "vcf", "pgen"])
@pytest.mark.parametrize("rng", [0, 1, 2])
def test_mixed_jitter_realign_matches_translated_regions(request, backend, rng):
    bed, ref, variants, tracks = _mixed_case(request, backend)

    def mk(b):
        return gvl.StreamingDataset(
            b, reference=ref, variants=variants, tracks=tracks
        ).with_settings(realign_tracks=True)

    sds = mk(bed).with_settings(jitter=JITTER, rng=rng)
    oracle = mk(_translated_bed(bed, sds))
    got, exp = _cells(sds), _cells(oracle)
    assert got.keys() == exp.keys() and len(got) > 0
    for k in got:
        (gd, gi), (ed, ei) = got[k], exp[k]
        ctx = f"{backend} {k}: "
        _assert_haps_cell_equal(gd[0][gi], ed[0][ei], sds.ploidy, ctx=ctx)
        _assert_cell_equal(gd[1][gi], ed[1][ei], ctx=ctx)


def test_svar2_jitter_still_rejected(request):
    """`.svar2` rejects `jitter>0` outright (with or without tracks)."""
    bed, ref, variants, tracks = _mixed_case(request, "svar2")
    sds = gvl.StreamingDataset(
        bed, reference=ref, variants=variants, tracks=tracks
    ).with_settings(jitter=JITTER, rng=0)
    with pytest.raises(NotImplementedError, match="jitter"):
        next(iter(sds.to_iter(batch_size=1)))
