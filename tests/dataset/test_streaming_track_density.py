"""Window sizing responds to sampled track interval density (issue #382)."""

from __future__ import annotations

import genvarloader as gvl
from genvarloader._dataset import _track_stream as ts
from genvarloader._dataset._track_stream import _TrackBackend


def _cells(f, monkeypatch, estimate):
    monkeypatch.setattr(_TrackBackend, "estimate_bytes_per_cell", lambda self: estimate)
    ds = gvl.StreamingDataset(f.bed, tracks=f.bigwigs, max_mem="4KB")
    return ds._window_samples * ds._window_regions


def test_real_estimate_is_sampled_and_positive(streaming_tracks_fixture):
    f = streaming_tracks_fixture
    sds = gvl.StreamingDataset(f.bed, tracks=f.bigwigs)
    nbytes, sampled = sds._track_backend.estimate_bytes_per_cell()
    assert sampled
    assert nbytes >= ts.INTERVAL_BYTES


def test_window_cells_follow_density(streaming_tracks_fixture, monkeypatch):
    f = streaming_tracks_fixture
    sparse = _cells(f, monkeypatch, (1 * ts.INTERVAL_BYTES, True))
    dense = _cells(f, monkeypatch, (1000 * ts.INTERVAL_BYTES, True))
    fallback = _cells(f, monkeypatch, (ts.TRACK_BYTES_PER_CELL, False))
    # More intervals per cell -> fewer cells fit the budget; the fallback sits between.
    assert sparse >= fallback >= dense
    assert sparse > dense
