"""Interval-density sampling for streaming window sizing (issue #382)."""

from __future__ import annotations

import numpy as np
from genvarloader._dataset import _track_stream as ts
from genvarloader._dataset._track_stream import _TrackBackend


class _FakeTrack:
    """Minimal ``IntervalTrack``: ``density`` intervals per region, any sample."""

    def __init__(self, name, samples, density, contigs=None):
        self.name = name
        self.samples = list(samples)
        self.contigs = contigs or {"chr1": 10_000_000}
        self._density = density
        self.calls = 0

    def count_intervals(self, contig, starts, ends, sample=None, **kwargs):
        self.calls += 1
        n_s = len(self.samples if sample is None else sample)
        d = self._density(np.asarray(starts))
        return np.repeat(d[:, None], n_s, axis=1).astype(np.int32)


def _backend(tracks, n_regions=100, samples=("a", "b", "c")):
    starts = np.arange(n_regions, dtype=np.int32) * 1000
    regions = np.stack(
        [np.zeros_like(starts), starts, starts + 500, np.zeros_like(starts)], axis=1
    )
    return _TrackBackend(tracks, regions, ["chr1"], list(samples))


def test_estimate_responds_to_density():
    sparse = _backend([_FakeTrack("t", "abc", lambda s: np.full(len(s), 2))])
    dense = _backend([_FakeTrack("t", "abc", lambda s: np.full(len(s), 640))])
    (sb, ss), (db, ds) = (
        sparse.estimate_bytes_per_cell(),
        dense.estimate_bytes_per_cell(),
    )
    assert ss and ds
    assert sb == 2 * ts.INTERVAL_BYTES
    assert db == 640 * ts.INTERVAL_BYTES
    assert db == 320 * sb


def test_estimate_sums_over_tracks():
    one = _backend([_FakeTrack("a", "abc", lambda s: np.full(len(s), 10))])
    two = _backend(
        [
            _FakeTrack("a", "abc", lambda s: np.full(len(s), 10)),
            _FakeTrack("b", "abc", lambda s: np.full(len(s), 10)),
        ]
    )
    assert two.estimate_bytes_per_cell()[0] == 2 * one.estimate_bytes_per_cell()[0]


def test_estimate_is_deterministic():
    def dens(s):
        return (s // 1000) % 17 * 3

    vals = {
        _backend([_FakeTrack("t", "abc", dens)]).estimate_bytes_per_cell()
        for _ in range(3)
    }
    assert len(vals) == 1


def test_estimate_bounds_mean_from_above_and_stays_cheap():
    # Heavy-tailed density: the adaptive loop must grow the sample but stay capped.
    track = _FakeTrack("t", "abc", lambda s: (s // 1000) % 50 * (s // 1000 % 7 == 0))
    b = _backend([track], n_regions=5000)
    true_mean = float(np.mean(track._density(b._regions[:, 1])))
    est, sampled = b.estimate_bytes_per_cell()
    assert sampled
    assert est >= 0.5 * true_mean * ts.INTERVAL_BYTES
    assert track.calls <= 2 * ts._MAX_REGIONS  # bounded up-front cost


def test_empty_track_uses_one_interval_floor():
    b = _backend([_FakeTrack("t", "abc", lambda s: np.zeros(len(s)))])
    assert b.estimate_bytes_per_cell() == (ts.INTERVAL_BYTES, True)


def test_fallback_when_sampling_fails():
    class Broken(_FakeTrack):
        def count_intervals(self, *a, **k):
            raise OSError("unreadable")

    b = _backend([Broken("t", "abc", lambda s: s)])
    assert b.estimate_bytes_per_cell() == (ts.TRACK_BYTES_PER_CELL, False)


def test_fallback_when_nothing_to_sample():
    b = _backend([_FakeTrack("t", "abc", lambda s: s)], n_regions=0)
    assert b.estimate_bytes_per_cell() == (ts.TRACK_BYTES_PER_CELL, False)


def test_estimate_counts_annotation_tracks(monkeypatch):
    # Annotations are broadcast into every window cell, so they must add to the
    # per-cell budget like a per-sample track.
    def fake_open(name, source):
        return _FakeTrack(name, [ts._ANNOT_SAMPLE], lambda s: np.full(len(s), 10))

    monkeypatch.setattr(ts, "_annot_as_interval_track", fake_open)
    starts = np.arange(100, dtype=np.int32) * 1000
    regions = np.stack(
        [np.zeros_like(starts), starts, starts + 500, np.zeros_like(starts)], axis=1
    )
    track = _FakeTrack("t", "abc", lambda s: np.full(len(s), 10))
    plain = _TrackBackend([track], regions, ["chr1"], list("abc"))
    with_annot = _TrackBackend(
        [track], regions, ["chr1"], list("abc"), annot_tracks={"ann": "x.bed"}
    )
    assert (
        with_annot.estimate_bytes_per_cell()[0]
        == 2 * plain.estimate_bytes_per_cell()[0]
    )
