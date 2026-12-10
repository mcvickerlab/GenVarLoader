"""Round-trip tests for the format-3 track interval encoding."""

import json
from pathlib import Path

import numpy as np
import pytest
from genvarloader._dataset import _track_codec as codec


def _write_legacy(d: Path, rows: list[list[tuple[int, int, float]]]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    flat = [itv for row in rows for itv in row]
    np.array([s for s, _, _ in flat], np.int32).tofile(d / "starts.npy")
    np.array([e for _, e, _ in flat], np.int32).tofile(d / "ends.npy")
    np.array([v for _, _, v in flat], np.float32).tofile(d / "values.npy")
    off = np.zeros(len(rows) + 1, np.int64)
    off[1:] = np.cumsum([len(r) for r in rows])
    off.tofile(d / "offsets.npy")


def _read_legacy(d: Path):
    return (
        np.fromfile(d / "starts.npy", np.int32),
        np.fromfile(d / "ends.npy", np.int32),
        np.fromfile(d / "values.npy", np.float32),
        np.fromfile(d / "offsets.npy", np.int64),
    )


def _random_rows(rng, n_rows, values):
    rows = []
    for _ in range(n_rows):
        k = int(rng.integers(0, 6))
        pos = int(rng.integers(-5, 1_000_000))
        row = []
        for _ in range(k):
            pos += int(rng.integers(0, 3))  # gap (0 = touching)
            ln = int(rng.integers(1, 70_000))
            row.append((pos, pos + ln, float(rng.choice(values))))
            pos += ln
        rows.append(row)
    return rows


_VALUE_SETS = {
    "u8": ([0.0, 1.0, 7.0, 255.0], ("|u1", 1)),
    "i8": ([-3.0, 0.0, 100.0], ("|i1", 1)),
    "u16": ([0.0, 40000.0], ("<u2", 1)),
    "u8x100": ([0.01, 0.5, 1.0], ("|u1", 100)),  # mappability-like
    "i16x1000": ([0.118, -3.3, 12.5, -20.0], ("<i2", 1000)),  # phyloP-like
    "f16": ([0.5, -0.25, 1024.0, np.nan], ("<f2", 1)),
    "f32": ([0.118, -3.3, np.inf], ("<f4", 1)),
    "f32_irrational": ([np.float32(np.pi), 1.0], ("<f4", 1)),
}


@pytest.mark.parametrize("kind", list(_VALUE_SETS))
def test_roundtrip_and_dtypes(tmp_path: Path, kind: str):
    vals, want = _VALUE_SETS[kind]
    rows = _random_rows(np.random.default_rng(0), 200, vals)
    rows[3] = []  # empty rows anywhere
    rows[0] = []
    d = tmp_path / "t"
    _write_legacy(d, rows)
    before = _read_legacy(d)

    codec.encode_track_dir(d)
    assert codec.is_encoded(d)
    assert not (d / "starts.npy").exists()
    meta = json.loads((d / codec.ENCODING_FILE).read_text())
    assert (meta["values"]["dtype"], meta["values"]["scale"]) == want
    assert meta["gaps"] == {"dtype": "|u1", "n_exc": 0}  # gaps 0..2

    # decode all rows, any order
    itv = codec.open_encoded(d)
    rows_idx = np.random.default_rng(1).permutation(200)
    s, e, v, off = itv.decode(rows_idx)
    bs, be, bv, boff = before
    for i, r in enumerate(rows_idx):
        a, b = boff[r], boff[r + 1]
        x, y = off[i], off[i + 1]
        np.testing.assert_array_equal(s[x:y], bs[a:b])
        np.testing.assert_array_equal(e[x:y], be[a:b])
        np.testing.assert_array_equal(v[x:y], bv[a:b])

    # full directory decode reproduces the legacy files
    out = tmp_path / "back"
    codec.decode_track_dir(d, out)
    for got, exp in zip(_read_legacy(out), before):
        np.testing.assert_array_equal(got, exp)


def test_overlapping_and_wide(tmp_path: Path):
    # overlapping intervals (Table inputs may overlap) -> negative gap and a
    # long length, both stored as sidecar exceptions of a u8 column
    rows = [[(10, 20, 1.0), (15, 300_000, 2.0)], [(5, 6, 3.0)]] + [
        [(i, i + 1, 1.0)] for i in range(100)
    ]
    d = tmp_path / "t"
    _write_legacy(d, rows)
    before = _read_legacy(d)
    codec.encode_track_dir(d)
    meta = json.loads((d / codec.ENCODING_FILE).read_text())
    assert meta["gaps"] == {"dtype": "|u1", "n_exc": 1}
    assert meta["lengths"] == {"dtype": "|u1", "n_exc": 1}
    n_rows = len(rows)
    s, e, v, off = codec.open_encoded(d).decode(np.arange(n_rows))
    np.testing.assert_array_equal(s, before[0])
    np.testing.assert_array_equal(e, before[1])
    np.testing.assert_array_equal(v, before[2])


def test_empty_track(tmp_path: Path):
    d = tmp_path / "t"
    _write_legacy(d, [[], [], []])
    codec.encode_track_dir(d)
    s, e, v, off = codec.open_encoded(d).decode(np.arange(3))
    assert len(s) == 0 and list(off) == [0, 0, 0, 0]


def test_gather_rows_legacy_passthrough(tmp_path: Path):
    from genvarloader._dataset._tracks import Tracks

    d = tmp_path / "t"
    _write_legacy(d, [[(0, 5, 1.0)], [(5, 9, 2.0)]])
    itv = Tracks._open_intervals(d, 2, 0)
    got, rows = codec.gather_rows(itv, np.array([1, 0]))
    assert got is itv
    np.testing.assert_array_equal(rows, [1, 0])
