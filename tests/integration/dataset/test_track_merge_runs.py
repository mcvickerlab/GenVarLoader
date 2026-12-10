"""Write-time merging of touching equal-valued intervals (BigWig and Table tracks)."""

from pathlib import Path

import genvarloader as gvl
import numpy as np
import polars as pl
import pytest

# Per-base values on chr1:[0, 40): two runs of 1.0 split by a value change, a
# gap at [20, 25), then a run of 3.0. Equal runs on each side of the gap must
# not merge across it.
_VALS = np.array(
    [1.0] * 8 + [2.0] * 4 + [1.0] * 8 + [np.nan] * 5 + [3.0] * 15, np.float32
)
_COVERED = ~np.isnan(_VALS)
# Expected merged intervals for region chr1:[0, 40).
_EXPECTED = [(0, 8, 1.0), (8, 12, 2.0), (12, 20, 1.0), (25, 40, 3.0)]
_BED = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})


def _per_base_rows():
    return [(j, j + 1, float(v)) for j, v in enumerate(_VALS) if _COVERED[j]]


def _bigwig(tmp_path: Path) -> gvl.BigWigs:
    pyBigWig = pytest.importorskip("pyBigWig")
    p = tmp_path / "s0.bw"
    rows = _per_base_rows()
    with pyBigWig.open(str(p), "w") as bw:
        bw.addHeader([("chr1", 100)], maxZooms=0)
        bw.addEntries(
            ["chr1"] * len(rows),
            [r[0] for r in rows],
            ends=[r[1] for r in rows],
            values=[r[2] for r in rows],
        )
    return gvl.BigWigs("sig", {"s0": str(p)})


def _table() -> gvl.Table:
    rows = _per_base_rows()
    return gvl.Table(
        "sig",
        pl.DataFrame(
            {
                "sample_id": ["s0"] * len(rows),
                "chrom": ["chr1"] * len(rows),
                "start": [r[0] for r in rows],
                "end": [r[1] for r in rows],
                "value": [r[2] for r in rows],
            }
        ),
    )


@pytest.mark.parametrize("source", ["bigwig", "table"])
def test_touching_equal_runs_merge(tmp_path: Path, source: str):
    tracks = _bigwig(tmp_path) if source == "bigwig" else _table()
    out = tmp_path / "ds.gvl"
    gvl.write(path=out, bed=_BED, tracks=tracks)

    d = out / "intervals" / "sig"
    starts = np.fromfile(d / "starts.npy", np.int32)
    ends = np.fromfile(d / "ends.npy", np.int32)
    values = np.fromfile(d / "values.npy", np.float32)
    got = [(int(s), int(e), float(v)) for s, e, v in zip(starts, ends, values)]
    assert got == _EXPECTED

    # Painting the merged intervals reproduces the per-base signal; gaps read 0.
    ds = gvl.Dataset.open(out).with_tracks("sig").with_len("ragged")
    track = np.asarray(ds[0, 0].data if hasattr(ds[0, 0], "data") else ds[0, 0]).ravel()
    np.testing.assert_array_equal(
        track, np.where(_COVERED, _VALS, 0.0).astype(np.float32)
    )
