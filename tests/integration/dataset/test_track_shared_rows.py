"""Overlapping regions share one interval stream per BigWig sample (format 3).

Each region of a dataset written with overlapping windows must read exactly
like the same region written alone (no sharing possible), in both tracks and
intervals mode, while storing fewer intervals than the rows reference.
"""

from pathlib import Path

import genvarloader as gvl
import numpy as np
import polars as pl
import pytest
from genvarloader._dataset._track_codec import open_encoded

_CONTIGS = {"chr1": 3000, "chr2": 1500}


def _bigwigs(tmp_path: Path) -> gvl.BigWigs:
    pyBigWig = pytest.importorskip("pyBigWig")
    rng = np.random.default_rng(0)
    paths = {}
    for s in range(2):
        p = tmp_path / f"s{s}.bw"
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader(list(_CONTIGS.items()), maxZooms=0)
            for c, n in _CONTIGS.items():
                # runs of random length with few distinct values (so some
                # touching runs merge) and occasional uncovered gaps
                pos, chroms, starts, ends, vals = 0, [], [], [], []
                while pos < n:
                    ln = int(rng.integers(1, 40))
                    if rng.random() < 0.8:
                        chroms.append(c)
                        starts.append(pos)
                        ends.append(min(pos + ln, n))
                        vals.append(float(rng.integers(0, 4)) / 4)
                    pos += ln
                bw.addEntries(chroms, starts, ends=ends, values=vals)
        paths[f"s{s}"] = str(p)
    return gvl.BigWigs("sig", paths)


def _bed() -> pl.DataFrame:
    rows = [("chr1", s, s + 400) for s in range(0, 2700, 100)]  # 4x overlap
    rows += [("chr2", 1200, 1600)]  # runs past the contig end
    rows += [("chr2", 0, 300), ("chr2", 250, 700)]
    return pl.DataFrame(rows, schema=["chrom", "chromStart", "chromEnd"], orient="row")


def _check_shared_vs_single(tmp_path: Path, stride: int):
    """Compare shared-row regions to same-region single writes.

    Each single write costs a gvl.write, so the fast tier checks every
    ``stride``-th region plus the regions past the chr1 block (contig-end
    overrun and the chr2 overlaps); the slow tier checks all (``stride=1``).
    """
    tracks = _bigwigs(tmp_path)
    bed = _bed()
    shared = tmp_path / "shared.gvl"
    gvl.write(path=shared, bed=bed, tracks=tracks)

    itv = open_encoded(shared / "intervals" / "sig")
    assert itv.bounds is not None
    n_stored = len(itv.lengths.data)
    n_referenced = int((itv.rows[:, 1] - itv.rows[:, 0]).sum())
    assert n_stored < n_referenced / 2, (n_stored, n_referenced)

    ds = gvl.Dataset.open(shared)
    regions = ds.regions
    shared_ds = {
        mode: gvl.Dataset.open(shared).with_tracks("sig", mode).with_len("ragged")
        for mode in ("tracks", "intervals")
    }
    n_chr1 = int((bed["chrom"] == "chr1").sum())
    for i in range(regions.height):
        if i < n_chr1 and i % stride:
            continue
        row = regions[i]
        single = tmp_path / f"r{i}.gvl"
        gvl.write(path=single, bed=row.select(bed.columns), tracks=tracks)
        for mode in ("tracks", "intervals"):
            a_ds = shared_ds[mode]
            b_ds = gvl.Dataset.open(single).with_tracks("sig", mode).with_len("ragged")
            for s in range(ds.n_samples):
                a, b = a_ds[i, s], b_ds[0, s]
                if mode == "tracks":
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                else:
                    for f in ("starts", "ends", "values"):
                        np.testing.assert_array_equal(
                            np.asarray(getattr(a, f)), np.asarray(getattr(b, f))
                        )
        np.testing.assert_array_equal(
            ds.n_intervals(i, [0, 1]),
            gvl.Dataset.open(single).n_intervals(0, [0, 1]),
        )


def test_overlapping_regions_share_and_read_identically(tmp_path: Path):
    _check_shared_vs_single(tmp_path, stride=5)


@pytest.mark.slow
def test_overlapping_regions_share_and_read_identically_all_regions(tmp_path: Path):
    _check_shared_vs_single(tmp_path, stride=1)
