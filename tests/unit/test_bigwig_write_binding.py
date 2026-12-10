# tests/unit/test_bigwig_write_binding.py
from pathlib import Path

import numpy as np

from genvarloader.genvarloader import bigwig_write_track


def test_bigwig_write_binding_roundtrip(tmp_path):
    data_dir = Path(__file__).parent.parent / "data" / "bigwig"
    paths = [str(data_dir / "sample_0.bw"), str(data_dir / "sample_1.bw")]
    contigs = ["chr1", "chr1"]
    starts = np.array([0, 50], dtype=np.int32)
    ends = np.array([200, 110], dtype=np.int32)
    out = tmp_path
    bigwig_write_track(paths, contigs, starts, ends, 1 << 30, str(out), False)

    starts_arr = np.memmap(out / "starts.npy", dtype=np.int32, mode="r")
    ends_arr = np.memmap(out / "ends.npy", dtype=np.int32, mode="r")
    values_arr = np.memmap(out / "values.npy", dtype=np.float32, mode="r")
    rows = np.fromfile(out / "rows.npy", dtype=np.int64).reshape(-1, 2)
    bounds = np.fromfile(out / "bounds.npy", dtype=np.int32).reshape(-1, 2)
    # 2 regions x 2 samples -> 4 [lo, hi) slices of the shared streams
    assert rows.shape == (2 * 2, 2)
    assert (rows[:, 0] <= rows[:, 1]).all()
    assert rows.min() >= 0 and rows.max() <= len(starts_arr)
    np.testing.assert_array_equal(bounds, [[0, 200], [50, 110]])
    # the regions overlap, so each sample's intervals are stored once
    assert len(starts_arr) < (rows[:, 1] - rows[:, 0]).sum()
    assert len(starts_arr) == len(ends_arr) == len(values_arr)
    assert starts_arr.dtype == np.int32
    assert ends_arr.dtype == np.int32
    assert values_arr.dtype == np.float32
