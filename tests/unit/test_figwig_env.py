import sys

import numpy as np
import pytest

figwig = pytest.importorskip("figwig")


def test_figwig_round_trip_exact(tmp_path):
    rng = np.random.default_rng(0)
    vals = rng.random((3, 2, 1000)).astype(np.float32)
    vals[vals < 0.5] = 0
    meta = [
        {
            "name": n,
            "dtype": "float32",
            "sample": "S",
            "assay": "atac",
            "kind": "signal",
        }
        for n in ("hap1", "hap2")
    ]
    w = figwig.FigWigWriter(
        tmp_path / "t.fw", {"chr1": 5000, "chr2": 3000}, meta, n_jobs=1
    )
    w.write(["chr1", "chr1", "chr2"], [0, 2000, 500], vals)
    w.close()
    r = figwig.FigWigReader(tmp_path / "t.fw")
    assert np.array_equal(
        r.read(["chr1", "chr1", "chr2"], [0, 2000, 500], 1000, n_jobs=1), vals
    )
    by_name = r.read(["chr1"], [0], 1000, tracks=["hap2"], n_jobs=1)
    assert np.array_equal(by_name.reshape(-1), vals[0, 1])


@pytest.mark.skipif(sys.version_info[:2] != (3, 10), reason="py310 pins only")
def test_py310_pins():
    import numba

    assert numba.__version__ == "0.59.1"
    assert np.__version__.startswith("1.26.")
