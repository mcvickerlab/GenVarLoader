import pickle
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

pytest.importorskip("figwig")

import genvarloader as gvl  # noqa: E402
from tests._figwig_fixtures import write_fw  # noqa: E402

C3_TRACKS = ("hap1", "hap2", "unassigned", "assignable", "total")
SIZES = {"chr1": 100, "chr2": 50}


def _signals(names=C3_TRACKS, sizes=SIZES, seed=0):
    rng = np.random.default_rng(seed)
    return {
        n: {c: rng.integers(0, 4, size=L).astype(np.float32) for c, L in sizes.items()}
        for n in names
    }


@pytest.fixture
def c3_files(tmp_path):
    return [
        write_fw(tmp_path / f"{s}.atac.fw", SIZES, _signals(seed=i), sample=s)
        for i, s in enumerate(["S0", "S1"])
    ]


def test_list_tracks_is_identity_mapping(c3_files):
    a = gvl.FigWigs(c3_files, tracks=["unassigned", "total"])
    b = gvl.FigWigs(c3_files, tracks={"unassigned": "unassigned", "total": "total"})
    assert a.names == b.names == ["unassigned", "total"]
    assert a.samples == b.samples == ["S0", "S1"]
    assert a.dtypes == {"unassigned": np.dtype("float32"), "total": np.dtype("float32")}
    assert a.hap_names == [] and a.hap_ploidy is None


def test_mapping_renames(c3_files):
    fw = gvl.FigWigs(c3_files, tracks={"atac_total": "total"})
    assert fw.names == ["atac_total"]
    assert fw._where[("S1", "total")] == (1, 4, np.dtype("float32"))


def test_where_filters_assay(tmp_path):
    rna = write_fw(tmp_path / "S0.rna.fw", SIZES, _signals(), sample="S0", assay="rna")
    atac = write_fw(tmp_path / "S0.atac.fw", SIZES, _signals(), sample="S0")
    files = [rna, atac]
    with pytest.raises(ValueError, match="duplicate"):
        gvl.FigWigs(files, tracks=["total"])
    fw = gvl.FigWigs(files, tracks=["total"], where={"assay": "atac"})
    assert fw.samples == ["S0"] and fw._where[("S0", "total")][0] == 1


def test_missing_sample_attr_raises(tmp_path):
    p = write_fw(tmp_path / "x.fw", SIZES, _signals(), sample=None)
    with pytest.raises(ValueError, match="lacks attribute 'sample'"):
        gvl.FigWigs([p], tracks=["total"])


def test_duplicate_sample_name_raises(c3_files):
    with pytest.raises(ValueError, match=r"duplicate \(sample, track\).*'S0'.*'total'"):
        gvl.FigWigs([c3_files[0], c3_files[0]], tracks=["total"])


def test_missing_pair_raises_listing_all(tmp_path):
    files = [
        write_fw(tmp_path / "S0.fw", SIZES, _signals(), sample="S0"),
        write_fw(
            tmp_path / "S1.fw",
            SIZES,
            _signals(names=("hap1", "hap2", "unassigned")),
            sample="S1",
        ),
    ]
    with pytest.raises(ValueError, match="missing") as e:
        gvl.FigWigs(files, tracks=["total", "assignable"])
    assert "('S1', 'total')" in str(e.value)
    assert "('S1', 'assignable')" in str(e.value)


def test_no_tracks_raises(c3_files):
    with pytest.raises(ValueError, match="at least one of `tracks`"):
        gvl.FigWigs(c3_files)


def test_from_table(tmp_path, c3_files):
    df = pl.DataFrame({"sample": ["S0", "S1"], "path": [str(p) for p in c3_files]})
    fw = gvl.FigWigs.from_table(df, tracks=["total"])
    assert fw.samples == ["S0", "S1"]
    df.write_csv(tmp_path / "t.tsv", separator="\t")
    assert gvl.FigWigs.from_table(tmp_path / "t.tsv", tracks=["total"]).samples == [
        "S0",
        "S1",
    ]
    pl.DataFrame({"path": [str(p) for p in c3_files]}).write_csv(tmp_path / "t.csv")
    assert gvl.FigWigs.from_table(tmp_path / "t.csv", tracks=["total"]).samples == [
        "S0",
        "S1",
    ]


def test_from_table_sample_cross_check(tmp_path, c3_files):
    df = pl.DataFrame({"sample": ["S9", "S1"], "path": [str(p) for p in c3_files]})
    with pytest.raises(ValueError, match="'S9'"):
        gvl.FigWigs.from_table(df, tracks=["total"])


def test_from_table_where_skips_unselected_file(tmp_path):
    files = [
        write_fw(tmp_path / "S0.atac.fw", SIZES, _signals(), sample="S0"),
        write_fw(tmp_path / "S0.rna.fw", SIZES, _signals(), sample="S0", assay="rna"),
        write_fw(tmp_path / "S1.atac.fw", SIZES, _signals(), sample="S1"),
    ]
    df = pl.DataFrame({"sample": ["S0", "S0", "S1"], "path": [str(p) for p in files]})
    fw = gvl.FigWigs.from_table(df, tracks=["total"], where={"assay": "atac"})
    assert fw.samples == ["S0", "S1"]


def _multi_sample_file(tmp_path):
    sig = _signals(names=("S0.total", "S1.total"))
    extra = {
        "S0.total": {"sample": "S0", "track": "total"},
        "S1.total": {"sample": "S1", "track": "total"},
    }
    return write_fw(tmp_path / "multi.fw", SIZES, sig, sample=None, extra=extra)


def test_from_table_multi_sample_file_selecting_one_sample(tmp_path):
    p = _multi_sample_file(tmp_path)
    df = pl.DataFrame({"sample": ["S0"], "path": [str(p)]})
    fw = gvl.FigWigs.from_table(
        df, tracks=["total"], where={"sample": "S0"}, name_attr="track"
    )
    assert fw.samples == ["S0"]


def test_from_table_cross_check_lists_every_row(tmp_path, c3_files):
    df = pl.DataFrame({"sample": ["S1", "S0"], "path": [str(p) for p in c3_files]})
    with pytest.raises(ValueError, match="row 0.*'S1'.*row 1.*'S0'"):
        gvl.FigWigs.from_table(df, tracks=["total"])


def test_dtypes_common_across_samples(tmp_path):
    sizes = {"chr1": 100}
    files = [
        write_fw(
            tmp_path / f"{s}.fw",
            sizes,
            {"cnt": {"chr1": np.arange(100) % (200 if s == "S0" else 1000)}},
            sample=s,
            dtypes={"cnt": dt},
        )
        for s, dt in [("S0", "uint8"), ("S1", "uint16")]
    ]
    fw = gvl.FigWigs(files, tracks=["cnt"])
    assert fw.dtypes == {"cnt": np.dtype("uint16")}
    assert fw._where[("S0", "cnt")][2] == np.dtype("uint8")


def test_name_attr_multi_sample(tmp_path):
    p = _multi_sample_file(tmp_path)
    fw = gvl.FigWigs([p], tracks=["total"], name_attr="track")
    assert fw.samples == ["S0", "S1"]
    assert fw._where[("S0", "total")][:2] == (0, 0)
    assert fw._where[("S1", "total")][:2] == (0, 1)


def test_contigs_intersection(tmp_path):
    files = [
        write_fw(tmp_path / "a.fw", {"chr1": 100, "chr2": 50}, _signals(), sample="S0"),
        write_fw(
            tmp_path / "b.fw",
            {"chr1": 100},
            _signals(sizes={"chr1": 100}),
            sample="S1",
        ),
    ]
    assert gvl.FigWigs(files, tracks=["total"]).contigs == {"chr1": 100}


def test_opens_each_file_once_and_pickles(c3_files, monkeypatch):
    import figwig

    calls = 0
    real = figwig.FigWigReader

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(figwig, "FigWigReader", counting)
    fw = gvl.FigWigs(c3_files, tracks=["total"])
    assert calls == len(c3_files)
    assert pickle.loads(pickle.dumps(fw)).samples == fw.samples


@pytest.mark.parametrize(
    "dtype,vals,ok",
    [
        ("uint16", np.array([0, 3, 65535]), True),
        ("int32", np.array([2**24]), True),
        ("int32", np.array([2**24 + 1]), False),
        ("float64", np.array([0.1]), False),
        ("float64", np.array([0.5, 3.0]), True),
    ],
)
def test_to_f32_exact(dtype, vals, ok):
    from genvarloader._figwig import _to_f32_exact

    v = vals.astype(dtype)
    if ok:
        out = _to_f32_exact(v, "t")
        assert out.dtype == np.float32
        np.testing.assert_array_equal(out.astype(np.float64), v.astype(np.float64))
    else:
        with pytest.raises(ValueError, match="cannot be cast exactly"):
            _to_f32_exact(v, "t")


def test_to_f32_exact_float32_passthrough():
    from genvarloader._figwig import _to_f32_exact

    v = np.array([0.1, np.nan], dtype=np.float32)
    out = _to_f32_exact(v, "t")
    assert out.dtype == np.float32 and out[0] == np.float32(0.1) and out[1] == 0


def test_chunks_min_one_region():
    from genvarloader._figwig import _chunks

    assert _chunks(np.array([10, 10, 10]), 4, 1) == [
        slice(0, 1),
        slice(1, 2),
        slice(2, 3),
    ]
    assert _chunks(np.array([10, 10, 10]), 4, 80) == [slice(0, 2), slice(2, 3)]


def test_import_without_extra(tmp_path):
    p = tmp_path / "x.fw"
    p.touch()
    script = (
        "import sys\n"
        "sys.modules['figwig'] = None\n"
        "import genvarloader as gvl\n"
        "gvl.FigWigs\n"
        "try:\n"
        f"    gvl.FigWigs([{str(p)!r}], tracks=['t'])\n"
        "except ImportError as e:\n"
        "    import re\n"
        "    assert re.search(r'genvarloader\\[figwig\\]', str(e)), str(e)\n"
        "else:\n"
        "    raise SystemExit('no ImportError')\n"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, res.stderr + res.stdout
