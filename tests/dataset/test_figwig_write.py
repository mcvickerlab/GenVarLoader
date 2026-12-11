"""`gvl.FigWigs` through `gvl.write` and `gvl.update` (the `MultiTrackSource` path).

The parity fixture reuses the SVAR3 parity BED and VCF: mixed widths, three contigs,
`-` strands, and regions that run past chr2's end (and before 0) once jitter is
applied. Every sample gets the same per-base signal in a figwig file and in a bigWig,
so the decoded `bw` and `fw` tracks must be byte-identical.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("figwig")
pytest.importorskip("pyBigWig")

import genvarloader as gvl  # noqa: E402
from tests._figwig_fixtures import write_bw, write_fw  # noqa: E402
from tests.dataset.test_svar3_dataset import (  # noqa: E402
    _BED,
    _MAX_JITTER,
    _REF,
    _assert_same,
    _configure,
    _vcf_text,
)

SAMPLES = ["S0", "S1", "S2"]
SIZES = {c: len(s) for c, s in _REF.items()}
C3_TRACKS = ("total", "unassigned", "assignable", "cnt")


def _signal(i: int, ci: int, n: int) -> np.ndarray:
    """Sample `i`, contig index `ci`: distinct values, every 7th base 0, a run of 7.0."""
    j = np.arange(n)
    v = (1000 * ci + j + 0.25 * i + 1).astype(np.float32)
    v[j % 7 == 0] = 0
    v[20:30] = 7.0
    return v


def _cnt(i: int, ci: int, n: int) -> np.ndarray:
    j = np.arange(n)
    v = (1000 * ci + 3 * j + i).astype(np.uint16)
    v[j % 5 == 0] = 0
    return v


def _signals(i: int) -> dict[str, dict[str, np.ndarray]]:
    total = {c: _signal(i, ci, n) for ci, (c, n) in enumerate(SIZES.items())}
    return {
        "total": total,
        "unassigned": {c: v * 0.5 for c, v in total.items()},
        "assignable": {c: (v > 0).astype(np.float32) for c, v in total.items()},
        "cnt": {c: _cnt(i, ci, n) for ci, (c, n) in enumerate(SIZES.items())},
    }


# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def src(tmp_path_factory) -> tuple[Path, Path]:
    """Normalized, indexed BCF and its FASTA (as in test_svar3_dataset)."""
    import subprocess

    d = tmp_path_factory.mktemp("fw_src")
    ref = d / "ref.fa"
    ref.write_text("".join(f">{c}\n{s}\n" for c, s in _REF.items()))
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_vcf_text())
    bcf = d / "in.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    return bcf, ref


@pytest.fixture(scope="module")
def ref(src) -> Path:
    return src[1]


@pytest.fixture(scope="module")
def svar1(src, tmp_path_factory) -> Path:
    from genoray import VCF, SparseVar

    out = tmp_path_factory.mktemp("fw_svar") / "store.svar"
    SparseVar.from_vcf(out, VCF(src[0]), max_mem="64m", overwrite=True)
    return out


@pytest.fixture(scope="module")
def c3_files(tmp_path_factory) -> tuple[list[Path], dict[str, str]]:
    """Per-sample `S{i}.atac.fw` (C3 tracks, `cnt` declared uint16) and `S{i}.bw`."""
    d = tmp_path_factory.mktemp("fw_files")
    fws, bws = [], {}
    for i, s in enumerate(SAMPLES):
        sig = _signals(i)
        fws.append(
            write_fw(d / f"{s}.atac.fw", SIZES, sig, sample=s, dtypes={"cnt": "uint16"})
        )
        bws[s] = str(write_bw(d / f"{s}.bw", SIZES, sig["total"]))
    return fws, bws


@pytest.fixture(scope="module")
def written(src, svar1, c3_files, tmp_path_factory) -> Path:
    from genoray import SparseVar

    fws, bws = c3_files
    p = tmp_path_factory.mktemp("fw_written") / "ds.gvl"
    gvl.write(
        p,
        _BED,
        variants=SparseVar(svar1),
        tracks=[gvl.BigWigs("bw", bws), gvl.FigWigs(fws, tracks={"fw": "total"})],
        max_jitter=_MAX_JITTER,
    )
    return p


@pytest.fixture(scope="module")
def written_multi(c3_files, tmp_path_factory) -> Path:
    fws, _ = c3_files
    p = tmp_path_factory.mktemp("fw_multi") / "ds.gvl"
    gvl.write(
        p,
        _BED,
        tracks=gvl.FigWigs(
            fws,
            tracks={
                "atac_total": "total",
                "atac_unassigned": "unassigned",
                "atac_assignable": "assignable",
            },
        ),
    )
    return p


@pytest.fixture(scope="module")
def written_cnt(c3_files, tmp_path_factory) -> Path:
    fws, _ = c3_files
    p = tmp_path_factory.mktemp("fw_cnt") / "ds.gvl"
    gvl.write(p, _BED, tracks=gvl.FigWigs(fws, tracks={"cnt": "cnt"}))
    return p


def _ds(path: Path, ref: Path, view: str | None, output_length):
    ds = gvl.Dataset.open(path, reference=ref, rng=1234)
    if view is None:
        return ds.with_seqs(None).with_len(output_length)
    return _configure(ds, output_length, 0, True, True)


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix != ".lock"  # atomic_dir's lock files (update)
    }


def _assert_intervals_identical(a: Path, b: Path) -> None:
    ta, tb = _tree(a / "intervals"), _tree(b / "intervals")
    assert ta.keys() == tb.keys()
    for k in ta:
        assert ta[k] == tb[k], f"{k} differs"


def _write_tracks_only(p: Path, fw, **kw) -> Path:
    gvl.write(p, _BED, tracks=fw, **kw)
    return p


# ---------------------------------------------------------------- tests


@pytest.mark.parametrize("view", ["haplotypes", None])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50, 7])
def test_bigwig_figwig_parity(written, ref, view, output_length):
    a = _ds(written, ref, view, output_length).with_tracks("bw")[:, :]
    b = _ds(written, ref, view, output_length).with_tracks("fw")[:, :]
    ta, tb = (a, b) if view is None else (a[1], b[1])
    _assert_same(ta, tb)
    data = tb if isinstance(tb, np.ndarray) else tb.data
    assert np.any(np.asarray(data) != 0), "the parity check compared all-zero tracks"


def test_three_tracks_one_source(written_multi):
    assert sorted(p.name for p in (written_multi / "intervals").iterdir()) == [
        "atac_assignable",
        "atac_total",
        "atac_unassigned",
    ]


def test_one_vs_two_sample_files_identical(tmp_path, c3_files):
    fws, _ = c3_files
    multi = write_fw(
        tmp_path / "multi.fw",
        SIZES,
        {f"{s}.total": _signals(i)["total"] for i, s in enumerate(SAMPLES)},
        sample=None,
        extra={f"{s}.total": {"sample": s, "track": "total"} for s in SAMPLES},
    )
    a = _write_tracks_only(tmp_path / "a.gvl", gvl.FigWigs(fws, tracks=["total"]))
    b = _write_tracks_only(
        tmp_path / "b.gvl", gvl.FigWigs([multi], tracks=["total"], name_attr="track")
    )
    _assert_intervals_identical(a, b)


def test_each_file_opened_once_during_write(tmp_path, c3_files, monkeypatch):
    import figwig

    fws, _ = c3_files
    fw = gvl.FigWigs(fws, tracks=["total", "cnt"])
    calls = 0
    real = figwig.FigWigReader

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(figwig, "FigWigReader", counting)
    _write_tracks_only(tmp_path / "ds.gvl", fw, max_mem=1)
    assert calls == len(fws)


def test_uint16_counts_accepted_and_exact(written_cnt, ref):
    ds = gvl.Dataset.open(written_cnt, reference=ref).with_seqs(None)
    ds = ds.with_len("ragged")
    got = ds[:, :]
    for r, row in enumerate(_BED.iter_rows(named=True)):
        c, s, e = row["chrom"], row["chromStart"], row["chromEnd"]
        ci = list(SIZES).index(c)
        for si in range(len(SAMPLES)):
            full = np.zeros(e - s, np.float32)
            sig = _cnt(si, ci, SIZES[c]).astype(np.float32)
            n = min(e, SIZES[c]) - s
            full[:n] = sig[s : s + n]
            if row["strand"] == "-":
                full = full[::-1]
            np.testing.assert_array_equal(np.asarray(got[r, si]).ravel(), full)


def _single_fw(tmp_path: Path, values: np.ndarray, dtype: str) -> Path:
    sizes = {"chr1": len(values)}
    return write_fw(
        tmp_path / f"x.{dtype}.fw",
        sizes,
        {"t": {"chr1": values}},
        sample="S0",
        dtypes={"t": dtype},
    )


_SMALL_BED = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [50]})


def test_inexact_int_raises(tmp_path):
    v = np.zeros(100, np.int32)
    v[10] = 2**24 + 1
    fw = gvl.FigWigs([_single_fw(tmp_path, v, "int32")], tracks=["t"])
    with pytest.raises(ValueError, match="cannot be cast exactly"):
        gvl.write(tmp_path / "ds.gvl", _SMALL_BED, tracks=fw)


def test_inexact_float64_raises(tmp_path):
    v = np.zeros(100, np.float64)
    v[10] = 0.1
    fw = gvl.FigWigs([_single_fw(tmp_path, v, "float64")], tracks=["t"])
    with pytest.raises(ValueError, match="cannot be cast exactly"):
        gvl.write(tmp_path / "ds.gvl", _SMALL_BED, tracks=fw)


def test_name_collision_across_sources_raises(tmp_path, c3_files):
    fws, bws = c3_files
    with pytest.raises(ValueError, match="Duplicate track names"):
        gvl.write(
            tmp_path / "ds.gvl",
            _BED,
            tracks=[gvl.BigWigs("total", bws), gvl.FigWigs(fws, tracks=["total"])],
        )


def test_write_contig_missing_from_one_file_raises(tmp_path, c3_files):
    fws, _ = c3_files
    no_chr3 = {c: n for c, n in SIZES.items() if c != "chr3"}
    sig = {
        k: {c: v for c, v in d.items() if c != "chr3"} for k, d in _signals(0).items()
    }
    s0 = write_fw(tmp_path / "S0.atac.fw", no_chr3, sig, sample="S0")
    fw = gvl.FigWigs([s0, *fws[1:]], tracks=["total"])
    with pytest.raises(ValueError, match="Contig 'chr3' not found in figwig source"):
        gvl.write(tmp_path / "ds.gvl", _BED, tracks=fw)


def test_tiny_max_mem_same_dataset(tmp_path, c3_files):
    fws, _ = c3_files
    tracks = {"atac_total": "total", "cnt": "cnt"}
    a = _write_tracks_only(tmp_path / "a.gvl", gvl.FigWigs(fws, tracks=tracks))
    b = _write_tracks_only(
        tmp_path / "b.gvl", gvl.FigWigs(fws, tracks=tracks), max_mem=1
    )
    _assert_intervals_identical(a, b)


def test_file_order_irrelevant(tmp_path, c3_files):
    fws, _ = c3_files
    a = _write_tracks_only(tmp_path / "a.gvl", gvl.FigWigs(fws, tracks=["total"]))
    b = _write_tracks_only(
        tmp_path / "b.gvl", gvl.FigWigs(list(reversed(fws)), tracks=["total"])
    )
    _assert_intervals_identical(a, b)


def test_update_adds_figwig_tracks(tmp_path, svar1, c3_files):
    from genoray import SparseVar

    fws, _ = c3_files
    tracks = {"atac_total": "total", "atac_unassigned": "unassigned"}
    a = tmp_path / "a.gvl"
    gvl.write(a, _BED, variants=SparseVar(svar1), max_jitter=_MAX_JITTER)
    gvl.update(a, tracks=gvl.FigWigs(fws, tracks=tracks))
    b = tmp_path / "b.gvl"
    gvl.write(
        b,
        _BED,
        variants=SparseVar(svar1),
        tracks=gvl.FigWigs(fws, tracks=tracks),
        max_jitter=_MAX_JITTER,
    )
    _assert_intervals_identical(a, b)
    with pytest.raises(FileExistsError):
        gvl.update(a, tracks=gvl.FigWigs(fws, tracks=tracks))
    gvl.update(a, tracks=gvl.FigWigs(fws, tracks=tracks), overwrite=True)
    _assert_intervals_identical(a, b)


def test_update_sample_mismatch_names_source(tmp_path, svar1, c3_files):
    from genoray import SparseVar

    fws, _ = c3_files
    a = tmp_path / "a.gvl"
    gvl.write(a, _BED, variants=SparseVar(svar1), max_jitter=_MAX_JITTER)
    with pytest.raises(ValueError, match="'atac_total'.*missing="):
        gvl.update(a, tracks=gvl.FigWigs(fws[:2], tracks={"atac_total": "total"}))
