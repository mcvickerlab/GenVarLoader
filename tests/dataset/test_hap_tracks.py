"""Per-haplotype tracks: `FigWigs(haps=...)`, `hap_intervals/`, format 3.1, `TrackType.HAP`.

Toy: chr1 (40 bp, `_SVAR2_REF`), samples S0 and S1, ploidy 2. S0 carries a 3 bp deletion
(0-based 6..8) on hap 1 only and a 2 bp insertion after 0-based 12 on hap 2 only; S1 is
reference. Each sample's figwig file holds per-base ramps `hap1`, `hap2` (S0: 100 + i,
200 + i; S1: 300 + i, 400 + i) and `unassigned = 7`. The same hap1/hap2 ramps are also
written as bigWigs, the per-sample oracle tracks `h1`/`h2` of the same dataset.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("figwig")
pytest.importorskip("pyBigWig")

import genvarloader as gvl  # noqa: E402
from genvarloader._dataset._track_codec import open_encoded  # noqa: E402
from tests._figwig_fixtures import write_bw, write_fw  # noqa: E402
from tests.conftest import _SVAR2_REF as _REF  # noqa: E402

SAMPLES = ["S0", "S1"]
SIZES = {"chr1": len(_REF)}
_BASE = {"S0": (100.0, 200.0), "S1": (300.0, 400.0)}
BED = pl.DataFrame(
    {
        "chrom": ["chr1", "chr1"],
        "chromStart": [0, 20],
        "chromEnd": [20, 40],
        "strand": ["+", "+"],
    }
)


def _vcf_text() -> str:
    return (
        "##fileformat=VCFv4.2\n"
        f"##contig=<ID=chr1,length={len(_REF)}>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\n"
        f"chr1\t6\t.\t{_REF[5:9]}\t{_REF[5]}\t.\t.\t.\tGT\t1|0\t0|0\n"
        f"chr1\t13\t.\t{_REF[12]}\t{_REF[12]}TT\t.\t.\t.\tGT\t0|1\t0|0\n"
    )


def _ramps(sample: str) -> dict[str, dict[str, np.ndarray]]:
    i = np.arange(len(_REF), dtype=np.float32)
    b1, b2 = _BASE[sample]
    return {
        "hap1": {"chr1": b1 + i},
        "hap2": {"chr1": b2 + i},
        "unassigned": {"chr1": np.full(len(_REF), 7.0, np.float32)},
    }


class _Toy:
    """Written toy datasets: `toy.svar1` or `toy["svar1"]` (also svar2, svar3)."""

    def __init__(self, **paths: Path) -> None:
        self.__dict__.update(paths)

    def __getitem__(self, backend: str) -> Path:
        return getattr(self, backend)


# ---------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def toy_src(tmp_path_factory):
    """Ref FASTA, BCF, per-sample `.fw` files and per-sample hap1/hap2 `.bw` files."""
    d = tmp_path_factory.mktemp("hap_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_vcf_text())
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    fws, h1, h2 = [], {}, {}
    for s in SAMPLES:
        sig = _ramps(s)
        fws.append(write_fw(d / f"{s}.atac.fw", SIZES, sig, sample=s))
        h1[s] = str(write_bw(d / f"{s}.hap1.bw", SIZES, sig["hap1"]))
        h2[s] = str(write_bw(d / f"{s}.hap2.bw", SIZES, sig["hap2"]))

    class _Src:
        pass

    src = _Src()
    src.ref, src.bcf, src.fws, src.h1, src.h2, src.dir = ref, bcf, fws, h1, h2, d
    return src


@pytest.fixture(scope="module")
def ref(toy_src) -> Path:
    return toy_src.ref


@pytest.fixture(scope="module")
def stores(toy_src) -> dict[str, Path]:
    """The toy variants as SVAR1, SVAR2 and SVAR3 stores."""
    from genoray import VCF, SparseVar, SparseVar3, _core
    from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec

    d = toy_src.dir
    s1 = d / "store.svar"
    SparseVar.from_vcf(s1, VCF(toy_src.bcf), max_mem="64m", overwrite=True)
    s2 = d / "store.svar2"
    _core.run_conversion_pipeline(
        vcf_path=str(toy_src.bcf),
        reference_path=str(toy_src.ref),
        output_dir=str(s2),
        regions=RegionSpec(chroms=["chr1"], samples=SAMPLES),
        fields=FieldSpec(),
        plan=PlanSettings(
            chunk_size=25_000, max_threads=1, long_allele_capacity=8 * 1024 * 1024
        ),
        ploidy=2,
    )
    assert (s2 / "meta.json").exists(), "conversion did not finish"
    s3 = d / "store.svar3"
    SparseVar3.from_vcf(
        s3, toy_src.bcf, reference=toy_src.ref, samples=None, overwrite=True
    )
    return {"svar1": s1, "svar2": s2, "svar3": s3}


def _toy_tracks(toy_src, haps=None) -> list:
    return [
        gvl.FigWigs(
            toy_src.fws,
            tracks=["unassigned"],
            haps=haps if haps is not None else {"atac": ("hap1", "hap2")},
        ),
        gvl.BigWigs("h1", toy_src.h1),
        gvl.BigWigs("h2", toy_src.h2),
    ]


@pytest.fixture(scope="module")
def toy(toy_src, stores, tmp_path_factory) -> _Toy:
    out = {}
    for backend, store in stores.items():
        p = tmp_path_factory.mktemp(f"hap_{backend}") / "ds.gvl"
        gvl.write(p, BED, variants=store, tracks=_toy_tracks(toy_src))
        out[backend] = p
    return _Toy(**out)


def _paint(itv, row: int, start: int, end: int) -> np.ndarray:
    """Decode one encoded row into a dense array over `[start, end)`."""
    s, e, v, _ = itv.decode(np.array([row]))
    out = np.zeros(end - start, np.float32)
    for a, b, x in zip(s.tolist(), e.tolist(), v.tolist()):
        out[max(a, start) - start : min(b, end) - start] = x
    return out


# ---------------------------------------------------------------- tests


@pytest.mark.parametrize("backend", ["svar1", "svar2", "svar3"])
def test_hap_layout_on_disk(toy, backend):
    root = toy[backend]
    d = root / "hap_intervals" / "atac"
    assert json.loads((d / "meta.json").read_text()) == {
        "ploidy": 2,
        "source_names": ["hap1", "hap2"],
    }
    assert not (root / "intervals" / "atac").exists()
    assert (root / "intervals" / "unassigned").exists()
    itv = open_encoded(d, (2, 2 * 2, None))  # row (r*S + s)*P + p
    assert len(itv.rows) == 2 * 2 * 2
    i = np.arange(40, dtype=np.float32)
    for r, (a, b) in enumerate([(0, 20), (20, 40)]):
        for s_i, s in enumerate(SAMPLES):
            for p in range(2):
                got = _paint(itv, (r * 2 + s_i) * 2 + p, a, b)
                np.testing.assert_array_equal(got, _BASE[s][p] + i[a:b])
    np.testing.assert_array_equal(
        _paint(itv, (0 * 2 + 0) * 2 + 1, 0, 20), np.arange(200, 220, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        _paint(itv, (1 * 2 + 1) * 2 + 0, 20, 40), np.arange(320, 340, dtype=np.float32)
    )
    meta = json.loads((root / "metadata.json").read_text())
    assert meta["format_version"] == "3.1.0"


def test_hap_tracks_inactive_by_default(toy, ref):
    from genvarloader._dataset._tracks import TrackType

    for kw in ({"reference": ref}, {}):
        ds = gvl.Dataset.open(toy.svar1, **kw)
        assert ds.available_tracks is not None and ds.active_tracks is not None
        assert "atac" in ds.available_tracks
        assert "atac" not in ds.active_tracks
        assert sorted(ds.active_tracks) == ["h1", "h2", "unassigned"]
    assert ds._tracks is not None
    assert ds._tracks.available_tracks["atac"] is TrackType.HAP
    assert ds._tracks.available_tracks["unassigned"] is TrackType.SAMPLE
    assert ds._tracks.hap_ploidy == {"atac": 2}


def test_haps_ploidy_mismatch_raises(toy_src, stores, tmp_path):
    p = tmp_path / "ds.gvl"
    with pytest.raises(ValueError, match="ploidy"):
        gvl.write(
            p,
            BED,
            variants=stores["svar1"],
            tracks=gvl.FigWigs(toy_src.fws, haps={"atac": ("hap1",)}),
        )
    assert not p.exists()


def test_haps_without_variants_raises(toy_src, tmp_path):
    p = tmp_path / "ds.gvl"
    with pytest.raises(ValueError, match="per-haplotype tracks need variants"):
        gvl.write(
            p, BED, tracks=gvl.FigWigs(toy_src.fws, haps={"atac": ("hap1", "hap2")})
        )
    assert not p.exists()


def test_name_in_tracks_and_haps_raises(toy_src):
    with pytest.raises(ValueError, match="both `tracks` and `haps`"):
        gvl.FigWigs(
            toy_src.fws,
            tracks={"atac": "unassigned"},
            haps={"atac": ("hap1", "hap2")},
        )


def test_haps_unequal_lengths_raises(toy_src):
    with pytest.raises(ValueError, match="same length") as e:
        gvl.FigWigs(toy_src.fws, haps={"a": ("hap1", "hap2"), "b": ("hap1",)})
    assert "'a'" in str(e.value) and "'b'" in str(e.value)


def test_haps_repeated_name_raises(toy_src):
    # never feed both haplotypes the same signal silently
    with pytest.raises(ValueError, match="repeats"):
        gvl.FigWigs(toy_src.fws, haps={"atac": ("hap1", "hap1")})


def test_haps_only_attributes(toy_src):
    fw = gvl.FigWigs(toy_src.fws, haps={"atac": ("hap1", "hap2")})
    assert fw.names == []
    assert fw.hap_names == ["atac"]
    assert fw.hap_ploidy == 2
    assert fw.samples == SAMPLES
    assert fw.dtypes == {"atac": np.dtype(np.float32)}


def test_update_hap_name_clash_raises(toy, toy_src, tmp_path):
    p = tmp_path / "ds.gvl"
    shutil.copytree(toy.svar1, p)
    before = sorted(x.relative_to(p) for x in p.rglob("*"))
    # a hap name that exists as a per-sample track
    with pytest.raises(ValueError, match="already exists as"):
        gvl.update(p, gvl.FigWigs(toy_src.fws, haps={"unassigned": ("hap1", "hap2")}))
    # a per-sample name that exists as a hap track
    with pytest.raises(ValueError, match="already exists as"):
        gvl.update(p, gvl.FigWigs(toy_src.fws, tracks={"atac": "unassigned"}))
    assert sorted(x.relative_to(p) for x in p.rglob("*")) == before


def test_update_adds_hap_track_and_bumps_format(toy, toy_src, tmp_path):
    p = tmp_path / "ds.gvl"
    shutil.copytree(toy.svar1, p)
    meta = json.loads((p / "metadata.json").read_text())
    meta["format_version"] = "3.0.0"
    (p / "metadata.json").write_text(json.dumps(meta))
    gvl.update(p, gvl.FigWigs(toy_src.fws, haps={"atac2": ("hap2", "hap1")}))
    d = p / "hap_intervals" / "atac2"
    assert json.loads((d / "meta.json").read_text()) == {
        "ploidy": 2,
        "source_names": ["hap2", "hap1"],
    }
    itv = open_encoded(d, (2, 4, None))
    np.testing.assert_array_equal(
        _paint(itv, 0, 0, 20), np.arange(200, 220, dtype=np.float32)
    )
    assert json.loads((p / "metadata.json").read_text())["format_version"] == "3.1.0"


def test_update_hap_ploidy_mismatch_raises(toy, toy_src, tmp_path):
    p = tmp_path / "ds.gvl"
    shutil.copytree(toy.svar1, p)
    with pytest.raises(ValueError, match="ploidy"):
        gvl.update(p, gvl.FigWigs(toy_src.fws, haps={"x": ("hap1",)}))
    assert not (p / "hap_intervals" / "x").exists()


def test_old_format_dataset_still_opens(toy_src, stores, ref, tmp_path):
    p = tmp_path / "ds.gvl"
    gvl.write(
        p,
        BED,
        variants=stores["svar1"],
        tracks=gvl.FigWigs(toy_src.fws, tracks=["unassigned"]),
    )
    want = gvl.Dataset.open(p, reference=ref).with_len(20)[0, 0]
    meta = json.loads((p / "metadata.json").read_text())
    meta["format_version"] = "3.0.0"
    (p / "metadata.json").write_text(json.dumps(meta))
    got = gvl.Dataset.open(p, reference=ref).with_len(20)[0, 0]
    assert len(want) == len(got) == 2  # (haplotypes, tracks)
    for a, b in zip(want, got):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    np.testing.assert_array_equal(np.asarray(got[1])[..., :17], 7.0)


def test_hap_dirs_invisible_to_30_scan(toy, monkeypatch):
    """A 3.0 reader gates on the major version only and scans only `intervals/` and
    `annot_intervals/`: it opens a 3.1 dataset and sees only the per-sample tracks."""
    from genvarloader._dataset import _write
    from genvarloader._dataset._write import Metadata

    root = toy.svar1
    monkeypatch.setattr(
        _write, "DATASET_FORMAT_VERSION", _write.SemanticVersion.parse("3.0.0")
    )
    meta = Metadata.model_validate_json((root / "metadata.json").read_text())
    assert str(meta.format_version) == "3.1.0"
    _write._check_dataset_format_version(meta, root)  # a 3.0 reader accepts 3.1
    scan_30 = {
        p.name
        for sub in ("intervals", "annot_intervals")
        if (root / sub).exists()
        for p in (root / sub).iterdir()
        if p.is_dir()
    }
    assert scan_30 == {"h1", "h2", "unassigned"}


def test_hap_track_read_not_wired_yet(toy, ref):
    """Until the read path lands, an active HAP track refuses instead of serving rows
    indexed as an annotation track (n_intervals and the Tracks reader both)."""
    ds = gvl.Dataset.open(toy.svar1, reference=ref).with_tracks("atac")
    with pytest.raises(NotImplementedError, match="per-haplotype"):
        ds.n_intervals()
    with pytest.raises(NotImplementedError, match="per-haplotype"):
        ds.with_seqs("reference")[0, 0]
