"""Per-haplotype tracks: `FigWigs(haps=...)`, `hap_intervals/`, format 3.1, `TrackType.HAP`.

Toy: chr1 (40 bp, `_SVAR2_REF`), samples S0 and S1, ploidy 2. S0 carries a 3 bp deletion
(0-based 6..8) on hap 1 only and a 2 bp insertion after 0-based 12 on hap 2 only; S1 is
reference. Each sample's figwig file holds per-base ramps `hap1`, `hap2` (S0: 100 + i,
200 + i; S1: 300 + i, 400 + i) and a per-sample constant `unassigned` (S0: 7, S1: 9).
The same hap1/hap2 ramps are also written as bigWigs, the per-sample oracle tracks
`h1`/`h2` of the same dataset.

The SVAR2 and SVAR3 stores left-align the insertion: POS 13 T>TTT becomes POS 12 G>GTT.
The haplotype is the same, but the insertion's anchor moves from 0-based 12 to 11, so a
Repeat5p fill repeats the value at 11 instead of 12 (`_exp`). SVAR1 keeps POS 13.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from itertools import product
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
_UNASSIGNED = {"S0": 7.0, "S1": 9.0}
BACKENDS = ["svar1", "svar2", "svar3"]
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
        "unassigned": {"chr1": np.full(len(_REF), _UNASSIGNED[sample], np.float32)},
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
    # per-sample rows of the same FigWigs, row r*S + s, by value (S0 7, S1 9)
    un = open_encoded(root / "intervals" / "unassigned", (2, 2, None))
    for r, (a, b) in enumerate([(0, 20), (20, 40)]):
        for s_i, s in enumerate(SAMPLES):
            np.testing.assert_array_equal(
                _paint(un, r * 2 + s_i, a, b), np.full(b - a, _UNASSIGNED[s])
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
    np.testing.assert_array_equal(np.asarray(got[1])[..., :17], _UNASSIGNED["S0"])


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


@pytest.mark.parametrize(
    "make",
    [
        lambda ds: ds.with_seqs(None).with_tracks("atac"),
        lambda ds: ds.with_seqs("reference").with_tracks("atac"),
        lambda ds: ds.with_seqs("variants").with_tracks("atac"),
        lambda ds: ds.with_tracks("atac").with_settings(realign_tracks=False),
        lambda ds: ds.with_tracks("atac", kind="intervals"),
        lambda ds: ds.with_tracks("atac").with_settings(unphased_union=True),
    ],
    ids=[
        "no-seqs",
        "reference",
        "variants",
        "no-realign",
        "intervals",
        "unphased-union",
    ],
)
def test_hap_guard_raises(toy, ref, make):
    """Off realigned haplotypes an active HAP track refuses, with one message."""
    ds = gvl.Dataset.open(toy.svar1, reference=ref).with_seqs("haplotypes")
    with pytest.raises(ValueError, match="Per-haplotype track") as e:
        make(ds)[0, 0]
    for want in (
        "with_seqs('haplotypes')",
        "realign_tracks=True",
        "kind='tracks'",
        "unphased_union=False",
    ):
        assert want in str(e.value)


def test_hap_guard_n_intervals(toy, ref):
    ds = gvl.Dataset.open(toy.svar1, reference=ref).with_tracks("atac")
    with pytest.raises(NotImplementedError, match="Per-haplotype track"):
        ds.n_intervals()


def test_hap_guard_spliced(toy, ref):
    """Splicing is refused upstream for any haplotypes+tracks view; `HapsTracks` also
    refuses a splice plan with a HAP track active, naming it."""
    ds = _hap_view(toy.svar1, ref)
    with pytest.raises(ValueError, match="Per-haplotype track"):
        ds._recon(
            np.array([0]),
            np.array([0]),
            ds._full_regions[:1],
            "ragged",
            0,
            np.random.default_rng(0),
            True,
            splice_plan=object(),
        )


def test_write_transformed_track_rejects_hap(toy, ref):
    ds = _hap_view(toy.svar1, ref)
    with pytest.raises(NotImplementedError, match="per-haplotype"):
        ds.write_transformed_track("new", "atac", lambda r, s, t: t)


def test_concat_rejects_hap(toy, tmp_path):
    with pytest.raises(NotImplementedError, match="per-haplotype"):
        gvl.concat(tmp_path / "out.gvl", [toy.svar1, toy.svar1], axis="regions")


def test_guard_does_not_touch_sample_tracks(toy, ref):
    ds = gvl.Dataset.open(toy.svar1, reference=ref)
    ds.with_seqs("reference").with_tracks("unassigned")[0, 0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_hap_and_sample_track_in_one_view(toy, ref, backend):
    ds = _hap_view(toy[backend], ref).with_tracks(["atac", "unassigned"])
    rows = _rows(ds[0, 0][1])  # (t=2, p=2) C-order
    np.testing.assert_array_equal(rows[0], _exp(backend, "S0", 0).astype(np.float32))
    np.testing.assert_array_equal(rows[1], _exp(backend, "S0", 1).astype(np.float32))
    np.testing.assert_array_equal(rows[2], 7.0)
    np.testing.assert_array_equal(rows[3], 7.0)


def test_haps_plain_string_raises(toy_src):
    with pytest.raises(TypeError, match="haps"):
        gvl.FigWigs(toy_src.fws, haps={"atac": "hap1"})


_ANN = pl.DataFrame(
    {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [10], "score": [1.0]}
)


def test_name_in_annot_and_haps_raises(toy_src, stores, tmp_path):
    fw = gvl.FigWigs(toy_src.fws, haps={"atac": ("hap1", "hap2")})
    p = tmp_path / "x.gvl"
    with pytest.raises(ValueError, match="Duplicate track names.*atac"):
        gvl.write(
            p, BED, variants=stores["svar1"], tracks=fw, annot_tracks={"atac": _ANN}
        )
    assert not p.exists()


def test_update_name_in_annot_and_haps_raises(toy, toy_src, tmp_path):
    p = tmp_path / "ds.gvl"
    shutil.copytree(toy.svar1, p)
    before = sorted(x.relative_to(p) for x in p.rglob("*"))
    with pytest.raises(ValueError, match="Duplicate track names.*newhap"):
        gvl.update(
            p,
            gvl.FigWigs(toy_src.fws, haps={"newhap": ("hap1", "hap2")}),
            annot_tracks={"newhap": _ANN},
        )
    assert sorted(x.relative_to(p) for x in p.rglob("*")) == before


@pytest.mark.parametrize("missing", ["file", "corrupt"])
def test_hap_meta_missing_or_corrupt_raises(toy, ref, tmp_path, missing):
    p = tmp_path / "ds.gvl"
    shutil.copytree(toy.svar1, p)
    m = p / "hap_intervals" / "atac" / "meta.json"
    if missing == "file":
        m.unlink()
    else:
        m.write_text("{not json")
    with pytest.raises(ValueError, match="meta.json") as e:
        gvl.Dataset.open(p, reference=ref)
    assert str(m.parent) in str(e.value)


def test_annotated_output_with_hap_track(toy, ref):
    # annotated + tracks is SVAR1-only (SVAR2/SVAR3 refuse it, with or without HAP)
    ds = _hap_view(toy.svar1, ref).with_seqs("annotated")
    out = ds[0, 0]
    assert isinstance(out, tuple) and len(out) == 2
    rows = _rows(out[1])
    np.testing.assert_array_equal(rows[0], _exp("svar1", "S0", 0).astype(np.float32))
    np.testing.assert_array_equal(rows[1], _exp("svar1", "S0", 1).astype(np.float32))


# ------------------------------------------------- read side: per-ploid realignment


def _exp(backend: str, s: str, p: int, first: int = 100, second: int = 200):
    """Hand-derived ragged output, region 0 [0, 20), jitter 0, Repeat5p.

    `first`/`second` are the ramp bases on GT ploid 0 / 1 of S0 (swap them for the
    swapped-haps dataset). Ploid 0 of S0 skips the deleted 0-based 6..8 (len 17);
    ploid 1 of S0 repeats the insertion anchor's value twice (len 22). The anchor is
    0-based 12 as written (SVAR1), 11 after the SVAR2/SVAR3 stores' left-alignment.
    """
    if s == "S1":
        return np.r_[300:320] if p == 0 else np.r_[400:420]
    if p == 0:
        return np.r_[first : first + 6, first + 9 : first + 20]
    a = 12 if backend == "svar1" else 11  # SVAR2/SVAR3 stores left-align it
    b = second
    return np.r_[b : b + a + 1, b + a, b + a, b + a + 1 : b + 20]


def _rows(x) -> list[np.ndarray]:
    """Rows of a `(b, t, p, l)` track output, C-order over `(b, t, p)`."""
    if isinstance(x, np.ndarray):
        return list(x.reshape(-1, x.shape[-1]))
    off = np.asarray(x.offsets).ravel()
    data = np.asarray(x.data)
    return [data[a:b] for a, b in zip(off[:-1].tolist(), off[1:].tolist())]


def _hap_view(path, ref, track="atac"):
    return (
        gvl.Dataset.open(path, reference=ref)
        .with_seqs("haplotypes")
        .with_len("ragged")
        .with_tracks(track)
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_each_hap_gets_own_signal(toy, ref, backend):
    ds = _hap_view(toy[backend], ref)
    for s_i, s in enumerate(SAMPLES):
        t = ds[0, s_i][1]  # (t=1, p=2, ~l)
        assert t.shape == (1, 2, None)
        rows = _rows(t)
        for p in (0, 1):
            np.testing.assert_array_equal(
                rows[p], _exp(backend, s, p).astype(np.float32)
            )
    # a batch over both regions and samples: each (q, p) row reads its own window
    rows = _rows(ds[:, :][1])
    assert len(rows) == 2 * 2 * 2
    i = np.arange(40, dtype=np.float32)
    for q, (r, s_i) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        for p in (0, 1):
            got = rows[q * 2 + p]
            if r == 0:
                want = _exp(backend, SAMPLES[s_i], p).astype(np.float32)
            else:  # region 1 carries no variants
                want = _BASE[SAMPLES[s_i]][p] + i[20:40]
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sample_subset_reads_own_rows(toy, ref, backend):
    """A sample-subset view still reads hap rows `(r*S + s)*P + p` of the full dataset."""
    ds = _hap_view(toy[backend], ref).subset_to(samples=["S1"])
    rows = _rows(ds[0, 0][1])
    for p in (0, 1):
        np.testing.assert_array_equal(
            rows[p], _exp(backend, "S1", p).astype(np.float32)
        )


@pytest.mark.parametrize("backend", ["svar1", "svar3"])  # svar2: ragged/variable only
def test_fixed_length_hap_tracks(toy, ref, backend):
    """Fixed length 20: the deletion haplotype reads 3 bases past the region end, which
    the stored window does not cover (0), the same as the per-sample `h1` track."""
    ds = _hap_view(toy[backend], ref).with_len(20)
    t = np.asarray(ds[0, 0][1])  # (t=1, p=2, 20)
    want0 = np.r_[np.r_[100:106, 109:120], 0, 0, 0].astype(np.float32)
    np.testing.assert_array_equal(t[0, 0], want0)
    np.testing.assert_array_equal(
        t[0, 1], _exp(backend, "S0", 1)[:20].astype(np.float32)
    )
    h1 = np.asarray(_hap_view(toy[backend], ref, "h1").with_len(20)[0, 0][1])
    np.testing.assert_array_equal(h1[0, 0], want0)


@pytest.mark.parametrize("track", ["h1", "atac"])  # per-sample, per-haplotype
@pytest.mark.parametrize("backend", ["svar1", "svar3"])  # svar2: ragged/variable only
def test_random_shift_keeps_track_aligned(toy, ref, backend, track):
    """`deterministic=False` + fixed length: every haplotype's track moves with its
    random shift, with or without variants (#484).

    A track value minus its ramp base is the reference position it came from, so it
    can be checked against the haplotype bytes alone: on a variant-free haplotype
    they are a reference window that occurs once in `_REF`, on the others each value
    must sit on its own reference base. SVAR1 also checks `"annotated"` ref_coords.
    """
    L = 10
    windows = [_REF[i : i + L] for i in range(len(_REF) - L + 1)]
    assert len(set(windows)) == len(windows)  # bytes alone locate a window

    ds = (
        _hap_view(toy[backend], ref, track)
        .with_insertion_fill(gvl.Constant(-1.0))
        .with_settings(deterministic=False, rng=0)
        .with_len(L)
    )
    if backend == "svar1":
        ds = ds.with_seqs("annotated")
    genome = np.frombuffer(_REF.encode(), "S1")
    n_shifted = {"variants": 0, "no variants": 0}
    for _ in range(20):  # each read draws new shifts
        seqs, tracks = ds[:, :]
        coords = None
        if backend == "svar1":
            coords = np.asarray(seqs.ref_coords).reshape(-1, L)
            seqs = seqs.haps
        seqs = np.asarray(seqs).reshape(-1, L)
        tracks = np.asarray(tracks).reshape(-1, L)
        assert len(seqs) == len(tracks) == 2 * 2 * 2
        for k, (r, s, p) in enumerate(product((0, 1), SAMPLES, (0, 1))):
            hap, val = seqs[k], tracks[k]
            base = _BASE[s][p if track == "atac" else 0]
            if (r, s) != (0, "S0"):  # no variants
                start = _REF.index(hap.tobytes().decode())
                np.testing.assert_array_equal(val, base + np.arange(start, start + L))
                if coords is not None:
                    np.testing.assert_array_equal(
                        coords[k], np.arange(start, start + L)
                    )
                n_shifted["no variants"] += start != 20 * r
                continue
            filled = val == -1  # insertion (anchor included)
            # the deletion haplotype can read past the region end, where the
            # stored track is 0
            n = L - int((val == 0).sum())
            assert (val[n:] == 0).all() and L - n <= (3 if p == 0 else 0)
            on_ref = ~filled & (val != 0)
            assert on_ref.any()
            pos = (val[on_ref] - base).astype(int)
            np.testing.assert_array_equal(genome[pos], hap[on_ref])
            if coords is not None:
                np.testing.assert_array_equal(pos, coords[k][on_ref])
            n_shifted["variants"] += val[0] != base
    # the check is empty unless shifted haplotypes of both kinds were seen
    assert min(n_shifted.values()) > 10, n_shifted


@pytest.mark.parametrize("backend", BACKENDS)
def test_swapped_haps_swap_outputs(tmp_path, toy_src, stores, ref, backend):
    p = tmp_path / "ds.gvl"
    gvl.write(
        p,
        BED,
        variants=stores[backend],
        tracks=_toy_tracks(toy_src, haps={"atac": ("hap2", "hap1")}),
    )
    rows = _rows(_hap_view(p, ref)[0, 0][1])
    for ploid in (0, 1):
        np.testing.assert_array_equal(
            rows[ploid],
            _exp(backend, "S0", ploid, first=200, second=100).astype(np.float32),
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_matches_per_sample_oracle(toy, ref, backend):
    """Ploid p of `atac` equals ploid p of the per-sample oracle track `h{p+1}`."""
    ols: list = ["ragged", "variable"]
    if backend != "svar2":
        ols += [20, 7]
    for ol in ols:
        views = {
            n: gvl.Dataset.open(toy[backend], reference=ref, rng=7)
            .with_seqs("haplotypes")
            .with_len(ol)
            .with_tracks(n)
            for n in ("atac", "h1", "h2")
        }
        cells = [(slice(None), slice(None)), (0, 0), ([1, 0, 1], [0, 1, 1])]
        for cell in cells:
            got = {n: _rows(v[cell][1]) for n, v in views.items()}
            n_rows = len(got["atac"])
            assert n_rows == len(got["h1"]) and n_rows % 2 == 0
            for k in range(n_rows):
                oracle = got["h1" if k % 2 == 0 else "h2"][k]
                a = np.asarray(got["atac"][k])
                assert a.shape == oracle.shape, (ol, cell, k)
                assert np.array_equal(a.view("u1"), np.asarray(oracle).view("u1")), (
                    ol,
                    cell,
                    k,
                )


def test_hap_only_dataset_opens(tmp_path, toy_src, stores, ref):
    p = tmp_path / "ds.gvl"
    gvl.write(
        p,
        BED,
        variants=stores["svar1"],
        tracks=gvl.FigWigs(toy_src.fws, haps={"atac": ("hap1", "hap2")}),
    )
    assert gvl.Dataset.open(p).active_tracks == []
    ds = gvl.Dataset.open(p, reference=ref)
    assert ds.active_tracks == []
    t = ds.with_seqs("haplotypes").with_tracks("atac")[0, 0][1]
    assert t.shape == (1, 2, None)
    rows = _rows(t)
    for ploid in (0, 1):
        np.testing.assert_array_equal(
            rows[ploid], _exp("svar1", "S0", ploid).astype(np.float32)
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_per_sample_rows_by_value(toy, ref, backend):
    """Per-sample rows of a mixed `tracks=`+`haps=` FigWigs, realigned: S0 7, S1 9."""
    ds = _hap_view(toy[backend], ref, "unassigned")
    for s_i, s in enumerate(SAMPLES):
        rows = _rows(ds[0, s_i][1])
        for ploid in (0, 1):
            got = rows[ploid]
            assert len(got) == len(_exp(backend, s, ploid))
            np.testing.assert_array_equal(got, _UNASSIGNED[s])


def test_hap_ploidy_mismatch_on_open_raises(toy, ref, tmp_path):
    p = tmp_path / "ds.gvl"
    shutil.copytree(toy.svar1, p)
    m = p / "hap_intervals" / "atac" / "meta.json"
    meta = json.loads(m.read_text())
    meta["ploidy"] = 3
    m.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="ploidy 3.*'atac'|'atac'.*ploidy 3"):
        gvl.Dataset.open(p, reference=ref)


def test_svar2_readbound_track_offsets_length_checked(toy, ref, monkeypatch):
    """The read-bound FFI rejects a `track_offsets` of the wrong length (ValueError)."""
    from genvarloader._dataset import _svar2_haps

    real = _svar2_haps.shift_and_realign_tracks_from_svar2_readbound

    def short_offsets(*args, **kw):
        args = list(args)
        args[11] = args[11][:-1]  # track_offsets
        return real(*args, **kw)

    monkeypatch.setattr(
        _svar2_haps, "shift_and_realign_tracks_from_svar2_readbound", short_offsets
    )
    for track in ("atac", "h1"):  # per_hap and per-query
        with pytest.raises(ValueError, match="track_offsets"):
            _hap_view(toy.svar2, ref, track)[0, 0]


# ------------------------------------- identical haps == per-sample, every fill/mode


_FILLS = {
    "repeat5p": gvl.Repeat5p(),
    "repeat5p_norm": gvl.Repeat5pNormalized(),
    "constant": gvl.Constant(-1.0),
    "flank": gvl.FlankSample(flank_width=2),
    "interpolate": gvl.Interpolate(order=1),
}


@pytest.fixture(scope="module")
def written_rich(tmp_path_factory):
    """The svar3-parity BED/VCF (3 contigs, 3 samples, many indels), max_jitter 3,
    written per backend with `BigWigs("bw")` and `FigWigs(haps={"hx": ("h1", "h2")})`
    where h1 == h2 == the bw signal (distinct per base and sample, with gaps)."""
    from genoray import VCF, SparseVar, SparseVar3, _core
    from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec

    from tests.dataset.test_svar3_dataset import _BED as RBED
    from tests.dataset.test_svar3_dataset import _MAX_JITTER
    from tests.dataset.test_svar3_dataset import _REF as RREF
    from tests.dataset.test_svar3_dataset import _vcf_text as rich_vcf

    d = tmp_path_factory.mktemp("hap_rich")
    ref = d / "ref.fa"
    ref.write_text("".join(f">{c}\n{s}\n" for c, s in RREF.items()))
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(rich_vcf())
    bcf = d / "in.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    samples = ["S0", "S1", "S2"]
    sizes = {c: len(s) for c, s in RREF.items()}
    bws, fws = {}, []
    for i, s in enumerate(samples):
        sig = {}
        for ci, (c, seq) in enumerate(RREF.items()):
            j = np.arange(len(seq))
            v = (1000 * ci + j + 0.25 * i + 1).astype(np.float32)
            v[j % 7 == 3] = 0  # gaps
            sig[c] = v
        bws[s] = str(write_bw(d / f"{s}.bw", sizes, sig))
        fws.append(write_fw(d / f"{s}.fw", sizes, {"h1": sig, "h2": sig}, sample=s))

    s1 = d / "store.svar"
    SparseVar.from_vcf(s1, VCF(bcf), max_mem="64m", overwrite=True)
    s2 = d / "store.svar2"
    _core.run_conversion_pipeline(
        vcf_path=str(bcf),
        reference_path=str(ref),
        output_dir=str(s2),
        regions=RegionSpec(chroms=list(RREF), samples=samples),
        fields=FieldSpec(),
        plan=PlanSettings(
            chunk_size=25_000, max_threads=1, long_allele_capacity=8 * 1024 * 1024
        ),
        ploidy=2,
    )
    s3 = d / "store.svar3"
    SparseVar3.from_vcf(s3, bcf, reference=ref, samples=None, overwrite=True)
    out = {}
    for backend, store in {"svar1": s1, "svar2": s2, "svar3": s3}.items():
        p = d / f"{backend}.gvl"
        gvl.write(
            p,
            RBED,
            variants=store,
            tracks=[
                gvl.BigWigs("bw", bws),
                gvl.FigWigs(fws, haps={"hx": ("h1", "h2")}),
            ],
            max_jitter=_MAX_JITTER,
        )
        out[backend] = p
    return out, ref


def _check_identical_haps(written_rich, backend, fill, stride):
    """Compare HAP vs per-sample tracks over the (len, jitter, rc_neg, det) grid.

    ``stride`` thins the grid: the fast tier checks every ``len(_FILLS)``-th
    combination, rotated by the fill's index, so that across the fills every
    combination is still exercised per backend; the slow tier uses ``stride=1``.
    """
    from tests.dataset.test_svar3_dataset import _assert_same

    paths, ref = written_rich
    ols: list = ["ragged", "variable"] + ([] if backend == "svar2" else [50, 7])
    rcs = [False] if backend == "svar2" else [True, False]
    grid = list(product(ols, (0, 3), rcs, (True, False)))
    offset = list(_FILLS).index(fill) % stride
    for ol, jitter, rc_neg, det in grid[offset::stride]:
        bw, hx = (
            gvl.Dataset.open(paths[backend], reference=ref, rng=1234)
            .with_seqs("haplotypes")
            .with_settings(jitter=jitter, deterministic=det, rc_neg=rc_neg)
            .with_len(ol)
            .with_tracks(n)
            .with_insertion_fill(_FILLS[fill])
            for n in ("bw", "hx")
        )
        for _ in range(2):  # the second batch draws from an advanced rng
            _assert_same(bw[:, :][1], hx[:, :][1])
        idx = [1, 9, 11, 14]
        _assert_same(bw[idx, [0, 2, 1, 0]][1], hx[idx, [0, 2, 1, 0]][1])


@pytest.mark.parametrize("fill", list(_FILLS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_identical_haps_byte_identical_to_per_sample(written_rich, backend, fill):
    """With h1 == h2 == bw, the HAP track equals the per-sample track byte for byte
    over every output length, jitter, rc_neg and determinism (svar2: ragged/variable,
    rc_neg False only). The jitter is at most 3 (max_jitter 3), so the SVAR1 short
    output panic at jitter 10 (#458) is not reached and nothing is skipped.

    Fast tier: a rotating 1-in-``len(_FILLS)`` slice of the grid per fill (the
    union over fills is the full grid); the full grid per fill is the slow test.
    """
    _check_identical_haps(written_rich, backend, fill, stride=len(_FILLS))


@pytest.mark.slow
@pytest.mark.parametrize("fill", list(_FILLS))
@pytest.mark.parametrize("backend", BACKENDS)
def test_identical_haps_byte_identical_to_per_sample_full_grid(
    written_rich, backend, fill
):
    """Every fill x the full (len, jitter, rc_neg, deterministic) grid."""
    _check_identical_haps(written_rich, backend, fill, stride=1)
