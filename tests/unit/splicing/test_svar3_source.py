from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import pytest
from genoray import SparseVar3
from numpy.typing import NDArray
from seqpro.rag import Ragged

import genvarloader as gvl
from genvarloader._splicing._ir import (
    REQUIRED_DELTA_COLUMNS,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
)
from genvarloader._splicing._materialize import predict_splicing
from genvarloader._splicing._protocols import SplicePredictionSource
from genvarloader._splicing.adapters._svar3 import Svar3SpliceSource


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found is not None:
        return found
    candidate = Path(sys.executable).parent / name
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(f"Could not locate {name!r} on PATH or next to Python.")


def _bgzip_and_index(vcf_path: Path) -> Path:
    gz_path = vcf_path.with_suffix(".vcf.gz")
    with open(gz_path, "wb") as out:
        subprocess.check_call([_tool("bgzip"), "-c", str(vcf_path)], stdout=out)
    subprocess.check_call([_tool("tabix"), "-p", "vcf", str(gz_path)])
    return gz_path


@pytest.fixture
def mini_svar3(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny .svar3 store with OpenSpliceAI INFO fields and FORMAT/HAP_DG."""
    ref_seq = "A" * 120
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref_seq}\n")

    vcf = tmp_path / "vars.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=120>",
                '##INFO=<ID=DS_DG,Number=1,Type=Float,Description="donor gain">',
                '##INFO=<ID=DP_DG,Number=1,Type=Integer,Description="donor gain pos">',
                '##INFO=<ID=DS_DL,Number=1,Type=Float,Description="donor loss">',
                '##INFO=<ID=DP_DL,Number=1,Type=Integer,Description="donor loss pos">',
                '##INFO=<ID=DS_AG,Number=1,Type=Float,Description="acceptor gain">',
                '##INFO=<ID=DP_AG,Number=1,Type=Integer,Description="acceptor gain pos">',
                '##INFO=<ID=DS_AL,Number=1,Type=Float,Description="acceptor loss">',
                '##INFO=<ID=DP_AL,Number=1,Type=Integer,Description="acceptor loss pos">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                '##FORMAT=<ID=HAP_DG,Number=1,Type=Float,Description="per-sample donor gain">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
                "chr1\t20\t.\tA\tG\t.\t.\tDS_DG=0.8;DP_DG=-2;DS_DL=0.5;DP_DL=1;DS_AG=0.3;DP_AG=4;DS_AL=0.6;DP_AL=-3\tGT:HAP_DG\t1|0:0.9\t0|0:0.0",
                "chr1\t60\t.\tA\tC\t.\t.\tDS_DG=0.2;DP_DG=3;DS_DL=0.7;DP_DL=-1;DS_AG=0.4;DP_AG=-2;DS_AL=0.1;DP_AL=5\tGT:HAP_DG\t0|0:0.0\t0|1:0.75",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "vars.svar3"
    SparseVar3.from_vcf(
        svar3_path,
        gz,
        info_fields=[
            "DS_DG",
            "DP_DG",
            "DS_DL",
            "DP_DL",
            "DS_AG",
            "DP_AG",
            "DS_AL",
            "DP_AL",
        ],
        format_fields=["HAP_DG"],
        overwrite=True,
    )
    return svar3_path, fasta


def test_svar3_source_protocol_and_flags(mini_svar3: tuple[Path, Path]) -> None:
    svar3_path, _ = mini_svar3
    src = Svar3SpliceSource(svar3_path, preset="openspliceai")
    assert isinstance(src, SplicePredictionSource)
    assert src.is_sample_agnostic is False
    assert src.metadata.score_scale is ScoreScale.PROBABILITY
    assert src.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY
    assert src.metadata.conditions == ("agnostic",)


def test_svar3_source_preset_per_haplotype_and_signs(
    mini_svar3: tuple[Path, Path],
) -> None:
    svar3_path, _ = mini_svar3
    src = Svar3SpliceSource(svar3_path, preset="openspliceai")
    regions = np.array([[0, 0, 100]], dtype=np.int32)
    preds = src.fetch(regions, contig_names=["chr1"], samples=["S0", "S1"], ploidy=2)

    # B=1, S=2, P=2 -> 4 predictions in (region, sample, ploid) C-order
    assert len(preds) == 4
    # S0 hap0 carries pos=19 (VCF 1-based 20)
    d_s0_h0 = preds[0].deltas
    assert d_s0_h0 is not None
    df0 = d_s0_h0.table
    assert set(REQUIRED_DELTA_COLUMNS).issubset(df0.columns)
    assert set(df0["pos"].to_list()) == {19}
    by_ev0 = dict(zip(df0["event_type"].to_list(), df0["delta_score"].to_list()))
    assert by_ev0["donor_gain"] == pytest.approx(0.8)
    assert by_ev0["donor_loss"] == pytest.approx(-0.5)
    assert by_ev0["acceptor_gain"] == pytest.approx(0.3)
    assert by_ev0["acceptor_loss"] == pytest.approx(-0.6)
    pos_by_ev0 = dict(zip(df0["event_type"].to_list(), df0["delta_pos"].to_list()))
    assert pos_by_ev0 == {
        "donor_gain": -2,
        "donor_loss": 1,
        "acceptor_gain": 4,
        "acceptor_loss": -3,
    }

    # S0 hap1 and S1 hap0 carry no variants
    assert preds[1].deltas is not None and preds[1].deltas.table.height == 0
    assert preds[2].deltas is not None and preds[2].deltas.table.height == 0

    # S1 hap1 carries pos=59 (VCF 1-based 60)
    d_s1_h1 = preds[3].deltas
    assert d_s1_h1 is not None
    df3 = d_s1_h1.table
    assert set(df3["pos"].to_list()) == {59}
    by_ev3 = dict(zip(df3["event_type"].to_list(), df3["delta_score"].to_list()))
    assert by_ev3["donor_gain"] == pytest.approx(0.2)
    assert by_ev3["donor_loss"] == pytest.approx(-0.7)
    assert by_ev3["acceptor_gain"] == pytest.approx(0.4)
    assert by_ev3["acceptor_loss"] == pytest.approx(-0.1)


def test_svar3_source_format_field_map(mini_svar3: tuple[Path, Path]) -> None:
    svar3_path, _ = mini_svar3
    src = Svar3SpliceSource(
        svar3_path,
        field_map={"ds_dg": "FORMAT/HAP_DG", "dp_dg": "INFO/DP_DG"},
    )
    regions = np.array([[0, 0, 100]], dtype=np.int32)
    preds = src.fetch(regions, contig_names=["chr1"], samples=["S0", "S1"], ploidy=2)
    assert len(preds) == 4

    # S0 hap0 gets FORMAT/HAP_DG = 0.9
    df0 = preds[0].deltas.table  # type: ignore[union-attr]
    assert df0.height == 1
    assert df0["event_type"].to_list() == ["donor_gain"]
    assert df0["delta_score"].to_list()[0] == pytest.approx(0.9)
    assert df0["delta_pos"].to_list() == [-2]

    # S1 hap1 gets FORMAT/HAP_DG = 0.75
    df3 = preds[3].deltas.table  # type: ignore[union-attr]
    assert df3.height == 1
    assert df3["delta_score"].to_list()[0] == pytest.approx(0.75)
    assert df3["delta_pos"].to_list() == [3]


def test_svar3_source_missing_field_raises_with_available(
    mini_svar3: tuple[Path, Path],
) -> None:
    svar3_path, _ = mini_svar3
    with pytest.raises(ValueError, match="DS_DG") as exc_info:
        Svar3SpliceSource(svar3_path, field_map={"ds_dg": "INFO/NO_SUCH_FIELD"})
    assert "NO_SUCH_FIELD" in str(exc_info.value)
    assert "HAP_DG" in str(exc_info.value)


def test_svar3_source_auto_detects_openspliceai(
    mini_svar3: tuple[Path, Path],
) -> None:
    svar3_path, _ = mini_svar3
    src = Svar3SpliceSource(svar3_path)
    assert src.metadata.model_id == "svar3:openspliceai"
    assert src.metadata.conditions == ("agnostic",)
    regions = np.array([[0, 0, 100]], dtype=np.int32)
    preds = src.fetch(regions, contig_names=["chr1"], samples=["S0", "S1"], ploidy=2)
    assert len(preds) == 4
    assert preds[0].deltas is not None and preds[0].deltas.table.height == 4


def test_svar3_source_auto_detect_unknown_fields_raises(tmp_path: Path) -> None:
    vcf = tmp_path / "unknown.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=120>",
                '##INFO=<ID=FOO,Number=1,Type=Float,Description="unrelated">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0",
                "chr1\t20\t.\tA\tG\t.\t.\tFOO=1.0\tGT\t1|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "unknown.svar3"
    SparseVar3.from_vcf(svar3_path, gz, info_fields=["FOO"], overwrite=True)
    with pytest.raises(ValueError, match="auto-detect.*FOO"):
        Svar3SpliceSource(svar3_path)


def test_svar3_source_spliceai2_preset_and_autodetect(tmp_path: Path) -> None:
    vcf = tmp_path / "sa2.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=120>",
                '##INFO=<ID=donor_gain_delta_score_0,Number=1,Type=Float,Description="dg">',
                '##INFO=<ID=donor_gain_dist_0,Number=1,Type=Integer,Description="dg pos">',
                '##INFO=<ID=donor_loss_delta_score_0,Number=1,Type=Float,Description="dl">',
                '##INFO=<ID=donor_loss_dist_0,Number=1,Type=Integer,Description="dl pos">',
                '##INFO=<ID=acceptor_gain_delta_score_0,Number=1,Type=Float,Description="ag">',
                '##INFO=<ID=acceptor_gain_dist_0,Number=1,Type=Integer,Description="ag pos">',
                '##INFO=<ID=acceptor_loss_delta_score_0,Number=1,Type=Float,Description="al">',
                '##INFO=<ID=acceptor_loss_dist_0,Number=1,Type=Integer,Description="al pos">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0",
                "chr1\t20\t.\tA\tG\t.\t.\tdonor_gain_delta_score_0=0.7;donor_gain_dist_0=2;donor_loss_delta_score_0=0.4;donor_loss_dist_0=-1;acceptor_gain_delta_score_0=0.5;acceptor_gain_dist_0=3;acceptor_loss_delta_score_0=0.2;acceptor_loss_dist_0=0\tGT\t1|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "sa2.svar3"
    SparseVar3.from_vcf(
        svar3_path,
        gz,
        info_fields=[
            "donor_gain_delta_score_0",
            "donor_gain_dist_0",
            "donor_loss_delta_score_0",
            "donor_loss_dist_0",
            "acceptor_gain_delta_score_0",
            "acceptor_gain_dist_0",
            "acceptor_loss_delta_score_0",
            "acceptor_loss_dist_0",
        ],
        overwrite=True,
    )
    src = Svar3SpliceSource(svar3_path)
    assert src.metadata.model_id == "svar3:spliceai2"
    src_explicit = Svar3SpliceSource(svar3_path, preset="spliceai2")
    regions = np.array([[0, 0, 100]], dtype=np.int32)
    preds = src_explicit.fetch(regions, contig_names=["chr1"], samples=["S0"], ploidy=2)
    df0 = preds[0].deltas.table  # type: ignore[union-attr]
    by_ev = dict(zip(df0["event_type"].to_list(), df0["delta_score"].to_list()))
    assert by_ev["donor_gain"] == pytest.approx(0.7)
    assert by_ev["donor_loss"] == pytest.approx(-0.4)
    assert by_ev["acceptor_gain"] == pytest.approx(0.5)
    assert by_ev["acceptor_loss"] == pytest.approx(-0.2)


def test_svar3_source_pangolin_preset_discovers_tissues(tmp_path: Path) -> None:
    vcf = tmp_path / "pang.vcf"
    vcf.write_text(
        "\n".join(
            [
                "##fileformat=VCFv4.2",
                "##contig=<ID=chr1,length=120>",
                '##INFO=<ID=PANGOLIN_HEART_GAIN,Number=1,Type=Float,Description="hg">',
                '##INFO=<ID=PANGOLIN_HEART_GAIN_POS,Number=1,Type=Integer,Description="hgp">',
                '##INFO=<ID=PANGOLIN_LIVER_LOSS,Number=1,Type=Float,Description="ll">',
                '##INFO=<ID=PANGOLIN_LIVER_LOSS_POS,Number=1,Type=Integer,Description="llp">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0",
                "chr1\t25\t.\tA\tG\t.\t.\tPANGOLIN_HEART_GAIN=0.6;PANGOLIN_HEART_GAIN_POS=4;PANGOLIN_LIVER_LOSS=0.8;PANGOLIN_LIVER_LOSS_POS=-2\tGT\t1|0",
            ]
        )
        + "\n"
    )
    gz = _bgzip_and_index(vcf)
    svar3_path = tmp_path / "pang.svar3"
    SparseVar3.from_vcf(
        svar3_path,
        gz,
        info_fields=[
            "PANGOLIN_HEART_GAIN",
            "PANGOLIN_HEART_GAIN_POS",
            "PANGOLIN_LIVER_LOSS",
            "PANGOLIN_LIVER_LOSS_POS",
        ],
        overwrite=True,
    )
    src = Svar3SpliceSource(svar3_path, preset="pangolin")
    assert src.metadata.conditions == ("HEART", "LIVER")
    regions = np.array([[0, 0, 100]], dtype=np.int32)
    preds = src.fetch(regions, contig_names=["chr1"], samples=["S0"], ploidy=2)
    df0 = preds[0].deltas.table  # type: ignore[union-attr]
    rows = {
        (r["condition"], r["event_type"]): (r["delta_score"], r["delta_pos"])
        for r in df0.iter_rows(named=True)
    }
    assert rows[("HEART", "donor_gain")][0] == pytest.approx(0.6)
    assert rows[("HEART", "donor_gain")][1] == 4
    assert rows[("LIVER", "donor_loss")][0] == pytest.approx(-0.8)
    assert rows[("LIVER", "donor_loss")][1] == -2


def test_svar3_source_from_dataset(mini_svar3: tuple[Path, Path]) -> None:
    svar3_path, fasta = mini_svar3
    bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [100], "strand": ["+"]}
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)
    src = Svar3SpliceSource.from_dataset(ds, preset="openspliceai")
    regions = np.array([[0, 0, 100]], dtype=np.int32)
    preds = src.fetch(regions, contig_names=ds.contigs, samples=ds.samples, ploidy=2)
    assert len(preds) == 4
    assert preds[0].deltas is not None and preds[0].deltas.table.height == 4


def test_svar3_source_from_dataset_rejects_non_svar3(tmp_path: Path) -> None:
    class _FakeDataset:
        _seqs = object()

    with pytest.raises(ValueError, match="svar3"):
        Svar3SpliceSource.from_dataset(_FakeDataset(), preset="openspliceai")  # type: ignore[arg-type]


class _MockDeltaPredictor:
    def __init__(self) -> None:
        self._meta = SpliceMetadata(
            model_id="mock-delta",
            score_scale=ScoreScale.PROBABILITY,
            conditions=("agnostic",),
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._meta

    @property
    def context_flank(self) -> int:
        return 0

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        n = len(strands)
        out: list[SplicePrediction] = []
        for i in range(n):
            strand_str = "-" if int(strands[i]) == -1 else "+"
            df = pl.DataFrame(
                {
                    "chrom": ["chr1"],
                    "pos": pl.Series([10 + i], dtype=pl.Int32),
                    "ref": ["A"],
                    "alt": ["G"],
                    "strand": [strand_str],
                    "condition": ["agnostic"],
                    "event_type": ["donor_gain"],
                    "delta_score": pl.Series([0.5], dtype=pl.Float32),
                    "delta_pos": pl.Series([0], dtype=pl.Int32),
                }
            )
            out.append(
                SplicePrediction(metadata=self._meta, deltas=VariantDeltas(table=df))
            )
        return out


class _MockSitePredictor:
    def __init__(self) -> None:
        self._meta = SpliceMetadata(
            model_id="mock-site",
            score_scale=ScoreScale.PROBABILITY,
            conditions=("agnostic",),
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._meta

    @property
    def context_flank(self) -> int:
        return 0

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        out: list[SplicePrediction] = []
        for i in range(len(strands)):
            seq_len = len(seqs[i])
            donor = np.full((1, seq_len), 0.25, dtype=np.float32)
            acceptor = np.full((1, seq_len), 0.1, dtype=np.float32)
            out.append(
                SplicePrediction(
                    metadata=self._meta,
                    sites=SiteSignals(donor=donor, acceptor=acceptor),
                )
            )
        return out


def test_predict_splicing_writes_parquet(
    mini_svar3: tuple[Path, Path], tmp_path: Path
) -> None:
    svar3_path, fasta = mini_svar3
    bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "chromStart": [0, 20],
            "chromEnd": [50, 80],
            "strand": ["+", "-"],
        }
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)
    out_path = tmp_path / "preds.parquet"
    res = predict_splicing(
        ds,
        _MockDeltaPredictor(),
        out_path,
        format="parquet",
        batch_size=1,
    )
    assert res == out_path
    assert out_path.exists()
    df = pl.read_parquet(out_path)
    assert set(REQUIRED_DELTA_COLUMNS).issubset(df.columns)
    # 2 regions * 2 samples * 2 ploids = 8 haplotypes
    assert df.height == 8
    assert df["sample"].to_list() == ["S0", "S0", "S1", "S1", "S0", "S0", "S1", "S1"]
    assert df["ploid"].to_list() == [0, 1, 0, 1, 0, 1, 0, 1]
    assert df["strand"].to_list() == ["+", "+", "+", "+", "-", "-", "-", "-"]


def test_predict_splicing_sites_parquet(
    mini_svar3: tuple[Path, Path], tmp_path: Path
) -> None:
    svar3_path, fasta = mini_svar3
    bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [10], "strand": ["+"]}
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)
    out_path = tmp_path / "site_preds.parquet"
    res = predict_splicing(ds, _MockSitePredictor(), out_path, format="parquet")
    assert res == out_path
    df = pl.read_parquet(out_path)
    assert df.height == 4 * 10  # 1 region * 2 samples * 2 ploids * 10 bp
    assert {"donor", "acceptor", "pos", "condition"}.issubset(df.columns)


def test_svar3_source_invalid_field_map_key_raises(
    mini_svar3: tuple[Path, Path],
) -> None:
    svar3_path, _ = mini_svar3
    with pytest.raises(ValueError, match="ds_typo"):
        Svar3SpliceSource(svar3_path, field_map={"ds_typo": "INFO/DS_DG"})


def test_predict_splicing_pads_context_flank(
    mini_svar3: tuple[Path, Path], tmp_path: Path
) -> None:
    svar3_path, fasta = mini_svar3
    bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "chromStart": [2, 10],
            "chromEnd": [12, 20],
            "strand": ["+", "-"],
        }
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)
    seen_seqs: list[bytes] = []

    class _FlankRecordingPredictor(_MockDeltaPredictor):
        @property
        def context_flank(self) -> int:
            return 5

        def predict(
            self,
            seqs: Sequence[bytes] | Ragged[np.bytes_],
            strands: NDArray[np.int8],
            *,
            conditions: Sequence[str] | None = None,
        ) -> list[SplicePrediction]:
            seen_seqs.extend(bytes(s) for s in seqs)  # type: ignore[arg-type]
            return super().predict(seqs, strands, conditions=conditions)

    out_path = tmp_path / "flank_preds.parquet"
    predict_splicing(ds, _FlankRecordingPredictor(), out_path, format="parquet")
    assert len(seen_seqs) == 8
    # Region 0 [2, 12) with flank 5 -> left flank [-3, 2) has 3 N's + 2 A's
    assert len(seen_seqs[0]) == 10 + 2 * 5
    assert seen_seqs[0].startswith(b"NNNAA")
    assert seen_seqs[0].endswith(b"AAAAA")
    # Region 1 [10, 20) '-' strand (rc_neg=True) -> revcomp of A ref is T
    assert len(seen_seqs[4]) == 10 + 2 * 5
    assert seen_seqs[4].startswith(b"TTTTT")
    assert seen_seqs[4].endswith(b"TTTTT")


def test_predict_splicing_zarr_missing_raises_import_error(
    mini_svar3: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    real_import = builtins.__import__

    def _block_zarr(name: str, *args: object, **kwargs: object) -> object:
        if name == "zarr" or name.startswith("zarr."):
            raise ImportError("No module named 'zarr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_zarr)
    svar3_path, fasta = mini_svar3
    bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [10], "strand": ["+"]}
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)
    with pytest.raises(ImportError, match="zarr"):
        predict_splicing(
            ds, _MockDeltaPredictor(), tmp_path / "out.zarr", format="zarr"
        )


def test_predict_splicing_writes_zarr(
    mini_svar3: tuple[Path, Path], tmp_path: Path
) -> None:
    zarr = pytest.importorskip("zarr")
    svar3_path, fasta = mini_svar3
    bed = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [10], "strand": ["+"]}
    )
    ds = gvl.Dataset.from_svar3(svar3_path, bed, reference=fasta)
    out_path = tmp_path / "preds.zarr"
    res = predict_splicing(ds, _MockDeltaPredictor(), out_path, format="zarr")
    assert res == out_path
    root = zarr.open_group(str(out_path), mode="r")
    assert "metadata" in root.attrs
    assert "deltas" in root
    assert len(root["deltas"]["chrom"]) == 4
