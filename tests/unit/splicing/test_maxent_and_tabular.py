from __future__ import annotations

import gzip
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
from genvarloader._splicing._ir import (
    REQUIRED_DELTA_COLUMNS,
    ScoreScale,
    SiteAnchor,
    SpliceMetadata,
)
from genvarloader._splicing._protocols import SplicePredictionSource, SplicePredictor
from genvarloader._splicing.adapters._maxent import MaxEntScanPredictor
from genvarloader._splicing.adapters._tabular import (
    from_spliceai2_tsv,
    from_table,
    from_vcf,
    from_zarr,
)


class TestMaxEntScanPredictor:
    def test_satisfies_protocol_and_metadata(self) -> None:
        pred = MaxEntScanPredictor(
            score5_fn=lambda s: 8.5,
            score3_fn=lambda s: 7.2,
        )
        assert isinstance(pred, SplicePredictor)
        assert pred.context_flank == 20
        assert pred.metadata.model_id == "maxentscan"
        assert pred.metadata.score_scale is ScoreScale.LOG2_ODDS
        assert pred.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY
        assert pred.metadata.coord_space == "haplotype"
        assert pred.metadata.conditions == ("agnostic",)

    def test_scores_canonical_gt_and_ag_at_exonic_boundary(self) -> None:
        seen_5: list[str] = []
        seen_3: list[str] = []

        def fake_score5(seq: str) -> float:
            seen_5.append(seq)
            assert len(seq) == 9
            assert seq[3:5] == "GT"
            return 9.25

        def fake_score3(seq: str) -> float:
            seen_3.append(seq)
            assert len(seq) == 23
            assert seq[18:20] == "AG"
            return 6.75

        pred = MaxEntScanPredictor(
            score5_fn=fake_score5,
            score3_fn=fake_score3,
            canonical_dinucleotides_only=True,
        )

        # Build padded sequence: flank(20) + inner(20) + flank(20) = 60 bp
        # Use all 'C' background so no accidental GT/AG dinucleotides occur.
        flank = pred.context_flank
        inner = bytearray(b"C" * 20)
        # Canonical donor at inner EXONIC_BOUNDARY pos=4 -> GT at inner[5:7]
        inner[5:7] = b"gt"  # lowercase to verify case-insensitivity
        # Canonical acceptor at inner EXONIC_BOUNDARY pos=15 -> AG at inner[13:15]
        inner[13:15] = b"ag"
        seq = b"C" * flank + bytes(inner) + b"C" * flank

        out = pred.predict([seq], np.array([1], dtype=np.int8))
        assert len(out) == 1
        sites = out[0].sites
        assert sites is not None
        assert sites.donor is not None
        assert sites.acceptor is not None
        assert sites.donor.shape == (1, 20)
        assert sites.acceptor.shape == (1, 20)

        assert sites.donor[0, 4] == pytest.approx(9.25)
        assert np.isnan(sites.donor[0, 5])
        assert sites.acceptor[0, 15] == pytest.approx(6.75)
        assert np.isnan(sites.acceptor[0, 14])
        assert len(seen_5) == 1
        assert len(seen_3) == 1
        assert seen_5[0] == "CCCGTCCCC"
        assert seen_3[0] == "CCCCCCCCCCGTCCCCCCAGCCC"

    def test_non_acgt_bases_return_nan_without_calling_scorer(self) -> None:
        calls = 0

        def strict_score5(seq: str) -> float:
            nonlocal calls
            calls += 1
            if any(ch not in "ACGT" for ch in seq):
                raise SystemExit("maxentpy sys.exit simulation")
            return 5.0

        def strict_score3(seq: str) -> float:
            nonlocal calls
            calls += 1
            if any(ch not in "ACGT" for ch in seq):
                raise SystemExit("maxentpy sys.exit simulation")
            return 4.0

        pred = MaxEntScanPredictor(
            score5_fn=strict_score5,
            score3_fn=strict_score3,
        )
        flank = pred.context_flank
        inner = bytearray(b"C" * 20)
        # Donor at pos=4 (GT at 5:7), poisoned with N at 6? No, keep GT intact and put N at pos=3
        inner[3] = ord("N")
        inner[5:7] = b"GT"
        # Acceptor at pos=15 (AG at 13:15), poisoned with IUPAC R at 10
        inner[10] = ord("R")
        inner[13:15] = b"AG"
        # Also a second acceptor at pos=18 with Y at 19
        inner[16:18] = b"AG"
        inner[19] = ord("Y")

        seq = b"C" * flank + bytes(inner) + b"C" * flank
        out = pred.predict([seq], np.array([1], dtype=np.int8))
        sites = out[0].sites
        assert sites is not None
        assert sites.donor is not None
        assert sites.acceptor is not None
        assert np.isnan(sites.donor[0, 4])
        assert np.isnan(sites.acceptor[0, 15])
        assert np.isnan(sites.acceptor[0, 18])
        assert calls == 0

    def test_min_score_masks_below_threshold(self) -> None:
        pred = MaxEntScanPredictor(
            score5_fn=lambda s: 2.0 if s[2] == "A" else 8.0,
            score3_fn=lambda s: 1.0,
            min_score=5.0,
        )
        flank = pred.context_flank
        inner = bytearray(b"C" * 20)
        inner[4] = ord("A")
        inner[5:7] = b"GT"
        inner[12:14] = b"GT"
        seq = b"C" * flank + bytes(inner) + b"C" * flank
        out = pred.predict([seq], np.array([1], dtype=np.int8))
        sites = out[0].sites
        assert sites is not None and sites.donor is not None
        assert np.isnan(sites.donor[0, 4])
        assert sites.donor[0, 11] == pytest.approx(8.0)

    def test_missing_maxentpy_raises_actionable_importerror(self) -> None:
        pred = MaxEntScanPredictor()
        flank = pred.context_flank
        seq = b"C" * (2 * flank + 10)
        with patch.dict(
            sys.modules,
            {"maxentpy": None, "maxentpy.maxent_fast": None, "maxentpy.maxent": None},
        ):
            with pytest.raises(ImportError, match="maxentpy"):
                pred.predict([seq], np.array([1], dtype=np.int8))

    def test_short_sequence_raises_value_error(self) -> None:
        pred = MaxEntScanPredictor(score5_fn=lambda s: 1.0, score3_fn=lambda s: 1.0)
        with pytest.raises(ValueError, match="context_flank"):
            pred.predict([b"ACGT" * 5], np.array([1], dtype=np.int8))


class TestFromVcf:
    def test_parses_openspliceai_and_spliceai_vcf_normalized(
        self, tmp_path: Path
    ) -> None:
        vcf_path = tmp_path / "test.vcf.gz"
        content = (
            "\n".join(
                [
                    "##fileformat=VCFv4.2",
                    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
                    "chr1\t101\t.\tA\tG\t.\tPASS\tSpliceAI=G|GENE1|0.10|0.40|0.80|0.25|5|-2|10|0",
                    "chr1\t500\t.\tC\tT\t.\tPASS\tSpliceAI=T|GENE2|0.00|0.00|0.90|0.00|0|0|-3|0",
                ]
            )
            + "\n"
        )
        with gzip.open(vcf_path, "wt") as fh:
            fh.write(content)

        for fmt in ("openspliceai", "spliceai"):
            src = from_vcf(vcf_path, format=fmt)
            assert isinstance(src, SplicePredictionSource)
            assert src.is_sample_agnostic is True
            assert src.metadata.model_id == fmt
            assert src.metadata.coord_space == "genomic"
            assert src.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY

            regions = np.array([[0, 50, 200, 1]], dtype=np.int32)
            preds = src.fetch(regions, ["chr1"], ["s1"], ploidy=2)
            assert len(preds) == 1
            deltas = preds[0].deltas
            assert deltas is not None
            df = deltas.table
            assert all(c in df.columns for c in REQUIRED_DELTA_COLUMNS)
            # 1-based POS 101 -> 0-based 100
            assert df["pos"].unique().to_list() == [100]

            by_event = {
                row["event_type"]: (row["delta_score"], row["delta_pos"])
                for row in df.iter_rows(named=True)
            }
            assert by_event["acceptor_gain"] == (pytest.approx(0.10), 5)
            assert by_event["acceptor_loss"] == (pytest.approx(-0.40), -2)
            assert by_event["donor_gain"] == (pytest.approx(0.80), 10)
            assert by_event["donor_loss"] == (pytest.approx(-0.25), 0)

    def test_parses_pangolin_vcf(self, tmp_path: Path) -> None:
        vcf_path = tmp_path / "pangolin.vcf"
        vcf_path.write_text(
            "\n".join(
                [
                    "##fileformat=VCFv4.2",
                    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
                    "chr2\t201\t.\tG\tA\t.\tPASS\tPangolin=ENSG00001|-4:0.75|12:-0.35|Warnings:",
                ]
            )
            + "\n"
        )
        src = from_vcf(vcf_path, format="pangolin")
        assert src.is_sample_agnostic is True
        regions = np.array([[0, 100, 300, 1]], dtype=np.int32)
        preds = src.fetch(regions, ["chr2"], ["s1"], ploidy=1)
        df = preds[0].deltas.table  # type: ignore[union-attr]
        assert df.height == 2
        assert df["pos"].unique().to_list() == [200]
        rows = sorted(df.iter_rows(named=True), key=lambda r: r["delta_pos"])
        assert rows[0]["event_type"] == "donor_gain"
        assert rows[0]["delta_score"] == pytest.approx(0.75)
        assert rows[0]["delta_pos"] == -4
        assert rows[1]["event_type"] == "donor_loss"
        assert rows[1]["delta_score"] == pytest.approx(-0.35)
        assert rows[1]["delta_pos"] == 12


class TestFromSpliceAI2Tsv:
    def test_parses_site_and_junction_topk_columns(self, tmp_path: Path) -> None:
        tsv_path = tmp_path / "sample.spliceai2.tsv"
        header = [
            "chrom",
            "pos",
            "ref",
            "alt",
            "donor_gain_delta_score_0",
            "donor_gain_ref_score_0",
            "donor_gain_alt_score_0",
            "donor_gain_dist_0",
            "acceptor_loss_delta_score_0",
            "acceptor_loss_ref_score_0",
            "acceptor_loss_alt_score_0",
            "acceptor_loss_dist_0",
            "jxn_gain_delta_score_0",
            "jxn_gain_ref_score_0",
            "jxn_gain_alt_score_0",
            "jxn_gain_donor_dist_0",
            "jxn_gain_acceptor_dist_0",
            "jxn_loss_delta_score_0",
            "jxn_loss_ref_score_0",
            "jxn_loss_alt_score_0",
            "jxn_loss_donor_dist_0",
            "jxn_loss_acceptor_dist_0",
        ]
        row = [
            "chr1",
            "1001",
            "A",
            "T",
            "0.65",
            "0.10",
            "0.75",
            "5",
            "0.55",
            "0.80",
            "0.25",
            "-2",
            "0.70",
            "0.05",
            "0.75",
            "5",
            "105",
            "0.40",
            "0.60",
            "0.20",
            "-10",
            "90",
        ]
        tsv_path.write_text("\t".join(header) + "\n" + "\t".join(row) + "\n")

        src = from_spliceai2_tsv(tsv_path)
        assert isinstance(src, SplicePredictionSource)
        assert src.is_sample_agnostic is True
        assert src.metadata.model_id == "spliceai2"

        regions = np.array([[0, 900, 1100, 1]], dtype=np.int32)
        preds = src.fetch(regions, ["chr1"], ["s1"], ploidy=1)
        df = preds[0].deltas.table  # type: ignore[union-attr]
        assert df["pos"].unique().to_list() == [1000]
        by_event = {r["event_type"]: r for r in df.iter_rows(named=True)}
        assert set(by_event) == {"donor_gain", "acceptor_loss", "jxn_gain", "jxn_loss"}
        assert by_event["donor_gain"]["delta_score"] == pytest.approx(0.65)
        assert by_event["donor_gain"]["ref_score"] == pytest.approx(0.10)
        assert by_event["donor_gain"]["alt_score"] == pytest.approx(0.75)
        assert by_event["donor_gain"]["delta_pos"] == 5
        assert by_event["acceptor_loss"]["delta_score"] == pytest.approx(-0.55)
        assert by_event["jxn_gain"]["delta_score"] == pytest.approx(0.70)
        assert by_event["jxn_gain"]["donor_pos"] == 1005
        assert by_event["jxn_gain"]["acceptor_pos"] == 1105
        assert by_event["jxn_loss"]["delta_score"] == pytest.approx(-0.40)


class TestFromTable:
    def test_renames_columns_and_normalizes_anchor_and_one_based(self) -> None:
        df = pl.DataFrame(
            {
                "chr": ["chr1", "chr1"],
                "bp": [101, 201],
                "cond": ["brain", "brain"],
                "d": [0.9, 0.0],
                "a": [0.0, 0.8],
                "strand": ["+", "+"],
            }
        )
        meta = SpliceMetadata(
            model_id="custom",
            score_scale=ScoreScale.PROBABILITY,
            conditions=("brain",),
            coord_space="genomic",
            site_anchor=SiteAnchor.INTRONIC_BOUNDARY,
        )
        src = from_table(
            df,
            kind="sites",
            metadata=meta,
            columns={
                "chr": "chrom",
                "bp": "pos",
                "cond": "condition",
                "d": "donor",
                "a": "acceptor",
            },
            one_based=True,
        )
        assert src.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY
        regions = np.array([[0, 50, 250, 1]], dtype=np.int32)
        preds = src.fetch(regions, ["chr1"], ["s1"], ploidy=1)
        sites = preds[0].sites
        assert sites is not None
        assert sites.positions is not None
        # 1-based 101 -> 0-based 100 -> INTRONIC_BOUNDARY donor on +1 -> 99
        # 1-based 201 -> 0-based 200 -> INTRONIC_BOUNDARY acceptor on +1 -> 201
        assert sites.positions.tolist() == [99, 201]

    def test_junctions_table(self) -> None:
        df = pl.DataFrame(
            {
                "chrom": ["chr1", "chr1"],
                "intron_start": [100, 300],
                "intron_end": [200, 450],
                "condition": ["agnostic", "agnostic"],
                "score": [2.5, -1.0],
            }
        )
        meta = SpliceMetadata(
            model_id="custom_jxn",
            score_scale=ScoreScale.LOGIT,
            conditions=("agnostic",),
            coord_space="genomic",
        )
        src = from_table(df, kind="junctions", metadata=meta)
        regions = np.array([[0, 50, 500, 1]], dtype=np.int32)
        preds = src.fetch(regions, ["chr1"], ["s1"], ploidy=1)
        jxn = preds[0].junctions
        assert jxn is not None
        assert jxn.intron_starts.tolist() == [100, 300]
        assert jxn.intron_ends.tolist() == [200, 450]
        assert jxn.scores.shape == (1, 2)
        assert jxn.scores[0, 0] == pytest.approx(2.5)

    def test_missing_required_columns_raises_value_error(self) -> None:
        df = pl.DataFrame({"chrom": ["chr1"], "pos": [10]})
        meta = SpliceMetadata(
            model_id="custom",
            score_scale=ScoreScale.PROBABILITY,
            conditions=("agnostic",),
        )
        with pytest.raises(ValueError, match="missing required columns"):
            from_table(df, kind="deltas", metadata=meta)


class TestFromZarr:
    def test_missing_zarr_raises_actionable_importerror(self, tmp_path: Path) -> None:
        with patch.dict(sys.modules, {"zarr": None}):
            with pytest.raises(ImportError, match="zarr"):
                from_zarr(tmp_path / "missing.zarr")

    def test_reads_synthetic_zarr_store(self, tmp_path: Path) -> None:
        zarr = pytest.importorskip("zarr")
        store_path = tmp_path / "preds.zarr"
        grp = zarr.open_group(str(store_path), mode="w")
        grp.attrs["metadata"] = {
            "model_id": "test_zarr",
            "score_scale": "probability",
            "conditions": ["c0", "c1"],
            "coord_space": "haplotype",
            "site_anchor": "exonic_boundary",
        }
        grp.attrs["is_sample_agnostic"] = False
        # shape (B=1, S=2, P=1, C=2, L=8)
        arr = np.arange(1 * 2 * 1 * 2 * 8, dtype=np.float32).reshape(1, 2, 1, 2, 8)
        grp.create_dataset("donor", data=arr)

        src = from_zarr(store_path)
        assert isinstance(src, SplicePredictionSource)
        assert src.is_sample_agnostic is False
        assert src.metadata.conditions == ("c0", "c1")
        regions = np.array([[0, 0, 8, 1]], dtype=np.int32)
        preds = src.fetch(regions, ["chr1"], ["s0", "s1"], ploidy=1)
        assert len(preds) == 2
        assert preds[0].sites is not None and preds[0].sites.donor is not None
        assert preds[0].sites.donor.shape == (2, 8)
        np.testing.assert_allclose(preds[1].sites.donor, arr[0, 1, 0])  # type: ignore[union-attr]
