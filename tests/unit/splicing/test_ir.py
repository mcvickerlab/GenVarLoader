from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import polars as pl
import pytest
import seqpro as sp

from genvarloader._splicing import (
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SplicedIsoforms,
    SpliceDecoder,
    SpliceMetadata,
    SplicePrediction,
    SplicePredictionSource,
    SplicePredictor,
    VariantDeltas,
    normalize_site_positions,
)


def _valid_deltas() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "chrom": ["chr1"],
            "pos": [100],
            "ref": ["A"],
            "alt": ["G"],
            "strand": ["+"],
            "condition": ["agnostic"],
            "event_type": ["donor_gain"],
            "delta_score": [0.5],
            "delta_pos": [2],
        }
    )


class TestSpliceMetadata:
    def test_defaults(self) -> None:
        meta = SpliceMetadata(model_id="test", score_scale=ScoreScale.PROBABILITY)
        assert meta.conditions == ("agnostic",)
        assert meta.coord_space == "haplotype"
        assert meta.site_anchor is SiteAnchor.EXONIC_BOUNDARY
        assert meta.assembly is None
        assert meta.annotation_version is None

    def test_empty_conditions_raises(self) -> None:
        with pytest.raises(ValueError, match="conditions"):
            SpliceMetadata(
                model_id="test",
                score_scale=ScoreScale.PROBABILITY,
                conditions=(),
            )


class TestSiteSignals:
    def test_all_none_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            SiteSignals()

    def test_condition_mismatch_raises_in_prediction(self) -> None:
        meta = SpliceMetadata(
            model_id="pangolin",
            score_scale=ScoreScale.PROBABILITY,
            conditions=("heart", "liver"),
        )
        sites = SiteSignals(donor=np.zeros((1, 10), dtype=np.float32))
        with pytest.raises(ValueError, match="condition"):
            SplicePrediction(metadata=meta, sites=sites)

    def test_sparse_positions_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="positions"):
            SiteSignals(
                donor=np.zeros((1, 3), dtype=np.float32),
                positions=np.array([1, 2], dtype=np.int32),
            )

    def test_mismatched_signal_shapes_raises(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            SiteSignals(
                donor=np.zeros((1, 5), dtype=np.float32),
                acceptor=np.zeros((1, 6), dtype=np.float32),
            )

    def test_valid_sparse_signals(self) -> None:
        sites = SiteSignals(
            donor=np.array([[0.1, 0.9]], dtype=np.float32),
            acceptor=np.array([[0.8, 0.2]], dtype=np.float32),
            positions=np.array([10, 50], dtype=np.int32),
        )
        assert sites.donor is not None
        assert sites.donor.shape == (1, 2)


class TestJunctionEdges:
    def test_end_le_start_raises(self) -> None:
        with pytest.raises(ValueError, match="intron_ends"):
            JunctionEdges(
                intron_starts=np.array([10, 20], dtype=np.int32),
                intron_ends=np.array([10, 30], dtype=np.int32),
                scores=np.zeros((1, 2), dtype=np.float32),
            )
        with pytest.raises(ValueError, match="intron_ends"):
            JunctionEdges(
                intron_starts=np.array([25], dtype=np.int32),
                intron_ends=np.array([20], dtype=np.int32),
                scores=np.zeros((1, 1), dtype=np.float32),
            )

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="length|shape"):
            JunctionEdges(
                intron_starts=np.array([10, 20], dtype=np.int32),
                intron_ends=np.array([15, 30], dtype=np.int32),
                scores=np.zeros((1, 1), dtype=np.float32),
            )

    def test_condition_mismatch_raises_in_prediction(self) -> None:
        meta = SpliceMetadata(
            model_id="spliceai2",
            score_scale=ScoreScale.LOGIT,
            conditions=("c1", "c2"),
        )
        jxns = JunctionEdges(
            intron_starts=np.array([10], dtype=np.int32),
            intron_ends=np.array([50], dtype=np.int32),
            scores=np.zeros((1, 1), dtype=np.float32),
        )
        with pytest.raises(ValueError, match="condition"):
            SplicePrediction(metadata=meta, junctions=jxns)


class TestVariantDeltas:
    def test_valid(self) -> None:
        vd = VariantDeltas(table=_valid_deltas())
        assert vd.table.height == 1

    def test_missing_required_column_raises(self) -> None:
        df = _valid_deltas().drop("delta_pos")
        with pytest.raises(ValueError, match="delta_pos"):
            VariantDeltas(table=df)

    def test_invalid_event_type_raises(self) -> None:
        df = _valid_deltas().with_columns(pl.lit("unknown_event").alias("event_type"))
        with pytest.raises(ValueError, match="event_type"):
            VariantDeltas(table=df)

    def test_all_valid_event_types_accepted(self) -> None:
        events = [
            "donor_gain",
            "donor_loss",
            "acceptor_gain",
            "acceptor_loss",
            "jxn_gain",
            "jxn_loss",
            "exon_psi",
        ]
        n = len(events)
        df = pl.DataFrame(
            {
                "chrom": ["chr1"] * n,
                "pos": list(range(n)),
                "ref": ["A"] * n,
                "alt": ["G"] * n,
                "strand": ["+"] * n,
                "condition": ["agnostic"] * n,
                "event_type": events,
                "delta_score": [0.1] * n,
                "delta_pos": [0] * n,
            }
        )
        vd = VariantDeltas(table=df)
        assert vd.table.height == n


class TestSplicePrediction:
    def test_empty_prediction_raises(self) -> None:
        meta = SpliceMetadata(model_id="test", score_scale=ScoreScale.PROBABILITY)
        with pytest.raises(ValueError, match="at least one"):
            SplicePrediction(metadata=meta)

    def test_valid_with_sites(self) -> None:
        meta = SpliceMetadata(model_id="test", score_scale=ScoreScale.PROBABILITY)
        sites = SiteSignals(donor=np.zeros((1, 8), dtype=np.float32))
        pred = SplicePrediction(metadata=meta, sites=sites)
        assert pred.sites is sites
        assert pred.junctions is None
        assert pred.deltas is None


class TestNormalizeSitePositions:
    def test_intronic_to_exonic_plus_strand(self) -> None:
        pos = np.array([10, 50], dtype=np.int32)
        donor = normalize_site_positions(
            pos, is_donor=True, source_anchor=SiteAnchor.INTRONIC_BOUNDARY, strand=1
        )
        acceptor = normalize_site_positions(
            pos, is_donor=False, source_anchor=SiteAnchor.INTRONIC_BOUNDARY, strand=1
        )
        np.testing.assert_array_equal(donor, np.array([9, 49], dtype=np.int32))
        np.testing.assert_array_equal(acceptor, np.array([11, 51], dtype=np.int32))

    def test_intronic_to_exonic_minus_strand(self) -> None:
        pos = np.array([10, 50], dtype=np.int32)
        donor = normalize_site_positions(
            pos, is_donor=True, source_anchor=SiteAnchor.INTRONIC_BOUNDARY, strand=-1
        )
        acceptor = normalize_site_positions(
            pos, is_donor=False, source_anchor=SiteAnchor.INTRONIC_BOUNDARY, strand=-1
        )
        np.testing.assert_array_equal(donor, np.array([11, 51], dtype=np.int32))
        np.testing.assert_array_equal(acceptor, np.array([9, 49], dtype=np.int32))

    def test_exonic_boundary_is_noop_both_strands(self) -> None:
        pos = np.array([10, 50], dtype=np.int32)
        for strand in (1, -1):
            for is_donor in (True, False):
                out = normalize_site_positions(
                    pos,
                    is_donor=is_donor,
                    source_anchor=SiteAnchor.EXONIC_BOUNDARY,
                    strand=strand,
                )
                np.testing.assert_array_equal(out, pos)

    def test_invalid_strand_raises(self) -> None:
        pos = np.array([10], dtype=np.int32)
        with pytest.raises(ValueError, match="strand"):
            normalize_site_positions(
                pos, is_donor=True, source_anchor=SiteAnchor.INTRONIC_BOUNDARY, strand=0
            )


class TestSplicedIsoforms:
    def test_fields(self) -> None:
        seqs = sp.rag.Ragged.from_offsets(
            data=np.frombuffer(b"ACGT", dtype="S1"),
            offsets=np.array([0, 4], dtype=np.int64),
            shape=(1, 1),
        )
        starts = sp.rag.Ragged.from_offsets(
            data=np.array([0], dtype=np.int32),
            offsets=np.array([0, 1], dtype=np.int64),
            shape=(1, 1, None),
        )
        ends = sp.rag.Ragged.from_offsets(
            data=np.array([4], dtype=np.int32),
            offsets=np.array([0, 1], dtype=np.int64),
            shape=(1, 1, None),
        )
        weights = np.array([[1.0]], dtype=np.float32)
        iso = SplicedIsoforms(
            seqs=seqs, weights=weights, exon_starts=starts, exon_ends=ends
        )
        assert iso.seqs.shape == (1, 1)
        np.testing.assert_array_equal(iso.weights, weights)
        assert iso.exon_starts.shape == (1, 1, None)
        assert iso.exon_ends.shape == (1, 1, None)


class TestProtocols:
    def test_runtime_checkable_predictor(self) -> None:
        class DummyPredictor:
            @property
            def metadata(self) -> SpliceMetadata:
                return SpliceMetadata(
                    model_id="dummy", score_scale=ScoreScale.PROBABILITY
                )

            @property
            def context_flank(self) -> int:
                return 0

            def predict(
                self,
                seqs,
                strands,
                *,
                conditions=None,
            ) -> list[SplicePrediction]:
                return []

        assert isinstance(DummyPredictor(), SplicePredictor)

    def test_runtime_checkable_source(self) -> None:
        class DummySource:
            @property
            def metadata(self) -> SpliceMetadata:
                return SpliceMetadata(
                    model_id="dummy_src", score_scale=ScoreScale.PROBABILITY
                )

            @property
            def is_sample_agnostic(self) -> bool:
                return True

            def fetch(
                self,
                regions,
                contig_names,
                samples,
                ploidy,
                *,
                conditions=None,
            ) -> list[SplicePrediction]:
                return []

        assert isinstance(DummySource(), SplicePredictionSource)

    def test_runtime_checkable_decoder(self) -> None:
        class DummyDecoder:
            def decode(
                self,
                hap_seq: bytes,
                ref_exon_starts: NDArray[np.int32],
                ref_exon_ends: NDArray[np.int32],
                prediction: SplicePrediction,
                *,
                top_k: int = 1,
                condition_idx: int = 0,
            ) -> tuple[
                list[bytes],
                NDArray[np.float32],
                list[NDArray[np.int32]],
                list[NDArray[np.int32]],
            ]:
                raise NotImplementedError

        assert isinstance(DummyDecoder(), SpliceDecoder)
