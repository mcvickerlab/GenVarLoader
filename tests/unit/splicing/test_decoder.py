from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from genvarloader._splicing._decoder import (
    ViterbiDecoder,
    _backtrack_topk,
    _compute_pass_scores,
    _viterbi_topk_dp,
)
from genvarloader._splicing._ir import (
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
)


def _reference_decode_topk_tx(
    edge_scores: np.ndarray, pass_scores: np.ndarray, k: int
) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
    """Pure-Python brute-force / reference k-best Viterbi matching SpliceAI2."""
    m = edge_scores.shape[0]
    if m == 0:
        return np.empty(0, dtype=np.float32), []
    # paths[j] = list of (score, tuple_of_introns)
    paths: list[list[tuple[float, tuple[tuple[int, int], ...]]]] = [
        [] for _ in range(m)
    ]
    paths[0] = [(0.0, ())]

    for j in range(1, m):
        cands: list[tuple[float, tuple[tuple[int, int], ...]]] = []
        ps = float(pass_scores[j - 1])
        if np.isfinite(ps):
            for sc, intrs in paths[j - 1]:
                cands.append((sc + ps, intrs))
        for i in range(j):
            es = float(edge_scores[i, j])
            if np.isfinite(es):
                for sc, intrs in paths[i]:
                    cands.append((sc + es, (*intrs, (i, j))))
        cands.sort(key=lambda x: x[0], reverse=True)
        paths[j] = cands[:k]

    final = paths[m - 1]
    scores = np.full(k, -np.inf, dtype=np.float32)
    introns: list[list[tuple[int, int]]] = []
    for r, (sc, intrs) in enumerate(final):
        scores[r] = np.float32(sc)
        introns.append(list(intrs))
    while len(introns) < k:
        introns.append([])
    return scores, introns


def _make_3exon_hap() -> tuple[bytes, np.ndarray, np.ndarray]:
    """Synthetic 3-exon transcript of length 400 bp.

    Exon 0: [0, 60)   (60 bp, 'A' * 60)
    Intron 0: [60, 160) (100 bp, 'C' * 100, with GT at 60:62, AG at 158:160)
    Exon 1: [160, 220) (60 bp, 'T' * 60)
    Intron 1: [220, 320) (100 bp, 'G' * 100, with GT at 220:222, AG at 318:320)
    Exon 2: [320, 400) (80 bp, 'A' * 80)
    """
    seq = bytearray()
    seq += b"A" * 60
    intron0 = bytearray(b"C" * 100)
    intron0[0:2] = b"GT"
    intron0[98:100] = b"AG"
    seq += intron0
    seq += b"T" * 60
    intron1 = bytearray(b"G" * 100)
    intron1[0:2] = b"GT"
    intron1[98:100] = b"AG"
    seq += intron1
    seq += b"A" * 80
    assert len(seq) == 400
    exon_starts = np.array([0, 160, 320], dtype=np.int32)
    exon_ends = np.array([60, 220, 400], dtype=np.int32)
    return bytes(seq), exon_starts, exon_ends


class TestViterbiTopKDP:
    @pytest.mark.parametrize("k", [1, 3])
    def test_spliceai2_dp_parity(self, k: int) -> None:
        rng = np.random.default_rng(42)
        m = 12
        edge_scores = np.full((m, m), -np.inf, dtype=np.float32)
        for i in range(m):
            for j in range(i + 1, m):
                if rng.random() < 0.45:
                    edge_scores[i, j] = np.float32(rng.normal(1.0, 2.5))
        pass_scores = np.zeros(m - 1, dtype=np.float32)

        dp_scores, back_node, back_rank = _viterbi_topk_dp(edge_scores, pass_scores, k)
        got_introns = _backtrack_topk(dp_scores, back_node, back_rank, k)
        ref_scores, ref_introns = _reference_decode_topk_tx(edge_scores, pass_scores, k)

        np.testing.assert_allclose(dp_scores[m - 1], ref_scores, atol=1e-5, rtol=1e-5)
        assert back_node.shape == (m, k)
        assert back_rank.shape == (m, k)

        # Build exon/intron masks matching SpliceAI2 decode_topk_tx and assert bit-identical
        for r in range(k):
            got_mask = np.zeros(m, dtype=np.int8)
            ref_mask = np.zeros(m, dtype=np.int8)
            got_path = got_introns[r]
            if got_path is not None:
                for i, j in got_path:
                    got_mask[i:j] = 1
            for i, j in ref_introns[r]:
                ref_mask[i:j] = 1
            np.testing.assert_array_equal(got_mask, ref_mask)
            assert (got_path if got_path is not None else []) == ref_introns[r]

    def test_single_node_dp(self) -> None:
        edge_scores = np.full((1, 1), -np.inf, dtype=np.float32)
        pass_scores = np.empty(0, dtype=np.float32)
        dp_scores, back_node, back_rank = _viterbi_topk_dp(edge_scores, pass_scores, 3)
        assert dp_scores[0, 0] == 0.0
        assert np.all(dp_scores[0, 1:] == -np.inf)
        assert np.all(back_node == -1)
        assert np.all(back_rank == -1)


class TestCanonicalFourEvents:
    def test_canonical_splicing(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        donor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        acceptor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        # EXONIC_BOUNDARY: donor = exon_end - 1, acceptor = exon_start
        donor[0, 59] = 0.99
        acceptor[0, 160] = 0.99
        donor[0, 219] = 0.99
        acceptor[0, 320] = 0.99
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock",
                score_scale=ScoreScale.PROBABILITY,
                site_anchor=SiteAnchor.EXONIC_BOUNDARY,
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder()
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=1)

        expected = hap_seq[0:60] + hap_seq[160:220] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_allclose(weights, [1.0], atol=1e-6)
        np.testing.assert_array_equal(starts[0], [0, 160, 320])
        np.testing.assert_array_equal(ends[0], [60, 220, 400])

    def test_exon_skipping(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        donor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        acceptor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        donor[0, 59] = 0.99
        acceptor[0, 160] = 0.0005  # middle exon acceptor disrupted
        donor[0, 219] = 0.99
        acceptor[0, 320] = 0.99
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock",
                score_scale=ScoreScale.PROBABILITY,
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder()
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=1)

        expected = hap_seq[0:60] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_allclose(weights, [1.0], atol=1e-6)
        np.testing.assert_array_equal(starts[0], [0, 320])
        np.testing.assert_array_equal(ends[0], [60, 400])

    def test_cryptic_donor_activation(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        donor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        acceptor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        donor[0, 59] = 0.001  # canonical donor lost
        donor[0, 74] = 0.99  # cryptic donor 15 bp downstream gained
        acceptor[0, 160] = 0.99
        donor[0, 219] = 0.99
        acceptor[0, 320] = 0.99
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock",
                score_scale=ScoreScale.PROBABILITY,
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder()
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=1)

        expected = hap_seq[0:75] + hap_seq[160:220] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_allclose(weights, [1.0], atol=1e-6)
        np.testing.assert_array_equal(starts[0], [0, 160, 320])
        np.testing.assert_array_equal(ends[0], [75, 220, 400])

    def test_intron_retention(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        donor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        acceptor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        ir = np.zeros((1, len(hap_seq)), dtype=np.float32)
        donor[0, 59] = 0.90
        acceptor[0, 160] = 0.90
        ir[0, 60:160] = 20.0  # strong IR signal across intron 0
        donor[0, 219] = 0.99
        acceptor[0, 320] = 0.99
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock",
                score_scale=ScoreScale.PROBABILITY,
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor, intron_retention=ir),
        )
        decoder = ViterbiDecoder(ir_weight=1.0)
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=1)

        # Intron 0 retained: exon 0 merges with exon 1 -> [0, 220)
        expected = hap_seq[0:220] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_array_equal(starts[0], [0, 320])
        np.testing.assert_array_equal(ends[0], [220, 400])

    def test_pseudoexon_inclusion(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        donor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        acceptor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        donor[0, 59] = 0.99
        # Cryptic pseudoexon [95, 125) inside intron 0 [60, 160)
        acceptor[0, 95] = 0.99
        donor[0, 124] = 0.99
        acceptor[0, 160] = 0.99
        donor[0, 219] = 0.99
        acceptor[0, 320] = 0.99
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock",
                score_scale=ScoreScale.PROBABILITY,
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder()
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=1)

        expected = hap_seq[0:60] + hap_seq[95:125] + hap_seq[160:220] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_array_equal(starts[0], [0, 95, 160, 320])
        np.testing.assert_array_equal(ends[0], [60, 125, 220, 400])


class TestHybridAndDeltaModes:
    def test_hybrid_junction_with_ir_modulates_pass_edges(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        ir = np.zeros((1, len(hap_seq)), dtype=np.float32)
        jxn = JunctionEdges(
            intron_starts=np.array([60, 220], dtype=np.int32),
            intron_ends=np.array([160, 320], dtype=np.int32),
            scores=np.array([[3.0, 5.0]], dtype=np.float32),
        )
        pred_no_ir = SplicePrediction(
            metadata=SpliceMetadata(model_id="hybrid", score_scale=ScoreScale.LOGIT),
            junctions=jxn,
        )
        decoder = ViterbiDecoder(ir_weight=1.0)
        seqs_no_ir, _, _, _ = decoder.decode(hap_seq, es, ee, pred_no_ir, top_k=1)
        assert seqs_no_ir[0] == hap_seq[0:60] + hap_seq[160:220] + hap_seq[320:400]

        ir[0, 60:160] = 10.0  # > 3.0 -> retains intron 0 without overriding intron 1
        pred_ir = SplicePrediction(
            metadata=SpliceMetadata(model_id="hybrid", score_scale=ScoreScale.LOGIT),
            sites=SiteSignals(intron_retention=ir),
            junctions=jxn,
        )
        seqs_ir, _, starts_ir, ends_ir = decoder.decode(
            hap_seq, es, ee, pred_ir, top_k=1
        )
        assert seqs_ir[0] == hap_seq[0:220] + hap_seq[320:400]
        np.testing.assert_array_equal(starts_ir[0], [0, 320])
        np.testing.assert_array_equal(ends_ir[0], [220, 400])

    def test_in_cis_variant_deltas_combine_modes(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        # Two weak in-cis donor_gain deltas of 0.25 at cryptic site 74, plus a
        # partial loss at canonical donor 59 so site 74 competes with site 59.
        df = pl.DataFrame(
            {
                "chrom": ["chr1", "chr1", "chr1"],
                "pos": [59, 70, 72],
                "ref": ["G", "C", "C"],
                "alt": ["A", "G", "T"],
                "strand": ["+", "+", "+"],
                "condition": ["agnostic", "agnostic", "agnostic"],
                "event_type": ["donor_loss", "donor_gain", "donor_gain"],
                "delta_score": [-0.55, 0.25, 0.25],
                "delta_pos": [0, 4, 2],
            }
        )
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="delta",
                score_scale=ScoreScale.PROBABILITY,
            ),
            deltas=VariantDeltas(df),
        )

        # prob_sum: 0.25 + 0.25 = 0.50 at site 74 > (0.95 - 0.55 = 0.40) at site 59
        _, w_prob, s_prob, e_prob = ViterbiDecoder(
            delta_combine="prob_sum", site_threshold=0.05
        ).decode(hap_seq, es, ee, pred, top_k=2)
        np.testing.assert_array_equal(s_prob[0], [0, 160, 320])
        np.testing.assert_array_equal(e_prob[0], [75, 220, 400])
        assert w_prob[0] > w_prob[1]

        # logit_sum: two +0.25 shifts combine strongly -> site 74 wins at rank 0
        _, w_logit, s_logit, e_logit = ViterbiDecoder(
            delta_combine="logit_sum", site_threshold=0.05
        ).decode(hap_seq, es, ee, pred, top_k=2)
        np.testing.assert_array_equal(s_logit[0], [0, 160, 320])
        np.testing.assert_array_equal(e_logit[0], [75, 220, 400])
        assert w_logit[0] > w_logit[1]

        # max_abs: only single 0.25 applies at site 74 < 0.40 at site 59 -> site 59 wins
        _, w_max, s_max, e_max = ViterbiDecoder(
            delta_combine="max_abs", site_threshold=0.05
        ).decode(hap_seq, es, ee, pred, top_k=2)
        np.testing.assert_array_equal(s_max[0], [0, 160, 320])
        np.testing.assert_array_equal(e_max[0], [60, 220, 400])
        assert np.all(np.isfinite(w_max))
        np.testing.assert_allclose(w_max.sum(), 1.0, atol=1e-5)
        assert w_logit[0] > w_prob[0]

    def test_ir_pass_score_invariant_to_node_splitting(self) -> None:
        ir = np.zeros((1, 400), dtype=np.float32)
        ir[0, 60:160] = 10.0
        sites = SiteSignals(intron_retention=ir)
        unsplit = _compute_pass_scores([0, 59, 160, 399], sites, 0, 0.0, 1.0)
        split = _compute_pass_scores(
            [0, 59, 80, 110, 135, 160, 399], sites, 0, 0.0, 1.0
        )
        np.testing.assert_allclose(float(split.sum()), float(unsplit.sum()), atol=1e-5)

    def test_ir_with_nonzero_exon_background_no_dilution(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        # Nonzero background across the entire transcript (0.01), strong IR only on intron 1 (10.0)
        ir = np.full((1, len(hap_seq)), 0.01, dtype=np.float32)
        ir[0, 220:320] = 10.0
        jxn = JunctionEdges(
            intron_starts=np.array([60, 220], dtype=np.int32),
            intron_ends=np.array([160, 320], dtype=np.int32),
            scores=np.array([[5.0, 5.0]], dtype=np.float32),
        )
        pred = SplicePrediction(
            metadata=SpliceMetadata(model_id="hybrid", score_scale=ScoreScale.LOGIT),
            sites=SiteSignals(intron_retention=ir),
            junctions=jxn,
        )
        seqs, _, starts, ends = ViterbiDecoder(ir_weight=1.0).decode(
            hap_seq, es, ee, pred, top_k=1
        )
        # Intron 0 is spliced; intron 1 is retained (exons 1 & 2 merge -> [160, 400))
        assert seqs[0] == hap_seq[0:60] + hap_seq[160:400]
        np.testing.assert_array_equal(starts[0], [0, 160])
        np.testing.assert_array_equal(ends[0], [60, 400])

    def test_exon_psi_delta_shifts_skipping_vs_inclusion(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        df_skip = pl.DataFrame(
            {
                "chrom": ["chr1"],
                "pos": [180],
                "ref": ["T"],
                "alt": ["A"],
                "strand": ["+"],
                "condition": ["agnostic"],
                "event_type": ["exon_psi"],
                "delta_score": [-10.0],
                "delta_pos": [0],
            }
        )
        pred_skip = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mmsplice",
                score_scale=ScoreScale.LOGIT_PSI,
            ),
            deltas=VariantDeltas(df_skip),
        )
        decoder = ViterbiDecoder(exon_psi_weight=1.0)
        seqs, _, starts, ends = decoder.decode(hap_seq, es, ee, pred_skip, top_k=1)
        assert seqs[0] == hap_seq[0:60] + hap_seq[320:400]
        np.testing.assert_array_equal(starts[0], [0, 320])
        np.testing.assert_array_equal(ends[0], [60, 400])

    def test_jxn_gain_introduces_novel_intron_and_jxn_loss_suppresses(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        # Novel intron skipping exon 1 via jxn_gain (donor=59, acceptor=320)
        df_gain = pl.DataFrame(
            {
                "chrom": ["chr1"],
                "pos": pl.Series([59], dtype=pl.Int32),
                "ref": ["G"],
                "alt": ["A"],
                "strand": ["+"],
                "condition": ["agnostic"],
                "event_type": ["jxn_gain"],
                "delta_score": pl.Series([0.99], dtype=pl.Float32),
                "delta_pos": pl.Series([0], dtype=pl.Int32),
                "donor_pos": pl.Series([59], dtype=pl.Int32),
                "acceptor_pos": pl.Series([320], dtype=pl.Int32),
                "ref_score": pl.Series([0.01], dtype=pl.Float32),
                "alt_score": pl.Series([0.999], dtype=pl.Float32),
            }
        )
        pred_gain = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="spliceai2", score_scale=ScoreScale.PROBABILITY
            ),
            deltas=VariantDeltas(df_gain),
        )
        seqs, _, starts, ends = ViterbiDecoder().decode(
            hap_seq, es, ee, pred_gain, top_k=1
        )
        assert seqs[0] == hap_seq[0:60] + hap_seq[320:400]
        np.testing.assert_array_equal(starts[0], [0, 320])
        np.testing.assert_array_equal(ends[0], [60, 400])

        # Suppress intron 0 (donor=59, acceptor=160) via jxn_loss -> retained intron 0
        df_loss = pl.DataFrame(
            {
                "chrom": ["chr1"],
                "pos": pl.Series([59], dtype=pl.Int32),
                "ref": ["G"],
                "alt": ["A"],
                "strand": ["+"],
                "condition": ["agnostic"],
                "event_type": ["jxn_loss"],
                "delta_score": pl.Series([-0.99], dtype=pl.Float32),
                "delta_pos": pl.Series([0], dtype=pl.Int32),
                "donor_pos": pl.Series([59], dtype=pl.Int32),
                "acceptor_pos": pl.Series([160], dtype=pl.Int32),
                "ref_score": pl.Series([0.99], dtype=pl.Float32),
                "alt_score": pl.Series([0.001], dtype=pl.Float32),
            }
        )
        pred_loss = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="spliceai2", score_scale=ScoreScale.PROBABILITY
            ),
            deltas=VariantDeltas(df_loss),
        )
        seqs2, _, starts2, ends2 = ViterbiDecoder().decode(
            hap_seq, es, ee, pred_loss, top_k=1
        )
        # With intron 0 (59 -> 160) suppressed, the best remaining path skips exon 1 (59 -> 320)
        assert seqs2[0] == hap_seq[0:60] + hap_seq[320:400]
        np.testing.assert_array_equal(starts2[0], [0, 320])
        np.testing.assert_array_equal(ends2[0], [60, 400])

    def test_junction_edges_respect_probability_score_scale(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        # Probability 0.001 must convert to negative logit (~-6.9) and lose to pass_score=0.0
        jxn = JunctionEdges(
            intron_starts=np.array([60, 220], dtype=np.int32),
            intron_ends=np.array([160, 320], dtype=np.int32),
            scores=np.array([[0.001, 0.95]], dtype=np.float32),
        )
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="prob-jxn", score_scale=ScoreScale.PROBABILITY
            ),
            junctions=jxn,
        )
        seqs, _, starts, ends = ViterbiDecoder(pass_score=0.0).decode(
            hap_seq, es, ee, pred, top_k=1
        )
        # Intron 0 (p=0.001) retained; intron 1 (p=0.95) spliced
        assert seqs[0] == hap_seq[0:220] + hap_seq[320:400]
        np.testing.assert_array_equal(starts[0], [0, 320])
        np.testing.assert_array_equal(ends[0], [220, 400])


class TestScalesAndEdgeCases:
    def test_log2_odds_maxentscan_calibration(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        donor = np.full((1, len(hap_seq)), -10.0, dtype=np.float32)
        acceptor = np.full((1, len(hap_seq)), -10.0, dtype=np.float32)
        donor[0, 59] = 10.0
        acceptor[0, 160] = 10.0
        donor[0, 219] = 10.0
        acceptor[0, 320] = 10.0
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="maxentscan",
                score_scale=ScoreScale.LOG2_ODDS,
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder(log2_odds_offset=4.0, log2_odds_temp=2.0)
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=1)
        expected = hap_seq[0:60] + hap_seq[160:220] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_allclose(weights, [1.0], atol=1e-6)
        np.testing.assert_array_equal(starts[0], [0, 160, 320])
        np.testing.assert_array_equal(ends[0], [60, 220, 400])

    def test_pangolin_splice_any_disambiguates_dinucleotides(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        # No ref exons provided (anchor_to_reference=False) so disambiguation uses GT/AG
        splice_any = np.zeros((1, len(hap_seq)), dtype=np.float32)
        splice_any[0, 59] = 0.99  # seq[60:62] == b"GT" -> donor
        splice_any[0, 160] = 0.99  # seq[158:160] == b"AG" -> acceptor
        splice_any[0, 219] = 0.99  # seq[220:222] == b"GT" -> donor
        splice_any[0, 320] = 0.99  # seq[318:320] == b"AG" -> acceptor
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="pangolin",
                score_scale=ScoreScale.PROBABILITY,
            ),
            sites=SiteSignals(splice_any=splice_any),
        )
        decoder = ViterbiDecoder(anchor_to_reference=False)
        seqs, _, starts, ends = decoder.decode(
            hap_seq,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            pred,
            top_k=1,
        )
        expected = hap_seq[0:60] + hap_seq[160:220] + hap_seq[320:400]
        assert seqs == [expected]
        np.testing.assert_array_equal(starts[0], [0, 160, 320])
        np.testing.assert_array_equal(ends[0], [60, 220, 400])

    def test_sparse_splice_any_respects_site_threshold(self) -> None:
        hap_seq, _, _ = _make_3exon_hap()
        # Sparse splice_any with a weak noise site at 74 (0.01 < threshold 0.05)
        # and canonical sites at 59, 160, 219, 320 (0.99).
        positions = np.array([59, 74, 160, 219, 320], dtype=np.int32)
        splice_any = np.array([[0.99, 0.01, 0.99, 0.99, 0.99]], dtype=np.float32)
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="pangolin",
                score_scale=ScoreScale.PROBABILITY,
            ),
            sites=SiteSignals(splice_any=splice_any, positions=positions),
        )
        decoder = ViterbiDecoder(anchor_to_reference=False, site_threshold=0.05)
        seqs, _, starts, ends = decoder.decode(
            hap_seq,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            pred,
            top_k=2,
        )
        # Rank 0 uses canonical sites; sub-threshold site 74 must not create a spurious edge
        assert seqs[0] == hap_seq[0:60] + hap_seq[160:220] + hap_seq[320:400]
        np.testing.assert_array_equal(starts[0], [0, 160, 320])
        np.testing.assert_array_equal(ends[0], [60, 220, 400])
        assert 75 not in ends[1]

    def test_deleted_ref_exon_boundary_triggers_skip_safely(self) -> None:
        hap_seq, es, ee = _make_3exon_hap()
        # Simulate middle exon acceptor completely deleted (-1)
        lifted_es = np.array([0, -1, 320], dtype=np.int32)
        lifted_ee = np.array([60, 220, 400], dtype=np.int32)
        donor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        acceptor = np.zeros((1, len(hap_seq)), dtype=np.float32)
        donor[0, 59] = 0.99
        donor[0, 219] = 0.99
        acceptor[0, 320] = 0.99
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock", score_scale=ScoreScale.PROBABILITY
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder()
        seqs, weights, starts, ends = decoder.decode(
            hap_seq, lifted_es, lifted_ee, pred, top_k=1
        )
        assert seqs[0] == hap_seq[0:60] + hap_seq[320:400]
        np.testing.assert_allclose(weights, [1.0], atol=1e-6)
        np.testing.assert_array_equal(starts[0], [0, 320])
        np.testing.assert_array_equal(ends[0], [60, 400])

    def test_single_exon_topk3_zero_weight_padding_no_nan(self) -> None:
        hap_seq = b"ACGT" * 25  # 100 bp single-exon transcript
        es = np.array([0], dtype=np.int32)
        ee = np.array([100], dtype=np.int32)
        donor = np.zeros((1, 100), dtype=np.float32)
        acceptor = np.zeros((1, 100), dtype=np.float32)
        pred = SplicePrediction(
            metadata=SpliceMetadata(
                model_id="mock", score_scale=ScoreScale.PROBABILITY
            ),
            sites=SiteSignals(donor=donor, acceptor=acceptor),
        )
        decoder = ViterbiDecoder()
        seqs, weights, starts, ends = decoder.decode(hap_seq, es, ee, pred, top_k=3)
        assert len(seqs) == 3
        assert seqs[0] == hap_seq
        assert seqs[1] == b""
        assert seqs[2] == b""
        assert np.all(np.isfinite(weights))
        np.testing.assert_allclose(weights, [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_array_equal(starts[0], [0])
        np.testing.assert_array_equal(ends[0], [100])
        assert starts[1].size == 0
        assert ends[1].size == 0
