from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from genvarloader._splicing import (
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    from_gvlsplice,
    write_gvlsplice_deltas,
    write_gvlsplice_predictions,
)
from genvarloader._splicing._runtime import dispatch_predictions


def test_gvlsplice_deltas_roundtrip_and_dispatch(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="spliceai",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="genomic",
        conditions=("agnostic",),
    )
    df = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr1", "chr1"],
            "pos": pl.Series([500, 300, 100, 200], dtype=pl.Int32),
            "ref": ["A", "C", "G", "T"],
            "alt": ["G", "T", "A", "C"],
            "strand": ["+", "+", "+", "+"],
            "condition": ["agnostic", "agnostic", "agnostic", "agnostic"],
            "event_type": [
                "donor_gain",
                "acceptor_loss",
                "donor_gain",
                "acceptor_gain",
            ],
            "delta_score": pl.Series([0.7, -0.5, 0.8, 0.6], dtype=pl.Float32),
            "delta_pos": pl.Series([5, -3, 2, -1], dtype=pl.Int32),
        }
    )

    store = tmp_path / "deltas.gvlsplice"
    write_gvlsplice_deltas(store, df, meta)

    pred, src = dispatch_predictions(store)
    assert pred is None
    assert src is not None
    assert src.is_sample_agnostic is True
    assert src.metadata == meta

    regions = np.array(
        [[0, 100, 250, 1], [1, 400, 600, 1], [0, 900, 950, 1]], dtype=np.int32
    )
    out = src.fetch(regions, ["chr1", "chr2"], ["s0"], ploidy=2)
    assert len(out) == 3

    cd0 = out[0].deltas.compiled()  # type: ignore[union-attr]
    assert cd0.pos.tolist() == [100, 200]
    assert np.allclose(cd0.delta_score, [0.8, 0.6])

    cd1 = out[1].deltas.compiled()  # type: ignore[union-attr]
    assert cd1.pos.tolist() == [500]
    assert np.allclose(cd1.delta_score, [0.7])

    cd2 = out[2].deltas.compiled()  # type: ignore[union-attr]
    assert cd2.n_rows == 0

    # chr-prefix normalization works (query "1" against stored "chr1")
    out_norm = src.fetch(np.array([[0, 100, 350, 1]], dtype=np.int32), ["1"], ["s0"], 1)
    assert out_norm[0].deltas.compiled().pos.tolist() == [100, 200, 300]  # type: ignore[union-attr]


def test_gvlsplice_sites_roundtrip_and_condition_subset(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="openspliceai",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="haplotype",
        conditions=("brain", "liver"),
    )
    preds = []
    rng = np.random.default_rng(7)
    for r in range(2):
        for _s in range(2):
            for _p in range(2):
                L = 100 + r * 20
                preds.append(
                    SplicePrediction(
                        metadata=meta,
                        sites=SiteSignals(
                            donor=rng.random((2, L), dtype=np.float32),
                            acceptor=rng.random((2, L), dtype=np.float32),
                        ),
                    )
                )

    store = tmp_path / "sites.gvlsplice"
    write_gvlsplice_predictions(
        store,
        preds,
        meta,
        contigs=["chr1"],
        region_contigs=np.array([0, 0], dtype=np.int32),
        region_starts=np.array([1000, 5000], dtype=np.int32),
        region_ends=np.array([1100, 5120], dtype=np.int32),
        samples=["s0", "s1"],
        ploidy=2,
    )

    src = from_gvlsplice(store)
    assert src.is_sample_agnostic is False
    regions = np.array([[0, 1000, 1100, 1], [0, 5000, 5120, 1]], dtype=np.int32)
    fetched = src.fetch(regions, ["chr1"], ["s0", "s1"], ploidy=2)
    assert len(fetched) == 8
    for p_orig, p_got in zip(preds, fetched):
        assert p_orig.sites is not None and p_got.sites is not None
        assert np.array_equal(p_orig.sites.donor, p_got.sites.donor)
        assert np.array_equal(p_orig.sites.acceptor, p_got.sites.acceptor)

    # Condition subsetting
    sub = src.fetch(regions[:1], ["chr1"], ["s1"], ploidy=2, conditions=("liver",))
    assert len(sub) == 2
    assert sub[0].metadata.conditions == ("liver",)
    assert sub[0].sites is not None and sub[0].sites.donor is not None
    assert preds[2].sites is not None and preds[2].sites.donor is not None
    assert np.array_equal(sub[0].sites.donor[0], preds[2].sites.donor[1])


def test_gvlsplice_junctions_roundtrip(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="spliceai2",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="haplotype",
        conditions=("default",),
    )
    preds = [
        SplicePrediction(
            metadata=meta,
            junctions=JunctionEdges(
                intron_starts=np.array([10, 50], dtype=np.int32),
                intron_ends=np.array([40, 90], dtype=np.int32),
                scores=np.array([[0.9, 0.8]], dtype=np.float32),
            ),
        ),
        SplicePrediction(
            metadata=meta,
            junctions=JunctionEdges(
                intron_starts=np.array([15], dtype=np.int32),
                intron_ends=np.array([60], dtype=np.int32),
                scores=np.array([[0.75]], dtype=np.float32),
            ),
        ),
    ]
    store = tmp_path / "jxns.gvlsplice"
    write_gvlsplice_predictions(
        store,
        preds,
        meta,
        contigs=["chr1"],
        region_contigs=np.array([0], dtype=np.int32),
        region_starts=np.array([0], dtype=np.int32),
        region_ends=np.array([120], dtype=np.int32),
        samples=["s0"],
        ploidy=2,
    )
    src = from_gvlsplice(store)
    out = src.fetch(np.array([[0, 0, 120, 1]], dtype=np.int32), ["chr1"], ["s0"], 2)
    assert len(out) == 2
    assert out[0].junctions is not None and out[1].junctions is not None
    assert np.array_equal(out[0].junctions.intron_starts, [10, 50])
    assert np.array_equal(out[1].junctions.intron_ends, [60])
    assert np.allclose(out[1].junctions.scores, [[0.75]])

    with pytest.raises(FileExistsError):
        write_gvlsplice_predictions(
            store,
            preds,
            meta,
            contigs=["chr1"],
            region_contigs=np.array([0], dtype=np.int32),
            region_starts=np.array([0], dtype=np.int32),
            region_ends=np.array([120], dtype=np.int32),
            samples=["s0"],
            ploidy=2,
            overwrite=False,
        )
