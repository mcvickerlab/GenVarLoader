from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from genvarloader._splicing import (
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    from_gvlsplice,
    predict_splicing,
    write_gvlsplice_deltas,
    write_gvlsplice_predictions,
)
from genvarloader._splicing._runtime import dispatch_predictions


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


@dataclass
class _FakeRaggedBytes:
    data: NDArray[np.uint8]
    offsets: NDArray[np.int64]


class _FakeDataset:
    """Minimal Dataset double matching the surface touched by ``predict_splicing``."""

    def __init__(
        self,
        regions: pl.DataFrame,
        samples: list[str],
        ploidy: int,
    ) -> None:
        self.regions = regions
        self.n_regions = regions.height
        self.samples = samples
        self.ploidy = ploidy
        self.is_spliced = False
        self._alt_splice = None
        self.active_tracks = None
        self.rc_neg = False
        self.reference = None

    def with_tracks(self, _tracks: bool) -> _FakeDataset:
        return self

    def with_seqs(self, _kind: str) -> _FakeDataset:
        return self

    def with_len(self, _kind: str) -> _FakeDataset:
        return self

    def __getitem__(self, key: tuple[slice, slice]) -> _FakeRaggedBytes:
        r_slice, _ = key
        sub = self.regions[r_slice]
        starts = sub["chromStart"].to_numpy()
        ends = sub["chromEnd"].to_numpy()
        chunks: list[bytes] = []
        offsets = [0]
        for s, e in zip(starts, ends, strict=True):
            length = int(e - s)
            seq = (b"ACGT" * ((length + 3) // 4))[:length]
            for _sample in self.samples:
                for _ploid in range(self.ploidy):
                    chunks.append(seq)
                    offsets.append(offsets[-1] + length)
        raw = np.frombuffer(b"".join(chunks), dtype=np.uint8)
        return _FakeRaggedBytes(data=raw, offsets=np.asarray(offsets, dtype=np.int64))


class _DeterministicSitePredictor:
    def __init__(self, meta: SpliceMetadata) -> None:
        self._meta = meta

    @property
    def metadata(self) -> SpliceMetadata:
        return self._meta

    @property
    def context_flank(self) -> int:
        return 0

    def predict(
        self,
        seqs: Sequence[bytes],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        del strands
        active_conds = (
            tuple(conditions) if conditions is not None else self._meta.conditions
        )
        meta = SpliceMetadata(
            model_id=self._meta.model_id,
            score_scale=self._meta.score_scale,
            conditions=active_conds,
            coord_space=self._meta.coord_space,
            site_anchor=self._meta.site_anchor,
        )
        out: list[SplicePrediction] = []
        for idx, seq in enumerate(seqs):
            length = len(seq)
            n_cond = len(active_conds)
            donor = np.zeros((n_cond, length), dtype=np.float32)
            acceptor = np.zeros((n_cond, length), dtype=np.float32)
            # Sub-threshold noise that min_score=0.01 must zero out
            donor[:, 0] = np.float32(0.005)
            acceptor[:, 0] = np.float32(0.009)
            # Exact values >= 0.01 that must round-trip bit-for-bit
            if length > 2:
                donor[:, 2] = np.float32(0.25 + 0.01 * idx)
                acceptor[:, 2] = np.float32(0.75 - 0.01 * idx)
            if length > 5:
                donor[:, 5] = np.float32(0.01)  # boundary value: kept
            out.append(
                SplicePrediction(
                    metadata=meta,
                    sites=SiteSignals(donor=donor, acceptor=acceptor),
                )
            )
        return out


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
    write_gvlsplice_deltas(store, df, meta, block_size=4096, zstd_level=3)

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


def test_gvlsplice_deltas_multiblock_optional_cols_and_edge_cases(
    tmp_path: Path,
) -> None:
    meta = SpliceMetadata(
        model_id="spliceai2",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="genomic",
        conditions=("brain", "liver"),
    )
    rng = np.random.default_rng(123)
    n_per_contig = 55  # 110 total -> 7 blocks at block_size=16
    chroms = ["chr2"] * n_per_contig + ["chr1"] * n_per_contig
    pos_c2 = np.sort(rng.integers(100, 5000, size=n_per_contig, dtype=np.int32))
    pos_c1 = np.sort(rng.integers(100, 5000, size=n_per_contig, dtype=np.int32))
    pos = np.concatenate([pos_c2, pos_c1])
    total = pos.shape[0]
    events = np.array(
        ["donor_gain", "donor_loss", "acceptor_gain", "acceptor_loss"],
        dtype=object,
    )
    ev_col = events[rng.integers(0, len(events), size=total)].tolist()
    cond_col = np.array(["brain", "liver"], dtype=object)[
        rng.integers(0, 2, size=total)
    ].tolist()
    delta_pos = rng.integers(-50, 50, size=total, dtype=np.int32)
    delta_score = rng.uniform(-1.0, 1.0, size=total).astype(np.float32)
    donor_pos = (pos + rng.integers(-20, 20, size=total, dtype=np.int32)).astype(
        np.int32
    )
    acceptor_pos = (pos + rng.integers(20, 200, size=total, dtype=np.int32)).astype(
        np.int32
    )
    ref_score = rng.random(total, dtype=np.float32)
    alt_score = rng.random(total, dtype=np.float32)

    df = pl.DataFrame(
        {
            "chrom": chroms,
            "pos": pl.Series(pos, dtype=pl.Int32),
            "ref": ["A"] * total,
            "alt": ["G"] * total,
            "strand": ["+"] * total,
            "condition": cond_col,
            "event_type": ev_col,
            "delta_score": pl.Series(delta_score, dtype=pl.Float32),
            "delta_pos": pl.Series(delta_pos, dtype=pl.Int32),
            "donor_pos": pl.Series(donor_pos, dtype=pl.Int32),
            "acceptor_pos": pl.Series(acceptor_pos, dtype=pl.Int32),
            "ref_score": pl.Series(ref_score, dtype=pl.Float32),
            "alt_score": pl.Series(alt_score, dtype=pl.Float32),
        }
    )

    store = tmp_path / "deltas_multiblock.gvlsplice"
    write_gvlsplice_deltas(store, df, meta, block_size=16, zstd_level=3)

    src = from_gvlsplice(store)
    regions = np.array(
        [
            [0, 0, 6000, 1],  # full chr1
            [1, 0, 6000, 1],  # full chr2
            [0, 500, 2500, 1],  # mid-range across block boundaries
            [0, 9000, 10000, 1],  # out-of-range high
            [2, 0, 6000, 1],  # unknown contig
        ],
        dtype=np.int32,
    )
    out = src.fetch(regions, ["chr1", "chr2", "chr9"], ["s0"], ploidy=1)
    assert len(out) == 5

    for idx, (c_name, q_s, q_e) in enumerate(
        [("chr1", 0, 6000), ("chr2", 0, 6000), ("chr1", 500, 2500)]
    ):
        expected = df.filter(
            (pl.col("chrom") == c_name) & (pl.col("pos") >= q_s) & (pl.col("pos") < q_e)
        ).sort(["chrom", "pos"], maintain_order=True)
        cd = out[idx].deltas.compiled()  # type: ignore[union-attr]
        assert np.array_equal(cd.pos, expected["pos"].to_numpy())
        assert np.array_equal(cd.delta_pos, expected["delta_pos"].to_numpy())
        assert np.array_equal(cd.delta_score, expected["delta_score"].to_numpy())
        assert cd.donor_pos is not None
        assert np.array_equal(cd.donor_pos, expected["donor_pos"].to_numpy())
        assert cd.acceptor_pos is not None
        assert np.array_equal(cd.acceptor_pos, expected["acceptor_pos"].to_numpy())
        assert cd.ref_score is not None
        assert np.array_equal(cd.ref_score, expected["ref_score"].to_numpy())
        assert cd.alt_score is not None
        assert np.array_equal(cd.alt_score, expected["alt_score"].to_numpy())

    assert out[3].deltas.compiled().n_rows == 0  # type: ignore[union-attr]
    assert out[4].deltas.compiled().n_rows == 0  # type: ignore[union-attr]

    # chr-prefix normalization ("1" -> "chr1")
    norm_out = src.fetch(
        np.array([[0, 500, 2500, 1]], dtype=np.int32), ["1"], ["s0"], 1
    )
    assert np.array_equal(
        norm_out[0].deltas.compiled().pos,  # type: ignore[union-attr]
        out[2].deltas.compiled().pos,  # type: ignore[union-attr]
    )

    # Empty deltas table round-trip
    empty_df = df.clear()
    empty_store = tmp_path / "deltas_empty.gvlsplice"
    write_gvlsplice_deltas(empty_store, empty_df, meta, block_size=16, zstd_level=3)
    empty_src = from_gvlsplice(empty_store)
    empty_out = empty_src.fetch(
        np.array([[0, 0, 1000, 1]], dtype=np.int32), ["chr1"], ["s0"], 1
    )
    assert empty_out[0].deltas.compiled().n_rows == 0  # type: ignore[union-attr]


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
        for s in range(2):
            for p in range(2):
                length = 200 + r * 40
                if (r + s + p) % 2 == 0:
                    # Sparse zero-heavy cell -> triggers CELL_FLAG_SPARSE_ZERO
                    donor = np.zeros((2, length), dtype=np.float32)
                    acceptor = np.zeros((2, length), dtype=np.float32)
                    nz = rng.choice(length, size=3, replace=False)
                    donor[:, nz] = rng.random((2, 3), dtype=np.float32)
                    acceptor[:, nz] = rng.random((2, 3), dtype=np.float32)
                else:
                    # Dense non-zero cell -> triggers byte-shuffled dense encoding
                    donor = rng.random((2, length), dtype=np.float32)
                    acceptor = rng.random((2, length), dtype=np.float32)
                preds.append(
                    SplicePrediction(
                        metadata=meta,
                        sites=SiteSignals(donor=donor, acceptor=acceptor),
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
        region_ends=np.array([1200, 5240], dtype=np.int32),
        samples=["s0", "s1"],
        ploidy=2,
        min_score=None,
        zstd_level=3,
    )

    src = from_gvlsplice(store)
    assert src.is_sample_agnostic is False
    regions = np.array([[0, 1000, 1200, 1], [0, 5000, 5240, 1]], dtype=np.int32)
    fetched = src.fetch(regions, ["chr1"], ["s0", "s1"], ploidy=2)
    assert len(fetched) == 8
    for p_orig, p_got in zip(preds, fetched, strict=True):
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


def test_gvlsplice_sites_explicit_positions_sparse_roundtrip(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="sparse_sites",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="haplotype",
        conditions=("c0", "c1"),
    )
    preds = [
        SplicePrediction(
            metadata=meta,
            sites=SiteSignals(
                positions=np.array([5, 17, 92], dtype=np.int32),
                donor=np.array([[0.1, 0.8, 0.0], [0.2, 0.7, 0.3]], dtype=np.float32),
                acceptor=np.array([[0.0, 0.0, 0.9], [0.4, 0.0, 0.6]], dtype=np.float32),
            ),
        ),
        SplicePrediction(
            metadata=meta,
            sites=SiteSignals(
                positions=np.empty(0, dtype=np.int32),
                donor=np.empty((2, 0), dtype=np.float32),
                acceptor=np.empty((2, 0), dtype=np.float32),
            ),
        ),
    ]
    store = tmp_path / "sparse_sites.gvlsplice"
    write_gvlsplice_predictions(
        store,
        preds,
        meta,
        contigs=["chr1"],
        region_contigs=np.array([0], dtype=np.int32),
        region_starts=np.array([100], dtype=np.int32),
        region_ends=np.array([200], dtype=np.int32),
        samples=["s0"],
        ploidy=2,
        zstd_level=3,
    )
    src = from_gvlsplice(store)
    out = src.fetch(np.array([[0, 100, 200, 1]], dtype=np.int32), ["chr1"], ["s0"], 2)
    assert len(out) == 2

    s0 = out[0].sites
    assert s0 is not None and s0.positions is not None
    assert np.array_equal(s0.positions, [5, 17, 92])
    assert np.array_equal(s0.donor, preds[0].sites.donor)  # type: ignore[union-attr]
    assert np.array_equal(s0.acceptor, preds[0].sites.acceptor)  # type: ignore[union-attr]

    s1 = out[1].sites
    assert s1 is not None and s1.positions is not None
    assert s1.positions.size == 0


def test_gvlsplice_sites_min_score_threshold_and_shrinkage(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="openspliceai",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="haplotype",
        conditions=("agnostic",),
    )
    rng = np.random.default_rng(99)
    length = 4096
    preds: list[SplicePrediction] = []
    for _ in range(4):
        # Background tiny values (< 0.05) + a few large spikes (>= 0.05)
        donor = rng.uniform(0.0, 0.049, size=(1, length)).astype(np.float32)
        acceptor = rng.uniform(0.0, 0.049, size=(1, length)).astype(np.float32)
        spikes = rng.choice(length, size=10, replace=False)
        donor[0, spikes] = rng.uniform(0.05, 1.0, size=10).astype(np.float32)
        acceptor[0, spikes] = rng.uniform(0.05, 1.0, size=10).astype(np.float32)
        donor[0, spikes[0]] = np.float32(0.05)  # exact threshold kept
        preds.append(
            SplicePrediction(
                metadata=meta,
                sites=SiteSignals(donor=donor, acceptor=acceptor),
            )
        )

    store_lossless = tmp_path / "lossless.gvlsplice"
    store_thresh = tmp_path / "thresh.gvlsplice"
    common_kwargs = {
        "contigs": ["chr1"],
        "region_contigs": np.array([0], dtype=np.int32),
        "region_starts": np.array([0], dtype=np.int32),
        "region_ends": np.array([length], dtype=np.int32),
        "samples": ["s0", "s1"],
        "ploidy": 2,
        "zstd_level": 3,
    }
    write_gvlsplice_predictions(
        store_lossless, preds, meta, min_score=None, **common_kwargs
    )
    write_gvlsplice_predictions(
        store_thresh, preds, meta, min_score=0.05, **common_kwargs
    )

    assert _dir_size_bytes(store_thresh) < _dir_size_bytes(store_lossless)

    src = from_gvlsplice(store_thresh)
    regions = np.array([[0, 0, length, 1]], dtype=np.int32)
    fetched = src.fetch(regions, ["chr1"], ["s0", "s1"], ploidy=2)
    for p_orig, p_got in zip(preds, fetched, strict=True):
        assert p_orig.sites is not None and p_got.sites is not None
        assert p_orig.sites.donor is not None and p_got.sites.donor is not None
        assert p_orig.sites.acceptor is not None and p_got.sites.acceptor is not None
        exp_d = np.where(
            p_orig.sites.donor >= 0.05, p_orig.sites.donor, np.float32(0.0)
        )
        exp_a = np.where(
            p_orig.sites.acceptor >= 0.05, p_orig.sites.acceptor, np.float32(0.0)
        )
        assert np.array_equal(p_got.sites.donor, exp_d)
        assert np.array_equal(p_got.sites.acceptor, exp_a)


def test_gvlsplice_junctions_roundtrip_empty_and_cond_subset(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="spliceai2",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="haplotype",
        conditions=("brain", "liver"),
    )
    preds = [
        SplicePrediction(
            metadata=meta,
            junctions=JunctionEdges(
                intron_starts=np.array([10, 50], dtype=np.int32),
                intron_ends=np.array([40, 90], dtype=np.int32),
                scores=np.array([[0.9, 0.8], [0.2, 0.7]], dtype=np.float32),
            ),
        ),
        SplicePrediction(
            metadata=meta,
            junctions=JunctionEdges(
                intron_starts=np.empty(0, dtype=np.int32),
                intron_ends=np.empty(0, dtype=np.int32),
                scores=np.empty((2, 0), dtype=np.float32),
            ),
        ),
        SplicePrediction(
            metadata=meta,
            junctions=JunctionEdges(
                intron_starts=np.array([15], dtype=np.int32),
                intron_ends=np.array([60], dtype=np.int32),
                scores=np.array([[0.75], [0.35]], dtype=np.float32),
            ),
        ),
        SplicePrediction(
            metadata=meta,
            junctions=JunctionEdges(
                intron_starts=np.array([25], dtype=np.int32),
                intron_ends=np.array([80], dtype=np.int32),
                scores=np.array([[0.55], [0.65]], dtype=np.float32),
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
        samples=["s0", "s1"],
        ploidy=2,
        zstd_level=3,
    )
    src = from_gvlsplice(store)
    out = src.fetch(
        np.array([[0, 0, 120, 1]], dtype=np.int32), ["chr1"], ["s0", "s1"], 2
    )
    assert len(out) == 4
    assert out[0].junctions is not None
    assert np.array_equal(out[0].junctions.intron_starts, [10, 50])
    assert np.array_equal(out[0].junctions.intron_ends, [40, 90])
    assert np.array_equal(
        out[0].junctions.scores, np.array([[0.9, 0.8], [0.2, 0.7]], dtype=np.float32)
    )
    assert out[1].junctions is not None
    assert out[1].junctions.intron_starts.size == 0
    assert out[2].junctions is not None
    assert np.array_equal(out[2].junctions.intron_ends, [60])
    assert np.array_equal(
        out[2].junctions.scores, np.array([[0.75], [0.35]], dtype=np.float32)
    )

    # Condition subsetting
    sub = src.fetch(
        np.array([[0, 0, 120, 1]], dtype=np.int32),
        ["chr1"],
        ["s0", "s1"],
        2,
        conditions=("liver",),
    )
    assert sub[0].metadata.conditions == ("liver",)
    assert sub[0].junctions is not None
    assert np.array_equal(
        sub[0].junctions.scores, np.array([[0.2, 0.7]], dtype=np.float32)
    )
    assert sub[1].junctions is not None
    assert sub[1].junctions.scores.shape == (1, 0)
    assert sub[3].junctions is not None
    assert np.array_equal(sub[3].junctions.scores, np.array([[0.65]], dtype=np.float32))

    with pytest.raises(FileExistsError):
        write_gvlsplice_predictions(
            store,
            preds,
            meta,
            contigs=["chr1"],
            region_contigs=np.array([0], dtype=np.int32),
            region_starts=np.array([0], dtype=np.int32),
            region_ends=np.array([120], dtype=np.int32),
            samples=["s0", "s1"],
            ploidy=2,
            overwrite=False,
        )


def test_predict_splicing_streaming_gvlsplice_v2(tmp_path: Path) -> None:
    meta = SpliceMetadata(
        model_id="mock-streaming-site",
        score_scale=ScoreScale.PROBABILITY,
        site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        coord_space="haplotype",
        conditions=("brain", "liver"),
    )
    regions_df = pl.DataFrame(
        {
            "chrom": ["chr1", "chr2"],
            "chromStart": [100, 500],
            "chromEnd": [116, 524],
            "strand": ["+", "-"],
        }
    )
    ds = _FakeDataset(regions_df, samples=["s0", "s1"], ploidy=2)
    predictor = _DeterministicSitePredictor(meta)

    out_path = tmp_path / "streamed.gvlsplice"
    res = predict_splicing(
        ds,  # type: ignore[arg-type]
        predictor,
        out_path,
        format="gvlsplice",
        batch_size=1,
        min_score=0.01,
        zstd_level=3,
    )
    assert res == out_path

    header = json.loads((out_path / "meta.json").read_text(encoding="utf-8"))
    assert header["version"] == 2

    src = from_gvlsplice(out_path)
    assert src.metadata == meta
    q_regions = np.array([[0, 100, 116, 1], [1, 500, 524, -1]], dtype=np.int32)
    fetched = src.fetch(q_regions, ["chr1", "chr2"], ["s0", "s1"], ploidy=2)
    assert len(fetched) == 8

    for r_idx, length in enumerate((16, 24)):
        for h_idx in range(4):
            got = fetched[r_idx * 4 + h_idx].sites
            assert got is not None
            assert got.donor is not None and got.acceptor is not None
            assert got.donor.shape == (2, length)
            assert got.acceptor.shape == (2, length)
            # Values < 0.01 were zeroed out
            assert np.all(got.donor[:, 0] == 0.0)
            assert np.all(got.acceptor[:, 0] == 0.0)
            # Values >= 0.01 preserved bit-for-bit
            exp_d2 = np.float32(0.25 + 0.01 * h_idx)
            exp_a2 = np.float32(0.75 - 0.01 * h_idx)
            assert np.all(got.donor[:, 2] == exp_d2)
            assert np.all(got.acceptor[:, 2] == exp_a2)
            assert np.all(got.donor[:, 5] == np.float32(0.01))
