"""Parity for ``annot_tracks=`` in ``StreamingDataset`` (issue #377).

Annotation tracks are sample-independent: one interval set per region, shared by
every sample. The written oracle is ``gvl.write(..., annot_tracks=...)``; streaming
must emit the same bytes for tracks-only and mixed (variants + tracks) datasets,
including haplotype re-alignment, which the written path applies to annotation
tracks exactly as it does to per-sample tracks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig
import pytest

import genvarloader as gvl

from tests.dataset._mixed_assertions import _assert_cell_equal, _assert_haps_cell_equal


@dataclass(slots=True)
class AnnotFixture:
    f: object
    dataset_path: Path
    annot_tracks: dict
    """Name -> source, passed to both ``gvl.write`` and ``StreamingDataset``."""


@pytest.fixture(scope="module")
def annot_fixture(tmp_path_factory, streaming_tracks_fixture) -> AnnotFixture:
    f = streaming_tracks_fixture
    tmp = tmp_path_factory.mktemp("streaming_annot")
    sizes = {c: 40 for c in f.contigs_list}

    # A table annotation with a gap, so some regions see no interval at all.
    rows = []
    for c_idx, contig in enumerate(f.contigs_list):
        for lo, hi in [(2, 7), (9, 14), (30, 37)]:
            rows.append((contig, lo, hi, float(100 * c_idx + lo)))
    gene = pl.DataFrame(
        rows,
        schema={
            "chrom": pl.Utf8,
            "chromStart": pl.Int32,
            "chromEnd": pl.Int32,
            "score": pl.Float32,
        },
        orient="row",
    )

    # A bigWig annotation tiled in 6 bp bins, plus a deliberate hole.
    bw_path = tmp / "conservation.bw"
    with pyBigWig.open(str(bw_path), "w") as bw:
        bw.addHeader(list(sizes.items()), maxZooms=0)
        for contig, size in sizes.items():
            los = [lo for lo in range(0, size, 6) if lo != 12]
            bw.addEntries(
                [contig] * len(los),
                los,
                ends=[min(lo + 6, size) for lo in los],
                values=[float(lo) + 0.25 for lo in los],
            )

    # Names chosen so the written default order (per-sample tracks sorted, THEN
    # annotation tracks sorted) differs from a global sort: "aaa_cons" < "alpha".
    annots = {"gene": gene, "aaa_cons": str(bw_path)}
    out = tmp / "annot.gvl"
    # Two steps: `write(tracks=[Table], annot_tracks=...)` runs both writers on
    # loky and pickling a `Table` fails (unrelated to streaming).
    gvl.write(
        path=out,
        bed=f.bed,
        variants=f.svar_path,
        tracks=[f.table, f.bigwigs],
        extend_to_length=False,
        max_jitter=None,
    )
    gvl.update(out, annot_tracks=annots)
    return AnnotFixture(f, out, annots)


def _open(a: AnnotFixture):
    return gvl.Dataset.open(a.dataset_path, reference=a.f.reference_path)


def test_written_order_is_samples_then_annots(annot_fixture):
    ds = _open(annot_fixture)
    assert list(ds.active_tracks) == ["alpha", "zeta", "aaa_cons", "gene"]


def test_mixed_parity(annot_fixture):
    a = annot_fixture
    f = a.f
    sds = gvl.StreamingDataset(
        f.bed,
        reference=f.reference_path,
        variants=f.svar_path,
        tracks=[f.table, f.bigwigs],
        annot_tracks=a.annot_tracks,
    )
    written = _open(a)
    seen = set()
    for data, r_idx, s_idx in sds.to_iter(batch_size=4, return_indices=True):
        haps, tracks = data
        assert tracks.shape[1] == 4
        for i in range(len(r_idx)):
            r, s = int(r_idx[i]), int(s_idx[i])
            exp_haps, exp_tracks = written[r, s]
            ctx = f"cell (r={r}, s={s}): "
            _assert_haps_cell_equal(haps[i], exp_haps, sds.ploidy, ctx=ctx)
            _assert_cell_equal(tracks[i], exp_tracks, ctx=ctx)
            seen.add((r, s))
    assert seen == {
        (r, s) for r in range(written.shape[0]) for s in range(written.shape[1])
    }


def test_variants_plus_annot_only_parity(annot_fixture, tmp_path):
    """No per-sample tracks: the written dataset has only annotation tracks."""
    a = annot_fixture
    f = a.f
    out = tmp_path / "annot_only.gvl"
    gvl.write(
        path=out,
        bed=f.bed,
        variants=f.svar_path,
        annot_tracks=a.annot_tracks,
        extend_to_length=False,
        max_jitter=None,
    )
    written = gvl.Dataset.open(out, reference=f.reference_path)
    sds = gvl.StreamingDataset(
        f.bed,
        reference=f.reference_path,
        variants=f.svar_path,
        annot_tracks=a.annot_tracks,
    )
    n = 0
    for data, r_idx, s_idx in sds.to_iter(batch_size=3, return_indices=True):
        haps, tracks = data
        for i in range(len(r_idx)):
            r, s = int(r_idx[i]), int(s_idx[i])
            exp_haps, exp_tracks = written[r, s]
            _assert_haps_cell_equal(haps[i], exp_haps, sds.ploidy)
            _assert_cell_equal(tracks[i], exp_tracks)
            n += 1
    assert n == written.shape[0] * written.shape[1]


@pytest.mark.parametrize("order", ["regions", "samples"])
def test_tracks_only_parity_forced_windowing(annot_fixture, order):
    a = annot_fixture
    f = a.f
    sds = gvl.StreamingDataset(
        f.bed,
        tracks=[f.table, f.bigwigs],
        annot_tracks=a.annot_tracks,
        iteration_order=order,
    )
    object.__setattr__(sds, "_window_samples", 1)
    written = _open(a).with_seqs(None).with_settings(realign_tracks=False)
    seen = set()
    for data, r_idx, s_idx in sds.to_iter(batch_size=4, return_indices=True):
        for i in range(len(r_idx)):
            r, s = int(r_idx[i]), int(s_idx[i])
            assert data[i].shape[0] == 4
            np.testing.assert_array_equal(
                np.asarray(data[i]), np.asarray(written[r, s])
            )
            seen.add((r, s))
    assert len(seen) == written.shape[0] * written.shape[1]


def test_mixed_realign_false_and_with_len(annot_fixture):
    a = annot_fixture
    f = a.f
    sds = gvl.StreamingDataset(
        f.bed,
        reference=f.reference_path,
        variants=f.svar_path,
        tracks=[f.table, f.bigwigs],
        annot_tracks=a.annot_tracks,
    ).with_settings(realign_tracks=False)
    written = _open(a).with_settings(realign_tracks=False)
    for data, r_idx, s_idx in sds.to_iter(batch_size=5, return_indices=True):
        _haps, tracks = data
        for i in range(len(r_idx)):
            _eh, exp_tracks = written[int(r_idx[i]), int(s_idx[i])]
            _assert_cell_equal(tracks[i], exp_tracks)


def test_duplicate_name_across_kinds_raises(annot_fixture):
    a = annot_fixture
    f = a.f
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        gvl.StreamingDataset(
            f.bed,
            tracks=[f.bigwigs],
            annot_tracks={"alpha": a.annot_tracks["gene"]},
        )


def test_annot_only_raises(annot_fixture):
    a = annot_fixture
    with pytest.raises(NotImplementedError, match="sample"):
        gvl.StreamingDataset(a.f.bed, annot_tracks=a.annot_tracks)


def test_bed_path_source_parity(annot_fixture, tmp_path):
    """A BED-file annotation source goes through the same overlap path."""
    a = annot_fixture
    f = a.f
    bed_path = tmp_path / "ann.bed"
    # BED5: the written path reads the score from the 5th column.
    a.annot_tracks["gene"].select(
        "chrom", "chromStart", "chromEnd", pl.lit(".").alias("name"), "score"
    ).write_csv(bed_path, separator="\t", include_header=False)
    out = tmp_path / "bedann.gvl"
    gvl.write(
        path=out,
        bed=f.bed,
        variants=f.svar_path,
        annot_tracks={"gene": bed_path},
        extend_to_length=False,
        max_jitter=None,
    )
    written = gvl.Dataset.open(out, reference=f.reference_path)
    sds = gvl.StreamingDataset(
        f.bed,
        reference=f.reference_path,
        variants=f.svar_path,
        annot_tracks={"gene": bed_path},
    )
    for data, r_idx, s_idx in sds.to_iter(batch_size=4, return_indices=True):
        _haps, tracks = data
        for i in range(len(r_idx)):
            _eh, exp = written[int(r_idx[i]), int(s_idx[i])]
            _assert_cell_equal(tracks[i], exp)


def test_table_annotation_missing_contig_parity(annot_fixture, tmp_path):
    """A BED-like annotation missing a contig yields empty rows, as written."""
    a = annot_fixture
    f = a.f
    gene = a.annot_tracks["gene"]
    ann = gene.filter(pl.col("chrom") == f.contigs_list[0])
    out = tmp_path / "deg.gvl"
    gvl.write(
        path=out,
        bed=f.bed,
        variants=f.svar_path,
        annot_tracks={"gene": ann},
        extend_to_length=False,
        max_jitter=None,
    )
    written = gvl.Dataset.open(out, reference=f.reference_path)
    sds = gvl.StreamingDataset(
        f.bed,
        reference=f.reference_path,
        variants=f.svar_path,
        annot_tracks={"gene": ann},
    )
    n = 0
    for data, r_idx, s_idx in sds.to_iter(batch_size=4, return_indices=True):
        _haps, tracks = data
        for i in range(len(r_idx)):
            _eh, exp = written[int(r_idx[i]), int(s_idx[i])]
            _assert_cell_equal(tracks[i], exp)
            n += 1
    assert n == written.shape[0] * written.shape[1]


def test_bigwig_annotation_missing_contig_raises(annot_fixture, tmp_path):
    a = annot_fixture
    f = a.f
    p = tmp_path / "short.bw"
    with pyBigWig.open(str(p), "w") as bw:
        bw.addHeader([("other_contig", 40)], maxZooms=0)
        bw.addEntries(["other_contig"], [0], ends=[10], values=[1.0])
    with pytest.raises(ValueError, match="does not cover"):
        gvl.StreamingDataset(
            f.bed,
            reference=f.reference_path,
            variants=f.svar_path,
            annot_tracks={"x": str(p)},
        )


def test_empty_annotation_streams_zeros(annot_fixture):
    """No written oracle (a written empty annotation cannot be reopened): all zeros."""
    a = annot_fixture
    f = a.f
    sds = gvl.StreamingDataset(
        f.bed,
        reference=f.reference_path,
        variants=f.svar_path,
        annot_tracks={"gene": a.annot_tracks["gene"].clear()},
    )
    n = 0
    for (_haps, tracks), _r, _s in sds.to_iter(batch_size=4, return_indices=True):
        assert tracks.shape[1] == 1
        assert not np.any(np.asarray(tracks.data))
        n += 1
    assert n > 0
