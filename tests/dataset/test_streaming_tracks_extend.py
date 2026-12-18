"""Streaming track parity against ``extend_to_length`` / ``max_jitter`` writes (#376).

The shared ``streaming_tracks_fixture`` is written with ``extend_to_length=False,
max_jitter=None`` and its variants never sit past a region end, so it cannot tell
the write modes apart. This module builds a purpose-made store whose variants
DO sit past region ends: a deletion that shrinks a haplotype so a fixed
``with_len(L)`` must read reference beyond the region end, a SNP just past the
end that ``extend_to_length`` pulls in, and a deletion spanning a region end.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig
import pytest

import genvarloader as gvl

from tests.dataset._mixed_assertions import _assert_cell_equal, _assert_haps_cell_equal

SOURCES = ["svar", "vcf"]
_REF = "ACGTTGCAAGCTTAGGCATCGATCGGATCCATGCAATGCCGTAGGCTAAGCTTGACCATG"  # 60 bp
_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=60>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2
chr1\t6\t.\tGCTT\tG\t.\t.\t.\tGT\t1|0\t1|1\t0|0
chr1\t22\t.\tT\tA\t.\t.\t.\tGT\t1|0\t0|0\t0|1
chr1\t38\t.\tGCTA\tG\t.\t.\t.\tGT\t0|0\t1|1\t0|1
"""


@dataclass(slots=True)
class ExtendFixture:
    bed: pl.DataFrame
    reference: Path
    svar: Path
    bcf: Path
    table: gvl.Table
    bigwigs: gvl.BigWigs
    tmp: Path


@pytest.fixture(scope="module")
def extend_fixture(tmp_path_factory) -> ExtendFixture:
    from genoray import VCF, SparseVar

    d = tmp_path_factory.mktemp("extend_fixture")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_VCF)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    svar = d / "store.svar"
    SparseVar.from_vcf(svar, VCF(bcf), max_mem="1g", samples=None, overwrite=True)

    samples = ["S0", "S1", "S2"]
    bw_paths = {}
    for i, s in enumerate(samples):
        p = d / f"{s}.bw"
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader([("chr1", 60)], maxZooms=0)
            # one distinct value per base so any off-by-one is visible
            bw.addEntries(
                ["chr1"] * 60,
                list(range(60)),
                ends=list(range(1, 61)),
                values=[float(100 * (i + 1) + b) for b in range(60)],
            )
        bw_paths[s] = str(p)
    alpha = gvl.BigWigs("alpha", bw_paths)
    rows = [
        {
            "sample_id": s,
            "chrom": "chr1",
            "start": b,
            "end": b + 1,
            "value": float(1000 + 100 * (i + 1) + b),
        }
        for i, s in enumerate(samples)
        for b in range(60)
    ]
    zeta = gvl.Table("zeta", pl.DataFrame(rows))
    bed = pl.DataFrame(
        {
            "chrom": ["chr1"] * 3,
            "chromStart": [0, 20, 10],
            "chromEnd": [20, 40, 30],
        }
    )
    return ExtendFixture(bed, ref, svar, bcf, zeta, alpha, d)


def _src(f: ExtendFixture, source: str) -> Path:
    return f.svar if source == "svar" else f.bcf


def _written(
    f: ExtendFixture,
    *,
    source: str,
    extend_to_length: bool,
    max_jitter: int | None,
):
    out = f.tmp / f"w_{source}_{extend_to_length}_{max_jitter}.gvl"
    if not out.exists():
        gvl.write(
            out,
            f.bed,
            variants=_src(f, source),
            tracks=[f.table, f.bigwigs],
            extend_to_length=extend_to_length,
            max_jitter=max_jitter,
        )
    return gvl.Dataset.open(out, reference=f.reference)


def _compare(sds, written) -> int:
    n = 0
    for (haps, tracks), r_idx, s_idx in sds.to_iter(batch_size=4, return_indices=True):
        for i in range(len(r_idx)):
            r, s = int(r_idx[i]), int(s_idx[i])
            exp_haps, exp_tracks = written[r, s]
            ctx = f"cell (r={r}, s={s}): "
            _assert_haps_cell_equal(haps[i], exp_haps, sds.ploidy, ctx=ctx)
            _assert_cell_equal(tracks[i], exp_tracks, ctx=ctx)
            n += 1
    assert n == written.shape[0] * written.shape[1]
    return n


def _tail_cells(sds, written):
    """Yield `(r, s, streamed, expected)` track arrays; haplotypes must match."""
    for (haps, tracks), r_idx, s_idx in sds.to_iter(batch_size=4, return_indices=True):
        for i in range(len(r_idx)):
            r, s = int(r_idx[i]), int(s_idx[i])
            exp_haps, exp_tracks = written[r, s]
            _assert_haps_cell_equal(
                haps[i], exp_haps, sds.ploidy, ctx=f"cell (r={r}, s={s}): "
            )
            yield r, s, np.asarray(tracks[i]), np.asarray(exp_tracks)


def _sds(f: ExtendFixture, source: str, L):
    return gvl.StreamingDataset(
        f.bed,
        reference=f.reference,
        variants=_src(f, source),
        tracks=[f.table, f.bigwigs],
    ).with_len(L)


def _open(f: ExtendFixture, source: str, L, **write_kwargs):
    return (
        _written(f, source=source, **write_kwargs)
        .with_seqs("haplotypes")
        .with_tracks(["alpha", "zeta"])
        .with_len(L)
    )


@pytest.mark.parametrize(
    "write_kwargs",
    [
        dict(extend_to_length=False, max_jitter=None),
        dict(extend_to_length=True, max_jitter=None),
        dict(extend_to_length=False, max_jitter=4),
        dict(extend_to_length=True, max_jitter=4),
    ],
    ids=lambda d: f"etl={d['extend_to_length']}-mj={d['max_jitter']}",
)
@pytest.mark.parametrize("L", ["ragged", 16])
@pytest.mark.parametrize("source", SOURCES)
def test_parity_whenever_output_stays_inside_the_region(
    extend_fixture, source, write_kwargs, L
):
    """`extend_to_length=True` / `max_jitter>0` writes still match byte-for-byte.

    Ragged output and any fixed `L` at or below every haplotype's natural length
    never re-align past the region end, so the stored extent beyond it is
    unobservable and no cohort-wide `max_ends` scan is needed (issue #376).
    """
    f = extend_fixture
    _compare(_sds(f, source, L), _open(f, source, L, **write_kwargs))


@pytest.mark.parametrize("L", [18, 19, 20])
@pytest.mark.parametrize("source", SOURCES)
def test_no_extension_write_matches_exactly_past_natural_length(
    extend_fixture, source, L
):
    """`extend_to_length=False, max_jitter=None` stays exact for every `L` (#398)."""
    f = extend_fixture
    _compare(
        _sds(f, source, L), _open(f, source, L, extend_to_length=False, max_jitter=None)
    )


@pytest.mark.parametrize(
    "write_kwargs",
    [
        dict(extend_to_length=True, max_jitter=None),
        dict(extend_to_length=False, max_jitter=4),
    ],
    ids=lambda d: f"etl={d['extend_to_length']}-mj={d['max_jitter']}",
)
@pytest.mark.parametrize("source", SOURCES)
def test_documented_tail_difference_past_region_end(
    extend_fixture, source, write_kwargs
):
    """The deliberate difference documented in the #376 spec.

    When `L` exceeds a haplotype's natural length the re-aligned track tail
    reads reference beyond the region end. A written dataset holds real signal
    out to its stored extent (`extend_to_length` widens it to the last kept
    variant's end, `max_jitter` by that many bases) -- an extent that depends
    on the whole cohort. Streaming holds no such extent and zero-fills past the
    region end. Every cell must agree except in that tail, where streaming is
    exactly zero.
    """
    f = extend_fixture
    L = 20
    n_diff = 0
    for r, s, got, exp in _tail_cells(
        _sds(f, source, L), _open(f, source, L, **write_kwargs)
    ):
        bad = got != exp
        if bad.any():
            n_diff += 1
            assert (got[bad] == 0).all(), f"cell (r={r}, s={s}): not a zero tail"
            assert (exp[bad] != 0).all(), f"cell (r={r}, s={s}): not a signal tail"
            # only the trailing positions of the output may differ
            assert bad.any(axis=tuple(range(bad.ndim - 1))).nonzero()[0].min() >= 16
    assert n_diff > 0, "fixture no longer exercises the difference; update the spec"
