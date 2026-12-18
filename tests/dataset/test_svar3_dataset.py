"""Read-path parity: SVAR3-backed datasets vs SVAR1 (`Svar3Haps`).

Every test writes the same BED through a `.svar` store and a `.svar3` store
converted from the same normalized VCF, opens both, and asserts the SVAR3
haplotypes are byte-identical to SVAR1's.

Batch SVAR1 is the oracle: the whole `ds[:, :]` batch (including its random
shift draws) is compared. This needs genoray >= 6.2.0: earlier batch SVAR1
range lookups mis-assigned regions when more than 16 regions on one contig
shared their first overlapping variant (d-laub/genoray#233).
`test_svar3_many_regions_share_first_variant` covers that case.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl

# chr3 is in the reference (and the VCF header) but carries no variants.
_REF = {
    "chr1": "GCTAAAGACAATTACATAACATACACGTCAGCACGAAACTTGTTGGCCCAGTGTGAATCGCTTAAGGGTTAAGTAAGTGTGATGCATACGCCTTTACTTGCTGTGTCCACCCCATCGGACTGGCATTTTTATTACACTCAGAAACAGAACTCGGGTAATTTTGACAGGTCACGCAGAGGCGCGCCCTCCTGAAGTGCGTG",
    "chr2": "GACACTCGCTATGAATCTCTGATTTACCCACTCTGCCAAACTCCAGCGCGGTCAGTTCCATCACCCTAAGTAACCGAATAATGCGTTCGCTCTATTGACT",
    "chr3": "ACGTTGCAAGGCTTACCGATCGATTGCAACGTAGGCTAGCTAGGATCCATGCAAGCTTGCAGGCATGCAAGCTTGGCACTGGCCGTCGTTTTACAACGTCG",
}

# (contig, 1-based POS, kind, size, genotypes for S0 S1 S2)
_VARS = [
    ("chr1", 5, "snp", 0, ("1|0", "0|0", "0|1")),
    ("chr1", 10, "del", 6, ("0|1", "1|0", "0|0")),
    ("chr1", 12, "snp", 0, ("1|0", "0|0", "0|0")),
    ("chr1", 20, "ins", 4, ("0|0", "0|1", "1|0")),
    ("chr1", 30, "del", 3, ("1|1", "0|0", "0|0")),
    ("chr1", 35, "del", 10, ("0|0", "1|0", "0|1")),
    ("chr1", 50, "snp", 0, ("0|1", "0|1", "0|0")),
    ("chr1", 52, "del", 2, ("1|0", "0|0", "0|0")),
    ("chr1", 55, "del", 4, ("0|0", "0|0", "1|0")),
    ("chr1", 60, "del", 8, ("0|1", "0|0", "0|0")),
    ("chr1", 70, "del", 5, ("0|1", "1|1", "0|0")),
    ("chr1", 78, "del", 5, ("0|1", "0|0", "0|0")),
    ("chr1", 85, "del", 4, ("0|1", "0|0", "0|0")),
    ("chr1", 90, "ins", 2, ("0|0", "0|0", "1|1")),
    ("chr1", 100, "snp", 0, ("1|1", "1|1", "1|1")),
    ("chr1", 101, "del", 3, ("1|0", "0|0", "0|0")),
    ("chr1", 120, "snp", 0, ("1|0", "0|0", "0|0")),
    ("chr1", 120, "del", 4, ("0|1", "0|0", "0|0")),
    ("chr1", 150, "del", 20, ("0|0", "0|0", "0|1")),
    ("chr2", 8, "ins", 3, ("1|0", "0|0", "0|0")),
    ("chr2", 15, "del", 7, ("0|1", "0|1", "0|0")),
    ("chr2", 40, "snp", 0, ("0|0", "1|0", "0|0")),
    # Removes the last 7 bases of chr2 (0-based 93..99): a deletion at the
    # contig end, so extension and the kernel's right fill hit the end.
    ("chr2", 93, "del", 7, ("1|0", "0|1", "0|0")),
]

# Every region is >= 50 bp so `with_len(50)` is valid at jitter 3 with
# max_jitter 3.
_BED = pl.DataFrame(
    {
        "chrom": ["chr1"] * 10 + ["chr2"] * 4 + ["chr3"] * 2,
        "chromStart": [0, 5, 8, 25, 45, 55, 95, 118, 140, 150, 0, 10, 18, 50, 0, 40],
        "chromEnd": [
            60,
            55,
            70,
            80,
            100,
            110,
            150,
            170,
            200,
            200,
            50,
            60,
            80,
            100,
            50,
            100,
        ],
        "strand": [
            "+",
            "-",
            "+",
            "-",
            "+",
            "+",
            "-",
            "+",
            "-",
            "+",
            "+",
            "-",
            "+",
            "-",
            "+",
            "-",
        ],
    }
)

_MAX_JITTER = 3
_SEED = 1234


def _vcf_text() -> str:
    lines = [
        "##fileformat=VCFv4.2",
        *(f"##contig=<ID={c},length={len(s)}>" for c, s in _REF.items()),
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2",
    ]
    for c, pos, kind, size, gts in _VARS:
        seq = _REF[c]
        anchor = seq[pos - 1]
        if kind == "snp":
            ref, alt = anchor, "ACGT"[("ACGT".index(anchor) + 1) % 4]
        elif kind == "ins":
            ref, alt = anchor, anchor + "T" * size
        else:
            ref, alt = seq[pos - 1 : pos + size], anchor
        lines.append(f"{c}\t{pos}\t.\t{ref}\t{alt}\t.\t.\t.\tGT\t" + "\t".join(gts))
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def src(tmp_path_factory) -> tuple[Path, Path]:
    """Normalized, indexed BCF and its FASTA."""
    d = tmp_path_factory.mktemp("svar3_ds_src")
    ref = d / "ref.fa"
    ref.write_text("".join(f">{c}\n{s}\n" for c, s in _REF.items()))
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_vcf_text())
    bcf = d / "in.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    return bcf, ref


def _svar3_from(bcf: Path, ref: Path, out: Path, tile_size: int = 16) -> Path:
    from genoray import SparseVar3

    SparseVar3.from_vcf(out, bcf, reference=ref, tile_size=tile_size, overwrite=True)
    return out


@pytest.fixture(scope="module")
def stores(src, tmp_path_factory) -> tuple[Path, Path]:
    from genoray import VCF, SparseVar

    bcf, ref = src
    d = tmp_path_factory.mktemp("svar3_ds_stores")
    svar1 = d / "store.svar"
    SparseVar.from_vcf(svar1, VCF(bcf), max_mem="64m", overwrite=True)
    return svar1, _svar3_from(bcf, ref, d / "store.svar3")


@pytest.fixture(scope="module")
def written(stores, tmp_path_factory) -> tuple[Path, Path]:
    """The parity BED written via SVAR1 and via SVAR3, max_jitter 3."""
    from genoray import SparseVar

    svar1, svar3 = stores
    d = tmp_path_factory.mktemp("svar3_ds_written")
    p1, p3 = d / "svar1.gvl", d / "svar3.gvl"
    gvl.write(p1, _BED, variants=SparseVar(svar1), max_jitter=_MAX_JITTER)
    gvl.write(p3, _BED, variants=svar3, max_jitter=_MAX_JITTER)
    return p1, p3


def _open_pair(written, ref: Path, **kw):
    p1, p3 = written
    return (
        gvl.Dataset.open(p1, reference=ref, rng=_SEED, **kw),
        gvl.Dataset.open(p3, reference=ref, rng=_SEED, **kw),
    )


def _assert_same(a, b) -> None:
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(a, np.ndarray):
        assert a.shape == b.shape, (a.shape, b.shape)
        assert np.array_equal(a.view("u1"), b.view("u1")), "dense bytes differ"
        return
    oa, ob = np.asarray(a.offsets), np.asarray(b.offsets)
    assert np.array_equal(oa, ob), f"offsets differ:\nsvar1={oa}\nsvar3={ob}"
    da, db = np.asarray(a.data).view("u1"), np.asarray(b.data).view("u1")
    if not np.array_equal(da, db):
        bad = np.nonzero(da != db)[0][0]
        row = np.searchsorted(oa.ravel(), bad, side="right") - 1
        raise AssertionError(f"bytes differ first at {bad} (row {row})")


def _configure(ds, output_length, jitter, deterministic, rc_neg):
    ds = ds.with_seqs("haplotypes").with_settings(
        jitter=jitter, deterministic=deterministic, rc_neg=rc_neg
    )
    return ds.with_len(output_length)


@pytest.mark.parametrize("rc_neg", [True, False])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("jitter", [0, 3])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50, 7])
def test_svar3_haplotypes_match_svar1(
    written, src, output_length, jitter, deterministic, rc_neg
):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref)
    ds1 = _configure(ds1, output_length, jitter, deterministic, rc_neg)
    ds3 = _configure(ds3, output_length, jitter, deterministic, rc_neg)
    # Two batches: the second draws from an advanced RNG on both sides.
    for _ in range(2):
        _assert_same(ds1[:, :], ds3[:, :])


def _no_bound(ds):
    """``ds`` with no stored fetch bound, so every read computes it per batch."""
    return dataclasses.replace(ds, _seqs=dataclasses.replace(ds._seqs, windows=None))


def _stored_and_per_batch(path: Path, ref: Path, **kw):
    """The SVAR3 dataset at ``path`` twice, with independent same-seed RNGs: as
    written, and with no stored fetch bound."""
    open_ = lambda: gvl.Dataset.open(path, reference=ref, rng=_SEED, **kw)  # noqa: E731
    return open_(), _no_bound(open_())


# (output_length, jitter, deterministic). A fixed length shorter than the region
# with random shifts needs calls past the walk end: a fetch bound of just the
# walk end fails these.
_BOUND_CASES = [
    ("ragged", 0, True),
    ("variable", 3, True),
    (50, 3, False),
    (7, 3, False),
]


@pytest.mark.parametrize("output_length, jitter, deterministic", _BOUND_CASES)
def test_per_batch_fetch_bound_matches_stored(
    written, src, output_length, jitter, deterministic
):
    _, ref = src
    stored, no_bound = _stored_and_per_batch(written[1], ref)
    stored = _configure(stored, output_length, jitter, deterministic, True)
    no_bound = _configure(no_bound, output_length, jitter, deterministic, True)
    for r in range(stored.n_regions):
        for s in range(stored.n_samples):
            _assert_same(stored[r, s], no_bound[r, s])  # single cell
    _assert_same(stored[:, :], no_bound[:, :])  # whole batch


def test_fetch_ends_write_and_per_row(written, src):
    """The write-time bound is ``regions.npy``; the per-row read bound covers
    each row's own haps (>= walk end) and checks its shapes."""
    from genvarloader.genvarloader import svar3_fetch_ends, svar3_fetch_ends_rows

    _, ref = src
    _, p3 = written
    h = gvl.Dataset.open(p3, reference=ref)._seqs
    stored = np.load(p3 / "regions.npy")
    S = len(h.sample_haps)
    starts = (h.input_regions[:, 1] - h.max_jitter).astype(np.int32)
    ends = (h.input_regions[:, 2] + h.max_jitter).astype(np.int32)
    all_haps = np.ascontiguousarray(h.sample_haps.ravel())
    checked = 0
    for ci, rsel in h._contig_groups(h.input_regions):
        contig = h._ds_to_store[ci]
        if contig is None:
            continue
        s, e = starts[rsel], ends[rsel]
        shared = np.asarray(svar3_fetch_ends(h.store, contig, s, e, all_haps, False))
        np.testing.assert_array_equal(shared, stored[rsel, 2])
        rows = np.ascontiguousarray(np.tile(h.sample_haps, (len(rsel), 1)))
        rs, re_ = np.repeat(s, S), np.repeat(e, S)
        per_row = np.asarray(svar3_fetch_ends_rows(h.store, contig, rs, re_, rows))
        assert (per_row >= re_).all()
        # Parallel and serial agree.
        np.testing.assert_array_equal(
            per_row, svar3_fetch_ends_rows(h.store, contig, rs, re_, rows, False)
        )
        checked += 1
    assert checked >= 2
    with pytest.raises(ValueError, match="differ in length"):
        svar3_fetch_ends_rows(h.store, "chr1", starts[:3], ends[:3], h.sample_haps[:2])


def _assert_same_payload(a, b) -> None:
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


@pytest.mark.parametrize("output_length, jitter, deterministic", _BOUND_CASES)
def test_per_batch_fetch_bound_matches_stored_deferred(
    written, src, output_length, jitter, deterministic
):
    _, ref = src
    stored, no_bound = _stored_and_per_batch(written[1], ref)
    stored, no_bound = (
        d.with_seqs(gvl.HapOpt(deferred=True))
        .with_settings(jitter=jitter, deterministic=deterministic, rc_neg=True)
        .with_len(output_length)
        for d in (stored, no_bound)
    )
    for r, s in [(0, 0), (4, 2), (13, 1)]:
        _assert_same_payload(stored[r, s], no_bound[r, s])
    _assert_same_payload(stored[:, :], no_bound[:, :])


def test_svar3_haplotype_lengths_match_svar1(written, src):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref)
    hl1, hl3 = ds1.haplotype_lengths(), ds3.haplotype_lengths()
    assert hl1 is not None and hl3 is not None
    assert (hl1[..., 0] != hl1[..., 1]).any(), "fixture has no het indel"
    np.testing.assert_array_equal(hl3, hl1)


def test_svar3_sample_subset_reordered(written, src):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref)
    sub = ["S2", "S0"]
    a = ds1.subset_to(samples=sub).with_seqs("haplotypes")[:, :]
    b = ds3.subset_to(samples=sub).with_seqs("haplotypes")[:, :]
    _assert_same(a, b)


# 24 chr1 regions that all share their first overlapping variant (the chr1:5
# SNP), alternating strand: more than the 16 that tripped the unstable batch
# SVAR1 argsort in genoray < 6.2.0 (d-laub/genoray#233).
_SHARED_FIRST_BED = pl.DataFrame(
    {
        "chrom": ["chr1"] * 24,
        "chromStart": [i % 4 for i in range(24)],
        "chromEnd": [50 + 5 * i for i in range(24)],
        "strand": ["+", "-"] * 12,
    }
)


@pytest.mark.parametrize("output_length", ["ragged", 50])
@pytest.mark.parametrize("jitter", [0, _MAX_JITTER])
def test_svar3_many_regions_share_first_variant(
    stores, src, tmp_path, output_length, jitter
):
    from genoray import SparseVar

    svar1, svar3 = stores
    _, ref = src
    p1, p3 = tmp_path / "svar1.gvl", tmp_path / "svar3.gvl"
    gvl.write(p1, _SHARED_FIRST_BED, variants=SparseVar(svar1), max_jitter=_MAX_JITTER)
    gvl.write(p3, _SHARED_FIRST_BED, variants=svar3, max_jitter=_MAX_JITTER)
    ds1, ds3 = _open_pair((p1, p3), ref)
    ds1 = _configure(ds1, output_length, jitter, False, True)
    ds3 = _configure(ds3, output_length, jitter, False, True)
    for _ in range(2):
        _assert_same(ds1[:, :], ds3[:, :])


def _region_idx(chrom: str, start: int, end: int) -> int:
    rows = _BED.with_row_index().filter(
        (pl.col("chrom") == chrom)
        & (pl.col("chromStart") == start)
        & (pl.col("chromEnd") == end)
    )
    return int(rows["index"][0])


@pytest.mark.parametrize("output_length", ["ragged", 50])
def test_svar3_deletion_at_contig_end(written, src, output_length):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref)
    r = _region_idx("chr2", 50, 100)
    ds1 = ds1.with_seqs("haplotypes").with_len(output_length)
    ds3 = ds3.with_seqs("haplotypes").with_len(output_length)
    a, b = ds1[r, :], ds3[r, :]
    _assert_same(a, b)
    if output_length == "ragged":
        # S0 ploid 0 carries the 7 bp deletion running to the contig end.
        lens = np.asarray(b.lengths)
        assert lens[0, 0] == 43 and lens[0, 1] == 50, lens


def test_svar3_region_without_sites(written, src):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref)
    for r in (_region_idx("chr3", 0, 50), _region_idx("chr3", 40, 100)):
        a = ds1.with_seqs("haplotypes")[r, :]
        b = ds3.with_seqs("haplotypes")[r, :]
        _assert_same(a, b)
        ref_seq = _REF["chr3"]
        start = int(_BED["chromStart"][r])
        end = int(_BED["chromEnd"][r])
        want = ref_seq[start:end].encode()
        if _BED["strand"][r] == "-":
            want = want[::-1].translate(bytes.maketrans(b"ACGT", b"TGCA"))
        assert bytes(np.asarray(b[0, 0])) == want


def test_svar3_unsupported_modes_raise(written, src):
    _, ref = src
    _, p3 = written
    ds = gvl.Dataset.open(p3, reference=ref)
    with pytest.raises(ValueError, match="not supported for SVAR3"):
        ds.with_seqs("annotated")[0, 0]
    with pytest.warns(DeprecationWarning, match="min_af/max_af"):
        with pytest.raises(ValueError, match="not supported for SVAR3"):
            gvl.Dataset.open(p3, reference=ref, min_af=0.1)
    # This store was converted without INFO fields, so AF is not available.
    with pytest.raises(ValueError, match=r"Missing variant fields: \['AF'\]"):
        gvl.Dataset.open(p3, reference=ref, var_fields=["alt", "ilen", "start", "AF"])


@pytest.fixture(scope="module")
def written_tracks(stores, tmp_path_factory) -> tuple[Path, Path]:
    """The parity BED plus a per-sample BigWig track, via SVAR1 and via SVAR3.

    Every base has a distinct value (sample-dependent, with gaps) so a
    misplaced, dropped or duplicated base changes the output.
    """
    import pyBigWig
    from genoray import SparseVar

    svar1, svar3 = stores
    d = tmp_path_factory.mktemp("svar3_ds_tracks")
    bws = {}
    for i, s in enumerate(["S0", "S1", "S2"]):
        p = d / f"{s}.bw"
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader([(c, len(seq)) for c, seq in _REF.items()], maxZooms=0)
            for ci, (c, seq) in enumerate(_REF.items()):
                # Skip every 7th base so the track has gaps (zeros).
                starts = [j for j in range(len(seq)) if j % 7 != 3]
                bw.addEntries(
                    [c] * len(starts),
                    starts,
                    ends=[j + 1 for j in starts],
                    values=[float(1000 * ci + j + 0.25 * i + 1) for j in starts],
                )
        bws[s] = str(p)
    p1, p3 = d / "svar1.gvl", d / "svar3.gvl"
    tracks = gvl.BigWigs("bw", bws)
    gvl.write(
        p1, _BED, variants=SparseVar(svar1), tracks=tracks, max_jitter=_MAX_JITTER
    )
    gvl.write(p3, _BED, variants=svar3, tracks=tracks, max_jitter=_MAX_JITTER)
    return p1, p3


_FILLS = {
    "repeat5p": gvl.Repeat5p(),
    "constant": gvl.Constant(-1.0),
    "flank": gvl.FlankSample(flank_width=2),
}


@pytest.mark.parametrize("fill", list(_FILLS))
@pytest.mark.parametrize("rc_neg", [True, False])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("jitter", [0, 3])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50, 7])
def test_svar3_tracks_match_svar1(
    written_tracks, src, output_length, jitter, deterministic, rc_neg, fill
):
    """Haplotype-realigned tracks from SVAR3 are byte-identical to SVAR1's."""
    _, ref = src
    ds1, ds3 = _open_pair(written_tracks, ref)
    ds1, ds3 = (
        _configure(d, output_length, jitter, deterministic, rc_neg)
        .with_tracks("bw")
        .with_insertion_fill(_FILLS[fill])
        for d in (ds1, ds3)
    )
    # Two batches: the second draws from an advanced RNG on both sides.
    for _ in range(2):
        h1, t1 = ds1[:, :]
        h3, t3 = ds3[:, :]
        _assert_same(h1, h3)
        _assert_same(t1, t3)
    # Single cells and a sub-batch spanning contig groups.
    for r, s in [(0, 0), (6, 2), (13, 1), (15, 0)]:
        _assert_same(ds1[r, s][1], ds3[r, s][1])
    idx = [1, 9, 11, 14]
    _assert_same(ds1[idx, [0, 2, 1, 0]][1], ds3[idx, [0, 2, 1, 0]][1])


@pytest.mark.parametrize("output_length", ["ragged", 50])
def test_svar3_tracks_per_batch_fetch_bound(written_tracks, src, output_length):
    """Tracks read with no stored fetch bound match the written bound."""
    _, ref = src
    stored, no_bound = _stored_and_per_batch(written_tracks[1], ref)
    stored, no_bound = (
        _configure(d, output_length, 3, False, True).with_tracks("bw")
        for d in (stored, no_bound)
    )
    _assert_same(stored[:, :][1], no_bound[:, :][1])


def test_svar3_tracks_unsupported(written_tracks, src):
    _, ref = src
    _, p3 = written_tracks
    ds = gvl.Dataset.open(p3, reference=ref).with_tracks("bw")
    with pytest.raises(ValueError, match="not supported for SVAR3"):
        ds.with_seqs("annotated")[0, 0]


# ---- store link / fingerprint ----


def _small_bed() -> pl.DataFrame:
    return _BED.filter(pl.col("chrom") == "chr1").head(4)


def test_svar3_store_reconverted_opens(written, src, tmp_path):
    """A store re-converted from the same data with a different tile size opens."""
    bcf, ref = src
    _, p3 = written
    ds_dir = tmp_path / "ds.gvl"
    shutil.copytree(p3, ds_dir)
    want = gvl.Dataset.open(ds_dir, reference=ref).with_seqs("haplotypes")[:, :]

    again = _svar3_from(bcf, ref, tmp_path / "again.svar3", tile_size=8)
    got = gvl.Dataset.open(ds_dir, reference=ref, svar3=again).with_seqs("haplotypes")[
        :, :
    ]
    _assert_same(want, got)


def test_svar3_store_moved_opens(src, tmp_path):
    """Moving the store and the dataset together resolves the relative path."""
    bcf, ref = src
    a = tmp_path / "a"
    a.mkdir()
    store = _svar3_from(bcf, ref, a / "store.svar3")
    gvl.write(a / "ds.gvl", _small_bed(), variants=store)
    want = gvl.Dataset.open(a / "ds.gvl", reference=ref).with_seqs("haplotypes")[:, :]

    b = tmp_path / "b"
    shutil.move(a, b)
    assert not store.exists()
    got = gvl.Dataset.open(b / "ds.gvl", reference=ref).with_seqs("haplotypes")[:, :]
    _assert_same(want, got)


def test_svar3_store_appended_rejected(src, tmp_path):
    """A store appended after gvl.write (a REAL `SparseVar3.append`) is rejected."""
    from genoray import SparseVar3

    bcf, ref = src
    store = _svar3_from(bcf, ref, tmp_path / "store.svar3")
    gvl.write(tmp_path / "ds.gvl", _small_bed(), variants=store)
    gvl.Dataset.open(tmp_path / "ds.gvl", reference=ref)  # opens before the append

    # One new sample, S3, as a separate callset.
    extra_vcf = tmp_path / "extra.vcf"
    lines = _vcf_text().splitlines()
    head = [ln for ln in lines if ln.startswith("##")]
    head.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS3")
    body = [
        "\t".join(ln.split("\t")[:9] + ["1|1"])
        for ln in lines
        if not ln.startswith("#")
    ]
    extra_vcf.write_text("\n".join(head + body) + "\n")
    extra = tmp_path / "extra.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(extra), str(extra_vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(extra)], check=True)
    with pytest.warns(Warning):
        SparseVar3(store).append(extra, reference=ref)
    assert "S3" in SparseVar3(store).available_samples

    with pytest.raises(ValueError, match="(?i)re-run `gvl.write`"):
        gvl.Dataset.open(tmp_path / "ds.gvl", reference=ref)


# ---- spliced haplotypes ----

# Four transcripts alternating contigs (Ta: chr2, Tb: chr1, Tc: chr2, Td: chr1)
# so splice order splits each contig group's rows into gapped, non-monotonic
# destinations. Exons overlap SNPs, insertions and deletions (including chr2's
# contig-end deletion); exon order differs from BED order for Tb and Tc.
_SPLICE_BED = pl.DataFrame(
    {
        "chrom": [
            "chr2",
            "chr1",
            "chr2",
            "chr1",
            "chr2",
            "chr2",
            "chr1",
            "chr1",
            "chr1",
        ],
        "chromStart": [0, 0, 20, 45, 60, 25, 28, 95, 140],
        "chromEnd": [13, 22, 45, 75, 100, 50, 40, 130, 175],
        "strand": ["+", "-", "+", "-", "-", "-", "+", "+", "+"],
        "transcript_id": ["Ta", "Tb", "Ta", "Tb", "Tc", "Tc", "Td", "Td", "Td"],
        "exon_number": [1, 2, 2, 1, 2, 1, 1, 2, 3],
    }
)


@pytest.fixture(scope="module", params=[0, _MAX_JITTER], ids=lambda j: f"mj{j}")
def spliced_written(request, stores, tmp_path_factory) -> tuple[Path, Path]:
    """The splice BED written via SVAR1 and via SVAR3."""
    from genoray import SparseVar

    svar1, svar3 = stores
    d = tmp_path_factory.mktemp("svar3_ds_spliced")
    p1, p3 = d / "svar1.gvl", d / "svar3.gvl"
    mj = request.param
    gvl.write(p1, _SPLICE_BED, variants=SparseVar(svar1), max_jitter=mj)
    gvl.write(p3, _SPLICE_BED, variants=svar3, max_jitter=mj)
    return p1, p3


@pytest.mark.parametrize("rc_neg", [True, False])
def test_svar3_spliced_match_svar1(spliced_written, src, rc_neg):
    _, ref = src
    ds1, ds3 = _open_pair(
        spliced_written, ref, splice_info=("transcript_id", "exon_number")
    )
    ds1 = ds1.with_seqs("haplotypes").with_settings(rc_neg=rc_neg)
    ds3 = ds3.with_seqs("haplotypes").with_settings(rc_neg=rc_neg)
    a, b = ds1[:, :], ds3[:, :]
    assert a.shape == (4, 3, 2, None), a.shape
    _assert_same(a, b)
    # Single cells and a reordered transcript/sample subset.
    for t, s in [(0, 0), (1, 2), (3, 1)]:
        _assert_same(ds1[t, s], ds3[t, s])
    _assert_same(ds1[[2, 0], [2, 0]], ds3[[2, 0], [2, 0]])
    # The fixture exercises indels in exons: some spliced haps differ in length
    # from their reference transcript and from each other.
    lens = np.asarray(b.lengths)
    ref_lens = np.asarray(ds3.with_seqs("reference")[:, :].lengths)
    assert (lens != ref_lens[..., None]).any() and (lens[..., 0] != lens[..., 1]).any()


def test_per_batch_fetch_bound_matches_stored_spliced(spliced_written, src):
    _, ref = src
    stored, no_bound = _stored_and_per_batch(
        spliced_written[1], ref, splice_info=("transcript_id", "exon_number")
    )
    stored = stored.with_seqs("haplotypes").with_settings(rc_neg=True)
    no_bound = no_bound.with_seqs("haplotypes").with_settings(rc_neg=True)
    for t, s in [(0, 0), (1, 2), (3, 1)]:
        _assert_same(stored[t, s], no_bound[t, s])
    _assert_same(stored[:, :], no_bound[:, :])


@pytest.mark.parametrize("rc_neg", [True, False])
def test_svar3_spliced_is_exon_concatenation(spliced_written, src, rc_neg):
    """Each spliced hap is its exons' unspliced haps, in exon order (RC per exon)."""
    _, ref = src
    _, p3 = spliced_written
    spl = gvl.Dataset.open(
        p3, reference=ref, splice_info=("transcript_id", "exon_number")
    ).with_seqs("haplotypes")
    uns = gvl.Dataset.open(p3, reference=ref).with_seqs("haplotypes")
    spl, uns = spl.with_settings(rc_neg=rc_neg), uns.with_settings(rc_neg=rc_neg)
    bed = _SPLICE_BED.with_row_index()
    for t, tid in enumerate(["Ta", "Tb", "Tc", "Td"]):
        rows = bed.filter(pl.col("transcript_id") == tid).sort("exon_number")["index"]
        for s in range(3):
            got = spl[t, s]
            exons = [uns[int(r), s] for r in rows]
            for p in range(2):
                want = b"".join(bytes(np.asarray(e[p])) for e in exons)
                assert bytes(np.asarray(got[p])) == want, (tid, s, p)


_SPLICE = ("transcript_id", "exon_number")


def _exon_crossing_differs(ds) -> None:
    """Fail unless ``var_filter="exonic"`` changes some haplotype of ``ds``."""
    plain = ds.with_settings(var_filter=False)[:, :]
    exonic = ds[:, :]
    assert not np.array_equal(np.asarray(plain.offsets), np.asarray(exonic.offsets)), (
        "fixture has no exon-crossing indel"
    )


@pytest.mark.parametrize("rc_neg", [True, False])
def test_svar3_exonic_spliced_match_svar1(spliced_written, src, rc_neg):
    """Spliced haplotypes with ``var_filter="exonic"`` are byte-identical to SVAR1 (#476)."""
    _, ref = src
    ds1, ds3 = _open_pair(
        spliced_written, ref, splice_info=_SPLICE, var_filter="exonic"
    )
    ds1 = ds1.with_seqs("haplotypes").with_settings(rc_neg=rc_neg)
    ds3 = ds3.with_seqs("haplotypes").with_settings(rc_neg=rc_neg)
    _exon_crossing_differs(ds3)
    _assert_same(ds1[:, :], ds3[:, :])
    for t, s in [(0, 0), (1, 2), (3, 1)]:
        _assert_same(ds1[t, s], ds3[t, s])
    _assert_same(ds1[[2, 0], [2, 0]], ds3[[2, 0], [2, 0]])
    # The per-batch fetch bound gives the same bytes as the stored one.
    _assert_same(_no_bound(ds3)[:, :], ds3[:, :])


@pytest.mark.parametrize("rc_neg", [True, False])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("jitter", [0, 3])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50, 7])
def test_svar3_exonic_unspliced_match_svar1(
    written, src, output_length, jitter, deterministic, rc_neg
):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref, var_filter="exonic")
    ds1 = _configure(ds1, output_length, jitter, deterministic, rc_neg)
    ds3 = _configure(ds3, output_length, jitter, deterministic, rc_neg)
    for _ in range(2):
        _assert_same(ds1[:, :], ds3[:, :])


def test_svar3_exonic_haplotype_lengths_match_svar1(written, src):
    _, ref = src
    ds1, ds3 = _open_pair(written, ref, var_filter="exonic")
    hl1, hl3 = ds1.haplotype_lengths(), ds3.haplotype_lengths()
    assert hl1 is not None and hl3 is not None
    np.testing.assert_array_equal(hl3, hl1)
    plain = _open_pair(written, ref)[1].haplotype_lengths()
    assert not np.array_equal(hl3, plain), "fixture has no region-crossing indel"
    # Queries (region r, sample s) over each region's own coordinates.
    r, s = np.arange(4), np.array([0, 1, 2, 0])
    idx = np.ravel_multi_index((r, s), (ds3.n_regions, ds3.n_samples))
    regions = np.ascontiguousarray(ds3._seqs.input_regions[r, :3], np.int32)
    np.testing.assert_array_equal(
        ds3._seqs.haplotype_lengths_for_plan(idx, regions),
        ds1._seqs.haplotype_lengths_for_plan(idx, regions),
    )


def _payload_bytes(payload, reference) -> tuple[np.ndarray, np.ndarray]:
    from genvarloader._gpu._hap_exec import execute_segments_cpu

    plan = {
        "seg_out": payload.seg_out,
        "seg_len": payload.seg_len,
        "seg_kind": payload.seg_kind,
        "seg_src": payload.seg_src,
        "row_seg_offsets": payload.row_seg_offsets,
        "row_len": np.diff(payload.row_offsets),
        "alt_pool": payload.alt_pool,
    }
    return execute_segments_cpu(
        plan, reference.reference, reference.offsets, payload.pad_char
    )


@pytest.mark.parametrize("spliced", [False, True])
def test_svar3_exonic_deferred_matches_cpu(written, spliced_written, src, spliced):
    """A deferred ``HapPayload`` with the exonic filter builds the CPU bytes."""
    _, ref = src
    kw = {"splice_info": _SPLICE} if spliced else {}
    p3 = (spliced_written if spliced else written)[1]
    # No reverse complement: the payload carries it as flags, applied on device.
    ds = gvl.Dataset.open(p3, reference=ref, var_filter="exonic", **kw).with_settings(
        rc_neg=False
    )
    cpu = ds.with_seqs("haplotypes")[:, :]
    payload = ds.with_seqs(gvl.HapOpt(deferred=True))[:, :]
    data, offsets = _payload_bytes(payload, ds._seqs.reference)
    if spliced:  # rows are exons; the CPU output is one row per transcript
        offsets = payload.group_offsets
    np.testing.assert_array_equal(offsets, np.asarray(cpu.offsets).ravel())
    np.testing.assert_array_equal(data, np.asarray(cpu.data).view(np.uint8))


def test_svar3_exonic_issue_476_reprex(tmp_path):
    """The #476 reprex: an intron-to-exon deletion is dropped from the spliced
    haplotype on SVAR3 (written and write-free) as on SVAR2."""
    from genoray import SparseVar2, SparseVar3

    ref = tmp_path / "ref.fa"
    ref.write_text(">chr1\n" + "ACGT" * 250 + "\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = tmp_path / "in.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=1000>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2\n"
        "chr1\t101\t.\tA\tC\t.\tPASS\t.\tGT\t0|1\t1|0\n"
        "chr1\t298\t.\tCGTACG\tC\t.\tPASS\t.\tGT\t1|0\t0|1\n"
    )
    bcf = tmp_path / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    svar2, svar3 = tmp_path / "s.svar2", tmp_path / "s.svar3"
    SparseVar2.from_vcf(svar2, bcf, ref, max_mem="1g")
    SparseVar3.from_vcf(svar3, bcf, reference=ref)
    bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "chromStart": [80, 300],
            "chromEnd": [250, 450],
            "strand": ["+", "+"],
            "transcript_id": ["tx1", "tx1"],
            "exon_number": [1, 2],
        }
    )
    g2, g3 = tmp_path / "s2.gvl", tmp_path / "s3.gvl"
    gvl.write(g2, bed, svar2)
    gvl.write(g3, bed, svar3)
    opened = [
        gvl.Dataset.open(g, reference=ref, splice_info=_SPLICE, var_filter="exonic")
        for g in (g2, g3)
    ]
    free = gvl.Dataset.from_svar3(svar3, bed, ref, splice_info=_SPLICE).with_settings(
        var_filter="exonic"
    )
    want = opened[0].with_seqs("haplotypes")[0, 0]
    assert [len(bytes(np.asarray(h))) for h in want] == [320, 320]
    for ds in (opened[1], free):
        _assert_same(want, ds.with_seqs("haplotypes")[0, 0])


# ---- review follow-ups ----


def test_svar3_chr_stripped_bed_matches_svar1(stores, src, tmp_path):
    """A BED without the store's ``chr`` prefix reads byte-identical to SVAR1."""
    from genoray import SparseVar

    svar1, svar3 = stores
    _, ref = src
    bed = _BED.with_columns(pl.col("chrom").str.strip_prefix("chr"))
    p1, p3 = tmp_path / "svar1.gvl", tmp_path / "svar3.gvl"
    gvl.write(p1, bed, variants=SparseVar(svar1), max_jitter=_MAX_JITTER)
    gvl.write(p3, bed, variants=svar3, max_jitter=_MAX_JITTER)
    ds1, ds3 = _open_pair((p1, p3), ref)
    ds1 = _configure(ds1, 50, _MAX_JITTER, False, True)
    ds3 = _configure(ds3, 50, _MAX_JITTER, False, True)
    for _ in range(2):
        _assert_same(ds1[:, :], ds3[:, :])


def test_svar3_runtime_needs_no_python_sparsevar3(
    written, stores, src, tmp_path, monkeypatch
):
    """``gvl.write`` and ``Dataset.open`` read ``.svar3`` without ``genoray.SparseVar3``.

    gvl reads the store through its own compiled ``Svar3Store``, so a genoray
    without ``SparseVar3`` (before 6.2.0) can still write and read ``.svar3``
    datasets. Building the store (the fixture) is the only step
    that needs the Python class.
    """
    import genoray

    _, svar3 = stores
    _, ref = src
    _, p3_ref = written
    want = gvl.Dataset.open(p3_ref, reference=ref).with_seqs("haplotypes")[:, :]

    # genoray resolves SparseVar3 lazily (PEP 562): drop any cached attribute and
    # make its module unimportable, as on a released genoray without SVAR3.
    monkeypatch.delattr(genoray, "SparseVar3", raising=False)
    monkeypatch.setitem(sys.modules, "genoray._svar3", None)
    with pytest.raises(ImportError):
        from genoray import SparseVar3  # noqa: F401

    p3 = tmp_path / "svar3.gvl"
    gvl.write(p3, _BED, variants=svar3, max_jitter=_MAX_JITTER)
    np.testing.assert_array_equal(
        np.load(p3 / "regions.npy"), np.load(p3_ref / "regions.npy")
    )
    got = gvl.Dataset.open(p3, reference=ref).with_seqs("haplotypes")[:, :]
    _assert_same(want, got)


def test_svar3_write_accepts_sparsevar3_instance(written, stores, tmp_path):
    from genoray import SparseVar3

    _, svar3 = stores
    _, p3_ref = written
    p3 = tmp_path / "svar3.gvl"
    gvl.write(p3, _BED, variants=SparseVar3(svar3), max_jitter=_MAX_JITTER)
    np.testing.assert_array_equal(
        np.load(p3 / "regions.npy"), np.load(p3_ref / "regions.npy")
    )


def test_svar3_no_reference_raises_actionable(written):
    _, p3 = written
    ds = gvl.Dataset.open(p3)
    with pytest.raises(ValueError, match="reference="):
        ds[0, 0]
    str(ds)  # the repr must not fail on the no-reference default view


def test_svar3_repr_lists_supported_kinds(written, src):
    _, ref = src
    _, p3 = written
    ds = gvl.Dataset.open(p3, reference=ref).with_seqs("haplotypes")
    assert "Sequence type: reference [haplotypes] variants variant-windows\n" in str(ds)


def test_svar3_concat_not_supported(written, tmp_path):
    _, p3 = written
    with pytest.raises(NotImplementedError, match="SVAR3"):
        gvl.concat(tmp_path / "cat.gvl", [p3, p3], axis="regions")
    assert not (tmp_path / "cat.gvl").exists()


# Runs in a fresh interpreter so a hang fails as a subprocess timeout instead of
# wedging pytest. The parallel parent read brings up rayon's global pool; forked
# DataLoader workers inherit that pool without its threads, so a worker read
# that hands work to it blocks forever.
_FORK_SCRIPT = """
import dataclasses
import sys
import numpy as np
import genvarloader as gvl

path, ref, length, bound = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
length = int(length) if length.isdigit() else length
ds = (
    gvl.Dataset.open(path, reference=ref, deterministic=True)
    .with_seqs("haplotypes")
    .with_len(length)
)
if bound == "per-batch":
    # No stored fetch bound: every read computes it (another store query).
    ds = dataclasses.replace(ds, _seqs=dataclasses.replace(ds._seqs, windows=None))
# A parallel read in the parent starts rayon's global pools (GVL's, and
# seqpro-core's for a variable-length read) before the workers fork.
want = ds.with_settings(parallel=True)[:, :]
want = want.reshape(-1, *want.shape[2:])
dl = ds.with_settings(parallel=True).to_dataloader(
    batch_size=4, num_workers=2, collate_fn=list
)
got = [item for batch in dl for item in batch]
assert len(got) == len(want)
for g, w in zip(got, want):
    # Variable-length items are padded per item; the parent's read is padded
    # to the longest item, with b"N".
    n = g.shape[-1]
    np.testing.assert_array_equal(g, w[..., :n])
    assert (w[..., n:] == b"N").all()
print("OK", len(got))
"""


@pytest.mark.parametrize("bound", ["stored", "per-batch"])
@pytest.mark.parametrize("length", [50, "variable"])
def test_svar3_dataloader_workers_after_parallel_parent_read(
    written, src, length, bound
):
    """Forked DataLoader workers read after the parent ran a parallel read.

    ``"variable"`` pads each item through seqpro-core's ``to_padded`` kernel,
    which always uses rayon; it must run on a private pool in the workers.
    """
    pytest.importorskip("torch")
    _, ref = src
    _, p3 = written
    # Own session, so a hang can be cleaned up as a group: hung workers would
    # otherwise outlive the killed script.
    proc = subprocess.Popen(
        [sys.executable, "-c", _FORK_SCRIPT, str(p3), str(ref), str(length), bound],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        pytest.fail("DataLoader workers hung after a parallel read in the parent")
    assert proc.returncode == 0, err[-3000:]
    assert out.startswith("OK 48"), out
