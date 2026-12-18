"""Tests for the `.svar3` write path: `_write_from_svar3` + dispatch.

SVAR1 is the oracle for the write-time region extension: a dataset written
from a `.svar3` store must store the same `regions.npy` as one written from a
`.svar` store converted from the same VCF.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import seqpro as sp

import genvarloader as gvl
from genvarloader._dataset._svar3_link import Svar3Link

# 0-based positions of the shared fixture (tests/dataset/conftest.py): DEL
# anchored at 11 removes [12, 14) on S1 ploid 0; INS at 6 (+2) on S0 ploid 1,
# INS at 18 (+2) on every hap.
_SHARED_BED = pl.DataFrame(
    {
        "chrom": ["chr1"] * 6,
        # [5, 13) ends inside the deletion; [10, 15) holds it, so S1 ploid 0 is
        # short and must extend; [25, 40) holds no indel.
        "chromStart": [0, 5, 5, 10, 13, 25],
        "chromEnd": [20, 15, 13, 15, 16, 40],
    }
)


def _sorted_ends(bed: pl.DataFrame) -> np.ndarray:
    """Input chromEnd in `regions.npy` row order (gvl.write sorts the BED)."""
    return sp.bed.sort(bed)["chromEnd"].to_numpy()


def _write_pair(
    tmp_path: Path, bed: pl.DataFrame, svar1: Path, svar3: Path
) -> tuple[Path, Path]:
    from genoray import SparseVar

    p1 = tmp_path / "svar1.gvl"
    p3 = tmp_path / "svar3.gvl"
    gvl.write(p1, bed, variants=SparseVar(svar1), overwrite=True)
    gvl.write(p3, bed, variants=svar3, overwrite=True)
    return p1, p3


def _assert_same_dataset(p1: Path, p3: Path) -> None:
    r1 = np.load(p1 / "regions.npy")
    r3 = np.load(p3 / "regions.npy")
    assert np.array_equal(r1, r3), f"regions differ:\nsvar1={r1}\nsvar3={r3}"
    m1 = json.loads((p1 / "metadata.json").read_text())
    m3 = json.loads((p3 / "metadata.json").read_text())
    for k in ("samples", "contigs", "ploidy", "n_regions"):
        assert m1[k] == m3[k], k


def test_write_svar3_regions_match_svar1(
    svar1_store: Path, svar3_store: Path, tmp_path: Path
):
    p1, p3 = _write_pair(tmp_path, _SHARED_BED, svar1_store, svar3_store)
    _assert_same_dataset(p1, p3)
    # The fixture must actually exercise the extension.
    r1 = np.load(p1 / "regions.npy")
    assert (r1[:, 2] > _sorted_ends(_SHARED_BED)).any()

    md = json.loads((p3 / "metadata.json").read_text())
    link = Svar3Link.model_validate(md["svar3_link"])
    assert Path(link.absolute_path) == svar3_store.resolve()
    assert link.fingerprint.n_sites["chr1"] > 0
    assert md["svar_link"] is None and md["svar2_link"] is None

    meta = json.loads((p3 / "genotypes" / "svar3_meta.json").read_text())
    # format_minor / features are diagnostics: asserted for presence in a dedicated test.
    diag = {k: meta.pop(k) for k in ("format_minor", "features")}
    assert isinstance(diag["format_minor"], int)
    assert meta == {
        "store_samples": ["S0", "S1", "S2"],
        "ploidy": 2,
        "contig_map": {"chr1": "chr1"},
    }
    # No per-region genotype arrays.
    assert sorted(p.name for p in (p3 / "genotypes").iterdir()) == ["svar3_meta.json"]


def test_write_svar3_chr_prefix(svar1_store: Path, svar3_store: Path, tmp_path: Path):
    bed = _SHARED_BED.with_columns(chrom=pl.lit("1"))
    p1, p3 = _write_pair(tmp_path, bed, svar1_store, svar3_store)
    _assert_same_dataset(p1, p3)
    meta = json.loads((p3 / "genotypes" / "svar3_meta.json").read_text())
    assert meta["contig_map"] == {"1": "chr1"}


def test_write_svar3_requires_extend_to_length(svar3_store: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="extend_to_length"):
        gvl.write(
            tmp_path / "ds.gvl",
            _SHARED_BED,
            variants=svar3_store,
            extend_to_length=False,
        )
    assert not (tmp_path / "ds.gvl").exists()


def test_write_svar3_sample_subset(
    svar1_store: Path, svar3_store: Path, tmp_path: Path
):
    from genoray import SparseVar

    p1 = tmp_path / "svar1.gvl"
    p3 = tmp_path / "svar3.gvl"
    gvl.write(p1, _SHARED_BED, variants=SparseVar(svar1_store), samples=["S1"])
    gvl.write(p3, _SHARED_BED, variants=svar3_store, samples=["S1"])
    _assert_same_dataset(p1, p3)


# ---------------------------------------------------------------------------
# A denser fixture: two contigs, chained deletions that force several
# extension rounds, deletions spanning region starts and ends, overlapping
# deletions on different haplotypes, a SNP and a deletion sharing a POS, and a
# small SVAR3 tile size so deletions cross tiles.

_RICH_REF = {
    "chr1": "GCTAAAGACAATTACATAACATACACGTCAGCACGAAACTTGTTGGCCCAGTGTGAATCGCTTAAGGGTTAAGTAAGTGTGATGCATACGCCTTTACTTGCTGTGTCCACCCCATCGGACTGGCATTTTTATTACACTCAGAAACAGAACTCGGGTAATTTTGACAGGTCACGCAGAGGCGCGCCCTCCTGAAGTGCGTG",
    "chr2": "GACACTCGCTATGAATCTCTGATTTACCCACTCTGCCAAACTCCAGCGCGGTCAGTTCCATCACCCTAAGTAACCGAATAATGCGTTCGCTCTATTGACT",
}

# (contig, 1-based POS, kind, size, genotypes for S0 S1 S2)
#   kind: "snp" | "ins" (size inserted bases) | "del" (size deleted bases)
_RICH_VARS = [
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
]

_RICH_BED = pl.DataFrame(
    {
        "chrom": ["chr1"] * 17 + ["chr2"] * 4,
        "chromStart": [
            *(0, 5, 8, 12, 25, 28, 45, 55, 60, 50, 95, 118, 140, 145, 160, 190, 99),
            *(0, 10, 18, 60),
        ],
        "chromEnd": [
            *(
                20,
                15,
                12,
                25,
                40,
                33,
                65,
                75,
                80,
                62,
                105,
                125,
                160,
                155,
                200,
                200,
                102,
            ),
            *(10, 20, 30, 100),
        ],
    }
)


def _rich_vcf() -> str:
    lines = [
        "##fileformat=VCFv4.2",
        *(f"##contig=<ID={c},length={len(s)}>" for c, s in _RICH_REF.items()),
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2",
    ]
    for c, pos, kind, size, gts in _RICH_VARS:
        seq = _RICH_REF[c]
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
def rich_stores(tmp_path_factory) -> tuple[Path, Path]:
    from genoray import VCF, SparseVar, SparseVar3

    d = tmp_path_factory.mktemp("svar3_rich")
    ref = d / "ref.fa"
    ref.write_text("".join(f">{c}\n{s}\n" for c, s in _RICH_REF.items()))
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_rich_vcf())
    bcf = d / "in.bcf"
    # Left-align first: SVAR3 conversion normalizes against the reference and
    # SVAR1 does not, so an un-normalized input would give the two stores
    # different variants. gvl requires normalized input anyway.
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)

    svar1 = d / "store.svar"
    SparseVar.from_vcf(svar1, VCF(bcf), max_mem="64m", overwrite=True)
    svar3 = d / "store.svar3"
    SparseVar3.from_vcf(svar3, bcf, reference=ref, tile_size=16, overwrite=True)
    return svar1, svar3


def test_write_svar3_rich_regions_match_svar1(rich_stores, tmp_path: Path):
    svar1, svar3 = rich_stores
    p1, p3 = _write_pair(tmp_path, _RICH_BED, svar1, svar3)
    _assert_same_dataset(p1, p3)
    r1 = np.load(p1 / "regions.npy")
    # Several regions extend, some by more than one extension round.
    ext = r1[:, 2] - _sorted_ends(_RICH_BED)
    assert (ext > 0).sum() >= 5, ext


@pytest.mark.parametrize("samples", [["S0"], ["S2"], ["S0", "S2"]])
def test_write_svar3_rich_sample_subsets(rich_stores, tmp_path: Path, samples):
    from genoray import SparseVar

    svar1, svar3 = rich_stores
    p1 = tmp_path / "svar1.gvl"
    p3 = tmp_path / "svar3.gvl"
    gvl.write(p1, _RICH_BED, variants=SparseVar(svar1), samples=samples)
    gvl.write(p3, _RICH_BED, variants=svar3, samples=samples)
    _assert_same_dataset(p1, p3)


def _random_case(seed: int, d: Path) -> tuple[Path, Path, pl.DataFrame]:
    """A random normalized VCF (one contig, 3 samples), both stores, 40 regions."""
    import random

    from genoray import VCF, SparseVar, SparseVar3

    rng = random.Random(seed)
    length = 400
    seq = "".join(rng.choice("ACGT") for _ in range(length))
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{seq}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    lines = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID=chr1,length={length}>",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2",
    ]
    covered = [0] * 6  # last reference base each hap's calls cover
    pos = 2
    while pos < length - 40:
        pos += rng.randint(1, 8)
        kind = rng.choice(["snp", "ins", "del", "del"])
        size = rng.randint(1, 15)
        anchor = seq[pos - 1]
        if kind == "snp":
            ref_a, alt, span = anchor, "ACGT"[("ACGT".index(anchor) + 1) % 4], 1
        elif kind == "ins":
            ref_a = anchor
            alt = anchor + "".join(rng.choice("ACGT") for _ in range(size))
            span = 1
        else:
            ref_a, alt, span = seq[pos - 1 : pos + size], anchor, size + 1
        gts = []
        for h in range(6):
            carry = rng.random() < 0.35 and covered[h] < pos
            if carry:
                covered[h] = pos + span - 1
            gts.append("1" if carry else "0")
        lines.append(
            f"chr1\t{pos}\t.\t{ref_a}\t{alt}\t.\t.\t.\tGT\t"
            + "\t".join(f"{gts[2 * i]}|{gts[2 * i + 1]}" for i in range(3))
        )
    vcf = d / "in.vcf"
    vcf.write_text("\n".join(lines) + "\n")
    bcf = d / "in.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
        capture_output=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    svar1 = d / "store.svar"
    SparseVar.from_vcf(svar1, VCF(bcf), max_mem="64m", overwrite=True)
    svar3 = d / "store.svar3"
    SparseVar3.from_vcf(svar3, bcf, reference=ref, tile_size=16, overwrite=True)
    starts = [rng.randint(0, length - 30) for _ in range(40)]
    bed = pl.DataFrame(
        {
            "chrom": ["chr1"] * 40,
            "chromStart": starts,
            "chromEnd": [min(length, s + rng.randint(1, 40)) for s in starts],
        }
    )
    return svar1, svar3, bed


#: A seed whose regions include ties that SVAR1's batch kernel misassigns.
_TIE_SEED = 0


def test_write_svar3_matches_per_region_svar1(tmp_path: Path):
    """40 random regions, several sharing their first overlapping variant.

    Before genoray 6.2.0, SVAR1's batch kernel (`_find_starts_ends_with_length`)
    re-sorted regions with numba's unstable `np.argsort` on that variant index,
    so with ties (and more than 16 regions) it could pair one region's start/end
    with another's slot and swap their extensions (d-laub/genoray#233). SVAR3
    computes each region independently, so the oracle here is SVAR1 run one
    region at a time, which does not depend on that fix.
    """
    from genoray import SparseVar

    svar1, svar3, bed = _random_case(_TIE_SEED, tmp_path)
    p3 = tmp_path / "svar3.gvl"
    gvl.write(p3, bed, variants=svar3)
    got = np.load(p3 / "regions.npy")

    sb = sp.bed.sort(bed)
    want = []
    for i in range(sb.height):
        pi = tmp_path / f"svar1_{i}.gvl"
        gvl.write(pi, sb[i], variants=SparseVar(svar1))
        want.append(np.load(pi / "regions.npy")[0])
    assert np.array_equal(got, np.stack(want))
    assert (got[:, 2] > sb["chromEnd"].to_numpy()).sum() >= 10


# Fixed lengths are capped by the shortest region (1 bp) + 2 * max_jitter.
@pytest.mark.parametrize("output_length, jitter", [("ragged", 2), (5, 0), (1, 2)])
def test_svar3_per_batch_fetch_bound_random_case(tmp_path: Path, output_length, jitter):
    """Reads with a per-batch (per-row) fetch bound equal reads with the stored
    one on the tie-rich random case, where a row's own bound can exceed the
    write-time region bound (SVAR1 takes the greatest-POS call's end, not the
    greatest end)."""
    import dataclasses

    _, svar3, bed = _random_case(_TIE_SEED, tmp_path)
    p3 = tmp_path / "svar3.gvl"
    gvl.write(p3, bed, variants=svar3, max_jitter=2)
    ref = tmp_path / "ref.fa"

    def open_(no_bound: bool):
        ds = gvl.Dataset.open(p3, reference=ref, rng=7)
        if no_bound:
            ds = dataclasses.replace(
                ds, _seqs=dataclasses.replace(ds._seqs, windows=None)
            )
        return (
            ds.with_seqs("haplotypes")
            .with_settings(jitter=jitter, deterministic=output_length == "ragged")
            .with_len(output_length)
        )

    a, b = open_(False), open_(True)
    for _ in range(2):
        x, y = a[:, :], b[:, :]
        if isinstance(x, np.ndarray):
            assert np.array_equal(x.view("u1"), y.view("u1"))
        else:
            assert np.array_equal(np.asarray(x.offsets), np.asarray(y.offsets))
            assert np.array_equal(
                np.asarray(x.data).view("u1"), np.asarray(y.data).view("u1")
            )
    for r in range(a.n_regions):
        for s in range(a.n_samples):
            x, y = a[r, s], b[r, s]
            xd = x if isinstance(x, np.ndarray) else np.asarray(x.data)
            yd = y if isinstance(y, np.ndarray) else np.asarray(y.data)
            assert np.array_equal(xd.view("u1"), yd.view("u1")), (r, s)

    h = b._seqs
    r_q = np.repeat(np.arange(a.n_regions), a.n_samples)
    cells = np.tile(h.sample_haps, (a.n_regions, 1))
    per_row = h._windows_for(r_q, cells)[:, 2].reshape(a.n_regions, a.n_samples)
    stored = np.load(p3 / "regions.npy")[:, 2]
    # Non-max semantics are real in this fixture: some row exceeds its region.
    assert (per_row > stored[:, None]).any()


def test_svar3_link_accepts_reconverted_store(
    vcf_and_ref, svar3_store: Path, tmp_path: Path
):
    from genoray import SparseVar3

    from genvarloader._dataset._svar3_link import (
        _verify_svar3_fingerprint,
        make_svar3_link,
    )

    gvl_path = tmp_path / "ds.gvl"
    gvl_path.mkdir()
    link = make_svar3_link(gvl_path, svar3_store)
    assert link.fingerprint.samples == ["S0", "S1", "S2"]
    assert link.fingerprint.ploidy == 2
    assert link.fingerprint.contigs == ["chr1"]

    # Same content, different store directory and tile layout: accepted.
    bcf, ref = vcf_and_ref
    again = tmp_path / "again.svar3"
    SparseVar3.from_vcf(again, bcf, reference=ref, tile_size=8, overwrite=True)
    _verify_svar3_fingerprint(again, link)


def test_svar3_link_rejects_changed_content(svar3_store: Path, tmp_path: Path):
    from genvarloader._dataset._svar3_link import (
        _verify_svar3_fingerprint,
        make_svar3_link,
    )

    gvl_path = tmp_path / "ds.gvl"
    gvl_path.mkdir()
    link = make_svar3_link(gvl_path, svar3_store)
    fp = link.fingerprint
    grown = link.model_copy(
        update={
            "fingerprint": fp.model_copy(
                update={"n_sites": {c: n + 1 for c, n in fp.n_sites.items()}}
            )
        }
    )
    with pytest.raises(ValueError, match="Re-run `gvl.write`"):
        _verify_svar3_fingerprint(svar3_store, grown)
    fewer = link.model_copy(
        update={"fingerprint": fp.model_copy(update={"samples": ["S0", "S1"]})}
    )
    with pytest.raises(ValueError, match="samples"):
        _verify_svar3_fingerprint(svar3_store, fewer)
    _verify_svar3_fingerprint(svar3_store, None)  # no link: no-op


def test_svar3_resolve_order(svar3_store: Path, tmp_path: Path):
    from genvarloader._dataset._svar3_link import _resolve_svar3, make_svar3_link

    gvl_path = tmp_path / "ds.gvl"
    gvl_path.mkdir()
    link = make_svar3_link(gvl_path, svar3_store)
    assert _resolve_svar3(gvl_path, link, None) == svar3_store.resolve()
    other = tmp_path / "other.svar3"
    other.mkdir()
    assert _resolve_svar3(gvl_path, link, other) == other
    with pytest.raises(FileNotFoundError):
        _resolve_svar3(gvl_path, link, tmp_path / "absent.svar3")
    # Link points nowhere: fall back to the single sibling *.svar3.
    gone = link.model_copy(
        update={"relative_path": "nope.svar3", "absolute_path": "/nope.svar3"}
    )
    assert _resolve_svar3(gvl_path, gone, None) == other


def test_write_svar3_records_format_diagnostics(svar3_store: Path, tmp_path: Path):
    """`format_minor`/`features` are recorded but never part of the fingerprint."""
    from genoray import SparseVar3

    from genvarloader._dataset._svar3_link import _verify_svar3_fingerprint

    store_meta = json.loads((svar3_store / "meta.json").read_text())
    out = tmp_path / "ds.gvl"
    gvl.write(out, _SHARED_BED, variants=SparseVar3(svar3_store), overwrite=True)
    meta_path = out / "genotypes" / "svar3_meta.json"
    meta = json.loads(meta_path.read_text())
    assert meta["format_minor"] == store_meta["format_minor"]
    assert set(meta["features"]) == {"required", "optional"}
    assert meta["features"] == {
        "required": store_meta["features"]["required"],
        "optional": store_meta["features"]["optional"],
    }

    # A different format_minor in the dataset's record must not invalidate the link.
    meta["format_minor"] += 5
    meta_path.write_text(json.dumps(meta))
    md = json.loads((out / "metadata.json").read_text())
    link = Svar3Link.model_validate(md["svar3_link"])
    _verify_svar3_fingerprint(svar3_store, link)
