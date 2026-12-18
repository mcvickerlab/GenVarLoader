"""Shared fixtures for tests/dataset/."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pytest
import pyBigWig

import genvarloader as gvl
from tests.conftest import _SVAR2_REF as _REF

SEQLEN = 20

# 40 bp reference (chr1). VCF POS (1-based) -> 0-based: SNP@2 (A>G), INS@6
# (C>CAT), dense SNP@9 (G>C, carried by 3 haps), DEL@11 (GTA>G, ilen -2).
# Mirrors the SVAR2-parity fixture in tests/dataset/test_svar2_dataset.py
# (`_src`/`svar_fixture`) -- same VCF, reused here for the streaming SVAR1
# window-read parity test (Task 4).
_SVAR1_STREAM_REF = "ACAGTACATGGGTACTAGCTAGGCTAACCGGTTAACCGGT"
_SVAR1_STREAM_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1
chr1\t3\t.\tA\tG\t.\t.\t.\tGT\t1|0\t0|0
chr1\t7\t.\tC\tCAT\t.\t.\t.\tGT\t0|1\t1|1
chr1\t10\t.\tG\tC\t.\t.\t.\tGT\t1|1\t1|0
chr1\t12\t.\tGTA\tG\t.\t.\t.\tGT\t1|1\t0|1
"""


@dataclass(slots=True)
class Svar1DatasetFixture:
    """Matched inputs for the streaming SVAR1 window-read parity test: the
    live `.svar` store + reference + 1-region bed to drive `_Svar1Backend`
    directly, and an independently-written+opened `gvl.Dataset` over the same
    store/bed/reference to compare against."""

    svar_path: Path
    reference_path: Path
    contigs: list[str]
    bed: pl.DataFrame
    dataset: gvl.Dataset


@pytest.fixture(scope="module")
def svar1_dataset_fixture(tmp_path_factory) -> Svar1DatasetFixture:
    from genoray import SparseVar, VCF

    d = tmp_path_factory.mktemp("svar1_stream_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_SVAR1_STREAM_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_SVAR1_STREAM_VCF)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)

    svar_path = tmp_path_factory.mktemp("svar1_stream_store") / "store.svar"
    SparseVar.from_vcf(
        svar_path, VCF(bcf), max_mem="1g", samples=["S0", "S1"], overwrite=True
    )

    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})

    out = tmp_path_factory.mktemp("svar1_stream_ds") / "d1.gvl"
    gvl.write(out, bed, variants=SparseVar(svar_path), samples=None, overwrite=True)
    dataset = gvl.Dataset.open(out, reference=ref)

    return Svar1DatasetFixture(
        svar_path=svar_path,
        reference_path=ref,
        contigs=["chr1"],
        bed=bed,
        dataset=dataset,
    )


# Two-contig reference + variants for the Task 5 multi-region/multi-contig
# streaming parity test. chr1 reuses `_SVAR1_STREAM_REF`/its 4 variants
# (SNP@3, INS@7, SNP@10, DEL@12); chr2 is a distinct 40bp reference with its
# own SNP + insertion, matching the `_REF2`/`_VCF2` pattern in
# `test_svar2_dataset.py`'s multicontig fixtures. Extended to 3 samples.
_SVAR1_MC_REF2 = "TTGGCCAATTGGCCAATTACGTACGTTTGGCCAATTGGCC"
_SVAR1_MC_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##contig=<ID=chr2,length=40>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2
chr1\t3\t.\tA\tG\t.\t.\t.\tGT\t1|0\t0|0\t0|1
chr1\t7\t.\tC\tCAT\t.\t.\t.\tGT\t0|1\t1|1\t1|0
chr1\t10\t.\tG\tC\t.\t.\t.\tGT\t1|1\t1|0\t0|1
chr1\t12\t.\tGTA\tG\t.\t.\t.\tGT\t1|1\t0|1\t1|1
chr2\t5\t.\tC\tT\t.\t.\t.\tGT\t1|0\t1|1\t0|1
chr2\t9\t.\tT\tTGG\t.\t.\t.\tGT\t0|1\t1|0\t1|1
chr2\t21\t.\tG\tA\t.\t.\t.\tGT\t1|1\t0|1\t1|0
"""


@dataclass(slots=True)
class Svar1MultiContigFixture:
    """Matched inputs for the Task 5 public `StreamingDataset` parity test:
    an unsorted, interleaved-contig bed (>=2 contigs, >=10 regions, 3
    samples) over a live `.svar` store + reference, plus the path to an
    independently-written `gvl.Dataset` directory over the same bed/store to
    compare against (opened lazily by the test via `gvl.Dataset.open`)."""

    svar_path: Path
    reference_path: Path
    contigs: list[str]
    bed: pl.DataFrame
    dataset_path: Path


@pytest.fixture(scope="module")
def svar1_multicontig_fixture(tmp_path_factory) -> Svar1MultiContigFixture:
    from genoray import SparseVar, VCF

    d = tmp_path_factory.mktemp("svar1_mc_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_SVAR1_STREAM_REF}\n>chr2\n{_SVAR1_MC_REF2}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_SVAR1_MC_VCF)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)

    svar_path = tmp_path_factory.mktemp("svar1_mc_store") / "store.svar"
    # `samples=None` (not an explicit `["S0", "S1", "S2"]` list, even though that
    # list names the VCF's full population): `SparseVar.from_vcf` treats ANY
    # explicit `samples=` as a subsetting request and unconditionally recomputes
    # + caches AF into `index.arrow` as a side effect (`_write_from_reader`'s
    # `subsetting_samples` branch), even when the "subset" is the whole cohort.
    # This fixture is relied on elsewhere as the UN-cached case (Wave B PR-B2,
    # #317/#319 AF-missing guard test) -- `samples=None` takes the "not
    # subsetting" path and skips that AF computation, while still preserving the
    # VCF's native S0/S1/S2 order (`caller_samples = list(vcf.available_samples)`).
    SparseVar.from_vcf(
        svar_path,
        VCF(bcf),
        max_mem="1g",
        samples=None,
        overwrite=True,
    )

    # 12 regions (6 per contig, 20bp sliding windows), UNSORTED / interleaved
    # chrom order -- exercises the original-bed-row-order <-> sorted-storage
    # translation on both the streaming and written-dataset sides.
    starts = [0, 4, 8, 12, 16, 20]
    rows = []
    for i, s in enumerate(starts):
        # alternate contigs per row so the bed is genuinely interleaved, not
        # just "all of chr2 then all of chr1".
        c1, c2 = ("chr2", "chr1") if i % 2 == 0 else ("chr1", "chr2")
        rows.append({"chrom": c1, "chromStart": s, "chromEnd": s + 20})
        rows.append({"chrom": c2, "chromStart": s, "chromEnd": s + 20})
    bed = pl.DataFrame(rows)

    out = tmp_path_factory.mktemp("svar1_mc_ds") / "d1.gvl"
    gvl.write(out, bed, variants=SparseVar(svar_path), samples=None, overwrite=True)

    return Svar1MultiContigFixture(
        svar_path=svar_path,
        reference_path=ref,
        contigs=["chr1", "chr2"],
        bed=bed,
        dataset_path=out,
    )


@dataclass(slots=True)
class Svar2MultiContigFixture:
    """SVAR2 analog of `Svar1MultiContigFixture` (same bed/VCF/reference) for the
    `_Svar2Backend` streaming parity test."""

    svar2_path: Path
    reference_path: Path
    contigs: list[str]
    bed: pl.DataFrame
    dataset_path: Path


@pytest.fixture(scope="module")
def svar2_multicontig_fixture(tmp_path_factory) -> Svar2MultiContigFixture:
    from genoray import SparseVar2

    d = tmp_path_factory.mktemp("svar2_mc_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_SVAR1_STREAM_REF}\n>chr2\n{_SVAR1_MC_REF2}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_SVAR1_MC_VCF)  # same multi-contig VCF the SVAR1 fixture uses
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)

    svar2_path = tmp_path_factory.mktemp("svar2_mc_store") / "store.svar2"
    # `SparseVar2.from_vcf` takes `source` as a plain path (no `VCF(...)` wrapper,
    # unlike SVAR1's `SparseVar.from_vcf`) and has no `samples=` subsetting kwarg --
    # it always converts every sample in the VCF header. Requires either
    # `reference=` (validates/left-aligns indels) or `no_reference=True`.
    SparseVar2.from_vcf(svar2_path, bcf, reference=str(ref), overwrite=True)

    starts = [0, 4, 8, 12, 16, 20]
    rows = []
    for i, s in enumerate(starts):
        c1, c2 = ("chr2", "chr1") if i % 2 == 0 else ("chr1", "chr2")
        rows.append({"chrom": c1, "chromStart": s, "chromEnd": s + 20})
        rows.append({"chrom": c2, "chromStart": s, "chromEnd": s + 20})
    bed = pl.DataFrame(rows)

    out = tmp_path_factory.mktemp("svar2_mc_ds") / "d2.gvl"
    gvl.write(out, bed, variants=SparseVar2(svar2_path), samples=None, overwrite=True)

    return Svar2MultiContigFixture(
        svar2_path=svar2_path,
        reference_path=ref,
        contigs=["chr1", "chr2"],
        bed=bed,
        dataset_path=out,
    )


@dataclass(slots=True)
class Svar1MixedNamingFixture:
    """Regression fixture for the `ref_c_idx` contig-naming-style bug: the `.svar`
    store/VCF uses UCSC-style contig names (``chr1``) while one of the two
    references provided uses Ensembl style (``1``, no prefix). `Reference.from_path`
    documents mixed UCSC/Ensembl naming as supported (it normalizes contig names to
    match the FASTA), so a correct `StreamingDataset` must handle this pairing.

    `reference_chr_path` names its single contig ``chr1`` (matches the store) and
    is used to build/open the comparison `gvl.Dataset`; `reference_ensembl_path`
    names it ``1`` and is the one actually fed to `StreamingDataset` under test --
    same underlying sequence, different naming style, so streamed output must
    still be byte-identical to the written-and-opened comparison dataset."""

    svar_path: Path
    reference_ensembl_path: Path
    reference_chr_path: Path
    contigs: list[str]
    bed: pl.DataFrame
    dataset_path: Path


@pytest.fixture(scope="module")
def svar1_mixed_naming_fixture(tmp_path_factory) -> Svar1MixedNamingFixture:
    from genoray import SparseVar, VCF

    d = tmp_path_factory.mktemp("svar1_mixed_naming_src")
    ref_chr = d / "ref_chr.fa"
    ref_chr.write_text(f">chr1\n{_SVAR1_STREAM_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref_chr)], check=True)

    ref_ensembl = d / "ref_ensembl.fa"
    ref_ensembl.write_text(f">1\n{_SVAR1_STREAM_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref_ensembl)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_SVAR1_STREAM_VCF)  # contig "chr1", UCSC-style, like the store
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)

    svar_path = tmp_path_factory.mktemp("svar1_mixed_naming_store") / "store.svar"
    SparseVar.from_vcf(
        svar_path, VCF(bcf), max_mem="1g", samples=["S0", "S1"], overwrite=True
    )

    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})

    out = tmp_path_factory.mktemp("svar1_mixed_naming_ds") / "d1.gvl"
    gvl.write(out, bed, variants=SparseVar(svar_path), samples=None, overwrite=True)

    return Svar1MixedNamingFixture(
        svar_path=svar_path,
        reference_ensembl_path=ref_ensembl,
        reference_chr_path=ref_chr,
        contigs=["chr1"],
        bed=bed,
        dataset_path=out,
    )


# Samples in NATIVE VCF column order deliberately not already lexicographically
# sorted ("S10" < "S2" lexicographically, but S10 is declared before S2 here) --
# see `sample_idx` semantics fixture below. Single diagnostic SNP at chr1:3 (A>G,
# 0-based pos 2): S1 and S10 are homozygous REF ("A"), S2 is homozygous ALT ("G"),
# so the three samples are distinguishable by the base at that position without
# needing 3-way-distinct genotypes.
_SVAR1_SAMPLE_ORDER_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS10\tS2\tS1
chr1\t3\t.\tA\tG\t.\t.\t.\tGT\t0|0\t1|1\t0|0
"""


@dataclass(slots=True)
class Svar1SampleOrderFixture:
    """Regression fixture for `StreamingDataset.samples`: native VCF column order
    (S10, S2, S1) differs from lexicographic order (S1, S10, S2), and a diagnostic
    SNP distinguishes S2 (ALT="G") from S1/S10 (REF="A") at 0-based position 2.
    `expected_base_by_sorted_name` gives the expected byte at that position, keyed
    by sorted sample name, so a test can check `sds.samples[i]`'s reconstructed
    data against the *name*, not just against a re-sorted list (which would be
    tautological)."""

    svar_path: Path
    reference_path: Path
    contigs: list[str]
    bed: pl.DataFrame
    diagnostic_pos: int  # 0-based position of the diagnostic SNP
    expected_base_by_sorted_name: dict[str, bytes]


@pytest.fixture(scope="module")
def svar1_sample_order_fixture(tmp_path_factory) -> Svar1SampleOrderFixture:
    from genoray import SparseVar, VCF

    d = tmp_path_factory.mktemp("svar1_sample_order_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_SVAR1_STREAM_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_SVAR1_SAMPLE_ORDER_VCF)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)

    svar_path = tmp_path_factory.mktemp("svar1_sample_order_store") / "store.svar"
    # `samples=` here is the store's NATIVE column order -- deliberately the same
    # (non-lexicographic) order as the VCF header, not pre-sorted.
    SparseVar.from_vcf(
        svar_path, VCF(bcf), max_mem="1g", samples=["S10", "S2", "S1"], overwrite=True
    )

    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})

    return Svar1SampleOrderFixture(
        svar_path=svar_path,
        reference_path=ref,
        contigs=["chr1"],
        bed=bed,
        diagnostic_pos=2,
        expected_base_by_sorted_name={"S1": b"A", "S10": b"A", "S2": b"G"},
    )


# 40 bp reference (chr1). VCF POS (1-based) -> 0-based: SNP@2 (A>G), INS@6
# (C>CAT), SNP@8 (T>C), DEL@11 (GTA>G, ilen -2), SNP@16 (A>C) each carry a
# single ALT haplotype call (one ploid, in one sample), which keeps genoray's
# cost model from routing them to the per-region dense channel. INS@18
# (C>CGG) and SNP@29 (G>A) are 1|1 in every sample -- 6 carrier calls (3
# samples x both ploids) -- crossing the dense threshold, so each populates
# one of the two dense channels (indel and SNP respectively).
# Over regions [0,20), [5,15), [25,40): S2 is 0|0 at every sparse variant, an
# ENTIRELY EMPTY sample column in the vk view, so the sparse cache's "cell not
# present" branch is still exercised. The resulting vk grid (region x sample x
# ploid) has 7 of 18 cells occupied -- see test_fixture_grid_is_non_degenerate
# in test_write_svar2.py for the exact layout. Shares its reference sequence
# (``_SVAR2_REF``) with tests/conftest.py's svar2_store_2s fixture, but the two
# VCFs are no longer the same variants, so this store is not a parity oracle
# for that fixture.
_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2
chr1\t3\t.\tA\tG\t.\t.\t.\tGT\t1|0\t0|0\t0|0
chr1\t7\t.\tC\tCAT\t.\t.\t.\tGT\t0|1\t0|0\t0|0
chr1\t9\t.\tT\tC\t.\t.\t.\tGT\t0|0\t0|1\t0|0
chr1\t12\t.\tGTA\tG\t.\t.\t.\tGT\t0|0\t1|0\t0|0
chr1\t17\t.\tA\tC\t.\t.\t.\tGT\t0|1\t0|0\t0|0
chr1\t19\t.\tC\tCGG\t.\t.\t.\tGT\t1|1\t1|1\t1|1
chr1\t30\t.\tG\tA\t.\t.\t.\tGT\t1|1\t1|1\t1|1
"""


@pytest.fixture(scope="module")
def vcf_and_ref(tmp_path_factory) -> tuple[Path, Path]:
    """A bgzipped/indexed BCF + FASTA shared by the .svar2 and .svar fixtures."""
    d = tmp_path_factory.mktemp("svar2_write_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_VCF)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    return bcf, ref


@pytest.fixture(scope="module")
def svar2_store(vcf_and_ref, tmp_path_factory) -> Path:
    bcf, ref = vcf_and_ref
    from genoray import _core
    from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec

    out = tmp_path_factory.mktemp("svar2_write") / "store.svar2"
    _core.run_conversion_pipeline(
        vcf_path=str(bcf),
        reference_path=str(ref),
        output_dir=str(out),
        regions=RegionSpec(chroms=["chr1"], samples=["S0", "S1", "S2"]),
        fields=FieldSpec(),
        plan=PlanSettings(
            chunk_size=25_000,
            max_threads=1,
            long_allele_capacity=8 * 1024 * 1024,
        ),
        ploidy=2,
    )
    assert (out / "meta.json").exists(), "conversion did not finish"
    return out


@pytest.fixture(scope="module")
def svar1_store(vcf_and_ref, tmp_path_factory) -> Path:
    bcf, _ref = vcf_and_ref
    from genoray import VCF, SparseVar

    out = tmp_path_factory.mktemp("svar1_write") / "store.svar"
    SparseVar.from_vcf(out, VCF(bcf), max_mem="64m", overwrite=True)
    return out


@pytest.fixture(scope="session")
def snap_dataset(source_bed, vcf_dir, reference, tmp_path_factory):
    """Phased VCF dataset with a "5ss" BigWig track, opened with a reference.

    Mirrors the ``base_ds`` fixture in ``tests/dataset/test_with_methods.py``.
    Opened with default settings (output_length="ragged", sequence_type="haplotypes",
    jitter=0, max_jitter=2, deterministic=True, rc_neg=True).
    """
    from genoray import VCF

    tmp_dir = tmp_path_factory.mktemp("snap_ds")
    out = tmp_dir / "snap.gvl"

    vcf_samples = ["s0", "s1", "s2"]
    # Header lengths are generous upper bounds for the regions in source.bed.
    contig_sizes = [("chr1", 2_000_000), ("chr2", 2_000_000)]
    bw_paths: dict[str, str] = {}
    for i, sample in enumerate(vcf_samples):
        bw_path = tmp_dir / f"{sample}.bw"
        with pyBigWig.open(str(bw_path), "w") as bw:
            bw.addHeader(contig_sizes, maxZooms=0)
            # One short interval per contig region in source.bed; values differ
            # per sample. Mirrors base_ds in tests/dataset/test_with_methods.py.
            value = float(i + 1)
            bw.addEntries(
                ["chr1", "chr1", "chr2", "chr2"],
                [499_990, 1_010_686, 17_320, 1_234_560],
                ends=[500_030, 1_010_706, 17_340, 1_234_580],
                values=[value, value, value, value],
            )
        bw_paths[sample] = str(bw_path)

    bigwigs = gvl.BigWigs("5ss", bw_paths)
    vcf = VCF(vcf_dir / "filtered_source.vcf.gz")
    gvl.write(
        path=out,
        bed=source_bed,
        variants=vcf,
        tracks=bigwigs,
        max_jitter=2,
    )
    return gvl.Dataset.open(out, reference=reference)


@dataclass(slots=True)
class StreamingVcfFixture:
    """VCF-source counterpart to `svar1_dataset_fixture` for the record-stream
    engine (`RecordStreamEngine`, issue #276 tasks 5+). Reuses the two-sample/
    two-variant VCF fixture Task 4 committed for the Rust `VcfWindowFiller`
    tests (`tests/data/streaming/two_var_two_sample.vcf.gz` +
    `src/record_stream/vcf.rs`'s `vcf_filler_decodes_window_to_local_table`),
    so the Rust and Python suites exercise the SAME variant data: chr1
    SNP@POS=11 (0-based 10, A>G) and DEL@POS=21 (0-based 20, ACGT>A,
    ilen=-3), samples s1/s2, ploidy 2.

    `chr1_ref_bytes` mirrors the 100 'A' bytes the Rust fixture uses (long
    enough to cover both variants and a `[0, 100)` test region). `fasta` is a
    matching FASTA (same 100bp of 'A', samtools-indexed) for callers that
    want a real reference path (e.g. a future left-align opt-in); the Task 5
    FFI-seam test itself passes `fasta_path=None`, matching `gvl.write`'s VCF
    parity contract (no read-time left-align -- see `vcf.rs`'s module doc).
    `regions` is a single-contig, single-region bed in the same
    `{"chrom", "chromStart", "chromEnd"}` shape `gvl.write`/`StreamingDataset`
    use, so Task 6 can reuse it directly.
    """

    vcf: Path
    fasta: Path
    chr1_ref_bytes: bytes
    sample_names: list[str]
    n_samples: int
    ploidy: int
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def streaming_vcf_fixture(tmp_path_factory) -> StreamingVcfFixture:
    vcf = (
        Path(__file__).parent.parent
        / "data"
        / "streaming"
        / "two_var_two_sample.vcf.gz"
    )
    chr1_ref_bytes = b"A" * 100

    d = tmp_path_factory.mktemp("streaming_vcf_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{chr1_ref_bytes.decode()}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(chr1_ref_bytes)]}
    )

    return StreamingVcfFixture(
        vcf=vcf,
        fasta=fasta,
        chr1_ref_bytes=chr1_ref_bytes,
        sample_names=["s1", "s2"],
        n_samples=2,
        ploidy=2,
        regions=regions,
    )


@dataclass(slots=True)
class StreamingPgenFixture:
    """PGEN-source counterpart to `streaming_vcf_fixture`, for the record-stream
    engine's `_PgenBackend` (issue #276 task 11). Reuses the committed
    `tests/data/streaming/two_var_two_sample.{pgen,pvar,psam}` fixture (Task
    10's `PgenWindowFiller` tests, `src/record_stream/pgen.rs`), generated
    from `two_var_two_sample.vcf.gz` via `plink2 --make-pgen` -- SAME
    variants/samples/reference as `streaming_vcf_fixture` (chr1 SNP@POS=11
    0-based 10, DEL@POS=21 0-based 20, samples s1/s2, ploidy 2), so the two
    fixtures are drop-in interchangeable for cross-backend tests.
    """

    pgen: Path
    fasta: Path
    chr1_ref_bytes: bytes
    sample_names: list[str]
    n_samples: int
    ploidy: int
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def streaming_pgen_fixture(tmp_path_factory) -> StreamingPgenFixture:
    pgen = (
        Path(__file__).parent.parent / "data" / "streaming" / "two_var_two_sample.pgen"
    )
    chr1_ref_bytes = b"A" * 100

    d = tmp_path_factory.mktemp("streaming_pgen_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{chr1_ref_bytes.decode()}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(chr1_ref_bytes)]}
    )

    return StreamingPgenFixture(
        pgen=pgen,
        fasta=fasta,
        chr1_ref_bytes=chr1_ref_bytes,
        sample_names=["s1", "s2"],
        n_samples=2,
        ploidy=2,
        regions=regions,
    )


# 250bp reference for the Task 7 parity-gate fixture (issue #276). Built once via
# vcfixture's `ReferenceBuilder(seed=7)` + explicit overrides at each variant locus
# (anchor bases pinned to match the VCF's REF alleles, flank-guard bases pinned to
# something other than the indel's trailing base to prevent `bcftools norm`
# left-alignment from silently shifting a variant off its intended position) --
# see `.superpowers/sdd/task-7-report.md` for the exact generation script. Stored as
# a literal here (like `_SVAR1_STREAM_REF` above) so the fixture doesn't need a
# checked-in FASTA binary; only the harder-to-regenerate VCF is committed.
_VCF_PARITY_REF = (
    "TGGTGTTAACCTTACTATACTCCCGCTCCAGGGTTTGGCTCATATGAACAAGTCTTTGCG"
    "CCCATAAAGCTAGCCAGTGAGCTTAGTTGGAGCAAGGGGTGCGGAAGCGGTACTCCGTCG"
    "CGCGGGTAGCCAACTACTTAAGACCTAGGATTCTGTTGCAGATTAGAACTTGGGACTCAA"
    "GATTGCTGCCCTAAGCTATACTAGGCAGCTGCAGCGTCTGGTTTTACTCAGTGTGATCTT"
    "TATGCTTGAG"
)
assert len(_VCF_PARITY_REF) == 250


@dataclass(slots=True)
class VcfSnpInsDelMultiFixture:
    """Task 7 (issue #276) parity-gate fixture: a richer VCF than
    `streaming_vcf_fixture` covering a SNP, an insertion (ILEN > 0), a deletion
    (ILEN < 0), and a multiallelic site (2 ALTs, pre-split biallelic by
    `bcftools norm -m -` since `gvl.write` rejects multi-allelic records) across
    3 samples -- exercises ILEN's sign both ways plus the biallelic-split path
    on the SAME position (both split atoms anchor at 0-based pos 149).

    Committed under `tests/data/streaming/vcf_snp_ins_del_multi.vcf.gz` (+ `.tbi`)
    already left-aligned/atomized/split via `bcftools norm -f <ref> -a
    --atom-overlaps . -f <ref> -m -` against `_VCF_PARITY_REF`, so both the
    written-dataset oracle (`gvl.write`, Python cyvcf2 decode) and the streamed
    table (`RecordStreamEngine.debug_decode_window`, Rust `ChunkAssembler`
    decode) read the identical already-normalized records -- the differential
    test is checking that two INDEPENDENT decoders agree on an already-atomic
    input, not asking either one to normalize anything.

    Variants (0-based pos, REF>ALT, ilen):
      pos=29   A>G     ilen=0   (SNP)
      pos=69   C>CAT   ilen=+2  (insertion)
      pos=109  GTAC>G  ilen=-3  (deletion)
      pos=149  A>G     ilen=0   (multiallelic split, atom 1)
      pos=149  A>T     ilen=0   (multiallelic split, atom 2)

    Same-POS tie-break (issue #300, corrected): the streamed decoder (Rust
    `ChunkAssembler`, `chunk_assembler.rs` at the pinned genoray rev) orders
    same-POS atoms via a `BinaryHeap<Reverse<PendingAtom>>` whose `Ord`
    compares `self.pos.then(self.seq)`; `seq = record_seq<<32 | atom_ix` is a
    monotonic counter assigned in VCF FILE-ROW order (`atom_ix` walks a
    record's ALTs in file/ALT-column order too) -- the `alt: Vec<u8>` field is
    never read by `Ord`/`PartialEq`, so there is NO lexicographic ALT
    comparison anywhere in the tie-break. The written oracle (`gvl.write` /
    `_write_from_vcf`) likewise orders by genoray's `.gvi` FILE-ROW index, no
    ALT sort. Both sides tie-break same-POS atoms by FILE ORDER, and since
    `gvl.write` only accepts pre-split biallelic input (one atom per record),
    `(pos, record-order)` agreement between the two decoders holds BY
    CONSTRUCTION, not by coincidence. For the pos=149 pair above, `A>G` (file
    row 1) precedes `A>T` (file row 2) on both sides; this happens to also be
    lexicographic order here, but that is not what makes them agree -- see
    `vcf_same_pos_nonlex`/`vcf_same_pos_triallelic` below for fixtures where
    file order and lexicographic order genuinely diverge and the invariant
    still holds (`test_same_pos_var_idxs_file_order` in
    `test_streaming_vcf_parity.py`).
    """

    vcf: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def vcf_snp_ins_del_multi(tmp_path_factory) -> VcfSnpInsDelMultiFixture:
    vcf = (
        Path(__file__).parent.parent
        / "data"
        / "streaming"
        / "vcf_snp_ins_del_multi.vcf.gz"
    )

    d = tmp_path_factory.mktemp("vcf_snp_ins_del_multi_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_PARITY_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(_VCF_PARITY_REF)]}
    )

    return VcfSnpInsDelMultiFixture(
        vcf=vcf,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


@pytest.fixture(scope="module")
def vcf_snp_ins_del_multi_regions(
    vcf_snp_ins_del_multi: VcfSnpInsDelMultiFixture,
) -> pl.DataFrame:
    """Task 8 (issue #276): a 3-region bed splitting `vcf_snp_ins_del_multi`'s
    single 250bp contig into disjoint sub-windows, over the SAME committed VCF
    + FASTA (no fixture regeneration needed -- `regions` is the only axis that
    changes). This exercises `RecordBackend::generate`'s per-(region, sample)
    CSR expansion (`src/record_stream/engine.rs`, the Critical bug fixed in
    Task 3b) across >=2 regions in one window, which the single-region
    `vcf_snp_ins_del_multi.regions` (reused unmodified by Task 7's table gate)
    does not.

    Region boundaries land clear of every variant's extent so no variant spans
    a region edge:
      region 0 [0, 90)    contains pos=29 (SNP) and pos=69 (INS, extent [69,70))
      region 1 [90, 170)  contains pos=109 (DEL, extent [109,113)) and both
                           pos=149 multiallelic-split atoms
      region 2 [170, 250) no variants -- pure-reference region
    """
    contig = vcf_snp_ins_del_multi.contig
    return pl.DataFrame(
        {
            "chrom": [contig, contig, contig],
            "chromStart": [0, 90, 170],
            "chromEnd": [90, 170, 250],
        }
    )


# Task 8 (issue #276) multi-contig fixture: hand-authored (already-atomic,
# already-left-of-any-ambiguity) SNP/INS/DEL records across TWO contigs, built
# inline (bgzip+tabix at fixture time) rather than committed as a binary --
# unlike `vcf_snp_ins_del_multi` (which needed `vcfixture` + `bcftools norm`
# to produce a genuinely-multiallelic-then-split site), these records need no
# normalization pass: neither `gvl.write`'s VCF read path nor the streaming
# `VcfWindowFiller` left-aligns or REF-checks when `fasta_path=None` (see
# `src/record_stream/vcf.rs`'s module doc), so a hand-written already-biallelic
# VCF is read literally by both decoders -- same convention `_SVAR1_MC_VCF`
# already uses for its inline (non-committed) multi-contig fixture.
_VCF_MC_REF1 = (
    "GACGGGATCTGCGGTACGCATAACTTTGCGTGAATCGATGATCTGCTGATATTCTATTATCCATTGAATG"
    "CTTGGCCCCCCTGCAGTCATAATCGTCATAGTCAGTATGCTCCACTCATC"
)
assert len(_VCF_MC_REF1) == 120
_VCF_MC_REF2 = (
    "CAGTCCACGGCTGTCATGAGCTCAAACTTATGGCCAAATGAAACTCGTGCGTTAGAACAACTCTCCTATA"
    "CACCTACTTGCACGAGCGGCCATCGACGGT"
)
assert len(_VCF_MC_REF2) == 100
# chr1: SNP@0-based-20 (T>C), INS@0-based-50 (A>AGG, ilen+2), DEL@0-based-85
# (GTCA>G, ilen-3). chr2: SNP@0-based-15 (A>G), SNP@0-based-70 (C>T). REF
# alleles match `_VCF_MC_REF1`/`_VCF_MC_REF2` at each 0-based position exactly.
_VCF_MC_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=120>
##contig=<ID=chr2,length=100>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2
chr1\t21\t.\tT\tC\t.\t.\t.\tGT\t1|0\t0|1\t0|0
chr1\t51\t.\tA\tAGG\t.\t.\t.\tGT\t0|1\t1|1\t1|0
chr1\t86\t.\tGTCA\tG\t.\t.\t.\tGT\t1|0\t0|1\t1|1
chr2\t16\t.\tA\tG\t.\t.\t.\tGT\t0|1\t1|0\t1|1
chr2\t71\t.\tC\tT\t.\t.\t.\tGT\t1|1\t0|1\t0|0
"""


@dataclass(slots=True)
class VcfMultiContigFixture:
    """Task 8 (issue #276) end-to-end parity fixture spanning two contigs, so
    the streamed haplotype comparison exercises the engine's per-contig window
    boundary (`_plan`'s contig-run splitting, `_streaming.py`) in addition to
    the per-region CSR expansion `vcf_snp_ins_del_multi_regions` covers."""

    vcf: Path
    fasta: Path
    contigs: list[str]
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def vcf_multi_contig(tmp_path_factory) -> VcfMultiContigFixture:
    d = tmp_path_factory.mktemp("vcf_mc_src")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_MC_REF1}\n>chr2\n{_VCF_MC_REF2}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    vcf_txt = d / "in.vcf"
    vcf_txt.write_text(_VCF_MC_VCF)
    vcf_gz = d / "in.vcf.gz"
    with vcf_gz.open("wb") as fh:
        subprocess.run(["bgzip", "-c", str(vcf_txt)], stdout=fh, check=True)
    subprocess.run(["tabix", "-p", "vcf", str(vcf_gz)], check=True)

    # 2 regions per contig (chr1: variants split SNP+INS in region 0, DEL in
    # region 1; chr2: one SNP per region) -- contiguous per-contig row blocks,
    # matching `_plan`'s `np.diff(contig_idxs)` run-detection requirement.
    regions = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr2", "chr2"],
            "chromStart": [0, 60, 0, 50],
            "chromEnd": [60, 120, 50, 100],
        }
    )

    return VcfMultiContigFixture(
        vcf=vcf_gz,
        fasta=fasta,
        contigs=["chr1", "chr2"],
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


@dataclass(slots=True)
class PgenSnpInsDelMultiFixture:
    """PGEN-source counterpart to `vcf_snp_ins_del_multi`, for Task 12's PGEN
    parity gates (issue #276). Points at the committed
    `tests/data/streaming/vcf_snp_ins_del_multi.{pgen,pvar,psam}` fileset,
    generated via:

        plink2 --vcf tests/data/streaming/vcf_snp_ins_del_multi.vcf.gz \\
               --make-pgen --allow-extra-chr --output-chr chrM \\
               --out tests/data/streaming/vcf_snp_ins_del_multi

    (same `--output-chr chrM` convention Task 10 used for
    `two_var_two_sample.pgen`, needed to keep the `chr1` name rather than
    plink2's default un-prefixed human-contig coding). The `.pvar` carries
    the SAME 5 records (POS 30/70/110/150/150, same REF/ALT) as
    `vcf_snp_ins_del_multi`'s VCF -- see that fixture's docstring for the
    full variant table and the file-order same-POS tie-break invariant
    (issue #300), which applies identically here since both decoders read
    the same already-split input in the same file-row order plink2 preserves
    in the `.pvar`. SAME `_VCF_PARITY_REF` reference/contig/samples/regions as
    `vcf_snp_ins_del_multi`, so `vcf_snp_ins_del_multi_regions` is reusable
    unmodified for PGEN multi-region coverage.
    """

    pgen: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def pgen_snp_ins_del_multi(tmp_path_factory) -> PgenSnpInsDelMultiFixture:
    pgen = (
        Path(__file__).parent.parent
        / "data"
        / "streaming"
        / "vcf_snp_ins_del_multi.pgen"
    )

    d = tmp_path_factory.mktemp("pgen_snp_ins_del_multi_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_PARITY_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(_VCF_PARITY_REF)]}
    )

    return PgenSnpInsDelMultiFixture(
        pgen=pgen,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


# Interior-exclusion fixture (#305 Part B, `test_streaming_annotated_parity.py`):
# a spanning DEL that CONSUMES an interior SNP's reference position (the
# interior SNP's site lies inside the DEL's deleted span, so no byte is ever
# emitted there regardless of the interior SNP's own genotype), plus a
# TRAILING SNP beyond the DEL's extent. This produces a HOLE in the middle of
# the global variant-id set (unlike the `pgen_snp_ins_del_multi` narrowed-
# window test's leading-only gap): verified empirically (see task report) --
# even with the interior SNP genotype carried (ALT) on the SAME haplotype as
# the DEL, both the written oracle and the streamed PGEN backend emit
# `var_idxs` `[0, -1, -1, 2, -1]` for that haplotype (kept global ids {0, 2},
# non-contiguous) -- confirming this is genuine interior exclusion, not a
# trivial "genotype absent" artifact.
#
# Reference: "ACGT" repeated 15x = 60bp, so ref[i] cycles A,C,G,T by i % 4.
# chr1: DEL POS=21 (0-based 20), REF=ref[20:26]="ACGTAC", ALT="A" (extent
# 0-based [20, 26)); interior SNP POS=23 (0-based 22, REF='G', ALT='T',
# extent [22, 23) -- inside the DEL's deleted span); trailing SNP POS=29
# (0-based 28, REF='A', ALT='G', extent [28, 29) -- beyond the DEL's extent).
# Query region [20, 30) (starts at the DEL's own position, so the DEL's
# surviving ALT base is itself in-window): kept global ids {0, 2}.
_INTERIOR_EXCLUSION_REF = "ACGT" * 15
assert len(_INTERIOR_EXCLUSION_REF) == 60
_INTERIOR_EXCLUSION_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=60>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0
chr1\t21\t.\tACGTAC\tA\t.\t.\t.\tGT\t1|0
chr1\t23\t.\tG\tT\t.\t.\t.\tGT\t1|0
chr1\t29\t.\tA\tG\t.\t.\t.\tGT\t1|0
"""


@dataclass(slots=True)
class PgenInteriorExclusionFixture:
    """PGEN-source counterpart of the hand-authored `_INTERIOR_EXCLUSION_VCF`
    (see the module-level comment above it for the variant table and why the
    narrowed `regions` window produces a non-contiguous kept-variant set).
    Converts the inline VCF via `plink2 --make-pgen` at fixture time, same
    convention as `pgen_multi_contig` converting `vcf_multi_contig`.
    """

    pgen: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def pgen_interior_exclusion(tmp_path_factory) -> PgenInteriorExclusionFixture:
    d = tmp_path_factory.mktemp("pgen_interior_exclusion_src")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_INTERIOR_EXCLUSION_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    vcf_txt = d / "in.vcf"
    vcf_txt.write_text(_INTERIOR_EXCLUSION_VCF)
    vcf_gz = d / "in.vcf.gz"
    with vcf_gz.open("wb") as fh:
        subprocess.run(["bgzip", "-c", str(vcf_txt)], stdout=fh, check=True)
    subprocess.run(["tabix", "-p", "vcf", str(vcf_gz)], check=True)

    out_prefix = d / "ie"
    subprocess.run(
        [
            "plink2",
            "--vcf",
            str(vcf_gz),
            "--make-pgen",
            "--allow-extra-chr",
            "--output-chr",
            "chrM",
            "--out",
            str(out_prefix),
        ],
        check=True,
        capture_output=True,
    )

    # Narrowed query window [20, 30) -- see the module-level comment above
    # `_INTERIOR_EXCLUSION_VCF` for the overlap arithmetic.
    regions = pl.DataFrame({"chrom": ["chr1"], "chromStart": [20], "chromEnd": [30]})

    return PgenInteriorExclusionFixture(
        pgen=out_prefix.with_suffix(".pgen"),
        fasta=fasta,
        contig="chr1",
        n_samples=1,
        ploidy=2,
        sample_names=["s0"],
        regions=regions,
    )


@dataclass(slots=True)
class VcfSamePosNonlexFixture:
    """Task 5 (issue #300): a GENUINE (not coincidental) file-order same-POS
    fixture. Two pre-split biallelic rows at 0-based pos=199 (1-based POS
    200, REF `A` in `_VCF_PARITY_REF`) in file order `A>T` then `A>G` --
    NON-lexicographic, since `"A>G" < "A>T"` lexicographically but the file
    puts `A>T` first. If either decoder tie-broke lexicographically instead
    of by file order, this fixture would expose it (unlike
    `vcf_snp_ins_del_multi`'s pos=149 pair, where file order and
    lexicographic order happen to coincide).

    Committed under `tests/data/streaming/vcf_same_pos_nonlex.vcf.gz` (+
    `.tbi`), already biallelic (hand-authored one ALT per row, no
    `bcftools norm -m -` needed) and left-aligned against `_VCF_PARITY_REF`
    (verified via `bcftools norm -f <ref> -c e`, 0 realigned/split).

    Variants (0-based pos, REF>ALT, file order):
      pos=199  A>T  (row 1)
      pos=199  A>G  (row 2)

    Genotypes (phased, hap0|hap1) -- s2 carries BOTH same-POS ALTs on its two
    haplotypes, so its `var_idxs` genuinely distinguish which record (file
    row 1 vs 2) each haplotype's atom resolves to:
      s0: 1|0 / 0|0  (hap0=T from row 1, hap1=REF)
      s1: 0|0 / 0|1  (hap0=REF, hap1=G from row 2)
      s2: 1|0 / 0|1  (hap0=T from row 1, hap1=G from row 2)

    PGEN twin: `tests/data/streaming/vcf_same_pos_nonlex.{pgen,pvar,psam}`,
    generated via `plink2 --vcf vcf_same_pos_nonlex.vcf.gz --make-pgen
    --allow-extra-chr --output-chr chrM --out vcf_same_pos_nonlex` (same
    convention as `vcf_snp_ins_del_multi`'s PGEN twin); the `.pvar` preserves
    the VCF's file-row order exactly (verified: `A>T` then `A>G`).
    """

    vcf: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def vcf_same_pos_nonlex(tmp_path_factory) -> VcfSamePosNonlexFixture:
    vcf = (
        Path(__file__).parent.parent
        / "data"
        / "streaming"
        / "vcf_same_pos_nonlex.vcf.gz"
    )

    d = tmp_path_factory.mktemp("vcf_same_pos_nonlex_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_PARITY_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(_VCF_PARITY_REF)]}
    )

    return VcfSamePosNonlexFixture(
        vcf=vcf,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


@dataclass(slots=True)
class PgenSamePosNonlexFixture:
    """PGEN-source counterpart to `vcf_same_pos_nonlex` (issue #300). Points
    at the committed `tests/data/streaming/vcf_same_pos_nonlex.{pgen,pvar,
    psam}` fileset -- see that fixture's docstring for the full variant
    table, genotypes, and the file-order (non-lexicographic) same-POS
    invariant this pair is designed to test genuinely.
    """

    pgen: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def pgen_same_pos_nonlex(tmp_path_factory) -> PgenSamePosNonlexFixture:
    pgen = (
        Path(__file__).parent.parent / "data" / "streaming" / "vcf_same_pos_nonlex.pgen"
    )

    d = tmp_path_factory.mktemp("pgen_same_pos_nonlex_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_PARITY_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(_VCF_PARITY_REF)]}
    )

    return PgenSamePosNonlexFixture(
        pgen=pgen,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


@dataclass(slots=True)
class VcfSamePosTriallelicFixture:
    """Task 5 (issue #300): a GENUINE (not coincidental) file-order same-POS
    fixture with THREE pre-split biallelic rows at one position (rather than
    two), so the invariant is tested against a triallelic split, not just a
    pairwise tie. 0-based pos=179 (1-based POS 180, REF `A` in
    `_VCF_PARITY_REF`), file order `A>T`, `A>C`, `A>G` -- lexicographic order
    would be `A>C`, `A>G`, `A>T`, so file order and lexicographic order
    diverge on all three positions, not just a swap.

    Committed under `tests/data/streaming/vcf_same_pos_triallelic.vcf.gz` (+
    `.tbi`), already biallelic (hand-authored one ALT per row) and
    left-aligned against `_VCF_PARITY_REF` (verified via `bcftools norm -f
    <ref> -c e`, 0 realigned/split).

    Variants (0-based pos, REF>ALT, file order):
      pos=179  A>T  (row 1)
      pos=179  A>C  (row 2)
      pos=179  A>G  (row 3)

    Genotypes (phased, hap0|hap1) -- s0 and s2 each carry two DIFFERENT
    same-POS ALTs on their two haplotypes (mirrored: s0 is T/G, s2 is G/T),
    so `var_idxs` must resolve each haplotype to the correct file-order
    record rather than any lexicographic-order id:
      s0: 1|0 / 0|1  (hap0=T from row 1, hap1=G from row 3)
      s1: 0|0 / 1|0  (hap0=REF, hap1=C from row 2)
      s2: 0|1 / 1|0  (hap0=G from row 3, hap1=T from row 1)

    PGEN twin: `tests/data/streaming/vcf_same_pos_triallelic.{pgen,pvar,
    psam}`, generated via `plink2 --vcf vcf_same_pos_triallelic.vcf.gz
    --make-pgen --allow-extra-chr --output-chr chrM --out
    vcf_same_pos_triallelic`; the `.pvar` preserves the VCF's file-row order
    exactly (verified: `A>T`, `A>C`, `A>G`).
    """

    vcf: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def vcf_same_pos_triallelic(tmp_path_factory) -> VcfSamePosTriallelicFixture:
    vcf = (
        Path(__file__).parent.parent
        / "data"
        / "streaming"
        / "vcf_same_pos_triallelic.vcf.gz"
    )

    d = tmp_path_factory.mktemp("vcf_same_pos_triallelic_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_PARITY_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(_VCF_PARITY_REF)]}
    )

    return VcfSamePosTriallelicFixture(
        vcf=vcf,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


@dataclass(slots=True)
class PgenSamePosTriallelicFixture:
    """PGEN-source counterpart to `vcf_same_pos_triallelic` (issue #300).
    Points at the committed `tests/data/streaming/vcf_same_pos_triallelic.
    {pgen,pvar,psam}` fileset -- see that fixture's docstring for the full
    variant table, genotypes, and the file-order same-POS invariant this
    triple is designed to test genuinely.
    """

    pgen: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def pgen_same_pos_triallelic(tmp_path_factory) -> PgenSamePosTriallelicFixture:
    pgen = (
        Path(__file__).parent.parent
        / "data"
        / "streaming"
        / "vcf_same_pos_triallelic.pgen"
    )

    d = tmp_path_factory.mktemp("pgen_same_pos_triallelic_fasta")
    fasta = d / "ref.fa"
    fasta.write_text(f">chr1\n{_VCF_PARITY_REF}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(_VCF_PARITY_REF)]}
    )

    return PgenSamePosTriallelicFixture(
        pgen=pgen,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        ploidy=2,
        sample_names=["s0", "s1", "s2"],
        regions=regions,
    )


@dataclass(slots=True)
class PgenUnsortedSamplesFixture:
    """Regression fixture (issue #276 final-review blocker) for the PGEN
    sample-ordering bug: a `.psam` whose physical sample order is NOT
    lexicographically sorted. Points at the committed
    `tests/data/streaming/unsorted_samples.{pgen,pvar,psam}` fileset,
    generated via:

        plink2 --vcf tests/data/streaming/unsorted_samples.vcf.gz \\
               --make-pgen --allow-extra-chr --output-chr chrM \\
               --out tests/data/streaming/unsorted_samples

    The `.psam` physical order is `S10, S2, S1`; the public `sample_idx`
    (lexicographically-sorted) order `gvl.write`/`gvl.Dataset` use is
    `S1, S10, S2` (note `"S10" < "S2"` in string order). Each sample carries
    exactly one distinct SNP (contig `chr1`, 60bp all-`A` ref):
    S10→pos10 A>C, S2→pos30 A>G, S1→pos50 A>T. So streaming PGEN reading the
    WRONG (physical) column for a public index changes the reconstructed
    haplotypes -- the pre-fix bug this fixture proves fixed, and which every
    prior PGEN fixture (pre-sorted `s0/s1/s2` names) could not catch.
    """

    pgen: Path
    fasta: Path
    contig: str
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def pgen_unsorted_samples(tmp_path_factory) -> PgenUnsortedSamplesFixture:
    pgen = Path(__file__).parent.parent / "data" / "streaming" / "unsorted_samples.pgen"

    d = tmp_path_factory.mktemp("pgen_unsorted_samples_fasta")
    fasta = d / "ref.fa"
    ref = "A" * 60
    fasta.write_text(f">chr1\n{ref}\n")
    subprocess.run(["samtools", "faidx", str(fasta)], check=True)

    regions = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [len(ref)]}
    )

    return PgenUnsortedSamplesFixture(
        pgen=pgen,
        fasta=fasta,
        contig="chr1",
        n_samples=3,
        # Public lexicographically-sorted order -- what gvl.Dataset[r, s] and
        # the streamed backend both index by ("S10" < "S2" in string order).
        # The .psam physical order is S10, S2, S1.
        sample_names=["S1", "S10", "S2"],
        ploidy=2,
        regions=regions,
    )


@dataclass(slots=True)
class PgenMultiContigFixture:
    """PGEN-source counterpart to `vcf_multi_contig`, for Task 12's
    multi-contig end-to-end PGEN parity coverage (issue #276). Converts that
    fixture's VCF via `plink2 --make-pgen` into a fresh `tmp_path_factory`
    dir at fixture time (no binary needs committing -- `vcf_multi_contig`'s
    VCF is itself built inline, so re-deriving the PGEN alongside it keeps
    the two fixtures' variant data trivially in sync). Same 2-contig SNP/
    INS/DEL records, samples, and regions as `vcf_multi_contig`.
    """

    pgen: Path
    fasta: Path
    contigs: list[str]
    n_samples: int
    ploidy: int
    sample_names: list[str]
    regions: pl.DataFrame


@pytest.fixture(scope="module")
def pgen_multi_contig(
    vcf_multi_contig: VcfMultiContigFixture, tmp_path_factory
) -> PgenMultiContigFixture:
    d = tmp_path_factory.mktemp("pgen_mc")
    out_prefix = d / "mc"
    subprocess.run(
        [
            "plink2",
            "--vcf",
            str(vcf_multi_contig.vcf),
            "--make-pgen",
            "--allow-extra-chr",
            "--output-chr",
            "chrM",
            "--out",
            str(out_prefix),
        ],
        check=True,
        capture_output=True,
    )

    return PgenMultiContigFixture(
        pgen=out_prefix.with_suffix(".pgen"),
        fasta=vcf_multi_contig.fasta,
        contigs=vcf_multi_contig.contigs,
        n_samples=vcf_multi_contig.n_samples,
        ploidy=vcf_multi_contig.ploidy,
        sample_names=vcf_multi_contig.sample_names,
        regions=vcf_multi_contig.regions,
    )


@pytest.fixture
def streaming_case(request, tmp_path_factory):
    """Shared factory fixture mapping a backend name to
    ``(regions, reference, variants, written)`` for the streaming Wave A
    output-mode tests (issue #277, Tasks 2/3/4/5). ``written`` is a plain
    ``gvl.Dataset.open(...)`` -- NO output mode applied -- so each test can
    layer its own ``.with_len``/``.with_seqs``/etc. on both `written` and a
    freshly constructed `StreamingDataset` for the same inputs.

    Backed by three real, already-committed SNP+INS+DEL/3-sample fixtures (one
    per backend): `svar1_multicontig_fixture` (pre-written dataset dir reused
    directly), `vcf_snp_ins_del_multi` and `pgen_snp_ins_del_multi` (written
    lazily here into a fresh `tmp_path_factory` dir, since those fixtures only
    carry the source VCF/PGEN, not a pre-written `gvl.Dataset`).
    """

    def _case(backend: str):
        if backend == "svar1":
            f = request.getfixturevalue("svar1_multicontig_fixture")
            written = gvl.Dataset.open(f.dataset_path, reference=f.reference_path)
            return f.bed, f.reference_path, f.svar_path, written
        elif backend == "vcf":
            f = request.getfixturevalue("vcf_snp_ins_del_multi")
            out = tmp_path_factory.mktemp("sc_vcf") / "ds"
            gvl.write(out, f.regions, variants=str(f.vcf), overwrite=True)
            written = gvl.Dataset.open(out, reference=f.fasta)
            return f.regions, str(f.fasta), str(f.vcf), written
        elif backend == "pgen":
            f = request.getfixturevalue("pgen_snp_ins_del_multi")
            out = tmp_path_factory.mktemp("sc_pgen") / "ds"
            gvl.write(out, f.regions, variants=str(f.pgen), overwrite=True)
            written = gvl.Dataset.open(out, reference=f.fasta)
            return f.regions, str(f.fasta), str(f.pgen), written
        raise ValueError(f"streaming_case: unknown backend {backend!r}")

    return _case


@pytest.fixture
def streaming_svar2_case(svar2_multicontig_fixture):
    """``(regions, reference, variants)`` over a live ``.svar2`` store (Wave B
    PR-B4, #304): used by the ``with_seqs("variant-windows")`` SVAR2-rejection
    test -- variant-windows output is Rust-wired for SVAR1/VCF/PGEN only, so
    constructing a `StreamingDataset` over a `.svar2` source and requesting it
    must raise `NotImplementedError` immediately from `with_seqs`, not at
    iterate time.
    """
    f = svar2_multicontig_fixture
    return f.bed, f.reference_path, f.svar2_path


@pytest.fixture
def empty_region_case(request, tmp_path_factory):
    """Shape-matched to ``streaming_case`` (``(regions, reference, variants,
    written)``), but the returned bed is guaranteed to contain at least one
    region with ZERO in-window variants for every sample/haplotype -- needed to
    exercise the ``with_seqs("variant-windows")`` empty-group path (Wave B
    PR-B4, #304 parity gate) at the default ``dummy_variant=None`` (no sentinel
    fill on either side).

    Reuses each backend's plain ``streaming_case`` variant source, but swaps in
    a bed that actually has an empty region:
      - svar1: `svar1_multicontig_fixture`'s OWN bed already has one --
        contig `chr1`'s window `[20, 40)` -- every `chr1` variant sits at
        0-based pos < 20 (see that fixture's VCF), so this window is
        pure-reference for all 3 samples/both haps. No new bed needed.
      - vcf/pgen: `vcf_snp_ins_del_multi_regions`'s region 2 (`[170, 250)`) is
        documented as "no variants -- pure-reference region"; that fixture's
        own docstring says it is reusable unmodified for PGEN too (same
        underlying VCF, same contig/fasta).
    """

    def _case(backend: str):
        if backend == "svar1":
            f = request.getfixturevalue("svar1_multicontig_fixture")
            written = gvl.Dataset.open(f.dataset_path, reference=f.reference_path)
            return f.bed, f.reference_path, f.svar_path, written
        elif backend == "vcf":
            f = request.getfixturevalue("vcf_snp_ins_del_multi")
            regions = request.getfixturevalue("vcf_snp_ins_del_multi_regions")
            out = tmp_path_factory.mktemp("erc_vcf") / "ds"
            gvl.write(out, regions, variants=str(f.vcf), overwrite=True)
            written = gvl.Dataset.open(out, reference=f.fasta)
            return regions, str(f.fasta), str(f.vcf), written
        elif backend == "pgen":
            f = request.getfixturevalue("pgen_snp_ins_del_multi")
            regions = request.getfixturevalue("vcf_snp_ins_del_multi_regions")
            out = tmp_path_factory.mktemp("erc_pgen") / "ds"
            gvl.write(out, regions, variants=str(f.pgen), overwrite=True)
            written = gvl.Dataset.open(out, reference=f.fasta)
            return regions, str(f.fasta), str(f.pgen), written
        raise ValueError(f"empty_region_case: unknown backend {backend!r}")

    return _case


@dataclass(slots=True)
class StreamingTracksFixture:
    """Fixture for interval-streaming parity (issue #279).

    Deliberately hostile to the two bugs the spec calls out (Section 8):

    - Track names are passed in NON-alphabetical order (``zeta`` before
      ``alpha``) so a test that assumes ``tracks=`` argument order fails
      loudly. The written path sorts (`_tracks.py:283`), so the expected
      track axis is ``[alpha, zeta]``.
    - The bed includes a region overlapping a deletion, so the indel
      re-alignment path is exercised rather than the trivial one.
    """

    #: A `pl.DataFrame` of BED3+ regions (NOT a path) -- pass it straight to
    #: `gvl.StreamingDataset(f.bed, ...)`. Never call `gvl.read_bedlike()` on
    #: it, and never treat it as a `Path`.
    bed: pl.DataFrame
    reference_path: Path
    svar_path: Path
    dataset_path: Path
    bigwigs: gvl.BigWigs
    table: gvl.Table
    #: Same track as `bigwigs` plus one extra sample the dataset does not have.
    #: Exercises the Section 8 "strict superset" row and the query-by-NAME rule.
    bigwigs_superset: gvl.BigWigs
    samples: list[str]
    #: Contig order the dataset's `regions[:, 0]` indexes into.
    contigs_list: list[str]


@pytest.fixture(scope="module")
def streaming_tracks_fixture(
    tmp_path_factory, svar1_multicontig_fixture
) -> StreamingTracksFixture:
    """SVAR1 variants + two interval tracks, written with parity-safe flags.

    Scope is ``module``, not ``session``: it depends on the module-scoped
    ``svar1_multicontig_fixture`` and pytest forbids the wider scope.
    """
    base = svar1_multicontig_fixture
    tmp_dir = tmp_path_factory.mktemp("streaming_tracks")

    # `Svar1MultiContigFixture` has fields svar_path / reference_path /
    # contigs / bed / dataset_path. `bed` is ALREADY a pl.DataFrame (do not
    # call read_bedlike on it), and there is NO `samples` field -- take the
    # sample names from the written dataset so they match its public order.
    bed = base.bed
    samples = list(gvl.Dataset.open(base.dataset_path).samples)

    # Contig sizes come from the reference .fai, NOT from the bed. Both
    # contigs are only 40 bp; padding past the reference length would make
    # the bigwig header disagree with the reference.
    fai = pl.read_csv(
        str(base.reference_path) + ".fai",
        separator="\t",
        has_header=False,
        new_columns=["chrom", "length", "offset", "linebases", "linewidth"],
    )
    contig_sizes = [
        (r["chrom"], int(r["length"]))
        for r in fai.iter_rows(named=True)
        if r["chrom"] in set(bed["chrom"].to_list())
    ]

    # --- track "alpha": one bigwig per sample -------------------------------
    # bigwig entries must be SORTED and NON-OVERLAPPING. The bed's regions are
    # 20 bp sliding windows at starts 0,4,...,20, so they overlap heavily --
    # emitting intervals per region would produce an invalid file that
    # `addEntries` rejects. Instead tile each contig with disjoint 10 bp bins,
    # which still covers every region.
    BIN = 10
    bw_paths: dict[str, str] = {}
    for i, sample in enumerate(samples):
        p = tmp_dir / f"{sample}.alpha.bw"
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader(contig_sizes, maxZooms=0)
            chroms, starts, ends, values = [], [], [], []
            for contig, size in contig_sizes:
                for b, lo in enumerate(range(0, size, BIN)):
                    hi = min(lo + BIN, size)
                    chroms.append(contig)
                    starts.append(lo)
                    ends.append(hi)
                    # Distinct per (sample, contig, bin) so a wrong sample, a
                    # wrong contig, or an off-by-one bin is visible in values.
                    values.append(
                        float(10 * (i + 1) + b)
                        + (0.5 if contig != contig_sizes[0][0] else 0.0)
                    )
            bw.addEntries(chroms, starts, ends=ends, values=values)
        bw_paths[sample] = str(p)
    alpha = gvl.BigWigs("alpha", bw_paths)
    superset_paths = {"zz_extra_sample": bw_paths[samples[0]]}
    superset_paths.update(bw_paths)
    alpha_superset = gvl.BigWigs("alpha", superset_paths)

    # --- track "zeta": a long-form Table ------------------------------------
    # Same disjoint binning, different values, so the two tracks are never
    # confusable with each other. The `1000 * c_idx` term is what makes the
    # value distinct per (sample, contig, bin): without it, (sample, chr1, b)
    # and (sample, chr2, b) collide and a Table-path bug that reads the RIGHT
    # sample and bin from the WRONG contig is invisible to a value check.
    rows = []
    for i, sample in enumerate(samples):
        for c_idx, (contig, size) in enumerate(contig_sizes):
            for b, lo in enumerate(range(0, size, BIN)):
                rows.append(
                    {
                        "sample_id": sample,
                        "chrom": contig,
                        "start": lo,
                        "end": min(lo + BIN, size),
                        "value": float(1000 * c_idx + 100 * (i + 1) + b),
                    }
                )
    zeta = gvl.Table("zeta", pl.DataFrame(rows))

    out = tmp_dir / "tracks.gvl"
    gvl.write(
        path=out,
        bed=bed,
        variants=base.svar_path,
        # NON-alphabetical on purpose: the written track axis must still be
        # [alpha, zeta] because Tracks.from_path sorts (_tracks.py:283).
        tracks=[zeta, alpha],
        # Parity is gated on these in v1 -- see spec Section 3.2.
        extend_to_length=False,
        max_jitter=None,
    )

    return StreamingTracksFixture(
        bed=bed,
        reference_path=base.reference_path,
        svar_path=base.svar_path,
        dataset_path=out,
        bigwigs=alpha,
        table=zeta,
        bigwigs_superset=alpha_superset,
        samples=samples,
        contigs_list=list(base.contigs),
    )


@dataclass(slots=True)
class StreamingSvar2TracksFixture:
    """SVAR2 variants + two interval tracks (issue #375, Track A).

    Deliberately mirrors `StreamingTracksFixture` field-for-field so the SVAR1
    and SVAR2 mixed suites can be read side by side, and hostile in the same
    two ways: tracks are passed NON-alphabetically (`zeta` before `alpha`, so
    a test assuming argument order fails loudly -- the written path sorts,
    `_tracks.py:283`) and the bed includes a region overlapping a deletion so
    the indel re-alignment path is exercised.
    """

    #: A `pl.DataFrame` of BED3+ regions (NOT a path).
    bed: pl.DataFrame
    reference_path: Path
    svar2_path: Path
    dataset_path: Path
    bigwigs: gvl.BigWigs
    table: gvl.Table
    samples: list[str]
    contigs_list: list[str]


@pytest.fixture(scope="module")
def streaming_svar2_tracks_fixture(
    tmp_path_factory, svar2_multicontig_fixture
) -> StreamingSvar2TracksFixture:
    """SVAR2 variants + two interval tracks, written with parity-safe flags.

    Scope is ``module``, not ``session``: it depends on the module-scoped
    ``svar2_multicontig_fixture`` and pytest forbids the wider scope.
    """
    base = svar2_multicontig_fixture
    tmp_dir = tmp_path_factory.mktemp("streaming_svar2_tracks")

    bed = base.bed
    samples = list(gvl.Dataset.open(base.dataset_path).samples)

    fai = pl.read_csv(
        str(base.reference_path) + ".fai",
        separator="\t",
        has_header=False,
        new_columns=["chrom", "length", "offset", "linebases", "linewidth"],
    )
    contig_sizes = [
        (r["chrom"], int(r["length"]))
        for r in fai.iter_rows(named=True)
        if r["chrom"] in set(bed["chrom"].to_list())
    ]

    # Disjoint 10 bp bins: the bed's sliding windows overlap heavily, and
    # bigwig entries must be sorted and non-overlapping.
    BIN = 10
    bw_paths: dict[str, str] = {}
    for i, sample in enumerate(samples):
        p = tmp_dir / f"{sample}.alpha.bw"
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader(contig_sizes, maxZooms=0)
            chroms, starts, ends, values = [], [], [], []
            for contig, size in contig_sizes:
                for b, lo in enumerate(range(0, size, BIN)):
                    hi = min(lo + BIN, size)
                    chroms.append(contig)
                    starts.append(lo)
                    ends.append(hi)
                    # Distinct per (sample, contig, bin) so a wrong sample, a
                    # wrong contig, or an off-by-one bin shows up in values.
                    values.append(
                        float(10 * (i + 1) + b)
                        + (0.5 if contig != contig_sizes[0][0] else 0.0)
                    )
            bw.addEntries(chroms, starts, ends=ends, values=values)
        bw_paths[sample] = str(p)
    alpha = gvl.BigWigs("alpha", bw_paths)

    rows = []
    for i, sample in enumerate(samples):
        for c_idx, (contig, size) in enumerate(contig_sizes):
            for b, lo in enumerate(range(0, size, BIN)):
                rows.append(
                    {
                        "sample_id": sample,
                        "chrom": contig,
                        "start": lo,
                        "end": min(lo + BIN, size),
                        "value": float(1000 * c_idx + 100 * (i + 1) + b),
                    }
                )
    zeta = gvl.Table("zeta", pl.DataFrame(rows))

    out = tmp_dir / "svar2_tracks.gvl"
    gvl.write(
        path=out,
        bed=bed,
        variants=base.svar2_path,
        tracks=[zeta, alpha],
        # Unlike the SVAR1 mixed fixture, `extend_to_length=False` is not an
        # option here: `_write_from_svar2` (`_write.py:1233`) hard-rejects it
        # -- the read-bound kernel always sizes haplotype output at read
        # time, so the write-time ranges cache must be built for the
        # extended `chromEnd`. Use the default (`True`).
        max_jitter=None,
    )

    return StreamingSvar2TracksFixture(
        bed=bed,
        reference_path=base.reference_path,
        svar2_path=base.svar2_path,
        dataset_path=out,
        bigwigs=alpha,
        table=zeta,
        samples=samples,
        contigs_list=list(base.contigs),
    )


@dataclass
class StreamingRecordTracksFixture:
    """VCF or PGEN variants + two interval tracks (issue #375, Track B).

    Same hostile shape as `StreamingTracksFixture`: tracks passed
    NON-alphabetically so a test assuming argument order fails loudly, and a
    bed whose region spans the fixture's deletion (0-based pos 109, GTAC>G,
    ilen -3) so indel re-alignment is exercised rather than the trivial path.
    """

    bed: pl.DataFrame
    reference_path: Path
    variants_path: str
    dataset_path: Path
    bigwigs: gvl.BigWigs
    table: gvl.Table
    samples: list[str]


@pytest.fixture
def streaming_record_tracks_fixture(request, tmp_path_factory):
    """Factory fixture: backend name -> `StreamingRecordTracksFixture`.

    Mirrors `streaming_case`'s lazy-write pattern (`conftest.py:1243`): the
    `vcf_snp_ins_del_multi` / `pgen_snp_ins_del_multi` fixtures carry only the
    source file, so the written oracle is produced here.
    """

    def _case(backend: str) -> StreamingRecordTracksFixture:
        if backend == "vcf":
            f = request.getfixturevalue("vcf_snp_ins_del_multi")
            variants_path = str(f.vcf)
        elif backend == "pgen":
            f = request.getfixturevalue("pgen_snp_ins_del_multi")
            variants_path = str(f.pgen)
        else:
            raise ValueError(
                f"streaming_record_tracks_fixture: unknown backend {backend!r}"
            )

        tmp_dir = tmp_path_factory.mktemp(f"streaming_{backend}_tracks")
        # 3 disjoint sub-windows of the same 250bp contig rather than one
        # whole-contig region: multi-region CSR replication is the thing the
        # record mixed path must get right (the engine's CSR is per-hap for the
        # WHOLE window, shared by every region in it), and a one-region bed
        # makes that replication the identity. Region [170, 250) holds no
        # variants, so the pure-reference path is covered too. Shared with the
        # PGEN case on purpose -- same reference/contig/samples; see this
        # fixture's own docstring at `:614`.
        bed = request.getfixturevalue("vcf_snp_ins_del_multi_regions")
        reference_path = Path(f.fasta)

        # Write once WITHOUT tracks purely to learn the dataset's public
        # sample order -- the track files must be keyed by those names, and
        # the public order is not guaranteed to match the source file's.
        probe = tmp_dir / "probe.gvl"
        gvl.write(probe, bed, variants=variants_path, overwrite=True)
        samples = list(gvl.Dataset.open(probe).samples)

        fai = pl.read_csv(
            str(reference_path) + ".fai",
            separator="\t",
            has_header=False,
            new_columns=["chrom", "length", "offset", "linebases", "linewidth"],
        )
        contig_sizes = [
            (r["chrom"], int(r["length"]))
            for r in fai.iter_rows(named=True)
            if r["chrom"] in set(bed["chrom"].to_list())
        ]

        BIN = 10
        bw_paths: dict[str, str] = {}
        for i, sample in enumerate(samples):
            p = tmp_dir / f"{sample}.alpha.bw"
            with pyBigWig.open(str(p), "w") as bw:
                bw.addHeader(contig_sizes, maxZooms=0)
                chroms, starts, ends, values = [], [], [], []
                for contig, size in contig_sizes:
                    for b, lo in enumerate(range(0, size, BIN)):
                        hi = min(lo + BIN, size)
                        chroms.append(contig)
                        starts.append(lo)
                        ends.append(hi)
                        # Distinct per (sample, contig, bin) so a wrong sample
                        # or an off-by-one bin shows up in the values rather
                        # than passing silently. No contig-dependent term here
                        # (unlike `test_record_mixed_multi_contig_parity`'s
                        # own bigwig-building code): this fixture's bed is
                        # always single-contig (final review, M3), so such a
                        # term would be permanently dead rather than merely
                        # untested.
                        values.append(float(10 * (i + 1) + b))
                bw.addEntries(chroms, starts, ends=ends, values=values)
            bw_paths[sample] = str(p)
        alpha = gvl.BigWigs("alpha", bw_paths)

        rows = []
        for i, sample in enumerate(samples):
            for c_idx, (contig, size) in enumerate(contig_sizes):
                for b, lo in enumerate(range(0, size, BIN)):
                    rows.append(
                        {
                            "sample_id": sample,
                            "chrom": contig,
                            "start": lo,
                            "end": min(lo + BIN, size),
                            "value": float(1000 * c_idx + 100 * (i + 1) + b),
                        }
                    )
        zeta = gvl.Table("zeta", pl.DataFrame(rows))

        out = tmp_dir / f"{backend}_tracks.gvl"
        gvl.write(
            path=out,
            bed=bed,
            variants=variants_path,
            # NON-alphabetical on purpose (see the dataclass docstring).
            tracks=[zeta, alpha],
            # Parity is gated on these in v1 -- see spec Section 3.2.
            extend_to_length=False,
            max_jitter=None,
            overwrite=True,
        )

        return StreamingRecordTracksFixture(
            bed=bed,
            reference_path=reference_path,
            variants_path=variants_path,
            dataset_path=out,
            bigwigs=alpha,
            table=zeta,
            samples=samples,
        )

    return _case


@pytest.fixture(scope="module")
def svar3_store(vcf_and_ref, tmp_path_factory) -> Path:
    bcf, ref = vcf_and_ref
    from genoray import SparseVar3

    out = tmp_path_factory.mktemp("svar3_write") / "store.svar3"
    SparseVar3.from_vcf(out, bcf, reference=ref, samples=None, overwrite=True)
    return out
