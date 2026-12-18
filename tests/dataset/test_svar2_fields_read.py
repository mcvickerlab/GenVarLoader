"""Integration oracle test for SVAR2 INFO/FORMAT field routing (Task 3.1).

Gates the remaining wiring (Tasks 2.3/2.4) that routes scalar-numeric INFO/FORMAT
field values -- discovered and accepted already (Tasks 2.1/2.2) -- into gvl's
``RaggedVariants`` / variant-windows outputs. Written BEFORE that wiring lands,
so it is EXPECTED TO FAIL (RED) right now; it must fail because the field
VALUES are missing from the output, not because the fixture/store/API is broken.

Oracle: the source VCF, parsed independently with ``cyvcf2`` (never hardcoded
from this repo's own decode output). Coordinate convention: VCF ``POS`` is
1-based; genoray/gvl positions are 0-based, so every oracle key uses
``POS - 1``.

Fixture routing (self-asserted below via ``SparseVar2._find_ranges``, not
assumed):
    - chr1:3 (0-based 2), A>G -- carried by exactly ONE haplotype (S0/hap0)
      out of 6 in the cohort -> cost model routes this to the VAR_KEY channel
      (VkSnp, call_idx 0 -- first non-empty hap-column in the var_key stream).
    - chr1:8 (0-based 7), AT>A (deletion) -- carried by exactly ONE haplotype
      (S2/hap0) -> VAR_KEY channel, VkIndel sub-stream (the fixture was
      previously all-SNV, leaving VkIndel/DenseIndel dead in this oracle).
    - chr1:10 (0-based 9), G>C -- carried by ALL 6 haplotypes (hom in every
      sample) -> cost model routes this to the DENSE channel (DenseSnp, on-disk
      row 0, the first dense-routed SNP on the contig).
    - chr1:13 (0-based 12), T>A -- carried by exactly ONE haplotype (S1/hap1)
      -> VAR_KEY channel, VkSnp call_idx 1 (a *later* hap-column than chr1:3's
      call_idx 0): pins that call_idx is NOT hardcoded to 0 end-to-end.
    - chr1:16 (0-based 15), T>C -- carried by ALL 6 haplotypes -> DENSE
      channel, DenseSnp on-disk row 1 (the second dense-routed SNP): a region
      query that includes this but excludes chr1:10 (see Test 5, region 3)
      resolves an on-disk dense row via a nonzero ``on_disk.start`` offset,
      pinning ``dense_abs_row`` is not hardcoded to row 0 end-to-end.
    - chr1:18 (0-based 17), GC>G (deletion) -- carried by ALL 6 haplotypes ->
      DENSE channel, DenseIndel sub-stream.
    - chr2:5 (0-based 4), A>T -- carried by exactly ONE haplotype (S1/hap0)
      -> VAR_KEY channel, on the second contig.

INFO ``AF`` (Float) is deliberately omitted from the chr1:10 record's INFO to
pin the missing-value fill (NaN, per genoray's ``StoredField`` semantics for a
field declared with no explicit ``default``). ``NS`` (Integer) and FORMAT
``DP`` (Integer) are always present. AF/NS are distinct across every variant;
DP is distinct across every sample within a variant -- both are deliberate
(repeated values would make a broken variant<->value or sample<->value
association silently pass).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

# --- fixture: 2 contigs, 3 samples, ploidy 2 (6 haplotypes/contig) ----------

_REF1 = "ACAGTACATGGGTACTAGCTAGGCTAACCGGTTAACCGGT"  # chr1, 40bp
# idx2='A' (pos3), idx7:9='AT' (pos8-9), idx9='G' (pos10), idx12='T' (pos13),
# idx15='T' (pos16), idx17:19='GC' (pos18-19) -- all within the first 20bp, so
# the pre-existing chr1:20-40 window (Test 5, region 2) stays variant-free.
_REF2 = "ACGT" * 7 + "AC"  # chr2, 30bp; idx4='A'
assert len(_REF1) == 40
assert _REF1[2] == "A" and _REF1[7:9] == "AT" and _REF1[9] == "G"
assert _REF1[12] == "T" and _REF1[15] == "T" and _REF1[17:19] == "GC"
assert len(_REF2) == 30 and _REF2[4] == "A"

_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##contig=<ID=chr2,length=30>
##INFO=<ID=AF,Number=1,Type=Float,Description="Allele frequency">
##INFO=<ID=NS,Number=1,Type=Integer,Description="Number of samples with data">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2
chr1\t3\t.\tA\tG\t.\t.\tAF=0.1;NS=5\tGT:DP\t1|0:10\t0|0:20\t0|0:30
chr1\t8\t.\tAT\tA\t.\t.\tAF=0.55;NS=4\tGT:DP\t0|0:14\t0|0:24\t1|0:34
chr1\t10\t.\tG\tC\t.\t.\tNS=6\tGT:DP\t1|1:11\t1|1:21\t1|1:31
chr1\t13\t.\tT\tA\t.\t.\tAF=0.66;NS=7\tGT:DP\t0|0:15\t0|1:25\t0|0:35
chr1\t16\t.\tT\tC\t.\t.\tAF=0.77;NS=3\tGT:DP\t1|1:16\t1|1:26\t1|1:36
chr1\t18\t.\tGC\tG\t.\t.\tAF=0.88;NS=1\tGT:DP\t1|1:17\t1|1:27\t1|1:37
chr2\t5\t.\tA\tT\t.\t.\tAF=0.42;NS=2\tGT:DP\t0|0:12\t1|0:22\t0|0:32
"""


@pytest.fixture(scope="module")
def _src(tmp_path_factory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("svar2_fields_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_REF1}\n>chr2\n{_REF2}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)

    vcf = d / "in.vcf"
    vcf.write_text(_VCF)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    return bcf, ref


@pytest.fixture(scope="module")
def svar2_fields_store(_src, tmp_path_factory) -> Path:
    from genoray import SparseVar2
    from genoray._svar2_fields import FormatField, InfoField

    bcf, ref = _src
    out = tmp_path_factory.mktemp("svar2_fields") / "store.svar2"
    SparseVar2.from_vcf(
        out=out,
        source=bcf,
        reference=ref,
        info_fields=[InfoField("AF"), InfoField("NS")],
        format_fields=[FormatField("DP")],
        overwrite=True,
    )
    assert (out / "meta.json").exists(), "svar2 conversion did not finish"
    return out


def _build_oracle(bcf_path: Path) -> tuple[dict[tuple[str, int], dict], list[str]]:
    """Parse the source VCF with cyvcf2 (the oracle) into
    ``{(contig, pos0): {"AF": float | None, "NS": int | None,
    "carriers": {(sample_idx, hap_idx): dp_int}}}``.

    ``carriers`` is derived from cyvcf2's own decoded genotypes (allele == 1),
    not hardcoded -- it is the ground truth for which (sample, haplotype)
    pairs a read-bound decode kernel must emit a variant record for.
    """
    from cyvcf2 import VCF as _CyVCF

    vcf = _CyVCF(str(bcf_path))
    try:
        samples = list(vcf.samples)
        oracle: dict[tuple[str, int], dict] = {}
        for rec in vcf:
            contig = rec.CHROM
            pos0 = rec.POS - 1  # VCF POS is 1-based; genoray/gvl positions are 0-based.
            af = rec.INFO.get("AF")
            ns = rec.INFO.get("NS")
            dp = np.asarray(rec.format("DP")).reshape(-1)
            carriers: dict[tuple[int, int], int] = {}
            for s_i, gt in enumerate(rec.genotypes):
                for p_i, allele in enumerate(gt[:2]):
                    if allele == 1:
                        carriers[(s_i, p_i)] = int(dp[s_i])
            oracle[(contig, pos0)] = {
                "AF": None if af is None else float(af),
                "NS": None if ns is None else int(ns),
                "carriers": carriers,
            }
        return oracle, samples
    finally:
        vcf.close()


@pytest.fixture(scope="module")
def oracle_and_samples(_src) -> tuple[dict[tuple[str, int], dict], list[str]]:
    bcf, _ref = _src
    return _build_oracle(bcf)


def _build_dataset(
    tmp_path: Path, name: str, bed: pl.DataFrame, store: Path, ref: Path
):
    import genvarloader as gvl
    from genoray import SparseVar2

    d = tmp_path / name
    gvl.write(d, bed, variants=SparseVar2(store), samples=None, overwrite=True)
    return gvl.Dataset.open(d, reference=ref)


_VAR_FIELDS = ["alt", "start", "ilen", "AF", "NS", "DP"]


# --- self-assert: fixture actually exercises BOTH channels ------------------


def test_svar2_fields_store_has_fields_and_routes_both_channels(svar2_fields_store):
    """Sanity gate for the fixture itself (not the wiring under test).

    ``available_fields`` must list AF/NS/DP (Task 2.1/2.2 discovery), and a
    query spanning chr1 must show BOTH a non-empty var_key window (chr1:3,
    carried by 1/6 haplotypes) AND a non-empty dense window (chr1:10, carried
    by 6/6 haplotypes) -- else half the provenance logic (Task 2.3/2.4) would
    be silently untested by the tests below.
    """
    import genoray

    sv = genoray.SparseVar2(str(svar2_fields_store))
    assert set(sv.available_fields) == {"AF", "NS", "DP"}, sv.available_fields

    d = sv._find_ranges("chr1", [0], [40], samples=None)
    vk_snp_range = np.asarray(d["vk_snp_range"], np.int64)  # (R*S*P, 2)
    dense_snp_range = np.asarray(d["dense_snp_range"], np.int64)  # (R, 2)

    vk_width = int((vk_snp_range[:, 1] - vk_snp_range[:, 0]).sum())
    dense_width = int(dense_snp_range[0, 1] - dense_snp_range[0, 0])
    assert vk_width >= 1, (
        f"expected chr1:3 (1/6 haplotypes) to route to var_key, but vk_snp_range "
        f"is empty ({vk_snp_range.tolist()})"
    )
    assert dense_width >= 1, (
        f"expected chr1:10 (6/6 haplotypes) to route to dense, but "
        f"dense_snp_range is empty ({dense_snp_range.tolist()})"
    )


# --- shared oracle-comparison helper (diploid RaggedVariants) ---------------


def _assert_diploid_fields(
    rv,
    region_contigs: list[str],
    samples: list[str],
    oracle: dict[tuple[str, int], dict],
    sv,
) -> None:
    """Compare a diploid (ploidy-2) ``RaggedVariants`` against the oracle.

    Checks, per decoded (region, sample, ploid, variant): AF/NS by position,
    DP by (position, sample) -- AND dtype (no widening) -- AND completeness
    (every oracle carrier for a queried contig was actually decoded, so a
    silently-dropped call is caught, not just a wrong value).
    """
    af_dtype = sv.available_fields["AF"].dtype
    ns_dtype = sv.available_fields["NS"].dtype
    dp_dtype = sv.available_fields["DP"].dtype
    assert np.asarray(rv["AF"].data).dtype == af_dtype
    assert np.asarray(rv["NS"].data).dtype == ns_dtype
    assert np.asarray(rv["DP"].data).dtype == dp_dtype

    start_ak = rv.start.to_ak().to_list()
    af_ak = rv["AF"].to_ak().to_list()
    ns_ak = rv["NS"].to_ak().to_list()
    dp_ak = rv["DP"].to_ak().to_list()

    seen: dict[tuple[str, int], set[tuple[int, int]]] = {}
    for r, contig in enumerate(region_contigs):
        for s_i in range(len(start_ak[r])):
            for p_i in range(len(start_ak[r][s_i])):
                for v_i, pos0 in enumerate(start_ak[r][s_i][p_i]):
                    key = (contig, int(pos0))
                    assert key in oracle, f"decoded variant not in oracle: {key}"
                    exp = oracle[key]

                    got_af = af_ak[r][s_i][p_i][v_i]
                    if exp["AF"] is None:
                        assert got_af != got_af, (
                            f"expected NaN AF (missing in VCF) at {key}, got {got_af}"
                        )
                    else:
                        expected_af = float(np.asarray(exp["AF"], dtype=af_dtype))
                        assert got_af == expected_af, (
                            f"AF mismatch at {key}: {got_af} != {expected_af}"
                        )

                    expected_ns = int(np.asarray(exp["NS"], dtype=ns_dtype))
                    assert ns_ak[r][s_i][p_i][v_i] == expected_ns, (
                        f"NS mismatch at {key}: {ns_ak[r][s_i][p_i][v_i]} != {expected_ns}"
                    )

                    assert (s_i, p_i) in exp["carriers"], (
                        f"decoded a call not marked as a carrier in the oracle: "
                        f"{key} sample={samples[s_i]} hap={p_i}"
                    )
                    expected_dp = int(
                        np.asarray(exp["carriers"][(s_i, p_i)], dtype=dp_dtype)
                    )
                    got_dp = dp_ak[r][s_i][p_i][v_i]
                    assert got_dp == expected_dp, (
                        f"DP mismatch at {key} sample={samples[s_i]}: "
                        f"{got_dp} != {expected_dp}"
                    )

                    seen.setdefault(key, set()).add((s_i, p_i))

    for key, exp in oracle.items():
        contig, _pos0 = key
        if contig not in region_contigs or not exp["carriers"]:
            continue
        assert seen.get(key) == set(exp["carriers"]), (
            f"missing/extra decoded carriers at {key}: "
            f"expected {set(exp['carriers'])}, got {seen.get(key)}"
        )


# --- Test 1: single-contig ---------------------------------------------------


def test_svar2_ragged_variants_fields(
    tmp_path, svar2_fields_store, oracle_and_samples, _src
):
    import genoray

    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    ds = _build_dataset(tmp_path, "d1.gvl", bed, svar2_fields_store, ref)
    ds = ds.with_seqs("variants").with_settings(var_fields=_VAR_FIELDS)
    assert ds.samples == samples

    rv = ds[:, :]
    sv = genoray.SparseVar2(str(svar2_fields_store))
    _assert_diploid_fields(rv, ["chr1"], samples, oracle, sv)


# --- Test 2: multi-contig, interleaved (exercises the row-reorder path) ----


def test_svar2_ragged_variants_fields_multicontig(
    tmp_path, svar2_fields_store, oracle_and_samples, _src
):
    import genoray

    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    # Interleaved chr2/chr1/chr2/chr1, out of natural order -> >1 contig group.
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 15, 20],
            "chromEnd": [15, 20, 30, 40],
        }
    )
    ds = _build_dataset(tmp_path, "d2.gvl", bed, svar2_fields_store, ref)
    ds = ds.with_seqs("variants").with_settings(var_fields=_VAR_FIELDS)

    rv = ds[:, :]
    sv = genoray.SparseVar2(str(svar2_fields_store))
    _assert_diploid_fields(rv, ["chr2", "chr1", "chr2", "chr1"], samples, oracle, sv)


# --- Test 3: FORMAT per-sample, explicitly NOT sample 0 ---------------------


def test_svar2_ragged_variants_format_not_sample0(
    tmp_path, svar2_fields_store, oracle_and_samples, _src
):
    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    ds = _build_dataset(tmp_path, "d3.gvl", bed, svar2_fields_store, ref)
    ds = ds.with_seqs("variants").with_settings(var_fields=_VAR_FIELDS)

    rv = ds[:, :]
    start_ak = rv.start.to_ak().to_list()
    dp_ak = rv["DP"].to_ak().to_list()

    dense_pos0 = 9  # chr1:10 (1-based) -> 0-based 9; carried by ALL samples/haps.
    exp = oracle[("chr1", dense_pos0)]

    query_sample = "S1"
    s_i = samples.index(query_sample)
    assert s_i != 0, "must query a sample other than sample 0 (index 0)"
    assert exp["carriers"][(s_i, 0)] != exp["carriers"][(0, 0)], (
        "fixture bug: the queried sample's DP must differ from sample 0's DP "
        "at this variant, else a broken FORMAT sample-stride would go undetected"
    )

    found = False
    for r in range(len(start_ak)):
        for p_i in range(len(start_ak[r][s_i])):
            for v_i, pos0 in enumerate(start_ak[r][s_i][p_i]):
                if int(pos0) != dense_pos0:
                    continue
                found = True
                got_dp = dp_ak[r][s_i][p_i][v_i]
                assert got_dp == exp["carriers"][(s_i, p_i)], (
                    f"DP mismatch for sample {query_sample} at chr1:{dense_pos0}: "
                    f"{got_dp} != {exp['carriers'][(s_i, p_i)]}"
                )
    assert found, (
        f"expected sample {query_sample} to carry the dense variant at "
        f"chr1:{dense_pos0}"
    )


# --- Test 4: unphased_union ---------------------------------------------------


def test_svar2_ragged_variants_fields_unphased_union(
    tmp_path, svar2_fields_store, oracle_and_samples, _src
):
    """``with_settings(unphased_union=True)`` folds ploidy 2->1: ALT occurrences
    from both haplotypes are concatenated per sample (no dedup, no sort). AF/NS
    are per-variant (hap-independent) and DP is per-sample (identical for every
    haplotype of that sample in this fixture), so each decoded occurrence must
    still match the oracle by (contig, start) / (contig, start, sample), and the
    per-sample occurrence COUNT must equal the number of carrying haplotypes.
    """
    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    ds = _build_dataset(tmp_path, "d4.gvl", bed, svar2_fields_store, ref)
    ds = ds.with_seqs("variants").with_settings(
        var_fields=_VAR_FIELDS, unphased_union=True
    )

    rv = ds[:, :]
    assert rv.start.shape[-2] == 1, "unphased_union must fold ploidy to 1"

    start_ak = rv.start.to_ak().to_list()
    af_ak = rv["AF"].to_ak().to_list()
    ns_ak = rv["NS"].to_ak().to_list()
    dp_ak = rv["DP"].to_ak().to_list()

    counts: dict[tuple[str, int, int], int] = {}
    for s_i in range(len(start_ak[0])):
        for pos0, af, ns, dp in zip(
            start_ak[0][s_i][0], af_ak[0][s_i][0], ns_ak[0][s_i][0], dp_ak[0][s_i][0]
        ):
            key = ("chr1", int(pos0))
            assert key in oracle, f"decoded variant not in oracle: {key}"
            exp = oracle[key]
            if exp["AF"] is None:
                assert af != af, f"expected NaN AF at {key}, got {af}"
            else:
                assert af == pytest.approx(exp["AF"], rel=0, abs=1e-6), (
                    f"AF mismatch at {key}: {af} != {exp['AF']}"
                )
            assert ns == exp["NS"], f"NS mismatch at {key}: {ns} != {exp['NS']}"
            sample_dp = {v for (si, _p), v in exp["carriers"].items() if si == s_i}
            assert sample_dp, f"sample {samples[s_i]} unexpectedly carries {key}"
            assert len(sample_dp) == 1, "fixture bug: DP must be uniform per sample"
            assert dp == next(iter(sample_dp)), (
                f"DP mismatch at {key} sample={samples[s_i]}: {dp} != {sample_dp}"
            )
            counts[(*key, s_i)] = counts.get((*key, s_i), 0) + 1

    for key, exp in oracle.items():
        contig, _pos0 = key
        if contig != "chr1":
            continue
        per_sample_hap_count: dict[int, int] = {}
        for si, _p in exp["carriers"]:
            per_sample_hap_count[si] = per_sample_hap_count.get(si, 0) + 1
        for s_i, expected_count in per_sample_hap_count.items():
            got_count = counts.get((*key, s_i), 0)
            assert got_count == expected_count, (
                f"union occurrence count mismatch at {key} sample={samples[s_i]}: "
                f"{got_count} != {expected_count}"
            )


# --- Flat variants carry the same INFO/FORMAT fields as ragged (issue #427) --


@pytest.mark.parametrize("unphased_union", [False, True])
def test_svar2_flat_variants_fields_match_ragged(
    tmp_path, svar2_fields_store, oracle_and_samples, _src, unphased_union
):
    """Flat ``variants`` output carries every requested store field, matching ragged.

    Multi-contig interleaved bed (row reorder path) with a variant-free region so
    the dummy fill also covers the INFO/FORMAT fields, and flank tokens requested.
    Ragged output is oracle-checked above; equality pins the flat assembly to it.
    """
    import genvarloader as gvl

    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 15, 20],
            "chromEnd": [15, 20, 30, 40],
        }
    )
    ds = _build_dataset(tmp_path, "d_flat.gvl", bed, svar2_fields_store, ref)
    ds = ds.with_seqs("variants").with_settings(
        var_fields=_VAR_FIELDS,
        unphased_union=unphased_union,
        dummy_variant=gvl.DummyVariant(ref=b"N", alt=b"N"),
    )
    rv = ds[:, :]
    fv = ds.with_output_format("flat").with_settings(
        flank_length=2, token_alphabet=b"ACGT", unknown_token=4
    )[:, :]
    assert isinstance(fv, gvl.FlatVariants)
    assert list(fv.fields) == ["alt", "start", "ilen", "AF", "NS", "DP"]
    assert fv.flank_tokens is not None
    assert fv.flank_tokens.shape[-1] == 4
    back = fv.to_ragged()
    assert int(np.asarray(rv.start.lengths).min()) >= 1, "dummy fill missing"
    for k in ("start", "ilen", "AF", "NS", "DP"):
        a, b = rv[k].to_packed(), back[k].to_packed()
        assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets)), k
        ad, bd = np.asarray(a.data), np.asarray(b.data)
        assert ad.dtype == bd.dtype, k
        np.testing.assert_array_equal(ad, bd, err_msg=k)
    a, b = rv.alt.to_chars().to_packed(), back.alt.to_chars().to_packed()
    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets))
    assert np.array_equal(np.asarray(a.data), np.asarray(b.data))


# --- Test 5: variant-windows, including an EMPTY-group fill-value case -----


def test_svar2_variant_windows_fields(
    tmp_path, svar2_fields_store, oracle_and_samples, _src
):
    import genvarloader as gvl

    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    # Interleaved across contigs (chr2, chr1, chr1, chr1) -> >1 contig group,
    # so the multi-contig branch of _reconstruct_variant_windows actually runs
    # (not just the single-group fast path). Region 0 covers the chr2 variant;
    # region 1 covers all 5 chr1:0-20 variants; region 2 (chr1:20-40) has
    # NONE (variant-free, dummy-fill case); region 3 (chr1:12-20) covers only
    # chr1:13/16/18 -- excluding chr1:10 (the first DenseSnp on-disk row)
    # forces the DenseSnp window here to resolve chr1:16 via a NONZERO
    # `on_disk.start` offset, pinning `dense_abs_row` end-to-end.
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr1", "chr1"],
            "chromStart": [0, 0, 20, 12],
            "chromEnd": [15, 20, 40, 20],
        }
    )
    ds = _build_dataset(tmp_path, "d5.gvl", bed, svar2_fields_store, ref)
    opt = gvl.VarWindowOpt(flank_length=3, token_alphabet=b"ACGT", unknown_token=4)
    ds = (
        ds.with_output_format("flat")
        .with_seqs("variant-windows", opt)
        .with_settings(
            var_fields=_VAR_FIELDS,
            dummy_variant=gvl.DummyVariant(alt=b"N", ref=b"N"),
        )
    )
    win = ds[:, :]
    assert "AF" in win.fields and "NS" in win.fields and "DP" in win.fields

    P = 2
    S = len(samples)
    start_off = np.asarray(win.fields["start"].offsets)
    start_data = np.asarray(win.fields["start"].data)
    af_data = np.asarray(win.fields["AF"].data)
    ns_data = np.asarray(win.fields["NS"].data)
    dp_data = np.asarray(win.fields["DP"].data)

    def _group(r: int, s_i: int, p_i: int) -> tuple[int, int]:
        g = (r * S + s_i) * P + p_i
        return int(start_off[g]), int(start_off[g + 1])

    def _assert_dummy_fill(lo: int, hi: int, where: str) -> None:
        assert hi - lo == 1, (
            f"expected exactly 1 dummy variant in the empty group ({where}), "
            f"got {hi - lo}"
        )
        assert af_data[lo] != af_data[lo], (
            f"expected NaN AF fill for the empty group ({where}), got {af_data[lo]}"
        )
        assert ns_data[lo] == 0, f"expected 0 NS fill ({where}), got {ns_data[lo]}"
        assert dp_data[lo] == 0, f"expected 0 DP fill ({where}), got {dp_data[lo]}"

    # Regions 0 (chr2:0-15) and 1 (chr1:0-20) carry real oracle variants, but
    # NOT every (sample, hap) is a carrier of every variant in a region (e.g.
    # chr2:5 has exactly one carrier) -- so a (sample, hap) group with no
    # carried variant in that region still gets the dummy fill, same as a
    # wholly variant-free region. Compute, per region, which oracle keys fall
    # in it, then check each group against exactly the keys it carries.
    region_keys = {
        0: [k for k in oracle if k[0] == "chr2"],
        1: [k for k in oracle if k[0] == "chr1" and k[1] < 20],
        3: [k for k in oracle if k[0] == "chr1" and 12 <= k[1] < 20],
    }
    for r, keys in region_keys.items():
        for s_i in range(S):
            for p_i in range(P):
                lo, hi = _group(r, s_i, p_i)
                expected_keys = {k for k in keys if (s_i, p_i) in oracle[k]["carriers"]}
                if not expected_keys:
                    _assert_dummy_fill(
                        lo, hi, f"region {r}, sample {samples[s_i]}, hap {p_i}"
                    )
                    continue
                assert hi - lo == len(expected_keys), (
                    f"expected {len(expected_keys)} variant(s) for region {r}, "
                    f"sample {samples[s_i]}, hap {p_i}, got {hi - lo}"
                )
                seen_pos: set[int] = set()
                for i in range(lo, hi):
                    pos0 = int(start_data[i])
                    key = (keys[0][0], pos0)
                    assert key in expected_keys, (
                        f"decoded variant not expected as a carrier here: {key} "
                        f"sample={samples[s_i]} hap={p_i}"
                    )
                    seen_pos.add(pos0)
                    exp = oracle[key]
                    if exp["AF"] is None:
                        assert af_data[i] != af_data[i], (
                            f"expected NaN AF at {key}, got {af_data[i]}"
                        )
                    else:
                        assert af_data[i] == pytest.approx(exp["AF"], abs=1e-6)
                    assert ns_data[i] == exp["NS"]
                    assert dp_data[i] == exp["carriers"][(s_i, p_i)]
                assert seen_pos == {k[1] for k in expected_keys}

    # Region 2 (chr1:20-40): variant-free -> the dummy fill must appear
    # (exactly 1 entry per group), with the documented fill values: NaN for
    # the float AF column, 0 for the integer NS/DP columns (DummyVariant.info
    # was left empty).
    for s_i in range(S):
        for p_i in range(P):
            lo, hi = _group(2, s_i, p_i)
            _assert_dummy_fill(lo, hi, f"region 2, sample {samples[s_i]}, hap {p_i}")


# --- Test 6: Dataset.open(var_fields=...) entry point (not with_settings) ---


def test_svar2_dataset_open_var_fields(
    tmp_path, svar2_fields_store, oracle_and_samples, _src
):
    """``Dataset.open``'s own ``var_fields`` kwarg must actually route to the
    svar2 reconstructor. This is a different code path from
    ``with_settings(var_fields=...)`` (exercised by every other test in this
    file): ``Dataset.open`` forwards ``var_fields`` to ``Svar2Haps.from_path``
    directly, which previously had no such parameter, so the field was
    silently dropped -- advertised in ``available_var_fields`` but absent from
    the actual output (no error, no warning).
    """
    import genoray
    import genvarloader as gvl

    oracle, samples = oracle_and_samples
    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    d = tmp_path / "d6.gvl"
    gvl.write(
        d,
        bed,
        variants=genoray.SparseVar2(svar2_fields_store),
        samples=None,
        overwrite=True,
    )

    ds = gvl.Dataset.open(d, reference=ref, var_fields=_VAR_FIELDS).with_seqs(
        "variants"
    )
    assert "NS" in ds.available_var_fields
    assert ds.active_var_fields == _VAR_FIELDS, (
        f"Dataset.open(var_fields=...) did not take effect: "
        f"{ds.active_var_fields} != {_VAR_FIELDS}"
    )

    rv = ds[:, :]
    sv = genoray.SparseVar2(str(svar2_fields_store))
    _assert_diploid_fields(rv, ["chr1"], samples, oracle, sv)


# --- Test 7: unknown var_fields name must raise, not be silently dropped -----


def test_svar2_dataset_open_unknown_var_field_raises(
    tmp_path, svar2_fields_store, _src
):
    """A typo'd/unsupported field name in ``var_fields`` must raise, mirroring
    ``with_settings(var_fields=...)`` (``_impl.py``) and SVAR1's
    ``Haps.from_path``. Before the fix, ``Svar2Haps.from_path`` silently
    filtered unknown names out of ``_requested_store_fields`` -- the dataset
    opened successfully, ``active_var_fields`` reported the typo as "active",
    and the output simply lacked it (no error, no warning).
    """
    import genoray
    import genvarloader as gvl

    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    d = tmp_path / "d7.gvl"
    gvl.write(
        d,
        bed,
        variants=genoray.SparseVar2(svar2_fields_store),
        samples=None,
        overwrite=True,
    )

    with pytest.raises(ValueError, match="Missing variant fields"):
        gvl.Dataset.open(d, reference=ref, var_fields=["alt", "start", "TYPO"])

    # "dosage" is a builtin var-field name elsewhere but SVAR2 doesn't provide it.
    with pytest.raises(ValueError, match="Missing variant fields"):
        gvl.Dataset.open(d, reference=ref, var_fields=["dosage"])
    # "ref" is read from the reference, so it is available.
    ds = gvl.Dataset.open(d, reference=ref, var_fields=["ref"])
    assert "ref" in ds.active_var_fields


# --- Test 8: _output_bytes_per_instance must not KeyError on a store field --


def test_svar2_output_bytes_per_instance_with_store_field(
    tmp_path, svar2_fields_store, _src
):
    """``_output_bytes_per_instance`` (the buffered/double_buffered dataloader
    sizing path, ``_torch.py``'s ``_resolve_buffered_inputs`` ->
    ``get_dataloader(mode=...)``) must not crash when an INFO/FORMAT store
    field is requested. Before the fix, its ``else`` branch always did
    ``haps_obj.variants.info[f].dtype`` -- an SVAR1-only lookup that ``Svar2Haps``
    answered from an empty placeholder, so any store field name raised
    ``KeyError`` there, turning a previously-working path into a crash.
    """
    import genoray
    import genvarloader as gvl

    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    d = tmp_path / "d8.gvl"
    gvl.write(
        d,
        bed,
        variants=genoray.SparseVar2(svar2_fields_store),
        samples=None,
        overwrite=True,
    )

    ds = (
        gvl.Dataset.open(d, reference=ref)
        .with_seqs("variants")
        .with_settings(var_fields=_VAR_FIELDS, deterministic=True)
    )
    out = ds._output_bytes_per_instance()
    assert out.shape == ds.shape
    assert (out >= 0).all()


def test_svar2_output_bytes_per_instance_variant_windows_with_store_field(
    tmp_path, svar2_fields_store, _src
):
    """Same regression as ``test_svar2_output_bytes_per_instance_with_store_field``,
    for the "variant-windows" output kind.

    The "variants" branch's ``else`` clause (INFO/store field dtype lookup)
    was already guarded for ``Svar2Haps`` (which has no variant table at all --
    store field dtypes live on ``.store_fields`` instead). The final-review pass found that the newer "variant-windows"
    branch's scalar-field loop and its ``dummy_variant`` sub-branch did the
    SAME unguarded ``haps_obj.variants.info[f].dtype`` lookup with no such
    guard, so requesting a store field (e.g. "AF"/"NS"/"DP", all legal via
    ``available_var_fields``) in variant-windows mode on an SVAR2 dataset
    raised ``KeyError`` instead of returning finite bytes -- a crash in the
    ``mode="buffered"``/``mode="double_buffered"`` sizing path
    (``_output_bytes_per_instance``), not merely an under-estimate.
    """
    import genoray
    import genvarloader as gvl

    _bcf, ref = _src
    bed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [40]})
    d = tmp_path / "d9.gvl"
    gvl.write(
        d,
        bed,
        variants=genoray.SparseVar2(svar2_fields_store),
        samples=None,
        overwrite=True,
    )

    opt = gvl.VarWindowOpt(flank_length=3, token_alphabet=b"ACGT", unknown_token=4)
    ds = (
        gvl.Dataset.open(d, reference=ref)
        .with_output_format("flat")
        .with_seqs("variant-windows", opt)
        .with_settings(
            var_fields=_VAR_FIELDS,
            deterministic=True,
            dummy_variant=gvl.DummyVariant(alt=b"N", ref=b"N"),
        )
    )
    out = ds._output_bytes_per_instance()
    assert out.shape == ds.shape
    assert np.isfinite(out).all()
    assert (out >= 0).all()
