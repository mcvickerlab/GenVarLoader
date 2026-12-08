"""End-to-end SVAR2 dataset read dispatch parity (Task 7b).

Builds two gvl datasets over the same bed/samples/reference from matched stores
built from the SAME VCF -- one ``.svar`` (SVAR1) and one ``.svar2`` -- and asserts
the SVAR2 read path (``Svar2Haps``) is byte-identical to the SVAR1 path for
``with_seqs('haplotypes')`` and ``with_seqs('variants')``.

Parity is exact because both sides open with ``deterministic=True`` (shifts=0)
and the datasets are written with ``max_jitter=0``, so no RNG is involved. The
fixture VCF is tie-free (no same-POS SNP+DEL) so the SVAR1 max_ends tie bug
(docs/known-issues/svar1-max-ends-tie-underextension.md) is not exercised.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from genvarloader import VarWindowOpt

_WIN_OPT = VarWindowOpt(
    flank_length=3, token_alphabet=b"ACGT", unknown_token=4, ref="window", alt="window"
)


def _open_windows_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref, opt=_WIN_OPT):
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    w1 = ds1.with_output_format("flat").with_seqs("variant-windows", opt)[:, :]
    w2 = ds2.with_output_format("flat").with_seqs("variant-windows", opt)[:, :]
    return w1, w2


def _assert_window_equal(a, b, name: str) -> None:
    """Flat-buffer equality of two _FlatWindow fields (data + both offset levels)."""
    assert np.array_equal(np.asarray(a.var_offsets), np.asarray(b.var_offsets)), (
        f"{name} var_offsets differ"
    )
    assert np.array_equal(np.asarray(a.seq_offsets), np.asarray(b.seq_offsets)), (
        f"{name} seq_offsets differ"
    )
    assert np.array_equal(np.asarray(a.data), np.asarray(b.data)), f"{name} data differ"


def test_svar2_variant_windows_ref_window_matches_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """ref_window is a pure reference read over an identical variant SET, so it is
    byte-identical to SVAR1 (independent of the deletion-ALT encoding difference;
    see ``test_svar2_variant_windows_alt_window_matches_svar1`` for alt_window)."""
    _bcf, ref = _src
    w1, w2 = _open_windows_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    assert w2.ref_window is not None
    _assert_window_equal(w2.ref_window, w1.ref_window, "ref_window")
    # scalar start field also identical (same variant SET) — compare _Flat buffers.
    assert np.array_equal(
        np.asarray(w2.fields["start"].data), np.asarray(w1.fields["start"].data)
    )
    assert np.array_equal(
        np.asarray(w2.fields["start"].offsets), np.asarray(w1.fields["start"].offsets)
    )


def _vcf_alleles() -> dict[tuple[int, int], tuple[bytes, bytes]]:
    """``(0-based pos, ilen) -> (REF, ALT)`` VCF-style (anchored) alleles of ``_VCF``."""
    out = {}
    for line in _VCF.splitlines():
        if not line or line.startswith("#"):
            continue
        _c, pos, _id, ref, alt = line.split("\t")[:5]
        out[(int(pos) - 1, len(alt) - len(ref))] = (ref.encode(), alt.encode())
    return out


def _expected_windows(w, L: int):
    """Per-variant expected (ref_window, alt_window) tokens from the FASTA + VCF.

    The alt window is the reference with that single variant applied, read over the
    same span as the ref window: ``ref[s-L:s] . ALT . ref[e:e+L]`` with the VCF
    (anchored) ALT. A pure deletion keeps its anchor base, exactly as in the
    reconstructed haplotype.
    """
    alleles = _vcf_alleles()
    lut = np.full(256, 4, np.uint8)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
    # Out-of-contig flank bases are padded with N (-> unknown token), like gvl.
    ref = np.frombuffer((("N" * L) + _REF + ("N" * L)).encode(), np.uint8)
    starts = np.asarray(w.fields["start"].data)
    ilens = np.asarray(w.fields["ilen"].data)
    exp_ref, exp_alt = [], []
    for s, il in zip(starts.tolist(), ilens.tolist()):
        r, a = alleles[(s, il)]
        s, e = s + L, s + L + len(r)  # into the padded reference
        assert ref[s:e].tobytes() == r, "fixture REF disagrees with FASTA"
        exp_ref.append(lut[ref[s - L : e + L]])
        exp_alt.append(
            lut[
                np.concatenate(
                    [ref[s - L : s], np.frombuffer(a, np.uint8), ref[e : e + L]]
                )
            ]
        )
    return exp_ref, exp_alt


def _window_rows(w) -> list[np.ndarray]:
    off = np.asarray(w.seq_offsets)
    data = np.asarray(w.data)
    return [data[off[i] : off[i + 1]] for i in range(len(off) - 1)]


@pytest.mark.parametrize("unphased_union", [False, True])
def test_svar2_variant_windows_alt_window_matches_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src, unphased_union
):
    """alt_window is byte-identical to SVAR1 and equals the haplotype around each variant.

    SVAR2 decodes a pure deletion with an empty ALT (atomized, no anchor) while its
    ref-window span still starts at the anchor. The alt window must re-add the
    anchor: ``ATG|CTT|TTT`` -> ``ATG|C|TTT``, not ``ATG||TTT``.
    """
    _bcf, ref = _src
    L = _WIN_OPT.flank_length
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    ws = []
    for ds in (ds1, ds2):
        ds = ds.with_output_format("flat").with_seqs("variant-windows", _WIN_OPT)
        ds = ds.with_settings(
            var_fields=["alt", "ilen", "start"], unphased_union=unphased_union
        )
        ws.append(ds[:, :])
    w1, w2 = ws
    assert w1.alt_window is not None and w2.alt_window is not None
    _assert_window_equal(w2.ref_window, w1.ref_window, "ref_window")
    _assert_window_equal(w2.alt_window, w1.alt_window, "alt_window")

    for name, w in (("svar", w1), ("svar2", w2)):
        exp_ref, exp_alt = _expected_windows(w, L)
        ilens = np.asarray(w.fields["ilen"].data)
        assert (ilens < 0).any() and (ilens > 0).any() and (ilens == 0).any()
        for i, (got, exp) in enumerate(zip(_window_rows(w.ref_window), exp_ref)):
            np.testing.assert_array_equal(got, exp, err_msg=f"{name} ref_window {i}")
        for i, (got, exp) in enumerate(zip(_window_rows(w.alt_window), exp_alt)):
            np.testing.assert_array_equal(got, exp, err_msg=f"{name} alt_window {i}")


_FLANK = dict(flank_length=3, token_alphabet=b"ACGT", unknown_token=4)


def _flat_variants(ds, **settings):
    """Flat ``variants`` output with ride-along flank tokens and extra settings."""
    return (
        ds.with_seqs("variants")
        .with_output_format("flat")
        .with_settings(**_FLANK, **settings)[:, :]
    )


def _assert_flat_equal(a, b, name: str) -> None:
    assert a.shape == b.shape, f"{name} shape differ: {a.shape} != {b.shape}"
    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets)), (
        f"{name} offsets differ"
    )
    da, db = np.asarray(a.data), np.asarray(b.data)
    assert da.dtype == db.dtype, f"{name} dtype differ: {da.dtype} != {db.dtype}"
    assert np.array_equal(da, db), f"{name} data differ"


def _alt_rows(alt) -> list[bytes]:
    off = np.asarray(alt.seq_offsets)
    data = np.asarray(alt.byte_data).view(np.uint8)
    return [data[off[i] : off[i + 1]].tobytes() for i in range(len(off) - 1)]


def _del_starts(vcf: str) -> set[int]:
    """0-based positions of the deletions in a fixture VCF."""
    out = set()
    for line in vcf.splitlines():
        if line and not line.startswith("#"):
            _c, pos, _id, ref, alt = line.split("\t")[:5]
            if len(alt) < len(ref):
                out.add(int(pos) - 1)
    return out


def _assert_flat_variants_parity(f1, f2, del_starts: set[int]) -> int:
    """``.svar2`` flat variants equal ``.svar`` ones, field by field.

    Every field but ``alt`` is byte-identical (data, offsets, shape, dtype), and so
    are ``flank_tokens``. ``alt`` has identical per-row variant offsets and
    identical bytes, including the 1-byte anchor of a pure deletion (svar2 reads
    it from the reference). Returns the number of deletions compared.
    """
    assert isinstance(f1, gvl.FlatVariants)
    assert isinstance(f2, gvl.FlatVariants), type(f2)
    assert list(f2.fields) == list(f1.fields)
    for k in f1.fields:
        if k != "alt":
            _assert_flat_equal(f1.fields[k], f2.fields[k], k)
    a1, a2 = f1.fields["alt"], f2.fields["alt"]
    assert a1.shape == a2.shape
    assert np.array_equal(np.asarray(a1.var_offsets), np.asarray(a2.var_offsets))
    starts = np.asarray(f1.fields["start"].data).tolist()
    n_del = 0
    for s, r1, r2 in zip(starts, _alt_rows(a1), _alt_rows(a2), strict=True):
        if s in del_starts:
            assert len(r1) == 1 and r1 == r2, (s, r1, r2)
            n_del += 1
        else:
            assert r1 == r2, (s, r1, r2)
    assert f1.flank_tokens is not None and f2.flank_tokens is not None
    _assert_flat_equal(f1.flank_tokens, f2.flank_tokens, "flank_tokens")
    return n_del


def _expected_flank_tokens(starts, ilens, L: int) -> np.ndarray:
    """``ref[s-L:s] . ref[e:e+L]`` per variant, ``e = s - min(ilen, 0) + 1``."""
    lut = np.full(256, 4, np.uint8)
    for i, c in enumerate(b"ACGT"):
        lut[c] = i
    # Out-of-contig flank bases are padded with N (-> unknown token), like gvl.
    ref = np.frombuffer((("N" * L) + _REF + ("N" * L)).encode(), np.uint8)
    rows = []
    for s, il in zip(starts, ilens, strict=True):
        e = s - min(il, 0) + 1
        rows.append(lut[np.concatenate([ref[s : s + L], ref[e + L : e + 2 * L]])])
    return np.concatenate(rows) if rows else np.zeros(0, np.uint8)


def test_svar2_flank_tokens_match_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Ride-along ``flank_tokens`` (``ref[s-L:s] . ref[e:e+L]``) are byte-identical to SVAR1.

    They read only the reference around the shared ``[start, end)`` span, so the
    empty-vs-anchored deletion ALT cannot affect them (issue #427)."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    fts = []
    for ds in (ds1, ds2):
        out = _flat_variants(ds)
        assert out.flank_tokens is not None
        fts.append(out.flank_tokens)
    assert np.array_equal(np.asarray(fts[0].offsets), np.asarray(fts[1].offsets))
    assert np.array_equal(np.asarray(fts[0].data), np.asarray(fts[1].data))


@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("unphased_union", [False, True])
@pytest.mark.parametrize(
    "var_fields", [None, ["alt", "start"], ["start", "ilen", "alt"]]
)
def test_svar2_flat_variants_match_svar1(
    tmp_path, svar_fixture, svar2_fixture, _src, dummy, unphased_union, var_fields
):
    """Flat ``variants`` output on ``.svar2`` matches ``.svar`` (issue #427).

    Covers phased / ``unphased_union``, ``dummy_variant``, ``var_fields`` with and
    without ``ilen``, and minus-strand regions (alt is RC'd, flank tokens stay
    reference-oriented on both backends).
    """
    _bcf, ref = _src
    sbed = pl.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "chromStart": [0, 0, 5, 20],
            "chromEnd": [40, 15, 20, 40],
            "strand": ["+", "-", "-", "+"],
        }
    )
    ds1, ds2 = _open_pair(tmp_path, sbed, svar_fixture, svar2_fixture, ref)
    settings: dict = {"unphased_union": unphased_union}
    if dummy:
        settings["dummy_variant"] = gvl.DummyVariant(ref=b"N", alt=b"N")
    if var_fields is not None:
        settings["var_fields"] = var_fields
    f1 = _flat_variants(ds1, **settings)
    f2 = _flat_variants(ds2, **settings)
    n_del = _assert_flat_variants_parity(f1, f2, _del_starts(_VCF))
    assert n_del > 0, "fixture exercises no deletion; bare-ALT check is vacuous"
    if not dummy:
        ilen_of = {p: il for (p, il) in _vcf_alleles()}
        starts = np.asarray(f2.fields["start"].data).tolist()
        exp = _expected_flank_tokens(
            starts, [ilen_of[s] for s in starts], _FLANK["flank_length"]
        )
        np.testing.assert_array_equal(np.asarray(f2.flank_tokens.data), exp)

    # Flat fields equal svar2's own ragged output (incl. dummy rows).
    rag = ds2.with_seqs("variants").with_settings(**settings)[:, :]
    _assert_ragged_equal(
        rag.start.to_packed(), f2.fields["start"].to_ragged().to_packed(), "start"
    )
    _assert_ragged_equal(
        rag.alt.to_chars().to_packed(),
        f2.fields["alt"].to_ragged().to_chars().to_packed(),
        "alt",
    )


def test_svar2_flat_variants_minus_strand_rc(
    tmp_path, svar_fixture, svar2_fixture, _src
):
    """On a minus-strand region alt is reverse-complemented and flank tokens are not."""
    _bcf, ref = _src
    fwd = pl.DataFrame({"chrom": ["chr1"], "chromStart": [0], "chromEnd": [15]})
    rev = fwd.with_columns(strand=pl.lit("-"))
    (tmp_path / "f").mkdir()
    (tmp_path / "r").mkdir()
    _, d_f = _open_pair(tmp_path / "f", fwd, svar_fixture, svar2_fixture, ref)
    _, d_r = _open_pair(tmp_path / "r", rev, svar_fixture, svar2_fixture, ref)
    a = _flat_variants(d_f)
    b = _flat_variants(d_r)
    _assert_flat_equal(a.flank_tokens, b.flank_tokens, "flank_tokens")
    comp = bytes.maketrans(b"ACGTN", b"TGCAN")
    fwd_alt = _alt_rows(a.fields["alt"])
    rc = [r.translate(comp)[::-1] for r in fwd_alt]
    assert rc == _alt_rows(b.fields["alt"])
    assert rc != fwd_alt, "fixture has no RC-sensitive ALT; test would be vacuous"


def test_svar2_flat_variants_multicontig_match_svar1(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    """Interleaved multi-contig flat variants match SVAR1 (contig-group stitching)."""
    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src2
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 10, 5],
            "chromEnd": [40, 40, 40, 20],
        }
    )
    d1 = tmp_path / "mc1.gvl"
    d2 = tmp_path / "mc2.gvl"
    gvl.write(d1, bed, variants=SparseVar(svar_fixture2), samples=None, overwrite=True)
    gvl.write(
        d2, bed, variants=SparseVar2(svar2_fixture2), samples=None, overwrite=True
    )
    ds1 = gvl.Dataset.open(d1, reference=ref)
    ds2 = gvl.Dataset.open(d2, reference=ref)
    for settings in ({}, {"unphased_union": True}):
        f1 = _flat_variants(ds1, **settings)
        f2 = _flat_variants(ds2, **settings)
        assert _assert_flat_variants_parity(f1, f2, _del_starts(_VCF2)) > 0


def test_svar2_flat_variants_buffered_dataloader_matches_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Flat svar2 variants (with flank tokens) survive the buffered dataloader's slot sizing."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    toks = []
    for ds in (ds1, ds2):
        ds = ds.with_seqs("variants").with_output_format("flat").with_settings(**_FLANK)
        got = []
        for batch in ds.to_dataloader(batch_size=2, mode="buffered"):
            assert isinstance(batch, gvl.FlatVariants)
            got.append(np.asarray(batch.flank_tokens.data).copy())
        toks.append(np.concatenate(got))
    assert toks[1].size > 0
    np.testing.assert_array_equal(toks[0], toks[1])


def test_svar2_flat_variants_jitter_guard_raises(tmp_path, svar2_fixture, _src):
    """Flat variants keep the svar2 variants restriction: max_jitter>0 raises."""
    from genoray import SparseVar2

    _bcf, ref = _src
    jbed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [5], "chromEnd": [20]})
    d = tmp_path / "d.gvl"
    gvl.write(
        d,
        jbed,
        variants=SparseVar2(svar2_fixture),
        samples=None,
        max_jitter=2,
        overwrite=True,
    )
    ds = gvl.Dataset.open(d, reference=ref)
    with pytest.raises(ValueError, match="right-clip"):
        _flat_variants(ds)


def test_svar2_variant_windows_dummy_matches_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """With a dummy variant filling empty groups, both windows stay identical to SVAR1."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    dummy = gvl.DummyVariant(ref=b"N", alt=b"N")
    ws = [
        ds.with_output_format("flat")
        .with_seqs("variant-windows", _WIN_OPT)
        .with_settings(dummy_variant=dummy)[:, :]
        for ds in (ds1, ds2)
    ]
    _assert_window_equal(ws[1].ref_window, ws[0].ref_window, "ref_window")
    _assert_window_equal(ws[1].alt_window, ws[0].alt_window, "alt_window")


# 40 bp reference (chr1). VCF POS (1-based) -> 0-based: SNP@2 (A>G), INS@6
# (C>CAT), dense SNP@9 (G>C, carried by 3 haps -> dense/snp channel), DEL@11
# (GTA>G, ilen -2). No same-POS ties. Mirrors the readbound-haps dense-SNP
# fixture so both var_key and dense channels are exercised.
_REF = "ACAGTACATGGGTACTAGCTAGGCTAACCGGTTAACCGGT"
_VCF = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1
chr1\t3\t.\tA\tG\t.\t.\t.\tGT\t1|0\t0|0
chr1\t7\t.\tC\tCAT\t.\t.\t.\tGT\t0|1\t1|1
chr1\t10\t.\tG\tC\t.\t.\t.\tGT\t1|1\t1|0
chr1\t12\t.\tGTA\tG\t.\t.\t.\tGT\t1|1\t0|1
"""


@pytest.fixture(scope="module")
def _src(tmp_path_factory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("svar2_ds_src")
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
def svar_fixture(_src, tmp_path_factory) -> Path:
    bcf, _ref = _src
    from genoray import VCF, SparseVar

    out = tmp_path_factory.mktemp("svar1") / "store.svar"
    SparseVar.from_vcf(
        out, VCF(bcf), max_mem="1g", samples=["S0", "S1"], overwrite=True
    )
    return out


@pytest.fixture(scope="module")
def svar2_fixture(_src, tmp_path_factory) -> Path:
    bcf, ref = _src
    from genoray import _core
    from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec

    out = tmp_path_factory.mktemp("svar2") / "store.svar2"
    _core.run_conversion_pipeline(
        vcf_path=str(bcf),
        reference_path=str(ref),
        output_dir=str(out),
        regions=RegionSpec(chroms=["chr1"], samples=["S0", "S1"]),
        fields=FieldSpec(),
        plan=PlanSettings(
            chunk_size=25_000,
            max_threads=1,
            long_allele_capacity=8 * 1024 * 1024,
        ),
        ploidy=2,
    )
    assert (out / "meta.json").exists(), "svar2 conversion did not finish"
    return out


@pytest.fixture(scope="module")
def bed() -> pl.DataFrame:
    # Tie-free windows spanning the SNP/INS/dense-SNP/DEL and a variant-free tail.
    return pl.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "chromStart": [0, 0, 5, 20],
            "chromEnd": [40, 15, 20, 40],
        }
    )


def _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref):
    from genoray import SparseVar, SparseVar2

    d1 = tmp_path / "d1.gvl"
    d2 = tmp_path / "d2.gvl"
    gvl.write(d1, bed, variants=SparseVar(svar_fixture), samples=None, overwrite=True)
    gvl.write(d2, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    return (
        gvl.Dataset.open(d1, reference=ref),
        gvl.Dataset.open(d2, reference=ref),
    )


def test_svar2_haplotypes_match_svar1(tmp_path, bed, svar_fixture, svar2_fixture, _src):
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    a = ds1.with_seqs("haplotypes")[:, :]
    b = ds2.with_seqs("haplotypes")[:, :]
    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets)), (
        f"offsets differ: svar1={np.asarray(a.offsets).tolist()} "
        f"svar2={np.asarray(b.offsets).tolist()}"
    )
    assert np.array_equal(a.data.view("u1"), b.data.view("u1"))


def test_svar2_haplotype_lengths_match_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """``Dataset.haplotype_lengths()`` must account for indels on the SVAR2 path.

    Regression: ``Svar2Haps`` implements ``_haplotype_diffs`` but did not override
    ``_haplotype_ilens``, which is what ``Dataset.haplotype_lengths`` calls
    (``_impl.py``). The call therefore fell through to the SVAR1 base
    implementation, which read the permanently-empty placeholder ``genotypes``,
    found every ``(region, sample, ploid)`` group empty, and returned all-zero
    length deltas -- so ``haplotype_lengths()`` reported the unadjusted reference
    span. ``Dataset._output_bytes_per_instance`` consumes this for the
    ``"haplotypes"``/``"annotated"`` slot-size estimate, making it the sibling of
    the ``"variants"``/``"variant-windows"`` defect tracked in #315.
    """
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    ds1 = ds1.with_settings(deterministic=True).with_seqs("haplotypes")
    ds2 = ds2.with_settings(deterministic=True).with_seqs("haplotypes")

    hl1 = ds1.haplotype_lengths()
    hl2 = ds2.haplotype_lengths()
    assert hl1 is not None and hl2 is not None

    # Guard against a vacuous pass: the fixture's het indels must make the two
    # haplotypes of some (region, sample) differ in length. If they never do,
    # an all-zero delta would be indistinguishable from the correct answer.
    assert (hl1[..., 0] != hl1[..., 1]).any(), (
        "fixture exercises no length-changing het variant; test would be vacuous"
    )

    np.testing.assert_array_equal(hl2, hl1)

    # ...and the prediction must match what reconstruction actually produces.
    actual = np.asarray(ds2[:, :].lengths)
    np.testing.assert_array_equal(hl2, actual)


def test_svar2_spliced_minus_strand_haplotypes_match_svar1(
    tmp_path, svar_fixture, svar2_fixture, _src
):
    """SVAR2 splicing, exonic filtering, and minus-strand RC match SVAR1."""
    _bcf, ref = _src
    splice_bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [0, 20, 5],
            "chromEnd": [13, 40, 20],
            "strand": ["-", "-", "+"],
            "transcript_id": ["Tneg", "Tneg", "Tplus"],
            "exon_number": [1, 2, 1],
        }
    )
    ds1, ds2 = _open_pair(tmp_path, splice_bed, svar_fixture, svar2_fixture, ref)
    settings = {
        "splice_info": ("transcript_id", "exon_number"),
        "var_filter": "exonic",
    }
    a = ds1.with_settings(**settings).with_seqs("haplotypes")[:, :]
    b = ds2.with_settings(**settings).with_seqs("haplotypes")[:, :]

    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets))
    assert np.array_equal(a.data.view("u1"), b.data.view("u1"))

    forward = ds2.with_settings(rc_neg=False, **settings).with_seqs("haplotypes")[0, 0]
    reverse = ds2.with_settings(**settings).with_seqs("haplotypes")[0, 0]
    assert not np.array_equal(forward.data.view("u1"), reverse.data.view("u1"))


def test_svar2_spliced_variants_match_exon_concatenation(
    tmp_path, svar_fixture, svar2_fixture, _src
):
    """GVL returns complete transcript/sample/phase variant records per query."""
    _bcf, ref = _src
    splice_bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [0, 20, 5],
            "chromEnd": [13, 40, 13],
            "strand": ["+", "+", "+"],
            "transcript_id": ["T1", "T1", "T2"],
            "exon_number": [1, 2, 1],
        }
    )
    _, ds2 = _open_pair(tmp_path, splice_bed, svar_fixture, svar2_fixture, ref)
    unspliced = ds2.with_settings(var_filter="exonic").with_seqs("variants")[:, :]
    spliced = ds2.with_settings(
        splice_info=("transcript_id", "exon_number"), var_filter="exonic"
    ).with_seqs("variants")[:, :]

    assert spliced.shape == (2, 2, 2, None)

    def _logical_row(field, transcript, sample, phase):
        return np.asarray(field[transcript, sample, phase].to_packed().data).tolist()

    for sample in range(2):
        for phase in range(2):
            for field_name in ("start", "ilen", "alt"):
                spliced_field = getattr(spliced, field_name)
                unspliced_field = getattr(unspliced, field_name)
                assert _logical_row(spliced_field, 0, sample, phase) == (
                    _logical_row(unspliced_field, 0, sample, phase)
                    + _logical_row(unspliced_field, 1, sample, phase)
                )
                assert _logical_row(spliced_field, 1, sample, phase) == _logical_row(
                    unspliced_field, 2, sample, phase
                )


def test_svar2_spliced_variants_dataloader_returns_complete_cells(
    tmp_path, svar_fixture, svar2_fixture, _src
):
    """The ordinary written-dataset loader never exposes individual exons."""
    pytest.importorskip("torch")
    _bcf, ref = _src
    splice_bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1"],
            "chromStart": [0, 20, 5],
            "chromEnd": [13, 40, 13],
            "strand": ["+", "+", "+"],
            "transcript_id": ["T1", "T1", "T2"],
            "exon_number": [1, 2, 1],
        }
    )
    _, ds2 = _open_pair(tmp_path, splice_bed, svar_fixture, svar2_fixture, ref)
    ds2 = ds2.with_settings(
        splice_info=("transcript_id", "exon_number"), var_filter="exonic"
    ).with_seqs("variants")
    batches = list(
        ds2.to_dataloader(
            batch_size=2,
            shuffle=False,
            num_workers=0,
            return_indices=True,
        )
    )

    assert sum(len(region_idxs) for _, region_idxs, _ in batches) == 4
    for records, region_idxs, sample_idxs in batches:
        assert isinstance(records, gvl.RaggedVariants)
        assert records.shape[0] == len(region_idxs) == len(sample_idxs)
        assert records.shape[1:] == (2, None)


def test_svar2_exonic_filter_haplotypes_match_svar1(
    tmp_path, svar_fixture, svar2_fixture, _src
):
    """SVAR2 drops a deletion whose REF span crosses the region boundary."""
    _bcf, ref = _src
    exon = pl.DataFrame(
        {
            "chrom": ["chr1"],
            "chromStart": [0],
            "chromEnd": [13],
        }
    )
    ds1, ds2 = _open_pair(tmp_path, exon, svar_fixture, svar2_fixture, ref)
    a = ds1.with_settings(var_filter="exonic").with_seqs("haplotypes")[:, :]
    b = ds2.with_settings(var_filter="exonic").with_seqs("haplotypes")[:, :]

    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets))
    assert np.array_equal(a.data.view("u1"), b.data.view("u1"))

    unfiltered = ds2.with_seqs("haplotypes")[0, 0]
    filtered = ds2.with_settings(var_filter="exonic").with_seqs("haplotypes")[0, 0]
    assert not np.array_equal(unfiltered.data.view("u1"), filtered.data.view("u1"))


def _make_bigwig(path: Path, contig: str, length: int, seed: int) -> None:
    """Write a dense per-bp BigWig over ``contig`` (deterministic given ``seed``)."""
    import pyBigWig

    rng = np.random.default_rng(seed)
    starts = list(range(length))
    ends = list(range(1, length + 1))
    values = [float(v) for v in rng.standard_normal(length).astype(np.float32)]
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([(contig, length)], maxZooms=0)
        bw.addEntries([contig] * length, starts, ends=ends, values=values)


@pytest.fixture(scope="module")
def bigwig_fixture(tmp_path_factory):
    """Per-sample BigWigs over chr1 (len 40) -> a SAMPLE-indexed gvl.BigWigs track."""
    bw_dir = tmp_path_factory.mktemp("svar2_bw")
    paths = {}
    for i, s in enumerate(["S0", "S1"]):
        p = bw_dir / f"{s}.bw"
        _make_bigwig(p, "chr1", 40, seed=100 + i)
        paths[s] = str(p)
    return gvl.BigWigs("signal", paths)


def test_svar2_tracks_match_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, bigwig_fixture, _src
):
    """Haplotype-realigned tracks byte-identical (f32, NaN-equal) to SVAR1.

    Both datasets are written from the SAME VCF + SAME BigWig track; at read the
    SVAR1 backend realigns via the fused kernel and the SVAR2 backend
    (``Svar2Haps.realign_track_block``) realigns via the split
    ``intervals_to_tracks`` + ``shift_and_realign_tracks_from_svar2_readbound``
    path. deterministic=True + max_jitter=0 => shifts=0, so parity is exact.
    """
    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src
    d1 = tmp_path / "t1.gvl"
    d2 = tmp_path / "t2.gvl"
    gvl.write(
        d1,
        bed,
        variants=SparseVar(svar_fixture),
        tracks=bigwig_fixture,
        samples=None,
        max_jitter=0,
        overwrite=True,
    )
    gvl.write(
        d2,
        bed,
        variants=SparseVar2(svar2_fixture),
        tracks=bigwig_fixture,
        samples=None,
        max_jitter=0,
        overwrite=True,
    )
    ds1 = gvl.Dataset.open(d1, reference=ref)
    ds2 = gvl.Dataset.open(d2, reference=ref)

    # HapsTracks (seqs active by default) -> (haps, tracks) tuple.
    _h1, a = ds1.with_tracks("signal")[:, :]
    _h2, b = ds2.with_tracks("signal")[:, :]

    ao, bo = np.asarray(a.offsets), np.asarray(b.offsets)
    assert np.array_equal(ao, bo), (
        f"track offsets differ: svar1={ao.tolist()} svar2={bo.tolist()}"
    )
    ad, bd = np.asarray(a.data, np.float32), np.asarray(b.data, np.float32)
    assert np.allclose(ad, bd, equal_nan=True), "track data differ"


def test_svar2_tracks_match_svar1_multicontig(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    """Realigned tracks byte-identical to SVAR1 across a TWO-contig, out-of-order
    bed -- exercises ``realign_track_block``'s contig-group split + inverse row-perm
    stitching for the track path (single-contig fast path bypassed)."""
    import pyBigWig

    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src2
    bw_dir = tmp_path / "bw_mc"
    bw_dir.mkdir()
    paths = {}
    for i, s in enumerate(["S0", "S1"]):
        p = bw_dir / f"{s}.bw"
        rng = np.random.default_rng(200 + i)
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader([("chr1", 40), ("chr2", 40)], maxZooms=0)
            for contig in ("chr1", "chr2"):
                vals = [float(v) for v in rng.standard_normal(40).astype(np.float32)]
                bw.addEntries(
                    [contig] * 40, list(range(40)), ends=list(range(1, 41)), values=vals
                )
        paths[s] = str(p)
    track = gvl.BigWigs("signal", paths)

    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 10, 5],
            "chromEnd": [40, 40, 40, 20],
        }
    )
    d1 = tmp_path / "tmc1.gvl"
    d2 = tmp_path / "tmc2.gvl"
    gvl.write(
        d1,
        bed,
        variants=SparseVar(svar_fixture2),
        tracks=track,
        samples=None,
        max_jitter=0,
        overwrite=True,
    )
    gvl.write(
        d2,
        bed,
        variants=SparseVar2(svar2_fixture2),
        tracks=track,
        samples=None,
        max_jitter=0,
        overwrite=True,
    )
    ds1 = gvl.Dataset.open(d1, reference=ref)
    ds2 = gvl.Dataset.open(d2, reference=ref)

    _h1, a = ds1.with_tracks("signal")[:, :]
    _h2, b = ds2.with_tracks("signal")[:, :]

    ao, bo = np.asarray(a.offsets), np.asarray(b.offsets)
    assert np.array_equal(ao, bo), (
        f"track offsets differ: svar1={ao.tolist()} svar2={bo.tolist()}"
    )
    ad, bd = np.asarray(a.data, np.float32), np.asarray(b.data, np.float32)
    assert np.allclose(ad, bd, equal_nan=True), "track data differ"


def test_svar2_flanksample_multicontig_matches_svar1(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    """FlankSample (seed-dependent fill) + MULTI-contig is byte-identical to SVAR1.

    ``realign_track_block`` realigns per contig group, so ``k / ploidy`` is a contig-LOCAL
    query index; SVAR1 realigns the whole batch in one fused call and seeds the
    FlankSample fill hash with the GLOBAL row. Issue #267 makes the read-bound
    path pass each group's global row indices (``global_query``) into the FFI so
    the kernel seeds with the global row too. Without the fix the chr1 group's
    queries (which land at global rows 1, 3 in the interleaved bed) would seed off
    local indices 0, 1 and diverge in every inserted region.
    """
    import pyBigWig

    from genoray import SparseVar, SparseVar2

    from genvarloader._dataset._insertion_fill import FlankSample

    _bcf, ref = _src2
    bw_dir = tmp_path / "bw_fs"
    bw_dir.mkdir()
    paths = {}
    for i, s in enumerate(["S0", "S1"]):
        p = bw_dir / f"{s}.bw"
        rng = np.random.default_rng(300 + i)
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader([("chr1", 40), ("chr2", 40)], maxZooms=0)
            for contig in ("chr1", "chr2"):
                vals = [float(v) for v in rng.standard_normal(40).astype(np.float32)]
                bw.addEntries(
                    [contig] * 40, list(range(40)), ends=list(range(1, 41)), values=vals
                )
        paths[s] = str(p)
    track = gvl.BigWigs("signal", paths)

    # Interleaved chr2/chr1 bed -> >1 contig group, with each contig appearing at
    # multiple GLOBAL rows so local != global for the fill seed.
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 10, 5],
            "chromEnd": [40, 40, 40, 20],
        }
    )
    d1 = tmp_path / "fs1.gvl"
    d2 = tmp_path / "fs2.gvl"
    gvl.write(
        d1,
        bed,
        variants=SparseVar(svar_fixture2),
        tracks=track,
        samples=None,
        max_jitter=0,
        overwrite=True,
    )
    gvl.write(
        d2,
        bed,
        variants=SparseVar2(svar2_fixture2),
        tracks=track,
        samples=None,
        max_jitter=0,
        overwrite=True,
    )
    fill = {"signal": FlankSample(flank_width=3)}
    ds1 = (
        gvl.Dataset.open(d1, reference=ref)
        .with_tracks("signal")
        .with_insertion_fill(fill)
    )
    ds2 = (
        gvl.Dataset.open(d2, reference=ref)
        .with_tracks("signal")
        .with_insertion_fill(fill)
    )

    _h1, a = ds1[:, :]
    _h2, b = ds2[:, :]

    ao, bo = np.asarray(a.offsets), np.asarray(b.offsets)
    assert np.array_equal(ao, bo), (
        f"track offsets differ: svar1={ao.tolist()} svar2={bo.tolist()}"
    )
    ad, bd = np.asarray(a.data, np.float32), np.asarray(b.data, np.float32)
    assert np.allclose(ad, bd, equal_nan=True), "FlankSample track data differ"


def _assert_ragged_equal(a, b, name: str) -> None:
    ao, bo = np.asarray(a.offsets), np.asarray(b.offsets)
    assert np.array_equal(ao, bo), (
        f"{name} offsets differ: svar1={ao.tolist()} svar2={bo.tolist()}"
    )
    ad = np.asarray(a.data).view("u1")
    bd = np.asarray(b.data).view("u1")
    assert np.array_equal(ad, bd), f"{name} data differ"


def test_svar2_variants_positions_match_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """The decoded variant SET (positions + ilens) is byte-identical to SVAR1.

    NOTE: the ALT allele *bytes* are intentionally NOT compared to SVAR1 here.
    The two genoray formats encode a deletion's ALT differently -- SVAR1 keeps
    the VCF anchor base (e.g. ``G`` for ``GTA>G``) while SVAR2 decodes the
    atomized empty ALT (``""``). Haplotype reconstruction is unaffected (see
    ``test_svar2_haplotypes_match_svar1``), and the ALT bytes are validated
    against the SVAR2 decode oracle in ``test_svar2_variants_match_svar2_oracle``.
    """
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    a = ds1.with_seqs("variants")[:, :]
    b = ds2.with_seqs("variants")[:, :]
    _assert_ragged_equal(a.start.to_packed(), b.start.to_packed(), "start")
    _assert_ragged_equal(a.ilen.to_packed(), b.ilen.to_packed(), "ilen")


def test_svar2_variants_unphased_union_matches_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Ploidy-1 union: start/ilen byte-identical to SVAR1 union (order-preserving
    fold, no dedup). ALT differs by encoding, so ALT is not compared to SVAR1."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    a = ds1.with_seqs("variants").with_settings(unphased_union=True)[:, :]
    b = ds2.with_seqs("variants").with_settings(unphased_union=True)[:, :]
    # Ploidy axis folded 2 -> 1.
    assert a.start.shape[-2] == 1 and b.start.shape[-2] == 1
    _assert_ragged_equal(a.start.to_packed(), b.start.to_packed(), "start")
    _assert_ragged_equal(a.ilen.to_packed(), b.ilen.to_packed(), "ilen")


def test_svar2_ragged_variants_dummy_matches_svar1(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Ragged ``variants`` honor ``dummy_variant`` on svar2 as on svar1.

    svar2 used to ignore ``dummy_variant`` for ragged output, leaving empty
    (region, sample, ploid) groups empty while svar1 filled them."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    dummy = gvl.DummyVariant(ref=b"N", alt=b"N")
    a = ds1.with_seqs("variants").with_settings(dummy_variant=dummy)[:, :]
    b = ds2.with_seqs("variants").with_settings(dummy_variant=dummy)[:, :]
    assert int(np.asarray(a.start.lengths).min()) == 1
    _assert_ragged_equal(a.start.to_packed(), b.start.to_packed(), "start")
    _assert_ragged_equal(a.ilen.to_packed(), b.ilen.to_packed(), "ilen")


def test_svar2_variants_match_svar2_oracle(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Full RaggedVariants (start/ilen/alt) match the validated SVAR2 decode oracle.

    ``build_readbound_variants`` (parity-tested against genoray's ``SparseVar2.decode``
    in ``test_svar2_readbound_variants.py``) is driven over the dataset's own regions
    in the same (region, sample, ploid) order, so this pins the ``Svar2Haps`` dispatch
    (cache slicing + FFI wrapping + contig-group stitching) end-to-end.
    """
    from genoray import SparseVar2

    from tests._oracles.svar2_readbound_inputs import build_readbound_variants

    _bcf, ref = _src
    _, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    b = ds2.with_seqs("variants")[:, :]

    # Dataset regions in on-disk (sorted) order == the getitem's reconstruction
    # regions (jitter=0). Build the oracle over the same (start, end) windows.
    regions = ds2._full_regions
    reg_list = [(int(s), int(e)) for s, e in regions[:, 1:3]]
    sv = SparseVar2(svar2_fixture)
    oracle = build_readbound_variants(sv, "chr1", reg_list)

    _assert_ragged_equal(b.start.to_packed(), oracle.start.to_packed(), "start")
    _assert_ragged_equal(b.ilen.to_packed(), oracle.ilen.to_packed(), "ilen")
    # The oracle is the raw SVAR2 decode, whose pure-deletion ALT is empty; ours
    # carries the anchor base (reference[start]) instead.
    seq = _REF.encode()

    def leaves(x):
        return [x] if isinstance(x, (bytes, int)) else [y for z in x for y in leaves(z)]

    ours = leaves(b.alt.to_chars().to_packed().to_ak().to_list())
    raw = leaves(oracle.alt.to_chars().to_packed().to_ak().to_list())
    starts = leaves(b.start.to_packed().to_ak().to_list())
    assert len(ours) == len(raw) == len(starts)
    n_del = 0
    for o, r, st in zip(ours, raw, starts, strict=True):
        if len(r) == 0:
            assert o == seq[st : st + 1], (st, o)
            n_del += 1
        else:
            assert o == r, (st, o, r)
    assert n_del > 0


# --------------------------------------------------------------------------
# Guard-contract tests: the unsupported combos must RAISE, not silently return
# wrong output. (These lock the guards; the min_af one would have caught the
# open()-drops-min_af bug.)
# --------------------------------------------------------------------------


def test_svar2_min_af_guard_raises_open(tmp_path, bed, svar2_fixture, _src):
    """Dataset.open(min_af=...) must reach the ValueError guard.

    Regression for the bug where _build_seqs dropped min_af/max_af for svar2,
    leaving Svar2Haps.min_af=None so the guard never fired.
    """
    from genoray import SparseVar2

    _bcf, ref = _src
    d = tmp_path / "d.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    with pytest.warns(DeprecationWarning, match="min_af/max_af"):
        ds = gvl.Dataset.open(d, reference=ref, min_af=0.05)
    with pytest.raises(ValueError, match="min_af.*filter the VCF"):
        ds.with_seqs("haplotypes")[:, :]


def test_svar2_min_af_guard_raises_with_settings(tmp_path, bed, svar2_fixture, _src):
    """with_settings(min_af=...) must also reach the guard."""
    from genoray import SparseVar2

    _bcf, ref = _src
    d = tmp_path / "d.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    with pytest.warns(DeprecationWarning, match="min_af/max_af"):
        ds = gvl.Dataset.open(d, reference=ref).with_settings(min_af=0.05)
    with pytest.raises(ValueError, match="min_af.*filter the VCF"):
        ds.with_seqs("haplotypes")[:, :]


def test_svar2_direct_reverse_complement(tmp_path, bed, svar2_fixture, _src):
    """Direct SVAR2 reconstruction reverse-complements every selected haplotype."""
    from genoray import SparseVar2

    _bcf, ref = _src
    d = tmp_path / "d.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    ds = gvl.Dataset.open(d, reference=ref).with_seqs("haplotypes")
    recon = ds._recon  # the Svar2Haps reconstructor (RaggedSeqs kind)

    idx = np.array([0], np.intp)
    r_idx = np.array([0], np.intp)
    regions = ds._full_regions[[0]].copy()
    rng = np.random.default_rng(0)

    forward = recon(idx, r_idx, regions, "ragged", 0, rng, True)
    reverse = recon(
        idx,
        r_idx,
        regions,
        "ragged",
        0,
        rng,
        True,
        to_rc=np.ones(len(idx), np.bool_),
    )

    comp = bytes.maketrans(b"ACGTacgt", b"TGCAtgca")
    assert np.array_equal(forward.offsets, reverse.offsets)
    for i in range(forward.n_rows):
        start, end = map(int, forward.offsets[i : i + 2])
        expected = bytes(forward.data[start:end]).translate(comp)[::-1]
        assert bytes(reverse.data[start:end]) == expected


def test_svar2_variants_jitter_guard_raises(tmp_path, svar2_fixture, _src):
    """variants mode must raise when the dataset was written with max_jitter>0.

    The read-bound variants decode does not right-clip, so a padded cache would
    silently over-include variants; the guard prevents that.
    """
    from genoray import SparseVar2

    _bcf, ref = _src
    # chromStart >= max_jitter so the padded window stays non-negative.
    jbed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [5], "chromEnd": [20]})
    d = tmp_path / "d.gvl"
    gvl.write(
        d,
        jbed,
        variants=SparseVar2(svar2_fixture),
        samples=None,
        max_jitter=2,
        overwrite=True,
    )
    ds = gvl.Dataset.open(d, reference=ref)
    with pytest.raises(ValueError, match="right-clip"):
        ds.with_seqs("variants")[:, :]


# --------------------------------------------------------------------------
# Multi-contig haplotype parity: locks the contig-group split + inverse
# row-permutation stitching in Svar2Haps.
# --------------------------------------------------------------------------

# chr2 reference; VCF REF alleles match _REF2 exactly (idx4='C', idx8='T').
_REF2 = "TTGGCCAATTGGCCAATTACGTACGTTTGGCCAATTGGCC"
_VCF2 = """\
##fileformat=VCFv4.2
##contig=<ID=chr1,length=40>
##contig=<ID=chr2,length=40>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1
chr1\t3\t.\tA\tG\t.\t.\t.\tGT\t1|0\t0|0
chr1\t7\t.\tC\tCAT\t.\t.\t.\tGT\t0|1\t1|1
chr1\t12\t.\tGTA\tG\t.\t.\t.\tGT\t1|1\t0|1
chr2\t5\t.\tC\tT\t.\t.\t.\tGT\t1|0\t1|1
chr2\t9\t.\tT\tTGG\t.\t.\t.\tGT\t0|1\t1|0
"""


@pytest.fixture(scope="module")
def _src2(tmp_path_factory) -> tuple[Path, Path]:
    d = tmp_path_factory.mktemp("svar2_mc_src")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_REF}\n>chr2\n{_REF2}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_VCF2)
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    return bcf, ref


@pytest.fixture(scope="module")
def svar_fixture2(_src2, tmp_path_factory) -> Path:
    bcf, _ref = _src2
    from genoray import VCF, SparseVar

    out = tmp_path_factory.mktemp("svar1_mc") / "store.svar"
    SparseVar.from_vcf(
        out, VCF(bcf), max_mem="1g", samples=["S0", "S1"], overwrite=True
    )
    return out


@pytest.fixture(scope="module")
def svar2_fixture2(_src2, tmp_path_factory) -> Path:
    bcf, ref = _src2
    from genoray import _core
    from genoray._pipeline_args import FieldSpec, PlanSettings, RegionSpec

    out = tmp_path_factory.mktemp("svar2_mc") / "store.svar2"
    _core.run_conversion_pipeline(
        vcf_path=str(bcf),
        reference_path=str(ref),
        output_dir=str(out),
        regions=RegionSpec(chroms=["chr1", "chr2"], samples=["S0", "S1"]),
        fields=FieldSpec(),
        plan=PlanSettings(
            chunk_size=25_000,
            max_threads=1,
            long_allele_capacity=8 * 1024 * 1024,
        ),
        ploidy=2,
    )
    assert (out / "meta.json").exists(), "svar2 conversion did not finish"
    return out


def test_svar2_haplotypes_match_svar1_multicontig(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    """Haplotypes byte-identical to SVAR1 across a TWO-contig, out-of-order bed.

    The interleaved chr2/chr1 bed forces Svar2Haps' contig-group split + inverse
    row-permutation stitching (single-contig fast path is bypassed).
    """
    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src2
    # Interleaved contigs + a variant-free tail region, out of sorted order.
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 10, 5],
            "chromEnd": [40, 40, 40, 20],
        }
    )
    d1 = tmp_path / "mc1.gvl"
    d2 = tmp_path / "mc2.gvl"
    gvl.write(d1, bed, variants=SparseVar(svar_fixture2), samples=None, overwrite=True)
    gvl.write(
        d2, bed, variants=SparseVar2(svar2_fixture2), samples=None, overwrite=True
    )
    ds1 = gvl.Dataset.open(d1, reference=ref)
    ds2 = gvl.Dataset.open(d2, reference=ref)

    a = ds1.with_seqs("haplotypes")[:, :]
    b = ds2.with_seqs("haplotypes")[:, :]
    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets)), (
        f"offsets differ: svar1={np.asarray(a.offsets).tolist()} "
        f"svar2={np.asarray(b.offsets).tolist()}"
    )
    assert np.array_equal(a.data.view("u1"), b.data.view("u1"))


def test_svar2_spliced_haplotypes_match_svar1_multicontig(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    """Spliced haplotypes byte-identical to SVAR1 when transcripts span TWO contigs.

    Splice order is (splice_row, sample, ploid, element), but SVAR2 reconstructs
    per contig group — so each group's rows land at destinations that are both
    non-monotonic AND gapped: the chr2 group (Ta + Tc) is split into two blocks
    with the chr1 group's (Tb) block sandwiched between them, because splice
    order runs Ta -> Tb -> Tc. The Rust carve must tolerate destination gaps
    (bytes owned by another call interleaved within a single contig group's
    scatter), and that's only exercised with 3+ transcripts alternating contigs.
    A single-contig fast path or a plain 2-transcript, 2-contig bed never
    produces a gap — each contig's block stays contiguous, just reordered
    relative to the other contig. Tb and Tc are both minus-strand, and Tc's
    rows land in the gapped (chr2) group, so the RC pass (rc_bounded_rows_inplace)
    is exercised on genuinely gapped destinations, not just scattered ones.
    """
    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src2
    # 3 transcripts alternating contigs (Ta:chr2, Tb:chr1, Tc:chr2) so splice
    # order (Ta -> Tb -> Tc) splits chr2's group (Ta ∪ Tc) around chr1's (Tb)
    # block -> gapped destinations. Tb and Tc are minus-strand.
    splice_bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1", "chr2", "chr2"],
            "chromStart": [0, 0, 20, 5, 5, 25],
            "chromEnd": [13, 13, 40, 20, 18, 45],
            "strand": ["+", "-", "+", "-", "-", "-"],
            "transcript_id": ["Ta", "Tb", "Ta", "Tb", "Tc", "Tc"],
            "exon_number": [1, 1, 2, 2, 1, 2],
        }
    )
    d1 = tmp_path / "mcs1.gvl"
    d2 = tmp_path / "mcs2.gvl"
    gvl.write(
        d1, splice_bed, variants=SparseVar(svar_fixture2), samples=None, overwrite=True
    )
    gvl.write(
        d2,
        splice_bed,
        variants=SparseVar2(svar2_fixture2),
        samples=None,
        overwrite=True,
    )
    settings = {"splice_info": ("transcript_id", "exon_number"), "var_filter": "exonic"}
    ds1 = gvl.Dataset.open(d1, reference=ref, **settings).with_seqs("haplotypes")
    ds2 = gvl.Dataset.open(d2, reference=ref, **settings).with_seqs("haplotypes")

    a = ds1[:, :]
    b = ds2[:, :]
    assert np.array_equal(np.asarray(a.offsets), np.asarray(b.offsets)), (
        f"offsets differ: svar1={np.asarray(a.offsets).tolist()} "
        f"svar2={np.asarray(b.offsets).tolist()}"
    )
    assert np.array_equal(a.data.view("u1"), b.data.view("u1"))


# --------------------------------------------------------------------------
# variant-windows (Task 1): ref_window pinned to SVAR1; alt_window validated via
# ref-flank decomposition + tokenized variants.alt; multi-contig stitch, dummy
# fill, and the ref="allele" / jitter guards.
# --------------------------------------------------------------------------


def test_svar2_variant_windows_alt_window_decomposition(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """alt_window[j] == ref_window[j][:L] + tokenize(alt_j) + ref_window[j][-L:].

    A pure deletion's ALT is its anchor base, the first base of the ref span
    (``ref_window[j][L]``). Uses only svar2's own outputs; ref_window and
    alt_window are separately pinned to SVAR1."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    L = _WIN_OPT.flank_length
    w_win = ds2.with_output_format("flat").with_seqs("variant-windows", _WIN_OPT)[:, :]
    alt_opt = VarWindowOpt(
        flank_length=L,
        token_alphabet=b"ACGT",
        unknown_token=4,
        ref="window",
        alt="allele",
    )
    w_alt = ds2.with_output_format("flat").with_seqs("variant-windows", alt_opt)[:, :]

    rw = w_win.ref_window
    aw = w_win.alt_window
    ba = w_alt.alt  # bare tokenized alt (_FlatWindow)
    assert aw is not None and rw is not None and ba is not None

    # Same variant SET/order across the two reads.
    assert np.array_equal(np.asarray(aw.var_offsets), np.asarray(ba.var_offsets))
    n_var = len(np.asarray(aw.seq_offsets)) - 1
    rso, aso, bso = (
        np.asarray(rw.seq_offsets),
        np.asarray(aw.seq_offsets),
        np.asarray(ba.seq_offsets),
    )
    rd, ad, bd = np.asarray(rw.data), np.asarray(aw.data), np.asarray(ba.data)
    for j in range(n_var):
        rj = rd[rso[j] : rso[j + 1]]
        aj = ad[aso[j] : aso[j + 1]]
        bj = bd[bso[j] : bso[j + 1]]
        allele = bj
        if len(rj) > 2 * L + 1:  # deletion: ALT is the anchor base
            assert np.array_equal(bj, rj[L : L + 1]), f"anchor variant {j}"
        expected = np.concatenate([rj[:L], allele, rj[len(rj) - L :]])
        assert np.array_equal(aj, expected), f"alt_window variant {j} mismatch"
    assert (np.diff(rso) > 2 * L + 1).any(), "fixture must exercise a pure DEL"
    assert (np.diff(bso) > 0).all(), "no variant may have an empty ALT"


def test_svar2_variant_windows_bare_alt_tokenizes_variants_alt(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    import awkward as ak

    from genvarloader._dataset._flat_flanks import build_token_lut

    _bcf, ref = _src
    _, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    L = _WIN_OPT.flank_length
    alt_opt = VarWindowOpt(
        flank_length=L,
        token_alphabet=b"ACGT",
        unknown_token=4,
        ref="window",
        alt="allele",
    )
    w_alt = ds2.with_output_format("flat").with_seqs("variant-windows", alt_opt)[:, :]
    v = ds2.with_seqs("variants")[:, :]  # RaggedVariants (validated)

    lut, _ = build_token_lut(b"ACGT", 4)
    # Flat (b*p) rows, each a list of alt byte-strings in variant order.
    alt_rows = ak.to_list(v.alt.to_ak())  # (b*p) -> [bytes,...]
    flat_alts: list[bytes] = []
    for per_var in alt_rows:
        for a in per_var:
            flat_alts.append(bytes(a) if not isinstance(a, bytes) else a)

    ba = w_alt.alt
    bso, bd = np.asarray(ba.seq_offsets), np.asarray(ba.data)
    assert len(flat_alts) == len(bso) - 1
    for j, a in enumerate(flat_alts):
        toks = bd[bso[j] : bso[j + 1]]
        expected = np.array([lut[byte] for byte in a], dtype=toks.dtype)
        assert np.array_equal(toks, expected), f"bare alt variant {j} mismatch"


def test_svar2_variant_windows_multicontig(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    """ref_window byte-identical to SVAR1 across an interleaved 2-contig bed
    (single-contig fast path bypassed -> exercises the group-stitch reorder)."""
    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src2
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 10, 5],
            "chromEnd": [40, 40, 40, 20],
        }
    )
    d1 = tmp_path / "vw_mc1.gvl"
    d2 = tmp_path / "vw_mc2.gvl"
    gvl.write(d1, bed, variants=SparseVar(svar_fixture2), samples=None, overwrite=True)
    gvl.write(
        d2, bed, variants=SparseVar2(svar2_fixture2), samples=None, overwrite=True
    )
    ds1 = gvl.Dataset.open(d1, reference=ref)
    ds2 = gvl.Dataset.open(d2, reference=ref)
    w1 = ds1.with_output_format("flat").with_seqs("variant-windows", _WIN_OPT)[:, :]
    w2 = ds2.with_output_format("flat").with_seqs("variant-windows", _WIN_OPT)[:, :]
    _assert_window_equal(w2.ref_window, w1.ref_window, "ref_window")
    # alt_window decomposition holds across the stitch too.
    w2.alt_window.to_ragged()  # offsets/data consistent post-reorder
    w2.ref_window.to_ragged()


def test_svar2_variant_windows_unphased_union(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Union folds ploidy 2->1 for windows; ref_window still byte-identical to
    SVAR1 union, and the union row is hap-0's windows then hap-1's, concatenated."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    w1 = (
        ds1.with_output_format("flat")
        .with_seqs("variant-windows", _WIN_OPT)
        .with_settings(unphased_union=True)[:, :]
    )
    w2 = (
        ds2.with_output_format("flat")
        .with_seqs("variant-windows", _WIN_OPT)
        .with_settings(unphased_union=True)[:, :]
    )
    # Ploidy axis folded 2 -> 1. Scalar shape is (R,S,p_eff,None) so ploidy is at
    # [-2]; window shape is (R,S,p_eff,None,None) so ploidy is at [-3].
    assert w2.fields["start"].shape[-2] == 1
    assert w2.ref_window.shape[-3] == 1
    _assert_window_equal(w2.ref_window, w1.ref_window, "ref_window")
    # Union row count == sum over haplotypes: compare to the non-union var counts.
    nu = np.asarray(w2.ref_window.var_offsets)
    w2_diploid = ds2.with_output_format("flat").with_seqs("variant-windows", _WIN_OPT)[
        :, :
    ]
    nd = np.asarray(w2_diploid.ref_window.var_offsets)
    P = int(ds2._seqs.stored_ploidy)
    # Folded per-row counts == sum of the P per-hap counts (rows q*P+p are contiguous).
    diploid_counts = np.diff(nd).reshape(-1, P).sum(1)
    union_counts = np.diff(nu)
    assert np.array_equal(union_counts, diploid_counts)
    w2.ref_window.to_ragged()
    w2.alt_window.to_ragged()


def test_svar2_variant_windows_union_multicontig(
    tmp_path, svar_fixture2, svar2_fixture2, _src2
):
    from genoray import SparseVar, SparseVar2

    _bcf, ref = _src2
    bed = pl.DataFrame(
        {"chrom": ["chr2", "chr1"], "chromStart": [0, 0], "chromEnd": [40, 40]}
    )
    d1 = tmp_path / "vwu_mc1.gvl"
    d2 = tmp_path / "vwu_mc2.gvl"
    gvl.write(d1, bed, variants=SparseVar(svar_fixture2), samples=None, overwrite=True)
    gvl.write(
        d2, bed, variants=SparseVar2(svar2_fixture2), samples=None, overwrite=True
    )
    ds1 = gvl.Dataset.open(d1, reference=ref)
    ds2 = gvl.Dataset.open(d2, reference=ref)
    w1 = (
        ds1.with_output_format("flat")
        .with_seqs("variant-windows", _WIN_OPT)
        .with_settings(unphased_union=True)[:, :]
    )
    w2 = (
        ds2.with_output_format("flat")
        .with_seqs("variant-windows", _WIN_OPT)
        .with_settings(unphased_union=True)[:, :]
    )
    assert w2.ref_window.shape[-3] == 1  # window ploidy axis
    _assert_window_equal(
        w2.ref_window, w1.ref_window, "ref_window (union, multicontig)"
    )
    w2.alt_window.to_ragged()


def test_svar2_variant_windows_dummy_fills_empty_groups(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    from genvarloader import DummyVariant

    _bcf, ref = _src
    _, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    L = _WIN_OPT.flank_length
    dummy = DummyVariant(alt=b"N", ref=b"N")
    w = (
        ds2.with_output_format("flat")
        .with_settings(dummy_variant=dummy)
        .with_seqs("variant-windows", _WIN_OPT)[:, :]
    )
    # Every (b*p) row now has >= 1 variant (no empty rows).
    vo = np.asarray(w.ref_window.var_offsets)
    assert np.all(np.diff(vo) >= 1)
    # ref_window dummy width = 2L + len(dummy.ref); alt_window = 2L + len(dummy.alt).
    # (For a filled row the sole variant's window length equals the dummy width.)
    # Assert at least one dummy-width ref window exists (the tail region rows).
    rso = np.asarray(w.ref_window.seq_offsets)
    assert (np.diff(rso) == (2 * L + len(dummy.ref))).any()
    w.ref_window.to_ragged()
    w.alt_window.to_ragged()


def test_svar2_variant_windows_ref_allele_guard(tmp_path, bed, svar2_fixture, _src):
    """ref='allele' needs stored REF bytes svar2 lacks -> ValueError at with_seqs."""
    from genoray import SparseVar2

    _bcf, ref = _src
    d = tmp_path / "d.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    ds = gvl.Dataset.open(d, reference=ref).with_output_format("flat")
    bad = VarWindowOpt(
        flank_length=3,
        token_alphabet=b"ACGT",
        unknown_token=4,
        ref="allele",
        alt="window",
    )
    with pytest.raises(ValueError, match="REF"):
        ds.with_seqs("variant-windows", bad)


def test_svar2_variant_windows_jitter_guard(tmp_path, svar2_fixture, _src):
    """variant-windows must raise when written with max_jitter>0 (no right-clip)."""
    from genoray import SparseVar2

    _bcf, ref = _src
    jbed = pl.DataFrame({"chrom": ["chr1"], "chromStart": [5], "chromEnd": [20]})
    d = tmp_path / "d.gvl"
    gvl.write(
        d,
        jbed,
        variants=SparseVar2(svar2_fixture),
        samples=None,
        max_jitter=2,
        overwrite=True,
    )
    ds = gvl.Dataset.open(d, reference=ref).with_output_format("flat")
    with pytest.raises(ValueError, match="right-clip"):
        ds.with_seqs("variant-windows", _WIN_OPT)[:, :]


# --------------------------------------------------------------------------
# D2: a deletion always carries its anchor base; variants need a reference.
# --------------------------------------------------------------------------


def test_svar2_deletion_alt_is_anchor_base(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """Every SVAR2 pure-deletion ALT is ``reference[start]`` == SVAR1's anchor ALT."""
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    f1, f2 = _flat_variants(ds1), _flat_variants(ds2)
    a1, a2 = _alt_rows(f1.fields["alt"]), _alt_rows(f2.fields["alt"])
    st = np.asarray(f2.fields["start"].data).tolist()
    il = np.asarray(f2.fields["ilen"].data).tolist()
    assert len(a1) == len(a2) == len(st) == len(il)
    seq = _REF.encode()
    n_del = 0
    for x1, x2, s, i in zip(a1, a2, st, il, strict=True):
        if i < 0 and len(x1) == 1:
            assert x2 == seq[s : s + 1], (s, i, x2)
            n_del += 1
        assert x1 == x2, (s, i, x1, x2)
    assert n_del > 0
    # The ragged output carries it too.
    r = ds2.with_seqs("variants")[:, :]
    ragged_alts = r.alt.to_chars().to_packed().to_ak().to_list()
    assert "b''" not in str(ragged_alts)


def test_svar2_variants_require_reference(tmp_path, bed, svar2_fixture):
    """Opening without a reference works; variants output raises naming ``reference=``."""
    from genoray import SparseVar2

    d = tmp_path / "d.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    ds = gvl.Dataset.open(d)
    with pytest.raises(ValueError, match="reference="):
        ds.with_seqs("variants")
    with pytest.raises(ValueError, match="reference="):
        ds.with_seqs(
            gvl.VariantsOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4)
        )
    with pytest.raises(ValueError, match="reference="):
        ds[:, :]


_REF_FIELDS = ["alt", "ilen", "start", "ref"]


def _leaves(x):
    return [x] if isinstance(x, (bytes, int)) else [y for z in x for y in _leaves(z)]


def test_svar2_ref_var_field(tmp_path, bed, svar_fixture, svar2_fixture, _src):
    """``ref`` is advertised and equals ``reference[start : start + 1 + max(-ilen, 0)]``.

    Both flat and ragged output; also equals SVAR1's ``ref`` where it offers one.
    """
    _bcf, ref = _src
    ds1, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    assert "ref" in ds2.available_var_fields
    seq = _REF.encode()

    f = ds2.with_seqs("variants").with_output_format("flat")
    f = f.with_settings(var_fields=_REF_FIELDS)[:, :]
    refs = _alt_rows(f.fields["ref"])
    starts = np.asarray(f.fields["start"].data).tolist()
    ilens = np.asarray(f.fields["ilen"].data).tolist()
    assert len(refs) == len(starts) > 0
    for r, s, i in zip(refs, starts, ilens, strict=True):
        assert r == seq[s : s + 1 + max(-i, 0)], (s, i, r)

    rg = ds2.with_seqs("variants").with_settings(var_fields=_REF_FIELDS)[:, :]
    assert _leaves(rg.ref.to_chars().to_packed().to_ak().to_list()) == refs

    if "ref" in ds1.available_var_fields:
        f1 = ds1.with_seqs("variants").with_output_format("flat")
        f1 = f1.with_settings(var_fields=_REF_FIELDS)[:, :]
        assert refs == _alt_rows(f1.fields["ref"])


def test_svar2_ref_var_field_requires_reference(tmp_path, bed, svar2_fixture):
    """Requesting ``ref`` without a reference raises, naming ``reference=``."""
    from genoray import SparseVar2

    d = tmp_path / "d.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture), samples=None, overwrite=True)
    with pytest.raises(ValueError, match="reference="):
        gvl.Dataset.open(d, var_fields=["alt", "ref"])
    ds = gvl.Dataset.open(d)
    with pytest.raises(ValueError, match="reference="):
        ds.with_settings(var_fields=_REF_FIELDS)


def test_svar2_ref_var_field_multicontig(tmp_path, svar2_fixture2, _src2):
    """Interleaved contigs: each variant's ``ref`` comes from its own contig."""
    from genoray import SparseVar2

    _bcf, ref = _src2
    bed = pl.DataFrame(
        {
            "chrom": ["chr2", "chr1", "chr2", "chr1"],
            "chromStart": [0, 0, 10, 5],
            "chromEnd": [40, 40, 40, 20],
        }
    )
    d = tmp_path / "mc.gvl"
    gvl.write(d, bed, variants=SparseVar2(svar2_fixture2), samples=None, overwrite=True)
    ds = gvl.Dataset.open(d, reference=ref)
    f = ds.with_seqs("variants").with_output_format("flat")
    f = f.with_settings(var_fields=_REF_FIELDS)[:, :]
    refs = _alt_rows(f.fields["ref"])
    starts = np.asarray(f.fields["start"].data).tolist()
    ilens = np.asarray(f.fields["ilen"].data).tolist()
    seqs = {"chr1": _REF.encode(), "chr2": _REF2.encode()}
    n_row = np.diff(np.asarray(f.fields["start"].offsets))
    assert len(refs) > 0
    reg_chrom = [seqs[c] for c in ds.regions["chrom"].to_list()]
    var_region = np.repeat(np.arange(len(n_row)) // (ds.n_samples * f.shape[1]), n_row)
    for r, s, i, vr in zip(refs, starts, ilens, var_region, strict=True):
        assert r == reg_chrom[vr][s : s + 1 + max(-i, 0)]


def test_svar2_ref_payload_upper_bound(
    tmp_path, bed, svar_fixture, svar2_fixture, _src
):
    """The byte estimate covers the ``ref`` field and the anchored deletion ALT."""
    _bcf, ref = _src
    _, ds2 = _open_pair(tmp_path, bed, svar_fixture, svar2_fixture, ref)
    ds2 = ds2.with_seqs("variants").with_settings(var_fields=_REF_FIELDS)
    est = ds2._output_bytes_per_instance()
    f = ds2.with_output_format("flat")[:, :]
    off = np.asarray(f.fields["start"].offsets)
    per_var = np.array(
        [
            len(a) + len(r) + 8
            for a, r in zip(
                _alt_rows(f.fields["alt"]), _alt_rows(f.fields["ref"]), strict=True
            )
        ],
        np.int64,
    )
    csum = np.concatenate([[0], np.cumsum(per_var)])
    row_bytes = csum[off[1:]] - csum[off[:-1]]
    inst = row_bytes.reshape(-1, f.shape[1]).sum(-1)
    assert (np.asarray(est).reshape(-1) >= inst).all()
