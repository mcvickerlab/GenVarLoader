"""SVAR3 ``"variants"`` output (``alt``/``ilen``/``start``/``ref``).

The oracle is SVAR1: the parity BED written through a ``.svar`` store and read
with ``with_seqs("variants")``. The SVAR3 side is the same data converted to a
``.svar3`` store, read written (``Dataset.open``) and write-free
(``Dataset.from_svar3``). Records are compared per ``(region, sample, ploid)``,
by sample name.

genoray's converters always store diploid data (a haploid or triploid VCF
still yields a ploidy-2 store), so ploidy is not parametrized here.
"""

from __future__ import annotations

import subprocess
import sys
from itertools import product
from pathlib import Path

import awkward as ak
import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from genvarloader._dataset._rag_variants import RaggedVariants
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _MAX_JITTER, _REF

# The parity module's fixtures (the source BCF/FASTA, the stores, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written

_ROOT = Path(__file__).parents[2]
_PLOIDY = 2
_FIELDS = {
    "no_ref": ["alt", "ilen", "start"],
    "ref": ["alt", "ilen", "start", "ref"],
}

# cell -> one list of records per ploid; a record is a tuple of field values
# in the output's field order.
Records = dict[tuple[int, str], list[list[tuple]]]


def _svar1(written, ref):
    return gvl.Dataset.open(written[0], reference=ref)


def _svar3(which: str, written, stores, ref, **kw):
    if which == "written":
        ds = gvl.Dataset.open(written[1], reference=ref)
        if "samples" in kw:
            ds = ds.subset_to(samples=kw.pop("samples"))
        return ds.with_settings(**kw) if kw else ds
    jitter = kw.pop("jitter", 0)
    return gvl.Dataset.from_svar3(
        stores[1], _BED, reference=ref, max_jitter=_MAX_JITTER, jitter=jitter, **kw
    )


def _variants(ds, var_fields, rc_neg=True, flat=False):
    ds = ds.with_seqs("variants").with_settings(var_fields=var_fields, rc_neg=rc_neg)
    return ds.with_output_format("flat") if flat else ds


def _rows(x: list) -> list[list]:
    """Flatten nested lists down to the innermost (per-ploid) lists of values."""
    if all(not isinstance(e, list) for e in x):
        return [x]
    return [row for e in x for row in _rows(e)]


def _to_lists(v) -> tuple[list[str], dict[str, list[list]]]:
    """Field names, and per field one list of values per ``(query, ploid)`` row."""
    if not isinstance(v, RaggedVariants):
        v = v.to_ragged()
    names = list(v.fields)
    return names, {k: _rows(ak.to_list(v[k].to_ak())) for k in names}


def _cell(names: list[str], cols: dict[str, list[list]], i: int) -> list[list[tuple]]:
    """Query ``i``'s records: one list of record tuples per ploid."""
    P = _PLOIDY
    return [list(zip(*(cols[k][i * P + p] for k in names))) for p in range(P)]


def _records(ds, flat: bool) -> tuple[list[str], Records]:
    """Every ``(region, sample)`` cell's records, read as one batch (``flat``) or per cell."""
    samples = ds.samples
    out: Records = {}
    if flat:
        names, cols = _to_lists(ds[:, :])
        assert len(cols["alt"]) == ds.n_regions * len(samples) * _PLOIDY
        for i, key in enumerate(product(range(ds.n_regions), samples)):
            out[key] = _cell(names, cols, i)
        return names, out
    names = []
    for r, s in product(range(ds.n_regions), samples):
        names, cols = _to_lists(ds[r, s])
        assert len(cols["alt"]) == _PLOIDY
        out[(r, s)] = _cell(names, cols, 0)
    return names, out


@pytest.mark.parametrize("flat", [False, True], ids=["ragged", "flat"])
@pytest.mark.parametrize("fields", list(_FIELDS), ids=list(_FIELDS))
@pytest.mark.parametrize("rc_neg", [True, False], ids=["rc", "no_rc"])
@pytest.mark.parametrize("which", ["written", "from_svar3"])
def test_svar3_variants_match_svar1(written, stores, src, which, rc_neg, fields, flat):
    _, ref = src
    var_fields = _FIELDS[fields]
    n1, want = _records(_variants(_svar1(written, ref), var_fields, rc_neg, flat), flat)
    n3, got = _records(
        _variants(_svar3(which, written, stores, ref), var_fields, rc_neg, flat), flat
    )
    assert n3 == n1
    assert set(got) == set(want)
    assert any(any(p) for c in want.values() for p in c), "fixture has no calls"
    for key in want:
        assert got[key] == want[key], key


def test_svar3_variants_written_equals_from_svar3(written, stores, src):
    _, ref = src
    var_fields = _FIELDS["ref"]
    for flat in (False, True):
        a = _records(
            _variants(_svar3("written", written, stores, ref), var_fields, flat=flat),
            flat,
        )
        b = _records(
            _variants(
                _svar3("from_svar3", written, stores, ref), var_fields, flat=flat
            ),
            flat,
        )
        assert a == b


@pytest.mark.parametrize("which", ["written", "from_svar3"])
def test_svar3_variants_subset_invariant(written, stores, src, which):
    """A cell's records do not depend on the batch, the sample subset or jitter."""
    _, ref = src
    var_fields = _FIELDS["ref"]
    views = [
        _svar3(which, written, stores, ref, samples=["S1"]),
        _svar3(which, written, stores, ref, samples=["S2", "S1"]),
        _svar3(which, written, stores, ref, jitter=0),
        _svar3(which, written, stores, ref, jitter=_MAX_JITTER),
    ]
    want = None
    for ds in views:
        ds = _variants(ds, var_fields)
        for flat in (False, True):
            _, recs = _records(ds.with_output_format("flat") if flat else ds, flat=flat)
            got = {r: recs[(r, "S1")] for r in range(ds.n_regions)}
            if want is None:
                want = got
            assert got == want


def test_svar3_reference_required(written, stores, src):
    _, ref = src
    p1, p3 = written
    _, svar3 = stores
    # from_svar3: reference is a required argument.
    with pytest.raises(TypeError, match="reference"):
        gvl.Dataset.from_svar3(svar3, _BED)  # type: ignore[call-arg]

    # A written .svar3 dataset opens without a reference, but every sequence
    # output (variants included) needs one.
    ds = gvl.Dataset.open(p3)
    assert "ref" in ds.available_var_fields
    with pytest.raises(ValueError, match="reference="):
        ds.with_seqs("variants")
    with pytest.raises(ValueError, match="reference="):
        ds.with_seqs(
            gvl.VariantsOpt(flank_length=2, token_alphabet=b"ACGT", unknown_token=4)
        )
    with pytest.raises(ValueError, match="reference="):
        ds[0, 0]

    # Every pure deletion carries its anchor base, as SVAR1 stores it (equality
    # with SVAR1 is test_svar3_variants_match_svar1). Forward strand only, so
    # the alleles read as on the reference.
    _, recs = _records(
        _variants(
            _svar3("from_svar3", written, stores, ref), _FIELDS["ref"], rc_neg=False
        ),
        False,
    )
    n_del = 0
    for (r, _s), cell in recs.items():
        chrom = str(_BED["chrom"][r])
        for alt, start, ref_allele, ilen in (rec for p in cell for rec in p):
            if ilen < 0:
                n_del += 1
                assert alt == ref_allele[:1] and len(alt) == 1, (r, start, alt)
                assert ref_allele == _REF[chrom][start : start + 1 - ilen].encode()
    assert n_del > 0


def _actual_bytes(cell: list[list[tuple]], names: list[str]) -> int:
    total = 0
    for rec in (rec for p in cell for rec in p):
        for k, v in zip(names, rec):
            total += len(v) if k in ("alt", "ref") else 4
    return total


@pytest.mark.parametrize("fields", list(_FIELDS), ids=list(_FIELDS))
def test_svar3_variant_payload_upper_bounds(written, stores, src, fields):
    _, ref = src
    for which in ("written", "from_svar3"):
        ds = _variants(_svar3(which, written, stores, ref), _FIELDS[fields])
        est = ds._output_bytes_per_instance()
        assert est.shape == ds.shape
        names, recs = _records(ds, flat=False)
        for (r, s), cell in recs.items():
            actual = _actual_bytes(cell, names)
            assert est[r, ds.samples.index(s)] >= actual, (which, r, s)


def _loader_main(mode: str, svar3: str, ref: str) -> None:
    """Run in a fresh interpreter by :func:`_run_loader`; raises on any mismatch."""
    ds = _variants(
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, max_jitter=_MAX_JITTER),
        _FIELDS["ref"],
        flat=True,
    )
    names, want = _to_lists(ds[:, :])
    n = len(want["alt"])
    dl = ds.to_dataloader(batch_size=4, mode=mode)
    for _ in range(2):  # a second epoch reuses the producer
        got: dict[str, list] = {k: [] for k in names}
        for batch in dl:
            bn, cols = _to_lists(batch)
            assert bn == names
            for k in names:
                got[k].extend(cols[k])
        assert len(got["alt"]) == n
        assert got == want


@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_svar3_variants_prefetch_loaders(stores, src, mode):
    pytest.importorskip("torch")
    _, ref = src
    _, svar3 = stores
    code = (
        "from tests.dataset.test_svar3_variants import _loader_main; "
        f"_loader_main({mode!r}, {str(svar3)!r}, {str(ref)!r})"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{mode} loader hung")
    assert res.returncode == 0, res.stderr[-4000:]


def test_svar3_variants_ffi_rows_scatter_across_contigs(written, stores, src):
    """A batch spanning contigs in interleaved order matches per-cell reads."""
    _, ref = src
    ds = _variants(_svar3("from_svar3", written, stores, ref), _FIELDS["ref"])
    order = np.array([15, 0, 11, 3, 14, 10, 9], np.intp)
    names, cols = _to_lists(ds.with_output_format("flat")[order, :])
    i = 0
    for r in order:
        for s in ds.samples:
            n2, c2 = _to_lists(ds[int(r), s])
            assert names == n2
            assert _cell(names, cols, i) == _cell(n2, c2, 0)
            i += 1


# ---- documented difference: leading calls that overlap nothing ----

_LEAD_SEQ = "GCTAAAGACAATTACATAACATACACGTCAGCACGAAACTTGTTGGCCCAGTGTGAATCGCTTAAGG"
# The region starts at 18 + max_jitter, so the padded region always starts at
# 18. S0 ploid 0 deletes 10..19 (anchor 9), which overlaps the padded start.
# The SNP at 12 (S0 ploid 1, S1 ploid 0) overlaps nothing.
_LEAD_PAD_START = 18


def _lead_vcf() -> str:
    seq = _LEAD_SEQ

    def snp(pos0: int) -> str:
        return "G" if seq[pos0] != "G" else "C"

    rows = [
        (10, seq[9:20], seq[9], ("1|0", "0|0")),
        (13, seq[12], snp(12), ("0|1", "1|0")),
        (25, seq[24], snp(24), ("1|1", "0|1")),
    ]
    header = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID=chr1,length={len(seq)}>",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
    ]
    body = [
        f"chr1\t{p}\t.\t{r}\t{a}\t.\t.\t.\tGT\t" + "\t".join(g) for p, r, a, g in rows
    ]
    return "\n".join(header + body) + "\n"


@pytest.fixture(scope="module")
def lead_stores(tmp_path_factory) -> tuple[Path, Path, Path]:
    """``(svar1, svar3, fasta)`` for the leading-call case."""
    from genoray import VCF, SparseVar, SparseVar3

    d = tmp_path_factory.mktemp("svar3_variants_lead")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_LEAD_SEQ}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_lead_vcf())
    bcf = d / "in.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(ref), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    svar1, svar3 = d / "s.svar", d / "s.svar3"
    SparseVar.from_vcf(svar1, VCF(bcf), max_mem="64m", overwrite=True)
    SparseVar3.from_vcf(svar3, bcf, reference=ref, tile_size=16, overwrite=True)
    return svar1, svar3, ref


def _overlaps(rec: tuple, names: list[str], pad_start: int) -> bool:
    """Whether a record's REF span reaches ``pad_start``."""
    r = dict(zip(names, rec))
    return r["start"] + 1 + max(-r["ilen"], 0) > pad_start


@pytest.mark.parametrize("max_jitter", [0, 3])
def test_svar3_variants_skip_nonoverlapping_leading_calls(
    lead_stores, tmp_path, max_jitter
):
    """Documented difference from SVAR1.

    SVAR1 stores a region's calls from the first site that overlaps the
    jitter-padded region in *any* haplotype, so a haplotype can also get calls
    after that site that overlap nothing (here the SNP at 12, behind S0 ploid
    0's deletion). SVAR3 returns only the calls the haplotype walk applies.
    Every other record is identical, and so are the haplotypes.
    """
    from genoray import SparseVar

    svar1, svar3, ref = lead_stores
    bed = pl.DataFrame(
        {
            "chrom": ["chr1"],
            "chromStart": [_LEAD_PAD_START + max_jitter],
            "chromEnd": [40],
        }
    )
    p1, p3 = tmp_path / "s1.gvl", tmp_path / "s3.gvl"
    gvl.write(p1, bed, variants=SparseVar(svar1), max_jitter=max_jitter)
    gvl.write(p3, bed, variants=svar3, max_jitter=max_jitter)
    fields = _FIELDS["ref"]
    ds1 = gvl.Dataset.open(p1, reference=ref)
    n1, want = _records(_variants(ds1, fields), flat=False)

    def split(keep: bool) -> Records:
        return {
            k: [[r for r in p if _overlaps(r, n1, _LEAD_PAD_START) is keep] for p in c]
            for k, c in want.items()
        }

    # SVAR1 returns the SNP at 12 for both haplotypes that carry it, and nothing
    # else that overlaps nothing.
    dropped = split(False)
    assert [r[1] for r in dropped[(0, "S0")][1]] == [12], dropped
    assert [r[1] for r in dropped[(0, "S1")][0]] == [12], dropped
    assert not dropped[(0, "S0")][0] and not dropped[(0, "S1")][1], dropped
    kept = split(True)
    for ds3 in (
        gvl.Dataset.open(p3, reference=ref),
        gvl.Dataset.from_svar3(svar3, bed, reference=ref, max_jitter=max_jitter),
    ):
        n3, got = _records(_variants(ds3, fields), flat=False)
        assert n3 == n1
        assert got == kept
        _parity._assert_same(
            ds1.with_seqs("haplotypes")[:, :], ds3.with_seqs("haplotypes")[:, :]
        )


# ---- stored INFO/FORMAT var_fields ----

_FLD_SEQ = "GCTAAAGACAATTACATAACATACACGTCAGCACGAAACTTGTTGGCCCAGTGTGAATCGCTTAAGG"
_FLD_SAMPLES = ["S0", "S1", "S2"]
# Two overlapping regions; the second starts on the deletion's anchor.
_FLD_BED = pl.DataFrame(
    {"chrom": ["chr1", "chr1"], "chromStart": [0, 11], "chromEnd": [40, 62]}
)
_BUILTINS = ["alt", "ilen", "start"]


def _fld_vcf() -> str:
    """AF (INFO, Number=A), DP (INFO and FORMAT) and DS (FORMAT).

    S1 has no DS for the deletion it carries. The multi-allelic site at 20 is
    split by ``bcftools norm``, so each atom keeps its own AF.
    """
    seq = _FLD_SEQ

    def snp(pos0: int, avoid: str = "") -> str:
        return next(b for b in "GCTA" if b != seq[pos0] and b not in avoid)

    a20 = snp(19)
    rows = [
        (5, seq[4], snp(4), "AF=0.25;DP=7", ("0|1:0.5:3", "1|1:1.75:4", "0|0:0:5")),
        (
            12,
            seq[11:15],
            seq[11],
            "AF=0.5;DP=300",
            ("1|0:1:6", "0|1:.:7", "1|0:0.25:8"),
        ),
        (
            20,
            seq[19],
            f"{a20},{snp(19, a20)}",
            "AF=0.125,0.375;DP=12",
            ("1|2:1.5:9", "2|0:0.5:10", "0|1:1:11"),
        ),
        (
            30,
            seq[29],
            seq[29] + "AC",
            "AF=0.75;DP=40000",
            ("1|1:2:12", "0|1:1:13", "1|0:1.25:14"),
        ),
        (
            50,
            seq[49],
            snp(49),
            "AF=0.0625;DP=1",
            ("0|1:0.75:15", "1|0:2:16", "0|0:0:17"),
        ),
    ]
    header = [
        "##fileformat=VCFv4.2",
        f"##contig=<ID=chr1,length={len(seq)}>",
        '##INFO=<ID=AF,Number=A,Type=Float,Description="AF">',
        '##INFO=<ID=DP,Number=1,Type=Integer,Description="Depth">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Sample depth">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"
        + "\t".join(_FLD_SAMPLES),
    ]
    body = [
        f"chr1\t{p}\t.\t{r}\t{a}\t.\t.\t{i}\tGT:DS:DP\t" + "\t".join(g)
        for p, r, a, i, g in rows
    ]
    return "\n".join(header + body) + "\n"


@pytest.fixture(scope="module")
def fld(tmp_path_factory) -> dict[str, Path]:
    """Stores and datasets with stored fields, from one hand-built VCF.

    ``svar3``: INFO AF/DP and FORMAT DS. ``svar3_both``: also FORMAT DP, so DP
    is both INFO and FORMAT. ``svar1``: DS as dosages. ``p1``/``p3`` are
    ``gvl.write`` datasets of ``svar1``/``svar3``.
    """
    from genoray import VCF, SparseVar, SparseVar3

    d = tmp_path_factory.mktemp("svar3_var_fields")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_FLD_SEQ}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_fld_vcf())
    bcf = d / "in.bcf"
    subprocess.run(
        [
            "bcftools",
            "norm",
            "-m",
            "-",
            "-f",
            str(ref),
            "-Ob",
            "-o",
            str(bcf),
            str(vcf),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    out = {"ref": ref}
    out["svar3"] = d / "s.svar3"
    SparseVar3.from_vcf(
        out["svar3"],
        bcf,
        reference=ref,
        tile_size=16,
        overwrite=True,
        info_fields=["AF", "DP"],
        format_fields=["DS"],
    )
    out["svar3_both"] = d / "both.svar3"
    SparseVar3.from_vcf(
        out["svar3_both"],
        bcf,
        reference=ref,
        tile_size=16,
        overwrite=True,
        info_fields=["AF", "DP"],
        format_fields=["DS", "DP"],
    )
    out["svar1"] = d / "s.svar"
    SparseVar.from_vcf(
        out["svar1"],
        VCF(bcf, dosage_field="DS"),
        max_mem="64m",
        overwrite=True,
        with_dosages=True,
    )
    out["p1"], out["p3"] = d / "s1.gvl", d / "s3.gvl"
    gvl.write(out["p1"], _FLD_BED, variants=SparseVar(out["svar1"]))
    gvl.write(out["p3"], _FLD_BED, variants=out["svar3"])
    return out


def _fld_ds(fld, which: str, var_fields: list[str], store: str = "svar3"):
    if which == "written":
        ds = gvl.Dataset.open(fld["p3"], reference=fld["ref"])
    else:
        ds = gvl.Dataset.from_svar3(fld[store], _FLD_BED, reference=fld["ref"])
    return _variants(ds, var_fields, rc_neg=False)


def _nan_safe(x):
    """``x`` with every NaN replaced by a token that compares equal."""
    if isinstance(x, float) and np.isnan(x):
        return "nan"
    if isinstance(x, (list, tuple)):
        return type(x)(_nan_safe(e) for e in x)
    if isinstance(x, dict):
        return {k: _nan_safe(v) for k, v in x.items()}
    return x


def _decode_lookup(store: Path, keys: list[str]) -> dict[tuple, dict]:
    """``(region, sample, ploid, pos, ilen) -> {field: value}`` from ``SparseVar3.decode``."""
    from genoray import SparseVar3

    sv = SparseVar3(store, fields=keys)
    regions = [
        (int(s), int(e)) for s, e in _FLD_BED.select("chromStart", "chromEnd").rows()
    ]
    calls = ak.to_list(sv.decode("chr1", regions, samples=_FLD_SAMPLES).to_ak())
    out = {}
    for r, per_s in enumerate(calls):
        for s, per_p in zip(_FLD_SAMPLES, per_s):
            for p, recs in enumerate(per_p):
                for rec in recs:
                    out[(r, s, p, rec["pos"], rec["ilen"])] = {k: rec[k] for k in keys}
    return out


def _check_against_decode(ds, store: Path, keys: list[str]) -> None:
    """Assert every record's ``keys`` equal ``decode``'s for the same call."""
    want = _decode_lookup(store, keys)
    for flat in (False, True):
        view = ds.with_output_format("flat") if flat else ds
        names, recs = _records(view, flat)
        assert names == ["alt", "start", "ilen", *keys]
        n = 0
        for (r, s), cell in recs.items():
            for p, prec in enumerate(cell):
                for rec in prec:
                    d = dict(zip(names, rec))
                    got = {k: d[k] for k in keys}
                    exp = want[(r, s, p, d["start"], d["ilen"])]
                    assert _nan_safe(got) == _nan_safe(exp), (r, s, p, d)
                    n += 1
        assert n > 0


def _field_data(ds, name: str) -> np.ndarray:
    return ds.with_output_format("flat")[:, :].fields[name].data


@pytest.mark.parametrize("which", ["written", "from_svar3"])
def test_svar3_info_fields_match_decode(fld, which):
    ds = _fld_ds(fld, which, [*_BUILTINS, "AF", "DP"])
    _check_against_decode(ds, fld["svar3"], ["AF", "DP"])
    # Mixed itemsizes in one read: genoray narrows DP (max 40000) to uint16 at
    # conversion; AF is float32.
    assert ds._seqs.var_field_dtype("AF") == np.float32
    assert ds._seqs.var_field_dtype("DP") == np.uint16
    assert _field_data(ds, "AF").dtype == np.float32
    dp = _field_data(ds, "DP")
    assert dp.dtype == np.uint16
    assert {7, 300, 12, 40000} <= set(dp.tolist())


@pytest.mark.parametrize("which", ["written", "from_svar3"])
def test_svar3_format_fields_match_decode(fld, which):
    names = [*_BUILTINS, "DS", "AF", "DP"]
    ds = _fld_ds(fld, which, names)
    _check_against_decode(ds, fld["svar3"], ["DS", "AF", "DP"])
    assert _field_data(ds, "DS").dtype == np.float32
    # S1's deletion call has no DS: decode's float sentinel, NaN.
    _, recs = _records(ds, flat=False)
    out_names = ["alt", "start", "ilen", "DS", "AF", "DP"]
    s1_del = [
        dict(zip(out_names, rec))
        for (_r, s), cell in recs.items()
        if s == "S1"
        for rec in cell[1]
        if rec[2] < 0
    ]
    assert s1_del and all(np.isnan(d["DS"]) for d in s1_del)


def test_svar3_var_fields_info_and_format_same_name(fld):
    """A name stored as both INFO and FORMAT is exposed only as ``CATEGORY/name``."""
    ds = gvl.Dataset.from_svar3(fld["svar3_both"], _FLD_BED, reference=fld["ref"])
    avail = ds.available_var_fields
    assert {"INFO/DP", "FORMAT/DP", "AF", "DS"} <= set(avail)
    assert "DP" not in avail
    with pytest.raises(ValueError, match="FORMAT/DP"):
        ds.with_settings(var_fields=[*_BUILTINS, "DP"])
    keys = ["INFO/DP", "FORMAT/DP"]
    v = _fld_ds(fld, "from_svar3", [*_BUILTINS, *keys], store="svar3_both")
    _check_against_decode(v, fld["svar3_both"], keys)
    fmt = _field_data(v, "FORMAT/DP")
    assert len(fmt) > 0 and set(fmt.tolist()) <= set(range(3, 18))


def test_svar3_var_fields_validation(fld):
    ds = gvl.Dataset.open(fld["p3"], reference=fld["ref"])
    assert ds.available_var_fields == ["alt", "ilen", "start", "ref", "AF", "DP", "DS"]
    with pytest.raises(ValueError, match=r"XX.*AF.*DP.*DS"):
        ds.with_settings(var_fields=["alt", "XX"])
    with pytest.raises(ValueError, match=r"XX.*AF.*DP.*DS"):
        gvl.Dataset.from_svar3(
            fld["svar3"], _FLD_BED, reference=fld["ref"], var_fields=["alt", "XX"]
        )
    with pytest.raises(ValueError, match=r"XX.*AF.*DP.*DS"):
        gvl.Dataset.open(fld["p3"], reference=fld["ref"], var_fields=["alt", "XX"])

    # REF alleles are read from the reference; stored fields need none.
    no_ref = gvl.Dataset.open(fld["p3"])
    with pytest.raises(ValueError, match="reference="):
        no_ref.with_settings(var_fields=["alt", "ref"])
    assert no_ref.with_settings(var_fields=["alt", "DS"]).active_var_fields == [
        "alt",
        "DS",
    ]

    # A repeated field is emitted once.
    v = ds.with_seqs("variants").with_settings(
        var_fields=["alt", "DS", "ilen", "DS", "ilen"]
    )
    assert v.active_var_fields == ["alt", "DS", "ilen"]
    assert list(v[0, 0].fields) == ["alt", "start", "ilen", "DS"]

    # Fields requested at open time.
    fields = ["alt", "ilen", "DS"]
    for opened in (
        gvl.Dataset.open(fld["p3"], reference=fld["ref"], var_fields=fields),
        gvl.Dataset.from_svar3(
            fld["svar3"], _FLD_BED, reference=fld["ref"], var_fields=fields
        ),
    ):
        assert opened.active_var_fields == fields
        out = opened.with_seqs("variants")[0, 0]
        assert list(out.fields) == ["alt", "start", "ilen", "DS"]


@pytest.mark.parametrize("which", ["written", "from_svar3"])
def test_svar3_var_fields_payload_upper_bounds(fld, which):
    """The byte estimate charges each stored field at its stored itemsize."""
    ds = _fld_ds(fld, which, [*_BUILTINS, "ref", "AF", "DP", "DS"])
    est = ds._output_bytes_per_instance()
    names, recs = _records(ds, flat=False)
    size = {"start": 4, "ilen": 4, "AF": 4, "DP": 2, "DS": 4}
    for (r, s), cell in recs.items():
        actual = sum(
            len(v) if k in ("alt", "ref") else size[k]
            for rec in (rec for p in cell for rec in p)
            for k, v in zip(names, rec)
        )
        assert est[r, ds.samples.index(s)] >= actual, (r, s)


@pytest.mark.parametrize("which", ["written", "from_svar3"])
def test_svar3_var_fields_match_svar1(fld, which):
    """FORMAT DS on SVAR3 equals SVAR1's ``dosage`` (DS read as dosages), by sample."""
    ds1 = _variants(
        gvl.Dataset.open(fld["p1"], reference=fld["ref"]),
        [*_BUILTINS, "dosage"],
        rc_neg=False,
    )
    ds3 = _fld_ds(fld, which, [*_BUILTINS, "DS"])
    for flat in (False, True):
        n1, want = _records(ds1.with_output_format("flat") if flat else ds1, flat)
        n3, got = _records(ds3.with_output_format("flat") if flat else ds3, flat)
        assert n1 == ["alt", "start", "ilen", "dosage"]
        assert n3 == ["alt", "start", "ilen", "DS"]
        assert set(got) == set(want)
        assert any(any(p) for c in want.values() for p in c)
        for key in want:
            assert _nan_safe(got[key]) == _nan_safe(want[key]), key
