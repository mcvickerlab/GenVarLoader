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
