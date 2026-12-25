"""``gvl.Dataset.from_svar3``: an SVAR3 store opened with BED regions, no ``gvl.write``.

The oracle is the same store written with ``gvl.write`` and reopened with
``Dataset.open``: every read must be byte-identical.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from genvarloader._dataset._recipe import Svar3Recipe, WrittenRecipe
from genvarloader._dataset._svar3_haps import Svar3Haps
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import (
    _BED,
    _MAX_JITTER,
    _SEED,
    _SPLICE_BED,
    _assert_same,
    _open_pair,
)

# The parity module's fixtures (the store pair, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written
spliced_written = _parity.spliced_written

_SPLICE = ("transcript_id", "exon_number")


def _from(svar3, *, ref, bed=_BED, **kw):
    return gvl.Dataset.from_svar3(svar3, bed, reference=ref, **kw)


@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
@pytest.mark.parametrize("jitter", [0, 3])
def test_from_svar3_matches_written(written, stores, src, output_length, jitter):
    _, ref = src
    _, svar3 = stores
    _, w3 = _open_pair(written, ref)
    f3 = gvl.Dataset.from_svar3(
        svar3, _BED, reference=ref, max_jitter=_MAX_JITTER, rng=_SEED
    )

    def _cfg(ds):
        return (
            ds.with_seqs("haplotypes")
            .with_settings(jitter=jitter)
            .with_len(output_length)
        )

    w3, f3 = _cfg(w3), _cfg(f3)
    # Two batches: the second draws from an advanced RNG on both sides.
    for _ in range(2):
        _assert_same(w3[:, :], f3[:, :])


def test_from_svar3_structure(stores, src):
    _, ref = src
    _, svar3 = stores
    ds = _from(svar3, ref=ref, max_jitter=_MAX_JITTER)
    assert isinstance(ds._seqs, Svar3Haps)
    assert ds._seqs.windows is None
    assert ds.path == Path(svar3)
    assert ds.samples == ["S0", "S1", "S2"]
    assert ds.max_jitter == _MAX_JITTER
    assert ds.n_regions == _BED.height
    assert ds.sequence_type == "haplotypes"
    # No reference: from_svar3 requires one (every output reads it).
    with pytest.raises(TypeError, match="reference"):
        gvl.Dataset.from_svar3(svar3, _BED)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="reference="):
        gvl.Dataset.from_svar3(svar3, _BED, reference=None)  # type: ignore[arg-type]


def test_from_svar3_accepts_sparsevar3_and_bed_path(written, stores, src, tmp_path):
    from genoray import SparseVar3

    _, ref = src
    _, svar3 = stores
    bed_path = tmp_path / "regions.bed"
    _BED.select(
        "chrom",
        "chromStart",
        "chromEnd",
        pl.lit(".").alias("name"),
        pl.lit(0).alias("score"),
        "strand",
    ).write_csv(bed_path, separator="\t", include_header=False)
    _, w3 = _open_pair(written, ref)
    f3 = gvl.Dataset.from_svar3(
        SparseVar3(svar3), bed_path, reference=ref, max_jitter=_MAX_JITTER
    )
    assert f3.path == Path(svar3)
    _assert_same(w3.with_seqs("haplotypes")[:, :], f3.with_seqs("haplotypes")[:, :])


def test_from_svar3_subset_identical(stores, src):
    _, ref = src
    _, svar3 = stores
    full = gvl.Dataset.from_svar3(svar3, _BED, reference=ref).with_seqs("haplotypes")
    sub = gvl.Dataset.from_svar3(
        svar3, _BED, reference=ref, samples=["S2", "S0"]
    ).with_seqs("haplotypes")
    assert sub.samples == ["S2", "S0"]
    _assert_same(full[:, "S0"], sub[:, "S0"])
    _assert_same(full[:, "S2"], sub[:, "S2"])
    # The same cell read alone, in a batch, and from the subset is identical.
    for r in range(_BED.height):
        _assert_same(full[r, "S2"], sub[r, "S2"])
        _assert_same(full[[r, 0], ["S2", "S1"]][:1], full[r : r + 1, "S2"])


def test_from_svar3_bad_samples(stores, src):
    _, ref = src
    _, svar3 = stores
    with pytest.raises(ValueError, match="NOPE"):
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, samples=["S0", "NOPE"])
    with pytest.raises(ValueError, match="duplicate"):
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, samples=["S0", "S0"])


def test_from_svar3_contig_alias_and_missing(stores, src):
    """A ``1``-named BED reads chr1 like ``chr1``; chr3 (not in the store) is reference."""
    _, ref = src
    _, svar3 = stores
    alias_bed = _BED.with_columns(
        pl.when(pl.col("chrom") == "chr1")
        .then(pl.lit("1"))
        .otherwise(pl.col("chrom"))
        .alias("chrom")
    )
    named = _from(svar3, ref=ref).with_seqs("haplotypes")
    alias = _from(svar3, bed=alias_bed, ref=ref).with_seqs("haplotypes")
    chroms = _BED["chrom"].to_list()
    chr1 = [i for i, c in enumerate(chroms) if c == "chr1"]
    chr3 = [i for i, c in enumerate(chroms) if c == "chr3"]
    assert chr1 and chr3
    _assert_same(named[chr1, :], alias[chr1, :])

    refs = alias.with_seqs("reference")
    for r in chr3:
        for s in range(3):
            haps, want = alias[r, s], bytes(np.asarray(refs[r, s]))
            for p in range(2):
                assert bytes(np.asarray(haps[p])) == want, (r, s, p)


def test_from_svar3_region_names(stores, src):
    _, ref = src
    _, svar3 = stores
    bed = _BED.with_columns(name=pl.format("r{}", pl.int_range(pl.len())))
    ds = _from(svar3, bed=bed, ref=ref, region_names="name").with_seqs("haplotypes")
    _assert_same(ds["r3", "S1"], ds[3, 1])


@pytest.mark.parametrize("rc_neg", [True, False])
def test_from_svar3_spliced_matches_written(spliced_written, stores, src, rc_neg):
    _, ref = src
    _, svar3 = stores
    _, p3 = spliced_written
    w3 = gvl.Dataset.open(p3, reference=ref, splice_info=_SPLICE)
    f3 = gvl.Dataset.from_svar3(
        svar3,
        _SPLICE_BED,
        reference=ref,
        max_jitter=w3.max_jitter,
        splice_info=_SPLICE,
        rc_neg=rc_neg,
    )
    w3 = w3.with_seqs("haplotypes").with_settings(rc_neg=rc_neg)
    f3 = f3.with_seqs("haplotypes")
    a, b = w3[:, :], f3[:, :]
    assert b.shape == (4, 3, 2, None), b.shape
    _assert_same(a, b)
    for t, s in [(0, 0), (1, 2), (3, 1)]:
        _assert_same(w3[t, s], f3[t, s])


def test_recipes_picklable_and_reopen(written, stores, src):
    _, ref = src
    _, svar3 = stores
    _, p3 = written

    w3 = gvl.Dataset.open(p3, reference=ref, svar3=svar3)
    assert w3._recipe == WrittenRecipe(p3, svar3=Path(svar3))
    assert gvl.Dataset.open(p3)._recipe == WrittenRecipe(p3)

    f3 = _from(svar3, ref=ref, max_jitter=_MAX_JITTER, samples=["S2", "S0"])
    recipe = f3._recipe
    assert isinstance(recipe, Svar3Recipe)
    assert recipe.svar3 == Path(svar3)
    assert recipe.samples == ["S2", "S0"]
    assert recipe.max_jitter == _MAX_JITTER

    reference = f3._seqs.reference
    for ds in (w3, f3):
        r = pickle.loads(pickle.dumps(ds._recipe))
        assert r == ds._recipe
        again = r.open(reference)
        assert again._recipe == ds._recipe
        _assert_same(
            ds.with_seqs("haplotypes")[:, :], again.with_seqs("haplotypes")[:, :]
        )
    # The recipe survives with_len / subset_to / with_settings.
    sub = f3.with_len(50).subset_to(regions=[0, 1]).with_settings(jitter=1)
    assert sub._recipe is recipe


def test_from_svar3_spliced_recipe(stores, src):
    _, ref = src
    _, svar3 = stores
    ds = _from(svar3, bed=_SPLICE_BED, ref=ref, splice_info=_SPLICE)
    again = pickle.loads(pickle.dumps(ds._recipe)).open(ds._seqs.reference)
    assert again.is_spliced
    _assert_same(ds.with_seqs("haplotypes")[:, :], again.with_seqs("haplotypes")[:, :])


def test_from_svar3_loaders(stores, src):
    pytest.importorskip("torch")
    _, ref = src
    _, svar3 = stores
    ds = _from(svar3, ref=ref, max_jitter=_MAX_JITTER).with_seqs("haplotypes")
    ds = ds.with_len(50)
    want = ds[:, :]
    want = want.reshape(-1, *want.shape[2:])
    got = [x for b in ds.to_dataloader(batch_size=5, collate_fn=list) for x in b]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)
    assert sum(1 for _ in ds.to_dataloader(batch_size=5, mode="buffered")) > 0
    # mode="double_buffered" and multi-worker loaders start processes: they are
    # checked byte-for-byte, under a timeout, in test_from_svar3_loaders.py.


def test_from_svar3_samples_by_name_parity(written, stores, src):
    """An unsorted ``samples=`` order reads each (region, sample name) like a written dataset."""
    _, ref = src
    _, svar3 = stores
    _, w3 = _open_pair(written, ref)
    w3 = w3.with_seqs("haplotypes")
    order = list(reversed(w3.samples))
    f3 = _from(svar3, ref=ref, samples=order).with_seqs("haplotypes")
    assert f3.samples == order
    for r in range(_BED.height):
        for s in order:
            _assert_same(f3[r, s], w3[r, s])


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"jitter": 5}, "Jitter"),
        ({"jitter": _MAX_JITTER + 1, "max_jitter": _MAX_JITTER}, "Jitter"),
        ({"jitter": -1, "max_jitter": _MAX_JITTER}, "Jitter"),
        ({"max_jitter": -1}, "max_jitter"),
    ],
)
def test_from_svar3_invalid_jitter_raises(stores, src, kw, match):
    _, ref = src
    _, svar3 = stores
    with pytest.raises(ValueError, match=match):
        _from(svar3, ref=ref, **kw)


def test_open_invalid_jitter_raises(written, src, tmp_path):
    import json
    import shutil

    _, ref = src
    _, p3 = written
    with pytest.raises(ValueError, match="Jitter"):
        gvl.Dataset.open(p3, reference=ref, jitter=_MAX_JITTER + 1)
    bad = tmp_path / "neg.gvl"
    shutil.copytree(p3, bad)
    meta = json.loads((bad / "metadata.json").read_text())
    meta["max_jitter"] = -1
    (bad / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="max_jitter"):
        gvl.Dataset.open(bad, reference=ref)


def test_from_svar3_duplicate_samples_fast():
    """The duplicate-sample check is linear, not quadratic, in the sample count."""
    import time

    from genvarloader._dataset._from_svar3 import Svar3OpenRequest

    samples = [f"S{i}" for i in range(200_000)] + ["S123"]
    req = Svar3OpenRequest(
        svar3="unused", regions=_BED, reference="unused.fa", samples=samples
    )
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="S123"):
        req._samples(samples[:-1])
    assert time.perf_counter() - t0 < 2.0


@pytest.mark.parametrize(
    "bed, match",
    [
        pytest.param(
            pl.DataFrame(
                {
                    "chrom": ["chr1", "chr1"],
                    "chromStart": [0.0, 10.7],
                    "chromEnd": [50.0, 60.0],
                }
            ),
            r"chromStart.*row 1",
            id="fractional-start",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "chrom": ["chr1", "chr1"],
                    "chromStart": [0.0, 10.0],
                    "chromEnd": [50.0, 60.25],
                }
            ),
            r"chromEnd.*row 1",
            id="fractional-end",
        ),
        pytest.param(
            pl.DataFrame(
                {"chrom": ["chr1", "chr1"], "chromStart": [0, 60], "chromEnd": [50, 10]}
            ),
            r"chromEnd.*chromStart.*row 1",
            id="end-before-start",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "chrom": ["chr1", "chr1"],
                    "chromStart": [0, 2**31],
                    "chromEnd": [50, 2**31 + 10],
                }
            ),
            r"chromStart.*row 1",
            id="int32-overflow-start",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "chrom": ["chr1", "chr1"],
                    "chromStart": [0, 10],
                    "chromEnd": [50, 2**31],
                }
            ),
            r"chromEnd.*row 1",
            id="int32-overflow-end",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "chrom": ["chr1", "chr1"],
                    "chromStart": [0.0, float("nan")],
                    "chromEnd": [50.0, 60.0],
                }
            ),
            r"chromStart.*row 1",
            id="nan-start",
        ),
        pytest.param(
            pl.DataFrame(
                {
                    "chrom": ["chr1", "chr1"],
                    "chromStart": [0, None],
                    "chromEnd": [50, 60],
                }
            ),
            r"chromStart.*row 1",
            id="null-start",
        ),
    ],
)
def test_from_svar3_invalid_coordinates_raise_value_error(stores, src, bed, match):
    """Regression #492: bad coordinates raise ValueError naming column and first bad row."""
    _, ref = src
    _, svar3 = stores
    with pytest.raises(ValueError, match=match):
        _from(svar3, bed=bed, ref=ref)


def test_from_svar3_valid_edge_coordinates(stores, src):
    """Regression #492: whole-number floats and chromEnd == chromStart keep working."""
    _, ref = src
    _, svar3 = stores
    bed = pl.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "chromStart": [10.0, 20.0],
            "chromEnd": [50.0, 20.0],
        }
    )
    ds = _from(svar3, bed=bed, ref=ref).with_seqs("haplotypes")
    haps = ds[:, :]
    assert haps.shape == (2, 3, 2, None)
    assert (haps.lengths[1] == 0).all()
    int_bed = bed.with_columns(pl.col("chromStart", "chromEnd").cast(pl.Int32))
    _assert_same(haps, _from(svar3, bed=int_bed, ref=ref).with_seqs("haplotypes")[:, :])


def test_write_rejects_invalid_coordinates(stores, tmp_path):
    """Regression #492: gvl.write shares the coordinate check with Dataset.from_svar3."""
    _, svar3 = stores
    bad_bed = pl.DataFrame(
        {"chrom": ["chr1", "chr1"], "chromStart": [0, 60], "chromEnd": [50, 10]}
    )
    with pytest.raises(ValueError, match=r"chromEnd.*chromStart.*row 1"):
        gvl.write(tmp_path / "bad.gvl", bad_bed, variants=svar3)
