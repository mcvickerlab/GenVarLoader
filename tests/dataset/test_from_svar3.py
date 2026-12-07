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


def _from(svar3, bed=_BED, ref=None, **kw):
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
    # No reference: the dataset opens, reads need one (as with Dataset.open).
    no_ref = _from(svar3)
    assert no_ref.sequence_type == "variants"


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
    # Until loader producers rebuild from the recipe, double_buffered refuses a
    # write-free dataset instead of failing in the producer.
    with pytest.raises(NotImplementedError, match="from_svar3"):
        for _ in ds.to_dataloader(batch_size=5, mode="double_buffered"):
            pass
