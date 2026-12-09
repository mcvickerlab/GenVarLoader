from dataclasses import replace

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from genvarloader._dataset._indexing import DatasetIndexer


@pytest.fixture
def ds():
    return gvl.get_dummy_dataset()


@pytest.fixture
def named_ds(ds):
    names = [f"r{i}" for i in range(ds._full_bed.height)]
    idxer = DatasetIndexer.from_region_and_sample_idxs(
        ds._idxer.full_region_idxs,
        ds._idxer.full_sample_idxs,
        list(ds._idxer.full_samples),
        regions=names,
    )
    return replace(ds, _idxer=idxer)


def test_subset_flags(ds):
    assert not ds.is_region_subset and not ds.is_sample_subset
    r = ds.subset_to(regions=[0, 2])
    assert r.is_region_subset and not r.is_sample_subset
    s = ds.subset_to(samples=[1])
    assert s.is_sample_subset and not s.is_region_subset
    assert r.is_subset and s.is_subset


def test_region_names_none_without_names(ds):
    assert ds.region_names is None


def test_region_names_row_order(named_ds):
    names = named_ds.region_names
    assert names is not None
    assert names.to_list() == [f"r{i}" for i in range(named_ds.n_regions)]
    sub = named_ds.subset_to(regions=[3, 1])
    assert sub.region_names is not None
    assert sub.region_names.to_list() == ["r3", "r1"]
    # names resolve to the same rows as string indexing
    assert sub.region_names.len() == sub.regions.height


def test_var_filter(ds):
    assert ds.var_filter is None
    sp = gvl.get_dummy_dataset(spliced=True).with_settings(var_filter="exonic")
    assert sp.var_filter == "exonic"
    assert sp.with_settings(var_filter=False).var_filter is None


def test_with_region_columns_row_index_stable_across_subset(ds):
    keyed = ds.with_region_columns(region_id=pl.int_range(pl.len(), dtype=pl.UInt32))
    assert keyed.regions["region_id"].to_list() == list(range(ds.n_regions))
    sub = keyed.subset_to(regions=[2, 0])
    assert sub.regions["region_id"].to_list() == [2, 0]
    # same view after subsetting first, then adding the column
    sub2 = ds.subset_to(regions=[2, 0]).with_region_columns(
        region_id=pl.int_range(pl.len(), dtype=pl.UInt32)
    )
    assert sub2.regions["region_id"].to_list() == [2, 0]
    # the original dataset is unchanged, and reads are unaffected
    assert "region_id" not in ds.regions.columns
    haps, tracks = keyed[:, :]
    exp_haps, exp_tracks = ds[:, :]
    np.testing.assert_array_equal(haps.data, exp_haps.data)
    np.testing.assert_array_equal(tracks.data, exp_tracks.data)


def test_with_region_columns_rejects_coordinate_changes(ds):
    with pytest.raises(ValueError, match="chromStart"):
        ds.with_region_columns(pl.col("chromStart") + 1)
    with pytest.raises(ValueError, match="chrom"):
        ds.with_region_columns(chrom=pl.lit("chrX"))
