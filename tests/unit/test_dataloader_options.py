"""``to_dataloader`` options behave the same in every ``mode``.

Covers fresh epoch orders (#481), ``return_indices``/``transform`` (#482) and
``sampler`` batching (#483).
"""

from dataclasses import replace

import genvarloader as gvl  # eagerly loads numpy in the order torch expects
import numpy as np
import polars as pl
import pytest

from tests._fast_producers import forkserver_producers  # noqa: F401

torch = pytest.importorskip("torch")
import torch.utils.data as td  # noqa: E402

BUFFERED = ["buffered", "double_buffered"]
MODES = [None, *BUFFERED]


@pytest.fixture(scope="module")
def ds(phased_vcf_gvl, reference):
    """10 regions x 3 samples of dense haplotypes, shape (batch, ploidy, 20)."""
    return (
        gvl.Dataset.open(phased_vcf_gvl, reference=reference)
        .with_seqs("haplotypes")
        .with_tracks(False)
        .with_settings(deterministic=True)
        .with_len(20)
    )


class EpochSampler:
    """Yields a different, known order of plain indices on every epoch."""

    def __init__(self, epochs):
        self.epochs = [list(map(int, e)) for e in epochs]
        self.epoch = -1

    def __len__(self):
        return len(self.epochs[0])

    def __iter__(self):
        self.epoch += 1
        return iter(self.epochs[self.epoch])


def _orders(ds, n_epochs, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.permutation(len(ds)).tolist() for _ in range(n_epochs)]


def _cut(order, batch_size):
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def _assert_batches(ds, got, idx_batches):
    """Every batch holds exactly the instances named by its flat indices."""
    assert len(got) == len(idx_batches)
    for i, (batch, idx) in enumerate(zip(got, idx_batches)):
        expected = ds[np.unravel_index(idx, ds.shape)]
        np.testing.assert_array_equal(batch, expected, err_msg=f"batch {i}")


# --------------------------------------------------------------------- #481


@pytest.mark.parametrize("mode", BUFFERED)
def test_shuffle_draws_a_new_order_every_epoch(ds, mode):
    dl = ds.to_dataloader(
        batch_size=4, shuffle=True, mode=mode, generator=torch.manual_seed(0)
    )
    first, second = np.concatenate(list(dl)), np.concatenate(list(dl))
    assert len(first) == len(second) == len(ds)
    assert not np.array_equal(first, second)
    # Same instances, different order.
    np.testing.assert_array_equal(
        np.sort(first.reshape(len(ds), -1).view("S40"), axis=0),
        np.sort(second.reshape(len(ds), -1).view("S40"), axis=0),
    )


@pytest.mark.parametrize("mode", BUFFERED)
def test_generator_reproduces_the_sequence_of_epochs(ds, mode):
    def epochs():
        generator = torch.Generator().manual_seed(3)
        dl = ds.to_dataloader(
            batch_size=4, shuffle=True, mode=mode, generator=generator
        )
        return [np.concatenate(list(dl)) for _ in range(3)]

    a, b = epochs(), epochs()
    assert not np.array_equal(a[0], a[1])
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mode", BUFFERED)
def test_user_sampler_is_redrawn_every_epoch(ds, mode):
    orders = _orders(ds, 3)
    sampler = td.BatchSampler(EpochSampler(orders), 4, drop_last=False)
    dl = ds.to_dataloader(sampler=sampler, mode=mode)
    for order in orders:
        _assert_batches(ds, list(dl), _cut(order, 4))


def test_double_buffered_slots_fit_a_later_larger_epoch(ds):
    """The slots must hold any epoch's chunks, not just the first epoch's.

    The second epoch's chunk outgrows the first's by far more than the fixed
    per-chunk slack (4096 bytes).
    """
    small, large = [0, 1], [0, 1] * 1000
    sampler = td.BatchSampler(EpochSampler([small, large]), 2, drop_last=False)
    dl = ds.to_dataloader(sampler=sampler, mode="double_buffered", buffer_bytes=1 << 20)
    # Not list(dl): it calls len(dl), and torch then warns that epoch 2 is longer.
    _assert_batches(ds, [b for b in dl], _cut(small, 2))  # noqa: C416
    _assert_batches(ds, [b for b in dl], _cut(large, 2))  # noqa: C416


@pytest.mark.parametrize("mode", BUFFERED)
def test_epoch_after_an_abandoned_one_is_complete(ds, mode):
    """Chunks left over from an epoch stopped early must not leak into the next."""
    orders = _orders(ds, 3)
    sampler = td.BatchSampler(EpochSampler(orders), 4, drop_last=False)
    # Small enough for several chunks per epoch.
    dl = ds.to_dataloader(sampler=sampler, mode=mode, buffer_bytes=1024)
    _assert_batches(ds, [next(iter(dl))], _cut(orders[0], 4)[:1])
    _assert_batches(ds, list(dl), _cut(orders[1], 4))
    _assert_batches(ds, list(dl), _cut(orders[2], 4))


def test_double_buffered_rejects_a_superseded_iterator(ds):
    """Two live iterators would share the slots, so the older one must fail loudly."""
    dl = ds.to_dataloader(batch_size=4, mode="double_buffered", buffer_bytes=1024)
    old, new = iter(dl), iter(dl)
    next(old)
    next(new)
    with pytest.raises(RuntimeError, match="newer iterator"):
        list(old)


# --------------------------------------------------------------------- #482


@pytest.mark.parametrize("mode", MODES)
def test_return_indices(ds, mode):
    order = _orders(ds, 1)[0]
    sampler = td.BatchSampler(order, 4, drop_last=False)
    dl = ds.to_dataloader(
        sampler=sampler, mode=mode, return_indices=True, buffer_bytes=2048
    )
    batches = list(dl)
    assert all(len(b) == 3 for b in batches)
    _assert_batches(ds, [b[0] for b in batches], _cut(order, 4))
    r_idx = np.concatenate([b[1] for b in batches])
    s_idx = np.concatenate([b[2] for b in batches])
    np.testing.assert_array_equal(np.ravel_multi_index((r_idx, s_idx), ds.shape), order)


@pytest.mark.parametrize("mode", MODES)
def test_return_indices_refer_to_the_full_dataset(ds, mode):
    """On a subset, the indices still name rows and samples of the full dataset."""
    sub = ds.subset_to(regions=[7, 2, 5], samples=[2, 0])
    dl = sub.to_dataloader(batch_size=4, mode=mode, return_indices=True)
    batches = list(dl)
    r_idx = np.concatenate([b[1] for b in batches])
    s_idx = np.concatenate([b[2] for b in batches])
    np.testing.assert_array_equal(r_idx, [7, 7, 2, 2, 5, 5])
    np.testing.assert_array_equal(s_idx, [2, 0, 2, 0, 2, 0])
    np.testing.assert_array_equal(
        np.concatenate([b[0] for b in batches]), ds[r_idx, s_idx]
    )


def test_return_indices_of_a_spliced_subset_are_full_rows(ds):
    names = [f"t{i // 2}" for i in range(ds.shape[0])]  # 5 rows of 2 regions
    spliced = replace(
        ds, _full_bed=ds._full_bed.with_columns(tid=pl.Series(names))
    ).with_len("ragged")
    spliced = spliced.with_settings(splice_info="tid")
    sub = spliced.subset_to(regions=["t3", "t1"], samples=[1])
    ((_, r_idx, s_idx),) = sub.to_dataloader(batch_size=2, return_indices=True)
    np.testing.assert_array_equal(r_idx, [3, 1])
    np.testing.assert_array_equal(s_idx, [1, 1])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("return_indices", [False, True])
def test_transform(ds, mode, return_indices):
    def transform(haps, *idxs):
        return {"haps": haps, "n_idxs": len(idxs)}

    dl = ds.to_dataloader(
        batch_size=4, mode=mode, return_indices=return_indices, transform=transform
    )
    batches = list(dl)
    assert all(isinstance(b, dict) for b in batches)
    assert {b["n_idxs"] for b in batches} == {2 if return_indices else 0}
    _assert_batches(ds, [b["haps"] for b in batches], _cut(list(range(len(ds))), 4))


# --------------------------------------------------------------------- #483


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("drop_last", [False, True])
def test_index_sampler_is_batched(ds, mode, drop_last):
    # A sampler draws a new order per epoch, so an equal one gives the expected order.
    sampler, twin = (
        gvl.StratifiedSampler(*ds.shape, shuffle=True, seed=0) for _ in range(2)
    )
    dl = ds.to_dataloader(sampler=sampler, batch_size=4, drop_last=drop_last, mode=mode)
    expected = _cut(list(twin), 4)
    if drop_last:
        expected = expected[:-1]  # 30 instances: the last batch has 2
    assert len(dl) == len(expected)
    _assert_batches(ds, list(dl), expected)


@pytest.mark.parametrize(
    "shape", [(10, 3), (7, 1), (1, 7), (5000, 3), (3, 100_000), (0, 3)]
)
def test_stratified_sampler_reshuffles_every_epoch(shape):
    n_regions, n_samples = shape
    n = n_regions * n_samples
    a, b = (gvl.StratifiedSampler(*shape, shuffle=True, seed=0) for _ in range(2))
    epochs = [list(a) for _ in range(3)]
    assert epochs == [list(b) for _ in range(3)]  # the seed fixes the whole sequence
    if n:
        assert epochs[0] != epochs[1] != epochs[2]
    for epoch in epochs:
        np.testing.assert_array_equal(np.sort(epoch), np.arange(n))
        # Every run of n_samples indices is one region with every sample.
        rows = np.array(epoch, np.intp).reshape(shape)
        assert (rows // n_samples == rows[:, :1] // n_samples).all()


def test_stratified_sampler_without_shuffle_is_sequential():
    sampler = gvl.StratifiedSampler(10, 3)
    assert list(sampler) == list(sampler) == list(range(30))
    assert len(sampler) == 30


@pytest.mark.parametrize("mode", MODES)
def test_custom_index_iterable_is_batched(ds, mode):
    order = _orders(ds, 1)[0]
    dl = ds.to_dataloader(sampler=order, batch_size=4, mode=mode)
    assert len(dl) == 8
    _assert_batches(ds, list(dl), _cut(order, 4))


@pytest.mark.parametrize("mode", MODES)
def test_iterable_of_index_lists_keeps_its_batches(ds, mode):
    batches = _cut(_orders(ds, 1)[0], 4)  # the last one is short
    dl = ds.to_dataloader(sampler=batches, mode=mode)
    assert len(dl) == len(batches)
    _assert_batches(ds, list(dl), batches)


@pytest.mark.parametrize("mode", BUFFERED)
@pytest.mark.parametrize(
    "batches",
    [[[0, 1], [2], [3, 4]], [[0], [1, 2]], [[0, 1], []]],
    ids=["short-middle", "long-last", "empty-last"],
)
def test_buffered_modes_reject_uneven_batches(ds, mode, batches):
    dl = ds.to_dataloader(sampler=batches, mode=mode)
    with pytest.raises(ValueError, match="same size"):
        list(dl)


@pytest.mark.parametrize("mode", BUFFERED)
def test_buffered_drop_last_applies_to_a_batch_sampler(ds, mode):
    sampler = td.BatchSampler(range(len(ds)), 4, drop_last=False)
    dl = ds.to_dataloader(sampler=sampler, drop_last=True, mode=mode)
    assert len(dl) == 7
    assert [len(b) for b in dl] == [4] * 7


def test_len_does_not_advance_the_sampler_generator(ds):
    """``len(loader)`` (e.g. from a progress bar) must not change the order."""
    generator = torch.Generator().manual_seed(0)
    sampler = td.RandomSampler(range(len(ds)), generator=generator)
    dl = ds.to_dataloader(sampler=sampler, batch_size=4)
    before = generator.get_state()
    assert len(dl) == 8
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize("mode", BUFFERED)
def test_oversized_batch_raises_before_the_epoch_starts(ds, mode):
    with pytest.raises(ValueError, match="exceeds slot"):
        ds.to_dataloader(batch_size=4, mode=mode, buffer_bytes=64)
    dl = ds.to_dataloader(batch_size=4, shuffle=True, mode=mode, buffer_bytes=64)
    with pytest.raises(ValueError, match="exceeds slot"):
        next(iter(dl))


@pytest.mark.parametrize("mode", BUFFERED)
def test_batch_that_only_overflows_with_padding_is_rejected(ds, mode):
    """The byte budget covers the padding of ``with_len("variable")`` output."""
    var = ds.with_len("variable")
    padded = var[:, :].nbytes
    ragged = ds.with_len("ragged")._output_bytes_per_instance().sum()
    assert ragged < padded
    n_slots = 1 if mode == "buffered" else 2
    # double_buffered also charges 16 bytes of offsets per diploid instance.
    offsets = 0 if mode == "buffered" else 16 * len(ds)
    slot = padded + offsets - 1
    with pytest.raises(ValueError, match="exceeds slot"):
        var.to_dataloader(batch_size=len(ds), mode=mode, buffer_bytes=slot * n_slots)
