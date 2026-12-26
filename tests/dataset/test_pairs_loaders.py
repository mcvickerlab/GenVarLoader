"""``PairDataset.to_dataloader`` in every mode.

Every loader must yield what ``pairs[idx]`` does, with ``idx`` the positions in
``pairs``. Tests that start processes run their loader in a fresh interpreter with a
timeout (pytest-timeout is not installed), so a hang fails instead of blocking.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest import mock

import awkward as ak
import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _assert_same

pytest.importorskip("torch")

# The parity module's fixtures (the store pair, the written datasets).
src = _parity.src
stores = _parity.stores
written_tracks = _parity.written_tracks

_ROOT = Path(__file__).parents[2]
_MODES = [None, "buffered", "double_buffered"]
_SAMPLES = ("S0", "S1", "S2")
_BATCH = 7
_LEN = 50
_N_UNIQUE = 30
_N = 38
_N_BATCHES = 6
_LANDMARKS = _BED["chromStart"].to_numpy()[:, None] + 2 + np.arange(3)


def _kw(mode) -> dict:
    """Loader arguments; the buffer holds 1 or 2 batches, so an epoch has several chunks.

    An instance is 100 bytes of haplotypes, plus up to 24 of positions and 16 of
    offsets, so a batch is 700 to 980 bytes.
    """
    slots = 2 if mode == "double_buffered" else 1
    return {"mode": mode, "buffer_bytes": slots * 1700}


def _cells(ds) -> tuple[np.ndarray, np.ndarray]:
    """``_N`` shuffled cells: ``_N_UNIQUE`` with distinct haplotypes, the rest repeats."""
    haps = ds[:, :].view(np.uint8).reshape(len(ds), -1)
    _, distinct = np.unique(haps, axis=0, return_index=True)
    rng = np.random.default_rng(0)
    cells = rng.permutation(distinct)[:_N_UNIQUE]
    assert len(cells) == _N_UNIQUE
    cells = rng.permutation(np.concatenate([cells, cells[: _N - _N_UNIQUE]]))
    return np.unravel_index(cells, ds.shape)


def _haps(path: str, ref: str) -> gvl.Dataset:
    ds = gvl.Dataset.open(path, reference=ref).with_tracks(False)
    return ds.with_seqs("haplotypes").with_len(_LEN)


def _pairs(path: str, ref: str) -> gvl.PairDataset:
    ds = _haps(path, ref)
    return gvl.PairDataset(ds, *_cells(ds))


def _run(func, mode, *args) -> None:
    """Call ``func(mode, *args)``, a function of this module.

    ``mode="double_buffered"`` and spawned workers run in a fresh interpreter.
    """
    args = (mode, *map(str, args))
    if mode not in ("double_buffered", "spawn"):
        func(*args)
        return
    code = f"from tests.dataset.test_pairs_loaders import {func.__name__} as f; "
    if mode == "double_buffered":
        # Producers fork from one preloaded server instead of importing everything.
        code += (
            "import multiprocessing as mp; "
            "from tests._fast_producers import forkserver_get_context; "
            "mp.get_context = forkserver_get_context(); "
        )
    code += f"f(*{args!r})"
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{func.__name__}{args} hung")
    assert res.returncode == 0, res.stderr[-4000:]


def _check_in_order(mode, path, ref):
    pairs = _pairs(path, ref)
    dl = pairs.to_dataloader(batch_size=_BATCH, **_kw(mode))
    assert len(dl) == _N_BATCHES
    # A second epoch reuses the producer.
    for _ in range(2):
        batches = [np.asarray(b) for b in dl]
        assert [len(b) for b in batches] == [_BATCH] * 5 + [3]
        _assert_same(np.concatenate(batches), pairs[:])


@pytest.mark.parametrize("mode", _MODES)
def test_in_order(written_tracks, src, mode):
    _run(_check_in_order, mode, written_tracks[1], src[1])


def _check_shuffle_and_labels(mode, svar3, ref):
    import torch

    grid = gvl.Dataset.from_svar3(svar3, _BED, ref).with_len(_LEN)
    r, s = _cells(grid)
    grid = grid.with_landmarks(_LANDMARKS)
    table = _BED[r].with_columns(
        sample=pl.Series(np.array(_SAMPLES)[s]),
        sites=pl.Series(_LANDMARKS[r].tolist()),
        # The label names the cell; ``row`` tells repeats of a cell apart.
        label=pl.Series(r * 100 + s),
        row=pl.Series(1000 + np.arange(_N)),
    )
    pairs = gvl.PairDataset.from_svar3(svar3, table, ref, landmarks="sites")
    pairs = pairs.with_len(_LEN)
    assert pairs.table is not None

    def epochs(seed: int) -> list[list[int]]:
        dl = pairs.to_dataloader(
            batch_size=_BATCH,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            return_indices=True,
            **_kw(mode),
        )
        assert len(dl) == _N_BATCHES
        orders = []
        for _ in range(2):
            rows = []
            for haps, pos, idx in dl:
                idx = np.asarray(idx)
                assert idx.ndim == 1
                batch = pairs.table[idx]
                label = batch["label"].to_numpy()
                want_haps, want_pos = grid[label // 100, label % 100]
                for want in ((want_haps, want_pos), pairs[idx]):
                    _assert_same(np.asarray(haps), want[0])
                    np.testing.assert_array_equal(np.asarray(pos), want[1])
                rows.extend(batch["row"].to_list())
            # Every pair once, repeated cells included.
            assert sorted(rows) == table["row"].to_list() != rows
            orders.append(rows)
        assert orders[0] != orders[1]
        return orders

    assert epochs(0) == epochs(0) != epochs(1)


@pytest.mark.parametrize("mode", _MODES)
def test_shuffle_and_labels(stores, src, mode):
    _run(_check_shuffle_and_labels, mode, stores[1], src[1])


def _check_transform(mode, path, ref):
    pairs = _pairs(path, ref)
    labels = np.random.default_rng(1).permutation(_N)
    order = np.random.default_rng(2).permutation(_N).tolist()
    for return_indices in (True, False):
        dl = pairs.to_dataloader(
            batch_size=_BATCH,
            sampler=order,
            return_indices=return_indices,
            transform=(
                (lambda haps, idx: {"haps": haps, "y": labels[idx]})
                if return_indices
                else (lambda haps: {"haps": haps})
            ),
            **_kw(mode),
        )
        batches = list(dl)
        haps = np.concatenate([np.asarray(b["haps"]) for b in batches])
        _assert_same(haps, pairs[order])
        if return_indices:
            y = np.concatenate([np.asarray(b["y"]) for b in batches])
            np.testing.assert_array_equal(y, labels[order])


@pytest.mark.parametrize("mode", _MODES)
def test_transform(written_tracks, src, mode):
    _run(_check_transform, mode, written_tracks[1], src[1])


def _check_batches(pairs, dl, want: list[list[int]]) -> None:
    """``dl``, with ``return_indices=True``, yields the pairs ``want``."""
    batches = list(dl)
    assert [np.asarray(idx).tolist() for _, idx in batches] == want
    for haps, idx in batches:
        _assert_same(np.asarray(haps), pairs[np.asarray(idx)])


def _check_samplers(mode, path, ref):
    import torch.utils.data as td

    pairs = _pairs(path, ref)
    # A sampler may skip and repeat pairs.
    order = [31, 4, 4, 0, 37, 12, 9, 25, 1, 30, 18, 4, 6, 22, 11, 2, 35]
    kw = {"return_indices": True, **_kw(mode)}
    want = [order[:7], order[7:14], order[14:]]
    for drop_last in (False, True):
        dl = pairs.to_dataloader(
            batch_size=_BATCH, sampler=order, drop_last=drop_last, **kw
        )
        n = 2 if drop_last else 3
        assert len(dl) == n
        _check_batches(pairs, dl, want[:n])
    # A BatchSampler decides the batches by itself.
    dl = pairs.to_dataloader(sampler=td.BatchSampler(order, 5, False), **kw)
    assert len(dl) == 4
    _check_batches(pairs, dl, [order[i : i + 5] for i in range(0, 17, 5)])


@pytest.mark.parametrize("mode", _MODES)
def test_samplers(written_tracks, src, mode):
    _run(_check_samplers, mode, written_tracks[1], src[1])


def _check_uneven_batch_sampler(mode, path, ref):
    pairs = _pairs(path, ref)
    kw = {"return_indices": True, **_kw(mode)}
    uneven = [[8, 3, 5], [1], [20, 2]]
    dl = pairs.to_dataloader(sampler=uneven, **kw)
    if mode is None:
        _check_batches(pairs, dl, uneven)
    else:
        with pytest.raises(ValueError, match="same size"):
            next(iter(dl))
    short_final = [[8, 3, 5], [1, 20, 2], [6]]
    _check_batches(pairs, pairs.to_dataloader(sampler=short_final, **kw), short_final)


@pytest.mark.parametrize("mode", _MODES)
def test_uneven_batch_sampler(written_tracks, src, mode):
    _run(_check_uneven_batch_sampler, mode, written_tracks[1], src[1])


def _rows(haps, tracks, pos) -> list[str]:
    """The contents of each instance of a batch.

    Tracks are flattened because ``double_buffered`` drops the track axis of ragged
    tracks, for a ``Dataset`` too: (batch, ploidy, length), not (batch, 1, ploidy, length).
    """
    tracks = [ak.flatten(t, axis=None).to_list() for t in tracks.to_ak()]
    return [
        repr(row)
        for row in zip(haps.to_ak().to_list(), tracks, pos.tolist(), strict=True)
    ]


@contextmanager
def _several_chunks():
    """Check that each epoch of a buffered loader has several chunks.

    Also that a batch of the largest instances fits, so that no order can raise.
    """
    from genvarloader._torch import EpochPlanner

    chunks = []
    original = EpochPlanner.draw

    def spy(self):
        idx, plan = original(self)
        worst = np.sort(self.bytes_per_instance)[-_BATCH:].sum()
        assert worst <= self.slot_bytes
        chunks.append(len(list(plan)))
        return idx, plan

    with mock.patch.object(EpochPlanner, "draw", spy):
        yield
    assert chunks and min(chunks) > 1, chunks


def _check_landmarks_and_tracks(mode, path, ref):
    r, s = _cells(_haps(path, ref))
    ds = gvl.Dataset.open(path, reference=ref).with_seqs("haplotypes")
    ds = ds.with_tracks("bw").with_landmarks(_LANDMARKS)
    # Ragged haplotypes and tracks, so sizes differ between pairs.
    dl = gvl.PairDataset(ds, r, s).to_dataloader(
        batch_size=_BATCH,
        shuffle=True,
        return_indices=True,
        mode=mode,
        # An epoch is 20 to 21 kB and the largest possible batch 4.6 kB.
        buffer_bytes=10_000 if mode == "double_buffered" else 5_000,
    )
    seen, rows = [], []
    with nullcontext() if mode is None else _several_chunks():
        batches = list(dl)
    for haps, tracks, pos, idx in batches:
        idx, pos = np.asarray(idx), np.asarray(pos)
        want_haps, want_tracks, want_pos = ds[r[idx], s[idx]]
        _assert_same(haps, want_haps)
        _assert_same(tracks, want_tracks)
        assert (want_pos >= 0).any()
        np.testing.assert_array_equal(pos, want_pos)
        seen.extend(idx.tolist())
        rows.extend(_rows(haps, tracks, pos))
    assert sorted(seen) == list(range(_N)) != seen
    # The contents cover every pair too, whatever the indices say.
    want_rows = _rows(*ds[r, s])
    assert len(set(want_rows)) == _N_UNIQUE
    assert sorted(rows) == sorted(want_rows)


@pytest.mark.parametrize("mode", _MODES)
def test_landmarks_and_tracks(written_tracks, src, mode):
    _run(_check_landmarks_and_tracks, mode, written_tracks[1], src[1])


def _check_variants(mode, path, ref):
    r, s = _cells(_haps(path, ref))
    fields = ["alt", "ilen", "start", "ref"]
    ds = gvl.Dataset.open(path, reference=ref, var_fields=fields).with_tracks(False)
    ds = ds.with_seqs("variants")
    dl = gvl.PairDataset(ds, r, s).to_dataloader(
        batch_size=_BATCH,
        shuffle=True,
        return_indices=True,
        mode=mode,
        # An epoch is 2.0 kB and the largest possible batch 0.8 kB, or 6.7 and
        # 2.2 kB with the offsets that ``double_buffered`` counts.
        buffer_bytes=5_000 if mode == "double_buffered" else 1_000,
    )

    def contents(rv) -> list[str]:
        """The variants of each instance of a batch, all fields together."""
        assert set(rv.fields) == set(fields)
        return [
            repr([[[v[f] for f in fields] for v in hap] for hap in row])
            for row in rv.to_ak().to_list()
        ]

    seen, rows = [], []
    with nullcontext() if mode is None else _several_chunks():
        batches = list(dl)
    for rv, idx in batches:
        idx = np.asarray(idx)
        got = contents(rv)
        assert got == contents(ds[r[idx], s[idx]])
        seen.extend(idx.tolist())
        rows.extend(got)
    assert sorted(seen) == list(range(_N)) != seen
    want_rows = contents(ds[r, s])
    assert len(set(want_rows)) > _N_UNIQUE // 2
    assert sorted(rows) == sorted(want_rows)


@pytest.mark.parametrize("mode", _MODES)
def test_variants(written_tracks, src, mode):
    _run(_check_variants, mode, written_tracks[1], src[1])


def _check_never_sizes_the_grid(mode, path, ref):
    ds = _haps(path, ref).with_len("variable")
    r, s = (x[:10] for x in _cells(_haps(path, ref)))
    pairs = gvl.PairDataset(ds, r, s)
    sizes = []
    original = gvl.Dataset._output_bytes_per_instance

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        sizes.append(out.size)
        return out

    with mock.patch.object(gvl.Dataset, "_output_bytes_per_instance", spy):
        dl = pairs.to_dataloader(batch_size=4, shuffle=True, mode=mode)
        for _ in range(2):
            assert sum(len(batch) for batch in dl) == len(pairs)
    assert sizes == ([] if mode is None else [len(pairs)])


@pytest.mark.parametrize("mode", _MODES)
def test_never_sizes_the_grid(written_tracks, src, mode):
    _run(_check_never_sizes_the_grid, mode, written_tracks[1], src[1])


def test_chunks_use_each_pairs_size(written_tracks, src):
    from genvarloader._torch import EpochPlanner, get_sampler

    ds = _haps(written_tracks[1], src[1]).with_len("ragged")
    r, s = _cells(_haps(written_tracks[1], src[1]))
    order = np.random.default_rng(3).permutation(_N)
    sampler = get_sampler(_N, _BATCH)
    sampler.sampler = order.tolist()
    idx, plan = EpochPlanner(ds, sampler, False, 10_000, pairs=(r, s)).draw()
    np.testing.assert_array_equal(idx, order)
    np.testing.assert_array_equal(plan.r_idx, r[order])
    np.testing.assert_array_equal(plan.s_idx, s[order])
    want = ds._output_bytes_per_instance()[r[order], s[order]]
    assert len(np.unique(want)) > 5
    np.testing.assert_array_equal(plan.bytes_per_instance, want)


@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_buffered_rejects_deferred(written_tracks, src, mode):
    ds = _haps(written_tracks[1], src[1]).with_seqs(gvl.HapOpt(deferred=True))
    with pytest.raises(ValueError, match="mode=") as want:
        ds.to_dataloader(mode=mode)
    with pytest.raises(ValueError) as got:
        gvl.PairDataset(ds, [0], [0]).to_dataloader(mode=mode)
    assert str(got.value) == str(want.value)


def test_signature_matches_dataset():
    pair, ds = (
        inspect.signature(cls.to_dataloader) for cls in (gvl.PairDataset, gvl.Dataset)
    )
    assert pair == ds


def _check_spawned_worker(ctx, path, ref):
    pairs = _pairs(path, ref)
    order = np.random.default_rng(4).permutation(_N).tolist()
    dl = pairs.to_dataloader(
        batch_size=_BATCH,
        sampler=order,
        num_workers=1,
        multiprocessing_context=ctx,
        return_indices=True,
    )
    _check_batches(pairs, dl, [order[i : i + _BATCH] for i in range(0, _N, _BATCH)])


def test_spawned_worker(written_tracks, src):
    _run(_check_spawned_worker, "spawn", written_tracks[1], src[1])


@pytest.fixture(scope="module")
def two_track_pairs_path(stores, tmp_path_factory) -> Path:
    """Written SVAR3 dataset with 2 tracks for PairDataset ragged track shape tests (#491)."""
    d = tmp_path_factory.mktemp("pair_two_tracks")
    t1 = _BED.select(
        "chrom", "chromStart", "chromEnd", pl.lit(1.0, pl.Float32).alias("score")
    )
    t2 = _BED.select(
        "chrom", "chromStart", "chromEnd", pl.lit(2.0, pl.Float32).alias("score")
    )
    out = d / "two_tracks.gvl"
    gvl.write(out, _BED, variants=stores[1], annot_tracks={"t1": t1, "t2": t2})
    return out


def _check_ragged_track_shapes(mode, path, ref, output_format, seq_kind, tracks_csv):
    tracks = tracks_csv.split(",")
    ds = (
        gvl.Dataset.open(path, reference=ref)
        .with_seqs(seq_kind)
        .with_tracks(tracks)
        .with_output_format(output_format)
        .with_settings(deterministic=True)
    )
    r = np.arange(_BED.height, dtype=np.intp)
    s = np.arange(_BED.height, dtype=np.intp) % 3
    pairs = gvl.PairDataset(ds, r, s)
    batch_size = 4
    expected = list(
        pairs.to_dataloader(batch_size=batch_size, shuffle=False, drop_last=True)
    )
    actual = list(
        pairs.to_dataloader(
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            mode=mode,
            buffer_bytes=4 * 1024 * 1024,
        )
    )
    assert len(actual) == len(expected) > 0
    for (s_exp, t_exp), (s_act, t_act) in zip(expected, actual):
        assert s_act.shape == s_exp.shape
        assert t_act.shape == t_exp.shape
        np.testing.assert_array_equal(t_act.data, t_exp.data)
        np.testing.assert_array_equal(t_act.offsets, t_exp.offsets)


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("output_format", ["ragged", "flat"])
@pytest.mark.parametrize("seq_kind", ["haplotypes", "reference"])
@pytest.mark.parametrize("tracks", ["t1", "t1,t2"])
def test_pair_ragged_track_shapes_all_modes(
    two_track_pairs_path, src, mode, output_format, seq_kind, tracks
):
    """Regression #491: PairDataset preserves ragged/flat track axis across all loader modes."""
    _run(
        _check_ragged_track_shapes,
        mode,
        two_track_pairs_path,
        src[1],
        output_format,
        seq_kind,
        tracks,
    )
