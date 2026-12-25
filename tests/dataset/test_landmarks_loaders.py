"""``Dataset.with_landmarks`` through every ``to_dataloader`` mode.

Every loader must yield what ``ds[...]`` does. Tests that start processes run
their loader in a fresh interpreter with a timeout (pytest-timeout is not
installed), so a hang fails instead of blocking.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import genvarloader as gvl
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _assert_same

pytest.importorskip("torch")

# The parity module's fixtures (the store pair, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written
written_tracks = _parity.written_tracks

_ROOT = Path(__file__).parents[2]
_BATCH = 7
_PLOIDY = 2
# Enough landmarks that ``pos`` alone outgrows a shared-memory slot's fixed slack,
# so a slot sized without it overflows.
_MANY = 512
# Not in on-disk (sorted) order, so the two region orders differ.
_SHUFFLED_BED = _BED[np.random.default_rng(0).permutation(_BED.height)]


@pytest.fixture(scope="module")
def written_shuffled(stores, written_tracks, tmp_path_factory) -> Path:
    """``_SHUFFLED_BED`` written from SVAR3 with ``written_tracks``' BigWigs."""
    bws = {s: str(written_tracks[1].parent / f"{s}.bw") for s in ("S0", "S1", "S2")}
    path = tmp_path_factory.mktemp("landmarks_shuffled") / "svar3.gvl"
    gvl.write(
        path,
        _SHUFFLED_BED,
        variants=stores[1],
        tracks=gvl.BigWigs("bw", bws),
        max_jitter=_parity._MAX_JITTER,
    )
    return path


def _coords(K: int, bed=_BED) -> np.ndarray:
    """``(R, K)`` coordinates from 2 bp into each region onwards."""
    return bed["chromStart"].to_numpy()[:, None] + 2 + np.arange(K)


def _open(path, ref):
    return gvl.Dataset.open(path, reference=ref).with_seqs("haplotypes")


def _flatten(a: np.ndarray) -> np.ndarray:
    """``(regions, samples, ...)`` to sampler order (region-major)."""
    return a.reshape(a.shape[0] * a.shape[1], *a.shape[2:])  # -1 fails for K = 0


def _run(func, *args) -> None:
    """Call ``func(*args)`` (a function of this module) in a fresh interpreter."""
    code = (
        f"from tests.dataset.test_landmarks_loaders import {func.__name__} as f; "
        f"f(*{args!r})"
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
        pytest.fail(f"{func.__name__}{args} hung")
    assert res.returncode == 0, res.stderr[-4000:]


def _check_matches_indexing(path: str, ref: str, mode, n_landmarks: int, **kw):
    ds = _open(path, ref).with_len(50).with_landmarks(_coords(n_landmarks))
    haps, pos = ds[:, :]
    assert pos.shape[-1] == n_landmarks
    assert n_landmarks == 0 or (pos >= 0).any()
    dl = ds.to_dataloader(batch_size=_BATCH, mode=mode, **kw)
    # A second epoch reuses the producer / respawns the workers.
    for _ in range(2):
        batches = list(dl)
        assert len(batches) == -(-len(ds) // _BATCH) > 1
        got_haps, got_pos = (
            np.concatenate([np.asarray(x) for x in xs])
            for xs in zip(*batches, strict=True)
        )
        _assert_same(got_haps, _flatten(haps))
        assert got_pos.dtype == np.int32
        np.testing.assert_array_equal(got_pos, _flatten(pos))


@pytest.mark.parametrize("n_landmarks", [0, 3, _MANY])
@pytest.mark.parametrize("mode", [None, "buffered", "double_buffered"])
def test_loader_matches_indexing(written, src, mode, n_landmarks):
    args = str(written[1]), str(src[1]), mode, n_landmarks
    if mode == "double_buffered":
        _run(_check_matches_indexing, *args)
    else:
        _check_matches_indexing(*args)


def _check_shuffled_indices(path: str, ref: str, mode):
    ds = _open(path, ref).with_len(50).with_landmarks(_coords(3))
    dl = ds.to_dataloader(
        batch_size=_BATCH,
        shuffle=True,
        return_indices=True,
        # The transform gets the data and the indices, with ``pos`` after the haplotypes.
        transform=lambda haps, pos, r_idx, s_idx: (r_idx, s_idx, pos, haps),
        mode=mode,
    )
    orders = []
    for _ in range(2):
        seen = []
        for r_idx, s_idx, pos, haps in dl:
            r_idx, s_idx = np.asarray(r_idx), np.asarray(s_idx)
            want_haps, want_pos = ds[r_idx, s_idx]
            _assert_same(np.asarray(haps), want_haps)
            np.testing.assert_array_equal(np.asarray(pos), want_pos)
            seen.extend(np.ravel_multi_index((r_idx, s_idx), ds.shape).tolist())
        assert sorted(seen) == list(range(len(ds)))
        orders.append(seen)
    assert orders[0] != orders[1] != sorted(orders[1])


@pytest.mark.parametrize("mode", [None, "buffered", "double_buffered"])
def test_shuffled_indices_and_transform(written, src, mode):
    args = str(written[1]), str(src[1]), mode
    if mode == "double_buffered":
        _run(_check_shuffled_indices, *args)
    else:
        _check_shuffled_indices(*args)


def _check_subset(path: str, ref: str, tracks: bool):
    ds = _open(path, ref).with_tracks("bw" if tracks else False)
    on_disk = ds._idxer.full_region_idxs
    assert not np.array_equal(on_disk, np.arange(ds.n_regions)), "BED is sorted"
    ds = ds.with_landmarks(_coords(_MANY, _SHUFFLED_BED)).subset_to(
        regions=[5, 0, 9], samples=["S2", "S0"]
    )
    # Ragged haplotypes (and tracks) next to the dense positions.
    batches = list(ds.to_dataloader(batch_size=4, mode="double_buffered"))
    assert len(batches) == 2
    for i, batch in enumerate(batches):
        r, s = np.unravel_index(np.arange(len(ds))[i * 4 : (i + 1) * 4], ds.shape)
        want = ds[r, s]
        assert len(batch) == len(want) == 2 + tracks
        for got, w in zip(batch[:-1], want[:-1], strict=True):
            _assert_same(got, w)
        assert (want[-1] >= 0).any()
        np.testing.assert_array_equal(np.asarray(batch[-1]), want[-1])


@pytest.mark.parametrize("tracks", [False, True])
def test_subset_double_buffered(written_shuffled, src, tracks):
    _run(_check_subset, str(written_shuffled), str(src[1]), tracks)


def test_spawned_worker(written, src):
    args = str(written[1]), str(src[1])
    _run(_check_spawned_worker, *args)


def _check_spawned_worker(path: str, ref: str):
    _check_matches_indexing(
        path, ref, None, 3, num_workers=1, multiprocessing_context="spawn"
    )


@pytest.mark.parametrize("include_offsets", [False, True])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
def test_bytes_per_instance(written, src, output_length, include_offsets):
    ds = _open(written[1], src[1]).with_len(output_length)
    without = ds._output_bytes_per_instance(include_offsets=include_offsets)
    for K in (0, 3):
        marked = ds.with_landmarks(_coords(K))
        got = marked._output_bytes_per_instance(include_offsets=include_offsets)
        assert got.shape == ds.shape
        np.testing.assert_array_equal(got - without, 4 * _PLOIDY * K)
        assert marked[0, 0][1].nbytes == 4 * _PLOIDY * K


@pytest.mark.parametrize("mode", [None, "buffered", "double_buffered"])
def test_unsupported_raises_at_construction(written, src, mode):
    ds = _open(written[1], src[1]).with_landmarks(_coords(3)).with_seqs("annotated")
    with pytest.raises(ValueError, match="'annotated'"):
        ds.to_dataloader(mode=mode)


@pytest.mark.parametrize("subset", [None, [3, 1, 0]])
def test_producer_breaks_sort_ties_differently(stores, src, subset):
    """Landmarks stay with their region if the producer orders equal regions otherwise.

    An SVAR3 recipe sorts the regions again in the producer, with an unstable sort.
    """
    from genvarloader._dataset import _from_svar3
    from genvarloader._double_buffered_loader import _build_producer_schema
    from genvarloader._producer import _apply_schema

    bed = _BED[[4, 0, 2, 4]]  # rows 0 and 3 are equal
    coords = _coords(3, bed)
    coords[3] += 10
    ds = gvl.Dataset.from_svar3(stores[1], bed, src[1]).with_landmarks(coords)
    if subset is not None:
        ds = ds.subset_to(regions=subset)

    prep_bed = _from_svar3._prep_bed

    def swap_ties(*args):
        sorted_bed, contigs, input_to_sorted = prep_bed(*args)
        input_to_sorted = np.array(input_to_sorted)
        input_to_sorted[[0, 3]] = input_to_sorted[[3, 0]]
        return sorted_bed, contigs, input_to_sorted

    with mock.patch.object(_from_svar3, "_prep_bed", swap_ties):
        rebuilt = ds._recipe.open(ds._seqs.reference)
    assert not np.array_equal(
        rebuilt._idxer.full_region_idxs, ds._idxer.full_region_idxs
    )
    again = _apply_schema(rebuilt, _build_producer_schema(ds))
    haps, pos = ds[:, :]
    got_haps, got_pos = again[:, :]
    _assert_same(got_haps, haps)
    np.testing.assert_array_equal(got_pos, pos)
