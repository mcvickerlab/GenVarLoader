"""Every ``to_dataloader`` mode on a write-free ``Dataset.from_svar3`` dataset.

Loader producers (``mode="double_buffered"``) and spawned DataLoader workers
rebuild the dataset in another process: the producer from the dataset's
picklable recipe, a spawned worker by unpickling the dataset (``Svar3Haps``
reopens its store). Every loader must yield exactly ``ds[:, :]`` in sampler
order.

Each test that starts processes runs its loader in a fresh interpreter with a
timeout (pytest-timeout is not installed), so a hang fails instead of blocking.
"""

from __future__ import annotations

import dataclasses
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from genvarloader._dataset._reconstruct import _build_reconstructor
from genvarloader._dataset._recipe import WrittenRecipe
from genvarloader._dataset._svar3_haps import Svar3Haps
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _MAX_JITTER, _assert_same

pytest.importorskip("torch")

# The parity module's fixtures (the source BCF/FASTA, the stores, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written

_ROOT = Path(__file__).parents[2]
_NAMED_BED = _BED.with_columns(name=pl.format("r{}", pl.int_range(pl.len())))


def _from_svar3(svar3, ref):
    return (
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, max_jitter=_MAX_JITTER)
        .with_seqs("haplotypes")
        .with_len(50)
    )


def _open_named(path, svar3, ref):
    """A written dataset opened with ``region_names`` and an ``svar3`` override."""
    return (
        gvl.Dataset.open(path, reference=ref, region_names="name", svar3=svar3)
        .with_seqs("haplotypes")
        .with_len(50)
    )


def _expected(ds) -> np.ndarray:
    """``ds[:, :]`` flattened to sampler order (region-major)."""
    a = ds[:, :]
    return a.reshape(-1, *a.shape[2:])


def _collect(dl) -> np.ndarray:
    return np.concatenate([np.asarray(b) for b in dl])


def _build(which: str, svar3: str, ref: str, path: str | None):
    if which == "from_svar3":
        return _from_svar3(svar3, ref)
    if which == "subset":
        return _from_svar3(svar3, ref).subset_to(
            regions=[5, 0, 9], samples=["S2", "S0"]
        )
    if which == "named":
        return _open_named(path, svar3, ref)
    if which == "written":
        return (
            gvl.Dataset.open(path, reference=ref).with_seqs("haplotypes").with_len(50)
        )
    if which == "unspliced_written":
        return _unspliced(gvl.Dataset.open(path, reference=ref, splice_info=_SPLICE))
    if which == "unspliced_from_svar3":
        return _unspliced(
            gvl.Dataset.from_svar3(
                svar3, _parity._SPLICE_BED, reference=ref, splice_info=_SPLICE
            )
        )
    raise ValueError(which)


_SPLICE = ("transcript_id", "exon_number")


def _unspliced(ds):
    """A dataset opened with ``splice_info`` whose splice is then turned off."""
    assert ds.is_spliced
    ds = ds.with_settings(splice_info=False).with_seqs("haplotypes").with_len(10)
    assert not ds.is_spliced
    return ds


def _loader_main(
    kind: str, which: str, svar3: str, ref: str, path: str | None = None
) -> None:
    """Run in a fresh interpreter by :func:`_run`; raises on any mismatch."""
    ds = _build(which, svar3, ref, path)
    if kind in ("buffered", "double_buffered"):
        dl = ds.to_dataloader(batch_size=4, mode=kind)
    else:
        dl = ds.to_dataloader(batch_size=4, num_workers=2, multiprocessing_context=kind)
    _assert_same(_collect(dl), _expected(ds))
    # A second epoch reuses the producer / respawns the workers.
    _assert_same(_collect(dl), _expected(ds))


def _run(kind: str, which: str, svar3, ref, path=None) -> None:
    """Run :func:`_loader_main` in a fresh interpreter; a hang fails after 300 s."""
    args = ", ".join(repr(None if a is None else str(a)) for a in (svar3, ref, path))
    code = (
        "from tests.dataset.test_from_svar3_loaders import _loader_main; "
        f"_loader_main({kind!r}, {which!r}, {args})"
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
        pytest.fail(f"loader {kind!r} on {which!r} hung")
    assert res.returncode == 0, res.stderr[-4000:]


@pytest.fixture(scope="module")
def named(stores, tmp_path_factory) -> Path:
    """The parity BED, with a ``name`` column, written via SVAR3."""
    _, svar3 = stores
    path = tmp_path_factory.mktemp("svar3_loaders") / "named.gvl"
    gvl.write(path, _NAMED_BED, variants=svar3, max_jitter=_MAX_JITTER)
    return path


@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_from_svar3_prefetch_modes(stores, src, mode):
    _, ref = src
    _, svar3 = stores
    _run(mode, "from_svar3", svar3, ref)


@pytest.mark.parametrize("ctx", ["fork", "spawn"])
def test_from_svar3_workers(stores, src, ctx):
    _, ref = src
    _, svar3 = stores
    _run(ctx, "from_svar3", svar3, ref)


def test_svar3haps_pickle_roundtrip(stores, src):
    _, ref = src
    _, svar3 = stores
    fds = _from_svar3(svar3, ref)
    h = fds._seqs
    assert isinstance(h, Svar3Haps)
    h2 = pickle.loads(pickle.dumps(h))
    assert isinstance(h2, Svar3Haps)
    assert h2.store is not h.store
    assert h2.store_path == h.store_path
    on_h2 = dataclasses.replace(
        fds, _seqs=h2, _recon=_build_reconstructor(h2, fds._tracks, fds._seqs_kind)
    )
    _assert_same(on_h2[:, :], fds[:, :])
    # The whole dataset pickles too (what a spawned DataLoader worker receives).
    _assert_same(pickle.loads(pickle.dumps(fds))[:, :], fds[:, :])


@pytest.mark.parametrize("kind", ["double_buffered", "spawn"])
def test_written_dataset_loaders(written, stores, src, kind):
    """Regression: the ``WrittenRecipe`` producer path, and spawned workers on a
    written dataset (its indexer and reference pickle too)."""
    _, ref = src
    _, p3 = written
    _, svar3 = stores
    assert isinstance(gvl.Dataset.open(p3)._recipe, WrittenRecipe)
    _run(kind, "written", svar3, ref, p3)


def test_written_recipe_keeps_open_state(named, stores, src):
    """``region_names`` and store overrides survive the producer rebuild."""
    from genvarloader._double_buffered_loader import _build_producer_schema
    from genvarloader._producer import _apply_schema

    _, ref = src
    _, svar3 = stores
    ds = _open_named(named, svar3, ref)
    recipe = ds._recipe
    assert recipe == WrittenRecipe(named, svar3=Path(svar3), region_names="name")
    again = _apply_schema(
        pickle.loads(pickle.dumps(recipe)).open(ds._seqs.reference),
        _build_producer_schema(ds),
    )
    assert again._seqs.store_path == ds._seqs.store_path
    _assert_same(again["r3", "S1"], ds[3, 1])
    _assert_same(again[:, :], ds[:, :])


def test_producer_replays_length_and_subset(stores, src):
    """The producer sees the parent's output length and subset (indices are positions in it)."""
    from genvarloader._double_buffered_loader import _build_producer_schema
    from genvarloader._producer import _apply_schema

    _, ref = src
    _, svar3 = stores
    ds = _from_svar3(svar3, ref).subset_to(regions=[5, 0, 9], samples=["S2", "S0"])
    again = _apply_schema(
        ds._recipe.open(ds._seqs.reference), _build_producer_schema(ds)
    )
    assert again.shape == ds.shape == (3, 2)
    _assert_same(again[:, :], ds[:, :])
    _run("double_buffered", "subset", svar3, ref)


def test_written_named_double_buffered(named, stores, src):
    _, ref = src
    _, svar3 = stores
    _run("double_buffered", "named", svar3, ref, named)


def test_written_recipe_splice_info(stores, src, tmp_path):
    """A rebuilt written dataset is spliced like the original (as ``Svar3Recipe``)."""
    _, ref = src
    _, svar3 = stores
    bed = _parity._SPLICE_BED
    path = tmp_path / "spliced.gvl"
    gvl.write(path, bed, variants=svar3, max_jitter=_MAX_JITTER)
    splice = ("transcript_id", "exon_number")
    ds = gvl.Dataset.open(path, reference=ref, splice_info=splice)
    assert ds._recipe == WrittenRecipe(path, splice_info=splice)
    again = pickle.loads(pickle.dumps(ds._recipe)).open(ds._seqs.reference)
    assert again.is_spliced
    _assert_same(again.with_seqs("haplotypes")[:, :], ds.with_seqs("haplotypes")[:, :])


@pytest.fixture(scope="module")
def spliced_path(stores, tmp_path_factory) -> Path:
    """The splice BED written via SVAR3."""
    _, svar3 = stores
    path = tmp_path_factory.mktemp("svar3_loaders_spliced") / "spliced.gvl"
    gvl.write(path, _parity._SPLICE_BED, variants=svar3, max_jitter=_MAX_JITTER)
    return path


@pytest.mark.parametrize("which", ["unspliced_written", "unspliced_from_svar3"])
def test_unspliced_view_schema_roundtrip(spliced_path, stores, src, which):
    """Regression: a recipe carrying ``splice_info`` replays ``splice_info=False``.

    The recipe re-splices on open; the producer schema must turn it back off
    so the producer sees the parent's unspliced rows, not the spliced ones.
    """
    from genvarloader._double_buffered_loader import _build_producer_schema
    from genvarloader._producer import _apply_schema

    _, ref = src
    _, svar3 = stores
    ds = _build(which, str(svar3), str(ref), str(spliced_path))
    assert ds._recipe.splice_info == _SPLICE
    schema = _build_producer_schema(ds)
    again = _apply_schema(
        pickle.loads(pickle.dumps(ds._recipe)).open(ds._seqs.reference), schema
    )
    assert again.is_spliced is False
    assert again.shape == ds.shape
    _assert_same(again[:, :], ds[:, :])


@pytest.mark.parametrize("which", ["unspliced_written", "unspliced_from_svar3"])
def test_unspliced_view_double_buffered(spliced_path, stores, src, which):
    """Regression: ``mode="double_buffered"`` on an unspliced view of a
    ``splice_info`` dataset yields exactly ``ds[:, :]``."""
    _, ref = src
    _, svar3 = stores
    _run("double_buffered", which, svar3, ref, spliced_path)


def test_spliced_double_buffered_still_rejected(spliced_path, src):
    from genvarloader._double_buffered_loader import _build_producer_schema

    _, ref = src
    ds = gvl.Dataset.open(spliced_path, reference=ref, splice_info=_SPLICE)
    with pytest.raises(ValueError, match="splice_info"):
        _build_producer_schema(ds)
