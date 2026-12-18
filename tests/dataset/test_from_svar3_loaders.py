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
import json
import pickle
import subprocess
import sys
import traceback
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


def _batch_main(cases: list[list], forkserver: bool) -> None:
    """Run every ``(kind, which, svar3, ref, path)`` case in this one interpreter.

    Each case that starts processes used to get its own fresh interpreter, and
    paying the genvarloader/torch import per case dominated this module. Cases
    run in order; a failure is recorded and the rest still run. The last stdout
    line is ``RESULT <json>``: ``{"kind/which": traceback or null}``.
    """
    if forkserver:
        # Producers (not DataLoader workers) are forked from one preloaded
        # forkserver instead of each re-importing everything via spawn.
        import multiprocessing as mp

        from tests._fast_producers import forkserver_get_context

        mp.get_context = forkserver_get_context()
    results: dict[str, str | None] = {}
    for kind, which, svar3, ref, path in cases:
        try:
            _loader_main(kind, which, svar3, ref, path)
            results[f"{kind}/{which}"] = None
        except BaseException:
            results[f"{kind}/{which}"] = traceback.format_exc()[-4000:]
    print("RESULT " + json.dumps(results))


def _run_batch(cases: list[tuple], forkserver: bool) -> dict[str, str | None]:
    """Run ``cases`` via :func:`_batch_main` in one fresh interpreter (a hang fails
    after 600 s); returns ``{"kind/which": error or None}``."""
    cases = [
        [k, w, str(s), str(r), None if p is None else str(p)] for k, w, s, r, p in cases
    ]
    code = (
        "from tests.dataset.test_from_svar3_loaders import _batch_main; "
        f"_batch_main({cases!r}, {forkserver!r})"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"loader batch {[c[:2] for c in cases]} hung")
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("RESULT ")]
    if res.returncode != 0 or not lines:
        pytest.fail(f"loader batch crashed:\n{res.stderr[-4000:]}")
    return json.loads(lines[-1][len("RESULT ") :])


def _assert_ok(results: dict[str, str | None], kind: str, which: str) -> None:
    assert results[f"{kind}/{which}"] is None, results[f"{kind}/{which}"]


@pytest.fixture(scope="module")
def named(stores, tmp_path_factory) -> Path:
    """The parity BED, with a ``name`` column, written via SVAR3."""
    _, svar3 = stores
    path = tmp_path_factory.mktemp("svar3_loaders") / "named.gvl"
    gvl.write(path, _NAMED_BED, variants=svar3, max_jitter=_MAX_JITTER)
    return path


@pytest.fixture(scope="module")
def producer_runs(stores, src, written, named, spliced_path):
    """Every buffered / double_buffered loader case, run in one interpreter."""
    _, ref = src
    _, svar3 = stores
    _, p3 = written
    return _run_batch(
        [
            ("buffered", "from_svar3", svar3, ref, None),
            ("double_buffered", "from_svar3", svar3, ref, None),
            ("double_buffered", "subset", svar3, ref, None),
            ("double_buffered", "named", svar3, ref, named),
            ("double_buffered", "written", svar3, ref, p3),
            ("double_buffered", "unspliced_written", svar3, ref, spliced_path),
            ("double_buffered", "unspliced_from_svar3", svar3, ref, spliced_path),
        ],
        forkserver=True,
    )


@pytest.fixture(scope="module")
def worker_runs(stores, src, written):
    """The DataLoader-worker cases (real fork / spawn), run in one interpreter.

    ``fork`` goes first, before this interpreter has touched any reader.
    """
    _, ref = src
    _, svar3 = stores
    _, p3 = written
    return _run_batch(
        [
            ("fork", "from_svar3", svar3, ref, None),
            ("spawn", "from_svar3", svar3, ref, None),
            ("spawn", "written", svar3, ref, p3),
        ],
        forkserver=False,
    )


@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_from_svar3_prefetch_modes(producer_runs, mode):
    _assert_ok(producer_runs, mode, "from_svar3")


@pytest.mark.parametrize("ctx", ["fork", "spawn"])
def test_from_svar3_workers(worker_runs, ctx):
    _assert_ok(worker_runs, ctx, "from_svar3")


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
def test_written_dataset_loaders(written, producer_runs, worker_runs, kind):
    """Regression: the ``WrittenRecipe`` producer path, and spawned workers on a
    written dataset (its indexer and reference pickle too)."""
    _, p3 = written
    assert isinstance(gvl.Dataset.open(p3)._recipe, WrittenRecipe)
    _assert_ok(worker_runs if kind == "spawn" else producer_runs, kind, "written")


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


def test_producer_replays_length_and_subset(stores, src, producer_runs):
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
    _assert_ok(producer_runs, "double_buffered", "subset")


def test_written_named_double_buffered(producer_runs):
    _assert_ok(producer_runs, "double_buffered", "named")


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
def test_unspliced_view_double_buffered(producer_runs, which):
    """Regression: ``mode="double_buffered"`` on an unspliced view of a
    ``splice_info`` dataset yields exactly ``ds[:, :]``."""
    _assert_ok(producer_runs, "double_buffered", which)


def test_spliced_double_buffered_still_rejected(spliced_path, src):
    from genvarloader._double_buffered_loader import _build_producer_schema

    _, ref = src
    ds = gvl.Dataset.open(spliced_path, reference=ref, splice_info=_SPLICE)
    with pytest.raises(ValueError, match="splice_info"):
        _build_producer_schema(ds)
