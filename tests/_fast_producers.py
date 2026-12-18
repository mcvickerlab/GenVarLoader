"""Cheap ``mode="double_buffered"`` producers for tests.

The loader starts its producer with the ``spawn`` start method, so every loader
re-imports genvarloader/torch/numba in a fresh interpreter: several seconds
each, far more on a loaded host. That import, not the data, dominated the
loader tests. Tests that check loader *semantics* (parity, drop_last, cleanup)
don't test the start method, so they get producers forked from a *forkserver*
that preloads genvarloader once -- a clean process, so no inherited
rayon/numba thread state like a plain ``fork`` would carry.

Use in a test module::

    from tests._fast_producers import forkserver_producers, real_spawn  # noqa: F401

``forkserver_producers`` is autouse; a test that must exercise the real
``spawn`` path (e.g. env-var propagation to the producer) requests the
``real_spawn`` fixture to opt out.
"""

from __future__ import annotations

import multiprocessing as mp

import pytest


def forkserver_get_context():
    """A ``multiprocessing.get_context`` that maps ``"spawn"`` to a preloaded forkserver."""
    real_get_context = mp.get_context
    ctx = real_get_context("forkserver")
    ctx.set_forkserver_preload(["genvarloader"])

    def get_context(method=None):
        return ctx if method == "spawn" else real_get_context(method)

    return get_context


@pytest.fixture
def real_spawn():
    """Opt a test out of the forkserver shortcut: its producer is truly spawned."""


@pytest.fixture(autouse=True)
def forkserver_producers(request, monkeypatch):
    if "real_spawn" not in request.fixturenames:
        monkeypatch.setattr(mp, "get_context", forkserver_get_context())
