"""Typed output options passed to ``Dataset.with_seqs`` (``HapOpt``)."""

from __future__ import annotations

import numpy as np
import pytest

import genvarloader as gvl
from tests.dataset import test_svar3_dataset as _fx

src = _fx.src
stores = _fx.stores
written = _fx.written


@pytest.fixture(scope="module")
def svar1_ds(written, src):
    """A small SVAR1-backed dataset with haplotypes and a reference."""
    _, ref = src
    p1, _ = written
    return gvl.Dataset.open(p1, reference=ref)


def test_hapopt_invalid_combos():
    with pytest.raises(ValueError, match="deferred"):
        gvl.HapOpt(device="cpu", deferred=True)
    with pytest.raises(ValueError, match="translate"):
        gvl.HapOpt(translate=True)


def test_hapopt_valid_combos():
    assert gvl.HapOpt() == gvl.HapOpt(device=None, deferred=False, translate=False)
    assert gvl.HapOpt(deferred=True, translate=True).translate


def test_hapopt_device_normalized_to_str():
    torch = pytest.importorskip("torch")
    opt = gvl.HapOpt(device=torch.device("cpu"))
    assert opt.device == "cpu" and isinstance(opt.device, str)


def test_hapopt_device_requires_gpu_extra(monkeypatch):
    from genvarloader._gpu import _deps

    def _missing():
        raise ImportError("gpu extra missing")

    monkeypatch.setattr(_deps, "_require_gpu_extra", _missing)
    with pytest.raises(ImportError):
        gvl.HapOpt(device="cpu")
    # Deferred alone needs neither torch nor triton.
    gvl.HapOpt(deferred=True)


def test_hapopt_default_equals_haplotypes_string(svar1_ds):
    a = svar1_ds.with_seqs("haplotypes")[0, 0]
    b = svar1_ds.with_seqs(gvl.HapOpt())[0, 0]
    assert np.array_equal(np.asarray(a.data), np.asarray(b.data))


def test_hapopt_sets_haplotypes_kind(svar1_ds):
    ds = svar1_ds.with_seqs("reference").with_seqs(gvl.HapOpt())
    assert ds._seqs_kind == "haplotypes"


def test_hapopt_device_on_svar1_raises(svar1_ds):
    with pytest.raises(ValueError, match="SparseVar3"):
        svar1_ds.with_seqs(gvl.HapOpt(deferred=True))


@pytest.mark.parametrize("kw", ["hap_build", "hap_device", "hap_translate"])
def test_with_settings_rejects_gpu_kwargs(svar1_ds, kw):
    with pytest.raises(TypeError):
        svar1_ds.with_settings(**{kw: None})
