"""A device build without the ``gpu`` extra raises a clear ``ImportError``.

Lives in ``tests/unit`` (no torch/triton needed): ``importlib.util.find_spec`` is
patched to report torch and triton missing, and every device entry point must
fail at setting time with a message naming ``genvarloader[gpu]``. A
``deferred=True`` payload alone needs neither and must keep working.
"""

import importlib.util

import genvarloader as gvl
import pytest
from genvarloader._gpu._payload import WindowPayload

_MSG = r"genvarloader\[gpu\]"
_real_find_spec = importlib.util.find_spec


@pytest.fixture
def no_gpu_extra(monkeypatch):
    def find_spec(name, *args, **kwargs):
        if name in ("torch", "triton"):
            return None
        return _real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


@pytest.fixture
def ds(phased_svar_gvl, reference):
    return gvl.Dataset.open(phased_svar_gvl, reference=reference).with_output_format(
        "flat"
    )


def _opt(**kw):
    return gvl.VarWindowOpt(
        flank_length=4, token_alphabet="ACGT", unknown_token=4, **kw
    )


def test_require_gpu_extra_message(no_gpu_extra):
    from genvarloader._gpu._deps import _require_gpu_extra

    with pytest.raises(ImportError, match=_MSG):
        _require_gpu_extra()


def test_var_window_opt_device(no_gpu_extra):
    with pytest.raises(ImportError, match=_MSG):
        _opt(device="cuda")


def test_variants_opt_device(no_gpu_extra):
    with pytest.raises(ImportError, match=_MSG):
        gvl.VariantsOpt(
            flank_length=4, token_alphabet="ACGT", unknown_token=4, device="cuda"
        )


def test_hap_opt_device(no_gpu_extra):
    with pytest.raises(ImportError, match=_MSG):
        gvl.HapOpt(device="cuda")


def test_to_dataloader_device(no_gpu_extra, ds):
    d = ds.with_seqs(_opt())
    with pytest.raises(ImportError, match=_MSG):
        d.to_dataloader(device="cuda")


def test_gpu_reference_entry_points(no_gpu_extra, reference):
    from genvarloader._gpu._reference import get_gpu_reference

    with pytest.raises(ImportError, match=_MSG):
        gvl.GpuReference.from_reference(reference, "cuda")
    with pytest.raises(ImportError, match=_MSG):
        get_gpu_reference(reference, "cuda")


def test_build_windows_entry_points(no_gpu_extra, ds):
    pay = ds.with_seqs(_opt(deferred=True))[:, :]
    # deferred=True alone is numpy-only and must not need the extra.
    assert isinstance(pay, WindowPayload)
    with pytest.raises(ImportError, match=_MSG):
        pay.to_device(None)
    with pytest.raises(ImportError, match=_MSG):
        gvl.build_windows(pay, None)  # type: ignore[arg-type]
