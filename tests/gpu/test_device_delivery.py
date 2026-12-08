"""Device delivery: ``ds[...]`` with a device, ``to_dataloader(device=)``, the cache.

The eager CPU path is the oracle: every device-built batch must equal it.
"""

import gc
from collections import namedtuple
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.utils.data as td

import genvarloader as gvl
from genvarloader._dataset._flat_variants import _FlatVariants, _FlatVariantWindows
from genvarloader._gpu._loader import DeviceDataLoader
from genvarloader._dataset._reference import Reference
from genvarloader._gpu._reference import (
    _GPU_REF_CACHE,
    _normalize_device,
    get_gpu_reference,
)

from .test_build_windows import _assert_fields_equal, _assert_obj_equal, _opt

_WINDOW_NAMES = ("ref_window", "alt_window", "ref", "alt")


@pytest.fixture
def ds(phased_svar_gvl, reference):
    return gvl.Dataset.open(phased_svar_gvl, reference=reference).with_output_format(
        "flat"
    )


def _assert_windows_equal(out, cpu, device):
    assert isinstance(out, _FlatVariantWindows)
    assert out.shape == cpu.shape
    for name in _WINDOW_NAMES:
        w, cw = getattr(out, name), getattr(cpu, name)
        assert (w is None) == (cw is None), name
        if cw is not None:
            assert isinstance(w.data, torch.Tensor)
            _assert_obj_equal(w, cw, device, name)
    _assert_fields_equal(out.fields, cpu.fields, device)


def _assert_flank_equal(out, cpu, device):
    assert isinstance(out, _FlatVariants)
    assert out.shape == cpu.shape
    assert isinstance(out.flank_tokens.data, torch.Tensor)
    _assert_obj_equal(out.flank_tokens, cpu.flank_tokens, device, "flank_tokens")
    _assert_fields_equal(out.fields, cpu.fields, device)


def _flank_ds(ds, **kw):
    return ds.with_seqs(
        gvl.VariantsOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4, **kw)
    )


def _check_payload(x):
    # Runs inside the DataLoader workers: they must hold a deferred CPU payload.
    assert isinstance(x, gvl.WindowPayload), type(x)
    return x


def _batch_indices(ds, i, batch_size):
    idx = np.arange(i * batch_size, min((i + 1) * batch_size, len(ds)))
    return np.unravel_index(idx, ds.shape)


def test_direct_getitem_device(ds, device):
    opt = _opt("window", "window", 4)
    cpu = ds.with_seqs(opt)[:, :]
    out = ds.with_seqs(replace(opt, device=device))[:, :]
    _assert_windows_equal(out, cpu, device)

    fcpu = _flank_ds(ds)[:, :]
    fout = _flank_ds(ds, device=device)[:, :]
    _assert_flank_equal(fout, fcpu, device)


def test_dataloader_device_workers(ds, device):
    opt = _opt("allele", "window", 4)
    eager = ds.with_seqs(opt)
    dev = ds.with_seqs(replace(opt, device=device))
    dl = dev.to_dataloader(batch_size=2, num_workers=2, transform=_check_payload)
    assert isinstance(dl, DeviceDataLoader)
    assert len(dl) == len(dl.loader) == -(-len(ds) // 2)
    assert len(dl.dataset) == len(ds)  # forwarded to the wrapped loader
    n = 0
    for i, batch in enumerate(dl):
        r, s = _batch_indices(ds, i, 2)
        _assert_windows_equal(batch, eager[r, s], device)
        n += 1
    assert n == len(dl) > 1

    # device= on an eager dataset is equivalent.
    dl = eager.to_dataloader(batch_size=2, num_workers=2, device=device)
    for i, batch in enumerate(dl):
        r, s = _batch_indices(ds, i, 2)
        _assert_windows_equal(batch, eager[r, s], device)


def test_svar3_dataloader_device_windows(ds3, device):
    opt = _opt("allele", "window", 4)
    eager = ds3.with_seqs(opt)
    dev = ds3.with_seqs(replace(opt, device=device))
    dl = dev.to_dataloader(batch_size=2, num_workers=2, transform=_check_payload)
    assert isinstance(dl, DeviceDataLoader)
    assert len(dl) == len(dl.loader) == -(-len(ds3) // 2)
    assert len(dl.dataset) == len(ds3)  # forwarded to the wrapped loader
    n = 0
    for i, batch in enumerate(dl):
        r, s = _batch_indices(ds3, i, 2)
        _assert_windows_equal(batch, eager[r, s], device)
        n += 1
    assert n == len(dl) > 1

    # device= on an eager dataset is equivalent.
    dl = eager.to_dataloader(batch_size=2, num_workers=2, device=device)
    for i, batch in enumerate(dl):
        r, s = _batch_indices(ds3, i, 2)
        _assert_windows_equal(batch, eager[r, s], device)


def test_dataloader_device_flank_tokens(ds, device):
    eager = _flank_ds(ds)
    dev = _flank_ds(ds, device=device)
    dl = dev.to_dataloader(batch_size=2, num_workers=2, transform=_check_payload)
    n = 0
    for i, batch in enumerate(dl):
        r, s = _batch_indices(ds, i, 2)
        _assert_flank_equal(batch, eager[r, s], device)
        n += 1
    assert n == len(dl) > 1

    dl = eager.to_dataloader(batch_size=2, device=device, return_indices=True)
    for i, (batch, r_idx, s_idx) in enumerate(dl):
        r, s = _batch_indices(ds, i, 2)
        np.testing.assert_array_equal(r_idx, r)
        np.testing.assert_array_equal(s_idx, s)
        _assert_flank_equal(batch, eager[r, s], device)


def test_device_dataloader_nested_batches(ds, device):
    opt = _opt("window", "window", 4, deferred=True)
    pay = ds.with_seqs(opt)[:2, 0]
    gref = get_gpu_reference(ds.reference, device)
    Batch = namedtuple("Batch", ["x", "i"])
    batches = [pay, (pay, 1), [1, pay], {"a": pay, "b": "x"}, Batch(pay, 2)]
    out = list(DeviceDataLoader(batches, gref))
    assert isinstance(out[0], _FlatVariantWindows)
    assert isinstance(out[1], tuple) and isinstance(out[1][0], _FlatVariantWindows)
    assert out[1][1] == 1
    assert isinstance(out[2], list) and isinstance(out[2][1], _FlatVariantWindows)
    assert isinstance(out[3]["a"], _FlatVariantWindows) and out[3]["b"] == "x"
    assert type(out[4]) is Batch
    assert isinstance(out[4].x, _FlatVariantWindows) and out[4].i == 2
    dl = DeviceDataLoader(batches, gref)
    assert len(dl) == 5
    assert dl.count(pay) == 1  # __getattr__ forwards to the wrapped loader


class _Wrap(td.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return self.ds[0, 0]


def test_device_in_worker_raises(ds, device):
    dev = ds.with_seqs(_opt("window", "window", 4, device=device))
    dl = td.DataLoader(_Wrap(dev), batch_size=None, num_workers=1)
    with pytest.raises(RuntimeError, match=r"deferred=True"):
        next(iter(dl))
    fdev = _flank_ds(ds, device=device)
    dl = td.DataLoader(_Wrap(fdev), batch_size=None, num_workers=1)
    with pytest.raises(RuntimeError, match=r"deferred=True"):
        next(iter(dl))


@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_buffered_modes_raise(ds, device, mode):
    opt = _opt("window", "window", 4)
    eager = ds.with_seqs(opt)
    with pytest.raises(ValueError, match="mode="):
        eager.to_dataloader(mode=mode, device=device)
    for d in (
        ds.with_seqs(replace(opt, device=device)),
        ds.with_seqs(replace(opt, deferred=True)),
        _flank_ds(ds, device=device),
        _flank_ds(ds, deferred=True),
    ):
        with pytest.raises(ValueError, match="mode="):
            d.to_dataloader(mode=mode)


def test_device_without_window_output_raises(ds, device):
    with pytest.raises(ValueError, match="device"):
        ds.with_seqs("haplotypes").to_dataloader(device=device)
    with pytest.raises(ValueError, match="flat"):
        _flank_ds(ds).with_output_format("ragged").to_dataloader(device=device)


def test_gpu_reference_cached(reference, device):
    a = get_gpu_reference(reference, device)
    b = get_gpu_reference(reference, device)
    assert a is b
    assert a.device == _normalize_device(device)


def test_gpu_reference_cache_released(fasta, device):
    """Dropping the Reference drops its cache entry; the cache pins no host array."""
    r = Reference.from_path(fasta)
    key = (id(r.reference), str(_normalize_device(device)))
    get_gpu_reference(r, device)
    assert key in _GPU_REF_CACHE
    del r
    gc.collect()
    assert key not in _GPU_REF_CACHE


def test_gpu_reference_cache_per_reference(fasta, device):
    r1, r2 = Reference.from_path(fasta), Reference.from_path(fasta)
    g1, g2 = get_gpu_reference(r1, device), get_gpu_reference(r2, device)
    assert g1 is not g2
    assert get_gpu_reference(r1, device) is g1
    assert (id(r1.reference), str(g1.device)) in _GPU_REF_CACHE
    assert (id(r2.reference), str(g2.device)) in _GPU_REF_CACHE


def test_normalize_device(monkeypatch):
    assert _normalize_device("cpu") == torch.device("cpu")
    assert _normalize_device("cuda:2") == torch.device("cuda", 2)
    # Index-less "cuda" resolves to the current device, so "cuda" and "cuda:N"
    # share a cache entry (no CUDA needed: current_device is patched).
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert _normalize_device("cuda") == torch.device("cuda", 3)
    assert _normalize_device(torch.device("cuda")) == torch.device("cuda", 3)


def test_public_exports():
    from genvarloader._gpu._payload import WindowPayload
    from genvarloader._gpu._reference import GpuReference

    assert gvl.WindowPayload is WindowPayload
    assert gvl.GpuReference is GpuReference
    for name in ("GpuReference", "WindowPayload", "build_windows"):
        assert name in gvl.__all__
        assert callable(getattr(gvl, name))


def test_rc_neg_device_parity(ds, device):
    """Under rc_neg the device build equals the eager CPU output (windows + flank tokens)."""
    d = ds.with_settings(rc_neg=True)
    opt = _opt("allele", "allele", 4)
    cpu = d.with_seqs(opt)[:, :]
    out = d.with_seqs(replace(opt, device=device))[:, :]
    _assert_windows_equal(out, cpu, device)
    gref = get_gpu_reference(ds.reference, device)
    pay = d.with_seqs(replace(opt, deferred=True))[:, :]
    _assert_windows_equal(pay.to_device(gref), cpu, device)
    wopt = _opt("window", "window", 4)
    wcpu = d.with_seqs(wopt)[:, :]
    wout = d.with_seqs(replace(wopt, device=device))[:, :]
    _assert_windows_equal(wout, wcpu, device)

    fd = _flank_ds(ds).with_settings(rc_neg=True)
    fcpu = fd[:, :]
    # The fixture has '-' strand regions, so rc_neg must actually change alleles.
    plain = _flank_ds(ds).with_settings(rc_neg=False)[:, :]
    assert not np.array_equal(
        fcpu.fields["alt"].byte_data, plain.fields["alt"].byte_data
    )
    fdev = _flank_ds(ds, device=device).with_settings(rc_neg=True)
    _assert_flank_equal(fdev[:, :], fcpu, device)
    fpay = _flank_ds(ds, deferred=True).with_settings(rc_neg=True)[:, :]
    _assert_flank_equal(fpay.to_device(gref), fcpu, device)
