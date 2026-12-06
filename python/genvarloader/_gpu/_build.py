"""Finish a :class:`~genvarloader._gpu._payload.WindowPayload` on a torch device.

Imports torch and triton at module scope; it is only ever imported lazily (from
:meth:`WindowPayload.to_device`), so ``import genvarloader`` never pulls them in.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import torch
import triton
from numpy.typing import NDArray

from .._dataset._flat_variants import _FlatVariants, _FlatVariantWindows, _FlatWindow
from .._flat import _Flat
from ._kernels import (
    KIND_ALLELE,
    KIND_ALT_WINDOW,
    KIND_FLANK,
    KIND_REF_WINDOW,
    window_tokens_kernel,
)
from ._payload import WindowPayload
from ._reference import GpuReference, _nonempty

__all__ = ["build_windows"]

_MIN_BLOCK = 16
_MAX_BLOCK = 512
_ALIGN = 16


def build_windows(
    payload: WindowPayload, gpu_ref: GpuReference
) -> _FlatVariantWindows | _FlatVariants:
    """Build a payload's window / flank tokens on ``gpu_ref``'s device.

    Every buffer of the result is a torch tensor on ``gpu_ref.device``: token data,
    offsets and every array inside the carried field objects. Tokens, offsets,
    fields and ``.shape`` are byte-identical to the eager CPU path. Host-to-device
    copies go through one pinned staging buffer (``non_blocking=True``), and every
    output size is read from the host-side payload, so the build never syncs.

    Args:
        payload: A ``WindowPayload`` from ``ds[...]`` with a deferred build.
        gpu_ref: The packed reference genome the dataset was opened with.

    Returns:
        ``_FlatVariantWindows`` for ``kind="windows"``, or ``_FlatVariants`` with
        ``flank_tokens`` for ``kind="variants"``.

    Raises:
        ValueError: If ``payload`` was built against a different reference
            (contig lengths differ from ``gpu_ref``'s).
    """
    if not np.array_equal(payload.contig_lengths, gpu_ref.contig_lengths):
        raise ValueError(
            "The payload's reference contig lengths do not match the GpuReference;"
            " build the GpuReference from the same reference genome as the dataset."
        )
    device = gpu_ref.device
    lut = np.ascontiguousarray(payload.lut)
    tok_dtype = torch.uint8 if lut.dtype == np.uint8 else torch.int32
    lut = lut.astype(np.uint8 if tok_dtype == torch.uint8 else np.int32, copy=False)

    # Stage every host array in one pinned buffer and copy it over once.
    stage = _Stager()
    k_lut = stage.add(lut)
    k_contigs = stage.add(payload.v_contigs)
    k_starts = stage.add(payload.starts)
    k_ilens = stage.add(payload.ilens)
    k_dummy = stage.add(payload.is_dummy.view(np.uint8))
    k_rows = stage.add(payload.row_offsets)
    k_out = {name: stage.add(payload.out_offsets[name]) for name in payload.outputs}
    k_alt = k_ref = None
    if payload.alt_bytes is not None and payload.alt_offsets is not None:
        k_alt = (stage.add(payload.alt_bytes), stage.add(payload.alt_offsets))
    if payload.ref_bytes is not None and payload.ref_offsets is not None:
        k_ref = (stage.add(payload.ref_bytes), stage.add(payload.ref_offsets))
    fields = {k: _stage_obj(stage, v) for k, v in payload.fields.items()}
    extra = {k: _stage_obj(stage, v) for k, v in payload.variants_extra.items()}
    dev = stage.to(device)

    n = len(payload.starts)
    row_offsets = dev(k_rows)
    tokens: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name in payload.outputs:
        out_off = dev(k_out[name])
        host_off = payload.out_offsets[name]
        total = int(host_off[-1])
        data = torch.empty(total, dtype=tok_dtype, device=device)
        tokens[name] = (data, out_off)
        if n == 0 or total == 0:
            continue
        if name == "ref_window":
            kind, allele = KIND_REF_WINDOW, None
        elif name == "alt_window":
            kind, allele = KIND_ALT_WINDOW, k_alt
        elif name == "flank_tokens":
            kind, allele = KIND_FLANK, None
        else:  # bare "ref" / "alt"
            kind, allele = KIND_ALLELE, k_ref if name == "ref" else k_alt
        if allele is None:
            a_data = a_off = out_off  # never read
        else:
            a_data, a_off = (_nonempty(dev(k)) for k in allele)
        max_len = int(np.diff(host_off).max())
        block = min(max(triton.next_power_of_2(max_len), _MIN_BLOCK), _MAX_BLOCK)
        window_tokens_kernel[(n,)](
            data,
            out_off,
            dev(k_contigs),
            dev(k_starts),
            dev(k_ilens),
            dev(k_dummy),
            a_data,
            a_off,
            dev(k_lut),
            gpu_ref.ctg_offsets,
            gpu_ref.pad_char,
            payload.unknown_token,
            payload.flank_length,
            *gpu_ref.kernel_args(),
            KIND=kind,
            BLOCK=block,
        )

    dev_fields = {k: _finish_obj(v, dev) for k, v in fields.items()}
    outer = tuple(payload.shape[:-1])
    if payload.kind == "windows":
        windows = {
            name: _FlatWindow(data, off, row_offsets, (*outer, None, None))
            for name, (data, off) in tokens.items()
        }
        return _FlatVariantWindows(dev_fields, **windows)

    out = _FlatVariants(dev_fields)
    data, _ = tokens["flank_tokens"]
    out.flank_tokens = _Flat(
        data, row_offsets, (*outer, None, 2 * payload.flank_length)
    )
    for k, v in extra.items():
        setattr(out, k, _finish_obj(v, dev))
    return out


class _Stager:
    """Packs host arrays into one (pinned) byte buffer for a single H2D copy."""

    def __init__(self) -> None:
        self._arrays: list[NDArray] = []
        self._offsets: list[int] = []
        self._size = 0

    def add(self, a: NDArray) -> int:
        """Queue ``a`` for the copy and return its key."""
        a = np.ascontiguousarray(a)
        self._offsets.append(self._size)
        self._arrays.append(a)
        self._size += -(-a.nbytes // _ALIGN) * _ALIGN
        return len(self._arrays) - 1

    def to(self, device: torch.device):
        """Copy every queued array to ``device``; returns ``key -> device tensor``."""
        pin = device.type != "cpu"
        host = torch.empty(max(self._size, 1), dtype=torch.uint8, pin_memory=pin)
        host_np = host.numpy()
        for a, off in zip(self._arrays, self._offsets):
            host_np[off : off + a.nbytes] = a.reshape(-1).view(np.uint8)
        buf = host.to(device, non_blocking=True) if pin else host
        arrays, offsets = self._arrays, self._offsets

        def get(key: int) -> torch.Tensor:
            # Every tensor is a view into the one staging buffer `buf`: keeping any
            # single field tensor alive retains the whole batch's staging allocation.
            a, off = arrays[key], offsets[key]
            t = buf[off : off + a.nbytes].view(_torch_dtype(a.dtype))
            return t.reshape(a.shape)

        return get


_SIGNED_FALLBACK = {2: "int16", 4: "int32", 8: "int64"}


def _torch_dtype(dt: np.dtype) -> torch.dtype:
    """The torch dtype matching numpy ``dt``.

    torch < 2.3 has no ``uint16``/``uint32``/``uint64``: such buffers are staged as
    the same-width signed dtype instead. The bytes are unchanged (a bit-level
    view), but the device tensor's dtype is signed on those torch versions.
    """
    dt = np.dtype(dt)
    try:
        return torch.from_numpy(np.empty(0, dt)).dtype
    except TypeError:
        if dt.kind != "u" or dt.itemsize not in _SIGNED_FALLBACK:
            raise
        return getattr(torch, _SIGNED_FALLBACK[dt.itemsize])


def _stage_obj(stage: _Stager, obj: Any) -> Any:
    """Queue every ndarray attribute of a field dataclass; returns a staging plan."""
    if isinstance(obj, np.ndarray):
        return ("arr", stage.add(obj))
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"cannot move field object of type {type(obj)} to a device")
    keys = {
        f.name: stage.add(getattr(obj, f.name))
        for f in dataclasses.fields(obj)
        if isinstance(getattr(obj, f.name), np.ndarray)
    }
    return ("obj", obj, keys)


def _finish_obj(plan: Any, dev) -> Any:
    if plan[0] == "arr":
        return dev(plan[1])
    _, obj, keys = plan
    return dataclasses.replace(obj, **{k: dev(key) for k, key in keys.items()})
