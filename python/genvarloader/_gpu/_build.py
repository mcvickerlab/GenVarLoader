"""Finish a :class:`~genvarloader._gpu._payload.WindowPayload` on a torch device.

Imports torch and triton at module scope; it is only ever imported lazily (from
:meth:`WindowPayload.to_device`), so ``import genvarloader`` never pulls them in.

The build is dominated by fixed host-side cost at small batch sizes, so it keeps
per-call Python work to a minimum: one pinned staging buffer packed with a single
``np.concatenate``, one host-to-device copy, one Triton launch covering every
requested output, and device views created once per staged array.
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
    HDR_ALT,
    HDR_ALT_OFF,
    HDR_CONTIGS,
    HDR_DUMMY,
    HDR_ILENS,
    HDR_LEN,
    HDR_REF,
    HDR_REF_OFF,
    HDR_STARTS,
    KIND_ALT_ALLELE,
    KIND_ALT_WINDOW,
    KIND_FLANK,
    KIND_REF_ALLELE,
    KIND_REF_WINDOW,
    META_COLS,
    window_tokens_kernel,
)
from ._payload import WindowPayload
from ._reference import GpuReference

__all__ = ["build_windows"]

_MIN_BLOCK = 16
_MAX_BLOCK = 512
_ALIGN = 16
_PAD = np.zeros(_ALIGN, np.uint8)
_KINDS = {
    "ref_window": KIND_REF_WINDOW,
    "alt_window": KIND_ALT_WINDOW,
    "flank_tokens": KIND_FLANK,
    "ref": KIND_REF_ALLELE,
    "alt": KIND_ALT_ALLELE,
}
_WINDOW_KINDS = ("ref_window", "alt_window", "flank_tokens")


def build_windows(
    payload: WindowPayload, gpu_ref: GpuReference
) -> _FlatVariantWindows | _FlatVariants:
    """Build a payload's window / flank tokens on ``gpu_ref``'s device.

    Every buffer of the result is a torch tensor on ``gpu_ref.device``: token data,
    offsets and every array inside the carried field objects. Tokens, offsets,
    fields and ``.shape`` are byte-identical to the eager CPU path. Host-to-device
    copies go through one pinned staging buffer (``non_blocking=True``), every
    output is written by a single kernel launch, and every output size is read
    from the host-side payload, so the build never syncs.

    The result's tensors are views into two fresh device allocations owned by the
    result (the staged payload arrays, and the token data of every output), so
    they stay valid however many builds follow. Host arrays that are the same
    object in the payload (e.g. row offsets shared by every field) become the same
    device tensor, as the CPU path shares the numpy array.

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
    p_len, g_len = payload.contig_lengths, gpu_ref.contig_lengths
    if p_len is not g_len and not (
        p_len.shape == g_len.shape and (p_len == g_len).all()
    ):
        raise ValueError(
            "The payload's reference contig lengths do not match the GpuReference;"
            " build the GpuReference from the same reference genome as the dataset."
        )
    plan = _StagePlan(payload)
    dev = plan.stage.to(gpu_ref.device)
    data = _launch(plan, dev, payload, gpu_ref)
    return _assemble(plan, dev, data, payload)


class _StagePlan:
    """Where every payload array sits in the staging buffer, plus launch sizes.

    The int64 meta table goes first (byte 0) and is filled in as every array gets
    its place: the kernel finds each input through the table's header, so inputs
    need no device views of their own.
    """

    __slots__ = (
        "block",
        "extra",
        "fields",
        "k_lut",
        "k_out",
        "k_rows",
        "n",
        "stage",
        "tok_dtype",
        "total",
        "totals",
    )

    def __init__(self, payload: WindowPayload) -> None:
        lut = payload.lut
        if lut.dtype == np.uint8:
            self.tok_dtype = torch.uint8
        else:
            self.tok_dtype = torch.int32
            lut = lut.astype(np.int32, copy=False)
        outputs = payload.outputs
        self.n = len(payload.starts)
        self.stage = stage = _Stager()
        meta = np.zeros(HDR_LEN + META_COLS * len(outputs), np.int64)
        stage.add(meta)
        hdr = (
            (HDR_CONTIGS, payload.v_contigs.astype(np.int32, copy=False)),
            (HDR_STARTS, payload.starts.astype(np.int32, copy=False)),
            (HDR_ILENS, payload.ilens.astype(np.int32, copy=False)),
            (HDR_DUMMY, payload.is_dummy.view(np.uint8)),
            (HDR_ALT, payload.alt_bytes),
            (HDR_ALT_OFF, payload.alt_offsets),
            (HDR_REF, payload.ref_bytes),
            (HDR_REF_OFF, payload.ref_offsets),
        )
        for slot, a in hdr:
            if a is not None:  # absent alleles keep index 0: never read
                if slot in (HDR_ALT_OFF, HDR_REF_OFF):
                    a = a.astype(np.int64, copy=False)
                meta[slot] = stage.index(stage.add(a))
        self.k_out = []
        self.totals = []
        base = 0
        span_hint = 1
        for r, name in enumerate(outputs):
            off = payload.out_offsets[name].astype(np.int64, copy=False)
            key = stage.add(off)
            total = int(off[-1])
            row = HDR_LEN + META_COLS * r
            meta[row : row + META_COLS] = (_KINDS[name], base, stage.index(key))
            self.k_out.append(key)
            self.totals.append(total)
            base += total
            if name in _WINDOW_KINDS:
                span_hint = 2 * payload.flank_length + 1
        self.total = base
        # Lanes loop over longer spans (long indels / alleles), so a typical span
        # sets the block; no host pass over the offsets is needed.
        self.block = min(max(triton.next_power_of_2(span_hint), _MIN_BLOCK), _MAX_BLOCK)
        self.k_lut = stage.add(lut)
        self.k_rows = stage.add(payload.row_offsets)
        self.fields = {k: _stage_obj(stage, v) for k, v in payload.fields.items()}
        self.extra = {
            k: _stage_obj(stage, v) for k, v in payload.variants_extra.items()
        }


def _launch(
    plan: _StagePlan, dev: _Staged, payload: WindowPayload, gpu_ref: GpuReference
) -> torch.Tensor:
    """Allocate every output's tokens (one tensor) and fill them in one launch."""
    data = torch.empty(plan.total, dtype=plan.tok_dtype, device=gpu_ref.device)
    n_out = len(plan.k_out)
    if plan.n > 0 and plan.total > 0:
        window_tokens_kernel[(plan.n, n_out)](
            data,
            dev.whole(torch.uint8),
            dev.whole(torch.int32),
            dev.whole(torch.int64),
            dev(plan.k_lut),
            gpu_ref.ctg_offsets,
            gpu_ref.pad_char,
            payload.unknown_token,
            payload.flank_length,
            *gpu_ref.kernel_args(),
            BLOCK=plan.block,
        )
    return data


def _assemble(
    plan: _StagePlan, dev: _Staged, data: torch.Tensor, payload: WindowPayload
) -> _FlatVariantWindows | _FlatVariants:
    """Wrap the device buffers in the same output objects as the CPU path."""
    row_offsets = dev(plan.k_rows)
    dev_fields = {k: _finish_obj(v, dev) for k, v in plan.fields.items()}
    outer = tuple(payload.shape[:-1])
    lo = 0
    tokens = {}
    for name, key, total in zip(payload.outputs, plan.k_out, plan.totals):
        tokens[name] = (data[lo : lo + total], dev(key))
        lo += total
    if payload.kind == "windows":
        windows = {
            name: _FlatWindow(d, off, row_offsets, (*outer, None, None))
            for name, (d, off) in tokens.items()
        }
        return _FlatVariantWindows(dev_fields, **windows)

    out = _FlatVariants(dev_fields)
    d, _ = tokens["flank_tokens"]
    out.flank_tokens = _Flat(d, row_offsets, (*outer, None, 2 * payload.flank_length))
    for k, v in plan.extra.items():
        setattr(out, k, _finish_obj(v, dev))
    return out


class _Stager:
    """Packs host arrays into one (pinned) byte buffer for a single H2D copy.

    Every array starts at a multiple of ``_ALIGN`` bytes. Adding the same array
    object twice stages it once and returns the same key.
    """

    def __init__(self) -> None:
        self._parts: list[NDArray[np.uint8]] = []
        self._slots: list[tuple[int, np.dtype, tuple[int, ...]]] = []
        # id(array) -> key; `_keep` holds every added array so ids stay unique.
        self._seen: dict[int, int] = {}
        self._keep: list[NDArray] = []
        self._size = 0

    def add(self, a: NDArray) -> int:
        """Queue ``a`` for the copy and return its key."""
        key = self._seen.get(id(a))
        if key is not None:
            return key
        self._keep.append(a)
        c = np.ascontiguousarray(a)
        nbytes = c.nbytes
        if nbytes:
            self._parts.append(c.reshape(-1).view(np.uint8))
        pad = -nbytes % _ALIGN
        if pad:
            self._parts.append(_PAD[:pad])
        key = len(self._slots)
        self._slots.append((self._size, c.dtype, c.shape))
        self._size += nbytes + pad
        self._seen[id(a)] = key
        return key

    def index(self, key: int) -> int:
        """Element index of ``key``'s array in the buffer viewed as its dtype."""
        off, dt, _ = self._slots[key]
        return off // dt.itemsize

    def to(self, device: torch.device) -> _Staged:
        """Copy every queued array to ``device`` (one copy, never syncs)."""
        pin = device.type != "cpu"
        size = max(self._size, _ALIGN)
        # Pinned blocks come from torch's caching host allocator, which reuses a
        # block only after the copies recorded on it have completed.
        host = torch.empty(size, dtype=torch.uint8, pin_memory=pin)
        if self._parts:
            np.concatenate(self._parts, out=host.numpy()[: self._size])
        buf = host.to(device, non_blocking=True) if pin else host
        return _Staged(buf, self._slots)


class _Staged:
    """Device views of the arrays packed by a :class:`_Stager`.

    Every tensor is a view into one device buffer: keeping any single field
    tensor alive retains the whole batch's staging allocation.
    """

    __slots__ = ("_buf", "_slots", "_typed", "_views")

    def __init__(self, buf: torch.Tensor, slots: list) -> None:
        self._buf = buf
        self._slots = slots
        self._typed: dict[np.dtype, torch.Tensor] = {}
        self._views: dict[int, torch.Tensor] = {}

    def whole(self, dtype: torch.dtype) -> torch.Tensor:
        """The whole buffer viewed as ``dtype`` (its size is a multiple of 16)."""
        return self._buf.view(dtype)

    def __call__(self, key: int) -> torch.Tensor:
        t = self._views.get(key)
        if t is not None:
            return t
        off, dt, shape = self._slots[key]
        typed = self._typed.get(dt)
        if typed is None:
            typed = self._typed[dt] = self._buf.view(_cached_torch_dtype(dt))
        i = off // dt.itemsize
        if len(shape) == 1:
            t = typed[i : i + shape[0]]
        else:
            t = typed[i : i + int(np.prod(shape))].view(shape)
        self._views[key] = t
        return t


_TORCH_DTYPES: dict[np.dtype, torch.dtype] = {}
_SIGNED_FALLBACK = {2: "int16", 4: "int32", 8: "int64"}


def _cached_torch_dtype(dt: np.dtype) -> torch.dtype:
    t = _TORCH_DTYPES.get(dt)
    if t is None:
        t = _TORCH_DTYPES[dt] = _torch_dtype(dt)
    return t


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
    keys = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, np.ndarray):
            keys[f.name] = stage.add(v)
    return ("obj", obj, keys)


def _finish_obj(plan: Any, dev: _Staged) -> Any:
    if plan[0] == "arr":
        return dev(plan[1])
    _, obj, keys = plan
    return dataclasses.replace(obj, **{k: dev(key) for k, key in keys.items()})
