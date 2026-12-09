"""Gather a :class:`~genvarloader._gpu._hap_payload.HapPayload` on a torch device.

Imports torch and triton at module scope; it is only ever imported lazily (from
:meth:`HapPayload.to_device` or ``gvl.build_haplotypes``), so
``import genvarloader`` never pulls them in.
"""

from __future__ import annotations

import numpy as np
import torch
import triton

from .._ragged import _COMP
from ._build import _Stager
from ._hap_payload import DeviceHaps, HapPayload
from ._kernels import hap_gather_kernel
from ._reference import GpuReference, _nonempty

__all__ = ["build_haplotypes"]

_BLOCK = 1024


def build_haplotypes(payload: HapPayload, gpu_ref: GpuReference) -> DeviceHaps:
    """Gather a payload's haplotypes on ``gpu_ref``'s device.

    REF segments decode ``gpu_ref``'s packed reference at their ``seg_src`` (which
    is in ``Reference.offsets`` coordinates, the same coordinates as
    ``gpu_ref.ctg_offsets``), ALT segments copy from the payload's ``alt_pool``
    and PAD segments write ``payload.pad_char``. ``rc`` rows are
    reverse-complemented with the CPU complement table, then the token LUT (if
    any) is applied. All host arrays reach the device in one pinned copy, and
    every size is read from the host-side payload, so the build never syncs.

    When ``payload.translate`` is set, each output sequence is then translated
    to protein with :func:`~genvarloader._gpu._translate.translate_on_device`
    (one host sync, to size the output), and the result holds the amino acids
    and their per-sequence offsets.

    Args:
        payload: The haplotype segment payload.
        gpu_ref: The packed reference genome the payload was planned against.

    Returns:
        The device haplotypes; protein when ``payload.translate`` is set.

    Raises:
        ValueError: If ``payload`` was planned against a different reference
            (contig lengths differ from ``gpu_ref``'s).
    """
    if not np.array_equal(payload.contig_lengths, gpu_ref.contig_lengths):
        raise ValueError(
            "The payload's reference contig lengths do not match the GpuReference;"
            " build the GpuReference from the same reference genome as the dataset."
        )
    device = gpu_ref.device
    lut = payload.token_lut
    out_dtype = torch.uint8
    if lut is not None and lut.dtype == np.int32:
        out_dtype = torch.int32

    stage = _Stager()
    k_rows = stage.add(payload.row_offsets)
    k_rso = stage.add(payload.row_seg_offsets)
    k_out = stage.add(payload.seg_out)
    k_kind = stage.add(payload.seg_kind)
    k_src = stage.add(payload.seg_src)
    k_alt = stage.add(payload.alt_pool)
    k_rc = stage.add(payload.rc.view(np.uint8))
    k_comp = stage.add(_COMP)
    k_lut = stage.add(lut) if lut is not None else None
    k_groups = (
        stage.add(payload.group_offsets) if payload.group_offsets is not None else None
    )
    dev = stage.to(device)

    total = int(payload.row_offsets[-1])
    data = torch.empty(total, dtype=out_dtype, device=device)
    if total > 0:
        n_rows = payload.n_rows
        max_segs = int(np.diff(payload.row_seg_offsets).max())
        comp = dev(k_comp)
        hap_gather_kernel[(triton.cdiv(total, _BLOCK),)](
            data,
            dev(k_rows),
            n_rows,
            (n_rows + 1).bit_length(),
            dev(k_rso),
            _nonempty(dev(k_out)),
            _nonempty(dev(k_kind)),
            _nonempty(dev(k_src)),
            max_segs.bit_length(),
            _nonempty(dev(k_alt)),
            dev(k_rc),
            comp,
            dev(k_lut) if k_lut is not None else comp,
            payload.pad_char,
            total,
            *gpu_ref.kernel_args(),
            HAS_LUT=k_lut is not None,
            BLOCK=_BLOCK,
        )

    if payload.fixed_length is not None:
        return DeviceHaps(
            data.view(*payload.shape, payload.fixed_length), None, payload.shape
        )
    offsets = dev(k_groups) if k_groups is not None else dev(k_rows)
    if payload.translate:
        from ._translate import translate_on_device

        data, offsets = translate_on_device(data, offsets)
    return DeviceHaps(data, offsets, payload.shape)
