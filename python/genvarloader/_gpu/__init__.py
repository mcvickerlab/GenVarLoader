"""GPU (torch + Triton) support. Needs the ``gpu`` extra; torch and triton are imported lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._hap_payload import DeviceHaps, HapPayload
from ._payload import WindowPayload
from ._reference import GpuReference
from ._translate import translate_on_device

if TYPE_CHECKING:
    from .._dataset._flat_variants import _FlatVariants, _FlatVariantWindows

__all__ = [
    "DeviceHaps",
    "GpuReference",
    "HapPayload",
    "WindowPayload",
    "build_haplotypes",
    "build_windows",
    "translate_on_device",
]


def build_windows(
    payload: WindowPayload, gpu_ref: GpuReference
) -> _FlatVariantWindows | _FlatVariants:
    """Build a deferred payload's window / flank tokens on ``gpu_ref``'s device.

    Equivalent to ``payload.to_device(gpu_ref)``. Every buffer of the result is a
    torch tensor on ``gpu_ref.device``: token data, offsets and every array inside
    the carried field objects. Tokens, offsets, fields and ``.shape`` are
    byte-identical to the eager CPU path. Needs the ``gpu`` extra (torch and
    triton), which is imported on the first call.

    Args:
        payload: A :class:`WindowPayload` from ``ds[...]`` with
            ``VarWindowOpt(build="deferred")`` or
            ``with_settings(flank_build="deferred")``.
        gpu_ref: The packed reference genome the dataset was opened with, e.g.
            ``GpuReference.from_reference(ds.reference, "cuda")``.

    Returns:
        ``FlatVariantWindows`` for a variant-windows payload, or ``FlatVariants``
        with ``flank_tokens`` for a variants payload.

    Raises:
        ValueError: If ``payload`` was built against a different reference
            (contig lengths differ from ``gpu_ref``'s).
        ImportError: If the ``gpu`` extra (torch and triton) is not installed.
    """
    from ._deps import _require_gpu_extra

    _require_gpu_extra()
    from ._build import build_windows as _build_windows

    return _build_windows(payload, gpu_ref)


def build_haplotypes(payload: HapPayload, gpu_ref: GpuReference) -> DeviceHaps:
    """Gather a :class:`HapPayload`'s haplotypes on ``gpu_ref``'s device.

    Equivalent to ``payload.to_device(gpu_ref)``. REF bytes are decoded from the
    packed reference, ALT bytes copied from the payload, and flagged rows
    reverse-complemented with the same complement table as the CPU path; a
    token LUT, if the payload carries one, is applied last. Needs the ``gpu``
    extra (torch and triton), which is imported on the first call.

    When ``payload.translate`` is set (``with_seqs(HapOpt(..., translate=True))``),
    each output sequence is then translated to protein with
    :func:`translate_on_device <genvarloader.translate_on_device>`, which adds
    one host sync to size the output (the DNA build alone never syncs).

    Args:
        payload: A :class:`HapPayload`.
        gpu_ref: The packed reference genome the payload was planned against,
            e.g. ``GpuReference.from_reference(ds.reference, "cuda")``.

    Returns:
        A :class:`DeviceHaps` on ``gpu_ref.device``: protein (uint8 amino acids
        and their int64 offsets, one per sequence) when ``payload.translate`` is
        set, else the haplotype bytes.

    Raises:
        ValueError: If ``payload`` was planned against a different reference
            (contig lengths differ from ``gpu_ref``'s).
        ImportError: If the ``gpu`` extra (torch and triton) is not installed.
    """
    from ._deps import _require_gpu_extra

    _require_gpu_extra()
    from ._hap_build import build_haplotypes as _build_haplotypes

    return _build_haplotypes(payload, gpu_ref)
