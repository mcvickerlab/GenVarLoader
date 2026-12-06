"""GPU (torch + Triton) support. Needs the ``gpu`` extra; torch and triton are imported lazily."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._payload import WindowPayload
from ._reference import GpuReference

if TYPE_CHECKING:
    from .._dataset._flat_variants import _FlatVariants, _FlatVariantWindows

__all__ = ["GpuReference", "WindowPayload", "build_windows"]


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
