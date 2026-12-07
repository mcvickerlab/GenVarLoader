"""Check for the ``gpu`` extra (torch + triton) without importing either."""

from __future__ import annotations

import importlib.util

__all__ = ["_require_gpu_extra"]

_GPU_MODULES = ("torch", "triton")


def _require_gpu_extra() -> None:
    """Raise ``ImportError`` unless torch and triton are both installed.

    Uses ``importlib.util.find_spec``, so neither package is imported and CUDA is
    never initialized. Called wherever a device build is requested (a device on
    ``HapOpt`` / ``VariantsOpt`` / ``VarWindowOpt`` / ``to_dataloader``, building a
    ``GpuReference``, finishing a ``WindowPayload``), so a missing extra fails
    at setting time instead of on the first batch.

    Raises:
        ImportError: If torch or triton is not installed.
    """
    missing = [m for m in _GPU_MODULES if importlib.util.find_spec(m) is None]
    if missing:
        raise ImportError(
            f"GPU window builds require the 'gpu' extra (missing: {', '.join(missing)});"
            " install it with: pip install genvarloader[gpu]"
        )
