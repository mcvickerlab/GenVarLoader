"""GPU (torch + Triton) support. Needs the ``gpu`` extra; triton is imported lazily."""

from ._reference import GpuReference

__all__ = ["GpuReference"]
