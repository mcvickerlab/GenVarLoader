"""``DeviceDataLoader``: finish deferred builds on a device in the main process.

DataLoader workers only ever build CPU ``WindowPayload`` / ``HapPayload`` objects
(no CUDA in workers); this wrapper turns each one into device tensors as batches
are yielded.
Importing this module does not import torch or triton.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any

from ._hap_payload import HapPayload
from ._payload import WindowPayload

if TYPE_CHECKING:
    from ._reference import GpuReference

__all__ = ["DeviceDataLoader"]

_PAYLOADS = (WindowPayload, HapPayload)


class DeviceDataLoader:
    """Wrap a data loader so every ``WindowPayload`` / ``HapPayload`` in a batch is built on a device.

    Returned by :meth:`Dataset.to_dataloader(device=...) <genvarloader.Dataset.to_dataloader>`.
    Payloads may be a whole batch or sit at the top level of a tuple (including a
    namedtuple, whose type is kept), list or dict batch (e.g. alongside indices
    from ``return_indices=True``). ``len()`` and every other attribute are
    forwarded to the wrapped loader.

    Args:
        loader: The wrapped loader, typically a :class:`torch.utils.data.DataLoader`.
        gpu_ref: The packed reference genome to build windows / haplotypes against.
    """

    def __init__(self, loader: Iterable, gpu_ref: GpuReference):
        self.loader = loader
        self.gpu_ref = gpu_ref

    def __iter__(self) -> Iterator[Any]:
        for batch in self.loader:
            yield self._to_device(batch)

    def __len__(self) -> int:
        return len(self.loader)  # type: ignore[arg-type]

    def __getattr__(self, name: str) -> Any:
        # Only called for attributes not found normally; guard against recursion
        # before __init__ has set `loader` (e.g. during unpickling).
        if name in ("loader", "gpu_ref"):
            raise AttributeError(name)
        return getattr(self.loader, name)

    def _to_device(self, batch: Any) -> Any:
        if isinstance(batch, _PAYLOADS):
            return batch.to_device(self.gpu_ref)
        if isinstance(batch, tuple):
            converted = [self._convert(b) for b in batch]
            if hasattr(batch, "_fields"):  # namedtuple: keep its type
                return type(batch)(*converted)
            return tuple(converted)
        if isinstance(batch, list):
            return [self._convert(b) for b in batch]
        if isinstance(batch, dict):
            return {k: self._convert(v) for k, v in batch.items()}
        return batch

    def _convert(self, x: Any) -> Any:
        return x.to_device(self.gpu_ref) if isinstance(x, _PAYLOADS) else x
