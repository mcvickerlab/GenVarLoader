"""A 2-bit packed reference genome resident on a torch device.

torch and triton are imported inside functions so importing this module stays
cheap and works without the ``gpu`` extra installed.
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
from loguru import logger
from numpy.typing import NDArray

from .._fasta_cache import _cache_dir_for, is_gvlfa
from ._deps import _require_gpu_extra
from ._pack import pack_2bit

if TYPE_CHECKING:
    import torch

    from .._dataset._reference import Reference

__all__ = ["GpuReference", "get_gpu_reference"]

CACHE_FILENAME = "twobit-v1.npz"
"""Name of the packed-reference cache file inside a ``.gvlfa`` directory."""

_FETCH_BLOCK = 1024

_GPU_REF_CACHE: dict[tuple[int, str], GpuReference] = {}
"""Process cache for :func:`get_gpu_reference`, keyed on ``(id(ref.reference),
normalized device)``. Holds no reference to the host array: a
``weakref.finalize`` on the array removes the entry when it is collected, so its
``id`` cannot be reused while the entry exists."""

_GPU_REF_PINNED: dict[tuple[int, str], object] = {}
"""Host arrays pinned for cache entries whose array is not weak-referenceable."""


@dataclass(eq=False)
class GpuReference:
    """A reference genome packed to 2 bits per base and resident on a torch device.

    Bases A/C/G/T take 2 bits each; every other byte (N, IUPAC codes) is kept in a
    sorted table of maximal same-byte runs over the concatenated contigs. Positions
    are decoded on device by Triton kernels.

    .. note::
        Build with :meth:`GpuReference.from_reference`, not the constructor.
    """

    packed: torch.Tensor
    """uint8, 2-bit packed bases of the concatenated contigs."""
    ctg_offsets: torch.Tensor
    """int64, contig offsets into the concatenated reference. Shape: (n_contigs + 1)"""
    runs_start: torch.Tensor
    """int64, start (inclusive) of each non-ACGT run, sorted."""
    runs_end: torch.Tensor
    """int64, end (exclusive) of each non-ACGT run."""
    runs_byte: torch.Tensor
    """uint8, the byte of each non-ACGT run."""
    contig_lengths: NDArray[np.int64]
    """Host array of contig lengths."""
    pad_char: int
    """Byte returned for positions outside a contig."""
    device: torch.device
    """Device the tensors live on."""

    @classmethod
    def from_reference(
        cls, ref: Reference, device: str | torch.device, *, cache: bool = True
    ) -> GpuReference:
        """Pack a :class:`~genvarloader.Reference` and move it to ``device``.

        Args:
            ref: The reference genome.
            device: A torch device, typically ``"cuda"`` or ``"cuda:N"``. ``"cpu"`` is
                accepted only under the Triton interpreter (``TRITON_INTERPRET=1``).
            cache: Whether to read and write the packed reference as
                ``twobit-v1.npz`` inside the reference's ``.gvlfa`` cache directory,
                when that directory exists and is writable. A stale or unreadable
                cache file is rebuilt.

        Returns:
            The packed reference on ``device``.

        Raises:
            ValueError: If ``device`` is a CPU device and ``TRITON_INTERPRET`` is not
                ``"1"``.
            ImportError: If the ``gpu`` extra (torch and triton) is not installed.
        """
        _require_gpu_extra()
        import torch

        device = torch.device(device)
        if device.type == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
            raise ValueError(
                "GpuReference on a CPU device requires the Triton interpreter"
                " (TRITON_INTERPRET=1); use a CUDA device instead."
            )

        offsets = np.asarray(ref.offsets, np.int64)
        cache_file = _cache_file(ref) if cache else None
        arrays = _load_cache(cache_file, ref) if cache_file is not None else None
        if arrays is None:
            arrays = pack_2bit(ref.reference)
            if cache_file is not None:
                _write_cache(cache_file, ref, *arrays)
        packed, runs_start, runs_end, runs_byte = arrays

        def to_dev(a: NDArray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a)).to(device)

        return cls(
            packed=to_dev(packed),
            ctg_offsets=to_dev(offsets),
            runs_start=to_dev(runs_start),
            runs_end=to_dev(runs_end),
            runs_byte=to_dev(runs_byte),
            contig_lengths=np.diff(offsets),
            pad_char=int(ref.pad_char),
            device=device,
        )

    @property
    def nbytes(self) -> int:
        """Device memory held by the packed reference, in bytes."""
        return sum(
            t.numel() * t.element_size()
            for t in (
                self.packed,
                self.ctg_offsets,
                self.runs_start,
                self.runs_end,
                self.runs_byte,
            )
        )

    @property
    def n_iter(self) -> int:
        """Binary-search iterations over the run table: ``ceil(log2(n_runs + 1))``."""
        return int(self.runs_start.numel()).bit_length()

    def kernel_args(self) -> tuple:
        """Positional ``(packed, runs_start, runs_end, runs_byte, n_runs, n_iter)`` for kernels.

        Empty tensors are swapped for 1-element placeholders so kernels never get a
        null pointer; they are never read because ``n_runs`` (or every lane's mask)
        excludes them. The tuple is cached (it is rebuilt if a tensor attribute is
        reassigned), since it is needed on every kernel launch.
        """
        src = (self.packed, self.runs_start, self.runs_end, self.runs_byte)
        cached = self.__dict__.get("_kernel_args")
        if cached is not None and all(a is b for a, b in zip(cached[0], src)):
            return cached[1]
        args = (
            *(_nonempty(t) for t in src),
            int(self.runs_start.numel()),
            self.n_iter,
        )
        self.__dict__["_kernel_args"] = (src, args)
        return args

    def fetch(self, contig_idx: int, start: int, end: int) -> torch.Tensor:
        """Fetch ``[start, end)`` of one contig as uint8 bytes on :attr:`device`.

        Positions outside the contig are filled with :attr:`pad_char`.

        Args:
            contig_idx: Index of the contig.
            start: 0-based start, may be negative.
            end: 0-based exclusive end, may be past the contig end.

        Returns:
            A uint8 tensor of length ``max(end - start, 0)``.
        """
        import torch
        import triton

        from ._kernels import ref_bytes_kernel

        n_contigs = len(self.contig_lengths)
        if not -n_contigs <= contig_idx < n_contigs:
            raise IndexError(
                f"contig_idx {contig_idx} out of range for {n_contigs} contigs"
            )
        contig_idx %= n_contigs
        length = max(int(end) - int(start), 0)
        out = torch.empty(length, dtype=torch.uint8, device=self.device)
        if length == 0:
            return out
        ctg_offset = int(self.contig_lengths[:contig_idx].sum())
        grid = (triton.cdiv(length, _FETCH_BLOCK),)
        ref_bytes_kernel[grid](
            out,
            ctg_offset,
            int(self.contig_lengths[contig_idx]),
            int(start),
            length,
            self.pad_char,
            *self.kernel_args(),
            BLOCK=_FETCH_BLOCK,
        )
        return out


def get_gpu_reference(ref: Reference, device: str | torch.device) -> GpuReference:
    """Return the process-wide cached :class:`GpuReference` for ``ref`` on ``device``.

    Built once per ``(reference array, device)`` pair with
    :meth:`GpuReference.from_reference` and reused afterwards, so indexing a
    dataset with a device or creating several device data loaders does not
    re-pack or re-upload the genome. An entry is dropped when ``ref.reference``
    is garbage collected; the cache never keeps the host array alive.

    Args:
        ref: The reference genome.
        device: A torch device. An index-less ``"cuda"`` is resolved to the current
            CUDA device, so ``"cuda"`` and ``"cuda:0"`` share one entry.

    Returns:
        The cached packed reference on ``device``.

    Raises:
        ImportError: If the ``gpu`` extra (torch and triton) is not installed.
    """
    _require_gpu_extra()
    dev = _normalize_device(device)
    host = ref.reference
    key = (id(host), str(dev))
    hit = _GPU_REF_CACHE.get(key)
    if hit is None:
        hit = GpuReference.from_reference(ref, dev)
        try:
            # Drop the entry when the host array dies, before its id can be reused.
            weakref.finalize(host, _GPU_REF_CACHE.pop, key, None)
        except TypeError:
            # Not weak-referenceable: pin the array instead so its id stays unique
            # for the life of the entry (the pre-weakref behavior; leaks on purpose).
            _GPU_REF_PINNED[key] = host
        _GPU_REF_CACHE[key] = hit
    return hit


def _normalize_device(device: str | torch.device) -> torch.device:
    """``torch.device(device)``, with an index-less CUDA device given its current index.

    Only called in the main process (device builds raise inside DataLoader
    workers), so resolving the current CUDA device here is safe.
    """
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _nonempty(t: torch.Tensor) -> torch.Tensor:
    return t if t.numel() > 0 else t.new_zeros(1)


def _cache_file(ref: Reference) -> Path | None:
    path = Path(ref.path)
    gvlfa = path if is_gvlfa(path) else _cache_dir_for(path)
    if not gvlfa.is_dir() or not os.access(gvlfa, os.W_OK):
        return None
    return gvlfa / CACHE_FILENAME


def _load_cache(
    cache_file: Path, ref: Reference
) -> (
    tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.int64], NDArray[np.uint8]]
    | None
):
    if not cache_file.exists():
        return None
    try:
        with np.load(cache_file, allow_pickle=False) as z:
            if not (
                np.array_equal(z["ctg_offsets"], ref.offsets)
                and z["contigs"].tolist() == list(ref.contigs)
            ):
                return None
            packed = z["packed"]
            runs = (z["runs_start"], z["runs_end"], z["runs_byte"])
    except Exception as e:  # any unreadable/corrupt cache is simply rebuilt
        logger.debug(f"Ignoring unreadable packed reference cache {cache_file}: {e}")
        return None
    if len(packed) != (int(ref.offsets[-1]) + 3) // 4:
        return None
    return (
        packed.astype(np.uint8, copy=False),
        runs[0].astype(np.int64, copy=False),
        runs[1].astype(np.int64, copy=False),
        runs[2].astype(np.uint8, copy=False),
    )


def _write_cache(
    cache_file: Path,
    ref: Reference,
    packed: NDArray[np.uint8],
    runs_start: NDArray[np.int64],
    runs_end: NDArray[np.int64],
    runs_byte: NDArray[np.uint8],
) -> None:
    tmp = cache_file.with_name(f".{cache_file.name}.{uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(
                f,
                packed=packed,
                runs_start=runs_start,
                runs_end=runs_end,
                runs_byte=runs_byte,
                ctg_offsets=np.asarray(ref.offsets, np.int64),
                contigs=np.array(list(ref.contigs), dtype=np.str_),
            )
        os.replace(tmp, cache_file)
    except OSError as e:  # caching is best-effort
        logger.debug(f"Could not write packed reference cache {cache_file}: {e}")
        tmp.unlink(missing_ok=True)
