import os
import sys
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TypeGuard, TypeVar, cast, overload

import numpy as np
import polars as pl
from numpy.typing import NDArray

from ._types import DTYPE, Idx

# Trailing separator: a sibling directory named ``genvarloader*`` is not in-package.
_PKG_DIR = str(Path(__file__).resolve().parent) + os.sep


def warn_deprecated(message: str) -> None:
    """Emit a ``DeprecationWarning`` attributed to the first caller outside gvl.

    A fixed ``stacklevel`` breaks when a public method is reached through a
    subclass override that calls ``super()`` (e.g. ``RaggedDataset.with_seqs``):
    the warning would then point inside the package, and Python's default
    filter only shows ``DeprecationWarning`` attributed to ``__main__``.

    Args:
        message: The warning message.
    """
    # stacklevel=1 is this function; 2 is ``frame`` (our caller).
    level = 2
    frame = sys._getframe(1)
    while frame is not None and str(
        Path(frame.f_code.co_filename).resolve()
    ).startswith(_PKG_DIR):
        frame = frame.f_back
        level += 1
    warnings.warn(message, DeprecationWarning, stacklevel=level)


def is_dtype(arr: Any, dtype: type[DTYPE]) -> TypeGuard[NDArray[DTYPE]]:
    return isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, dtype)


def get_rel_starts(
    starts: NDArray[np.int64], ends: NDArray[np.int64]
) -> NDArray[np.int64]:
    rel_starts: NDArray[np.int64] = np.concatenate(
        [[0], (ends - starts).cumsum()[:-1]], dtype=np.int64
    )
    return rel_starts


@overload
def normalize_contig_name(contig: str, contigs: Iterable[str]) -> str | None: ...
@overload
def normalize_contig_name(
    contig: list[str], contigs: Iterable[str]
) -> list[str | None]: ...
def normalize_contig_name(
    contig: str | list[str], contigs: Iterable[str]
) -> str | None | list[str | None]:
    """Normalize the contig name to match the naming scheme of `contigs`.

    Args:
        contig (str): Contig name to normalize.
        contigs (Iterable[str]): Collection of contig names to normalize against.
    """
    _contigs = (
        {f"{c[3:]}": c for c in contigs if c.startswith("chr")}
        | {f"chr{c}": c for c in contigs if not c.startswith("chr")}
        | {c: c for c in contigs}
    )
    if isinstance(contig, str):
        return _contigs.get(contig, None)
    else:
        return [_contigs.get(c, None) for c in contig]


ITYPE = TypeVar("ITYPE", bound=np.integer)


def lengths_to_offsets(
    lengths: NDArray[np.integer], dtype: type[ITYPE] = np.int64
) -> NDArray[ITYPE]:
    """Converts the number of elements in each group to a 1D array of offsets."""
    offsets = np.empty(lengths.size + 1, dtype=dtype)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    return offsets


def track_major_to_query_major(
    buf: NDArray[np.float32], query_offsets: NDArray[np.integer], n_tracks: int
) -> NDArray[np.float32]:
    """Reorder a track-major track buffer into query-major order.

    Track kernels fill one track at a time, giving ``[t0: q0 q1 ...][t1: q0 q1 ...]``,
    where each query's block (all ploidy rows for that query) is contiguous. Ragged
    track outputs are shaped ``(b, t, [p], l)``, so the buffer must be
    ``[q0: t0 t1 ...][q1: t0 t1 ...]``.

    Args:
        buf: Track-major buffer of length ``n_tracks * query_offsets[-1]``.
        query_offsets: Offsets (length ``b + 1``) of each query's block within one
            track's section of ``buf``.
        n_tracks: Number of tracks.

    Returns:
        ``buf`` unchanged when ``n_tracks == 1``, else a reordered copy.
    """
    if n_tracks == 1:
        return buf
    n_per_track = int(query_offsets[-1])
    lengths = np.diff(query_offsets)
    if len(lengths) == 0 or n_per_track == 0:
        return buf
    if (lengths == lengths[0]).all():
        # Fixed-length blocks: a plain (t, b, l) -> (b, t, l) transpose.
        return np.ascontiguousarray(
            buf.reshape(n_tracks, len(lengths), int(lengths[0])).swapaxes(0, 1)
        ).reshape(-1)
    # Ragged: gather each (query, track) block from its track-major position.
    src_starts = (
        query_offsets[:-1, None] + np.arange(n_tracks)[None, :] * n_per_track
    ).ravel()  # (b t)
    block_lens = np.repeat(lengths, n_tracks)  # (b t)
    dst_starts = lengths_to_offsets(block_lens)[:-1]
    src_idx = np.repeat(src_starts - dst_starts, block_lens) + np.arange(
        n_tracks * n_per_track
    )
    return buf[src_idx]


def idx_like_to_array(idx: Idx, max_len: int) -> NDArray[np.integer]:
    """Convert an index-like object to an array of non-negative indices.

    Shapes of multi-dimensional indices are preserved.
    """
    if isinstance(idx, (Sequence, pl.Series)):
        idx = cast(NDArray, np.array(idx))
        assert is_dtype(idx, np.integer) or is_dtype(idx, np.bool_)

    if isinstance(idx, slice):
        _idx = np.arange(
            idx.start or 0, idx.stop or max_len, idx.step or 1, dtype=np.intp
        )
    elif is_dtype(idx, np.bool_):
        _idx = idx.nonzero()[0]
    else:
        _idx = idx

    if (
        isinstance(_idx, (int, np.integer))
        or isinstance(_idx, np.ndarray)
        and _idx.ndim == 0
    ):
        _idx = np.atleast_1d(_idx)

    # unable to type narrow from NDArray[bool] since it's a generic type
    _idx = cast(NDArray[np.integer], _idx)

    # handle negative indices (non-mutating to support read-only inputs e.g. arrow-backed views)
    if isinstance(_idx, np.ndarray) and not _idx.flags.writeable:
        _idx = _idx.copy()
    _idx[_idx < 0] += max_len

    return _idx
