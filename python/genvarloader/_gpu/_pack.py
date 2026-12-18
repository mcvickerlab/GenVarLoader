"""2-bit packing of a reference sequence, numpy only.

Encoding: A=0, C=1, G=2, T=3. Base ``i`` lives in byte ``i >> 2`` at bits
``(i & 3) * 2`` (little-endian within the byte). Every byte not in ``b"ACGT"`` is
recorded in a sorted run table ``(start, end, byte)`` of maximal same-byte runs;
its 2-bit slot holds 0 and is overridden by the run on decode.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["pack_2bit", "unpack_2bit"]

DEFAULT_CHUNK = 64 * 1024 * 1024
"""Bytes of input processed at a time, bounding extra host memory for huge memmaps."""

_ACGT = np.frombuffer(b"ACGT", np.uint8)

_CODE = np.zeros(256, np.uint8)
_CODE[_ACGT] = np.arange(4, dtype=np.uint8)

_IS_OTHER = np.ones(256, np.bool_)
_IS_OTHER[_ACGT] = False

_SHIFTS = np.array([0, 2, 4, 6], np.uint8)


def pack_2bit(
    seq: NDArray[np.uint8], chunk_size: int = DEFAULT_CHUNK
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.int64], NDArray[np.uint8]]:
    """Pack a byte sequence into 2 bits per base plus a run table for non-ACGT bytes.

    Args:
        seq: 1-D uint8 sequence (may be an ``np.memmap``).
        chunk_size: Number of input bytes processed at a time. Rounded up to a
            multiple of 4.

    Returns:
        ``(packed, runs_start, runs_end, runs_byte)``: ``packed`` has
        ``ceil(len(seq) / 4)`` bytes; the runs are maximal same-byte runs of
        non-ACGT bytes, sorted by start, with half-open ``[start, end)`` bounds.
    """
    seq = np.asarray(seq).reshape(-1)
    if seq.dtype != np.uint8:
        raise TypeError(f"seq must be uint8, got {seq.dtype}")
    n = len(seq)
    chunk_size = max(4, -(-chunk_size // 4) * 4)

    packed = np.empty((n + 3) // 4, np.uint8)
    starts: list[NDArray[np.int64]] = []
    ends: list[NDArray[np.int64]] = []
    bytes_: list[NDArray[np.uint8]] = []

    for c_s in range(0, n, chunk_size):
        c_e = min(c_s + chunk_size, n)
        chunk = np.asarray(seq[c_s:c_e])

        codes = _CODE[chunk]
        if len(codes) % 4:
            codes = np.concatenate([codes, np.zeros(4 - len(codes) % 4, np.uint8)])
        packed[c_s // 4 : (c_s + len(codes)) // 4] = np.bitwise_or.reduce(
            codes.reshape(-1, 4) << _SHIFTS, axis=1
        )

        # Run boundaries: a non-ACGT byte that differs from its neighbor. Neighbors
        # come from the adjacent chunks so runs spanning chunks are not split.
        other = _IS_OTHER[chunk]
        if not other.any():
            continue
        prev = np.empty_like(chunk)
        prev[1:] = chunk[:-1]
        prev[0] = seq[c_s - 1] if c_s > 0 else chunk[0] ^ 0xFF
        nxt = np.empty_like(chunk)
        nxt[:-1] = chunk[1:]
        nxt[-1] = seq[c_e] if c_e < n else chunk[-1] ^ 0xFF
        is_start = np.flatnonzero(other & (chunk != prev))
        is_end = np.flatnonzero(other & (chunk != nxt))
        starts.append(is_start.astype(np.int64) + c_s)
        ends.append(is_end.astype(np.int64) + c_s + 1)
        bytes_.append(chunk[is_start])

    runs_start = np.concatenate(starts) if starts else np.empty(0, np.int64)
    runs_end = np.concatenate(ends) if ends else np.empty(0, np.int64)
    runs_byte = np.concatenate(bytes_) if bytes_ else np.empty(0, np.uint8)
    return packed, runs_start, runs_end, runs_byte


def unpack_2bit(
    packed: NDArray[np.uint8],
    runs_start: NDArray[np.int64],
    runs_end: NDArray[np.int64],
    runs_byte: NDArray[np.uint8],
    n: int,
) -> NDArray[np.uint8]:
    """Invert :func:`pack_2bit`.

    Args:
        packed: 2-bit packed bases.
        runs_start: Run starts.
        runs_end: Run ends (exclusive).
        runs_byte: Byte of each run.
        n: Length of the original sequence.

    Returns:
        The original uint8 sequence of length ``n``.
    """
    codes = (packed[:, None] >> _SHIFTS) & 3
    out = _ACGT[codes.reshape(-1)[:n]]
    lengths = np.asarray(runs_end, np.int64) - np.asarray(runs_start, np.int64)
    if len(lengths):
        run_offsets = np.cumsum(lengths) - lengths
        pos = np.arange(lengths.sum(), dtype=np.int64)
        pos += np.repeat(np.asarray(runs_start, np.int64) - run_offsets, lengths)
        out[pos] = np.repeat(runs_byte, lengths)
    return out
