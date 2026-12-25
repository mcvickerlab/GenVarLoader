"""Landmarks: genomic coordinates whose index in each haplotype is returned.

See :meth:`Dataset.with_landmarks <genvarloader.Dataset.with_landmarks>`. The
positions themselves are recorded by the Rust kernels that write the haplotypes;
this module holds the coordinates and maps the positions to the returned strand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

_I32 = np.iinfo(np.int32)


def _check_int32(lo: Any, hi: Any) -> None:
    if lo < _I32.min or hi > _I32.max:
        raise ValueError(
            f"Landmark coordinates must fit in int32, but they span {lo} to {hi}."
        )


def _to_int32(values: pl.Series) -> NDArray[np.int32]:
    """An integer (or all-null) Series as int32, nulls as -1."""
    if values.dtype.is_integer() and values.null_count() < len(values):
        _check_int32(values.min(), values.max())
    return values.cast(pl.Int32).fill_null(-1).to_numpy()


def landmark_matrix(values: pl.Series | NDArray) -> NDArray[np.int32]:
    """Landmark coordinates as an ``(n, K)`` matrix.

    Args:
        values: ``n`` rows of coordinates: an integer Series (``K = 1``), a
            list-of-integer Series (``K`` is the longest row), an array-of-integer
            Series (``K`` is its width) or an ``(n, K)`` integer array, which may
            be masked.

    Returns:
        The coordinates, with short rows, nulls and masked entries filled with -1.

    Raises:
        ValueError: The values are not integers, do not fit in int32, or are an
            array that is not 2-D.
    """
    if isinstance(values, np.ndarray):
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Landmarks must be integers, not {values.dtype}.")
        if values.ndim != 2:
            raise ValueError(
                f"A landmark array must have shape (n_regions, K), not {values.shape}."
            )
        data, mask = np.ma.getdata(values), np.ma.getmaskarray(values)
        # Masked entries hide arbitrary data, so only the others are checked.
        valid = data[~mask]
        if valid.size:
            _check_int32(valid.min(), valid.max())
        out = np.array(data, np.int32, order="C")
        out[mask] = -1
        return out

    dtype = values.dtype
    is_list = isinstance(dtype, (pl.List, pl.Array))
    inner = dtype.inner if isinstance(dtype, (pl.List, pl.Array)) else dtype
    # Null: every row is null or empty.
    if not (inner.is_integer() or inner == pl.Null):
        raise ValueError(
            "Landmarks must be an integer or list-of-integer column, but"
            f" {values.name!r} is {values.dtype}."
        )
    if not is_list:
        return _to_int32(values)[:, None]
    width = 0
    if isinstance(dtype, pl.Array):
        width = dtype.size  # K, even if every row is null
        values = values.cast(pl.List(dtype.inner))
    lengths = values.list.len().fill_null(0).to_numpy()
    out = np.full((len(values), int(lengths.max(initial=width))), -1, np.int32)
    # explode() turns an empty or null row into a null, so leave those out.
    filled = np.arange(out.shape[1]) < lengths[:, None]
    out[filled] = _to_int32(values.filter(lengths > 0).explode())
    return out


@dataclass(frozen=True, slots=True)
class Landmarks:
    """The landmarks of every region of a dataset."""

    coords: NDArray[np.int32]
    """``(R, K)`` 0-based contig coordinates in ON-DISK region order, over the full dataset; -1 for none."""
    ploidy: int

    def batch(self, r_idx: NDArray[np.integer]) -> LandmarkBatch:
        """The landmarks of queries on on-disk regions ``r_idx``, with no positions yet."""
        coords = self.coords[r_idx]
        b, k = coords.shape
        return LandmarkBatch(coords, np.full((b, self.ploidy, k), -1, np.int32))


@dataclass(slots=True)
class LandmarkBatch:
    """One batch's landmarks. The haplotype reconstructor fills :attr:`pos` in place."""

    coords: NDArray[np.int32]
    """``(b, K)`` contig coordinates."""
    pos: NDArray[np.int32]
    """``(b, P, K)`` index of each landmark in each haplotype; -1 for none."""

    def kernel_args(self, qsel: NDArray[np.integer]) -> dict[str, NDArray[np.int32]]:
        """Kernel keywords that record the positions of queries ``qsel``.

        Pass ``landmark_pos`` to :meth:`store` once the kernel has filled it.
        Empty when there are no landmarks (``K == 0``), which the kernels reject.
        """
        _, P, K = self.pos.shape
        if K == 0:
            return {}
        return {
            "landmarks": self.coords[qsel],
            "landmark_pos": np.full((len(qsel) * P, K), -1, np.int32),
        }

    def store(
        self, qsel: NDArray[np.integer], kernel_args: dict[str, NDArray[np.int32]]
    ) -> None:
        """Copy the positions a kernel wrote for queries ``qsel`` into :attr:`pos`."""
        if kernel_args:
            self.pos[qsel] = kernel_args["landmark_pos"].reshape(
                len(qsel), *self.pos.shape[1:]
            )

    def reverse(
        self, to_rc: NDArray[np.bool_] | None, lengths: NDArray[np.integer]
    ) -> None:
        """Map positions to the reverse complement: ``i`` becomes ``L - 1 - i``.

        Args:
            to_rc: ``(b,)`` queries that are reverse-complemented, if any.
            lengths: ``(b, P)`` haplotype lengths ``L``, before any batch padding.
        """
        if to_rc is None or not to_rc.any():
            return
        last = np.asarray(lengths, np.int32)[..., None] - 1
        found = to_rc[:, None, None] & (self.pos >= 0)
        np.subtract(last, self.pos, out=self.pos, where=found)
