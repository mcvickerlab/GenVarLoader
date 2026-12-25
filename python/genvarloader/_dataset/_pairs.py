"""A one-dimensional view of (region, sample) pairs of a :class:`Dataset`."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

from ._impl import Dataset


def _indices(idx: ArrayLike, n: int, name: str) -> NDArray[np.intp]:
    """Validate indices into an axis of length ``n`` and make them non-negative."""
    arr = np.asarray(idx)
    if arr.ndim != 1:
        raise ValueError(f"{name} indices must be 1-D, not {arr.ndim}-D.")
    # NumPy reads an empty list as float64.
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} indices must be integers, not {arr.dtype}.")
    if arr.size and (arr.min() < -n or arr.max() >= n):
        raise ValueError(
            f"Some {name} indices are out of bounds for a dataset with {n} {name}s."
        )
    out = arr.astype(np.intp)  # always a copy
    out[out < 0] += n
    return out


class PairDataset:
    """A list of (region, sample) pairs of a :class:`Dataset`.

    Element ``i`` is ``dataset[r_idx[i], s_idx[i]]``. Index it with an integer,
    slice, integer array or boolean mask; an integer returns one instance without
    the batch dimension. Every output kind of the wrapped dataset works. The
    ``with_*`` methods return a new ``PairDataset`` over a modified dataset.

    To use landmarks, call
    :meth:`Dataset.with_landmarks <genvarloader.Dataset.with_landmarks>` before
    wrapping the dataset. Their values are given per region, not per pair.

    Args:
        dataset: An unspliced dataset.
        r_idx: 1-D region indices into ``dataset``, which may be negative.
        s_idx: 1-D sample indices into ``dataset``, one per region index.
        table: Data about each pair, such as labels, with one row per pair. It
            is stored as :attr:`table` and not otherwise read.

    Raises:
        ValueError: The dataset is spliced, the indices are not 1-D integer
            arrays of one length that are in bounds, or ``table`` does not have
            one row per pair.

    Examples:
        .. code-block:: python

            ds = gvl.Dataset.open("dataset.gvl", reference="ref.fa")
            pairs = gvl.PairDataset(ds.with_seqs("haplotypes"), [0, 0, 5], [2, 7, 2])
            len(pairs)  # 3
            pairs[1]  # same as ds.with_seqs("haplotypes")[0, 7]
            pairs[:2]  # a batch of the first 2 pairs
    """

    dataset: Dataset
    """The wrapped dataset."""
    r_idx: NDArray[np.intp]
    """Region index into :attr:`dataset` of each pair."""
    s_idx: NDArray[np.intp]
    """Sample index into :attr:`dataset` of each pair."""
    table: pl.DataFrame | None
    """Data about each pair, if given."""

    def __init__(
        self,
        dataset: Dataset,
        r_idx: ArrayLike,
        s_idx: ArrayLike,
        *,
        table: pl.DataFrame | None = None,
    ):
        if dataset.is_spliced:
            raise ValueError("PairDataset does not support spliced datasets.")
        n_regions, n_samples = dataset.shape
        self.dataset = dataset
        self.r_idx = _indices(r_idx, n_regions, "region")
        self.s_idx = _indices(s_idx, n_samples, "sample")
        if len(self.r_idx) != len(self.s_idx):
            raise ValueError(
                "Region and sample indices must have the same length, not"
                f" {len(self.r_idx)} and {len(self.s_idx)}."
            )
        if table is not None and table.height != len(self.r_idx):
            raise ValueError(
                f"table has {table.height} rows, but there are {len(self.r_idx)} pairs."
            )
        self.table = table

    def __len__(self) -> int:
        return len(self.r_idx)

    def __getitem__(self, idx: int | slice | ArrayLike) -> Any:
        """Eagerly read the pairs at ``idx``.

        Args:
            idx: Pair indices: an integer, slice, integer array or boolean mask.

        Returns:
            What ``dataset[r_idx[idx], s_idx[idx]]`` returns.

        Raises:
            IndexError: ``idx`` is out of bounds, a boolean mask of the wrong length,
                or a tuple of indices.
        """
        r, s = self.r_idx[idx], self.s_idx[idx]
        if r.ndim == 0:
            # Python ints, so that the dataset drops the batch dimension.
            return self.dataset[int(r), int(s)]
        return self.dataset[r, s]

    def _wrap(self, dataset: Dataset) -> PairDataset:
        """The same pairs of another dataset."""
        return PairDataset(dataset, self.r_idx, self.s_idx, table=self.table)

    def with_len(
        self, output_length: Literal["ragged", "variable"] | int
    ) -> PairDataset:
        """:meth:`Dataset.with_len <genvarloader.Dataset.with_len>` on the wrapped dataset.

        Args:
            output_length: The output length.
        """
        return self._wrap(self.dataset.with_len(output_length))

    def with_seqs(self, *args: Any, **kwargs: Any) -> PairDataset:
        """:meth:`Dataset.with_seqs <genvarloader.Dataset.with_seqs>` on the wrapped dataset.

        Args:
            *args: Passed to ``Dataset.with_seqs``.
            **kwargs: Passed to ``Dataset.with_seqs``.
        """
        return self._wrap(self.dataset.with_seqs(*args, **kwargs))

    def with_tracks(self, *args: Any, **kwargs: Any) -> PairDataset:
        """:meth:`Dataset.with_tracks <genvarloader.Dataset.with_tracks>` on the wrapped dataset.

        Args:
            *args: Passed to ``Dataset.with_tracks``.
            **kwargs: Passed to ``Dataset.with_tracks``.
        """
        return self._wrap(self.dataset.with_tracks(*args, **kwargs))

    def with_settings(self, **kwargs: Any) -> PairDataset:
        """:meth:`Dataset.with_settings <genvarloader.Dataset.with_settings>` on the wrapped dataset.

        Args:
            **kwargs: Passed to ``Dataset.with_settings``.

        Raises:
            ValueError: ``splice_info`` would turn on splicing.
        """
        # Checked first: the dataset may reject the value for another reason.
        if kwargs.get("splice_info"):
            raise ValueError("PairDataset does not support splicing.")
        return self._wrap(self.dataset.with_settings(**kwargs))
