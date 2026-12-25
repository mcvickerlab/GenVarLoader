"""A one-dimensional view of (region, sample) pairs of a :class:`Dataset`."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

from .._table import Table
from ._impl import Dataset
from ._landmarks import landmark_matrix
from ._reference import Reference

if TYPE_CHECKING:
    import genoray
    import torch
    import torch.utils.data as td

    from .._gpu._loader import DeviceDataLoader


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


def _region_keys(table: pl.DataFrame) -> pl.DataFrame:
    """The region of each row of a pair table without nulls, checked.

    Args:
        table: The pair table.

    Returns:
        ``chrom`` and any ``strand`` as strings, and the coordinates as Int64.

    Raises:
        ValueError: A coordinate is not an integer, a region ends before it starts,
            or a strand is not one of "+", "-" and ".".
    """
    keys = {"chrom": table["chrom"].cast(pl.String)}
    for column in ("chromStart", "chromEnd"):
        values = table[column]
        if values.dtype.is_numeric():
            # Null if it does not fit. Whole floats pass, as in Dataset.from_svar3.
            keys[column] = values.cast(pl.Int64, strict=False)
            valid = keys[column].is_not_null().all() and (keys[column] == values).all()
        else:
            valid = False
        if not valid:
            raise ValueError(
                f"Column {column!r} of the pair table must have integers"
                f" (its type is {values.dtype})."
            )
    backwards = keys["chromEnd"] < keys["chromStart"]
    if backwards.any():
        raise ValueError(
            "The pair table has 'chromEnd' less than 'chromStart', first in row"
            f" {backwards.arg_max()}."
        )
    if "strand" in table.columns:
        keys["strand"] = table["strand"].cast(pl.String)
        unknown = set(keys["strand"].unique()) - {"+", "-", "."}
        if unknown:
            raise ValueError(
                "Column 'strand' of the pair table must have only '+', '-' or '.',"
                f" not {sorted(unknown)[:5]}."
            )
    return pl.DataFrame(keys)


class PairDataset:
    """A list of (region, sample) pairs of a :class:`Dataset`.

    Element ``i`` is ``dataset[r_idx[i], s_idx[i]]``. Index it with an integer,
    slice, integer array or boolean mask; an integer returns one instance without
    the batch dimension. Every output kind of the wrapped dataset works. The
    ``with_*`` methods return a new ``PairDataset`` over a modified dataset.

    :meth:`from_svar3` builds one from a table of pairs and an SVAR3 store.

    To use landmarks, pass ``landmarks=`` to :meth:`from_svar3`, or call
    :meth:`Dataset.with_landmarks <genvarloader.Dataset.with_landmarks>` before
    wrapping the dataset. The latter takes values per region, not per pair.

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

    @classmethod
    def from_svar3(
        cls,
        svar3: str | Path | genoray.SparseVar3,
        pairs: str | Path | pl.DataFrame,
        reference: str | Path | Reference,
        *,
        landmarks: str | None = None,
        max_jitter: int = 0,
        jitter: int = 0,
        rng: int | np.random.Generator | None = False,
        deterministic: bool = True,
        rc_neg: bool = True,
        var_fields: list[str] | None = None,
    ) -> PairDataset:
        """Open the pairs listed in a table directly from an SVAR3 (``.svar3``) store.

        Rows with the same coordinates, strand and landmarks share one region of
        :attr:`dataset`, and only the samples named in the table are opened.
        Regions and samples are in the order the table first names them. Nothing
        is written; see
        :meth:`Dataset.from_svar3 <genvarloader.Dataset.from_svar3>`.

        Args:
            svar3: Path to a ``.svar3`` store, or a :class:`genoray.SparseVar3`.
            pairs: A DataFrame, or a path to a csv, tsv, txt, parquet, arrow or
                ipc file, with one row per pair and columns ``chrom``,
                ``chromStart``, ``chromEnd``, ``sample`` and optionally
                ``strand``. ``sample`` is compared to the store's sample names as
                a string. Row order is kept, pairs may repeat, and the whole
                table, including any other columns, is kept as :attr:`table`.
            reference: Path to a reference genome or a :class:`Reference`.
            landmarks: A column of ``pairs`` with the landmarks of each row's
                region, as integers or lists of integers. See
                :meth:`Dataset.with_landmarks <genvarloader.Dataset.with_landmarks>`.
                Lists need a DataFrame, parquet or arrow.
            max_jitter: Maximum jitter.
            jitter: Amount of jitter, at most ``max_jitter``.
            rng: Random seed or generator for stochastic operations.
            deterministic: As :meth:`Dataset.open`'s ``deterministic``.
            rc_neg: Whether to reverse-complement sequences on negative strands.
            var_fields: As :meth:`Dataset.open`'s ``var_fields``.

        Returns:
            The pairs, with haplotype output.

        Raises:
            ValueError: The table is empty; a needed column is missing or has
                nulls; a coordinate is not an integer, or a ``chromEnd`` is less
                than its ``chromStart``; a strand is not "+", "-" or "."; a sample
                is not in the store; the landmarks are not integers or do not fit
                in int32; or
                :meth:`Dataset.from_svar3 <genvarloader.Dataset.from_svar3>`
                rejects an argument.

        Examples:
            .. code-block:: python

                pairs = gvl.PairDataset.from_svar3(
                    "cohort.svar3", "pairs.parquet", "ref.fa", landmarks="sites"
                )
                haps, pos = pairs[:64]
        """
        if isinstance(pairs, pl.DataFrame):
            table = pairs
        else:
            # Inferred as integers, IDs would lose leading zeros and a contig
            # column could fail to parse at its first "X".
            try:
                table = Table._read_path(
                    Path(pairs),
                    schema_overrides={"chrom": pl.String, "sample": pl.String},
                )
            except pl.exceptions.NoDataError as e:
                raise ValueError("The pair table is empty.") from e

        required = ["chrom", "chromStart", "chromEnd", "sample"]
        needed = required if landmarks is None else [*required, landmarks]
        if missing := [c for c in needed if c not in table.columns]:
            raise ValueError(f"The pair table is missing columns {missing}.")
        if table.height == 0:
            raise ValueError("The pair table is empty.")
        region_cols = ["chrom", "chromStart", "chromEnd"]
        if "strand" in table.columns:
            region_cols.append("strand")
        # Null landmarks are allowed: they mean "no landmark".
        if nulls := [c for c in [*region_cols, "sample"] if table[c].null_count()]:
            raise ValueError(f"The pair table has nulls in columns {nulls}.")

        sample = table["sample"].cast(pl.String)
        samples = sample.unique(maintain_order=True)
        s_idx = sample.replace_strict(
            samples, pl.arange(len(samples), eager=True), return_dtype=pl.Int64
        )

        # A region is a distinct (coordinates, strand, landmarks) row.
        keys = _region_keys(table)
        matrix = None
        if landmarks is not None:
            matrix = landmark_matrix(table[landmarks])
            keys = keys.hstack(
                [pl.Series(f"_landmark{i}", col) for i, col in enumerate(matrix.T)]
            )
        regions = keys.unique(maintain_order=True)
        r_idx = keys.join(
            regions.with_row_index("_r_idx"),
            on=keys.columns,
            how="left",
            maintain_order="left",
            nulls_equal=True,
        )["_r_idx"]

        # Keeps the order of both axes, so r_idx and s_idx index into it.
        dataset = Dataset.from_svar3(
            svar3,
            regions.select(region_cols),
            reference,
            samples.to_list(),
            max_jitter=max_jitter,
            jitter=jitter,
            rng=rng,
            deterministic=deterministic,
            rc_neg=rc_neg,
            var_fields=var_fields,
        )
        if matrix is not None:
            # The first row of each region, in region order. Taken from the matrix
            # rather than the key columns, of which there are none when K is 0.
            first_rows = np.unique(r_idx.to_numpy(), return_index=True)[1]
            dataset = dataset.with_landmarks(matrix[first_rows])
        return cls(dataset, r_idx.to_numpy(), s_idx.to_numpy(), table=table)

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

    def to_dataloader(
        self,
        batch_size: int = 1,
        shuffle: bool = False,
        sampler: td.Sampler | Iterable | None = None,
        num_workers: int = 0,
        collate_fn: Callable | None = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        timeout: float = 0,
        worker_init_fn: Callable | None = None,
        multiprocessing_context: Callable | None = None,
        generator: torch.Generator | None = None,
        *,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        pin_memory_device: str = "",
        return_indices: bool = False,
        transform: Callable | None = None,
        mode: Literal["buffered", "double_buffered"] | None = None,
        buffer_bytes: int = 2 * 1024**3,
        copy: bool = True,
        heartbeat_seconds: float = 60.0,
        device: str | torch.device | None = None,
    ) -> td.DataLoader | DeviceDataLoader:
        """Convert the pairs to a PyTorch :class:`DataLoader <torch.utils.data.DataLoader>`.

        Works like
        :meth:`Dataset.to_dataloader <genvarloader.Dataset.to_dataloader>`, with the same
        arguments, defaults and supported combinations, except that it loads the
        listed pairs, and ``sampler`` and ``return_indices`` use positions in them.
        Requires PyTorch to be installed.

        Args:
            batch_size: How many pairs per batch to load.
            shuffle: Whether to draw a new order of the pairs every epoch.
            sampler: Yields positions in the pairs, or lists of them as batches.
            num_workers: As ``Dataset.to_dataloader``'s.
            collate_fn: As ``Dataset.to_dataloader``'s.
            pin_memory: As ``Dataset.to_dataloader``'s.
            drop_last: As ``Dataset.to_dataloader``'s.
            timeout: As ``Dataset.to_dataloader``'s.
            worker_init_fn: As ``Dataset.to_dataloader``'s.
            multiprocessing_context: As ``Dataset.to_dataloader``'s.
            generator: As ``Dataset.to_dataloader``'s.
            prefetch_factor: As ``Dataset.to_dataloader``'s.
            persistent_workers: As ``Dataset.to_dataloader``'s.
            pin_memory_device: As ``Dataset.to_dataloader``'s.
            return_indices: Whether to append one array with the position in the pairs
                of each instance to each batch, such that ``pairs.table[idx.numpy()]``
                has the batch's rows of :attr:`table`.
            transform: Called on each batch as ``transform(*data)``, or
                ``transform(*data, idx)`` with ``return_indices=True``.
            mode: As ``Dataset.to_dataloader``'s.
            buffer_bytes: As ``Dataset.to_dataloader``'s.
            copy: As ``Dataset.to_dataloader``'s.
            heartbeat_seconds: As ``Dataset.to_dataloader``'s.
            device: As ``Dataset.to_dataloader``'s.

        Returns:
            As ``Dataset.to_dataloader``.

        Raises:
            ImportError: As ``Dataset.to_dataloader``.
            ValueError: As ``Dataset.to_dataloader``.

        Examples:
            .. code-block:: python

                loader = pairs.to_dataloader(
                    batch_size=64, shuffle=True, return_indices=True
                )
                for haps, idx in loader:
                    labels = pairs.table["label"][idx.numpy()]
        """
        return self.dataset._make_dataloader(
            pairs=(self.r_idx, self.s_idx),
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
            multiprocessing_context=multiprocessing_context,
            generator=generator,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            pin_memory_device=pin_memory_device,
            return_indices=return_indices,
            transform=transform,
            mode=mode,
            buffer_bytes=buffer_bytes,
            copy=copy,
            heartbeat_seconds=heartbeat_seconds,
            device=device,
        )
