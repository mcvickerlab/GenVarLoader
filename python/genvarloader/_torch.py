from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from loguru import logger
from numpy.typing import ArrayLike, NDArray
from seqpro.rag import Ragged, is_rag_dtype

from ._chunked import ChunkPlanner
from ._types import AnnotatedHaps
from ._utils import lengths_to_offsets

try:
    import torch
    import torch.utils.data as td

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TYPE_CHECKING:
    import torch
    import torch.utils.data as td

    from ._dataset._impl import Dataset


Pairs = tuple[NDArray[np.intp], NDArray[np.intp]]
"""Region and sample indices of the pairs of a ``PairDataset``."""


def no_torch_error(*args, **kwargs):
    raise ImportError(
        "PyTorch is not available. Please install PyTorch to use this function/class."
    )


def requires_torch(func):
    if TORCH_AVAILABLE:
        return func
    else:
        return no_torch_error


class _AutoBatchSampler:
    """Batch a sampler of unknown kind, deciding by the first item it yields.

    Single indices are grouped into batches. Items that are already batches of
    indices pass through unchanged. The kind is decided while iterating, so a
    sampler that draws from an RNG is not advanced by an extra peek.
    """

    def __init__(self, sampler: Iterable, batch_size: int, drop_last: bool):
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = drop_last
        self._yields_batches: bool | None = None

    def __iter__(self) -> Iterator[Any]:
        it = iter(self.sampler)
        try:
            first = next(it)
        except StopIteration:
            return
        self._yields_batches = np.ndim(first) > 0
        items = chain([first], it)
        if self._yields_batches:
            yield from items
        else:
            yield from td.BatchSampler(items, self.batch_size, self.drop_last)

    def __len__(self) -> int:
        n = len(self.sampler)  # type: ignore[arg-type]
        if n == 0:
            return 0
        if self._yields_batches is None:
            self._yields_batches = np.ndim(next(iter(self.sampler))) > 0
        if self._yields_batches:
            return n
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)


def _as_batch_sampler(
    sampler: Iterable, batch_size: int, drop_last: bool
) -> td.BatchSampler | _AutoBatchSampler:
    """Make a user's sampler yield batches of indices."""
    if isinstance(sampler, td.BatchSampler):
        return sampler
    # Known to yield single indices, so len() never has to draw from them.
    index_samplers = (
        td.SequentialSampler,
        td.RandomSampler,
        td.SubsetRandomSampler,
        td.WeightedRandomSampler,
        td.DistributedSampler,
        StratifiedSampler,
    )
    if type(sampler) in index_samplers:
        return td.BatchSampler(sampler, batch_size, drop_last)
    return _AutoBatchSampler(sampler, batch_size, drop_last)


def _cells(
    dataset: Dataset, pairs: Pairs | None, idx: ArrayLike
) -> tuple[NDArray[np.integer], NDArray[np.integer]]:
    """Region and sample indices of the loader indices ``idx``.

    These are positions in ``pairs`` if given, else flat indices into ``dataset``.
    """
    if pairs is None:
        return np.unravel_index(idx, dataset.shape)  # type: ignore[return-value]
    r_idx, s_idx = pairs
    return r_idx[idx], s_idx[idx]


class EpochPlanner:
    """Plan the chunks of one epoch at a time for the buffered loaders.

    Args:
        dataset: A raw gvl Dataset (not a TorchDataset wrapper), so that
            ``_output_bytes_per_instance`` and ``.shape`` are available.
        batch_sampler: Yields the batches of indices of one epoch each time it is
            iterated. They are positions in ``pairs`` if given, else flat dataset
            indices.
        drop_last: Whether to drop a short final batch.
        slot_bytes: Byte budget of a chunk.
        include_offsets: Whether to add the serialized offset/lengths overhead to
            the byte table. Required for ``double_buffered``, whose fixed-size shm
            slots must hold the full serialized chunk (payload + offsets);
            ``buffered`` packs by payload alone since it never serializes into a
            fixed slot.
        pairs: Region and sample indices of the pairs to load. Only these are
            sized, not the whole grid.
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_sampler: td.BatchSampler | _AutoBatchSampler,
        drop_last: bool,
        slot_bytes: int,
        include_offsets: bool = False,
        pairs: Pairs | None = None,
    ):
        self.dataset = dataset
        self.pairs = pairs
        self.batch_sampler = batch_sampler
        self.drop_last = drop_last
        self.slot_bytes = slot_bytes
        # Without pairs, the entire (n_regions, n_samples) grid.
        regions, samples = (None, None) if pairs is None else pairs
        bpi = dataset._output_bytes_per_instance(
            regions, samples, include_offsets=include_offsets
        )
        # 1-D, so that the sampler's indices index it with or without pairs.
        self.bytes_per_instance = np.asarray(bpi, dtype=np.int64).reshape(-1)

    def draw(self) -> tuple[NDArray[np.int64], ChunkPlanner]:
        """Draw a fresh epoch order from the sampler and plan its chunks.

        Returns:
            The sampler's indices in epoch order, and the plan of their chunks.

        Raises:
            ValueError: If the batches other than a shorter final one differ in
                size, or a batch exceeds the byte budget.
        """
        flat: list[int] = []
        sizes: list[int] = []
        for batch in self.batch_sampler:
            flat.extend(batch)
            sizes.append(len(batch))

        batch_size = sizes[0] if sizes else 1
        if len(sizes) == 1:
            # A lone batch may itself be the short final one.
            batch_size = max(batch_size, self.batch_sampler.batch_size)
        if any(n != batch_size for n in sizes[:-1]) or (
            sizes and not 0 < sizes[-1] <= batch_size
        ):
            raise ValueError(
                "mode='buffered' and mode='double_buffered' need every batch from the"
                " sampler to have the same size, except a shorter final batch. Use"
                " mode=None for batches of varying size."
            )
        if self.drop_last and sizes and sizes[-1] < batch_size:
            del flat[-sizes[-1] :]

        idx = np.asarray(flat, dtype=np.int64)
        r_idx, s_idx = _cells(self.dataset, self.pairs, idx)
        return idx, ChunkPlanner(
            r_idx=r_idx,
            s_idx=s_idx,
            batch_size=batch_size,
            bytes_per_instance=self.bytes_per_instance[idx],
            slot_bytes=self.slot_bytes,
        )

    def warn_if_batch_may_not_fit(self) -> None:
        """Warn if an unlucky order could put more than ``slot_bytes`` in a batch."""
        costs = self.bytes_per_instance
        k = min(self.batch_sampler.batch_size, costs.size)
        if k == 0:
            return
        worst = int(np.partition(costs, -k)[-k:].sum())
        if worst > self.slot_bytes:
            logger.warning(
                f"A batch of the {k} largest instances needs {worst} bytes, but the"
                f" buffer holds {self.slot_bytes} bytes per chunk. An epoch whose order"
                " puts too many large instances in one batch will raise a ValueError"
                " when it starts. Raise buffer_bytes or lower batch_size to rule this"
                " out."
            )

    def __len__(self) -> int:
        """Number of batches in an epoch."""
        sampler = self.batch_sampler
        if self.drop_last and type(sampler) is td.BatchSampler:
            return len(sampler.sampler) // sampler.batch_size  # type: ignore[arg-type]
        return len(sampler)


def _finish_batch(
    dataset: Dataset,
    pairs: Pairs | None,
    batch: Any,
    idx: ArrayLike,
    include_indices: bool,
    transform: Callable | None,
) -> Any:
    """Apply ``return_indices`` and ``transform`` to one batch of dataset output.

    ``idx`` has the loader indices of the batch. With ``pairs``, the batch gets them as
    they are, since pairs may repeat. Otherwise it gets the matching region and sample
    indices of the full dataset, of which ``dataset`` may be a subset.
    """
    if not isinstance(batch, tuple):
        batch = (batch,)

    if include_indices:
        if pairs is None:
            batch = (*batch, *dataset._to_full_idx(*_cells(dataset, None, idx)))
        else:
            batch = (*batch, np.asarray(idx))

    if transform is not None:
        batch = transform(*batch)
    elif len(batch) == 1:
        batch = batch[0]

    return batch


@requires_torch
def get_dataloader(
    dataset,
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
    mode: Literal["buffered", "double_buffered"] | None = None,
    buffer_bytes: int = 2 * 1024**3,
    copy: bool = True,
    heartbeat_seconds: float = 60.0,
    return_indices: bool = False,
    transform: Callable | None = None,
    pairs: Pairs | None = None,
):
    # ``return_indices``, ``transform`` and ``pairs`` are for the buffered modes only;
    # with mode=None the TorchDataset passed as ``dataset`` applies them.
    if mode is None:
        if num_workers > 1:
            logger.warning(
                "It is recommended to use num_workers <= 1 with GenVarLoader since it leverages"
                " multithreading which has lower overhead than multiprocessing."
            )

        if sampler is None:
            sampler = get_sampler(
                len(dataset),
                batch_size,
                shuffle,
                drop_last,
                generator=generator,
            )
        else:
            sampler = _as_batch_sampler(sampler, batch_size, drop_last)

        return td.DataLoader(
            dataset,
            batch_size=None,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
            multiprocessing_context=multiprocessing_context,
            generator=generator,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            pin_memory_device=pin_memory_device,
        )

    if mode not in {"buffered", "double_buffered"}:
        raise ValueError(
            f"unknown mode={mode!r}; expected None, 'buffered', or 'double_buffered'"
        )
    if num_workers > 0:
        raise ValueError(
            f"mode={mode!r} is incompatible with num_workers>0; "
            "the loader IS the concurrency strategy"
        )

    if isinstance(sampler, td.BatchSampler):
        if batch_size != 1 and batch_size != sampler.batch_size:
            logger.warning(
                f"Both a BatchSampler and an explicit batch_size={batch_size} "
                "were passed; the BatchSampler's batch_size="
                f"{sampler.batch_size} takes precedence."
            )

    if sampler is None:
        n_instances = len(dataset) if pairs is None else len(pairs[0])
        batch_sampler = get_sampler(
            n_instances, batch_size, shuffle, drop_last, generator=generator
        )
    else:
        batch_sampler = _as_batch_sampler(sampler, batch_size, drop_last)

    n_slots = 1 if mode == "buffered" else 2
    epochs = EpochPlanner(
        dataset,
        batch_sampler,
        drop_last,
        slot_bytes=buffer_bytes // n_slots,
        include_offsets=(mode == "double_buffered"),
        pairs=pairs,
    )
    if sampler is None and not shuffle:
        epochs.draw()  # every epoch has this order, so an oversized batch raises now
    elif isinstance(batch_sampler, td.BatchSampler):
        epochs.warn_if_batch_may_not_fit()

    finish_batch = partial(
        _finish_batch,
        dataset,
        pairs,
        include_indices=return_indices,
        transform=transform,
    )

    if mode == "buffered":
        from ._buffered_loader import make_buffered_dataset

        inner_ds = make_buffered_dataset(dataset, epochs, finish_batch)
    else:
        from ._double_buffered_loader import make_double_buffered_dataset

        inner_ds = make_double_buffered_dataset(
            dataset,
            epochs,
            finish_batch,
            copy=copy,
            heartbeat_seconds=heartbeat_seconds,
        )

    return td.DataLoader(
        inner_ds,
        batch_size=None,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        pin_memory_device=pin_memory_device,
    )


@requires_torch
def get_sampler(
    ds_len: int,
    batch_size: int,
    shuffle: bool = False,
    drop_last: bool = False,
    generator: torch.Generator | None = None,
):
    if shuffle:
        inner_sampler = td.RandomSampler(range(ds_len), generator=generator)
    else:
        inner_sampler = td.SequentialSampler(range(ds_len))

    return td.BatchSampler(inner_sampler, batch_size, drop_last)


@overload
def tensor_from_maybe_bytes(array: NDArray) -> torch.Tensor: ...
@overload
def tensor_from_maybe_bytes(array: AnnotatedHaps) -> dict[str, torch.Tensor]: ...
@requires_torch
def tensor_from_maybe_bytes(
    array: NDArray | AnnotatedHaps,
) -> torch.Tensor | dict[str, torch.Tensor]:
    if isinstance(array, AnnotatedHaps):
        return {
            "haps": tensor_from_maybe_bytes(array.haps),
            "var_idxs": tensor_from_maybe_bytes(array.var_idxs),
            "ref_coords": tensor_from_maybe_bytes(array.ref_coords),
        }
    else:
        if array.dtype.type == np.bytes_:
            array = array.view(np.uint8)
        return torch.from_numpy(array)


@requires_torch
def to_nested_tensor(rag: Ragged) -> torch.Tensor:
    """Convert a Ragged array to a PyTorch `nested tensor <https://pytorch.org/docs/stable/nested.html>`_.

    Will cast byte arrays (dtype "S1") to uint8.

    Args:
        rag: Ragged array to convert.
    """
    if is_rag_dtype(rag, np.bytes_):
        rag = rag.view(np.uint8)

    values = torch.from_numpy(rag.data)
    offsets = torch.from_numpy(lengths_to_offsets(rag.lengths, np.int32))
    nt = torch.nested.nested_tensor_from_jagged(
        values, offsets, max_seqlen=rag.lengths.max()
    )
    return nt


if TORCH_AVAILABLE:

    class TorchDataset(td.Dataset):
        dataset: Dataset
        include_indices: bool
        transform: Callable | None
        pairs: Pairs | None

        def __init__(
            self,
            dataset: Dataset,
            include_indices: bool,
            transform: Callable | None,
            pairs: Pairs | None = None,
        ):
            self.dataset = dataset
            self.include_indices = include_indices
            self.transform = transform
            self.pairs = pairs

        def __len__(self) -> int:
            return len(self.dataset) if self.pairs is None else len(self.pairs[0])

        def __getitem__(
            self, idx: int | list[int]
        ) -> torch.Tensor | tuple[torch.Tensor, ...] | Any:
            batch = self.dataset[_cells(self.dataset, self.pairs, idx)]
            return _finish_batch(
                self.dataset,
                self.pairs,
                batch,
                idx,
                self.include_indices,
                self.transform,
            )

    class StratifiedSampler(td.Sampler[int]):
        """Stratified sampler for GVL datasets. This ensures that each batch has the most diversity of samples possible.

        Args:
            n_regions (int): Number of regions.
            n_samples (int): Number of samples.
            shuffle (bool, optional): Whether to shuffle the regions and samples, by default False.
                Each epoch, i.e. each iteration of the sampler, draws a new order.
            seed (int, optional): Random seed, by default None. Makes the sequence of epochs reproducible.

        Examples:
            >>> sampler = gvl.StratifiedSampler(*ds.shape)
            >>> dl = ds.to_dataloader(batch_size=7, sampler=sampler, drop_last=True)
        """

        _BLOCK = 2**12
        """Most indices to build at once."""

        def __init__(
            self,
            n_regions: int,
            n_samples: int,
            shuffle: bool = False,
            seed: int | None = None,
        ):
            self.n_regions = n_regions
            self.n_samples = n_samples
            self.shuffle = shuffle
            self._rng = np.random.default_rng(seed)

        def __len__(self) -> int:
            return self.n_regions * self.n_samples

        def __iter__(self) -> Iterator[int]:
            if self.shuffle:
                r_idx = self._rng.permutation(self.n_regions)
                s_idx = self._rng.permutation(self.n_samples)
            else:
                r_idx = np.arange(self.n_regions)
                s_idx = np.arange(self.n_samples)
            # Build small blocks of indices, so memory grows with regions + samples and
            # not their product, and each block stays in cache. Python ints iterate
            # faster than numpy scalars.
            n_rows = max(1, self._BLOCK // max(1, self.n_samples))
            return chain.from_iterable(
                (
                    r_idx[r : r + n_rows, None] * self.n_samples
                    + s_idx[c : c + self._BLOCK]
                )
                .ravel()
                .tolist()
                for r in range(0, self.n_regions, n_rows)
                for c in range(0, self.n_samples, self._BLOCK)
            )

else:
    TorchDataset = no_torch_error
    StratifiedSampler = no_torch_error
