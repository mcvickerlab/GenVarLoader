"""mode='buffered' dataloader path: synchronous chunked fetch in main process."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ._chunked import slice_chunk

if TYPE_CHECKING:
    import torch.utils.data as td

    from ._dataset._impl import Dataset
    from ._torch import EpochPlanner


def make_buffered_dataset(
    dataset: "Dataset",
    epochs: "EpochPlanner",
    finish_batch: Callable,
) -> "td.IterableDataset":
    """Create a PyTorch IterableDataset that fetches one chunk at a time.

    Args:
        dataset: The gvl Dataset to read from.
        epochs: Draws the order and chunks of each epoch.
        finish_batch: Called as ``finish_batch(batch, idx)`` on every mini-batch,
            with its indices from the sampler; its return value is yielded.
    """
    import torch.utils.data as td

    class BufferedTorchDataset(td.IterableDataset):
        def __iter__(self):
            idx, plan = epochs.draw()
            batch_idxs = slice_chunk(idx, plan.batch_size)
            for chunk_r, chunk_s, _n in plan:
                chunk = dataset[chunk_r, chunk_s]
                # A chunk is whole batches. Its batches come first in the zip, so that
                # none of the epoch's indices are lost when it ends.
                for batch, batch_idx in zip(
                    slice_chunk(chunk, plan.batch_size), batch_idxs
                ):
                    yield finish_batch(batch, batch_idx)

        def __len__(self) -> int:
            return len(epochs)

    return BufferedTorchDataset()
