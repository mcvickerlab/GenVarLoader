"""Picklable recipes that rebuild a :class:`Dataset` in another process.

Loader producers and DataLoader workers cannot share the parent's open store
handles, so they rebuild the dataset from its recipe: the arguments of the
call that opened it. :meth:`open` returns the dataset as that call returns it
with default settings; the caller replays the parent's current settings
(sequence kind, length, jitter, subsets, ...) on top.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from ._impl import RaggedDataset
    from ._reference import Reference


@dataclass(frozen=True)
class WrittenRecipe:
    """Rebuild a dataset written by :func:`genvarloader.write` (:meth:`Dataset.open`).

    Carries every structural :meth:`Dataset.open` argument that settings replay
    cannot restore: the store overrides, the region-name column (the indexer)
    and ``splice_info``. Everything else (``jitter``, ``rc_neg``, ``min_af``,
    ``var_filter``, ...) is a setting the caller replays.
    """

    path: Path
    """The dataset directory."""
    svar3: Path | None = None
    """The ``svar3=`` store override passed to :meth:`Dataset.open`, if any."""
    svar2: Path | None = None
    """The ``svar2=`` store override passed to :meth:`Dataset.open`, if any."""
    svar: Path | None = None
    """The ``svar=`` store override passed to :meth:`Dataset.open`, if any."""
    region_names: str | None = None
    """The ``region_names=`` column passed to :meth:`Dataset.open`, if any."""
    splice_info: str | tuple[str, str] | None = None
    """The ``splice_info=`` passed to :meth:`Dataset.open`, if any."""

    def open(self, reference: Reference | None) -> RaggedDataset:
        """Reopen the dataset, before any settings replay.

        Args:
            reference: The reference genome, if any.

        Returns:
            The dataset as :meth:`Dataset.open` returns it with default settings
            (``splice_info`` applied: it is part of the recipe).
        """
        from ._open import OpenRequest

        return OpenRequest(
            path=self.path,
            reference=reference,
            region_names=self.region_names,
            splice_info=self.splice_info,
            svar=self.svar,
            svar2=self.svar2,
            svar3=self.svar3,
        ).resolve()


@dataclass(frozen=True, eq=False)
class Svar3Recipe:
    """Rebuild a write-free dataset opened with :meth:`Dataset.from_svar3`."""

    svar3: Path
    """The ``.svar3`` store."""
    regions: pl.DataFrame
    """The input regions, as parsed (BED order, every column kept)."""
    samples: list[str]
    """The dataset's samples, in dataset order."""
    max_jitter: int
    region_names: str | None
    splice_info: str | tuple[str, str] | None

    def open(self, reference: Reference | None) -> RaggedDataset:
        """Reopen the dataset, before any settings replay.

        Args:
            reference: The reference genome, if any.

        Returns:
            The dataset as :meth:`Dataset.from_svar3` returns it with default
            settings (``splice_info`` applied: it is part of the recipe).
        """
        from ._from_svar3 import Svar3OpenRequest

        return Svar3OpenRequest(
            svar3=self.svar3,
            regions=self.regions,
            reference=reference,
            samples=list(self.samples),
            max_jitter=self.max_jitter,
            region_names=self.region_names,
            splice_info=self.splice_info,
        ).resolve()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Svar3Recipe):
            return NotImplemented
        return (
            self.svar3 == other.svar3
            and self.regions.equals(other.regions)
            and self.samples == other.samples
            and self.max_jitter == other.max_jitter
            and self.region_names == other.region_names
            and self.splice_info == other.splice_info
        )

    __hash__ = None  # type: ignore[assignment]  # holds an unhashable DataFrame
