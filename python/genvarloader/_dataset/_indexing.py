from __future__ import annotations

import copyreg
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from ._splice import SpliceMap

from dataclasses import dataclass, replace
from typing import TypeGuard

import numpy as np
from hirola import HashTable
from numpy import integer
from numpy.typing import NDArray
from seqpro.rag import Ragged
from typing_extensions import Self, assert_never

from .._types import Idx, StrIdx
from .._utils import idx_like_to_array, is_dtype, lengths_to_offsets


def _rebuild_hash_table(
    max: int, dtype: np.dtype, almost_full: Any, keys: NDArray
) -> HashTable:
    """Unpickle a :class:`hirola.HashTable`: re-add its keys in insertion order."""
    table = HashTable(max, dtype, almost_full=almost_full)
    table.add(keys)
    return table


def _reduce_hash_table(table: HashTable):
    # hirola tables hold ctypes pointers, so they cannot be pickled as-is. Every
    # dataset holds some (the indexer's name maps, the reference's contig
    # normalizer), and a spawned DataLoader worker receives a pickled dataset.
    # A table's indices are its keys' insertion order, so re-adding the keys
    # rebuilds an identical table.
    return (
        _rebuild_hash_table,
        (table.max, table.dtype, table.almost_full, np.array(table.keys)),
    )


# TODO: drop this registration once hirola (or genoray) HashTable pickles
# natively upstream.
copyreg.pickle(HashTable, _reduce_hash_table)


def _global_input_idxs_to_subset_positions(
    global_idxs: Idx,
    subs: NDArray[np.integer],
    n_full: int,
    label: str,
) -> Idx:
    """Map full input indices to subset axis positions; vectorized (sort + search)."""
    g = np.asarray(idx_like_to_array(global_idxs, n_full), dtype=np.intp)
    order = np.argsort(subs, kind="stable")
    s_sorted = subs[order]
    flat = g.ravel()
    j = np.searchsorted(s_sorted, flat, side="left")
    ok = (j < len(subs)) & (s_sorted[j] == flat)
    if not ok.all():
        bad = np.unique(flat[~ok])
        raise KeyError(f"{label} index {bad} is not in the current subset.")
    pos = order[j].reshape(g.shape)
    return cast(Idx, pos)


def _stridx_uses_names(str_idx: StrIdx, map: HashTable | None) -> bool:
    if map is None or isinstance(str_idx, slice):
        return False
    if isinstance(str_idx, str):
        return True
    if isinstance(str_idx, np.ndarray) and is_str_arr(str_idx):
        return True
    return bool(is_str_arr(np.asarray(str_idx)))


@dataclass(slots=True)
class DatasetIndexer:
    full_region_idxs: NDArray[np.integer]
    """Full map from input region indices to on-disk region indices."""
    full_sample_idxs: NDArray[np.integer]
    """Full map from input sample indices to on-disk sample indices."""
    s2i_map: HashTable
    """Map from input sample names to on-disk sample indices."""
    r2i_map: HashTable | None = None
    """Map from input region names to on-disk region indices."""
    region_subset_idxs: NDArray[np.integer] | None = None
    """Which input regions are included in the subset."""
    sample_subset_idxs: NDArray[np.integer] | None = None
    """Which input samples are included in the subset."""

    @classmethod
    def from_region_and_sample_idxs(
        cls,
        r_idxs: NDArray[np.integer],
        s_idxs: NDArray[np.integer],
        samples: list[str],
        regions: list[str] | None = None,
    ):
        if regions is not None:
            _regions = np.array(regions)
            r2i_map = HashTable(
                max=len(_regions) * 2,  # type: ignore[bad-argument-type]  # hirola HashTable.max typed as numpy.Number but accepts int (2x size for perf > mem)
                dtype=_regions.dtype,
            )
            r2i_map.add(_regions)
        else:
            r2i_map = None

        _samples = np.array(samples)
        s2i_map = HashTable(
            max=len(_samples) * 2,  # type: ignore[bad-argument-type]  # hirola HashTable.max typed as numpy.Number but accepts int (2x size for perf > mem)
            dtype=_samples.dtype,
        )
        s2i_map.add(_samples)

        return cls(
            full_region_idxs=r_idxs,
            full_sample_idxs=s_idxs,
            r2i_map=r2i_map,
            s2i_map=s2i_map,
        )

    @property
    def full_samples(self) -> NDArray[np.str_]:
        return self.s2i_map.keys

    @property
    def is_subset(self) -> bool:
        return (
            self.region_subset_idxs is not None or self.sample_subset_idxs is not None
        )

    @property
    def n_regions(self) -> int:
        if self.region_subset_idxs is None:
            return len(self.full_region_idxs)
        return len(self.region_subset_idxs)

    @property
    def n_samples(self) -> int:
        if self.sample_subset_idxs is None:
            return len(self.full_sample_idxs)
        return len(self.sample_subset_idxs)

    @property
    def samples(self) -> list[str]:
        if self.sample_subset_idxs is None:
            return self.full_samples.tolist()
        return self.full_samples[self.sample_subset_idxs].tolist()

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_regions, self.n_samples

    @property
    def full_shape(self) -> tuple[int, int]:
        return len(self.full_region_idxs), len(self.full_sample_idxs)

    def __len__(self):
        return np.prod(self.shape)

    def subset_to(
        self,
        regions: StrIdx | None = None,
        samples: StrIdx | None = None,
    ) -> DatasetIndexer:
        """Subset the dataset to specific regions and/or samples."""
        if regions is None and samples is None:
            return self

        to_update = {}

        if samples is not None:
            if _stridx_uses_names(samples, self.s2i_map):
                g = idx_like_to_array(
                    s2i(samples, self.s2i_map), len(self.full_sample_idxs)
                )
                g = np.atleast_1d(g)
                if self.sample_subset_idxs is not None:
                    _ok = np.isin(g, self.sample_subset_idxs)
                    if not _ok.all():
                        bad = np.unique(g.ravel()[~_ok.ravel()])
                        raise KeyError(
                            f"Sample index {bad} is not in the current subset."
                        )
                _sd = (
                    self.sample_subset_idxs.dtype
                    if self.sample_subset_idxs is not None
                    else self.full_sample_idxs.dtype
                )
                sample_idxs = g.astype(_sd, copy=False)
            else:
                s = self.sample2idx(samples)
                sample_idxs = idx_like_to_array(s, self.n_samples)
                if self.sample_subset_idxs is not None:
                    sample_idxs = self.sample_subset_idxs[sample_idxs]
            to_update["sample_subset_idxs"] = sample_idxs

        if regions is not None:
            if _stridx_uses_names(regions, self.r2i_map):
                g = idx_like_to_array(
                    s2i(regions, self.r2i_map), len(self.full_region_idxs)
                )
                g = np.atleast_1d(g)
                if self.region_subset_idxs is not None:
                    _ok = np.isin(g, self.region_subset_idxs)
                    if not _ok.all():
                        bad = np.unique(g.ravel()[~_ok.ravel()])
                        raise KeyError(
                            f"Region index {bad} is not in the current subset."
                        )
                _rd = (
                    self.region_subset_idxs.dtype
                    if self.region_subset_idxs is not None
                    else self.full_region_idxs.dtype
                )
                region_idxs = g.astype(_rd, copy=False)
            else:
                r = self.region2idx(regions)
                region_idxs = idx_like_to_array(r, self.n_regions)
                if self.region_subset_idxs is not None:
                    region_idxs = self.region_subset_idxs[region_idxs]
            to_update["region_subset_idxs"] = region_idxs

        return replace(self, **to_update)

    def to_full_dataset(self) -> Self:
        """Return a full sized dataset, undoing any subsettting."""
        return replace(self, region_subset_idxs=None, sample_subset_idxs=None)

    def parse_idx(
        self, idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx]
    ) -> tuple[NDArray[np.integer], bool, tuple[int, ...] | None]:
        out_reshape = None
        squeeze = False

        if not isinstance(idx, tuple):
            regions = idx
            samples = slice(None)
        elif len(idx) == 1:
            regions = idx[0]
            samples = slice(None)
        else:
            regions, samples = idx

        r_idx = self.region2idx(regions)
        if self.region_subset_idxs is not None and _stridx_uses_names(
            regions, self.r2i_map
        ):
            r_idx = self._global_region_idxs_to_subset_positions(r_idx)
        s_idx = self.sample2idx(samples)
        if self.sample_subset_idxs is not None and _stridx_uses_names(
            samples, self.s2i_map
        ):
            s_idx = self._global_sample_idxs_to_subset_positions(s_idx)
        idx = (r_idx, s_idx)
        idx_t = idx_type(idx)
        if idx_t == "basic":
            if all(isinstance(i, (int, np.integer)) for i in idx):
                squeeze = True
            r_idx = np.atleast_1d(self._r_idx[r_idx])
            s_idx = np.atleast_1d(self._s_idx[s_idx])
            idx = np.ravel_multi_index(np.ix_(r_idx, s_idx), self.full_shape).squeeze()
            if isinstance(regions, slice) and isinstance(samples, slice):
                out_reshape = (len(r_idx), len(s_idx))
        elif idx_t == "adv":
            r_idx = self._r_idx[r_idx]
            s_idx = self._s_idx[s_idx]
            idx = np.ravel_multi_index((r_idx, s_idx), self.full_shape)
        elif idx_t == "combo":
            r_idx = self._r_idx[r_idx]
            s_idx = self._s_idx[s_idx]
            idx = np.ravel_multi_index(
                np.ix_(r_idx.ravel(), s_idx.ravel()), self.full_shape
            )
            if r_idx.ndim > 1 or s_idx.ndim > 1:
                out_reshape = (*r_idx.shape, *s_idx.shape)
            elif idx.ndim > 1:
                out_reshape = idx.shape
        else:
            assert_never(idx_t)

        if idx_t != "combo" and idx.ndim > 1:
            out_reshape = idx.shape
        idx = idx.ravel()

        return idx, squeeze, out_reshape

    @property
    def _r_idx(self) -> NDArray[integer]:
        if self.region_subset_idxs is None:
            return self.full_region_idxs
        return self.full_region_idxs[self.region_subset_idxs]

    @property
    def _s_idx(self) -> NDArray[integer]:
        if self.sample_subset_idxs is None:
            return self.full_sample_idxs
        return self.full_sample_idxs[self.sample_subset_idxs]

    def sample2idx(self, samples: StrIdx) -> Idx:
        """Convert sample names to sample indices."""
        return s2i(samples, self.s2i_map)

    def region2idx(self, regions: StrIdx) -> Idx:
        """Convert region names to region indices."""
        return s2i(regions, self.r2i_map)

    def _global_region_idxs_to_subset_positions(self, global_idxs: Idx) -> Idx:
        """Map full input region indices (from names) to indices into ``_r_idx``."""
        if self.region_subset_idxs is None:
            g = np.asarray(
                idx_like_to_array(global_idxs, len(self.full_region_idxs)),
                dtype=np.intp,
            )
            return cast(Idx, g)
        return _global_input_idxs_to_subset_positions(
            global_idxs,
            self.region_subset_idxs,
            len(self.full_region_idxs),
            "Region",
        )

    def _global_sample_idxs_to_subset_positions(self, global_idxs: Idx) -> Idx:
        """Map full input sample indices (from names) to indices into ``_s_idx``."""
        if self.sample_subset_idxs is None:
            g = np.asarray(
                idx_like_to_array(global_idxs, len(self.full_sample_idxs)),
                dtype=np.intp,
            )
            return cast(Idx, g)
        return _global_input_idxs_to_subset_positions(
            global_idxs,
            self.sample_subset_idxs,
            len(self.full_sample_idxs),
            "Sample",
        )


@dataclass(slots=True)
class SpliceIndexer:
    """Splice-aware indexer = sample-agnostic SpliceMap + sample-aware DatasetIndexer."""

    map: SpliceMap
    dsi: DatasetIndexer

    @classmethod
    def _init(
        cls,
        names: Collection[str] | NDArray[np.str_],
        splice_map: Ragged,
        dsi: DatasetIndexer,
    ) -> SpliceIndexer:
        # Kept for backward-compat callers; prefer SpliceMap.from_bed.
        from ._splice import SpliceMap

        _names = np.asarray(names, dtype=np.str_)
        if (
            splice_map.to_packed().data.max() >= dsi.n_regions
            or splice_map.to_packed().data.min() < -dsi.n_regions
        ):
            raise ValueError(
                "Found indices in the splice map that are out of bounds for the dataset."
            )
        rows = HashTable(max=len(_names) * 2, dtype=_names.dtype)  # type: ignore[bad-argument-type]  # hirola HashTable.max typed as numpy.Number but accepts int
        rows.add(_names)
        sm = SpliceMap(
            names=rows,
            splice_map=splice_map,
            full_splice_map=splice_map,
            row_idxs=np.arange(len(splice_map), dtype=np.intp),
            row_subset_idxs=None,
        )
        return cls(map=sm, dsi=dsi)

    @property
    def n_rows(self) -> int:
        return self.map.n_rows

    @property
    def n_samples(self) -> int:
        return self.dsi.n_samples

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_rows, self.n_samples

    @property
    def full_shape(self) -> tuple[int, int]:
        return len(self.map.full_splice_map), len(self.dsi.full_samples)

    def __len__(self):
        return self.n_rows * self.n_samples

    def subset_to(
        self,
        rows: StrIdx | None = None,
        samples: StrIdx | None = None,
    ) -> tuple[Self, DatasetIndexer]:
        if rows is None and samples is None:
            return self, self.dsi

        new_map = self.map.subset_to(rows) if rows is not None else self.map
        sub_dsi = self.dsi.subset_to(samples=samples)
        region_idxs = new_map.splice_map.to_packed().data
        eff_dsi = self.dsi.subset_to(regions=region_idxs, samples=samples)

        return replace(self, map=new_map, dsi=sub_dsi), eff_dsi

    def to_full_dataset(self) -> Self:
        return replace(self, map=self.map.to_full(), dsi=self.dsi.to_full_dataset())

    def parse_idx(self, idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx]):
        """See historical docstring — semantics unchanged."""
        out_reshape = None
        squeeze = False

        if not isinstance(idx, tuple):
            rows = idx
            samples = slice(None)
        elif len(idx) == 1:
            rows = idx[0]
            samples = slice(None)
        else:
            rows, samples = idx

        r_idx = self.map.row2idx(rows)
        s_idx = self.sample2idx(samples)
        idx = (r_idx, s_idx)
        idx_t = idx_type(idx)
        if idx_t == "basic":
            if all(isinstance(i, (int, np.integer)) for i in idx):
                squeeze = True
            r_idx = np.atleast_1d(self.map._r_idx[r_idx])
            s_idx = np.atleast_1d(self.dsi._s_idx[s_idx])
            n_rows_sel = len(r_idx)
            n_samples_sel = len(s_idx)
            idx = np.ravel_multi_index(np.ix_(r_idx, s_idx), self.full_shape)
            if isinstance(rows, slice) and isinstance(samples, slice):
                out_reshape = (len(r_idx), len(s_idx))
        elif idx_t == "adv":
            r_idx = self.map._r_idx[r_idx]
            s_idx = self.dsi._s_idx[s_idx]
            # adv pairs (r, s) elementwise → one "sample" axis of length B.
            n_rows_sel = int(np.asarray(r_idx).size)
            n_samples_sel = 1
            idx = np.ravel_multi_index((r_idx, s_idx), self.full_shape)
        elif idx_t == "combo":
            r_idx = self.map._r_idx[r_idx]
            s_idx = self.dsi._s_idx[s_idx]
            n_rows_sel = int(np.asarray(r_idx).ravel().size)
            n_samples_sel = int(np.asarray(s_idx).ravel().size)
            idx = np.ravel_multi_index(
                np.ix_(r_idx.ravel(), s_idx.ravel()), self.full_shape
            )
            if r_idx.ndim > 1 or s_idx.ndim > 1:
                out_reshape = (*r_idx.shape, *s_idx.shape)
            elif idx.ndim > 1:
                out_reshape = idx.shape
        else:
            assert_never(idx_t)

        if idx_t == "adv" and idx.ndim > 1:
            out_reshape = idx.shape
        idx = idx.ravel()

        (r_idx, s_idx) = np.unravel_index(idx, self.full_shape)
        r_idx = self.map.full_splice_map[r_idx]
        lengths = r_idx.lengths.astype(np.int64)
        offsets = lengths_to_offsets(lengths)
        r_idx = r_idx.to_packed().data
        s_idx = s_idx.repeat(lengths)

        # At this point r_idx contains per-exon region positions (indices into
        # full_region_idxs) and s_idx contains already-mapped on-disk sample
        # indices (full_sample_idxs[sample_subset_idxs[...]]).  Calling
        # self.dsi.parse_idx here would apply _s_idx a second time, corrupting
        # the sample mapping when sample_subset_idxs is non-identity.  Instead,
        # compute the flat storage index directly:
        r_flat = self.dsi.full_region_idxs[r_idx]
        ds_idx = np.ravel_multi_index((r_flat, s_idx), self.dsi.full_shape).ravel()

        return ds_idx, squeeze, out_reshape, offsets, n_rows_sel, n_samples_sel

    @property
    def splice_map(self) -> Ragged:
        # Back-compat shim for direct readers; prefer .map.splice_map.
        return self.map.splice_map

    @property
    def full_splice_map(self) -> Ragged:
        return self.map.full_splice_map

    @property
    def row_subset_idxs(self):
        return self.map.row_subset_idxs

    def sample2idx(self, samples: StrIdx) -> Idx:
        """Convert sample names to sample indices."""
        return self.dsi.sample2idx(samples)


def s2i(str_idx: StrIdx, map: HashTable | None) -> Idx:
    """Convert a string index to an integer index using a hirola.HashTable."""
    if not isinstance(str_idx, (np.ndarray, slice)):
        str_idx = np.asarray(str_idx)

    if is_str_arr(str_idx):
        if map is None:
            raise ValueError(
                "Queries are names/strings, but no string-to-integer mapping is available."
            )

        idx = map.get(str_idx)
        if (np.atleast_1d(idx) == -1).any():
            raise KeyError(
                f"Some keys not found in mapping: {np.unique(str_idx[idx == -1])}"
            )
    else:
        idx = str_idx

    if isinstance(idx, np.ndarray) and idx.ndim == 0:
        idx = idx.item()

    idx = cast(Idx, idx)

    return idx


def idx_type(
    idx: Idx | tuple[Idx] | tuple[Idx, Idx],
) -> Literal["basic", "adv", "combo"]:
    """Check if the index is a fancy index."""
    if not isinstance(idx, tuple):
        idx = (idx,)
    n_adv = sum(map(lambda idx: isinstance(idx, (Collection, np.ndarray)), idx))
    if n_adv == 0:
        return "basic"
    elif n_adv == 1:
        return "combo"
    elif n_adv == 2:
        return "adv"
    else:
        raise ValueError(f"Invalid index type: {idx}")


def is_str_arr(obj: Any) -> TypeGuard[NDArray[np.str_] | NDArray[np.object_]]:
    """Check if the object is a string array."""
    return is_dtype(obj, np.str_) or is_dtype(obj, np.object_)
