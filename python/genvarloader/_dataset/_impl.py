from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, NoReturn, TypeVar, overload

import numpy as np
import polars as pl
from loguru import logger
from numpy.typing import ArrayLike, NDArray
from seqpro.rag import Ragged
from typing_extensions import Self, assert_never

from .._threads import Parallel, _check_parallel, parallel_policy
from .._ragged import (
    RaggedAnnotatedHaps,
    RaggedIntervals,
    RaggedSeqs,
    RaggedTracks,
)
from .._torch import TORCH_AVAILABLE, Pairs, TorchDataset, get_dataloader
from .._types import AnnotatedHaps, Idx, StrIdx
from .._utils import warn_deprecated
from ._track_codec import row_lengths
from ._flat_variants import DummyVariant, FlatVariantWindows
from ._indexing import DatasetIndexer, SpliceIndexer, is_str_arr
from ._insertion_fill import InsertionFill
from ._landmarks import Landmarks, landmark_matrix
from ._rag_variants import RaggedVariants
from ._reconstruct import (
    Haps,
    HapsTracks,
    Ref,
    SeqsTracks,
    Tracks,
    TrackType,
    _build_reconstructor,
)
from ._flat_variants import VarWindowOpt
from ._options import HapOpt, VariantsOpt
from ._reference import Reference
from ._splice import SpliceMap

if TYPE_CHECKING:
    import genoray
    import seqpro as sp

    from .._gpu._loader import DeviceDataLoader
    from .._splicing._protocols import (
        SpliceDecoder,
        SplicePredictionSource,
        SplicePredictor,
    )
    from .._splicing._runtime import _AltSpliceState
    from ._recipe import Svar3Recipe, WrittenRecipe

if TORCH_AVAILABLE:
    import torch
    import torch.utils.data as td


_py_open = open

AF_DEPRECATED_MSG = (
    "min_af/max_af are deprecated and will be removed with SVAR1/SVAR2 support"
)


def _check_hap_flanks(seqs: object, kind: str | None) -> None:
    """Reject haplotype flanks under ``unphased_union`` (rows mix haplotypes, so there is no single haplotype context)."""
    if not isinstance(seqs, Haps) or not seqs.unphased_union:
        return
    if kind == "variant-windows":
        hap = (
            seqs.window_opt is not None and seqs.window_opt.flank_source == "haplotype"
        )
    elif kind == "variants":
        hap = bool(seqs.flank_length) and seqs.flank_source == "haplotype"
    else:
        hap = False
    if hap:
        raise ValueError(
            "flank_source='haplotype' is incompatible with unphased_union: the union"
            " row mixes haplotypes, so there is no single haplotype context. Use"
            " flank_source='reference' or with_settings(unphased_union=False)."
        )


def _hap_opt(seqs: object) -> HapOpt:
    """The active haplotype build option: ``Svar3Haps.hap_opt``, else the default ``HapOpt()``."""
    from ._svar3_haps import Svar3Haps

    return seqs.hap_opt if isinstance(seqs, Svar3Haps) else HapOpt()


def _backend_name(seqs: object) -> str:
    """A user-facing name for the dataset's genotype backend (for error messages)."""
    from ._svar2_haps import Svar2Haps

    if isinstance(seqs, Svar2Haps):
        return "SVAR2 (.svar2)"
    if isinstance(seqs, Haps):
        return "SVAR1 (.svar) genotypes"
    return "no genotypes"


@dataclass(slots=True, frozen=True)
class Dataset:
    """A dataset of genotypes, reference sequences, and intervals.

    .. note::

        This class is not meant to be instantiated directly. Use the :py:meth:`Dataset.open() <genvarloader.Dataset.open()>`
        method to open a dataset after writing the data with :py:func:`genvarloader.write()` or the GenVarLoader CLI.

    GVL Datasets act like a collection of lazy ragged arrays that can be lazily subset or eagerly indexed as a 2D NumPy array. They
    have an effective shape of :code:`(n_regions, n_samples, [tracks], [ploidy], output_length)`, but only the region and sample
    dimensions can be indexed directly since the return value is generally a tuple of arrays.

    **Eager indexing**

    .. code-block:: python

        dataset[0, 9]  # first region, 10th sample
        dataset[:10]  # first 10 regions and all samples
        dataset[:10, :5]  # first 10 regions and 5 samples
        dataset[[2, 2], [0, 1]]  # 3rd region, 1st and 2nd samples

    **Lazy indexing**

    See :meth:`Dataset.subset_to() <Dataset.subset_to()>`. This is useful, for example, to create
    splits for training, validation, and testing, or filter out regions or samples after writing a full dataset.
    This is also necessary if you intend to create a Pytorch :class:`DataLoader <torch.utils.data.DataLoader>`
    from the Dataset using :meth:`Dataset.to_dataloader() <Dataset.to_dataloader()>`.

    **Return values**

    The return value depends on the :code:`Dataset` state, namely :attr:`sequence_type <Dataset.sequence_type>`,
    :attr:`active_tracks <Dataset.active_tracks>`, and :attr:`output_length <Dataset.output_length>`.
    These can all be modified after opening a :code:`Dataset` using the following methods:
    - :meth:`Dataset.with_seqs() <Dataset.with_seqs()>`
    - :meth:`Dataset.with_tracks() <Dataset.with_tracks()>`
    - :meth:`Dataset.with_len() <Dataset.with_len()>`
    """

    @staticmethod
    @overload
    def open(
        path: str | Path,
        reference: None = ...,
        jitter: int = 0,
        rng: int | np.random.Generator | None = False,
        deterministic: bool = True,
        rc_neg: bool = True,
        min_af: float | None = None,
        max_af: float | None = None,
        var_fields: list[str] | None = None,
        region_names: str | None = None,
        splice_info: str | tuple[str, str] | None = None,
        var_filter: Literal["exonic"] | None = None,
        *,
        svar: str | Path | None = None,
        svar2: str | Path | None = None,
        svar3: str | Path | None = None,
    ) -> RaggedDataset[MaybeRSEQ, MaybeRTRK]: ...
    @staticmethod
    @overload
    def open(
        path: str | Path,
        reference: str | Path | Reference,
        jitter: int = 0,
        rng: int | np.random.Generator | None = False,
        deterministic: bool = True,
        rc_neg: bool = True,
        min_af: float | None = None,
        max_af: float | None = None,
        var_fields: list[str] | None = None,
        region_names: str | None = None,
        splice_info: str | tuple[str, str] | None = None,
        var_filter: Literal["exonic"] | None = None,
        *,
        svar: str | Path | None = None,
        svar2: str | Path | None = None,
        svar3: str | Path | None = None,
    ) -> RaggedDataset[RaggedSeqs, MaybeRTRK]: ...
    @staticmethod
    def open(
        path: str | Path,
        reference: str | Path | Reference | None = None,
        jitter: int = 0,
        rng: int | np.random.Generator | None = False,
        deterministic: bool = True,
        rc_neg: bool = True,
        min_af: float | None = None,
        max_af: float | None = None,
        var_fields: list[str] | None = None,
        region_names: str | None = None,
        splice_info: str | tuple[str, str] | None = None,
        var_filter: Literal["exonic"] | None = None,
        *,
        svar: str | Path | None = None,
        svar2: str | Path | None = None,
        svar3: str | Path | None = None,
    ) -> RaggedDataset[MaybeRSEQ, MaybeRTRK]:
        """Open a dataset from a path.

        If no reference genome is provided, the dataset cannot yield sequences.
        Will initialize the dataset such that it will return tracks and haplotypes (reference sequences if no genotypes) if possible.
        If tracks are available, they will be set to be returned in alphabetical order.

        Args:
            path: Path to a dataset.
            reference: Path to a reference genome.
            jitter: Amount of jitter to use, cannot be more than the maximum jitter of the dataset.
            rng: Random seed or np.random.Generator for any stochastic operations.
            deterministic: Whether to use randomized or deterministic algorithms. If set to True, this will disable random
                shifting of longer-than-requested haplotypes.
            rc_neg: Whether to reverse-complement sequences and reverse tracks on negative strands.
            min_af: Deprecated (removed with SVAR1/SVAR2 support). The minimum allele
                frequency to include in the dataset. If dataset is not backed by SVAR
                genotypes, this will raise an error. Not supported for SVAR3
                (``.svar3``) datasets (raises ``ValueError``): filter the VCF/BCF
                before conversion instead.
            max_af: Deprecated (removed with SVAR1/SVAR2 support). The maximum allele
                frequency to include in the dataset. Same caveats as ``min_af``.
            var_fields: The variant fields to include in the dataset. Defaults to the
                minimum useful set ``["alt", "ilen", "start"]``. Pass additional
                field names (e.g. ``"ref"``, ``"dosage"``, or any info column
                present in the source variants table) to load them eagerly at open
                time. Must be a subset of :attr:`available_var_fields`.
            region_names: The name of the column in the region-of-interest table (BED) to
                use as the region names.
            splice_info: A string or tuple of strings representing the splice information to use.
                If a string, it will be used as the transcript ID and the exons are expected to be in order.
                If a tuple of strings, the first string will be used as the transcript ID and the second string will be used as the exon number.
                If a dictionary, the keys will be used as the transcript ID and the values should be the row number for each exon, in order.
                If False, splicing will be disabled.
            var_filter: Whether to filter variants. If set to :code:`"exonic"`, only exonic variants will be applied.
            svar: Override the recorded SVAR location. Use when the original SVAR has
                moved and the dataset cannot find it via the stored relative/absolute
                path or by sibling discovery.
            svar2: Override the recorded ``.svar2`` location. Use when the original
                ``.svar2`` store has moved and the dataset cannot find it via the
                stored relative/absolute path or by sibling discovery.
            svar3: Override the recorded ``.svar3`` location. Use when the original
                ``.svar3`` store has moved or was re-converted and the dataset cannot
                find it via the stored relative/absolute path or by sibling
                discovery. The store must hold the same content (samples, ploidy,
                contigs, site counts) as when the dataset was written.

        Raises:
            ValueError: ``min_af``/``max_af`` is given for an SVAR3-backed dataset.

        Warns:
            DeprecationWarning: If ``min_af`` or ``max_af`` is given.
        """
        from ._open import OpenRequest

        if min_af is not None or max_af is not None:
            warn_deprecated(AF_DEPRECATED_MSG)

        return OpenRequest(
            path=Path(path),
            reference=reference,
            jitter=jitter,
            rng=rng,
            deterministic=deterministic,
            rc_neg=rc_neg,
            min_af=min_af,
            max_af=max_af,
            var_fields=var_fields,
            region_names=region_names,
            splice_info=splice_info,
            var_filter=var_filter,
            svar=svar,
            svar2=svar2,
            svar3=svar3,
        ).resolve()

    @staticmethod
    def from_svar3(
        svar3: "str | Path | genoray.SparseVar3",
        regions: str | Path | pl.DataFrame,
        reference: str | Path | Reference,
        samples: list[str] | None = None,
        *,
        max_jitter: int = 0,
        region_names: str | None = None,
        splice_info: str | tuple[str, str] | None = None,
        jitter: int = 0,
        rng: int | np.random.Generator | None = False,
        deterministic: bool = True,
        rc_neg: bool = True,
        var_fields: list[str] | None = None,
    ) -> RaggedDataset[RaggedSeqs, None]:
        """Open an SVAR3 (``.svar3``) store directly over BED regions, without :func:`gvl.write <genvarloader.write>`.

        Nothing is written: the store is queried at read time, so opening is
        cheap even for very large cohorts. Reads are byte-identical to a dataset
        written from the same store with :func:`gvl.write <genvarloader.write>`
        and opened with :meth:`Dataset.open`. The returned dataset has no
        tracks; its :attr:`path` is the store path.

        Args:
            svar3: Path to a ``.svar3`` store, or a :class:`genoray.SparseVar3`.
            regions: BED-like file or DataFrame of regions, parsed as
                :func:`gvl.write <genvarloader.write>` parses ``bed``. Extra
                columns are kept (for ``region_names`` and ``splice_info``).
                Contig names are matched to the store's with or without a
                ``chr`` prefix; regions on a contig the store lacks yield the
                reference sequence.
            reference: Path to a reference genome or a :class:`Reference`.
                Required: haplotypes are built from it, and variants read each
                deletion's anchor base and the REF allele from it.
            samples: Samples to include, in this order. Defaults to every store
                sample, in store order.
            max_jitter: Maximum jitter, as :func:`gvl.write <genvarloader.write>`'s
                ``max_jitter``.
            region_names: The ``regions`` column to use as region names.
            splice_info: As :meth:`Dataset.open`'s ``splice_info``.
            jitter: Amount of jitter, at most ``max_jitter``.
            rng: Random seed or generator for stochastic operations.
            deterministic: As :meth:`Dataset.open`'s ``deterministic``.
            rc_neg: Whether to reverse-complement sequences on negative strands.
            var_fields: As :meth:`Dataset.open`'s ``var_fields``: the variant
                fields ``with_seqs("variants")`` emits. Besides ``alt``, ``ilen``,
                ``start`` and ``ref``, any INFO/FORMAT field the store was
                converted with (``info_fields=`` / ``format_fields=``); see
                :attr:`available_var_fields`.

        Returns:
            The dataset.

        Raises:
            ValueError: ``samples`` has a name the store lacks or a duplicate,
                or the store has duplicate sample names; ``max_jitter`` is
                negative; ``jitter`` is negative or above ``max_jitter``; or
                ``var_fields`` names a field the store does not have.
        """
        from ._from_svar3 import Svar3OpenRequest

        return Svar3OpenRequest(
            svar3=svar3,
            regions=regions,
            reference=reference,
            samples=samples,
            max_jitter=max_jitter,
            region_names=region_names,
            splice_info=splice_info,
            jitter=jitter,
            rng=rng,
            deterministic=deterministic,
            rc_neg=rc_neg,
            var_fields=var_fields,
        ).resolve()

    def with_settings(
        self,
        jitter: int | None = None,
        rng: int | np.random.Generator | None = None,
        deterministic: bool | None = None,
        rc_neg: bool | None = None,
        min_af: float | Literal[False] | None = None,
        max_af: float | Literal[False] | None = None,
        var_fields: list[str] | None = None,
        splice_info: str | tuple[str, str] | Literal[False] | None = None,
        var_filter: Literal[False, "exonic"] | None = None,
        flank_length: int | None = None,
        token_alphabet: "str | bytes | sp.NucleotideAlphabet | None" = None,
        unknown_token: int | None = None,
        flank_source: Literal["reference", "haplotype"] | None = None,
        dummy_variant: "DummyVariant | Literal[False] | None" = None,
        unphased_union: bool | None = None,
        realign_tracks: bool | None = None,
        parallel: "Parallel | None" = None,
    ) -> Self:
        """Modify settings of the dataset, returning a new dataset without modifying the old one.

        Args:
            jitter: How much jitter to use. Must be non-negative and <= the :attr:`max_jitter <genvarloader.Dataset.max_jitter>` of the dataset.
            rng: Random seed or np.random.Generator for non-deterministic operations e.g. jittering and shifting longer-than-requested haplotypes.
            deterministic: Whether to use randomized or deterministic algorithms. If set to True, this will disable random
                shifting of longer-than-requested haplotypes and, for unphased variants, will enable deterministic variant assignment
                and always apply the highest CCF group. Note that for unphased variants, this will mean not all possible haplotypes
                can be returned.
            rc_neg: Whether to reverse-complement sequences and reverse tracks on negative strands.
            min_af: Deprecated (removed with SVAR1/SVAR2 support). The minimum allele
                frequency to include in the dataset. If set to :code:`False`, disables
                this filter. If dataset is not backed by SVAR genotypes, this will raise
                an error. Not supported for SVAR3 (``.svar3``) datasets (raises
                ``ValueError``): filter the VCF/BCF before conversion instead.
            max_af: Deprecated (removed with SVAR1/SVAR2 support). The maximum allele
                frequency to include in the dataset. Same caveats as ``min_af``.
            var_fields: The variant fields to include in the dataset.
            splice_info: A string or tuple of strings representing the splice information to use.
                If a string, it will be used as the transcript ID and the exons are expected to be in order.
                If a tuple of strings, the first string will be used as the transcript ID and the second string will be used as the exon number.
                If a dictionary, the keys will be used as the transcript ID and the values should be the row number for each exon, in order.
                If False, splicing will be disabled.
            var_filter: Whether to filter variants. If set to :code:`"exonic"`, only exonic variants will be applied.
            flank_length: Deprecated: use ``with_seqs(VariantsOpt(flank_length=...))``
                (:class:`VariantsOpt <genvarloader.VariantsOpt>`). Number of flank bases around each
                variant for the ride-along ``flank_tokens`` of the flat variants output.
            token_alphabet: Deprecated: use :class:`VariantsOpt <genvarloader.VariantsOpt>`. Characters
                that define the token alphabet; must be supplied together with *unknown_token*.
            unknown_token: Deprecated: use :class:`VariantsOpt <genvarloader.VariantsOpt>`. Token for any
                byte not in *token_alphabet*; must be supplied together with *token_alphabet*.
            flank_source: Deprecated: use :class:`VariantsOpt(flank_source=...) <genvarloader.VariantsOpt>`.
                Where the ride-along ``flank_tokens`` bases come from (``"reference"`` or ``"haplotype"``).
            dummy_variant: A :class:`DummyVariant` to insert into empty (region, sample, ploid) variant
                groups so every group has at least one variant. Valid for the ``"variants"``
                and ``"variant-windows"`` outputs (see
                :meth:`with_seqs <genvarloader.Dataset.with_seqs>`); indexing any other output
                kind with a dummy set raises. For token outputs (the ride-along ``flank_tokens``
                and the variant-window token buffers) the dummy entry is filled entirely with
                ``unknown_token``. Pass :code:`False` to disable.
            unphased_union: When :code:`True`, fold the stored ``ploidy`` haplotypes onto a single haploid
                sequence: the union of called ALTs per ``(region, sample)``. ``ds.ploidy`` and
                ``n_variants(...)`` then report ploidy ``1``, and ``"variants"`` /
                ``"variant-windows"`` output decode at ploidy ``1``. Phase is discarded (suited
                to unphased somatic calls); ALT occurrences are concatenated across haplotypes
                with no sort or dedup (a hom call appears once per haplotype). Requires a dataset
                with genotypes and is incompatible with ``"haplotypes"`` / ``"annotated"``
                output (raises). See issue #222.
            realign_tracks: Whether to re-align track values to haplotype coordinates when both
                haplotypes and float tracks are active. Default ``True``. Set ``False``
                for reference-coordinate (as-is) tracks; required ``False`` for
                ``variant-windows`` + tracks and for ``kind="intervals"`` with any
                variant-aware seq mode.
            parallel: Parallelism policy for this dataset's reads. :code:`True` forces the
                Rust kernels multithreaded, :code:`False` forces them serial, and
                :code:`"auto"` (default) decides per batch from the output size. An
                explicit :code:`True`/:code:`False` overrides the deprecated ``GVL_FORCE_PARALLEL``
                environment variable (use ``parallel=True`` instead); :code:`"auto"`
                still defers to it for now. Note this governs
                *whether* to parallelize, not how many threads to use -- the worker
                count is fixed at import from ``GVL_NUM_THREADS``, because rayon reads
                it when its global pool initializes. In a forked process, such as a
                worker of :meth:`to_dataloader` with ``num_workers > 0``, GVL's own Rust
                kernels, SVAR3 reads, and the padding and reverse-complement of sequence
                outputs run serially whatever this setting, because rayon's thread pool
                does not survive a fork. Some third-party kernels can still go parallel
                there (see the FAQ); ``num_workers=0`` is always safe.

        Raises:
            ValueError: If ``min_af``/``max_af`` is given for an SVAR3-backed dataset;
                ``parallel`` is not :code:`True`, :code:`False`, or :code:`"auto"`;
                ``flank_source="haplotype"`` is set while a deferred/device
                :class:`VariantsOpt <genvarloader.VariantsOpt>` is active; or a translating
                :class:`HapOpt <genvarloader.HapOpt>` is active and the new settings drop the
                splice map.

        Warns:
            DeprecationWarning: If ``flank_length``, ``token_alphabet``, ``unknown_token`` or
                ``flank_source`` is given; pass a :class:`VariantsOpt <genvarloader.VariantsOpt>`
                to :meth:`with_seqs` instead. Also if ``min_af`` or ``max_af`` is given.
        """
        if min_af is not None or max_af is not None:
            warn_deprecated(AF_DEPRECATED_MSG)
        deprecated = [
            name
            for name, val in (
                ("flank_length", flank_length),
                ("token_alphabet", token_alphabet),
                ("unknown_token", unknown_token),
                ("flank_source", flank_source),
            )
            if val is not None
        ]
        if deprecated:
            warn_deprecated(
                f"with_settings({', '.join(deprecated)}=...) is deprecated; use"
                " with_seqs(gvl.VariantsOpt(flank_length=..., token_alphabet=...,"
                " unknown_token=..., flank_source=...)) instead."
            )
        to_evolve = {}

        if parallel is not None:
            to_evolve["parallel"] = _check_parallel(parallel)

        if jitter is not None:
            if jitter != self.jitter:
                if isinstance(self.output_length, int):
                    min_r_len: int = (
                        self._full_regions[:, 2] - self._full_regions[:, 1]
                    ).min()
                    max_output_length = min_r_len + 2 * self.max_jitter
                    eff_length = self.output_length + 2 * jitter

                    if eff_length > max_output_length:
                        raise ValueError(
                            f"Jitter-expanded output length (out_len={self.output_length}) + 2 * ({jitter=}) = {eff_length} must be less"
                            f" than or equal to the maximum output length of the dataset ({max_output_length})."
                            f" The maximum output length is the minimum region length ({min_r_len}) + 2 * (max_jitter={self.max_jitter})."
                        )

                to_evolve["jitter"] = jitter

        if rng is not None:
            to_evolve["_rng"] = np.random.default_rng(rng)

        if deterministic is not None:
            to_evolve["deterministic"] = deterministic

        if rc_neg is not None:
            to_evolve["rc_neg"] = rc_neg

        if min_af is not None or max_af is not None:
            if not isinstance(self._seqs, Haps):
                raise ValueError("Dataset has no genotypes to filter.")
            from ._svar3_haps import Svar3Haps, reject_af

            if isinstance(self._seqs, Svar3Haps):
                reject_af(min_af, max_af)

            if min_af is None:
                min_af = self._seqs.min_af
            elif min_af is False:
                min_af = None

            if max_af is None:
                max_af = self._seqs.max_af
            elif max_af is False:
                max_af = None

            haps = to_evolve.get("_seqs", self._seqs)
            haps = replace(haps, min_af=min_af, max_af=max_af)
            to_evolve["_seqs"] = haps

        if var_fields is not None:
            missing = list(set(var_fields) - set(self.available_var_fields))
            if missing or not isinstance(self._seqs, Haps):
                raise ValueError(
                    f"Missing variant fields: {missing}."
                    f" Available: {self.available_var_fields}"
                )

            # Each backend knows how (and whether) to make the requested
            # fields readable: SVAR1 lazily memmaps the columns, SVAR2 reads
            # them on demand in the decode kernel and only has to record them.
            haps = to_evolve.get("_seqs", self._seqs)
            to_evolve["_seqs"] = haps.prepare_var_fields(var_fields)

        if splice_info is not None:
            if splice_info is False:
                splice_idxer = None
                spliced_bed = None
            else:
                sm, spliced_bed = SpliceMap.from_bed(splice_info, self._full_bed)
                if (
                    sm.splice_map.to_packed().data.max() >= self._idxer.n_regions
                    or sm.splice_map.to_packed().data.min() < -self._idxer.n_regions
                ):
                    raise ValueError(
                        "Found indices in the splice map that are out of bounds for the dataset."
                    )
                splice_idxer = SpliceIndexer(map=sm, dsi=self._idxer)
            to_evolve["_sp_idxer"] = splice_idxer
            to_evolve["_spliced_bed"] = spliced_bed

        if var_filter is not None:
            if not isinstance(self._seqs, Haps):
                raise ValueError(
                    "Filtering variants can only be done when the dataset has variants."
                )

            if var_filter is False:
                var_filter = None

            if var_filter != self._seqs.filter:
                haps = to_evolve.get("_seqs", self._seqs)
                to_evolve["_seqs"] = replace(haps, filter=var_filter)

        if (
            flank_length is not None
            or token_alphabet is not None
            or unknown_token is not None
        ):
            if not isinstance(self._seqs, Haps):
                raise ValueError(
                    "Flank settings require a dataset with genotypes (variants)."
                )
            haps = to_evolve.get("_seqs", self._seqs)
            new_flank_len = haps.flank_length if flank_length is None else flank_length
            lut, lut_dtype = haps.token_lut, haps.token_dtype
            alphabet = haps.token_alphabet
            if token_alphabet is not None or unknown_token is not None:
                if token_alphabet is None or unknown_token is None:
                    raise ValueError(
                        "token_alphabet and unknown_token must be set together."
                    )
                from ._flat_flanks import build_token_lut
                from ._flat_variants import _normalize_token_alphabet

                lut, lut_dtype = build_token_lut(token_alphabet, unknown_token)
                alphabet = _normalize_token_alphabet(token_alphabet)
            if new_flank_len and lut is None:
                raise ValueError(
                    "flank_length requires a token LUT; pass token_alphabet and"
                    " unknown_token to with_settings(...) (in this or a prior call)."
                )
            to_evolve["_seqs"] = replace(
                haps,
                flank_length=new_flank_len,
                token_lut=lut,
                token_dtype=lut_dtype,
                unknown_token=(
                    unknown_token if unknown_token is not None else haps.unknown_token
                ),
                token_alphabet=alphabet,
            )

        if dummy_variant is not None:
            if dummy_variant is False:
                # disable is a no-op on datasets without variants/genotypes
                if isinstance(self._seqs, Haps):
                    haps = to_evolve.get("_seqs", self._seqs)
                    to_evolve["_seqs"] = replace(haps, dummy_variant=None)
            else:
                if not isinstance(self._seqs, Haps):
                    raise ValueError(
                        "dummy_variant requires a dataset with variants/genotypes."
                    )
                haps = to_evolve.get("_seqs", self._seqs)
                to_evolve["_seqs"] = replace(haps, dummy_variant=dummy_variant)

        if flank_source is not None:
            if not isinstance(self._seqs, Haps):
                raise ValueError(
                    "flank_source requires a dataset with genotypes (variants)."
                )
            if flank_source not in ("reference", "haplotype"):
                raise ValueError(
                    f"flank_source must be 'reference' or 'haplotype', got {flank_source!r}"
                )
            haps = to_evolve.get("_seqs", self._seqs)
            if flank_source == "haplotype" and haps.flank_on_device:
                raise ValueError(
                    "flank_source='haplotype' is not supported with a deferred/device"
                    " flank-token build (VariantsOpt(deferred=True / device=...)); pass"
                    " with_seqs(VariantsOpt(..., flank_source='haplotype')) instead."
                )
            to_evolve["_seqs"] = replace(haps, flank_source=flank_source)

        if unphased_union is not None:
            if not isinstance(self._seqs, Haps):
                raise ValueError(
                    "unphased_union requires a dataset with genotypes (variants)."
                )
            haps = to_evolve.get("_seqs", self._seqs)
            to_evolve["_seqs"] = replace(haps, unphased_union=unphased_union)

        if realign_tracks is not None:
            to_evolve["realign_tracks"] = realign_tracks

        # If any source state changed, rebuild _recon via the factory.
        if (
            "_seqs" in to_evolve
            or "_tracks" in to_evolve
            or "realign_tracks" in to_evolve
        ):
            new_seqs = to_evolve.get("_seqs", self._seqs)
            new_tracks = to_evolve.get("_tracks", self._tracks)
            new_realign = to_evolve.get("realign_tracks", self.realign_tracks)
            to_evolve["_recon"] = _build_reconstructor(
                new_seqs, new_tracks, self._seqs_kind, new_realign
            )

        self = replace(self, **to_evolve)
        self._check_valid_state()

        return self

    def _check_translate(self) -> None:
        """Raise if a translating ``HapOpt`` is active but the dataset cannot translate.

        Raises:
            ValueError: Naming what is missing: a splice map or ragged output length.
        """
        if not _hap_opt(self._seqs).translate:
            return
        if not self.is_spliced:
            raise ValueError(
                "HapOpt(translate=True) needs a splice map: open the dataset with"
                " splice_info=... or call with_settings(splice_info=...)."
            )
        if self.output_length != "ragged":
            raise ValueError(
                "HapOpt(translate=True) needs output length 'ragged', not"
                f" {self.output_length!r}; call with_len('ragged')."
            )

    def _check_alt_splicing(self) -> None:
        if self._alt_splice is None:
            return
        if self._sp_idxer is not None:
            raise ValueError(
                "with_alt_splicing is incompatible with static splice_info."
                " Disable splice_info with with_settings(splice_info=False)"
                " or clear alt splicing with with_alt_splicing(None)."
            )
        if self._tracks is not None and bool(self._tracks.active_tracks):
            raise ValueError(
                "with_alt_splicing is incompatible with active tracks."
                " Disable tracks with with_tracks(False)"
                " or clear alt splicing with with_alt_splicing(None)."
            )
        if isinstance(self.output_length, int):
            raise ValueError(
                "with_alt_splicing is incompatible with fixed integer output_length"
                f" ({self.output_length}). Use with_len('ragged') or"
                " clear alt splicing with with_alt_splicing(None)."
            )
        if self.jitter > 0:
            raise ValueError(
                f"with_alt_splicing is incompatible with jitter > 0 (got {self.jitter})."
                " Set jitter=0 or clear alt splicing with with_alt_splicing(None)."
            )
        if not self.deterministic:
            raise ValueError(
                "with_alt_splicing requires deterministic=True."
                " Set deterministic=True or clear alt splicing with with_alt_splicing(None)."
            )
        opt = _hap_opt(self._seqs)
        if opt.device is not None or opt.deferred:
            raise ValueError(
                "with_alt_splicing is incompatible with HapOpt(device=...) or"
                " HapOpt(deferred=True). Clear them before enabling alt splicing."
            )
        if self._seqs_kind != "haplotypes":
            raise ValueError(
                "with_alt_splicing requires sequence_type='haplotypes'"
                f" (got {self._seqs_kind!r})."
            )

    def with_alt_splicing(
        self,
        gtf_bed: str | Path | pl.DataFrame | None,
        predictions: "SplicePredictor | SplicePredictionSource | str | Path | None" = None,
        *,
        condition: str | Sequence[str] | None = None,
        top_k: int = 1,
        decoder: "SpliceDecoder | None" = None,
        transcript_col: str = "transcript_id",
        exon_order_col: str = "exon_number",
        region_id_col: str | None = None,
    ) -> Self:
        """Enable or disable dynamic alternative splicing over haplotype sequences.

        Pass ``gtf_bed=None`` to clear alternative splicing and restore the
        unspliced dataset view.
        """
        if gtf_bed is None:
            return replace(self, _alt_splice=None)

        from .._splicing._runtime import build_alt_splice_state

        state = build_alt_splice_state(
            gtf_bed,
            self._full_bed,
            predictions,
            condition=condition,
            top_k=top_k,
            decoder=decoder,
            transcript_col=transcript_col,
            exon_order_col=exon_order_col,
            region_id_col=region_id_col,
        )
        out = replace(self, _alt_splice=state)
        out._check_alt_splicing()
        return out

    def _check_valid_state(self):
        self._check_translate()
        self._check_alt_splicing()
        if self.is_spliced:
            if self.jitter > 0:
                raise RuntimeError(
                    "Jitter is not supported with splicing. Please set jitter to 0."
                )

            if not self.deterministic:
                raise RuntimeError(
                    "Non-deterministic algorithms are not supported with splicing. Please set deterministic to True."
                )

            if self.sequence_type == "variant-windows":
                raise ValueError("Splicing is not supported with variant-windows.")
            if self.sequence_type == "variants" and self.output_format == "flat":
                raise ValueError("Spliced variants require output_format='ragged'.")

        if self.max_jitter < 0:
            raise ValueError(
                f"max_jitter ({self.max_jitter}) must be a non-negative integer."
            )
        if self.jitter < 0:
            raise ValueError(f"Jitter ({self.jitter}) must be a non-negative integer.")
        elif self.jitter > self.max_jitter:
            raise ValueError(
                f"Jitter ({self.jitter}) must be less than or equal to the maximum jitter of the dataset ({self.max_jitter})."
            )

        if isinstance(self.output_length, int):
            if self.sequence_type == "variants":
                raise ValueError(
                    "Output length must be ragged when the sequence type is variants."
                )

            if self.output_length < 1:
                raise ValueError(
                    f"Output length ({self.output_length}) must be a positive integer."
                )

            min_r_len: int = (self._full_regions[:, 2] - self._full_regions[:, 1]).min()
            max_output_length = min_r_len + 2 * self.max_jitter
            eff_length = self.output_length + 2 * self.jitter
            if eff_length > max_output_length:
                raise ValueError(
                    f"Effective length (out_len={self.output_length}) + 2 * ({self.jitter=}) = {eff_length} must be less"
                    f" than or equal to the maximum output length of the dataset ({max_output_length})."
                    f" The maximum output length is the minimum region length ({min_r_len}) + 2 * (max_jitter={self.max_jitter})."
                )
        elif self.output_length == "variable" and self.sequence_type == "variants":
            raise ValueError(
                "Output length must be ragged when the sequence type is variants."
            )

        if (
            isinstance(self._seqs, Haps)
            and self._seqs.unphased_union
            and self.sequence_type in ("haplotypes", "annotated")
        ):
            raise ValueError(
                "unphased_union is incompatible with 'haplotypes'/'annotated' output"
                " (a union of phased sequences is ill-defined). Use 'variant-windows'"
                " or 'variants', or clear the flag with"
                " with_settings(unphased_union=False)."
            )

        _check_hap_flanks(self._seqs, self.sequence_type)

        if self.sequence_type == "variant-windows":
            haps = self._seqs
            if not isinstance(haps, Haps) or haps.window_opt is None:
                raise ValueError(
                    "with_seqs('variant-windows') requires a VarWindowOpt"
                    " (pass it to with_seqs)."
                )

    def with_len(
        self, output_length: Literal["ragged", "variable"] | int
    ) -> ArrayDataset | RaggedDataset:
        """Modify the output length of the dataset, returning a new dataset without modifying the old one.

        Args:
            output_length: The output length. Can be set to :code:`"ragged"` or :code:`"variable"` to allow for variable length sequences.
                If set to an integer, all sequences will be padded or truncated to this length. See the
                `online documentation <https://genvarloader.readthedocs.io/en/latest/dataset.html>`_ for more information.
        """
        if isinstance(output_length, int) or output_length == "variable":
            if isinstance(output_length, int):
                if output_length < 1:
                    raise ValueError(
                        f"Output length ({output_length}) must be a positive integer."
                    )
                min_r_len: int = (
                    self._full_regions[:, 2] - self._full_regions[:, 1]
                ).min()
                max_output_length = min_r_len + 2 * self.max_jitter
                eff_length = output_length + 2 * self.jitter

                if eff_length > max_output_length:
                    raise ValueError(
                        f"Jitter-expanded output length (out_len={self.output_length}) + 2 * ({self.jitter=}) = {eff_length} must be less"
                        f" than or equal to the maximum output length of the dataset ({max_output_length})."
                        f" The maximum output length is the minimum region length ({min_r_len}) + 2 * (max_jitter={self.max_jitter})."
                    )

            if _hap_opt(self._seqs).translate:
                raise ValueError(
                    "HapOpt(translate=True) needs output length 'ragged', not"
                    f" {output_length!r}; clear it with"
                    " with_seqs(HapOpt(translate=False, ...)) first."
                )
            if self._alt_splice is not None and isinstance(output_length, int):
                raise ValueError(
                    "with_alt_splicing is incompatible with fixed integer output_length"
                    f" ({output_length}). Use with_len('ragged') or"
                    " clear alt splicing with with_alt_splicing(None)."
                )
            return ArrayDataset(
                path=self.path,
                output_length=output_length,
                max_jitter=self.max_jitter,
                jitter=self.jitter,
                contigs=self.contigs,
                return_indices=self.return_indices,
                rc_neg=self.rc_neg,
                deterministic=self.deterministic,
                _idxer=self._idxer,
                _sp_idxer=self._sp_idxer,
                _full_bed=self._full_bed,
                _spliced_bed=self._spliced_bed,
                _full_regions=self._full_regions,
                _seqs=self._seqs,
                _tracks=self._tracks,
                _seqs_kind=self._seqs_kind,
                _recon=self._recon,
                _rng=self._rng,
                output_format=self.output_format,
                realign_tracks=self.realign_tracks,
                parallel=self.parallel,
                _recipe=self._recipe,
                _landmarks=self._landmarks,
                _alt_splice=self._alt_splice,
            )
        else:
            out = RaggedDataset(
                path=self.path,
                output_length=output_length,
                max_jitter=self.max_jitter,
                jitter=self.jitter,
                contigs=self.contigs,
                return_indices=self.return_indices,
                rc_neg=self.rc_neg,
                deterministic=self.deterministic,
                _idxer=self._idxer,
                _sp_idxer=self._sp_idxer,
                _full_bed=self._full_bed,
                _spliced_bed=self._spliced_bed,
                _full_regions=self._full_regions,
                _seqs=self._seqs,
                _tracks=self._tracks,
                _seqs_kind=self._seqs_kind,
                _recon=self._recon,
                _rng=self._rng,
                output_format=self.output_format,
                realign_tracks=self.realign_tracks,
                parallel=self.parallel,
                _recipe=self._recipe,
                _landmarks=self._landmarks,
                _alt_splice=self._alt_splice,
            )

        out._check_valid_state()

        return out

    def with_seqs(
        self,
        kind: Literal[
            "reference", "haplotypes", "annotated", "variants", "variant-windows"
        ]
        | HapOpt
        | VariantsOpt
        | VarWindowOpt
        | None,
        window_opt: "VarWindowOpt | None" = None,
    ):
        """Return a new dataset with the specified sequence type.

        The sequence type can be one of the following:

        - :code:`"reference"`: reference sequences.
        - :code:`"haplotypes"`: personalized haplotype sequences.
        - a :class:`HapOpt <genvarloader.HapOpt>`: personalized haplotype sequences built as
          the option says (on the CPU, as a deferred :class:`HapPayload <genvarloader.HapPayload>`,
          or on a device, optionally translated to protein). :code:`"haplotypes"` is the same as
          :code:`HapOpt()`.
        - :code:`"annotated"`: annotated haplotype sequences, which includes personalized haplotypes along with annotations.
        - :code:`"variants"`: no sequences, just variants as :class:`RaggedVariants`
        - a :class:`VariantsOpt <genvarloader.VariantsOpt>`: variants plus ride-along, tokenized
          ``flank_tokens`` around each variant (flat output), built on the CPU, deferred to a
          ``WindowPayload``, or built on a device.
        - a :class:`VarWindowOpt <genvarloader.VarWindowOpt>`: :code:`"variant-windows"`, fixed-length
          tokenized windows around each variant (flat output).

        Annotated haplotypes are returned as the :class:`~genvarloader._types.AnnotatedHaps` class which is roughly:

        .. code-block:: python

            class AnnotatedHaps:
                haps: NDArray[np.bytes_]
                var_idxs: NDArray[np.int32]
                ref_coords: NDArray[np.int32]

        where :code:`haps` are the haplotypes as bytes/S1, and :code:`var_idxs` and :code:`ref_coords` are
        arrays with the same shape as :code:`haps` that annotate every nucleotide with the variant index and
        reference coordinate it corresponds to. A variant index of -1 corresponds to a reference nucleotide, and a reference
        coordinate of -1 corresponds to padded nucleotides that were added for regions beyond the bounds of the reference genome.
        i.e. if the region's start position is negative or the end position is beyond the end of the reference genome.

        For example, a toy result for :code:`chr1:1-10` could be:

        .. code-block:: text

            haps:        A C G  T ...  T T  A ...
            var_idxs:   -1 3 3 -1 ... -1 4 -1 ...
            ref_coords:  1 2 2  3 ...  6 7  9 ...

        where variant 3 is a 1 bp :code:`CG` insertion and variant 4 is a 1 bp deletion :code:`T-`. Note that the first nucleotide
        of every indel maps to a reference position since :func:`gvl.write() <genvarloader.write()>` expects that variants
        are all left-aligned.

        .. important::

            The :code:`var_idxs` are numbered with respect to the full set of variants even if the variants were extracted from per-chromosome VCFs/PGENs.
            So a variant index of 0 corresponds to the first variant across all chromosomes. Thus, if you want to map the variant index to per-chromosome VCFs/PGENs, you will
            need to subtract the number of variants on all other chromosomes before the variant index to get the correct variant index in the VCF/PGEN. Relevant values
            can be obtained by instantiating a `gvl.Variants` class from the VCFs/PGENs and accessing the `Variants.records.contig_offsets` attribute.

        If the Dataset's output length is :code:`"ragged"`, then annotated haplotypes will be :class:`~genvarloader._ragged.RaggedAnnotatedHaps` where each
        field is a Ragged array instead of NumPy arrays.

        Args:
            kind: The type of sequences to return. Can be one of :code:`"reference"`, :code:`"haplotypes"`, :code:`"annotated"`, :code:`"variants"`,
                a :class:`HapOpt <genvarloader.HapOpt>` (haplotypes), a :class:`VariantsOpt <genvarloader.VariantsOpt>`
                (variants with flank tokens), a :class:`VarWindowOpt <genvarloader.VarWindowOpt>` (variant windows),
                or :code:`None` to return no sequences.
                Any kind other than a :class:`HapOpt <genvarloader.HapOpt>` resets the haplotype build to :code:`HapOpt()`,
                and any kind other than a :class:`VariantsOpt <genvarloader.VariantsOpt>` resets the flank-token build to
                the CPU (the flank settings themselves are kept).
            window_opt: Deprecated: pass the :class:`VarWindowOpt <genvarloader.VarWindowOpt>` as ``kind``.
                ``with_seqs("variant-windows", window_opt)`` still works with a ``DeprecationWarning``.

        Raises:
            ValueError: If the dataset cannot produce the requested kind (an
                SVAR3-backed dataset opened without ``reference=`` produces none), or a
                :class:`HapOpt <genvarloader.HapOpt>` with ``device``, ``deferred`` or
                ``translate`` is given for a dataset that is not SVAR3-backed, or
                ``translate=True`` without a splice map or ragged output length.
                Also if a deferred/device :class:`HapOpt <genvarloader.HapOpt>`,
                :class:`VariantsOpt <genvarloader.VariantsOpt>` or
                :class:`VarWindowOpt <genvarloader.VarWindowOpt>` is combined with active tracks.

        Warns:
            DeprecationWarning: If :code:`"variant-windows"` is passed with ``window_opt``;
                pass ``with_seqs(VarWindowOpt(...))`` instead.
        """
        from ._svar3_haps import Svar3Haps

        hap_opt = HapOpt()
        variants_opt: VariantsOpt | None = None
        if isinstance(kind, VarWindowOpt):
            if window_opt is not None:
                raise ValueError(
                    "Pass the VarWindowOpt once: with_seqs(VarWindowOpt(...))."
                )
            window_opt, kind = kind, "variant-windows"
        elif kind == "variant-windows" and window_opt is not None:
            warn_deprecated(
                "with_seqs('variant-windows', window_opt) is deprecated; use"
                " with_seqs(window_opt) with the VarWindowOpt as the only argument."
            )
        elif isinstance(kind, VariantsOpt):
            variants_opt, kind = kind, "variants"
        if isinstance(kind, HapOpt):
            hap_opt, kind = kind, "haplotypes"
            if hap_opt != HapOpt() and not isinstance(self._seqs, Svar3Haps):
                raise ValueError(
                    f"{hap_opt!r} (device, deferred or translate) needs an SVAR3 dataset;"
                    f" this one is backed by {_backend_name(self._seqs)}. Convert the"
                    " variants with genoray.SparseVar3.from_svar1 / from_svar2 / from_vcf"
                    " and open the store with gvl.Dataset.from_svar3."
                )

        # Validate the requested kind against storage state.
        if (
            kind is not None
            and isinstance(self._seqs, Svar3Haps)
            and self._seqs.reference is None
        ):
            from ._svar3_haps import NO_REFERENCE_MSG

            raise ValueError(NO_REFERENCE_MSG)
        if kind == "variants" and getattr(self._seqs, "reference", 0) is None:
            from ._svar2_haps import NO_REFERENCE_MSG as SVAR2_NO_REFERENCE_MSG
            from ._svar2_haps import Svar2Haps

            if isinstance(self._seqs, Svar2Haps):
                raise ValueError(SVAR2_NO_REFERENCE_MSG)
        if kind is None:
            tracks_active = self._tracks is not None and bool(
                self._tracks.active_tracks
            )
            if not tracks_active:
                raise RuntimeError(
                    "Dataset is set to only return sequences, so setting sequence_type to None would"
                    " result in a Dataset that cannot return anything."
                )
        elif kind == "reference":
            if not isinstance(self._seqs, (Haps, Ref)):
                raise ValueError("Dataset has no reference to yield sequences from.")
            if self._seqs.reference is None:
                raise ValueError(
                    "Dataset has no reference genome to reconstruct sequences from."
                )
        elif kind in ("haplotypes", "annotated", "variants"):
            if not isinstance(self._seqs, Haps):
                raise ValueError(
                    "Dataset has no genotypes to yield haplotypes/variants from."
                )
        elif kind == "variant-windows":
            if not isinstance(self._seqs, Haps):
                raise ValueError(
                    "Dataset has no genotypes to yield variant windows from."
                )
            if window_opt is None:
                raise ValueError(
                    "Variant windows need a VarWindowOpt: pass it in place of the"
                    " string, e.g. with_seqs(VarWindowOpt(flank_length=...,"
                    " token_alphabet=..., unknown_token=...))."
                )
            if window_opt.ref == "allele" and not self._seqs.has_ref_alleles:
                raise ValueError(
                    "VarWindowOpt(ref='allele') needs REF alleles, but this dataset"
                    " has none. Use ref='window', or write the dataset with REF."
                )
        else:
            assert_never(kind)

        new_seqs = self._seqs
        if isinstance(new_seqs, Svar3Haps) and new_seqs.hap_opt != hap_opt:
            new_seqs = replace(new_seqs, hap_opt=hap_opt)
        if variants_opt is not None:
            from ._flat_flanks import build_token_lut

            assert isinstance(new_seqs, Haps)
            lut, lut_dtype = build_token_lut(
                variants_opt.token_alphabet, variants_opt.unknown_token
            )
            new_seqs = replace(
                new_seqs,
                flank_length=variants_opt.flank_length,
                token_lut=lut,
                token_dtype=lut_dtype,
                unknown_token=variants_opt.unknown_token,
                token_alphabet=variants_opt.token_alphabet,
                flank_source=variants_opt.flank_source,
                flank_device=variants_opt.device,
                flank_deferred=variants_opt.deferred,
            )
        elif isinstance(new_seqs, Haps) and new_seqs.flank_on_device:
            # Only a VariantsOpt carries a deferred/device flank-token build.
            new_seqs = replace(new_seqs, flank_device=None, flank_deferred=False)
        if kind == "variant-windows":
            from ._flat_flanks import build_token_lut

            # Both invariants were established in the validation branch above; the
            # assert narrows them for the type checker (Ref has no flank fields).
            assert isinstance(self._seqs, Haps) and window_opt is not None
            lut, lut_dtype = build_token_lut(
                window_opt.token_alphabet, window_opt.unknown_token
            )
            new_seqs = replace(
                new_seqs,
                token_lut=lut,
                token_dtype=lut_dtype,
                window_opt=window_opt,
                unknown_token=window_opt.unknown_token,
                token_alphabet=window_opt.token_alphabet,
            )
        if (
            kind in ("haplotypes", "annotated")
            and isinstance(new_seqs, Haps)
            and new_seqs.unphased_union
        ):
            raise ValueError(
                "unphased_union is incompatible with 'haplotypes'/'annotated' output"
                " (a union of phased sequences is ill-defined). Use 'variant-windows'"
                " or 'variants', or clear the flag with"
                " with_settings(unphased_union=False)."
            )
        _check_hap_flanks(new_seqs, kind)
        new_recon = _build_reconstructor(
            new_seqs, self._tracks, kind, self.realign_tracks
        )
        out = replace(self, _seqs=new_seqs, _seqs_kind=kind, _recon=new_recon)
        out._check_translate()
        out._check_alt_splicing()
        return out

    def with_tracks(
        self,
        tracks: str | list[str] | Literal[False] | None = None,
        kind: Literal["tracks", "intervals"] | None = None,
    ):
        """Modify which tracks to return, returning a new dataset without modifying the old one.

        Args:
            tracks: The tracks to return. Can be a (list of) track names or :code:`False` to return no tracks.
            kind: The container type to return tracks as: :code:`"tracks"` for :class:`RaggedTracks`
                or :code:`"intervals"` for :class:`RaggedIntervals`. If :code:`None`, keeps the
                dataset's current track container kind.
        """
        if self._tracks is None:
            logger.warning("Dataset has no tracks, so this method has no effect.")
            return self

        if tracks is None:
            tracks = False if self.active_tracks is None else self.active_tracks

        if kind == "tracks":
            _kind = RaggedTracks
        elif kind == "intervals":
            _kind = RaggedIntervals
        elif kind is None:
            _kind = self._tracks.kind
        else:
            assert_never(kind)

        # Compute the new tracks state (active set + kind).
        if tracks is False:
            # User-deactivate all tracks.
            new_tracks = self._tracks.with_tracks(None)
        elif isinstance(tracks, str):
            new_tracks = self._tracks.with_tracks([tracks]).to_kind(
                _kind,  # type: ignore[bad-argument-type]  # _kind is broader union; runtime branch ensures correct subtype
            )
        else:
            new_tracks = self._tracks.with_tracks(tracks).to_kind(
                _kind,  # type: ignore[bad-argument-type]  # _kind is broader union; runtime branch ensures correct subtype
            )

        # Validate: at least one of (seqs, tracks) must remain active.
        seqs_active = self._seqs_kind is not None and self._seqs is not None
        tracks_active = bool(new_tracks.active_tracks)
        if not seqs_active and not tracks_active:
            raise RuntimeError(
                "Dataset is set to only return tracks, so setting tracks to None would"
                " result in a Dataset that cannot return anything."
            )

        new_recon = _build_reconstructor(
            self._seqs, new_tracks, self._seqs_kind, self.realign_tracks
        )
        out = replace(self, _tracks=new_tracks, _recon=new_recon)
        out._check_alt_splicing()
        return out

    def with_insertion_fill(
        self,
        fill: InsertionFill | Mapping[str, InsertionFill],
    ) -> Self:
        """Configure how track values are filled at insertion sites.

        Only meaningful when the dataset returns haplotypes *and* tracks (i.e.
        when the reconstructor is :class:`HapsTracks`). Pure-reference and
        pure-haplotype datasets have no insertion fill to configure.

        Args:
            fill: Either a single :class:`InsertionFill` strategy applied to every
                active track, or a dict mapping track name to strategy. Tracks not
                in the dict fall back to :class:`Repeat5p`.
        """
        if self._tracks is None:
            raise ValueError("Dataset has no tracks; cannot configure insertion fill.")
        if self._seqs_kind not in ("haplotypes", "annotated", "variants"):
            raise ValueError(
                "with_insertion_fill is only meaningful for datasets with both "
                "haplotypes and tracks (use with_seqs to activate haplotypes first)."
            )
        if not self._tracks.active_tracks:
            raise ValueError(
                "with_insertion_fill is only meaningful when tracks are active "
                "(use with_tracks to activate tracks first)."
            )
        if not self.realign_tracks:
            raise ValueError(
                "with_insertion_fill has no effect when realign_tracks=False"
                " (insertion fill only applies during track re-alignment). Set"
                " with_settings(realign_tracks=True) first, or drop the call."
            )
        new_tracks = self._tracks.with_insertion_fill(fill)
        new_recon = _build_reconstructor(
            self._seqs, new_tracks, self._seqs_kind, self.realign_tracks
        )
        out = replace(self, _tracks=new_tracks, _recon=new_recon)
        out._check_alt_splicing()
        return out

    def with_landmarks(self, landmarks: str | ArrayLike | None) -> Self:
        """Also return where genomic coordinates ("landmarks") fall in each haplotype.

        An upstream indel moves a base differently in each haplotype. With landmarks
        set, every read returns ``pos`` as its last output, i.e. ``(haps, pos)`` or
        ``(haps, tracks, pos)``: a dense int32 array of shape
        ``(batch, ploidy, K)``, with the batch dimensions shaped as the haplotypes'.
        ``pos[..., p, k]`` is the 0-based index of landmark ``k`` in haplotype ``p``
        exactly as returned, i.e. after jitter, shifts and reverse-complementing.

        A landmark on a SNP or on the anchor base of an insertion or deletion maps to
        the first base of the ALT allele. ``pos`` is ``-1`` where the haplotype does
        not have the landmark's base: it is deleted, outside the returned window
        (including cut off by a shift or a fixed length) or outside the contig. It is
        also ``-1`` where a region has no ``k``-th landmark.

        Needs an SVAR3 (``.svar3``) dataset with unspliced, untranslated
        ``"haplotypes"`` output, with or without tracks. Landmarks are kept by
        :meth:`subset_to`, :meth:`to_full_dataset` and the other ``with_*`` methods.

        Args:
            landmarks: The landmarks of each region, as 0-based coordinates on the
                region's contig (like ``chromStart``), one of:

                - The name of an integer, list-of-integer or array-of-integer column
                  of :attr:`regions`. It covers every region, even on a subset. ``K``
                  is the longest row over the whole dataset (the width of an array
                  column), so it is the same for every batch; shorter rows and nulls
                  give ``-1``.
                - An ``(n_regions, K)`` integer array, or anything NumPy reads as one
                  (such as a list of lists), whose rows are in the order of
                  :attr:`regions`. On a subset it covers only the subset's regions;
                  the others get ``-1``. Masked entries of a masked array give ``-1``.
                - ``None`` to stop returning positions.

                The order within a row is kept, and duplicates are allowed. The values
                are read now: changing the column later has no effect.

        Returns:
            A new dataset that returns the landmarks' positions.

        Raises:
            ValueError: The dataset or its settings do not support landmarks; the
                column does not exist; the landmarks are not integers, do not fit in
                int32 or have the wrong shape; or a region repeated in the subset is
                given different landmarks. Settings changed to an unsupported
                combination afterwards raise when the dataset is read.
        """
        if landmarks is None:
            return replace(self, _landmarks=None)
        self._check_landmarks()

        if isinstance(landmarks, str):
            if landmarks not in self._full_bed.columns:
                raise ValueError(
                    f"Landmark column {landmarks!r} is not in Dataset.regions:"
                    f" {self._full_bed.columns}."
                )
            by_input = landmark_matrix(self._full_bed[landmarks])
        else:
            rows = landmark_matrix(np.ma.asarray(landmarks))
            if len(rows) != self.n_regions:
                raise ValueError(
                    f"A landmark array must have shape (n_regions, K) with n_regions ="
                    f" {self.n_regions}, not {rows.shape}."
                )
            subset = self._idxer.region_subset_idxs
            if subset is None:
                by_input = rows
            else:
                by_input = np.full((self._full_bed.height, rows.shape[1]), -1, np.int32)
                by_input[subset] = rows
                if not np.array_equal(by_input[subset], rows):
                    raise ValueError(
                        "The subset repeats a region, but its rows of the landmark"
                        " array differ."
                    )

        coords = np.empty_like(by_input)
        coords[self._idxer.full_region_idxs] = by_input
        assert isinstance(self._seqs, Haps)
        return replace(self, _landmarks=Landmarks(coords, self._seqs.stored_ploidy))

    def _check_landmarks(self) -> None:
        """Raise unless the dataset's settings support landmarks.

        Raises:
            ValueError: Naming the setting that does not.
        """
        from ._svar3_haps import Svar3Haps

        if not isinstance(self._seqs, Svar3Haps):
            raise ValueError(
                "Landmarks (with_landmarks) need an SVAR3 (.svar3) dataset; this one is"
                f" backed by {_backend_name(self._seqs)}."
            )
        if self._seqs_kind != "haplotypes":
            raise ValueError(
                "Landmarks (with_landmarks) need haplotype output"
                " (with_seqs('haplotypes') or with_seqs(HapOpt(...))), not"
                f" with_seqs({self._seqs_kind!r}). Clear them with with_landmarks(None)."
            )
        if self._seqs.hap_opt.translate:
            raise ValueError(
                "Landmarks (with_landmarks) are not supported with HapOpt(translate=True)."
            )
        if self.is_spliced:
            raise ValueError(
                "Landmarks (with_landmarks) are not supported on a spliced dataset"
                " (splice_info)."
            )

    def with_output_format(self, fmt: Literal["ragged", "flat"]) -> "Dataset":
        """Return a copy that yields ``fmt`` containers from eager indexing.

        Args:
            fmt: ``"ragged"`` for ``_core.Ragged``-backed ``Ragged``/``RaggedVariants`` (default),
                or ``"flat"`` for pure-numpy ``FlatRagged``/``FlatVariants``.
        """
        if fmt not in ("ragged", "flat"):
            raise ValueError(f"output_format must be 'ragged' or 'flat', got {fmt!r}.")
        return replace(self, output_format=fmt)

    path: Path
    """Path to the dataset."""
    output_length: Literal["ragged", "variable"] | int
    """The output length. Can be set to :code:`"ragged"` or :code:`"variable"` to allow for variable length sequences.
    If set to an integer, all sequences will be padded or truncated to this length. See the
    `online documentation <https://genvarloader.readthedocs.io/en/latest/dataset.html>`_ for more information."""
    max_jitter: int
    """Maximum jitter."""
    return_indices: bool
    """Whether to return row and sample indices corresponding to the full dataset (no subsetting)."""
    contigs: list[str]
    """List of unique contigs."""
    jitter: int
    """How much jitter to use."""
    deterministic: bool
    """Whether to use randomized or deterministic algorithms. If set to :code:`False`, this will enable random
    shifting of longer-than-requested haplotypes and, for unphased variants, enable choosing sets of compatible variants proportional to their CCF;
    otherwise the dataset will always apply compatible sets with the highest CCF.
    
    .. note::
        This setting is independent of :attr:`~Dataset.jitter`, if you want no :attr:`~Dataset.jitter` you should set it to 0.
    """
    rc_neg: bool
    """Whether to reverse-complement the sequences on negative strands."""
    _full_bed: pl.DataFrame
    _spliced_bed: pl.DataFrame | None
    _full_regions: NDArray[np.int32]
    """Unjittered, sorted regions matching order on-disk."""
    _idxer: DatasetIndexer
    _sp_idxer: SpliceIndexer | None
    _seqs: (
        Ref | Haps[RaggedSeqs] | Haps[RaggedAnnotatedHaps] | Haps[RaggedVariants] | None
    )
    _tracks: Tracks[RaggedTracks] | Tracks[RaggedIntervals] | None
    _seqs_kind: (
        Literal["haplotypes", "reference", "annotated", "variants", "variant-windows"]
        | None
    )
    _recon: (
        Ref
        | Haps[RaggedSeqs]
        | Haps[RaggedAnnotatedHaps]
        | Haps[RaggedVariants]
        | Tracks
        | SeqsTracks
        | HapsTracks[RaggedSeqs, RaggedTracks]
        | HapsTracks[RaggedAnnotatedHaps, RaggedTracks]
        | HapsTracks[RaggedVariants, RaggedTracks]
    )
    _rng: np.random.Generator
    output_format: Literal["ragged", "flat"] = "ragged"
    """Container format for eager indexing. ``"ragged"`` (default) returns
    seqpro ``_core.Ragged`` / ``RaggedVariants``; ``"flat"`` returns pure-numpy ``FlatRagged`` /
    ``FlatVariants`` with zero allocations on the hot path. See ``with_output_format``."""
    realign_tracks: bool = True
    """Whether to re-align track *values* to haplotype coordinates when both
    haplotypes and float tracks (``kind="tracks"``) are active. ``True`` (default)
    uses the indel-aware realignment kernel; ``False`` returns reference-coordinate
    (as-is) tracks. Only affects ``Haps`` + float tracks; a no-op otherwise.
    Required ``False`` for ``variant-windows`` + tracks and for ``kind="intervals"``
    with any variant-aware seq mode."""
    parallel: "Parallel" = "auto"
    """Parallelism policy for this dataset's reads: :code:`True` forces the Rust
    kernels to run multithreaded, :code:`False` forces them serial, and
    :code:`"auto"` (default) decides per batch from the output size.

    An explicit :code:`True`/:code:`False` beats the deprecated ``GVL_FORCE_PARALLEL``
    environment variable (use ``parallel=True`` instead), so a script's parallelism can be determined by reading
    the script (issue #352). :code:`"auto"` defers to the environment, so a
    dataset that never sets this behaves exactly as it did before."""
    _recipe: "WrittenRecipe | Svar3Recipe | None" = None
    """How to rebuild this dataset in another process (loader producers and
    workers): :meth:`open`'s or :meth:`from_svar3`'s arguments. None only for a
    dataset built in memory (e.g. the dummy dataset)."""
    _landmarks: Landmarks | None = None
    """Landmarks whose positions are returned with the haplotypes (:meth:`with_landmarks`)."""
    _alt_splice: "_AltSpliceState | None" = None
    """Optional dynamic alternative-splicing configuration (:meth:`with_alt_splicing`)."""

    @property
    def is_subset(self) -> bool:
        """Whether the dataset is a subset."""
        return self._idxer.is_subset or (
            self._alt_splice is not None
            and self._alt_splice.map.row_subset_idxs is not None
        )

    @property
    def is_region_subset(self) -> bool:
        """Whether the dataset's regions are a subset (see :meth:`subset_to`)."""
        return (self._idxer.region_subset_idxs is not None) or (
            self._alt_splice is not None
            and self._alt_splice.map.row_subset_idxs is not None
        )

    @property
    def is_sample_subset(self) -> bool:
        """Whether the dataset's samples are a subset (see :meth:`subset_to`)."""
        return self._idxer.sample_subset_idxs is not None

    @property
    def region_names(self) -> pl.Series | None:
        """Region names in row order, aligned with :attr:`regions`.

        These are the values of the ``region_names=`` column given to :meth:`Dataset.open`,
        and they are what string region indices resolve against. ``None`` when the
        dataset was opened without ``region_names=``.
        """
        r2i_map = self._idxer.r2i_map
        if r2i_map is None:
            return None
        names = np.asarray(r2i_map.keys)
        if self._idxer.region_subset_idxs is not None:
            names = names[self._idxer.region_subset_idxs]
        return pl.Series("region_name", names)

    @property
    def var_filter(self) -> Literal["exonic"] | None:
        """The active variant filter (set by ``var_filter=`` in :meth:`with_settings`), or ``None``."""
        if isinstance(self._seqs, Haps):
            return self._seqs.filter
        return None

    def with_region_columns(
        self, *exprs: pl.Expr | pl.Series, **named_exprs: pl.Expr | pl.Series
    ) -> Self:
        """Return a copy with columns added to (or replaced in) the regions table.

        The expressions are evaluated with :meth:`polars.DataFrame.with_columns` over
        **all** regions of the full dataset, ignoring any :meth:`subset_to`. A Series or
        expression therefore follows the full dataset's input order
        (``ds.to_full_dataset().regions``, not the on-disk order), which is not the order
        of :attr:`regions` when regions are subset. A row index such as
        ``pl.int_range(pl.len())`` is a key that stays stable across subsets.
        The new columns then show up in :attr:`regions`.
        Region coordinates cannot change: the ``chrom``, ``chromStart``, ``chromEnd``
        and ``strand`` columns must come out identical.

        Args:
            *exprs: Polars expressions or Series, as for :meth:`polars.DataFrame.with_columns`.
            **named_exprs: Named expressions or Series, as for :meth:`polars.DataFrame.with_columns`.

        Returns:
            A new dataset whose :attr:`regions` include the added columns.

        Raises:
            ValueError: If the result changes the number of regions or any coordinate column.

        Example:
            .. code-block:: python

                ds = ds.with_region_columns(region_id=pl.int_range(pl.len(), dtype=pl.UInt32))
                ds.regions["region_id"]
        """
        new_bed = self._full_bed.with_columns(*exprs, **named_exprs)
        if new_bed.height != self._full_bed.height:
            raise ValueError(
                f"with_region_columns changed the number of regions ({self._full_bed.height} -> {new_bed.height})."
            )
        for col in ("chrom", "chromStart", "chromEnd", "strand"):
            if col not in self._full_bed.columns:
                continue
            if col not in new_bed.columns or not new_bed[col].equals(
                self._full_bed[col]
            ):
                raise ValueError(
                    f"with_region_columns cannot change the region coordinate column {col!r}."
                )
        return replace(self, _full_bed=new_bed)

    @property
    def is_spliced(self) -> bool:
        """Whether the dataset is spliced."""
        return self._sp_idxer is not None

    @property
    def has_reference(self) -> bool:
        """Whether the dataset was provided a reference genome."""
        return self._seqs is not None

    @property
    def reference(self) -> Reference | None:
        """The reference genome."""
        if self._seqs is None:
            return None
        return self._seqs.reference

    @property
    def has_genotypes(self):
        """Whether the dataset has genotypes."""
        return isinstance(self._seqs, Haps)

    @property
    def has_intervals(self) -> bool:
        """Whether the dataset has intervals."""
        return self._tracks is not None

    @property
    def samples(self) -> list[str]:
        """The samples in the dataset, in the order that sample indices refer to.

        Datasets written by :func:`gvl.write <genvarloader.write>` sort them
        lexicographically, and :meth:`from_svar3` keeps the order of its
        ``samples`` argument (by default the store's). A subset has the order given
        to :meth:`subset_to`. Neither is necessarily the order of an external
        table such as phenotypes (lexicographically, ``"1000"`` sorts before
        ``"999"``), so align such tables to this list by name rather than by
        position.
        """
        return self._idxer.samples

    @property
    def regions(self) -> pl.DataFrame:
        """The input regions in the dataset.

        As they were provided to :func:`gvl.write() <genvarloader.write()>` i.e. with all BED columns plus any
        extra columns that were present.
        """
        if self._idxer.region_subset_idxs is None:
            return self._full_bed
        return self._full_bed[self._idxer.region_subset_idxs]

    @property
    def n_regions(self) -> int:
        """The number of (spliced) regions in the dataset."""
        return self.shape[0]

    @property
    def spliced_regions(self) -> pl.DataFrame | None:
        """The spliced regions in the dataset."""
        if self._spliced_bed is None or self._sp_idxer is None:
            raise ValueError("Dataset does not have splice information.")
        if self._sp_idxer.row_subset_idxs is None:
            return self._spliced_bed
        else:
            return self._spliced_bed[self._sp_idxer.row_subset_idxs]

    @property
    def n_samples(self) -> int:
        """The number of samples in the dataset."""
        return self._idxer.n_samples

    @property
    def ploidy(self) -> int | None:
        """The ploidy of the dataset.

        Reports ``1`` when ``unphased_union`` is set (the two stored haplotypes are
        folded onto a single haploid sequence); otherwise the stored ploidy.
        """
        if isinstance(self._seqs, Haps):
            if self._seqs.unphased_union:
                return 1
            return self._seqs.stored_ploidy

    @property
    def shape(self) -> tuple[int, int]:
        """Return the shape of the dataset: :code:`(n_rows, n_samples)`."""
        if self._alt_splice is not None:
            return (self._alt_splice.map.n_transcripts, self._idxer.n_samples)
        if self._sp_idxer is None:
            return self._idxer.shape
        else:
            return self._sp_idxer.shape

    @property
    def full_shape(self) -> tuple[int, int]:
        """Return the full shape of the dataset, ignoring any subsetting: :code:`(n_rows, n_samples)`."""
        if self._alt_splice is not None:
            return (
                self._alt_splice.map.to_full().n_transcripts,
                self._idxer.full_shape[1],
            )
        if self._sp_idxer is None:
            return self._idxer.full_shape
        else:
            return self._sp_idxer.full_shape

    @property
    def available_var_fields(self) -> list[str]:
        """Available variant fields."""
        match self._seqs:
            case Haps():
                return self._seqs.available_var_fields
            case _:
                return []

    @property
    def active_var_fields(self) -> list[str]:
        """Active variant fields."""
        match self._recon:
            case (Haps() as haps) | HapsTracks(haps=haps):
                return haps.var_fields
            case _:
                return []

    @property
    def available_tracks(self) -> list[str] | None:
        """The available tracks in the dataset."""
        if self._tracks is None:
            return
        return list(self._tracks.intervals)

    @property
    def active_tracks(self) -> list[str] | None:
        """The active tracks in the dataset."""
        if self._tracks is None:
            return
        return list(self._tracks.active_tracks)

    @property
    def _available_sequences(self) -> list[str] | None:
        """The available sequences in the dataset."""
        match self._seqs:
            case None:
                return None
            case Ref():
                return ["reference"]
            case Haps():
                from ._svar3_haps import Svar3Haps

                if isinstance(self._seqs, Svar3Haps):
                    # The outputs _svar3_haps supports.
                    return ["reference", "haplotypes", "variants", "variant-windows"]
                return [
                    "reference",
                    "haplotypes",
                    "annotated",
                    "variants",
                    "variant-windows",
                ]
            case s:
                assert_never(s)

    @property
    def sequence_type(
        self,
    ) -> (
        Literal["haplotypes", "reference", "annotated", "variants", "variant-windows"]
        | None
    ):
        """The type of sequences in the dataset."""
        return self._seqs_kind

    def __len__(self):
        return self.n_regions * self.n_samples

    def __str__(self) -> str:
        splice_status = "Spliced" if self.is_spliced else "Unspliced"

        if self._available_sequences is None:
            seq_type = None
        else:
            seqs = self._available_sequences
            if self.sequence_type in seqs:
                seqs[seqs.index(self.sequence_type)] = f"[{self.sequence_type}]"
            seq_type = " ".join(seqs)

        if self.available_tracks is None:
            tracks = None
        else:
            tracks = f"{', '.join(self.available_tracks[:5])}"
            if len(self.available_tracks) > 5:
                tracks += f" + {len(self.available_tracks) - 5} more"

        if self.active_tracks is None:
            act_tracks = None
        else:
            act_tracks = f"{', '.join(self.active_tracks[:5])}"
            if len(self.active_tracks) > 5:
                act_tracks += f" + {len(self.active_tracks) - 5} more"
        return (
            splice_status + f" GVL dataset at {self.path}\n"
            f"Is subset: {self.is_subset}\n"
            f"# of regions: {self.n_regions}\n"
            f"# of samples: {self.n_samples}\n"
            f"Output length: {self.output_length}\n"
            f"Jitter: {self.jitter} (max: {self.max_jitter})\n"
            f"Deterministic: {self.deterministic}\n"
            f"Sequence type: {seq_type}\n"
            f"Active tracks: {act_tracks}\n"
            f"Tracks available: {tracks}\n"
        )

    def __repr__(self) -> str:
        return str(self)

    def subset_to(
        self,
        regions: StrIdx | None = None,
        samples: StrIdx | None = None,
    ) -> Self:
        """Subset the dataset to specific regions and/or samples by index or a boolean mask.

        If regions or samples are not provided, the corresponding dimension will not be subset.

        Args:
            regions: The regions to subset to.
            samples: The samples to subset to.

        Examples:
            Subsetting to the first 10 regions:

            .. code-block:: python

                ds.subset_to(slice(10))

            Subsetting to the 2nd and 4th samples:

            .. code-block:: python

                ds.subset_to(samples=[1, 3])


            Subsetting to chromosome 1, assuming it's labeled :code:`"chr1"`:

            .. code-block:: python

                r_idx = ds.regions["chrom"] == "chr1"
                ds.subset_to(regions=r_idx)


            Subsetting to regions labeled by a column "split", assuming "split" existed in the input regions:

            .. code-block:: python

                r_idx = ds.regions["split"] == "train"
                ds.subset_to(regions=r_idx)


            Subsetting to the intersection with another set of regions:

            .. code-block:: python

                import seqpro as sp

                regions = gvl.read_bedlike("regions.bed")
                regions_pr = sp.bed.to_pyr(regions)
                ds_regions_pr = sp.bed.to_pyr(ds.regions.with_row_index())
                r_idx = ds_regions_pr.overlap(regions_pr).df["index"].to_numpy()
                ds.subset_to(regions=r_idx)
        """
        if regions is None and samples is None:
            return self

        if self._alt_splice is not None:
            new_alt = self._alt_splice.subset_to(regions)
            idxer = self._idxer.subset_to(regions=None, samples=samples)
            return replace(self, _idxer=idxer, _alt_splice=new_alt)

        if is_str_arr(regions) and self._idxer.r2i_map is None:
            raise ValueError(
                "Cannot subset to regions by name because no region name was set."
            )

        if self._sp_idxer is None:
            idxer = self._idxer.subset_to(regions=regions, samples=samples)
            return replace(self, _idxer=idxer)
        else:
            sp_idxer, sub_dsi = self._sp_idxer.subset_to(rows=regions, samples=samples)
            return replace(self, _idxer=sub_dsi, _sp_idxer=sp_idxer)

    def to_full_dataset(self) -> Self:
        """Return a full sized dataset, undoing any subsetting."""
        new_alt = self._alt_splice.to_full() if self._alt_splice is not None else None
        if self._sp_idxer is None:
            return replace(
                self, _idxer=self._idxer.to_full_dataset(), _alt_splice=new_alt
            )
        else:
            return replace(
                self,
                _idxer=self._idxer.to_full_dataset(),
                _sp_idxer=self._sp_idxer.to_full_dataset(),
                _alt_splice=new_alt,
            )

    def _to_full_idx(
        self, r_idx: NDArray[np.integer], s_idx: NDArray[np.integer]
    ) -> tuple[NDArray[np.integer], NDArray[np.integer]]:
        """Map row and sample positions in this dataset to those of the full dataset."""
        if self._sp_idxer is not None:
            rows = self._sp_idxer.map.row_subset_idxs
            samples = self._sp_idxer.dsi.sample_subset_idxs
        elif self._alt_splice is not None:
            rows = self._alt_splice.map.row_subset_idxs
            samples = self._idxer.sample_subset_idxs
        else:
            rows = self._idxer.region_subset_idxs
            samples = self._idxer.sample_subset_idxs
        if rows is not None:
            r_idx = rows[r_idx]
        if samples is not None:
            s_idx = samples[s_idx]
        return r_idx, s_idx

    def haplotype_lengths(
        self,
        regions: Idx | None = None,
        samples: Idx | str | Sequence[str] | None = None,
    ) -> NDArray[np.int32] | None:
        """The lengths of jitter-extended haplotypes for specified regions and samples.

        If the dataset is not phased or not deterministic, this will return :code:`None` because the haplotypes are not guaranteed to be
        a consistent length due to randomness in what variants are used.

        .. note::

            Currently not implemented for spliced datasets.

        Args:
            regions: Regions to compute haplotype lengths for.
            samples: Samples to compute haplotype lengths for.
        """
        if self._sp_idxer is not None:
            raise NotImplementedError(
                "Haplotype lengths are not yet implemented for spliced datasets."
            )

        if not isinstance(self._seqs, Haps) or not self.deterministic:
            return None

        if regions is None:
            regions = slice(None)
        if samples is None:
            samples = slice(None)
        idx = (regions, samples)

        ds_idx, squeeze, out_reshape = self._idxer.parse_idx(idx)

        r_idx, _ = np.unravel_index(ds_idx, self.full_shape)

        # (b)
        regions = self._full_regions[r_idx]
        regions[:, 1] -= self.jitter
        regions[:, 2] += self.jitter

        # (b p)
        hap_lens = (
            regions[:, 2, None]  # (b 1)
            - regions[:, 1, None]  # (b 1)
            + self._seqs._haplotype_ilens(ds_idx, regions, self.deterministic)  # (b p)
        )

        if squeeze:
            hap_lens = hap_lens.squeeze(0)

        if out_reshape is not None:
            hap_lens = hap_lens.reshape(
                *out_reshape,
                self._seqs.stored_ploidy,
            )

        return hap_lens

    def n_variants(
        self,
        regions: Idx | None = None,
        samples: StrIdx | None = None,
    ) -> NDArray[np.int32]:
        """The number of variants in the dataset for specified regions and samples.

        Indexing follows ``ds[regions, samples]``: two integer arrays of the same shape
        select paired ``(region, sample)`` items (not their outer product), and slices
        give the full grid. Under ``unphased_union`` the ploidy axis is folded to 1
        (the naive sum over haplotypes).

        .. note::
            On ``.svar2`` and ``.svar3`` datasets this currently returns zeros (#363).
            :meth:`n_allele_bases` decodes and is correct on every backend.

        Args:
            regions: Regions to compute the number of variants for.
            samples: Samples to compute the number of variants for.

        Returns:
            Array with shape (..., ploidy). The number of variants in the dataset for the specified regions and samples.
            Datasets without genotypes return zeros with ploidy 1.
        """
        if regions is None:
            regions = slice(None)
        if samples is None:
            samples = slice(None)
        idx = (regions, samples)

        ds_idx, squeeze, out_reshape = self._idxer.parse_idx(idx)

        r_idx, s_idx = np.unravel_index(ds_idx, self.full_shape)

        if not isinstance(self._seqs, Haps):
            n_vars = np.zeros((len(r_idx), len(s_idx), 1), dtype=np.int32)
        else:
            # ((...), P)
            n_vars = self._seqs.n_variants[r_idx, s_idx]
            if self._seqs.unphased_union:
                # Fold the ploidy axis: union count per (region, sample) is the
                # naive sum of per-haplotype counts (no dedup). ((...), 1)
                # Keep int32 to match the method's return contract (sum() upcasts).
                n_vars = n_vars.sum(-1, keepdims=True, dtype=np.int32)

        if squeeze:
            # (1, P) -> (P)
            n_vars = n_vars.squeeze(0)

        if out_reshape is not None:
            # ((...), P) -> (..., P)
            n_vars = n_vars.reshape(*out_reshape, n_vars.shape[-1])

        return n_vars

    def n_allele_bases(
        self,
        regions: Idx | None = None,
        samples: StrIdx | None = None,
        *,
        alleles: Literal["ref+alt", "ref", "alt"] = "ref+alt",
    ) -> NDArray[np.int64]:
        """Total allele bases carried by each (region, sample), summed over haplotypes.

        Per variant, the REF allele is ``1 + max(-ilen, 0)`` bases and the ALT allele is
        ``1 + max(ilen, 0)`` bases (a deletion's ALT is its anchor base). Use this to
        budget variant-window tokens without reconstructing anything: with
        ``VarWindowOpt(ref="window", alt="window", flank_length=L)`` an item's
        ``ref_window`` plus ``alt_window`` tokens are
        ``n_allele_bases(...) + 4 * L * n_variants``.

        Indexing follows ``ds[regions, samples]`` and :meth:`n_variants`. Counts
        include ``min_af``/``max_af`` filtering but not ``var_filter`` or
        ``dummy_variant``. Unlike :meth:`n_variants`, this decodes the variants, so it
        is correct on ``.svar2`` and ``.svar3`` datasets, at decode cost.

        Args:
            regions: Regions to measure.
            samples: Samples to measure.
            alleles: Which alleles to count: ``"ref+alt"`` (default), ``"ref"`` or ``"alt"``.

        Returns:
            int64 array with the shape of ``ds[regions, samples]`` (no ploidy axis).

        Raises:
            ValueError: If the dataset has no genotypes or ``alleles`` is invalid.
            NotImplementedError: For spliced datasets.
        """
        if alleles not in ("ref+alt", "ref", "alt"):
            raise ValueError(
                f"alleles must be 'ref+alt', 'ref' or 'alt', got {alleles!r}."
            )
        if not isinstance(self._seqs, Haps):
            raise ValueError("Dataset has no genotypes to count allele bases from.")
        if self.is_spliced:
            raise NotImplementedError(
                "n_allele_bases does not support spliced datasets."
            )

        if regions is None:
            regions = slice(None)
        if samples is None:
            samples = slice(None)
        ds_idx, squeeze, out_reshape = self._idxer.parse_idx((regions, samples))
        ds_idx = np.atleast_1d(ds_idx)
        r_idx, _ = np.unravel_index(ds_idx, self.full_shape)

        _, ref_bases, alt_bases = self._seqs.measure_variant_payload(
            ds_idx, self._full_regions[r_idx]
        )
        if alleles == "ref":
            out = ref_bases
        elif alleles == "alt":
            out = alt_bases
        else:
            out = ref_bases + alt_bases
        out = out.astype(np.int64, copy=False)

        if squeeze:
            out = out.squeeze(0)
        if out_reshape is not None:
            out = out.reshape(out_reshape)
        return out

    def _output_bytes_per_instance(
        self,
        regions: Idx | None = None,
        samples: Idx | str | Sequence[str] | None = None,
        *,
        include_offsets: bool = False,
    ) -> NDArray[np.int64]:
        """Exact bytes one (region, sample) instance materializes to under the current schema.

        Shape: (n_instances,) of int64.

        With a fixed output length, every dense row is charged at that length. With
        ``"variable"``, rows are padded to the longest row they are fetched with, so each
        is charged at the longest row of the *selection*: exact when the selection is
        fetched in one call, an upper bound when any part of it is.

        Args:
            regions: Regions to compute output bytes for.
            samples: Samples to compute output bytes for.
            include_offsets: If ``False`` (default), return the *payload* bytes — the
                ``numpy.nbytes`` of the materialized output. If ``True``, add the
                per-instance share of the int64 offset/lengths arrays that the
                shared-memory chunk serialization writes alongside the payload
                (see ``_shm_layout.write_chunk``): ``8 * ploidy`` per ragged
                output array (outer offsets) and, for ``variants`` ``alt``/``ref``
                fields, ``8 * n_variants`` (inner allele offsets). This is the
                footprint that must fit in a ``double_buffered`` slot; payload
                alone undersizes the slot for ragged outputs. The per-chunk
                ``+1`` offset terminators and 8-byte alignment padding are not
                included here — they are absorbed by the slot's fixed slack.

        Raises:
            NotImplementedError: For spliced datasets.
            ValueError: For non-deterministic datasets when with_seqs is in
                {"haplotypes", "annotated"}, or landmarks set with an
                unsupported output (see :meth:`with_landmarks`).
        """
        if self._landmarks is not None:
            self._check_landmarks()
        if self._alt_splice is not None:
            self._check_alt_splicing()
        if self._sp_idxer is not None:
            raise NotImplementedError(
                "_output_bytes_per_instance is not implemented for spliced datasets."
            )

        if regions is None:
            regions = slice(None)
        if samples is None:
            samples = slice(None)
        idx = (regions, samples)
        ds_idx, squeeze, out_reshape = self._idxer.parse_idx(idx)
        r_idx, _s_idx = np.unravel_index(ds_idx, self.full_shape)

        seq_kind = (
            self.sequence_type
        )  # "reference" | "haplotypes" | "annotated" | "variants" | None
        total = np.zeros(len(r_idx), dtype=np.int64)
        # Per-instance share of int64 offset/lengths arrays (filled when
        # include_offsets); added to `total` just before the final reshape.
        offset_total = np.zeros(len(r_idx), dtype=np.int64)
        OFF = 8  # int64 offset entry
        # Stored ploidy: this is the on-disk value (2 under unphased_union, not the
        # folded 1). Only consumed by the haplotypes/annotated/tracks branches, which
        # are unreachable under the flag; the "variants" branch re-derives the folded
        # ploidy from n_variants(...) below. Don't reuse this for a variants-branch path.
        ploidy = self._seqs.n_variants.shape[-1] if isinstance(self._seqs, Haps) else 1

        def dense_lens(lens: NDArray[np.int64]) -> NDArray[np.int64]:
            """Row lengths after ``output_length`` truncates or pads them."""
            if isinstance(self.output_length, int):
                return np.full_like(lens, self.output_length)
            if (
                self.output_length == "variable"
                and self.output_format != "flat"  # flat output is never padded
                and lens.size
            ):
                return np.full_like(lens, lens.max())
            return lens

        # These are computed conditionally below; declared here to satisfy the type checker.
        hap_len_sum: NDArray[np.int64] = np.empty(0, dtype=np.int64)
        region_lens: NDArray[np.int64] = np.empty(0, dtype=np.int64)

        # --- seqs payload ---
        if seq_kind == "reference":
            # region length × 1 byte/nt (S1), no ploidy expansion.
            regions_arr = self._full_regions[r_idx].copy()
            regions_arr[:, 1] -= self.jitter
            regions_arr[:, 2] += self.jitter
            region_lens = dense_lens(
                (regions_arr[:, 2] - regions_arr[:, 1]).astype(np.int64)
            )
            total += region_lens
            if include_offsets and self.output_length == "ragged":
                # ragged reference: 1 outer-offset entry per instance (no ploidy).
                offset_total += OFF
        elif seq_kind in ("haplotypes", "annotated"):
            if not self.deterministic:
                raise ValueError(
                    f"with_seqs={seq_kind!r} requires deterministic=True for "
                    "_output_bytes_per_instance. Use dataset.with_settings(deterministic=True)."
                )
            hap_lens = self.haplotype_lengths(regions, samples)
            if hap_lens is None:
                raise ValueError(
                    f"with_seqs={seq_kind!r} requires haplotype_lengths() to be available."
                )
            # hap_lens shape: (..., ploidy). Flatten to (n_inst, ploidy).
            hap_lens_flat = dense_lens(
                hap_lens.reshape(-1, hap_lens.shape[-1]).astype(np.int64)
            )
            hap_len_sum = hap_lens_flat.sum(-1)  # sum over ploidy
            total += hap_len_sum  # haps S1: 1 byte/nt
            if seq_kind == "annotated":
                # annotated: var_idxs and ref_coords are per-position (same
                # length as haps), not per-variant. Both are int32 (4 bytes).
                total += hap_len_sum * 4  # var_idxs int32
                total += hap_len_sum * 4  # ref_coords int32
            if self._landmarks is not None:
                # pos: dense int32 (ploidy, K), so no offsets.
                total += 4 * self._landmarks.ploidy * self._landmarks.coords.shape[1]
            if include_offsets:
                # Each ragged array's outer offsets carry `ploidy` entries per
                # instance: 1 array for haplotypes, 3 (haps/var_idxs/ref_coords)
                # for annotated.
                n_seq_arrays = 1 if seq_kind == "haplotypes" else 3
                offset_total += OFF * ploidy * n_seq_arrays
        elif seq_kind == "variants":
            if not isinstance(self._seqs, Haps):
                raise AssertionError("variants mode requires Haps")
            haps_obj = self._seqs
            var_fields = haps_obj.var_fields
            # `ploidy` here is the OUTPUT ploidy axis (folded to 1 under
            # unphased_union; see Dataset.n_variants), used only for the
            # per-group offset and dummy-fill accounting below. The payload
            # measures come from the reconstructor, already summed over the
            # stored ploidy.
            ploidy = self.n_variants(regions, samples).shape[-1]

            # NB: regions_arr is NOT widened by self.jitter (unlike the
            # reference/track branches). The SVAR1 measure ignores it outright
            # -- its genotypes are already grouped by region -- and the
            # Svar2Haps read-bound decode guards jitter>0 (raises ValueError,
            # "right-clip"; see _svar2_haps.py and its jitter_guard tests), so it
            # only ever runs at jitter=0, where the
            # raw region is the exact decode window. If that guard is lifted,
            # widen by self.jitter here to keep est an upper bound.
            regions_arr = self._full_regions[r_idx]
            payload = haps_obj.measure_variant_payload(ds_idx, regions_arr)
            n_vars_total, _, alt_bytes = payload

            # "start" is unconditionally emitted by the flat/ragged variant
            # builders regardless of var_fields (see get_variants_flat's
            # "start: ALWAYS"), so charge it independent of var_fields
            # membership -- charging it only when "start" in var_fields
            # under-counts for e.g. the legal var_fields=["alt"].
            total += n_vars_total * haps_obj.var_field_dtype("start").itemsize
            for f in var_fields:
                if f == "start":
                    continue  # charged unconditionally above
                elif f == "ilen":
                    total += n_vars_total * haps_obj.var_field_dtype("ilen").itemsize
                elif f == "dosage":
                    if not haps_obj.has_dosages:
                        continue
                    dosage_dtype = haps_obj.var_field_dtype("dosage")
                    total += n_vars_total * dosage_dtype.itemsize
                elif f == "alt":
                    total += alt_bytes
                elif f == "ref":
                    # Bare REF allele bytes -- distinct from the ref="window"
                    # genome span. Only reachable on a backend that stores REF;
                    # with_seqs/with_var_fields rejects "ref" otherwise.
                    # `payload` is passed so SVAR2/SVAR3 (REF from the reference)
                    # reuse its REF span rather than walking the store twice.
                    total += haps_obj.ref_allele_bytes(
                        ds_idx, regions_arr, payload=payload
                    )
                else:
                    # INFO column: numeric, known dtype -- from the on-disk
                    # schema on SVAR1, from the store manifest on SVAR2.
                    # var_field_dtype knows which; the caller does not care.
                    info_dtype = haps_obj.var_field_dtype(f)
                    total += n_vars_total * info_dtype.itemsize
            # ride-along flank tokens (flat output only): 2L tokens per variant.
            if getattr(haps_obj, "flank_length", 0) and haps_obj.token_lut is not None:
                L = int(haps_obj.flank_length)
                ft_itemsize = np.dtype(haps_obj.token_lut.dtype).itemsize
                total += n_vars_total * 2 * L * ft_itemsize
                if include_offsets:
                    offset_total += OFF * ploidy  # flank_tokens outer offsets
            if include_offsets:
                # RaggedVariants (kind=2) writes, per field: outer offsets
                # (ploidy entries/instance) and, for alt/ref allele fields,
                # inner offsets (one entry per variant → n_vars_total/instance).
                # "start" always has its own outer-offsets array (it is always
                # emitted -- see the unconditional start charge above) even
                # when absent from var_fields, so count it as an extra field
                # with offsets in that case.
                n_allele_fields = sum(1 for f in var_fields if f in ("alt", "ref"))
                n_fields_with_offsets = len(var_fields) + (
                    0 if "start" in var_fields else 1
                )
                offset_total += OFF * ploidy * n_fields_with_offsets
                offset_total += OFF * n_vars_total * n_allele_fields
            # dummy-variant fill: a (region, sample, ploid) group with 0
            # *post-filter* variants still emits one dummy row when
            # dummy_variant is active (see Haps.dummy_variant /
            # _FlatVariants.fill_empty_groups). n_vars_total above is a
            # per-instance total already summed over the stored ploidy, so it
            # cannot say WHICH of an instance's groups came out empty.
            # Rather than re-deriving the per-group post-filter counts here,
            # conservatively charge the dummy row's cost for *every*
            # (region, sample, ploid) group -- there are exactly `ploidy` such
            # groups per instance. This only ever over-counts (each instance
            # gets at most `ploidy` real dummy rows, never more), stays a
            # provable upper bound under any AF-filter config, and only
            # applies at all when dummy_variant is opted in.
            dummy = getattr(haps_obj, "dummy_variant", None)
            if dummy is not None:
                n_dummy_groups = ploidy  # upper bound on dummy rows/instance
                # "start" dummy rows are filled unconditionally too --
                # fill_empty_groups fills every field in _FlatVariants.fields
                # (including "start") for each empty group -- so charge it
                # once here, outside the var_fields loop, mirroring the
                # real-variant charge above.
                total += n_dummy_groups * haps_obj.var_field_dtype("start").itemsize
                for f in var_fields:
                    if f == "start":
                        continue  # charged unconditionally above
                    elif f == "ilen":
                        total += (
                            n_dummy_groups * haps_obj.var_field_dtype("ilen").itemsize
                        )
                    elif f == "dosage":
                        if not haps_obj.has_dosages:
                            continue
                        total += (
                            n_dummy_groups * haps_obj.var_field_dtype("dosage").itemsize
                        )
                    elif f == "alt":
                        total += n_dummy_groups * len(dummy.alt)
                    elif f == "ref":
                        total += n_dummy_groups * len(dummy.ref)
                    else:
                        info_dtype = haps_obj.var_field_dtype(f)
                        total += n_dummy_groups * info_dtype.itemsize
                if (
                    getattr(haps_obj, "flank_length", 0)
                    and haps_obj.token_lut is not None
                ):
                    dummy_L = int(haps_obj.flank_length)
                    dummy_ft_itemsize = np.dtype(haps_obj.token_lut.dtype).itemsize
                    total += n_dummy_groups * 2 * dummy_L * dummy_ft_itemsize
                if include_offsets:
                    # Only alt/ref inner offsets grow (+1 entry/dummy group);
                    # scalar and flank_tokens offsets are fixed-length (b*p+1)
                    # regardless of fill, already covered above. Recomputed
                    # (not reused from the include_offsets block above) so
                    # this branch stands alone for the static analyzer.
                    dummy_n_allele_fields = sum(
                        1 for f in var_fields if f in ("alt", "ref")
                    )
                    offset_total += OFF * n_dummy_groups * dummy_n_allele_fields
        elif seq_kind == "variant-windows":
            if not isinstance(self._seqs, Haps):
                raise AssertionError("variant-windows mode requires Haps")
            haps_obj = self._seqs
            opt = haps_obj.window_opt
            assert opt is not None, "variant-windows requires a VarWindowOpt"
            L = int(opt.flank_length)
            tok_itemsize = np.dtype(haps_obj.token_lut.dtype).itemsize
            # `ploidy` here is the OUTPUT ploidy axis (folded to 1 under
            # unphased_union; see Dataset.n_variants), used only for the
            # per-group offset and dummy-fill accounting below. The payload
            # measures come from the reconstructor, already summed over the
            # stored ploidy.
            ploidy = self.n_variants(regions, samples).shape[-1]

            # NB: regions_arr is NOT widened by self.jitter -- see the
            # "variants" branch above for why.
            regions_arr = self._full_regions[r_idx]
            payload = haps_obj.measure_variant_payload(ds_idx, regions_arr)
            n_vars_total, ref_span, alt_alleles = payload
            if opt.ref == "allele":
                # ref="allele" emits the bare stored REF allele, not the
                # ref="window" reference-genome span measure_variant_payload
                # returns. with_seqs('variant-windows', ...) already rejects
                # ref="allele" on a backend without REF bytes, so this is safe.
                ref_span = haps_obj.ref_allele_bytes(
                    ds_idx, regions_arr, payload=payload
                )
            # token count per present window slot: window slots add 2L flank
            # tokens per variant; bare allele slots do not.
            ref_tokens = (
                (ref_span + n_vars_total * 2 * L) if opt.ref == "window" else ref_span
            )
            alt_tokens = (
                (alt_alleles + n_vars_total * 2 * L)
                if opt.alt == "window"
                else alt_alleles
            )
            total += (ref_tokens + alt_tokens) * tok_itemsize
            # scalar .fields (start/ilen/dosage/info) — alt/ref are NOT scalar
            # fields here (they became window slots). "start" is unconditionally
            # emitted by the flat variant builder regardless of var_fields (see
            # get_variants_flat's "start: ALWAYS"), so charge it independent of
            # var_fields membership -- charging it only when "start" in
            # var_fields under-counts for e.g. the legal var_fields=["alt"].
            total += n_vars_total * haps_obj.var_field_dtype("start").itemsize
            for f in haps_obj.var_fields:
                if f in ("alt", "ref", "start"):
                    continue  # "start" charged unconditionally above
                if f == "ilen":
                    total += n_vars_total * haps_obj.var_field_dtype("ilen").itemsize
                elif f == "dosage":
                    if not haps_obj.has_dosages:
                        continue
                    total += n_vars_total * haps_obj.var_field_dtype("dosage").itemsize
                else:
                    # INFO column: numeric, known dtype -- from the on-disk
                    # schema on SVAR1, from the store manifest on SVAR2.
                    # var_field_dtype knows which; the caller does not care.
                    info_dtype = haps_obj.var_field_dtype(f)
                    total += n_vars_total * info_dtype.itemsize
            if include_offsets:
                # "start" always has its own outer-offsets array (it is
                # always emitted -- see the unconditional start charge above)
                # even when absent from var_fields, so count it as an extra
                # scalar field with offsets in that case.
                n_scalar = sum(
                    1 for f in haps_obj.var_fields if f not in ("alt", "ref")
                )
                if "start" not in haps_obj.var_fields:
                    n_scalar += 1
                n_window_slots = 2  # exactly one ref-slot + one alt-slot
                offset_total += OFF * ploidy * (n_scalar + n_window_slots)
                offset_total += (
                    OFF * n_vars_total * n_window_slots
                )  # inner (per-variant) offsets
            # dummy-variant fill (see the "variants" branch above for the
            # full rationale): a group with 0 *post-filter* variants still
            # gets one dummy window/allele entry per window slot when
            # dummy_variant is active. n_vars_total is summed over the stored
            # ploidy, so it cannot identify which groups the flat builder will
            # actually dummy-fill. Conservatively charge every one of the
            # `ploidy` groups/instance instead of only the empty ones -- a
            # provable upper bound under any config, at the cost of a modest
            # over-count
            # (only incurred when dummy_variant is opted in). Window slots
            # (opt.*="window") get a full 2L-flanked dummy window;
            # bare-allele slots (opt.*="allele") get just the dummy allele's
            # tokens.
            dummy = getattr(haps_obj, "dummy_variant", None)
            if dummy is not None:
                n_dummy_groups = ploidy  # upper bound on dummy rows/instance
                ref_dummy_tok = (
                    (2 * L + len(dummy.ref)) if opt.ref == "window" else len(dummy.ref)
                )
                alt_dummy_tok = (
                    (2 * L + len(dummy.alt)) if opt.alt == "window" else len(dummy.alt)
                )
                total += n_dummy_groups * (ref_dummy_tok + alt_dummy_tok) * tok_itemsize
                # "start" dummy rows are filled unconditionally too (see the
                # "variants" branch's dummy loop above for the same rationale)
                # -- charge it once here, outside the var_fields loop.
                total += n_dummy_groups * haps_obj.var_field_dtype("start").itemsize
                for f in haps_obj.var_fields:
                    if f in ("alt", "ref", "start"):
                        continue  # "start" charged unconditionally above
                    if f == "ilen":
                        total += (
                            n_dummy_groups * haps_obj.var_field_dtype("ilen").itemsize
                        )
                    elif f == "dosage":
                        if not haps_obj.has_dosages:
                            continue
                        total += (
                            n_dummy_groups * haps_obj.var_field_dtype("dosage").itemsize
                        )
                    else:
                        info_dtype = haps_obj.var_field_dtype(f)
                        total += n_dummy_groups * info_dtype.itemsize
                if include_offsets:
                    # Only the window slots' inner (per-variant) offsets grow
                    # (+1 entry/dummy group); scalar offsets are fixed-length
                    # (b*p+1) regardless of fill, already covered above.
                    # Recomputed (not reused from the include_offsets block
                    # above) so this branch stands alone for the static
                    # analyzer.
                    dummy_n_window_slots = 2  # exactly one ref-slot + one alt-slot
                    offset_total += OFF * n_dummy_groups * dummy_n_window_slots
        elif seq_kind is None:
            pass
        else:
            raise AssertionError(f"unknown sequence_type {seq_kind!r}")

        # --- tracks payload ---
        if self.active_tracks:
            n_tracks = len(self.active_tracks)
            track_itemsize = np.dtype(np.float32).itemsize  # tracks are always float32
            if seq_kind in ("haplotypes", "annotated"):
                # Tracks have shape (b, t, p, ~l): length = haplotype length per ploid.
                # hap_len_sum already sums over ploidy → total per instance = hap_len_sum * n_tracks.
                total += hap_len_sum * n_tracks * track_itemsize
            else:
                # reference, variants, or no-seq: tracks have shape (b, t, ~l), length = region length.
                # "reference" already computed region_lens above; others need to compute it now.
                if seq_kind != "reference":
                    regions_arr = self._full_regions[r_idx].copy()
                    regions_arr[:, 1] -= self.jitter
                    regions_arr[:, 2] += self.jitter
                    region_lens = dense_lens(
                        (regions_arr[:, 2] - regions_arr[:, 1]).astype(np.int64)
                    )
                total += region_lens * n_tracks * track_itemsize
            if include_offsets:
                # Each track is its own ragged array. Grouped by (instance ×
                # ploidy) for haplotype-shaped outputs, else by instance.
                if seq_kind in ("haplotypes", "annotated"):
                    offset_total += OFF * ploidy * n_tracks
                else:
                    offset_total += OFF * n_tracks

        if include_offsets:
            total += offset_total

        if squeeze:
            return total
        if out_reshape is not None:
            return total.reshape(out_reshape)
        return total

    def n_intervals(
        self,
        regions: Idx | None = None,
        samples: StrIdx | None = None,
    ) -> NDArray[np.int32]:
        """The number of intervals in the dataset for specified regions and samples.

        Args:
            regions: Regions to compute the number of intervals for.
            samples: Samples to compute the number of intervals for.

        Returns:
            Array with shape (..., tracks). The number of intervals in the dataset for the specified regions and samples.
            If the dataset does not have intervals, this will return :code:`None`.
        """
        if regions is None:
            regions = slice(None)
        if samples is None:
            samples = slice(None)
        idx = (regions, samples)

        ds_idx, squeeze, out_reshape = self._idxer.parse_idx(idx)

        r_idx, s_idx = np.unravel_index(ds_idx, self.full_shape)

        if self._tracks is None:
            n_itvs = np.zeros((len(r_idx), len(s_idx)), dtype=np.int32)
        else:
            ls = []
            n_samples = self._tracks.n_samples
            for name, kind in self._tracks.active_tracks.items():
                if kind is TrackType.SAMPLE:
                    rows = r_idx * n_samples + s_idx
                elif kind is TrackType.ANNOT:
                    rows = r_idx
                elif kind is TrackType.HAP:
                    raise NotImplementedError(
                        f"Per-haplotype track {name!r} has no n_intervals: it has one"
                        " row per haplotype, not per (region, sample)."
                    )
                else:
                    assert_never(kind)
                ls.append(row_lengths(self._tracks.intervals[name], rows))
            n_itvs = np.stack(ls, axis=-1)

        if squeeze:
            # (1, P) -> (P)
            n_itvs = n_itvs.squeeze(0)

        if out_reshape is not None:
            # ((...), P) -> (..., P)
            n_itvs = n_itvs.reshape(*out_reshape, n_itvs.shape[-1])

        return n_itvs

    def write_transformed_track(
        self,
        new_track: str,
        existing_track: str,
        transform: Callable[
            [NDArray[np.intp], NDArray[np.intp], Ragged[np.float32]],
            Ragged[np.float32],
        ],
        max_mem: int = 2**30,
        overwrite: bool = False,
    ) -> ArrayDataset | RaggedDataset:
        """Write transformed tracks to the dataset.

        Args:
            new_track: The name of the new track.
            existing_track: The name of the existing track to transform.
            transform: A function to apply to the existing track to get a new, transformed track.
                This will be done in chunks such that the tracks provided will not exceed :code:`max_mem`.
                The arguments given to the transform will be the region and sample indices as numpy arrays
                and the tracks themselves as a :class:`Ragged` array with
                shape (regions, samples). The tracks must be a :class:`Ragged` array since regions may be
                different lengths to accommodate indels. This function should then return the transformed
                tracks as a :class:`Ragged` array with the same shape and lengths.
            max_mem: The maximum memory to use in bytes, by default 1 GiB (2**30 bytes)
            overwrite: Whether to overwrite the existing track, by default False
        """
        if self._tracks is None:
            raise ValueError("Dataset has no tracks to transform.")
        if self._tracks.available_tracks.get(existing_track) is TrackType.HAP:
            raise NotImplementedError(
                f"Cannot transform {existing_track!r}: writing transformed"
                " per-haplotype tracks is not supported."
            )

        new_tracks = self._tracks.write_transformed_track(
            new_track,
            existing_track,
            transform,
            self.path,
            self._full_regions,
            self.max_jitter,
            self._idxer,
            self._seqs if isinstance(self._seqs, Haps) else None,
            max_mem=max_mem,
            overwrite=overwrite,
        )

        return replace(self, _tracks=new_tracks)  # type: ignore[bad-return]  # dataclasses.replace returns Self but pyrefly widens to base Dataset union

    def _deferred_haps(self) -> Haps | None:
        """The active reconstructor when it would return a deferred payload, else ``None``."""
        recon = self._recon
        if isinstance(recon, Haps) and recon.deferred_requested:
            return recon
        return None

    def _window_device(self) -> str | None:
        """Device set on the active deferred build (``VarWindowOpt.device``, ``VariantsOpt.device`` or ``HapOpt.device``)."""
        haps = self._deferred_haps()
        if haps is None:
            return None
        if haps.kind is RaggedSeqs:
            return _hap_opt(haps).device
        if issubclass(haps.kind, FlatVariantWindows):
            assert haps.window_opt is not None
            return haps.window_opt.device
        return haps.flank_device

    def _as_deferred(self) -> Self:
        """Copy with the active device build set to ``deferred=True`` and the device cleared.

        Picks ``HapOpt(deferred=True)`` for SVAR3 haplotype output, else the window /
        flank-token build.

        Raises:
            ValueError: If the dataset outputs neither SVAR3 haplotypes, variant
                windows nor variants with flank tokens, or a window / flank-token
                build's output format is not ``"flat"``.
        """
        from ._svar3_haps import Svar3Haps

        recon = self._recon
        seqs = self._seqs
        # Keyed on the seqs, not the recon: with tracks the recon is a wrapper, and
        # rebuilding it below raises the same error as ds[...].
        if isinstance(seqs, Svar3Haps) and self._seqs_kind == "haplotypes":
            new_opt = HapOpt(deferred=True, translate=seqs.hap_opt.translate)
            new_seqs = replace(seqs, hap_opt=new_opt)
            new_recon = _build_reconstructor(
                new_seqs, self._tracks, self._seqs_kind, self.realign_tracks
            )
            return replace(self, _seqs=new_seqs, _recon=new_recon)
        is_window = isinstance(recon, Haps) and (
            issubclass(recon.kind, FlatVariantWindows)
            or issubclass(recon.kind, RaggedVariants)
        )
        if is_window and self.output_format != "flat":
            raise ValueError(
                "Deferred/device window builds require the flat output format;"
                " call with_output_format('flat')."
            )
        if (
            isinstance(recon, Haps)
            and isinstance(seqs, Haps)
            and issubclass(recon.kind, FlatVariantWindows)
        ):
            assert seqs.window_opt is not None
            new_seqs = replace(
                seqs,
                window_opt=replace(seqs.window_opt, deferred=True, device=None),
            )
        elif (
            isinstance(recon, Haps)
            and isinstance(seqs, Haps)
            and issubclass(recon.kind, RaggedVariants)
            and bool(recon.flank_length)
            and recon.token_lut is not None
        ):
            new_seqs = replace(seqs, flank_deferred=True, flank_device=None)
        else:
            raise ValueError(
                "device= requires variant-window output (with_seqs(VarWindowOpt(...))),"
                " variants with flank tokens (with_seqs(VariantsOpt(flank_length=...,"
                " token_alphabet=..., unknown_token=...))), or haplotypes from an SVAR3"
                " (.svar3) dataset (with_seqs('haplotypes'))."
            )
        new_recon = _build_reconstructor(
            new_seqs, self._tracks, self._seqs_kind, self.realign_tracks
        )
        return replace(self, _seqs=new_seqs, _recon=new_recon)

    def to_torch_dataset(
        self, return_indices: bool, transform: Callable | None
    ) -> TorchDataset:
        """Convert the dataset to a PyTorch :class:`Dataset <torch.utils.data.Dataset>`.

        Requires PyTorch to be installed.

        Args:
            return_indices: Whether to append arrays of row and sample indices of the non-subset dataset to each batch.
                On a subset (see :meth:`subset_to`), index :meth:`to_full_dataset` with them, not the subset.
            transform: The transform to apply to each batch of data. The transform should take input matching the output of the dataset and can
                return anything that can be converted to a PyTorch tensor. In combination with indices, this allows you to combine arbitrary
                row- and sample-specific data with dataset output on-the-fly.

                .. note::
                    Depending on how transforms are implemented, they can easily introduce a dataloading bottleneck. If you find
                    dataloading is slow, it's often a good idea to try disabling your transform to see if it's impacting throughput.
        """
        return self._torch_dataset(return_indices, transform)

    def _torch_dataset(
        self,
        return_indices: bool,
        transform: Callable | None,
        pairs: Pairs | None = None,
    ) -> TorchDataset:
        """:meth:`to_torch_dataset`, over the whole grid or only over ``pairs``."""
        if self.output_length == "ragged":
            logger.warning(
                '`output_length` is currently set to "ragged" and ragged output cannot be converted to PyTorch Tensors.'
            )
        return TorchDataset(self, return_indices, transform, pairs)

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
        """Convert the dataset to a PyTorch :class:`DataLoader <torch.utils.data.DataLoader>`.

        The parameters are the same as a :class:`DataLoader <torch.utils.data.DataLoader>`
        with a few omissions e.g. :code:`batch_sampler`. Requires PyTorch to be installed.

        Args:
            batch_size: How many samples per batch to load.
            shuffle: Set to True to have the data reshuffled at every epoch.
            sampler: Defines the strategy to draw samples from the dataset. Can be any :py:class:`Iterable <typing.Iterable>` with :code:`__len__` implemented. If specified, shuffle must not be specified. It is iterated once per epoch and may yield either:

                * Single indices, e.g. a :class:`RandomSampler <torch.utils.data.RandomSampler>`. They are grouped into batches according to :code:`batch_size` and :code:`drop_last`.
                * Lists of indices, e.g. a :class:`BatchSampler <torch.utils.data.BatchSampler>`. Each list is one batch and :code:`batch_size` is ignored. :code:`drop_last` is ignored too when :code:`mode=None`. The buffered modes need lists of equal size, except a shorter final one, which :code:`drop_last` drops.

                Either way the dataset is indexed with a whole batch at once, which lets GVL use multithreading and avoid the overhead of multi-processing.
            num_workers: How many subprocesses to use for dataloading. :code:`0` means that the data will be loaded in the main process.

                .. tip::
                    For GenVarLoader, it is generally best to set this to 0 or 1 since almost everything in
                    GVL is multithreaded. However, if you are using a transform that is compute intensive and single threaded, there may
                    be a benefit to setting this > 1.
            collate_fn: Merges a list of samples to form a mini-batch of Tensor(s).
            pin_memory: If :code:`True`, the data loader will copy Tensors into device/CUDA pinned memory before returning them. If your data elements are a custom type, or your :code:`collate_fn` returns a batch that is a custom type, see the example below.
            drop_last: Set to :code:`True` to drop the last incomplete batch, if the dataset size is not divisible by the batch size. If :code:`False` and the size of dataset is not divisible by the batch size, then the last batch will be smaller.
            timeout: If positive, the timeout value for collecting a batch from workers. Should always be non-negative.
            worker_init_fn: If not :code:`None`, this will be called on each worker subprocess with the worker id (an int in :code:`[0, num_workers - 1]`) as input, after seeding and before data loading.
            multiprocessing_context: If :code:`None`, the default multiprocessing context of your operating system will be used.
            generator: If not :code:`None`, this RNG will be used by RandomSampler to generate random indexes and multiprocessing to generate :code:`base_seed` for workers.
            prefetch_factor: Number of batches loaded in advance by each worker. 2 means there will be a total of 2 * num_workers batches prefetched across all workers. (default value depends on the set value for num_workers. If value of num_workers=0 default is None. Otherwise, if value of num_workers > 0 default is 2).
            persistent_workers: If :code:`True`, the data loader will not shut down the worker processes after a dataset has been consumed once. This allows to maintain the workers Dataset instances alive.
            pin_memory_device: The device to :code:`pin_memory` to if :code:`pin_memory` is :code:`True`.
            return_indices: Whether to append arrays of row and sample indices of the non-subset dataset to each batch.
                On a subset (see :meth:`subset_to`), index :meth:`to_full_dataset` with them, not the subset.
            transform: The transform to apply to each batch of data. The transform should take input matching the output of the dataset and can
                return anything that can be converted to a PyTorch tensor. In combination with indices, this allows you to combine arbitrary
                row- and sample-specific data with dataset output on-the-fly.

                .. note::
                    Depending on how transforms are implemented, they can easily introduce a dataloading bottleneck. If you find
                    dataloading is slow, it's often a good idea to try disabling your transform to see if it's impacting throughput.
            mode: Dataloading strategy. :code:`None` (default) uses the standard PyTorch :class:`DataLoader <torch.utils.data.DataLoader>`
                over a map-style dataset. :code:`"buffered"` and :code:`"double_buffered"` use a prefetching producer that fills an
                in-memory buffer ahead of consumption to hide read latency; both are incompatible with :code:`num_workers > 0` since
                the loader is itself the concurrency strategy. :code:`"double_buffered"` serializes chunks into two fixed-size
                shared-memory slots, allowing a producer thread to fill one slot while the consumer drains the other. Only one iterator
                over a :code:`"double_buffered"` loader can be active at a time: starting a new one invalidates the previous one.
            buffer_bytes: Byte budget for the prefetched chunk output when :code:`mode` is :code:`"buffered"` or :code:`"double_buffered"`
                (it limits a chunk's output size, not total peak memory during reconstruction).
                For :code:`"double_buffered"` this is split across two shared-memory slots (:code:`buffer_bytes / 2` each). Defaults to 2 GiB.
            copy: Only used when :code:`mode="double_buffered"`. If :code:`True` (default), each batch owns its data. If :code:`False`,
                batches are zero-copy views into shared memory and are only valid until the next batch is yielded.
            heartbeat_seconds: Only used when :code:`mode="double_buffered"`. Seconds to wait per slot before checking that the producer is still alive.
            device: Device (e.g. :code:`"cuda"` or :code:`"cuda:0"`) to build variant-window tokens, flank tokens or
                SVAR3 haplotypes on. Defaults to the device set with :code:`VarWindowOpt(device=...)` (variant-windows
                output), :code:`VariantsOpt(device=...)` (variants output) or
                :code:`with_seqs(HapOpt(device=...))` (haplotypes output of an SVAR3 dataset), if any. With a device, the
                workers (or the main process when :code:`num_workers=0`) only build CPU :class:`WindowPayload` /
                :class:`HapPayload` objects, exactly as with :code:`deferred=True` (so a :code:`transform` receives
                payloads), and each batch's payloads are built on the device in the main process, yielding
                :class:`DeviceHaps` for haplotypes. Needs the :code:`gpu` extra (torch and triton) and :code:`mode=None`;
                window and flank-token builds also need the flat output format.

        Returns:
            A :class:`DataLoader <torch.utils.data.DataLoader>`, or a :code:`DeviceDataLoader` wrapping one when a device is
            in effect. The wrapper yields the same batches with every :class:`WindowPayload` or :class:`HapPayload` (the
            whole batch, or an element of a top-level tuple, list or dict) replaced by its device-built output;
            :code:`len()` and every other attribute are forwarded to the wrapped loader.

        Raises:
            ImportError: If ``device`` is given and the :code:`gpu` extra (torch and triton) is not installed.
            ValueError: If a device is given but the dataset outputs neither variant windows, variants with flank
                tokens, nor SVAR3 haplotypes; or :code:`mode` is :code:`"buffered"` or :code:`"double_buffered"`
                and a device or a deferred build (:class:`HapOpt <genvarloader.HapOpt>`,
                :class:`VariantsOpt <genvarloader.VariantsOpt>` or :class:`VarWindowOpt <genvarloader.VarWindowOpt>`)
                is in effect; or SVAR3 haplotypes with tracks are built on a device; or landmarks are set with an
                unsupported output (see :meth:`with_landmarks`). The buffered modes also raise it
                when a batch does not fit in the buffer or the :code:`sampler` yields batches of uneven size. This
                happens before the first batch of the affected epoch or, for the default sequential order, right away.
        """
        return self._make_dataloader(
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

    def _make_dataloader(
        self,
        *,
        return_indices: bool,
        transform: Callable | None,
        mode: Literal["buffered", "double_buffered"] | None,
        device: str | torch.device | None,
        pairs: Pairs | None = None,
        **kwargs: Any,
    ) -> td.DataLoader | DeviceDataLoader:
        """:meth:`to_dataloader`, over the whole grid or only over ``pairs``.

        Args:
            return_indices: As :meth:`to_dataloader`'s, but with ``pairs`` one array of
                positions in them is appended.
            transform: As :meth:`to_dataloader`'s.
            mode: As :meth:`to_dataloader`'s.
            device: As :meth:`to_dataloader`'s.
            pairs: Region and sample indices to load. The sampler then yields positions
                in them.
            **kwargs: The other arguments of :meth:`to_dataloader`.
        """
        if self._landmarks is not None:
            self._check_landmarks()
        if self._alt_splice is not None:
            self._check_alt_splicing()
            if mode == "double_buffered":
                raise ValueError(
                    "with_alt_splicing does not support to_dataloader(mode='double_buffered')."
                    " Use mode=None or mode='buffered'."
                )
        if device is not None:
            from .._gpu._deps import _require_gpu_extra

            _require_gpu_extra()
        eff_device = device if device is not None else self._window_device()
        if mode is not None:
            if eff_device is not None or self._deferred_haps() is not None:
                from ._svar3_haps import Svar3Haps

                if (
                    isinstance(self._seqs, Svar3Haps)
                    and self._seqs_kind == "haplotypes"
                ):
                    raise ValueError(
                        f"mode={mode!r} does not support deferred or device haplotype"
                        " builds (with_seqs(HapOpt(deferred=True / device=...)) or"
                        " to_dataloader(device=...)). Use mode=None."
                    )
                raise ValueError(
                    f"mode={mode!r} does not support deferred or device window /"
                    " flank-token builds (VarWindowOpt(deferred=True / device=...),"
                    " VariantsOpt(deferred=True / device=...), or"
                    " to_dataloader(device=...)). Use mode=None."
                )
            # Buffered modes operate directly on the Dataset, not on a TorchDataset wrapper,
            # because they need access to _output_bytes_per_instance and raw indexing.
            return get_dataloader(
                dataset=self,
                mode=mode,
                return_indices=return_indices,
                transform=transform,
                pairs=pairs,
                **kwargs,
            )
        dataset = self
        gpu_ref = None
        if eff_device is not None:
            from .._gpu._reference import get_gpu_reference

            # Workers only build CPU payloads: no CUDA in worker processes.
            dataset = self._as_deferred()
            gpu_ref = get_gpu_reference(self._require_reference(), eff_device)
        loader = get_dataloader(
            dataset._torch_dataset(return_indices, transform, pairs), **kwargs
        )
        if gpu_ref is None:
            return loader
        from .._gpu._loader import DeviceDataLoader

        return DeviceDataLoader(loader, gpu_ref)

    def __getitem__(
        self, idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx]
    ) -> (
        Ragged[np.bytes_ | np.float32]
        | RaggedAnnotatedHaps
        | RaggedVariants
        | RaggedIntervals
        | NDArray[np.bytes_ | np.float32]
        | AnnotatedHaps
        | tuple[
            Ragged[np.bytes_ | np.float32]
            | RaggedAnnotatedHaps
            | RaggedVariants
            | RaggedIntervals
            | NDArray[np.bytes_ | np.float32]
            | AnnotatedHaps,
            ...,
        ]
    ):
        """Eagerly read the data for ``dataset[regions, samples]``.

        Args:
            idx: Region index, or ``(region, sample)`` indices (ints, slices,
                arrays or names).

        Returns:
            The active sequences and/or tracks; with a deferred or device build,
            a payload or device output instead (see :meth:`with_seqs` with a
            :class:`HapOpt <genvarloader.HapOpt>`, and :class:`VarWindowOpt <genvarloader.VarWindowOpt>`).
            With landmarks set, their positions come last (see :meth:`with_landmarks`).

        Raises:
            ValueError: If ``dummy_variant`` is set for an output other than
                ``"variants"`` / ``"variant-windows"``, or landmarks are set with an
                unsupported output (see :meth:`with_landmarks`).
            RuntimeError: If a device build is indexed inside a DataLoader worker.
        """
        # Thin facade: package state into a QueryView and hand off to the
        # query module's free functions, which carry the actual logic.
        if (
            isinstance(self._seqs, Haps)
            and self._seqs.dummy_variant is not None
            and self._seqs_kind not in ("variants", "variant-windows")
        ):
            raise ValueError(
                "dummy_variant is only valid for the 'variants' and "
                "'variant-windows' outputs; call with_seqs('variants') or "
                "with_seqs('variant-windows') (got output kind "
                f"{self._seqs_kind!r})."
            )
        if self._landmarks is not None:
            self._check_landmarks()
        if self._alt_splice is not None:
            self._check_alt_splicing()

        from ._query import QueryView, getitem

        device = self._window_device()
        if device is not None and TORCH_AVAILABLE and td.get_worker_info() is not None:
            raise RuntimeError(
                f"Indexing with a device window build (device={device!r}) is not"
                " allowed inside a DataLoader worker: workers must not use CUDA."
                " Set deferred=True (VarWindowOpt(deferred=True),"
                " VariantsOpt(deferred=True) or"
                " with_seqs(HapOpt(deferred=True))) for the worker and build on"
                " the device in the main process, or use"
                " Dataset.to_dataloader(device=...), which does this for you."
            )

        view = QueryView(
            idxer=self._idxer,
            sp_idxer=self._sp_idxer,
            full_regions=self._full_regions,
            rng=self._rng,
            recon=self._recon,
            output_length=self.output_length,
            jitter=self.jitter,
            deterministic=self.deterministic,
            rc_neg=self.rc_neg,
            flat_output=self.output_format == "flat",
            landmarks=self._landmarks,
            alt_splice=self._alt_splice,
        )
        if self.parallel == "auto":
            # Default policy: nothing to establish, so skip the scope entirely
            # and leave the hot path exactly as cheap as it was before #352.
            out = getitem(view, idx)
        else:
            # Set at read time, not when the setting was chosen: this is what carries
            # the policy into dataloader worker processes, which receive a pickled
            # copy of this dataset and re-enter here. A ContextVar set in the parent
            # would not survive a spawn.
            with parallel_policy(self.parallel):
                out = getitem(view, idx)
        if device is not None:
            out = self._payloads_to_device(out, device)
        return out

    def _require_reference(self) -> Reference:
        reference = self.reference
        if reference is None:
            raise ValueError("A device window build requires a reference genome.")
        return reference

    def _payloads_to_device(self, out: Any, device: str) -> Any:
        """Build every ``WindowPayload`` / ``HapPayload`` in ``out`` (one output or a tuple) on ``device``."""
        from .._gpu._hap_payload import HapPayload
        from .._gpu._payload import WindowPayload
        from .._gpu._reference import get_gpu_reference

        gpu_ref = get_gpu_reference(self._require_reference(), device)
        payloads = (WindowPayload, HapPayload)
        if isinstance(out, tuple):
            return tuple(
                o.to_device(gpu_ref) if isinstance(o, payloads) else o for o in out
            )
        return out.to_device(gpu_ref) if isinstance(out, payloads) else out


SEQ = TypeVar("SEQ", NDArray[np.bytes_], AnnotatedHaps, RaggedVariants)
MaybeSEQ = TypeVar("MaybeSEQ", None, NDArray[np.bytes_], AnnotatedHaps, RaggedVariants)
TRK = TypeVar("TRK", NDArray[np.float32], RaggedIntervals)
MaybeTRK = TypeVar("MaybeTRK", None, NDArray[np.float32], RaggedIntervals)

RSEQ = TypeVar("RSEQ", RaggedSeqs, RaggedAnnotatedHaps, RaggedVariants)
MaybeRSEQ = TypeVar("MaybeRSEQ", None, RaggedSeqs, RaggedAnnotatedHaps, RaggedVariants)
RTRK = TypeVar("RTRK", Ragged[np.float32], RaggedIntervals)
MaybeRTRK = TypeVar("MaybeRTRK", None, Ragged[np.float32], RaggedIntervals)


class ArrayDataset(Dataset, Generic[MaybeSEQ, MaybeTRK]):
    """Only for type checking purposes, you should never instantiate this class directly."""

    output_length: Literal["variable"] | int

    @overload
    def with_len(
        self: ArrayDataset[NDArray[np.bytes_], None],
        output_length: Literal["ragged"],
    ) -> RaggedDataset[RaggedSeqs, None]: ...
    @overload
    def with_len(
        self: ArrayDataset[AnnotatedHaps, None],
        output_length: Literal["ragged"],
    ) -> RaggedDataset[RaggedAnnotatedHaps, None]: ...
    @overload
    def with_len(
        self: ArrayDataset[None, NDArray[np.float32]],
        output_length: Literal["ragged"],
    ) -> RaggedDataset[None, Ragged[np.float32]]: ...
    @overload
    def with_len(
        self: ArrayDataset[NDArray[np.bytes_], NDArray[np.float32]],
        output_length: Literal["ragged"],
    ) -> RaggedDataset[RaggedSeqs, Ragged[np.float32]]: ...
    @overload
    def with_len(
        self: ArrayDataset[AnnotatedHaps, NDArray[np.float32]],
        output_length: Literal["ragged"],
    ) -> RaggedDataset[RaggedAnnotatedHaps, Ragged[np.float32]]: ...
    @overload
    def with_len(
        self,
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[NDArray[np.bytes_], MaybeTRK]: ...
    def with_len(
        self, output_length: Literal["ragged", "variable"] | int
    ) -> RaggedDataset[MaybeRSEQ, MaybeRTRK] | ArrayDataset[SEQ, MaybeTRK]:
        return super().with_len(output_length)

    @overload
    def with_seqs(self, kind: None) -> ArrayDataset[None, MaybeTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["reference", "haplotypes"] | HapOpt
    ) -> ArrayDataset[NDArray[np.bytes_], MaybeTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["annotated"]
    ) -> ArrayDataset[AnnotatedHaps, MaybeTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["variants"] | VariantsOpt
    ) -> ArrayDataset[RaggedVariants, MaybeTRK]: ...
    @overload
    def with_seqs(self, kind: VarWindowOpt) -> ArrayDataset[Any, MaybeTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["variant-windows"], window_opt: VarWindowOpt
    ) -> ArrayDataset[Any, MaybeTRK]: ...
    def with_seqs(
        self,
        kind: Literal[
            "reference", "haplotypes", "annotated", "variants", "variant-windows"
        ]
        | HapOpt
        | VariantsOpt
        | VarWindowOpt
        | None,
        window_opt: "VarWindowOpt | None" = None,
    ) -> ArrayDataset:
        return super().with_seqs(kind, window_opt)

    @overload
    def with_tracks(self, tracks: None = None, kind: None = None) -> Self: ...
    @overload
    def with_tracks(
        self, *, tracks: None = None, kind: Literal["tracks"]
    ) -> ArrayDataset[MaybeSEQ, NDArray[np.float32]]: ...
    @overload
    def with_tracks(
        self, *, tracks: None = None, kind: Literal["intervals"]
    ) -> ArrayDataset[MaybeSEQ, RaggedIntervals]: ...
    @overload
    def with_tracks(
        self,
        tracks: Literal[False],
        kind: Literal["tracks", "intervals"] | None = None,
    ) -> ArrayDataset[MaybeSEQ, None]: ...
    @overload
    def with_tracks(
        self, tracks: str | list[str], kind: None = None
    ) -> ArrayDataset[MaybeSEQ, MaybeTRK]: ...
    @overload
    def with_tracks(
        self, tracks: str | list[str], kind: Literal["tracks"]
    ) -> ArrayDataset[MaybeSEQ, NDArray[np.float32]]: ...
    @overload
    def with_tracks(
        self, tracks: str | list[str], kind: Literal["intervals"]
    ) -> ArrayDataset[MaybeSEQ, RaggedIntervals]: ...
    def with_tracks(
        self,
        tracks: str | list[str] | Literal[False] | None = None,
        kind: Literal["tracks", "intervals"] | None = None,
    ) -> ArrayDataset:
        return super().with_tracks(tracks, kind)

    @overload
    def __getitem__(
        self: ArrayDataset[SEQ, None],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> SEQ: ...
    @overload
    def __getitem__(
        self: ArrayDataset[None, NDArray[np.float32]],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> NDArray[np.float32]: ...
    @overload
    def __getitem__(
        self: ArrayDataset[SEQ, NDArray[np.float32]],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> tuple[SEQ, NDArray[np.float32]]: ...
    @overload
    def __getitem__(
        self: ArrayDataset[None, RaggedIntervals],
        idx: Idx | tuple[Idx] | tuple[Idx, Idx | str | Sequence[str]],
    ) -> RaggedIntervals: ...
    @overload
    def __getitem__(
        self: ArrayDataset[SEQ, RaggedIntervals],
        idx: Idx | tuple[Idx] | tuple[Idx, Idx | str | Sequence[str]],
    ) -> tuple[SEQ, RaggedIntervals]: ...
    @overload
    def __getitem__(
        self: ArrayDataset[SEQ, MaybeTRK],
        idx: Idx | tuple[Idx] | tuple[Idx, Idx | str | Sequence[str]],
    ) -> SEQ | tuple[SEQ, NDArray[np.float32]]: ...
    @overload
    def __getitem__(
        self: ArrayDataset[MaybeSEQ, NDArray[np.float32]],
        idx: Idx | tuple[Idx] | tuple[Idx, Idx | str | Sequence[str]],
    ) -> NDArray[np.float32] | tuple[SEQ, NDArray[np.float32]]: ...
    @overload
    def __getitem__(
        self: ArrayDataset[MaybeSEQ, RaggedIntervals],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> RaggedIntervals | tuple[SEQ, RaggedIntervals]: ...
    @overload
    def __getitem__(
        self: ArrayDataset[MaybeSEQ, MaybeTRK],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> SEQ | NDArray[np.float32] | tuple[SEQ, NDArray[np.float32]]: ...
    def __getitem__(
        self, idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx]
    ) -> SEQ | TRK | tuple[SEQ, TRK]:
        return super().__getitem__(idx)  # type: ignore[bad-return]  # base Dataset returns broad union; SEQ/TRK typevars narrow at use sites


class RaggedDataset(Dataset, Generic[MaybeRSEQ, MaybeRTRK]):
    """Only for type checking purposes, you should never instantiate this class directly."""

    output_length: Literal["ragged"]

    @overload
    def with_len(
        self: RaggedDataset[RaggedSeqs, None],
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[NDArray[np.bytes_], None]: ...
    @overload
    def with_len(
        self: RaggedDataset[RaggedAnnotatedHaps, None],
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[AnnotatedHaps, None]: ...
    @overload
    def with_len(
        self: RaggedDataset[None, Ragged[np.float32]],
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[None, NDArray[np.float32]]: ...
    @overload
    def with_len(
        self: RaggedDataset[None, MaybeRTRK],
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[None, MaybeTRK]: ...
    @overload
    def with_len(
        self: RaggedDataset[RaggedSeqs, Ragged[np.float32]],
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[NDArray[np.bytes_], NDArray[np.float32]]: ...
    @overload
    def with_len(
        self: RaggedDataset[RaggedAnnotatedHaps, Ragged[np.float32]],
        output_length: Literal["variable"] | int,
    ) -> ArrayDataset[AnnotatedHaps, NDArray[np.float32]]: ...
    @overload
    def with_len(
        self,
        output_length: Literal["ragged"],
    ) -> RaggedDataset[MaybeRSEQ, MaybeRTRK]: ...
    def with_len(
        self, output_length: Literal["ragged", "variable"] | int
    ) -> RaggedDataset[MaybeRSEQ, MaybeRTRK] | ArrayDataset[MaybeSEQ, MaybeTRK]:
        return super().with_len(output_length)

    @overload
    def with_seqs(self, kind: None) -> RaggedDataset[None, MaybeRTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["reference", "haplotypes"] | HapOpt
    ) -> RaggedDataset[RaggedSeqs, MaybeRTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["annotated"]
    ) -> RaggedDataset[RaggedAnnotatedHaps, MaybeRTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["variants"] | VariantsOpt
    ) -> RaggedDataset[RaggedVariants, MaybeRTRK]: ...
    @overload
    def with_seqs(self, kind: VarWindowOpt) -> RaggedDataset[Any, MaybeRTRK]: ...
    @overload
    def with_seqs(
        self, kind: Literal["variant-windows"], window_opt: VarWindowOpt
    ) -> RaggedDataset[Any, MaybeRTRK]: ...
    def with_seqs(
        self,
        kind: Literal[
            "reference", "haplotypes", "annotated", "variants", "variant-windows"
        ]
        | HapOpt
        | VariantsOpt
        | VarWindowOpt
        | None,
        window_opt: "VarWindowOpt | None" = None,
    ) -> RaggedDataset:
        return super().with_seqs(kind, window_opt)

    @overload
    def with_tracks(self, tracks: None = None, kind: None = None) -> Self: ...
    @overload
    def with_tracks(
        self, *, tracks: None = None, kind: Literal["tracks"]
    ) -> RaggedDataset[MaybeRSEQ, RaggedTracks]: ...
    @overload
    def with_tracks(
        self, *, tracks: None = None, kind: Literal["intervals"]
    ) -> RaggedDataset[MaybeRSEQ, RaggedIntervals]: ...
    @overload
    def with_tracks(
        self,
        tracks: Literal[False],
        kind: Literal["tracks", "intervals"] | None = None,
    ) -> RaggedDataset[MaybeRSEQ, None]: ...
    @overload
    def with_tracks(
        self, tracks: str | list[str], kind: None = None
    ) -> RaggedDataset[MaybeRSEQ, MaybeRTRK]: ...
    @overload
    def with_tracks(
        self, tracks: str | list[str], kind: Literal["tracks"]
    ) -> RaggedDataset[MaybeRSEQ, RaggedTracks]: ...
    @overload
    def with_tracks(
        self, tracks: str | list[str], kind: Literal["intervals"]
    ) -> RaggedDataset[MaybeRSEQ, RaggedIntervals]: ...
    def with_tracks(
        self,
        tracks: str | list[str] | Literal[False] | None = None,
        kind: Literal["tracks", "intervals"] | None = None,
    ) -> RaggedDataset:
        return super().with_tracks(tracks, kind)

    @overload
    def __getitem__(
        self: RaggedDataset[None, None],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> NoReturn: ...
    @overload
    def __getitem__(
        self: RaggedDataset[RSEQ, None],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> RSEQ: ...
    @overload
    def __getitem__(
        self: RaggedDataset[None, Ragged[np.float32]],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> Ragged[np.float32]: ...
    @overload
    def __getitem__(
        self: RaggedDataset[RSEQ, Ragged[np.float32]],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> tuple[RSEQ, Ragged[np.float32]]: ...
    @overload
    def __getitem__(
        self: RaggedDataset[None, RaggedIntervals],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> RaggedIntervals: ...
    @overload
    def __getitem__(
        self: RaggedDataset[RSEQ, RaggedIntervals],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> tuple[RSEQ, RaggedIntervals]: ...
    @overload
    def __getitem__(
        self: RaggedDataset[RSEQ, MaybeRTRK],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> RSEQ | tuple[RSEQ, Ragged[np.float32]]: ...
    @overload
    def __getitem__(
        self: RaggedDataset[MaybeRSEQ, Ragged[np.float32]],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> Ragged[np.float32] | tuple[RSEQ, Ragged[np.float32]]: ...
    @overload
    def __getitem__(
        self: RaggedDataset[MaybeRSEQ, RaggedIntervals],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> RaggedIntervals | tuple[RSEQ, RaggedIntervals]: ...
    @overload
    def __getitem__(
        self: RaggedDataset[MaybeRSEQ, MaybeRTRK],
        idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx],
    ) -> RSEQ | Ragged[np.float32] | tuple[RSEQ, Ragged[np.float32]]: ...
    def __getitem__(
        self, idx: StrIdx | tuple[StrIdx] | tuple[StrIdx, StrIdx]
    ) -> RSEQ | RTRK | tuple[RSEQ, RTRK]:
        return super().__getitem__(idx)  # type: ignore[bad-return]  # base Dataset returns broad union; RSEQ/RTRK typevars narrow at use sites
