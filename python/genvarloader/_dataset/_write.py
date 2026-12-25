import errno
from dataclasses import dataclass
import gc
import os
import json
import shutil
import warnings
from contextlib import ExitStack
from collections.abc import Callable, Iterator, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .._bigwig import BigWigs
    from .._table import Table
    from .._types import IntervalTrack, MultiTrackSource
    from .._ragged import RaggedIntervals
    from ._impl import Dataset
    from genoray import SparseVar3
    from ..genvarloader import Svar3Store

import numpy as np
import polars as pl
import seqpro as sp
from genoray import PGEN, VCF, SparseVar, SparseVar2
from genoray import exprs as _gexprs
from genoray._io import atomic_write_path
from genoray._svar import dense2sparse
from genoray._svar._convert import _dense2sparse_with_length
from genoray._svar2_batch import MAX_END_SHIFT
from genoray._types import V_IDX_TYPE
from genoray._contigs import ContigNormalizer
from genoray._utils import format_memory, parse_memory
from hirola import HashTable
from joblib import Parallel, delayed
from loguru import logger
from natsort import natsorted
from numpy.typing import NDArray
from pydantic import BaseModel
from pydantic_extra_types.semantic_version import SemanticVersion
import numpy.ma as ma
from seqpro.rag import Ragged, concatenate as rag_concatenate
from tqdm.auto import tqdm

from .._atomic import atomic_dir
from .._fasta_cache import Fingerprint
from .._ragged import INTERVAL_DTYPE  # noqa: F401  # kept for the migration reader import
from .._utils import lengths_to_offsets, normalize_contig_name
from .._variants._utils import path_is_pgen, path_is_vcf
from ._indexing import s2i
from ._svar2_link import Svar2Link
from ._track_codec import encode_track_dir
from ._svar2_ranges import ENTRY_DTYPE, _SparseWriter
from ._svar3_link import Svar3Link, make_svar3_link
from ._svar_link import SvarLink
from ._utils import bed_to_regions, regions_to_bed


DATASET_FORMAT_VERSION = SemanticVersion.parse("3.1.0")
"""On-disk layout version for a gvl.write dataset directory. Bump MAJOR when older
genvarloader can no longer read what new code writes (3.0: compact track encoding,
see ``_track_codec``). 3.1 adds per-haplotype tracks under ``hap_intervals/``, which
3.0 readers ignore (they scan only ``intervals/`` and ``annot_intervals/``)."""

_TRACK_KIND_DIRS = ("intervals", "annot_intervals", "hap_intervals")
"""Dataset subdirectories of per-sample, annotation and per-haplotype tracks."""

MIN_READABLE_FORMAT_MAJOR = 2
"""Oldest format major this genvarloader still reads without migration (format 2
tracks are the legacy uncompressed layout, read as-is)."""


def _vcf_has_info_af(variants: VCF) -> bool:
    """True iff the VCF header declares an INFO/AF field (Wave B PR-B2, #317/#319)."""
    return bool(variants._declared_info_fields(("AF",)))


def _attach_af_column(variants: VCF) -> None:
    """Attach a POS-aligned ``AF`` column onto the just-written ``.gvi`` index.

    Wave B PR-B2, #317/#319 -- lets a written VCF-sourced ``Dataset`` AF-filter
    like the streaming path.

    Deliberately does NOT use ``VCF._write_gvi_index(info=["AF"])`` -- as of
    ``genoray>=3.0.0,<4`` that silently drops the requested INFO column.
    ``_write_gvi_index``'s general ``info=`` parameter flows into
    ``get_record_info(fields=[...], info=[...])``, which chains
    ``.rename(str.upper)`` before collecting; polars' projection pushdown
    through that rename calls the io-source builder with a ``columns`` set
    that no longer contains the (lowercase) ``"info"`` sentinel the builder
    case-sensitively checks for, so the builder resets ``info_fields=[]`` and
    the column never materializes. Confirmed by direct reproduction: a bare
    ``get_record_info(fields=["CHROM", "POS", "REF", "ALT"], info=["AF"])``
    omits AF/INFO from its schema entirely (both lazy and eager), while
    ``VCF._fetch_info_cols`` (genoray's own internal helper for SVLEN/END/
    IMPRECISE, which reads with no subsequent rename) returns it correctly.
    This helper uses ``_fetch_info_cols`` directly and attaches the result
    onto the base index ourselves, mirroring how genoray's own SV-field
    handling in ``_write_gvi_index`` works around the same defect -- including
    its ``List`` -> scalar coercion (``pl.col(col).list.first()``) for
    ``Number=A`` INFO fields.

    TODO(#317/#319): drop this workaround once genoray fixes the
    ``get_record_info`` INFO-pushdown bug -- filed as
    https://github.com/d-laub/genoray/issues/139.

    Only ever called with ``info=None`` already passed to
    ``_write_gvi_index`` (i.e. this attaches AF as a follow-up step, never
    concurrently with genoray's own broken ``info=`` path).
    """
    idx_path = variants._index_path()
    base = pl.read_ipc(idx_path)
    af = variants._fetch_info_cols(["AF"]).collect()
    if isinstance(af.schema["AF"], pl.List):
        # INFO/AF comes back as List(Float): `Number=A` (one per ALT) or `Number=.`
        # (arbitrary). gvl's written variant table takes the first ALT per record
        # (`_canonicalize_variant_table`'s `.list.first()`), so a properly bi-allelic
        # record has exactly one AF value and `.list.first()` is lossless/aligned.
        # A record with MORE than one AF value has an ambiguous ALT->AF mapping (e.g.
        # a `bcftools norm -m` split that left `Number=.` AF un-subset, so a bi-allelic
        # `G>A` record still carries the whole `AF=0.333,0.667` list). We cannot know
        # which value the kept ALT maps to, so we DECLINE to cache AF (rather than
        # guess or raise): the write still succeeds unchanged, and AF filtering on this
        # dataset raises the usual "AF not cached" guard. Normalize so each record
        # carries a single per-ALT AF (`bcftools norm -m -any`) to enable AF filtering.
        if af["AF"].list.len().max() > 1:
            logger.warning(
                "VCF INFO/AF carries multiple values for at least one record "
                "(ambiguous ALT->AF mapping, e.g. an un-subset Number=. field after "
                "`bcftools norm -m`); NOT caching AF. AF filtering on this dataset "
                "will raise until the VCF is normalized so each record has a single AF."
            )
            return
        af = af.with_columns(pl.col("AF").list.first())
    if base.height != af.height or not base["POS"].equals(af["POS"]):
        raise ValueError(
            "Row count or order mismatch between the .gvi index and the "
            "fetched AF column; refusing to attach a misaligned AF column. "
            "This should not happen -- please report it as a genvarloader bug."
        )
    base = base.with_columns(af["AF"])
    with atomic_write_path(idx_path) as tmp:
        base.write_ipc(tmp, compression="zstd")


def _check_dataset_format_version(meta: "Metadata", path: Path) -> None:
    """Validate a dataset's on-disk format version against the supported major.

    Pre-versioning datasets (``format_version is None``) and any older major are
    treated as needing migration. A newer major means the reader is too old.
    """
    fv = meta.format_version
    current = DATASET_FORMAT_VERSION
    if fv is None or fv.major < MIN_READABLE_FORMAT_MAJOR:
        raise ValueError(
            f"Dataset at {path} uses format version {fv} but this genvarloader "
            f"expects {current}. Run `genvarloader.migrate({str(path)!r})` to "
            f"upgrade it in place."
        )
    if fv.major > current.major:
        raise ValueError(
            f"Dataset at {path} was written by a newer genvarloader (format "
            f"version {fv} > supported {current}). Upgrade genvarloader."
        )


def _run_jobs(jobs: "list[Callable[[int], None]]", max_mem: int) -> None:
    """Run track/annot writer jobs, each called with a per-job max_mem budget.

    0/1 real jobs run inline; otherwise jobs run concurrently on the loky
    backend with the budget divided evenly so total peak stays under max_mem.
    None entries in *jobs* are silently filtered out.
    """
    jobs = [j for j in jobs if j is not None]
    if len(jobs) <= 1:
        for j in jobs:
            j(max_mem)
        return
    per = max(max_mem // len(jobs), 1)
    Parallel(n_jobs=len(jobs), backend="loky")(delayed(j)(per) for j in jobs)


class Metadata(BaseModel, arbitrary_types_allowed=True):
    samples: list[str]
    contigs: list[str]
    n_regions: int
    ploidy: int | None = None
    max_jitter: int = 0
    version: SemanticVersion | None = None
    format_version: SemanticVersion | None = None
    svar_link: SvarLink | None = None
    svar2_link: Svar2Link | None = None
    svar3_link: Svar3Link | None = None
    variants_fingerprint: "Fingerprint | None" = None

    @property
    def n_samples(self) -> int:
        return len(self.samples)


def write(
    path: str | Path,
    bed: str | Path | pl.DataFrame,
    variants: "str | Path | VCF | PGEN | SparseVar | SparseVar2 | SparseVar3 | None" = None,
    tracks: "IntervalTrack | MultiTrackSource | Sequence[IntervalTrack | MultiTrackSource] | None" = None,
    annot_tracks: "dict[str, str | Path | pl.DataFrame | pl.LazyFrame] | None" = None,
    samples: list[str] | None = None,
    max_jitter: int | None = None,
    overwrite: bool = False,
    max_mem: int | str = "4g",
    extend_to_length: bool = True,
):
    """Write a GVL dataset.

    Args:
        path: Path to write the dataset to.
        bed: :func:`BED-like <genvarloader.read_bedlike()>` file or DataFrame of regions satisfying the BED3+ specification.
            Specifically, it must have columns 'chrom', 'chromStart', and 'chromEnd'. If 'strand' is present, its values must be either '+' or '-'.
            Negative stranded regions will be reverse complemented during sequence and/or track reconstruction.
        variants: A :code:`genoray` VCF or PGEN instance (:code:`genoray` is a GVL dependency so it will be import-able). All variants must be
            left-aligned, bi-allelic, and atomized. Multi-allelic variants can be included by splitting
            them into bi-allelic half-calls. For VCFs, the `bcftools norm <https://samtools.github.io/bcftools/bcftools.html#norm>`_
            command can do all of this normalization. Likewise, see the `PLINK2 documentation <https://www.cog-genomics.org/plink/2.0>`_
            for PGEN files. Commands of interest include :code:`--make-bpgen` for splitting variants,
            :code:`--normalize` for left-aligning and atomizing overlapping variants, and :code:`--ref-from-fa` for REF allele correction.
            A path to a pre-built genoray sparse store is also accepted: a ``.svar``, ``.svar2`` or ``.svar3`` directory (or the matching
            :code:`SparseVar`, :code:`SparseVar2` or :code:`SparseVar3` instance). A ``.svar3`` source supports haplotype output only (see
            the write guide) and must not be appended to after this call.
        tracks: An :class:`IntervalTrack` (e.g. :class:`BigWigs`, :class:`Table`), a
            :class:`FigWigs` (one source of several tracks), or a sequence of them. Every
            track name must be unique across all sources (a :class:`FigWigs` contributes
            each of its ``names`` and ``hap_names``); each track is written to
            ``<path>/intervals/<name>/``, and each per-haplotype track (``FigWigs(haps=...)``)
            to ``<path>/hap_intervals/<name>/``. Per-haplotype tracks need ``variants`` of
            the same ploidy (a :class:`ValueError` is raised otherwise).
        annot_tracks: Sample-independent annotation tracks, as a mapping of track name to source.
            Each source is a path to an interval table, a path to a bigWig, or a polars
            DataFrame/LazyFrame interpreted as a BED-like interval table (columns ``chrom``,
            ``chromStart``, ``chromEnd``, ``score``). Table/DataFrame sources are served by
            the Rust COITrees overlap backend. Written to ``<path>/annot_intervals/<name>/``.
        samples: Samples to include in the dataset. Defaults to every sample available
            across all variant file(s) and tracks. Either way the dataset's sample order
            is the **lexicographic** sort of the selection, which is not the numeric sort
            a phenotype table usually carries (``"1000"`` sorts before ``"999"``). Align
            downstream tables to :attr:`Dataset.samples <genvarloader.Dataset.samples>`
            by name, never by position.
        max_jitter: Maximum jitter to add to the regions
        overwrite: Whether to overwrite an existing dataset
        max_mem: Approximate maximum total memory to use, including the genoray variant
            index. The reader's index is loaded eagerly at the start of
            :func:`write` (for :class:`~genoray.VCF` and :class:`~genoray.PGEN`)
            so that :attr:`~genoray.VCF.nbytes` reflects its true size; that value
            is subtracted from ``max_mem`` to determine the budget available for
            genotype chunking. A :class:`ValueError` is raised if the remaining
            budget is too small to fit even a single variant chunk. Otherwise
            ``max_mem`` is a soft limit on overall usage and may be exceeded by
            a small amount.
            For a ``.svar2`` variant source this also bounds the genotype
            range-cache write: ranges are produced in per-sample chunks sized to
            fit the budget rather than a whole contig at once. The cache itself is
            **outside** this budget: it stores 28 bytes per ``(region, sample,
            ploid)`` window that holds a variant, so it scales with variants
            observed inside regions rather than with ``regions x samples`` -- the
            All of Us chr22 grid (3,734 regions x 535,662 diploid samples) is
            ~504 MB, not the ~128 GB a dense cache of that shape would need.
            ``max_mem`` does **not** bound the per-contig accumulator that builds
            this cache: it peaks at roughly 60 bytes per entry on the largest
            contig, live alongside the per-chunk blocks genoray streams.
            :func:`write` logs realized fill after the first contig and projects
            the final size from it, warning when the filesystem reports too
            little free space.
        extend_to_length: Whether to continue reading/writing variants until all haplotypes have a length at least as long as the intervals in `bed`.
            Otherwise, deletions can cause the length of haplotypes to be less than the intervals in `bed`. This can be disabled if having
            haplotypes shorter than the intervals is acceptable, in which case they will be padded with reference bases when appropriate.
            Disabling this also reduces the amount of data read/written and is faster to run.
            Must be ``True`` for a ``.svar3`` variant source (a :class:`ValueError` is raised otherwise).

    Notes:
        The dataset directory is built atomically: all data is written to a private sibling
        temp directory and published via :func:`os.replace`. A best-effort ``filelock``
        prevents redundant parallel rebuilds, but correctness relies on the atomic rename —
        the lock is advisory only.

        Out of scope: ``genoray`` ``.gvi`` index files and ``pysam`` ``.fai``/``.gzi`` index
        files are created by those libraries and are not covered by gvl's atomic/locked
        creation. Concurrent jobs that trigger index creation for those files depend on the
        upstream libraries' behavior.
    """
    # ignore polars warning about os.fork which is caused by using joblib's loky backend
    warnings.simplefilter("ignore", RuntimeWarning)
    try:
        if variants is None and tracks is None and annot_tracks is None:
            raise ValueError(
                "At least one of `variants`, `tracks`, or `annot_tracks` must be provided."
            )

        if tracks is not None and not isinstance(tracks, (list, tuple)):
            tracks = [tracks]
        elif tracks is not None:
            tracks = list(tracks)

        if tracks is not None or annot_tracks is not None:
            names = [n for t in tracks or [] for n in _source_names(t)] + list(
                annot_tracks or {}
            )
            if len(set(names)) != len(names):
                raise ValueError(
                    f"Duplicate track names: {names}. Each track must have a unique `name`."
                )
        if tracks is not None:
            if variants is None:
                _check_hap_ploidy(tracks, None)

        logger.info(f"Writing dataset to {path}")

        max_mem = parse_memory(max_mem)

        metadata: dict[str, Any] = {
            "version": SemanticVersion.parse(version("genvarloader")),
            "format_version": DATASET_FORMAT_VERSION,
        }
        dest = Path(path)
        with atomic_dir(dest, overwrite=overwrite) as path:
            if isinstance(bed, (str, Path)):
                bed = sp.bed.read(bed)

            gvl_bed, contigs, input_to_sorted_idx_map = _prep_bed(bed, max_jitter)
            bed.with_columns(r_idx_map=pl.Series(input_to_sorted_idx_map)).write_ipc(
                path / "input_regions.arrow"
            )
            metadata["contigs"] = contigs
            if max_jitter is not None:
                metadata["max_jitter"] = max_jitter

            available_samples: set[str] | None = None
            if variants is not None:
                if isinstance(variants, (str, Path)):
                    variants = Path(variants)
                    if path_is_pgen(variants):
                        if variants.suffix == "":
                            variants = variants.with_suffix(".pgen")
                        variants = PGEN(variants)
                    elif path_is_vcf(variants):
                        variants = VCF(variants)
                    elif variants.is_dir() and variants.suffix == ".svar":
                        variants = SparseVar(variants)
                    elif variants.is_dir() and variants.suffix == ".svar2":
                        variants = SparseVar2(variants)
                    elif variants.is_dir() and variants.suffix == ".svar3":
                        variants = _Svar3Source.open(variants)
                    else:
                        raise ValueError(
                            f"File {variants} has an unrecognized file extension. Please provide either a VCF or PGEN file.`"
                        )

                elif _is_svar3(variants):
                    # Read a SparseVar3 instance through gvl's own Rust store
                    # handle, like a path, so both share one code path.
                    variants = _Svar3Source.open(Path(variants.path))

                if available_samples is None:
                    available_samples = set(variants.available_samples)

                if tracks is not None:
                    _check_hap_ploidy(tracks, variants.ploidy)

                # Eagerly load the variant index so max_mem accounting is honest.
                # VCF and PGEN both support lazy-index construction; without this,
                # variants.nbytes returns 0 and the budget overcounts memory.
                if isinstance(variants, VCF):
                    if variants._index is None:
                        if not variants._valid_index():
                            logger.info("VCF genoray index is invalid, writing")
                            variants._write_gvi_index()
                            # Cache INFO/AF into the .gvi at index-BUILD time (Wave B
                            # PR-B2, #317/#319) so a written VCF-sourced Dataset can
                            # AF-filter like the streaming path. If a *valid* index
                            # already exists without AF, it is not rewritten here --
                            # AF filtering then hits the "no cached AF" guard, which
                            # is an accepted limitation.
                            if _vcf_has_info_af(variants):
                                _attach_af_column(variants)
                        variants._load_index()
                elif isinstance(variants, PGEN):
                    variants._init_index()

            if tracks is not None:
                unavail = []
                for tr in tracks:
                    if unavailable_contigs := set(contigs) - {
                        normalize_contig_name(c, contigs) for c in tr.contigs
                    }:
                        unavail.append(unavailable_contigs)
                    if available_samples is None:
                        available_samples = set(tr.samples)
                    else:
                        available_samples.intersection_update(tr.samples)
                if unavail:
                    logger.warning(
                        f"Contigs in queries {set().union(*unavail)} are not found in one or more tracks."
                    )

            if available_samples is None:
                raise ValueError(
                    "No samples available across all variant file(s) and/or tracks."
                )

            if samples is None:
                samples = list(available_samples)
            elif missing := (set(samples) - available_samples):
                raise ValueError(f"Samples {missing} not found in variants or tracks.")

            samples.sort()

            if len(samples) == 0:
                raise ValueError(
                    "No samples remain after intersecting variant samples with track"
                    " samples. Check that sample IDs match across variants and tracks."
                )

            logger.info(f"Using {len(samples)} samples.")
            metadata["samples"] = samples
            metadata["n_regions"] = gvl_bed.height

            if variants is not None:
                logger.info("Writing genotypes.")

                effective_max_mem = max_mem
                if isinstance(variants, (VCF, PGEN)):
                    idx_bytes = variants.nbytes
                    effective_max_mem = max_mem - idx_bytes
                    logger.info(
                        f"Variant reader resident size: {format_memory(idx_bytes)}; "
                        f"max_mem budget: {format_memory(max_mem)}; "
                        f"available for chunking: {format_memory(max(effective_max_mem, 0))}"
                    )
                    if isinstance(variants, VCF):
                        bytes_per_var = (
                            variants.n_samples * variants.ploidy
                        )  # Genos8: 1 byte
                    else:
                        bytes_per_var = (
                            variants.n_samples * variants.ploidy * 4
                        )  # int32

                    if effective_max_mem < bytes_per_var:
                        raise ValueError(
                            f"max_mem ({format_memory(max_mem)}) is too small: the variant "
                            f"index alone consumes {format_memory(idx_bytes)}, leaving "
                            f"{format_memory(max(effective_max_mem, 0))} for chunking, but "
                            f"at least {format_memory(bytes_per_var)} is needed per variant. "
                            f"Increase max_mem."
                        )

                if isinstance(variants, VCF):
                    variants.set_samples(samples)
                    gvl_bed = _write_from_vcf(
                        path, gvl_bed, variants, effective_max_mem, extend_to_length
                    )
                elif isinstance(variants, PGEN):
                    variants.set_samples(samples)
                    gvl_bed = _write_from_pgen(
                        path, gvl_bed, variants, effective_max_mem, extend_to_length
                    )
                elif isinstance(variants, SparseVar):
                    gvl_bed, _svar_link = _write_from_svar(
                        path, gvl_bed, variants, samples, extend_to_length
                    )
                    metadata["svar_link"] = _svar_link
                elif isinstance(variants, SparseVar2):
                    gvl_bed, _svar2_link = _write_from_svar2(
                        path,
                        gvl_bed,
                        variants,
                        samples,
                        extend_to_length,
                        effective_max_mem,
                    )
                    metadata["svar2_link"] = _svar2_link
                elif isinstance(variants, _Svar3Source):
                    gvl_bed, _svar3_link = _write_from_svar3(
                        path, gvl_bed, variants, samples, extend_to_length
                    )
                    metadata["svar3_link"] = _svar3_link
                metadata["ploidy"] = variants.ploidy
                # free memory
                del variants
                gc.collect()

            _write_regions(path, gvl_bed, contigs)

            jobs: list[Callable[[int], None]] = []
            if tracks is not None:
                _tracks = list(tracks)
                _bed = gvl_bed

                def _tracks_job(
                    mm: int, _tracks: list = _tracks, _bed: pl.DataFrame = _bed
                ) -> None:
                    for tr in _tracks:
                        _write_source(path, tr, _bed, samples, mm, atomic=False)

                jobs.append(_tracks_job)

            if annot_tracks is not None:
                annot_bed = regions_to_bed(
                    np.load(path / "regions.npy"), contigs
                ).select("chrom", "chromStart", "chromEnd")
                _annots = dict(annot_tracks)

                def _annot_job(
                    mm: int, _annots: dict = _annots, _bed: pl.DataFrame = annot_bed
                ) -> None:
                    for name, source in _annots.items():
                        _write_annot_track(
                            path / "annot_intervals" / name, _bed, source, mm
                        )

                jobs.append(_annot_job)

            if jobs:
                logger.info(f"Writing {len(jobs)} track categor(ies).")
                _run_jobs(jobs, max_mem)

            _metadata = Metadata(**metadata)
            with open(path / "metadata.json", "w") as f:
                f.write(_metadata.model_dump_json())

        logger.info("Finished writing.")
    finally:
        warnings.simplefilter("default")


def update(
    dataset: "str | Path | Dataset",
    tracks: "IntervalTrack | MultiTrackSource | Sequence[IntervalTrack | MultiTrackSource] | None" = None,
    annot_tracks: "dict[str, str | Path | pl.DataFrame | pl.LazyFrame] | None" = None,
    *,
    overwrite: bool = False,
    max_mem: int | str = "4g",
) -> None:
    """Add tracks to an existing on-disk GVL dataset, analogous to :func:`write`.

    Args:
        dataset: Path to a dataset directory, or an opened :class:`Dataset` (its ``.path`` is used).
            A live dataset can be read while it is being updated; it will not observe the new
            track until reopened.
        tracks: Per-sample :class:`IntervalTrack` source(s) (:class:`BigWigs`, :class:`Table`)
            and/or :class:`FigWigs` sources, each track written to
            ``<path>/intervals/<name>/`` (a :class:`FigWigs` writes one directory per name in
            its ``names``, and one per name in its ``hap_names`` under
            ``<path>/hap_intervals/``). A source's sample set must match the dataset's
            exactly (no missing, no extra); samples are reordered to the dataset order
            automatically. Per-haplotype tracks need the dataset's genotypes to have the
            same ploidy; adding one stamps format version 3.1.
        annot_tracks: Sample-independent sources, identical to :func:`write`'s ``annot_tracks``, written
            to ``<path>/annot_intervals/<name>/``.
        overwrite: Replace a track of the same name if present; otherwise adding a duplicate name
            raises ``FileExistsError``.
        max_mem: Approximate memory budget, divided across concurrently-running categories.

    Raises:
        ValueError: before anything is written, if a new name already exists as another
            kind of track (per-sample, annotation or per-haplotype), or a per-haplotype
            track's ploidy does not match the dataset's.
    """
    warnings.simplefilter("ignore", RuntimeWarning)
    try:
        from .._types import is_multi_track
        from ._impl import Dataset

        path = Path(dataset.path if isinstance(dataset, Dataset) else dataset)
        if not (path / "metadata.json").exists():
            raise FileNotFoundError(f"{path} is not a GVL dataset (no metadata.json).")

        if tracks is None and annot_tracks is None:
            raise ValueError(
                "At least one of `tracks` or `annot_tracks` must be provided."
            )

        meta = Metadata.model_validate_json((path / "metadata.json").read_text())
        _check_dataset_format_version(meta, path)
        contigs = meta.contigs
        ds_samples = meta.samples
        max_mem_b = parse_memory(max_mem)

        if tracks is not None and not isinstance(tracks, (list, tuple)):
            tracks = [tracks]
        _tracks = list(tracks) if tracks is not None else []

        names = [n for tr in _tracks for n in _source_names(tr)] + list(
            annot_tracks or {}
        )
        if len(set(names)) != len(names):
            raise ValueError(
                f"Duplicate track names: {names}. Each track must have a unique `name`."
            )

        # validate strict sample-set agreement for per-sample tracks
        for tr in _tracks:
            if set(tr.samples) != set(ds_samples):
                missing = set(ds_samples) - set(tr.samples)
                extra = set(tr.samples) - set(ds_samples)
                raise ValueError(
                    f"Track {', '.join(_source_names(tr))!r} samples must exactly match"
                    " the dataset's. "
                    f"missing={missing or '{}'} extra={extra or '{}'}"
                )

        _check_hap_ploidy(_tracks, meta.ploidy)

        # a name is one kind of track: refuse one that exists under another kind's dir
        new_kind = {
            n: d.parent.name
            for tr in _tracks
            for n, d in _source_dirs(path, tr).items()
        } | {n: "annot_intervals" for n in (annot_tracks or {})}
        clashes = [
            f"{n!r} ({kind}/) already exists as {other}/{n}"
            for n, kind in new_kind.items()
            for other in _TRACK_KIND_DIRS
            if other != kind and (path / other / n).is_dir()
        ]
        if clashes:
            raise ValueError(
                "track names must be unique across per-sample, annotation and"
                f" per-haplotype tracks: {'; '.join(clashes)}."
            )
        wrote_hap = any(is_multi_track(tr) and tr.hap_names for tr in _tracks)

        bed = regions_to_bed(np.load(path / "regions.npy"), contigs)
        sample_bed = bed.select("chrom", "chromStart", "chromEnd")
        annot_bed = sample_bed

        jobs: list[Callable[[int], None]] = []

        if _tracks:
            _tr = _tracks

            def _tracks_job(
                mm: int, _tr: list = _tr, _bed: pl.DataFrame = sample_bed
            ) -> None:
                for tr in _tr:
                    _write_source(
                        path,
                        tr,
                        _bed,
                        ds_samples,
                        mm,
                        atomic=True,
                        overwrite=overwrite,
                    )

            jobs.append(_tracks_job)

        if annot_tracks is not None:
            (path / "annot_intervals").mkdir(exist_ok=True)
            _annots = dict(annot_tracks)

            def _annot_job(
                mm: int, _annots: dict = _annots, _bed: pl.DataFrame = annot_bed
            ) -> None:
                for name, source in _annots.items():
                    with atomic_dir(
                        path / "annot_intervals" / name, overwrite=overwrite
                    ) as tmp:
                        _write_annot_track(tmp, _bed, source, mm)

            jobs.append(_annot_job)

        _run_jobs(jobs, max_mem_b)
        if jobs and (
            meta.format_version is None
            or meta.format_version.major < DATASET_FORMAT_VERSION.major
            or (wrote_hap and meta.format_version < DATASET_FORMAT_VERSION)
        ):
            # new tracks are written encoded: stop older readers from opening it.
            # A per-haplotype track needs format 3.1 (older 3.x readers ignore it).
            meta.format_version = DATASET_FORMAT_VERSION
            tmp_meta = path / "metadata.json.tmp"
            tmp_meta.write_text(meta.model_dump_json())
            os.replace(tmp_meta, path / "metadata.json")
    finally:
        warnings.simplefilter("default")


def get_splice_bed(
    gtf: str | Path,
    contigs: list[str] | None = None,
    transcript_support_level: str | None = "1",
    require_multiple_of_3: bool = True,
) -> pl.DataFrame:
    """Process a GTF into a BED-compatible DataFrame for splicing datasets.

    The result has columns ``chrom``, ``chromStart`` (0-based), ``chromEnd``,
    ``strand``, ``gene_name``, ``transcript_id``, and ``exon_number``, sorted by
    chromosome (natural order) and ``chromStart``. Pass it directly to
    :func:`gvl.write` for splicing datasets.

    Args:
        gtf: Path to a GTF file (gzipped or plain) accepted by :func:`seqpro.gtf.scan`.
        contigs: If provided, keep only rows whose ``seqname`` is in this list.
        transcript_support_level: If a string, require the GTF ``transcript_support_level`` attribute to
            equal it. ``None`` disables the filter.
        require_multiple_of_3: If ``True``, keep only transcripts whose summed CDS length is a
            multiple of 3.
    """
    lf = sp.gtf.scan(gtf)

    if contigs is not None:
        lf = lf.filter(pl.col("seqname").is_in(contigs))

    lf = lf.filter(pl.col("feature") == "CDS").rename(
        {
            "seqname": "chrom",
            "start": "chromStart",
            "end": "chromEnd",
        }
    )

    lf = lf.with_columns(
        pl.col("chrom").cast(pl.Utf8),
        pl.col("chromStart") - 1,
        pl.col("strand").cast(pl.Utf8),
        sp.gtf.attr("gene_name"),
        sp.gtf.attr("transcript_id"),
        sp.gtf.attr("exon_number").cast(pl.Int32),
    )

    drop_cols = ["source", "score", "frame", "feature", "attribute"]

    if require_multiple_of_3:
        lf = lf.with_columns(
            transcript_len=(pl.col("chromEnd") - pl.col("chromStart"))
            .sum()
            .over("transcript_id")
        ).filter(pl.col("transcript_len") % 3 == 0)
        drop_cols.append("transcript_len")

    if transcript_support_level is not None:
        lf = lf.filter(
            sp.gtf.attr("transcript_support_level") == transcript_support_level
        )

    df = lf.drop(drop_cols).collect()
    return sp.bed.sort(df)


_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1


def _validate_bed_coords(bed: pl.DataFrame) -> None:
    """Validate ``chromStart`` and ``chromEnd`` coordinates of a BED DataFrame.

    Rejects non-numeric, null, non-finite, fractional, out-of-int32-range, and
    inverted (``chromEnd < chromStart``) coordinates with a ``ValueError``
    naming the column and the first offending row (in input order). Whole-number
    floats and zero-length regions (``chromEnd == chromStart``) are accepted.
    """
    for col in ("chromStart", "chromEnd"):
        s = bed[col]
        if not s.dtype.is_numeric():
            raise ValueError(
                f"{col} must have integer (or whole-number float) coordinates, got {s.dtype}."
            )
        if s.null_count():
            idx = int(s.is_null().arg_true()[0])
            raise ValueError(f"{col} contains null at row {idx}.")
        if s.dtype.is_float():
            bad_finite = ~s.is_finite()
            if bad_finite.any():
                idx = int(bad_finite.arg_true()[0])
                raise ValueError(
                    f"{col} contains non-finite value {s[idx]!r} at row {idx}."
                )
            bad_frac = s != s.floor()
            if bad_frac.any():
                idx = int(bad_frac.arg_true()[0])
                raise ValueError(
                    f"{col} must be whole-number coordinates, got {s[idx]!r} at row {idx}."
                )
            s64 = s.cast(pl.Float64)
            bad_range = (s64 < _INT32_MIN) | (s64 > _INT32_MAX)
        elif s.dtype.is_unsigned_integer():
            bad_range = s > _INT32_MAX
        else:
            bad_range = (s < _INT32_MIN) | (s > _INT32_MAX)
        if bad_range.any():
            idx = int(bad_range.arg_true()[0])
            raise ValueError(
                f"{col} must fit in int32 [{_INT32_MIN}, {_INT32_MAX}], "
                f"got {s[idx]!r} at row {idx}."
            )
    bad_order = bed["chromEnd"].cast(pl.Int32) < bed["chromStart"].cast(pl.Int32)
    if bad_order.any():
        idx = int(bad_order.arg_true()[0])
        chrom = bed["chrom"][idx]
        start = bed["chromStart"][idx]
        end = bed["chromEnd"][idx]
        raise ValueError(
            f"chromEnd ({end}) < chromStart ({start}) at row {idx} ({chrom})."
        )


def _prep_bed(
    bed: pl.DataFrame,
    max_jitter: int | None = None,
) -> tuple[pl.DataFrame, list[str], NDArray[np.intp]]:
    if bed.height == 0:
        raise ValueError("No regions found in the BED file.")

    _validate_bed_coords(bed)

    with pl.StringCache():
        if "strand" not in bed:
            bed = bed.with_columns(strand=pl.lit(1, pl.Int32))
        else:
            bed = bed.with_columns(
                pl.col("strand")
                .cast(pl.Utf8)
                .replace_strict({"+": 1, "-": -1, ".": 1}, return_dtype=pl.Int32)
            )

    bed = bed.select("chrom", "chromStart", "chromEnd", "strand")
    contigs = natsorted(bed["chrom"].unique())
    bed = sp.bed.sort(bed.with_row_index())

    input_to_sorted_idx_map = np.argsort(bed["index"])
    bed = bed.drop("index")

    if max_jitter is not None:
        bed = bed.with_columns(
            chromStart=pl.col("chromStart") - max_jitter,
            chromEnd=pl.col("chromEnd") + max_jitter,
        )

    return bed, contigs, input_to_sorted_idx_map


def _write_regions(path: Path, bed: pl.DataFrame, contigs: list[str]):
    regions = bed_to_regions(bed, ContigNormalizer(contigs))
    np.save(path / "regions.npy", regions)


def _reject_unsupported_variants(index: pl.DataFrame, source: str) -> None:
    """Raise if the variant index contains alleles gvl cannot reconstruct.

    gvl expands each variant's ALT into literal haplotype sequence, so it
    requires bi-allelic, non-symbolic, non-breakend records. This runs over the
    FULL index (post any user-supplied filter), matching the "valid inputs only"
    contract. ``source`` names the input for the error message (e.g. "VCF").
    """
    n_multi, n_sym, n_bnd = index.select(
        n_multi=(pl.col("ALT").list.len() > 1).cast(pl.Int64).sum(),
        n_symbolic=_gexprs.is_symbolic.cast(pl.Int64).sum(),
        n_breakend=_gexprs.is_breakend.cast(pl.Int64).sum(),
    ).row(0)
    if n_multi or n_sym or n_bnd:
        raise ValueError(
            f"{source} contains unsupported variants: {n_multi} multi-allelic, "
            f"{n_sym} symbolic (e.g. <DEL>/<INS>), {n_bnd} breakend. gvl can only "
            f"reconstruct bi-allelic, non-symbolic, non-breakend variants. Remove "
            f"them upstream (bcftools/plink2 — split multi-allelics, drop SVs), or "
            f"construct the genoray reader with a filter such as "
            f"`filter=genoray.exprs.is_biallelic & ~genoray.exprs.is_symbolic & "
            f"~genoray.exprs.is_breakend`."
        )


def _link_or_copy(src: Path, dst: Path) -> None:
    """Hardlink ``src`` → ``dst`` to avoid duplicating the (possibly large) variant index, falling back to a copy when the two live on different filesystems.

    ``Path.hardlink_to`` raises ``OSError(EXDEV)`` across filesystem boundaries
    (e.g. writing a dataset under ``/tmp`` from a source on a network mount). The
    copy produces byte-identical content, so same-filesystem writes keep the
    zero-copy hardlink and cross-device writes still succeed.
    """
    try:
        dst.hardlink_to(src)
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.copyfile(src, dst)


def _write_from_vcf(
    path: Path, bed: pl.DataFrame, vcf: VCF, max_mem: int, extend_to_length: bool
):
    assert vcf._index is not None, (
        "caller must load the VCF index before _write_from_vcf"
    )

    _reject_unsupported_variants(vcf._index, "VCF")

    out_dir = path / "genotypes"
    out_dir.mkdir(parents=True, exist_ok=True)

    _link_or_copy(vcf._index_path(), out_dir / "variants.arrow")

    return _write_phased_chunked(
        out_dir, bed, _vcf_region_chunks(bed, vcf, max_mem, extend_to_length)
    )


def _window_to_sparse(
    genos: NDArray[np.integer],
    var_idxs: NDArray[V_IDX_TYPE],
    q_start: int,
    q_end: int,
    v_starts: NDArray[np.int32],
    ilens: NDArray[np.int32],
    extend_to_length: bool,
) -> Ragged:
    """Convert a full dense region window into per-haplotype sparse genotypes.

    ``genos`` has shape ``(samples, ploidy, variants)`` and must cover the
    entire region window (all genoray memory-chunks concatenated along the
    variant axis). ``var_idxs`` are the window's global variant indices.
    ``v_starts`` (``POS - 1``) and ``ilens`` (``ILEN``) are window-aligned,
    positionally aligned with ``var_idxs``.

    When ``extend_to_length`` is ``True`` this defers to genoray's
    ``_dense2sparse_with_length``, which walks each haplotype's length and keeps
    only the variants it needs to reach ``q_end`` (per-haplotype-minimal,
    identical to ``SparseVar.read_ranges_with_length``). When ``False`` it falls
    back to plain ``dense2sparse`` (every haplotype keeps exactly the variants it
    carries within the window, with no length extension).
    """
    if extend_to_length:
        return _dense2sparse_with_length(
            genos, var_idxs, q_start, q_end, v_starts, ilens
        )
    return dense2sparse(genos, var_idxs)


def _region_end(rag: Ragged, v_ends: NDArray, fallback_end: int) -> int:
    """Per-region chromEnd, floored at the input window so tracks are never stored over a truncated region.

    ``rag`` is a sparse ``(samples, ploidy, ~variants)`` Ragged of global
    variant indices. Returns ``max(fallback_end, v_ends[max idx])`` across all
    haplotypes (the furthest retained variant end, but never below the input
    window ``fallback_end``), or ``fallback_end`` when no variant is retained
    (mirrors _write_from_svar).
    """
    if rag.data.size == 0:
        return int(fallback_end)
    return max(int(fallback_end), int(v_ends[int(rag.data.max())]))


def _region_ends_from_list(
    ls_sparse: list[Ragged], v_ends: NDArray, fallback_end: int
) -> int:
    """Same as `_region_end` but over a list of per-chunk Ragged arrays."""
    max_idx = -1
    for rag in ls_sparse:
        if rag.data.size:
            max_idx = max(max_idx, int(rag.data.max()))
    if max_idx < 0:
        return int(fallback_end)
    return max(int(fallback_end), int(v_ends[max_idx]))


def _vcf_region_chunks(
    bed: pl.DataFrame, vcf: VCF, max_mem: int, extend_to_length: bool
) -> Iterator[tuple[list[Ragged], Any, str | None]]:
    assert vcf._index is not None
    pos = vcf._index["POS"].to_numpy()
    ilen_all = vcf._index["ILEN"].list.first().to_numpy()
    # end position of each variant = POS + deletion length (matches _write_from_svar)
    v_ends = pos - np.clip(ilen_all, a_min=None, a_max=0)

    for (contig,), df in bed.partition_by(
        "chrom", as_dict=True, maintain_order=True
    ).items():
        contig = cast(str, contig)
        starts = df["chromStart"].to_numpy()
        ends = df["chromEnd"].to_numpy()

        contig_desc = f"Processing genotypes for {df.height} regions on contig {contig}"
        first_in_contig = True

        unextended_idxs: list[NDArray] = []
        if extend_to_length:
            region_iter = vcf._chunk_ranges_with_length(
                contig, starts, ends, max_mem, VCF.Genos8
            )
        else:
            v_idx, v_offsets = vcf._var_idxs(contig, starts, ends)
            unextended_idxs = np.array_split(v_idx.astype(V_IDX_TYPE), v_offsets[1:-1])
            # one generator per region; VCF.chunk takes a single range
            region_iter = (
                vcf.chunk(contig, s, e, max_mem, VCF.Genos8)
                for s, e in zip(starts, ends)
            )

        for ri, range_ in enumerate(region_iter):
            q_start = int(starts[ri])
            q_end = int(ends[ri])
            desc = contig_desc if first_in_contig else None
            first_in_contig = False

            if extend_to_length:
                genos_list: list[NDArray] = []
                idx_list: list[NDArray] = []
                for chunk_genos, _chunk_end, chunk_idxs in range_:
                    genos_list.append(chunk_genos)
                    idx_list.append(chunk_idxs.astype(V_IDX_TYPE))
                genos = np.concatenate(genos_list, axis=-1)
                var_idxs = (
                    np.concatenate(idx_list)
                    if idx_list
                    else np.empty(0, dtype=V_IDX_TYPE)
                )

                if var_idxs.size == 0:
                    yield [dense2sparse(genos, var_idxs)], q_end, desc
                    continue

                v_starts = (pos[var_idxs] - 1).astype(np.int32)
                ilens = ilen_all[var_idxs].astype(np.int32)
                rag = _window_to_sparse(
                    genos, var_idxs, q_start, q_end, v_starts, ilens, True
                )
                region_end = _region_end(rag, v_ends, q_end)
                yield [rag], region_end, desc
            else:
                reg_unext = unextended_idxs[ri]
                # no extension: convert each chunk independently with plain
                # dense2sparse; var_idxs are exactly the unextended in-range ones
                ls_sparse: list[Ragged] = []
                offset = 0
                for genos in range_:
                    n_vars = genos.shape[-1]
                    chunk_idxs = reg_unext[offset : offset + n_vars]
                    offset += n_vars
                    ls_sparse.append(dense2sparse(genos, chunk_idxs))
                assert offset == reg_unext.size, (
                    f"VCF.chunk variant count ({offset}) != _var_idxs count ({reg_unext.size}) "
                    f"for region [{q_start}, {q_end})"
                )
                if not ls_sparse:
                    empty_genos = np.empty(
                        (vcf.n_samples, vcf.ploidy, 0), dtype=np.int8
                    )
                    ls_sparse = [dense2sparse(empty_genos, reg_unext)]
                region_end = _region_ends_from_list(ls_sparse, v_ends, q_end)
                yield ls_sparse, region_end, desc


def _write_from_pgen(
    path: Path, bed: pl.DataFrame, pgen: PGEN, max_mem: int, extend_to_length: bool
):
    assert pgen._index is not None, (
        "caller must init the PGEN index before _write_from_pgen"
    )
    _reject_unsupported_variants(pgen._index, "PGEN")
    # _sei is genoray's sparse-extraction index; it is None iff some record is
    # not bi-allelic (ALT count != 1). The validator above rejects records with
    # ALT count > 1, and real PGEN sites always carry >= 1 ALT, so once
    # validation passes _sei is non-None for any genuine PGEN input. A None here
    # therefore signals a genoray-internal failure, not unhandled bad input.
    assert pgen._sei is not None, (
        "PGEN sparse-extraction index is None despite passing variant validation"
    )

    out_dir = path / "genotypes"
    out_dir.mkdir(parents=True, exist_ok=True)

    _link_or_copy(pgen._index_path(), out_dir / "variants.arrow")

    return _write_phased_chunked(
        out_dir, bed, _pgen_region_chunks(bed, pgen, max_mem, extend_to_length)
    )


def _pgen_region_chunks(
    bed: pl.DataFrame, pgen: PGEN, max_mem: int, extend_to_length: bool
) -> Iterator[tuple[list[Ragged], Any, str | None]]:
    assert pgen._index is not None
    pos = pgen._index["POS"].to_numpy()
    ilen_all = pgen._index["ILEN"].list.first().to_numpy()
    v_ends = pos - np.clip(ilen_all, a_min=None, a_max=0)

    for (contig,), df in bed.partition_by(
        "chrom", as_dict=True, maintain_order=True
    ).items():
        contig = cast(str, contig)
        starts = df["chromStart"].to_numpy()
        ends = df["chromEnd"].to_numpy()
        contig_desc = f"Processing genotypes for {df.height} regions on contig {contig}"
        first_in_contig = True

        unextended_idxs: list[NDArray] = []
        if extend_to_length:
            region_iter = pgen._chunk_ranges_with_length(contig, starts, ends, max_mem)
        else:
            v_idx, v_offsets = pgen.var_idxs(contig, starts, ends)
            unextended_idxs = np.array_split(v_idx.astype(V_IDX_TYPE), v_offsets[1:-1])
            region_iter = (
                pgen.chunk(contig, int(s), int(e), max_mem)
                for s, e in zip(starts, ends)
            )

        for ri, range_ in enumerate(region_iter):
            q_start = int(starts[ri])
            q_end = int(ends[ri])
            desc = contig_desc if first_in_contig else None
            first_in_contig = False

            if extend_to_length:
                genos_list: list[NDArray] = []
                idx_list: list[NDArray] = []
                for genos, _chunk_end, chunk_idxs in range_:
                    genos_list.append(genos.astype(np.int8))
                    idx_list.append(chunk_idxs.astype(V_IDX_TYPE))
                genos = np.concatenate(genos_list, axis=-1)
                var_idxs = (
                    np.concatenate(idx_list)
                    if idx_list
                    else np.empty(0, dtype=V_IDX_TYPE)
                )

                if var_idxs.size == 0:
                    yield [dense2sparse(genos, var_idxs)], q_end, desc
                    continue

                v_starts = (pos[var_idxs] - 1).astype(np.int32)
                ilens = ilen_all[var_idxs].astype(np.int32)
                rag = _window_to_sparse(
                    genos, var_idxs, q_start, q_end, v_starts, ilens, True
                )
                region_end = _region_end(rag, v_ends, q_end)
                yield [rag], region_end, desc
            else:
                reg_unext = unextended_idxs[ri]
                ls_sparse: list[Ragged] = []
                offset = 0
                for genos in range_:
                    n_vars = genos.shape[-1]
                    chunk_idxs = reg_unext[offset : offset + n_vars]
                    offset += n_vars
                    ls_sparse.append(dense2sparse(genos.astype(np.int8), chunk_idxs))
                assert offset == reg_unext.size, (
                    f"PGEN.chunk variant count ({offset}) != var_idxs count "
                    f"({reg_unext.size}) for region [{q_start}, {q_end})"
                )
                if not ls_sparse:
                    empty_genos = np.empty(
                        (pgen.n_samples, pgen.ploidy, 0), dtype=np.int8
                    )
                    ls_sparse = [dense2sparse(empty_genos, reg_unext)]
                region_end = _region_ends_from_list(ls_sparse, v_ends, q_end)
                yield ls_sparse, region_end, desc


def _write_phased_chunked(
    out_dir: Path,
    bed: pl.DataFrame,
    region_iter: Iterator[tuple[list[Ragged], Any, str | None]],
) -> pl.DataFrame:
    """Aggregate per-region sparse genotype chunks and write them to ``out_dir``.

    ``region_iter`` yields one ``(ls_sparse, region_end, pbar_desc)`` per region
    in ``bed`` order. ``pbar_desc`` updates the progress bar description (used at
    the first region of a new contig); ``None`` leaves it unchanged.
    """
    v_idx_memmap_offsets = 0
    offset_memmap_offsets = 0
    last_offset = 0
    max_ends: list[Any] = []
    pbar = tqdm(total=bed.height, unit=" region")
    first_no_variant_warning = True

    for ls_sparse, region_end, desc in region_iter:
        if desc is not None:
            pbar.set_description(desc)
        max_ends.append(region_end)

        var_idxs = rag_concatenate(ls_sparse, axis=-1).to_packed().data
        # (s p)
        lengths = np.stack([a.lengths for a in ls_sparse], 0).sum(0)

        if first_no_variant_warning and (lengths == 0).all():
            first_no_variant_warning = False
            logger.warning(
                "A region has no variants for any sample. This could be expected depending on the region lengths"
                " and source of variants. However, this can also be caused by a mismatch between the"
                " reference genome used for the BED file coordinates and the one used for the variants."
            )

        sp_genos = Ragged.from_lengths(var_idxs, lengths)
        (
            v_idx_memmap_offsets,
            offset_memmap_offsets,
            last_offset,
        ) = _write_phased_variants_chunk(
            out_dir,
            sp_genos,
            v_idx_memmap_offsets,
            offset_memmap_offsets,
            last_offset,
        )
        pbar.update()
    pbar.close()

    out = np.memmap(
        out_dir / "offsets.npy",
        dtype=np.int64,
        mode="r+",
        shape=1,
        offset=offset_memmap_offsets,
    )
    out[-1] = last_offset
    out.flush()

    return bed.with_columns(chromEnd=pl.Series(max_ends))


def _write_from_svar(
    path: Path,
    bed: pl.DataFrame,
    svar: SparseVar,
    samples: list[str],
    extend_to_length: bool,
) -> tuple[pl.DataFrame, SvarLink]:
    _reject_unsupported_variants(svar.index, "SVAR")

    out_dir = path / "genotypes"
    out_dir.mkdir(parents=True, exist_ok=True)

    offsets = np.memmap(
        out_dir / "offsets.npy",
        np.int64,
        "w+",
        shape=(2, bed.height, len(samples), svar.ploidy),
    )

    with open(out_dir / "svar_meta.json", "w") as f:
        json.dump({"shape": offsets.shape, "dtype": offsets.dtype.str}, f)

    v_ends = svar.index.select(
        end=pl.col("POS") - pl.col("ILEN").list.first().clip(upper_bound=0)
    )["end"].to_numpy()
    max_ends = np.empty(bed.height, np.int32)
    contig_offset = 0
    pbar = tqdm(total=bed.height, unit=" region")
    first_no_variant_warning = True

    for (c,), df in bed.partition_by(
        "chrom", as_dict=True, maintain_order=True
    ).items():
        c = cast(str, c)
        pbar.set_description(
            f"Processing genotypes for {df.height} regions on contig {c}"
        )
        # set offsets
        # (2 r s p)
        out = offsets[:, contig_offset : contig_offset + df.height]
        if extend_to_length:
            svar._find_starts_ends_with_length(
                c, df["chromStart"], df["chromEnd"], samples=samples, out=out
            )
        else:
            svar._find_starts_ends(
                c, df["chromStart"], df["chromEnd"], samples=samples, out=out
            )

        if first_no_variant_warning and (out == 0).all((1, 2, 3)).any():
            first_no_variant_warning = False
            logger.warning(
                "Some regions have no variants for any sample. This could be expected depending on the region lengths"
                " and source of variants. However, this can also be caused by a mismatch between the"
                " reference genome used for the BED file coordinates and the one used for the variants."
            )

        # compute max_ends for the bed
        shape = (df.height, len(samples), svar.ploidy, None)
        # (r s p ~v)
        sp_genos = Ragged.from_offsets(svar.genos.data, shape, out.reshape(2, -1))
        # this is fine if there aren't any overlapping variants that could make a v_idx < -1
        # have a further end than v_idx == -1
        # * np.maximum.at allocates a new array, so v_idxs is not a view of svar.genos.data
        # (r s p ~v) -> (r)
        _g = sp_genos.to_packed()
        _flat, _off = _g.data, np.asarray(_g.offsets)
        _n = _g.shape[0] * _g.shape[1] * _g.shape[2]
        _lens = _off[1:] - _off[:-1]
        _empty = _lens == 0
        _per_group = np.full(_n, np.iinfo(_flat.dtype).min, dtype=_flat.dtype)
        if len(_flat) > 0:
            # group_ids[i] = which group flat[i] belongs to; np.maximum.at is correct
            # for non-contiguous / empty groups unlike np.maximum.reduceat
            _grp_ids = np.repeat(np.arange(_n, dtype=np.intp), _lens)
            np.maximum.at(_per_group, _grp_ids, _flat)
        v_idxs = (
            ma.array(_per_group, mask=_empty)
            .reshape(_g.shape[0], _g.shape[1], _g.shape[2])
            .max((1, 2))
        )
        c_max_ends = max_ends[contig_offset : contig_offset + df.height]
        c_max_ends[~v_idxs.mask] = v_ends[v_idxs.data[~v_idxs.mask]]
        c_max_ends[v_idxs.mask] = df.filter(v_idxs.mask)["chromEnd"]
        contig_offset += df.height
        pbar.update(df.height)

    pbar.close()
    offsets.flush()

    import os

    from ._svar_link import SvarFingerprint

    svar_resolved = svar.path.resolve()
    variant_idxs_path = svar_resolved / "variant_idxs.npy"
    svar_link = SvarLink(
        relative_path=os.path.relpath(svar_resolved, start=path).replace(os.sep, "/"),
        absolute_path=str(svar_resolved),
        fingerprint=SvarFingerprint(
            n_variants=svar.index.height,
            variant_idxs_bytes=variant_idxs_path.stat().st_size,
        ),
    )

    return bed.with_columns(
        chromEnd=pl.max_horizontal(pl.Series(max_ends), pl.col("chromEnd"))
    ), svar_link


@dataclass(frozen=True)
class _Svar3Source:
    """A ``.svar3`` variant source, read through gvl's compiled Rust ``Svar3Store``.

    Writing a ``.svar3``-backed dataset needs no Python ``genoray.SparseVar3``
    (absent from released genoray): samples, ploidy, contigs and per-contig
    site counts all come from this handle.
    """

    path: Path
    store: "Svar3Store"
    """Handle on every store contig (readers open lazily)."""

    @classmethod
    def open(cls, path: Path) -> "_Svar3Source":
        """Open the ``.svar3`` store at ``path``.

        Args:
            path: The ``.svar3`` store directory.

        Returns:
            The source.
        """
        from ..genvarloader import Svar3Store

        return cls(path=path, store=Svar3Store(str(path)))

    @property
    def available_samples(self) -> list[str]:
        """Store sample names, in store order."""
        return list(self.store.samples())

    @property
    def ploidy(self) -> int:
        """The store's ploidy."""
        return int(self.store.ploidy())

    @property
    def contigs(self) -> list[str]:
        """The store's contig names, in store order."""
        return list(self.store.store_contigs())


def _is_svar3(variants: object) -> bool:
    """Whether ``variants`` is a :class:`genoray.SparseVar3`.

    Imported lazily: ``SparseVar3`` is absent from older genoray releases that
    still satisfy the runtime requirement for every other source.
    """
    try:
        from genoray import SparseVar3
    except ImportError:
        return False
    return isinstance(variants, SparseVar3)


def _svar3_contig_map(bed: pl.DataFrame, store_contigs: list[str]) -> dict[str, str]:
    """Map each BED contig name to its ``.svar3`` store contig.

    The Rust store reader does no ``chr`` normalization, so BED names are mapped
    once here. A BED contig with no store contig is left out: every haplotype on
    it is the reference.

    Args:
        bed: Regions with a ``chrom`` column.
        store_contigs: The store's contig names.

    Returns:
        BED contig -> store contig, for the BED contigs the store has.
    """
    contig_map: dict[str, str] = {}
    for c in cast(list[str], bed["chrom"].unique(maintain_order=True).to_list()):
        sc = normalize_contig_name(c, store_contigs)
        if sc is not None:
            contig_map[c] = sc
    return contig_map


def _write_from_svar3(
    path: Path,
    bed: pl.DataFrame,
    svar3: _Svar3Source,
    samples: list[str],
    extend_to_length: bool,
) -> tuple[pl.DataFrame, Svar3Link]:
    """Link a dataset to a ``.svar3`` store and extend its regions.

    Writes no per-region genotype arrays: SVAR3 queries are cheap enough to
    run at read time. Persists only ``genotypes/svar3_meta.json`` (store sample
    order, ploidy, and the dataset -> store contig name map, since the Rust
    reader does no ``chr`` normalization) and returns ``bed`` with
    ``chromEnd`` extended exactly as SVAR1's ``_write_from_svar`` does, so
    ``regions.npy`` matches a ``.svar`` dataset of the same data.

    Args:
        path: Dataset directory being written.
        bed: Sorted regions (``chrom``, ``chromStart``, ``chromEnd``, ...).
        svar3: The ``.svar3`` store.
        samples: Selected samples, in dataset order.
        extend_to_length: Must be ``True``.

    Returns:
        The regions with extended ``chromEnd``, and the store link.

    Raises:
        ValueError: ``extend_to_length`` is ``False``, or a selected sample is
            not in the store.
    """
    if not extend_to_length:
        raise ValueError(
            "extend_to_length=False is not supported for a .svar3 variant source: "
            "SVAR3 haplotypes are sized from the write-time extended regions. "
            "Use a .svar/VCF/PGEN source if you need un-extended haplotypes."
        )

    from ..genvarloader import svar3_fetch_ends

    store_path = svar3.path
    store = svar3.store
    store_samples = svar3.available_samples
    ploidy = svar3.ploidy
    store_contigs = svar3.contigs

    s2i_map = {s: i for i, s in enumerate(store_samples)}
    if len(s2i_map) != len(store_samples):
        raise ValueError(
            "The .svar3 store has duplicate sample names, so haplotypes cannot be"
            " assigned unambiguously."
        )
    if missing := [s for s in samples if s not in s2i_map]:
        raise ValueError(f"Samples {missing} not found in the .svar3 store.")
    s_idx = np.array([s2i_map[s] for s in samples], np.uint32)
    haps = (s_idx[:, None] * ploidy + np.arange(ploidy, dtype=np.uint32)).ravel()

    contig_map = _svar3_contig_map(bed, store_contigs)

    required, optional = store.features()

    out_dir = path / "genotypes"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "svar3_meta.json", "w") as f:
        json.dump(
            {
                "store_samples": store_samples,
                "ploidy": ploidy,
                "contig_map": contig_map,
                # Diagnostics only; deliberately not part of the fingerprint, so a
                # re-convert under a newer format_minor stays valid.
                "format_minor": store.format_minor(),
                "features": {"required": required, "optional": optional},
            },
            f,
        )

    # The extended chromEnd is the store's fetch bound (``fetch_end``).
    fetch_ends = bed["chromEnd"].to_numpy().astype(np.int32, copy=True)
    contig_offset = 0
    pbar = tqdm(total=bed.height, unit=" region")
    for (c,), df in bed.partition_by(
        "chrom", as_dict=True, maintain_order=True
    ).items():
        c = cast(str, c)
        sc = contig_map.get(c)
        if sc is not None:
            pbar.set_description(
                f"Extending {df.height} regions on contig {c} from the svar3 store"
            )
            fetch_ends[contig_offset : contig_offset + df.height] = svar3_fetch_ends(
                store,
                sc,
                df["chromStart"].to_numpy().astype(np.int32),
                df["chromEnd"].to_numpy().astype(np.int32),
                haps,
            )
        contig_offset += df.height
        pbar.update(df.height)
    pbar.close()

    return bed.with_columns(chromEnd=pl.Series(fetch_ends)), make_svar3_link(
        path, store_path, store
    )


def _svar2_ranges_cache_bytes(n_regions: int, n_samples: int, ploidy: int) -> int:
    """What the pre-0.43.0 DENSE var-key cache would have occupied.

    Two ``(regions, samples, ploidy, 2)`` int64 arrays: 32 bytes for every
    ``(region, sample, ploid)`` cell, over 99% of them empty at cohort scale.
    One chromosome of a 414k-sample cohort over ~4k regions is ~98 GiB.

    The writer no longer emits this layout (#357) -- this is kept as the
    reference figure the preflight logs for context, so the log says what the
    change is worth. For what will actually be written, see
    :func:`_svar2_fill_projection`.

    Args:
        n_regions: Number of BED rows in the dataset.
        n_samples: Number of selected samples.
        ploidy: Ploidy of the variant source.

    Returns:
        Total bytes the two dense channels would have occupied.
    """
    return 2 * n_regions * n_samples * ploidy * 2 * 8


def _svar2_preflight(out_dir: Path, n_regions: int, n_samples: int, ploidy: int) -> int:
    """Log what the old dense range cache would have cost. Does not warn.

    A worst-case sparse bound is useless here: ``28 * R * S * P`` genome-wide is
    6.06 TB against a 6.93 TB dense cache, for a realized ~27 GB. Warning on that
    would fire on every cohort build. The real check runs after the first contig
    (:func:`_svar2_fill_projection`), once there is a fill to extrapolate from.

    Args:
        out_dir: Directory the cache will be written to.
        n_regions: Number of BED rows in the dataset.
        n_samples: Number of selected samples.
        ploidy: Ploidy of the variant source.

    Returns:
        The dense-equivalent byte count that was logged.
    """
    n_bytes = _svar2_ranges_cache_bytes(n_regions, n_samples, ploidy)
    logger.info(
        f"svar2 range cache at {out_dir}: the pre-0.43.0 dense layout would have "
        f"needed {format_memory(n_bytes)} for {n_regions} regions x {n_samples} "
        f"samples x ploidy {ploidy}. The sparse layout stores only non-empty "
        f"windows; the projected size is logged after the first contig."
    )
    return n_bytes


def _svar2_fill_projection(
    out_dir: Path,
    n_entries: int,
    regions_done: int,
    n_regions: int,
    n_samples: int,
    ploidy: int,
) -> int:
    """Project the sparse cache size from realized fill, and check free space.

    Warns rather than raising: free-space reporting is unreliable on some
    network filesystems, and a false refusal would block a valid large build.

    Args:
        out_dir: Directory the cache is being written to.
        n_entries: Non-empty cells written so far.
        regions_done: Region rows completed so far.
        n_regions: Total BED rows in the dataset.
        n_samples: Number of selected samples.
        ploidy: Ploidy of the variant source.

    Returns:
        Projected total bytes, or ``0`` if there is nothing to extrapolate from
        yet -- no finished contig, or a finished contig that held no variant.
    """
    if regions_done <= 0 or n_entries <= 0:
        # Nothing to extrapolate from. Returning 0 rather than warning about a
        # 0-byte projection is what lets the caller's latch ask again after the
        # next contig; see _write_from_svar2.
        return 0
    per_region = n_entries / regions_done
    n_bytes = int(28 * per_region * n_regions)
    fill = n_entries / max(regions_done * n_samples * ploidy, 1)
    logger.info(
        f"svar2 range cache: {fill:.4%} of windows hold a variant so far; "
        f"projecting {format_memory(n_bytes)} for {n_regions} regions."
    )
    try:
        free = shutil.disk_usage(out_dir).free
    except OSError:
        return n_bytes
    if n_bytes > free:
        logger.warning(
            f"svar2 range cache projects {format_memory(n_bytes)} but only "
            f"{format_memory(free)} is free at {out_dir}. The write will likely "
            f"fail with ENOSPC."
        )
    return n_bytes


def _write_from_svar2(
    path: Path,
    bed: pl.DataFrame,
    svar2: SparseVar2,
    samples: list[str],
    extend_to_length: bool,
    max_mem: int,
) -> tuple[pl.DataFrame, Svar2Link]:
    # symbolic/breakend variants are rejected upstream at .svar2 conversion; the
    # store cannot represent them, and SparseVar2 exposes no index to re-check.

    if not extend_to_length:
        raise NotImplementedError(
            "extend_to_length=False is not supported for a .svar2 variant source: "
            "the read-bound kernel always sizes haplotype output at read time and "
            "the write-time ranges cache is built for the extended chromEnd. Use a "
            ".svar/VCF/PGEN source if you need un-extended haplotypes."
        )

    out_dir = path / "genotypes" / "svar2_ranges"
    out_dir.mkdir(parents=True, exist_ok=True)

    R, S, P = bed.height, len(samples), svar2.ploidy
    _svar2_preflight(out_dir, R, S, P)
    dense_snp = np.memmap(out_dir / "dense_snp_range.npy", np.int64, "w+", shape=(R, 2))
    dense_indel = np.memmap(
        out_dir / "dense_indel_range.npy", np.int64, "w+", shape=(R, 2)
    )
    # sample_cols: selected slot -> original sample index (same for every contig).
    # Hash lookup, not `list.index` per sample: the latter is O(S^2) and cost ~1 h
    # at S = 535k before a single genotype was read (#351).
    avail = np.array(svar2.available_samples)
    avail_s2i = HashTable(
        max=len(avail) * 2,  # type: ignore[bad-argument-type]  # hirola HashTable.max typed as numpy.Number but accepts int
        dtype=avail.dtype,
    )
    avail_s2i.add(avail)
    if len(avail_s2i.keys) != len(avail):
        # `add` compacts to unique keys, so a duplicate name shifts every column
        # after it. `list.index` instead pointed two slots at one column. Both are
        # silently wrong datasets; refuse rather than pick one.
        raise ValueError(
            "The .svar2 store has duplicate sample names, so genotype columns"
            " cannot be assigned unambiguously."
        )
    sample_cols = np.asarray(s2i(np.asarray(samples), avail_s2i), np.int64)
    np.save(out_dir / "sample_cols.npy", sample_cols)

    # genoray resolves `samples` by name with its own O(S^2) scan, once per contig
    # (d-laub/genoray#168). `None` means "every sample in store order", which is
    # exactly this selection when the two lists already agree, so skip the scan.
    # `samples` is sorted lexicographically by `write`, so this only fires for a
    # store whose own order is sorted.
    sel: list[str] | None = None if samples == avail.tolist() else samples

    max_ends = np.empty(R, np.int32)
    contig_offset = 0
    projected = False
    pbar = tqdm(total=R, unit=" region")
    with _SparseWriter(out_dir, n_samples=S, ploidy=P) as writer:
        for (c,), df in bed.partition_by(
            "chrom", as_dict=True, maintain_order=True
        ).items():
            c = cast(str, c)
            pbar.set_description(
                f"Processing svar2 ranges for {df.height} regions on {c}"
            )
            lo, hi = contig_offset, contig_offset + df.height
            rc = df.height
            starts = df["chromStart"].to_numpy()
            ends = df["chromEnd"].to_numpy()
            # extend_to_length is validated at function entry (False raises); the
            # read-bound kernel sizes haplotype output at read time.
            stream = svar2._find_ranges_chunked_sparse(
                c, starts, ends, samples=sel, max_mem=max_mem
            )
            dense_snp[lo:hi] = np.asarray(stream.dense_snp_range, np.int64).reshape(
                rc, 2
            )
            dense_indel[lo:hi] = np.asarray(stream.dense_indel_range, np.int64).reshape(
                rc, 2
            )

            # Packed (pos << SHIFT) | ext keys, NOT unpacked ends: SVAR1 parity
            # picks the highest-POSITION variant (ties by end), so a
            # lower-position variant with a longer deletion must not win the
            # cross-chunk reduction.
            keys = stream.dense_max_end_keys.copy()
            acc_r: list[NDArray[np.int32]] = []
            acc_c: list[NDArray[np.int32]] = []
            acc_e: list[NDArray[np.void]] = []
            prev_sample_start = -1
            for ch in stream.chunks:
                # append_contig's counting-sort merge assumes chunk i's sample
                # slots lie entirely below chunk i + 1's (see its docstring): the
                # merged order is fixed by region alone only because of that.
                # genoray's `_find_ranges_chunked_sparse` happens to yield ascending
                # `sample_start` today, but that is a generator's behaviour in a
                # separate package, asserted nowhere on either side -- an
                # out-of-order chunk stream would corrupt the merge silently
                # (every CSR invariant still holds; only cell_id order within a
                # region is wrong), so pin it here where it's cheap to check.
                # Strict `<=`, not `<`: an equal `sample_start` means two chunks
                # claim the same sample slots, which duplicates cell ids within
                # a region -- genoray's chunker can never produce this (its
                # step is always >= 1, so sample_start strictly increases), so
                # this costs nothing and closes the last loose edge.
                if ch.sample_start <= prev_sample_start:
                    raise ValueError(
                        "svar2 range cache requires chunks in strictly ascending"
                        f" sample_start order: got {ch.sample_start} after"
                        f" {prev_sample_start}."
                    )
                prev_sample_start = ch.sample_start
                # The chunk already IS the non-empty set, region-major with
                # ascending cell_id -- the shape append_contig wants. What used
                # to stand here was a transpose plus an `np.nonzero` scan over a
                # dense (samples, ploidy, regions, 2) block, 71% of this kernel
                # and ~128 GB per All of Us chr22 contig (#405). genoray filters
                # on the same predicate (`end > start` in either channel) and
                # emits the same absolute `slot * ploidy + ploid`, so the bytes
                # written here are unchanged.
                #
                # CSR in, region column out: append_contig counts on the region
                # axis, so expand `region_ptr` rather than make genoray send a
                # column it would have to build from the same offsets.
                r = np.repeat(np.arange(rc, dtype=np.int32), np.diff(ch.region_ptr))
                ent = np.empty(len(ch.cell_id), ENTRY_DTYPE)
                ent["snp_start"] = ch.snp_start
                ent["snp_len"] = ch.snp_len
                ent["indel_start"] = ch.indel_start
                ent["indel_len"] = ch.indel_len
                # genoray filters on width, not on its raw start == end insertion
                # point (which is what a *dense* cell would carry at the same
                # coordinate). An all-empty (region, sample, ploid) cell is
                # therefore never written here, so a real dataset's
                # `_SparseRanges.lookup` always returns (0, 0) for it, never
                # genoray's insertion point -- unlike `_DenseRanges.lookup`, which
                # would surface (x, x). That is the one place the two layouts are
                # not byte-identical (see `_SparseRanges`'s docstring). A cell
                # non-empty in only ONE channel still carries the other channel's
                # raw start with length 0, exactly as the dense path produced it.
                acc_r.append(r)
                acc_c.append(ch.cell_id)
                acc_e.append(ent)
                np.maximum(keys, ch.max_end_keys, out=keys)
                pbar.update(rc * ch.n_samples / S)

            # Merge the contig's chunks into region-major order and append. Each
            # chunk is already region-major over a contiguous, ascending slot
            # block, so the merge is a counting sort keyed on region alone -- see
            # _SparseWriter.append_contig for why this is not an argsort.
            writer.append_contig(acc_r, acc_c, acc_e, lo=lo, rc=rc)
            del acc_r, acc_c, acc_e

            # Project from the first contig that produced anything, not from the
            # first contig full stop. A variant-free leading contig -- a small or
            # unplaced one, or a region set whose first contig happens to miss
            # every variant -- would otherwise project 0 bytes, log "0.0000% of
            # windows hold a variant", and permanently suppress the free-space
            # check for the rest of the build. `projected` latches, so this still
            # runs exactly once.
            if not projected and writer.n_entries:
                _svar2_fill_projection(out_dir, writer.n_entries, hi, R, S, P)
                projected = True

            mask = (1 << MAX_END_SHIFT) - 1
            region_ends = np.asarray(ends, np.int64).copy()
            has = keys > 0  # 0 is the "no variant in this region" sentinel
            region_ends[has] = (keys[has] >> MAX_END_SHIFT) + (keys[has] & mask)
            max_ends[lo:hi] = region_ends.astype(np.int32)

            contig_offset += df.height

    # Outside the `with`: the writer has closed its handles and published
    # region_ptr, so n_entries is final.
    pbar.close()
    n_entries = writer.n_entries
    # dense_snp/dense_indel are still memmaps (dense_abs_row uses .start as an
    # index base, so those two stay dense); flush them before the meta claims
    # they exist.
    for mm in (dense_snp, dense_indel):
        mm.flush()

    with open(out_dir / "svar2_meta.json", "w") as f:
        json.dump(
            {
                "layout": "sparse",
                "n_regions": R,
                "n_samples": S,
                "n_entries": n_entries,
                "fill": (n_entries / (R * S * P)) if R * S * P else 0.0,
                "region_ptr": {"shape": [R + 1], "dtype": "<i8"},
                "cell_id": {"shape": [n_entries], "dtype": "<i4"},
                "cell_vk": {"shape": [n_entries], "dtype": ENTRY_DTYPE.descr},
                "dense_snp_range": {"shape": [R, 2], "dtype": "<i8"},
                "dense_indel_range": {"shape": [R, 2], "dtype": "<i8"},
                "sample_cols": {"shape": [S], "dtype": "<i8"},
                "ploidy": P,
            },
            f,
        )

    from ._svar2_link import make_svar2_link

    svar2_link = make_svar2_link(path, svar2.path)
    return bed.with_columns(
        chromEnd=pl.max_horizontal(pl.Series(max_ends), pl.col("chromEnd"))
    ), svar2_link


def _write_phased_variants_chunk(
    out_dir: Path,
    genos: Ragged,
    v_idx_memmap_offset: int,
    offsets_memmap_offset: int,
    last_offset: int,
):
    if not genos.is_empty:
        out = np.memmap(
            out_dir / "variant_idxs.npy",
            dtype=genos.data.dtype,
            mode="w+" if v_idx_memmap_offset == 0 else "r+",
            shape=genos.data.shape,
            offset=v_idx_memmap_offset,
        )
        out[:] = genos.data[:]
        out.flush()
        v_idx_memmap_offset += out.nbytes

    offsets = genos.offsets
    offsets += last_offset
    last_offset = offsets[-1]
    out = np.memmap(
        out_dir / "offsets.npy",
        dtype=offsets.dtype,
        mode="w+" if offsets_memmap_offset == 0 else "r+",
        shape=len(offsets) - 1,
        offset=offsets_memmap_offset,
    )
    out[:] = offsets[:-1]
    out.flush()
    offsets_memmap_offset += out.nbytes
    return v_idx_memmap_offset, offsets_memmap_offset, last_offset


def _write_ragged_intervals(out_dir: Path, itvs: "RaggedIntervals") -> None:
    """Write a RaggedIntervals (values/starts/ends share offsets) to out_dir as struct-of-arrays: starts/ends/values.npy + offsets.npy. Single-chunk writer used for annotation tracks (format 2.0)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # `np.memmap` cannot create zero-length files, so write raw bytes instead.
    for name, data, dt in (
        ("starts", itvs.starts.data, np.int32),
        ("ends", itvs.ends.data, np.int32),
        ("values", itvs.values.data, np.float32),
        ("offsets", itvs.values.offsets, itvs.values.offsets.dtype),
    ):
        np.ascontiguousarray(data, dtype=dt).tofile(out_dir / f"{name}.npy")


def _annot_intervals(
    regions: pl.DataFrame,
    source: "str | Path | pl.DataFrame | pl.LazyFrame",
    max_mem: int,
) -> "RaggedIntervals":
    """Build a sample-less RaggedIntervals (n_regions, None) from an annotation source.

    - bigwig path -> Rust per-region extraction (BigWigs), squeezed sample-less.
    - table path / DataFrame / LazyFrame (BED-like: chrom, chromStart, chromEnd, score)
      -> Rust COITrees overlap.
    """
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() in (
        ".bw",
        ".bigwig",
    ):
        return _annot_intervals_from_bigwig(regions, Path(source), max_mem)

    if isinstance(source, pl.LazyFrame):
        annot = source.collect()
    elif isinstance(source, pl.DataFrame):
        annot = source
    else:
        annot = sp.bed.read(str(source))

    from .._table import annot_overlap

    return annot_overlap(regions, annot)


def _annot_intervals_from_bigwig(
    regions: pl.DataFrame, path: Path, max_mem: int
) -> "RaggedIntervals":
    from seqpro.rag import Ragged

    from .._bigwig import BigWigs
    from .._ragged import RaggedIntervals

    # single pseudo-sample; collapse its sample axis to produce a sample-less track
    bw = BigWigs(name="__annot__", paths={"__annot__": str(path)})
    out_starts, out_ends, out_values, lengths = [], [], [], []
    for (contig,), part in regions.partition_by(
        "chrom", as_dict=True, maintain_order=True
    ).items():
        contig = cast(str, contig)
        starts = part["chromStart"].to_numpy()
        ends = part["chromEnd"].to_numpy()
        # (regions, 1)
        itvs = bw.intervals(contig, starts, ends, sample="__annot__")
        for r in range(part.height):
            # itvs.starts[r, 0] returns a (None,) _core.Ragged; extract flat data.
            s = itvs.starts[r, 0].to_packed()
            e = itvs.ends[r, 0].to_packed()
            v = itvs.values[r, 0].to_packed()
            s_data = s.data[s.offsets[0] : s.offsets[-1]]
            e_data = e.data[e.offsets[0] : e.offsets[-1]]
            v_data = v.data[v.offsets[0] : v.offsets[-1]]
            out_starts.append(np.asarray(s_data, dtype=np.int32))
            out_ends.append(np.asarray(e_data, dtype=np.int32))
            out_values.append(np.asarray(v_data, dtype=np.float32))
            lengths.append(len(s_data))
    flat_starts = np.concatenate(out_starts) if out_starts else np.empty(0, np.int32)
    flat_ends = np.concatenate(out_ends) if out_ends else np.empty(0, np.int32)
    flat_values = np.concatenate(out_values) if out_values else np.empty(0, np.float32)
    offsets = lengths_to_offsets(np.asarray(lengths, np.int32))
    shape = (regions.height, None)
    return RaggedIntervals(
        Ragged.from_offsets(flat_starts, shape, offsets),
        Ragged.from_offsets(flat_ends, shape, offsets),
        Ragged.from_offsets(flat_values, shape, offsets),
    )


def _write_annot_track_rust(
    out_dir: Path,
    regions: pl.DataFrame,
    path: Path,
    max_mem: int,
) -> None:
    from .._bigwig import BigWigs
    from ..genvarloader import bigwig_write_track

    out_dir.mkdir(parents=True, exist_ok=True)
    bw = BigWigs(name="__annot__", paths={"__annot__": str(path)})
    contigs: list[str] = []
    starts_l: list[int] = []
    ends_l: list[int] = []
    for chrom, s, e in zip(
        regions["chrom"].to_list(),
        regions["chromStart"].to_list(),
        regions["chromEnd"].to_list(),
    ):
        norm = normalize_contig_name(chrom, bw.contigs)
        if norm is None:
            raise ValueError(f"Contig {chrom!r} not found in bigWig {path}.")
        contigs.append(norm)
        starts_l.append(int(s))
        ends_l.append(int(e))
    bigwig_write_track(
        [str(path)],
        contigs,
        np.asarray(starts_l, dtype=np.int32),
        np.asarray(ends_l, dtype=np.int32),
        int(max_mem),
        str(out_dir),
        True,
    )


def _write_annot_track(
    out_dir: Path,
    regions: pl.DataFrame,
    source: "str | Path | pl.DataFrame | pl.LazyFrame",
    max_mem: int,
) -> None:
    """Write an annotation track, then re-encode it compactly (format 3)."""
    _write_annot_track_legacy(out_dir, regions, source, max_mem)
    encode_track_dir(out_dir)


def _write_annot_track_legacy(
    out_dir: Path,
    regions: pl.DataFrame,
    source: "str | Path | pl.DataFrame | pl.LazyFrame",
    max_mem: int,
) -> None:
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() in (
        ".bw",
        ".bigwig",
    ):
        return _write_annot_track_rust(out_dir, regions, Path(source), max_mem)
    itvs = _annot_intervals(regions, source, max_mem)
    _write_ragged_intervals(out_dir, itvs)


def _write_track_rust(
    out_dir: Path,
    bed: pl.DataFrame,
    track: "BigWigs",
    samples: list[str],
    max_mem: int,
) -> None:
    from ..genvarloader import bigwig_write_track

    out_dir.mkdir(parents=True, exist_ok=True)
    # ordered sample paths (dataset/sample order)
    paths = [track.paths[s] for s in samples]
    # vectorized contig normalization (equivalent to per-row normalize_contig_name)
    track_contigs = list(track.contigs)
    cnorm = ContigNormalizer(track_contigs)
    norm = cnorm.norm(bed["chrom"].to_list())
    if any(n is None for n in norm):
        bad = next(c for n, c in zip(norm, bed["chrom"].to_list()) if n is None)
        raise ValueError(f"Contig {bad!r} not found in bigWig track {track.name!r}.")
    contigs = [str(n) for n in norm]
    starts = np.ascontiguousarray(bed["chromStart"].to_numpy(), dtype=np.int32)
    ends = np.ascontiguousarray(bed["chromEnd"].to_numpy(), dtype=np.int32)
    bigwig_write_track(
        paths,
        contigs,
        starts,
        ends,
        int(max_mem),
        str(out_dir),
        False,
    )


def _write_track_table(
    out_dir: Path,
    bed: pl.DataFrame,
    track: "Table",
    samples: list[str],
    max_mem: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # bed is contig-grouped (sp.bed.sort). Map per-region chrom -> Table contig code.
    # Use norm() to detect absent contigs (returns None); force those to -1.
    norm = track._cnorm.norm(bed["chrom"].to_list())
    chrom_codes = track._cnorm.c_idxs(bed["chrom"].to_numpy())
    chrom_codes = np.where(np.array([n is None for n in norm]), -1, chrom_codes).astype(
        np.int32
    )
    starts = np.ascontiguousarray(bed["chromStart"].to_numpy(), dtype=np.int32)
    ends = np.ascontiguousarray(bed["chromEnd"].to_numpy(), dtype=np.int32)
    track._rust.write_track(
        str(out_dir),
        np.ascontiguousarray(chrom_codes, dtype=np.int32),
        starts,
        ends,
        track._sample_codes(samples),
        int(max_mem),
    )


def _write_track(
    out_dir: Path,
    bed: pl.DataFrame,
    track: "IntervalTrack",
    samples: list[str] | None,
    max_mem: int,
) -> None:
    """Write a per-sample track, then re-encode it compactly (format 3)."""
    _write_track_legacy(out_dir, bed, track, samples, max_mem)
    encode_track_dir(out_dir)


def _source_names(tr: "IntervalTrack | MultiTrackSource") -> list[str]:
    """The track names a source writes: ``names + hap_names`` for a multi-track source."""
    from .._types import is_multi_track

    if is_multi_track(tr):
        return [*tr.names, *tr.hap_names]
    return [cast("IntervalTrack", tr).name]


def _source_dirs(root: Path, tr: "IntervalTrack | MultiTrackSource") -> dict[str, Path]:
    """The output directory of each track name of a source, under dataset ``root``.

    Per-sample tracks go to ``intervals/<name>``, per-haplotype tracks (a multi-track
    source's ``hap_names``) to ``hap_intervals/<name>``.
    """
    from .._types import is_multi_track

    if not is_multi_track(tr):
        return {n: root / "intervals" / n for n in _source_names(tr)}
    return {n: root / "intervals" / n for n in tr.names} | {
        n: root / "hap_intervals" / n for n in tr.hap_names
    }


def _hap_ploidy(tracks: "Sequence[IntervalTrack | MultiTrackSource]") -> int | None:
    """The ploidy of the sources' per-haplotype tracks, or None if they have none."""
    from .._types import is_multi_track

    ps = {
        t.hap_ploidy
        for t in tracks
        if is_multi_track(t) and t.hap_names and t.hap_ploidy is not None
    }
    if len(ps) > 1:
        raise ValueError(
            f"per-haplotype tracks of different ploidy in one call: {sorted(ps)}."
        )
    return next(iter(ps), None)


def _check_hap_ploidy(
    tracks: "Sequence[IntervalTrack | MultiTrackSource]", ploidy: int | None
) -> None:
    """Raise unless every per-haplotype track's ploidy equals the variants' ``ploidy``.

    ``ploidy`` None means the dataset has no variants.
    """
    from .._types import is_multi_track

    hp = _hap_ploidy(tracks)
    if hp is None:
        return
    hap_names = [n for t in tracks if is_multi_track(t) for n in t.hap_names]
    if ploidy is None:
        raise ValueError(
            f"per-haplotype tracks need variants (tracks {hap_names}): each haplotype's"
            " signal is realigned onto its own haplotype."
        )
    if hp != ploidy:
        raise ValueError(
            f"per-haplotype tracks {hap_names} have ploidy {hp} (the length of their"
            f" `haps` tuples) but the variants have ploidy {ploidy}."
        )


def _write_source(
    root: Path,
    tr: "IntervalTrack | MultiTrackSource",
    bed: pl.DataFrame,
    samples: list[str],
    max_mem: int,
    *,
    atomic: bool,
    overwrite: bool = False,
) -> None:
    """Write every track of one source under dataset ``root``.

    With ``atomic``, each track directory is built in a private temp dir and published
    by :func:`atomic_dir`. A multi-track source's directories are published only after
    every one is written, one ``os.replace`` each: each is atomic, the set is not.
    Otherwise they are written in place.
    """
    from .._types import is_multi_track

    dirs = _source_dirs(root, tr)
    if not is_multi_track(tr):
        (out_dir,) = dirs.values()
        track = cast("IntervalTrack", tr)
        if atomic:
            # atomic_dir's FileLock sits next to the destination
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            with atomic_dir(out_dir, overwrite=overwrite) as tmp:
                _write_track(tmp, bed, track, samples, max_mem)
        else:
            _write_track(out_dir, bed, track, samples, max_mem)
        return
    if missing := (set(samples) - set(tr.samples)):
        raise ValueError(f"Samples {missing} not found in track.")
    with ExitStack() as stack:
        if atomic:
            tmp_dirs: dict[str, Path] = {}
            for n, d in dirs.items():
                d.parent.mkdir(parents=True, exist_ok=True)
                tmp_dirs[n] = stack.enter_context(atomic_dir(d, overwrite=overwrite))
        else:
            tmp_dirs = dirs
            for d in dirs.values():
                d.mkdir(parents=True)
        tr._write_tracks(tmp_dirs, bed, samples, max_mem)


def _write_track_legacy(
    out_dir: Path,
    bed: pl.DataFrame,
    track: "IntervalTrack",
    samples: list[str] | None,
    max_mem: int,
):
    from .._bigwig import BigWigs
    from .._table import Table

    if isinstance(track, BigWigs):
        _samples = samples if samples is not None else track.samples
        if missing := (set(_samples) - set(track.samples)):
            raise ValueError(f"Samples {missing} not found in track.")
        return _write_track_rust(out_dir, bed, track, _samples, max_mem)
    if isinstance(track, Table):
        _samples = samples if samples is not None else track.samples
        if missing := (set(_samples) - set(track.samples)):
            raise ValueError(f"Samples {missing} not found in track.")
        return _write_track_table(out_dir, bed, track, _samples, max_mem)
    raise TypeError(
        f"Unsupported track type {type(track).__name__!r}; "
        "tracks must be a genvarloader.BigWigs or genvarloader.Table."
    )
