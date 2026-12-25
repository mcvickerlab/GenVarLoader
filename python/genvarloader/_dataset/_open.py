"""``OpenRequest`` — staged construction for :meth:`Dataset.open`.

``Dataset.open`` is a thin facade that packages its arguments into an
:class:`OpenRequest` and calls :meth:`OpenRequest.resolve`. The resolution
stages live as small helpers on this class so each step can be read and
reasoned about in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import polars as pl
from genoray._contigs import ContigNormalizer
from loguru import logger
from numpy.typing import NDArray

from ._indexing import DatasetIndexer
from ._reconstruct import (
    Haps,
    Ref,
    Svar1Haps,
    Tracks,
    TrackType,
    _build_reconstructor,
)
from ._recipe import Svar3Recipe, WrittenRecipe
from ._reference import Reference
from ._utils import bed_to_regions
from ._validate import validate_dataset
from ._write import Metadata, _check_dataset_format_version

if TYPE_CHECKING:
    from ._impl import RaggedDataset


_py_open = open


SeqsKind = Literal["haplotypes", "reference", "annotated", "variants"] | None


@dataclass(frozen=True, slots=True)
class OpenRequest:
    """Parsed, validated arguments for opening a dataset.

    Construct directly or via :meth:`Dataset.open`. Call :meth:`resolve` to
    produce the dataset.
    """

    path: Path
    reference: str | Path | Reference | None = None
    jitter: int = 0
    rng: int | np.random.Generator | None = False
    deterministic: bool = True
    rc_neg: bool = True
    min_af: float | None = None
    max_af: float | None = None
    region_names: str | None = None
    splice_info: str | tuple[str, str] | None = None
    var_filter: Literal["exonic"] | None = None
    svar: str | Path | None = None
    svar2: str | Path | None = None
    svar3: str | Path | None = None
    var_fields: list[str] | None = None

    def resolve(self) -> RaggedDataset:
        """Resolve the request into a :class:`Dataset`."""
        self._validate_path()
        metadata = self._load_metadata()
        self._verify_variants_fingerprint(metadata)
        idxer, bed, regions = self._build_indexer(metadata)
        self._warn_truncated_tracks(metadata, regions)
        reference = self._resolve_reference(metadata.contigs)
        seqs = self._build_seqs(metadata, reference, regions)
        tracks = self._build_tracks(
            len(regions), len(metadata.samples), metadata.ploidy
        )

        if seqs is None and tracks is None:
            raise RuntimeError(
                "Malformed dataset: neither genotypes nor intervals found."
            )

        seqs_kind = self._initial_seqs_kind(seqs)
        recon = _build_reconstructor(seqs, tracks, seqs_kind)

        self._check_reference_bounds(bed, seqs, reference)

        dataset = self._assemble_dataset(
            metadata=metadata,
            bed=bed,
            regions=regions,
            idxer=idxer,
            seqs=seqs,
            tracks=tracks,
            seqs_kind=seqs_kind,
            recon=recon,
        )

        dataset = self._apply_post_settings(dataset)

        logger.info(f"Opened dataset:\n{dataset}")
        return dataset

    # ---- stages ----

    def _validate_path(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} does not exist.")

    def _load_metadata(self) -> Metadata:
        with _py_open(self.path / "metadata.json") as f:
            metadata = Metadata.model_validate_json(f.read())
        _check_dataset_format_version(metadata, self.path)
        validate_dataset(metadata, self.path)
        return metadata

    def _verify_variants_fingerprint(self, metadata: Metadata) -> None:
        """Verify the hardlinked variants.arrow still matches what was recorded.

        Absent fingerprints (datasets written before the field existed) skip the
        check, mirroring the pre-0.25.0 svar_link migration path.

        Args:
            metadata: The dataset's parsed metadata.

        Raises:
            ValueError: If the recorded fingerprint does not match the file.
        """
        fp = metadata.variants_fingerprint
        if fp is None:
            return
        va = self.path / "genotypes" / "variants.arrow"
        if not va.exists():
            raise ValueError(
                f"Dataset at {self.path}: metadata.json records a "
                f"variants_fingerprint but genotypes/variants.arrow is missing. "
                f"The variant index (hardlinked from the source dataset) was "
                f"deleted or moved out of band; variant indices cannot be "
                f"resolved without it. Rebuild the dataset."
            )
        from .._fasta_cache import fingerprint as _fingerprint

        if va.stat().st_size != fp.size_bytes or _fingerprint(va).digest != fp.digest:
            raise ValueError(
                f"Dataset at {self.path}: genotypes/variants.arrow does not match the "
                f"fingerprint recorded when the dataset was created. The variant index "
                f"was modified out of band; variant indices would resolve against the "
                f"wrong table. Rebuild the dataset."
            )

    def _build_indexer(
        self, metadata: Metadata
    ) -> tuple[DatasetIndexer, pl.DataFrame, NDArray[np.int32]]:
        bed = pl.read_ipc(self.path / "input_regions.arrow")
        return _indexer_from_bed(bed, metadata, self.region_names)

    def _resolve_reference(self, contigs: list[str]) -> Reference | None:
        if isinstance(self.reference, (str, Path)):
            return Reference.from_path(self.reference, contigs)
        return self.reference

    def _has_genotypes(self) -> bool:
        return (self.path / "genotypes").exists()

    def _has_intervals(self) -> bool:
        return any(
            (self.path / d).exists()
            for d in ("intervals", "annot_intervals", "hap_intervals")
        )

    def _build_seqs(
        self,
        metadata: Metadata,
        reference: Reference | None,
        regions: NDArray[np.int32],
    ) -> Haps | Ref | None:
        if self._has_genotypes():
            if metadata.ploidy is None:
                raise ValueError("Malformed dataset: found genotypes but not ploidy.")
            svar2_meta = self.path / "genotypes" / "svar2_ranges" / "svar2_meta.json"
            svar3_meta = self.path / "genotypes" / "svar3_meta.json"
            seqs: Haps | Ref | None
            if svar3_meta.exists():
                from ._svar3_haps import Svar3Haps

                seqs = Svar3Haps.from_path(
                    path=self.path,
                    reference=reference,
                    samples=metadata.samples,
                    ploidy=metadata.ploidy,
                    svar3_link=metadata.svar3_link,
                    svar3_override=self.svar3,
                    contigs=metadata.contigs,
                    regions=regions,
                    min_af=self.min_af,
                    max_af=self.max_af,
                    max_jitter=metadata.max_jitter,
                    var_fields=self.var_fields,
                )
            elif svar2_meta.exists():
                from ._svar2_haps import Svar2Haps

                seqs = Svar2Haps.from_path(
                    path=self.path,
                    reference=reference,
                    samples=metadata.samples,
                    ploidy=metadata.ploidy,
                    svar2_link=metadata.svar2_link,
                    svar2_override=self.svar2,
                    contigs=metadata.contigs,
                    min_af=self.min_af,
                    max_af=self.max_af,
                    max_jitter=metadata.max_jitter,
                    var_fields=self.var_fields,
                )
            else:
                seqs = Svar1Haps.from_path(
                    path=self.path,
                    reference=reference,
                    regions=regions,
                    samples=metadata.samples,
                    ploidy=metadata.ploidy,
                    version=metadata.version,
                    svar_link=metadata.svar_link,
                    svar_override=self.svar,
                    min_af=self.min_af,
                    max_af=self.max_af,
                    var_fields=self.var_fields,
                )
            if reference is None:
                if svar2_meta.exists() or svar3_meta.exists():
                    logger.warning(
                        "No reference: dataset only has genotypes but no reference was given."
                        " SVAR2/SVAR3 sequence outputs (including variants) need reference=;"
                        " only tracks can be read."
                    )
                else:
                    logger.warning(
                        "No reference: dataset only has genotypes but no reference was given."
                        " Resulting dataset can only support :code:`.with_seqs('variants')` to return RaggedVariants."
                    )
            return seqs
        if reference is not None:
            return Ref(reference=reference)
        return None

    def _build_tracks(
        self, n_regions: int, n_samples: int, ploidy: int | None
    ) -> Tracks | None:
        if not self._has_intervals():
            return None
        tracks = Tracks.from_path(self.path, n_regions, n_samples)
        # a per-haplotype track's rows are (r*S + s)*P + p: its stored ploidy must be
        # the dataset's, or every row past the first sample would be misread
        if bad := {n: p for n, p in tracks.hap_ploidy.items() if p != ploidy}:
            raise ValueError(
                "Per-haplotype tracks do not match the dataset's ploidy"
                f" {ploidy}: "
                + ", ".join(
                    f"{n!r} has ploidy {p} (hap_intervals/{n}/meta.json)"
                    for n, p in bad.items()
                )
            )
        # per-haplotype tracks are served only on realigned haplotypes: they stay
        # inactive until named in `with_tracks`
        return tracks.with_tracks(
            [n for n, t in tracks.available_tracks.items() if t is not TrackType.HAP]
        )

    def _warn_truncated_tracks(
        self, metadata: Metadata, regions: NDArray[np.int32]
    ) -> None:
        """Warn when a dataset's stored track windows were truncated below the input regions (variant+track datasets written before the chromEnd-floor fix).

        Such datasets silently drop track signal past each region's
        rightmost variant and must be rewritten with ``gvl.write``/``gvl.update``.
        """
        if not (self._has_genotypes() and self._has_intervals()):
            return
        stored = np.load(self.path / "regions.npy", mmap_mode="r")
        floor = regions[:, 2] + (metadata.max_jitter or 0)
        if bool((stored[:, 2] < floor).any()):
            logger.warning(
                f"Dataset at {self.path} (written by genvarloader "
                f"{metadata.version}) has track windows truncated below its input "
                f"regions: track signal past each region's rightmost variant is "
                f"missing. Rewrite with `gvl.write` / `gvl.update` to fix."
            )

    @staticmethod
    def _initial_seqs_kind(seqs: Haps | Ref | None) -> SeqsKind:
        # Default view kind for each storage shape.
        if isinstance(seqs, Haps):
            # Without a reference we can't reconstruct haplotypes; the only
            # sequence view Haps.to_kind allows is RaggedVariants.
            return "haplotypes" if seqs.reference is not None else "variants"
        if isinstance(seqs, Ref):
            return "reference"
        return None

    @staticmethod
    def _check_reference_bounds(
        bed: pl.DataFrame, seqs: Haps | Ref | None, reference: Reference | None
    ) -> None:
        if seqs is None or reference is None:
            return
        cnorm = ContigNormalizer(reference.contigs)
        contig_lengths = dict(zip(reference.contigs, np.diff(reference.offsets)))
        ds_contigs = bed["chrom"].unique().to_list()
        normed_contigs = cnorm.norm(ds_contigs)
        if any(c is None for c in normed_contigs):
            raise ValueError(
                "Some regions in the dataset can not be mapped to a contig in the reference genome."
            )
        normed_contigs = cast(list[str], normed_contigs)
        replacer = {
            c: contig_lengths[norm_c] for c, norm_c in zip(ds_contigs, normed_contigs)
        }
        out_of_bounds = bed.select(
            (pl.col("chromStart") >= pl.col("chrom").replace_strict(replacer)).any()
        ).item()
        if out_of_bounds:
            logger.warning(
                "Some regions in the dataset have a start coordinate that is out"
                " of bounds for the reference genome provided. This may happen if"
                " the dataset's regions are for a different reference genome."
            )

    def _assemble_dataset(
        self,
        metadata: Metadata,
        bed: pl.DataFrame,
        regions: NDArray[np.int32],
        idxer: DatasetIndexer,
        seqs: Haps | Ref | None,
        tracks: Tracks | None,
        seqs_kind: SeqsKind,
        recon,
    ) -> RaggedDataset:
        return _assemble(
            path=self.path,
            metadata=metadata,
            bed=bed,
            regions=regions,
            idxer=idxer,
            seqs=seqs,
            tracks=tracks,
            seqs_kind=seqs_kind,
            recon=recon,
            jitter=self.jitter,
            rc_neg=self.rc_neg,
            deterministic=self.deterministic,
            rng=self.rng,
            recipe=WrittenRecipe(
                self.path,
                svar3=_opt_path(self.svar3),
                svar2=_opt_path(self.svar2),
                svar=_opt_path(self.svar),
                region_names=self.region_names,
                # A list (as JSON configs give it) keeps the recipe hashable.
                splice_info=tuple(self.splice_info)  # type: ignore[arg-type]
                if isinstance(self.splice_info, list)
                else self.splice_info,
            ),
        )

    def _apply_post_settings(self, dataset: RaggedDataset) -> RaggedDataset:
        return _post_settings(dataset, self.splice_info, self.var_filter)


def _opt_path(p: str | Path | None) -> Path | None:
    return None if p is None else Path(p)


# ---- stages shared with ``Svar3OpenRequest`` (``_from_svar3.py``) ----


def _indexer_from_bed(
    bed: pl.DataFrame, metadata: Metadata, region_names: str | None
) -> tuple[DatasetIndexer, pl.DataFrame, NDArray[np.int32]]:
    """Build the indexer and sorted regions from the input regions.

    Args:
        bed: The input regions in input order, with an ``r_idx_map`` column
            mapping each input row to its sorted row.
        metadata: The dataset's metadata (samples and contigs).
        region_names: The ``bed`` column holding region names, if any.

    Returns:
        The indexer, ``bed`` without ``r_idx_map``, and the ``(R, 4)`` sorted
        regions.
    """
    _region_names = None if region_names is None else bed[region_names].to_list()
    r_idx_map = bed["r_idx_map"].to_numpy().astype(np.intp)
    idxer = DatasetIndexer.from_region_and_sample_idxs(
        r_idxs=r_idx_map,
        s_idxs=np.arange(len(metadata.samples)),
        samples=metadata.samples,
        regions=_region_names,
    )
    bed = bed.drop("r_idx_map")
    # Follow the map rather than sorting again: the sort is unstable, so a second
    # one may order rows with equal coordinates (e.g. opposite strands) differently.
    sorted_bed = bed[np.argsort(r_idx_map)]
    regions = bed_to_regions(sorted_bed, ContigNormalizer(metadata.contigs))
    return idxer, bed, regions


def _assemble(
    *,
    path: Path,
    metadata: Metadata,
    bed: pl.DataFrame,
    regions: NDArray[np.int32],
    idxer: DatasetIndexer,
    seqs: Haps | Ref | None,
    tracks: Tracks | None,
    seqs_kind: SeqsKind,
    recon,
    jitter: int,
    rc_neg: bool,
    deterministic: bool,
    rng: int | np.random.Generator | None,
    recipe: WrittenRecipe | Svar3Recipe,
) -> RaggedDataset:
    """Assemble the opened dataset (ragged output, no post settings).

    Raises:
        ValueError: If ``jitter`` is negative or above ``metadata.max_jitter``,
            or ``metadata.max_jitter`` is negative.
    """
    from ._impl import RaggedDataset

    dataset = RaggedDataset(
        path=path,
        output_length="ragged",
        max_jitter=metadata.max_jitter,
        jitter=jitter,
        contigs=metadata.contigs,
        return_indices=False,
        rc_neg=rc_neg,
        deterministic=deterministic,
        _idxer=idxer,
        _sp_idxer=None,
        _full_bed=bed,
        _spliced_bed=None,
        _full_regions=regions,
        _seqs=seqs,
        _tracks=tracks,
        _seqs_kind=seqs_kind,
        _recon=recon,
        _rng=np.random.default_rng(rng),
        _recipe=recipe,
    )
    dataset._check_valid_state()
    return dataset


def _post_settings(
    dataset: RaggedDataset,
    splice_info: str | tuple[str, str] | None,
    var_filter: Literal["exonic"] | None,
) -> RaggedDataset:
    """Apply the open-time ``splice_info`` / ``var_filter`` settings."""
    if splice_info is None and var_filter is None:
        return dataset
    # splice_info is only valid with haplotypes/reference sequence types.
    # If the dataset still has the default "variants" sequence type (i.e.
    # the caller hasn't called with_seqs yet), promote to "haplotypes" so
    # _check_valid_state() doesn't reject splice_info=... up front.
    if (
        splice_info is not None
        and isinstance(dataset._seqs, Haps)
        and dataset.sequence_type == "variants"
    ):
        dataset = dataset.with_seqs("haplotypes")
    return dataset.with_settings(splice_info=splice_info, var_filter=var_filter)
