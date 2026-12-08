"""``Svar3OpenRequest`` — staged construction for :meth:`Dataset.from_svar3`.

The write-free sibling of :class:`~._open.OpenRequest`: instead of reading a
dataset directory's ``metadata.json``, ``input_regions.arrow`` and
``genotypes/svar3_meta.json``, every stage computes the same values in memory
from the ``.svar3`` store and the BED regions, exactly as
:func:`gvl.write <genvarloader.write>` would have stored them (``_prep_bed``,
``_svar3_contig_map``). The fetch bound is not computed here: ``Svar3Haps``
gets ``windows=None`` and computes it per batch, so opening never scans the
cohort.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import seqpro as sp
from loguru import logger
from numpy.typing import NDArray

from ._open import OpenRequest, _assemble, _indexer_from_bed, _post_settings
from ._reconstruct import _build_reconstructor
from ._recipe import Svar3Recipe
from ._reference import Reference
from ._write import Metadata, _prep_bed, _svar3_contig_map

if TYPE_CHECKING:
    import genoray

    from ..genvarloader import Svar3Store
    from ._impl import RaggedDataset
    from ._svar3_haps import Svar3Haps


@dataclass(frozen=True, slots=True)
class Svar3OpenRequest:
    """Parsed arguments for :meth:`Dataset.from_svar3`. Call :meth:`resolve`."""

    svar3: "str | Path | genoray.SparseVar3"
    regions: str | Path | pl.DataFrame
    reference: str | Path | Reference
    samples: list[str] | None = None
    max_jitter: int = 0
    region_names: str | None = None
    splice_info: str | tuple[str, str] | None = None
    jitter: int = 0
    rng: int | np.random.Generator | None = False
    deterministic: bool = True
    rc_neg: bool = True
    var_fields: list[str] | None = None

    def resolve(self) -> RaggedDataset:
        """Resolve the request into a :class:`Dataset`.

        Raises:
            ValueError: If ``reference`` is None, ``max_jitter`` is negative,
                ``jitter`` is negative or above ``max_jitter``, or ``var_fields``
                names a field the store does not have.
        """
        from ..genvarloader import Svar3Store

        if self.max_jitter < 0:
            raise ValueError(
                f"max_jitter ({self.max_jitter}) must be a non-negative integer."
            )
        path = self._store_path()
        store = Svar3Store(str(path))
        input_bed = self._read_regions()
        metadata, input_to_sorted = self._metadata(store, input_bed)
        idxer, bed, regions = _indexer_from_bed(
            input_bed.with_columns(r_idx_map=pl.Series(input_to_sorted)),
            metadata,
            self.region_names,
        )
        reference = self._resolve_reference(metadata.contigs)
        seqs = self._build_seqs(path, store, metadata, reference, bed, regions)

        seqs_kind = OpenRequest._initial_seqs_kind(seqs)
        recon = _build_reconstructor(seqs, None, seqs_kind)
        OpenRequest._check_reference_bounds(bed, seqs, reference)

        dataset = _assemble(
            path=path,
            metadata=metadata,
            bed=bed,
            regions=regions,
            idxer=idxer,
            seqs=seqs,
            tracks=None,
            seqs_kind=seqs_kind,
            recon=recon,
            jitter=self.jitter,
            rc_neg=self.rc_neg,
            deterministic=self.deterministic,
            rng=self.rng,
            recipe=Svar3Recipe(
                svar3=path,
                regions=input_bed,
                samples=metadata.samples,
                max_jitter=self.max_jitter,
                region_names=self.region_names,
                splice_info=self.splice_info,
            ),
        )
        dataset = _post_settings(dataset, self.splice_info, None)

        logger.info(f"Opened dataset:\n{dataset}")
        return dataset

    # ---- stages ----

    def _store_path(self) -> Path:
        svar3 = self.svar3
        path = Path(svar3) if isinstance(svar3, (str, Path)) else Path(svar3.path)
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist.")
        return path

    def _read_regions(self) -> pl.DataFrame:
        if isinstance(self.regions, (str, Path)):
            return sp.bed.read(self.regions)
        return self.regions

    def _metadata(
        self, store: Svar3Store, bed: pl.DataFrame
    ) -> tuple[Metadata, NDArray[np.intp]]:
        """What ``gvl.write`` would record in ``metadata.json``, and the input->sorted row map."""
        _, contigs, input_to_sorted = _prep_bed(bed)
        return Metadata(
            samples=self._samples(list(store.samples())),
            contigs=contigs,
            n_regions=bed.height,
            ploidy=int(store.ploidy()),
            max_jitter=self.max_jitter,
        ), input_to_sorted

    def _samples(self, store_samples: list[str]) -> list[str]:
        if len(set(store_samples)) != len(store_samples):
            raise ValueError(
                "The .svar3 store has duplicate sample names, so haplotypes cannot be"
                " assigned unambiguously."
            )
        if self.samples is None:
            return store_samples
        samples = list(self.samples)
        if len(set(samples)) != len(samples):
            dupes = sorted(s for s, n in Counter(samples).items() if n > 1)
            raise ValueError(f"samples has duplicate names: {dupes}.")
        have = set(store_samples)
        if missing := [s for s in samples if s not in have]:
            raise ValueError(f"Samples {missing} not found in the .svar3 store.")
        return samples

    def _resolve_reference(self, contigs: list[str]) -> Reference:
        if self.reference is None:
            raise ValueError(
                "Dataset.from_svar3 needs reference=: haplotypes are built from it,"
                " and variants read each deletion's anchor base and REF allele from it."
            )
        if isinstance(self.reference, (str, Path)):
            return Reference.from_path(self.reference, contigs)
        return self.reference

    def _build_seqs(
        self,
        path: Path,
        store: Svar3Store,
        metadata: Metadata,
        reference: Reference,
        bed: pl.DataFrame,
        regions: NDArray[np.int32],
    ) -> Svar3Haps:
        from ._svar3_haps import Svar3Haps

        assert metadata.ploidy is not None
        seqs = Svar3Haps.from_store(
            path=path,
            store=store,
            store_path=path,
            store_samples=list(store.samples()),
            contig_map=_svar3_contig_map(bed, list(store.store_contigs())),
            reference=reference,
            samples=metadata.samples,
            ploidy=metadata.ploidy,
            contigs=metadata.contigs,
            regions=regions,
            windows=None,
            max_jitter=metadata.max_jitter,
            var_fields=self.var_fields,
        )
        return seqs
