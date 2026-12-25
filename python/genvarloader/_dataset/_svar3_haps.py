"""SVAR3-backed haplotype reconstructor (dataset read dispatch, unspliced).

``Svar3Haps`` is the SVAR3 sibling of :class:`Svar1Haps` and
:class:`Svar2Haps`; it shares only the :class:`Haps` role. An SVAR3-backed
dataset stores no per-region genotypes (``_write._write_from_svar3`` writes
just ``genotypes/svar3_meta.json`` and the extended ``regions.npy``): every
read queries the ``.svar3`` store for each ``(query, haplotype)`` cell and
feeds the calls to the shared Rust reconstruct kernel.

Output is byte-identical to SVAR1 over the same data. For that the kernel gets
the calls SVAR1 would have *stored* for the region, not just the ones in the
read window: see ``src/svar3/reconstruct.rs``. Each query therefore carries a
``windows`` row ``(fetch_start, walk_end, fetch_end)`` (:meth:`Svar3Haps._windows_for`):
built at open from ``regions.npy`` and the input regions for a written dataset,
or per batch when no ``fetch_end`` is stored.

Supported: ``with_seqs("haplotypes")`` / ``"reference"`` with any output length,
jitter, ``deterministic`` and ``rc_neg``, spliced haplotypes (``splice_info``)
and ``var_filter="exonic"`` (only the calls inside each region, or each exon
when spliced, are applied, as SVAR1 does). With ``with_seqs(HapOpt(deferred=True))`` (or a
``HapOpt(device=...)``) haplotypes come back as a :class:`HapPayload` planned by the
same Rust core (``plan_svar3_haplotype_segments``) instead of bytes.
``with_seqs("variants")`` returns each cell's calls (``alt``, ``ilen``, ``start``,
``ref``, and any INFO/FORMAT field the store was converted with; see
``_svar3_variants.py``), the same calls the haplotype walk applies, with
``var_filter="exonic"``, ``dummy_variant``, ``unphased_union`` and
flank tokens (``VariantsOpt(flank_length=...)``, reference or haplotype source).
``with_seqs(VarWindowOpt(...))`` returns the same calls as flat variant windows,
built on the CPU or, with ``deferred=True`` / ``device=``, as a ``WindowPayload``
(``_svar3_variants.py``). Haplotype-source flanks see only the row's own calls (after ``var_filter``).
Every output needs a reference: a deletion's ALT anchor base and the ``ref``
field are read from it. Everything else (annotated haps, spliced variant
windows, haplotype-source flanks with ``unphased_union`` or a deferred/device
build, haplotype-realigned tracks with the exonic filter) raises ``ValueError``; so do the deprecated ``min_af``/``max_af``,
which SVAR3 never supports.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, cast

import numpy as np
from genoray._types import POS_TYPE
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._flat import _Flat
from .._ragged import RaggedAnnotatedHaps
from .._threads import should_parallelize
from .._utils import lengths_to_offsets
from .._gpu._hap_exec import SEG_ALT
from .._gpu._hap_payload import HapPayload
from ..genvarloader import (
    Svar3Store,
    plan_svar3_haplotype_segments,
    realign_tracks_from_svar3,
    reconstruct_haplotypes_from_svar3,
    reconstruct_haplotypes_spliced_from_svar3,
    svar3_fetch_ends_rows,
    svar3_hap_diffs,
)
from ._flat_variants import FlatVariantWindows
from ._haps import _H, Haps
from ._intervals import intervals_to_tracks
from ._landmarks import LandmarkBatch
from ._options import HapOpt
from ._protocol import TrackRealigner
from ._rag_variants import RaggedVariants
from ._reference import Reference
from ._svar3_link import Svar3Link, _resolve_svar3, _verify_svar3_fingerprint
from ._svar3_variants import (
    svar3_variant_payload,
    svar3_variant_windows_flat,
    svar3_variants_flat,
)

if TYPE_CHECKING:
    from .._ragged import RaggedIntervals
    from ._splice import SplicePlan


_DEFAULT_VAR_FIELDS = ["alt", "ilen", "start"]
_BUILTIN_VAR_FIELDS = ["alt", "ilen", "start", "ref"]
"""Variant fields every SVAR3 dataset can emit (``ref`` is read from the reference)."""


NO_REFERENCE_MSG = (
    "SVAR3 (.svar3) datasets need reference= at Dataset.open: haplotypes are"
    " built from it, and variants read each deletion's anchor base and the REF"
    " allele from it."
)
"""Error for any sequence output of an SVAR3 dataset opened without a reference."""


def _unpickle_svar3_haps(cls: type["Svar3Haps"], state: dict) -> "Svar3Haps":
    """Rebuild a pickled :class:`Svar3Haps` on a freshly opened store."""
    return cls(store=Svar3Store(str(state["store_path"])), **state)


def _store_field_keys(store: "Svar3Store") -> dict[str, np.dtype]:
    """The store's INFO/FORMAT fields as ``var_fields`` keys, with their stored dtypes.

    A key is the bare field name, or ``INFO/<name>`` / ``FORMAT/<name>`` when
    the name is stored as both (genoray's ``available_fields`` keys, which the
    ``svar3_variants`` FFI resolves) or is a builtin field name. Store order.
    """
    stored = store.fields()
    counts: dict[str, int] = {}
    for name, *_ in stored:
        counts[name] = counts.get(name, 0) + 1
    return {
        (
            name
            if counts[name] == 1 and name not in _BUILTIN_VAR_FIELDS
            else f"{category}/{name}"
        ): np.dtype(dtype)
        for name, category, dtype, _ in stored
    }


def _unsupported(what: str) -> NoReturn:
    raise ValueError(f"{what} is not supported for SVAR3 (.svar3) datasets yet.")


AF_UNSUPPORTED_MSG = (
    "min_af/max_af are deprecated and not supported for SVAR3 (.svar3) datasets:"
    " filter the VCF/BCF before conversion instead (e.g. bcftools view -i 'AF>=0.1')."
)


def reject_af(min_af: float | bool | None, max_af: float | bool | None) -> None:
    """Raise for any ``min_af``/``max_af``: SVAR3 has no allele-frequency filter.

    Raises:
        ValueError: ``min_af`` or ``max_af`` is not None.
    """
    if min_af is not None or max_af is not None:
        raise ValueError(AF_UNSUPPORTED_MSG)


@dataclass(kw_only=True, slots=True)
class Svar3Haps(Haps[_H]):
    """Read-time SVAR3 haplotype reconstructor. See the module docstring."""

    store: "Svar3Store"
    """Query handle on the ``.svar3`` store, opened for the mapped contigs."""
    store_path: Path
    """The resolved ``.svar3`` store directory."""
    ds_contigs: list[str]
    """The dataset's contig names (``regions[:, 0]`` indexes into this)."""
    contig_map: dict[str, str]
    """Dataset contig -> store contig. A dataset contig absent here has no store
    contig, so every haplotype on it is the reference."""
    sample_haps: NDArray[np.uint32]
    """``(S, P)`` store haplotype index of each dataset sample's ploids."""
    input_regions: NDArray[np.int32]
    """``(R, 3)`` sorted input regions ``(contig, start, end)``, without jitter."""
    max_jitter: int
    """The dataset's max_jitter."""
    windows: NDArray[np.int32] | None
    """``(R, 3)`` per-region ``(fetch_start, walk_end, fetch_end)``, i.e.
    ``(start - max_jitter, end + max_jitter, svar3_fetch_ends(...))`` (from
    ``regions.npy``), or None to compute them per batch (:meth:`_windows_for`).

    ``fetch_end`` is a store query bound only; it never changes output.
    Per-haplotype truncation is ``walk_keep_len``."""
    ploidy: int
    """The store's ploidy (backs :attr:`stored_ploidy`)."""
    hap_opt: HapOpt = field(default_factory=HapOpt)
    """How haplotypes are built (CPU, deferred ``HapPayload`` or on a device) and
    whether they are translated. Set via ``with_seqs(HapOpt(...))``; the single
    source of truth for the eager / deferred / device / translate paths."""
    _ds_to_store: list[str | None] = field(init=False)
    """``ds_contigs`` mapped through :attr:`contig_map`, parallel to ``ds_contigs``."""
    _field_dtypes: dict[str, np.dtype] = field(init=False)
    """Stored INFO/FORMAT field key -> stored dtype (see :func:`_store_field_keys`)."""

    def __post_init__(self):
        R, S = len(self.input_regions), len(self.sample_haps)
        # SVAR3 cannot count variants without querying; mirror SVAR2's zero-stride
        # placeholder (shape is what callers read).
        self.n_variants = np.broadcast_to(np.zeros((), np.int32), (R, S, self.ploidy))
        self._field_dtypes = _store_field_keys(self.store)
        self.available_var_fields = [*_BUILTIN_VAR_FIELDS, *self._field_dtypes]
        self._ds_to_store = [self.contig_map.get(c) for c in self.ds_contigs]

    def __reduce__(self):
        """Pickle every init field but :attr:`store`; unpickling reopens the store.

        The Rust store handle cannot be pickled (nor shared across processes):
        spawned DataLoader workers get a fresh ``Svar3Store(store_path)``.
        """
        state = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.init and f.name != "store"
        }
        return (_unpickle_svar3_haps, (type(self), state))

    @property
    def hap_deferred(self) -> bool:
        """Whether :attr:`hap_opt` builds haplotypes as a ``HapPayload`` (deferred or on a device)."""
        return self.hap_opt.on_device

    # ---- backend-agnostic query surface (see Haps) ----

    @property
    def stored_ploidy(self) -> int:
        """Ploidy as laid out in the ``.svar3`` store."""
        return self.ploidy

    @property
    def has_ref_alleles(self) -> bool:
        """Whether REF alleles can be emitted: they are read from the reference."""
        return self.reference is not None

    @property
    def has_dosages(self) -> bool:
        """SVAR3 reads do not emit dosages."""
        return False

    def var_field_dtype(self, field: str) -> np.dtype:
        """The dtype of a scalar variant field.

        A stored INFO/FORMAT field has the dtype it was stored with.

        Raises:
            KeyError: For ``alt``/``ref`` (no scalar dtype) or an unknown field.
        """
        if field in ("alt", "ref"):
            raise KeyError(
                f"{field!r} is a variable-length allele field with no scalar dtype;"
                " size it from its byte payload instead."
            )
        if field == "start":
            return np.dtype(POS_TYPE)
        if field == "ilen":
            return np.dtype(np.int32)
        if field in self._field_dtypes:
            return self._field_dtypes[field]
        raise KeyError(f"no scalar dtype for variant field {field!r} on SVAR3")

    def measure_variant_payload(
        self, idx: NDArray[np.integer], regions: NDArray[np.integer]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """Per-query record count, REF span and ALT bytes, summed over ploidy.

        See :func:`~._svar3_variants.svar3_variant_payload`.
        """
        return svar3_variant_payload(self, np.asarray(idx, np.intp), regions)

    def ref_allele_bytes(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.integer],
        payload: "tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]] | None" = None,
    ) -> NDArray[np.int64]:
        """Per-query ``ref`` field bytes, summed over ploidy.

        A call's REF is ``reference[start : start + 1 + max(-ilen, 0)]``, so this
        is :meth:`measure_variant_payload`'s REF span. Pass that method's result
        as ``payload`` to reuse it instead of walking the store again.
        """
        if payload is None:
            payload = self.measure_variant_payload(idx, regions)
        return payload[1]

    def prepare_var_fields(self, var_fields: list[str]) -> "Svar3Haps":
        """Record ``var_fields``; the store is read on demand, so nothing is loaded.

        A repeated field is kept once, at its first position.

        Args:
            var_fields: Fields from :attr:`available_var_fields`.

        Returns:
            A new reconstructor with ``var_fields`` set.

        Raises:
            ValueError: A field is not in :attr:`available_var_fields`, or
                ``ref`` is requested without a reference.
        """
        if missing := [f for f in var_fields if f not in self.available_var_fields]:
            raise ValueError(
                f"Missing variant fields: {missing}. Available: {self.available_var_fields}"
                " (INFO/FORMAT fields are those the .svar3 store was converted with:"
                " info_fields= / format_fields=)."
            )
        if "ref" in var_fields and self.reference is None:
            raise ValueError(NO_REFERENCE_MSG)
        return replace(self, var_fields=list(dict.fromkeys(var_fields)))

    def check_track_realign_support(
        self,
        output_length: Literal["ragged", "variable"] | int,
        splice_plan: "SplicePlan | None",
        to_rc: NDArray[np.bool_] | None,
        ragged_tracks: bool,
    ) -> None:
        """Reject the request shapes the SVAR3 track path cannot serve.

        Fixed and ragged output lengths, jitter and reverse-complement are
        supported, as for SVAR1.

        Raises:
            ValueError: For splicing, annotated haplotypes, ``min_af``/``max_af``
                or the exonic filter.
        """
        self._guard_unsupported()
        if self.filter == "exonic":
            _unsupported("var_filter='exonic' with tracks")
        if splice_plan is not None:
            _unsupported("Spliced haplotypes with tracks")
        if issubclass(self.kind, RaggedAnnotatedHaps):
            _unsupported("with_seqs('annotated') with tracks")

    def track_realigner(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.int32],
        shifts: NDArray[np.int32],
        geno_idx: NDArray[np.integer],
        track_lengths: NDArray[np.integer],
        out_offsets: NDArray[np.integer],
        keep: NDArray[np.bool_] | None,
        keep_offsets: NDArray[np.integer] | None,
        to_rc: NDArray[np.bool_] | None,
        base_seed: int,
    ) -> TrackRealigner:
        """Prepare the per-batch state for realigning tracks from the store.

        The per-contig-group store inputs (fetch windows, haplotypes, shifts,
        output offsets, reverse mask) do not vary across tracks, so they are
        computed once here. ``geno_idx``/``keep``/``keep_offsets`` describe
        SVAR1's stored genotypes and exonic filter, which SVAR3 does not have
        (:meth:`check_track_realign_support` rejects the exonic filter).

        Args:
            idx: Flat ``(region, sample)`` dataset indices for the batch.
            regions: ``(b, 3)`` contig/start/end of each query (jittered).
            shifts: ``(b, p)`` per-haplotype shifts.
            geno_idx: Unused; see above.
            track_lengths: ``(b,)`` reference span each track window covers.
            out_offsets: ``(b * p + 1,)`` per-haplotype output offsets.
            keep: Unused; see above.
            keep_offsets: Unused; see above.
            to_rc: ``(b,)`` queries whose tracks are reversed, if any.
            base_seed: Seed for seed-dependent insertion fills.

        Returns:
            A realigner whose ``fill`` writes one track at a time.
        """
        del geno_idx, keep, keep_offsets
        regions = np.asarray(regions, np.int32)
        P = self.ploidy
        b = len(idx)
        r_q, haps = self._cells(idx)
        out_offsets = np.asarray(out_offsets, np.int64)
        out_lens = np.diff(out_offsets)
        rc = (
            None
            if to_rc is None or not bool(np.asarray(to_rc).any())
            else np.repeat(np.asarray(to_rc, np.bool_).reshape(b), P)
        )
        track_lengths = np.asarray(track_lengths, np.int64)
        groups: list[_Svar3TrackGroup] = []
        for ci, qsel in self._contig_groups(regions):
            rows = (qsel[:, None] * P + np.arange(P)).ravel()
            g_regions = np.ascontiguousarray(regions[qsel, :3], np.int32)
            groups.append(
                _Svar3TrackGroup(
                    contig=self._ds_to_store[ci],
                    qsel=qsel,
                    rows=rows,
                    regions=g_regions,
                    windows=self._windows_for(r_q[qsel], haps[qsel]),
                    haps=np.ascontiguousarray(haps[qsel], np.uint32),
                    shifts=np.ascontiguousarray(shifts[qsel], np.int32),
                    track_offsets=lengths_to_offsets(track_lengths[qsel], np.int64),
                    hap_track_offsets=lengths_to_offsets(
                        np.repeat(track_lengths[qsel], P), np.int64
                    ),
                    out_lens=out_lens[rows],
                    out_offsets=lengths_to_offsets(out_lens[rows], np.int64),
                    to_rc=None if rc is None else np.ascontiguousarray(rc[rows]),
                )
            )
        return _Svar3TrackRealigner(
            store=self.store,
            groups=groups,
            out_offsets=out_offsets,
            base_seed=int(base_seed),
        )

    # ---- construction ----

    @classmethod
    def from_path(  # type: ignore[override]  # separate svar3 signature
        cls,
        path: Path,
        reference: Reference | None,
        samples: list[str],
        ploidy: int,
        svar3_link: Svar3Link | None,
        svar3_override: Path | str | None,
        contigs: list[str],
        regions: NDArray[np.int32],
        kind: type = RaggedVariants,
        min_af: float | None = None,
        max_af: float | None = None,
        max_jitter: int = 0,
        var_fields: list[str] | None = None,
    ) -> "Svar3Haps":
        """Open the SVAR3 read path of the dataset at ``path``.

        Args:
            path: The dataset directory.
            reference: The reference genome, if any.
            samples: The dataset's samples, in dataset order.
            ploidy: The dataset's ploidy.
            svar3_link: The dataset's recorded link to its store.
            svar3_override: A store path that overrides the link.
            contigs: The dataset's contigs.
            regions: ``(R, 3)`` sorted input regions ``(contig, start, end)``.
            kind: The initial output kind.
            min_af: Must be None (deprecated; SVAR3 has no AF filter).
            max_af: Must be None (deprecated; SVAR3 has no AF filter).
            max_jitter: The dataset's write-time max_jitter.
            var_fields: The variant fields to emit (see :meth:`prepare_var_fields`);
                None for ``alt``/``ilen``/``start``.

        Returns:
            The reconstructor.

        Raises:
            ValueError: ``min_af``/``max_af`` is set, ``var_fields`` is invalid
                (see :meth:`prepare_var_fields`), the store's content changed
                since ``gvl.write``, or the metadata disagrees with
                ``svar3_meta.json``.
        """
        reject_af(min_af, max_af)
        with open(path / "genotypes" / "svar3_meta.json") as f:
            meta = json.load(f)
        if int(meta["ploidy"]) != ploidy:
            raise ValueError(
                f"svar3_meta.json ploidy ({meta['ploidy']}) != dataset ploidy ({ploidy})."
            )

        store_path = _resolve_svar3(path, svar3_link, svar3_override)
        # One handle on every store contig (readers open lazily) serves both the
        # fingerprint check and the reads.
        store = Svar3Store(str(store_path))
        _verify_svar3_fingerprint(store_path, svar3_link, store)

        stored = np.load(path / "regions.npy")
        regions = np.asarray(regions, np.int32)
        if stored.shape != regions.shape:
            raise ValueError(
                f"regions.npy shape {stored.shape} != input regions {regions.shape}."
            )
        windows = np.stack(
            [stored[:, 1], regions[:, 2] + max_jitter, stored[:, 2]], axis=1
        ).astype(np.int32)

        return cls.from_store(
            path=path,
            store=store,
            store_path=store_path,
            store_samples=meta["store_samples"],
            contig_map=dict(meta["contig_map"]),
            reference=reference,
            samples=samples,
            ploidy=ploidy,
            contigs=contigs,
            regions=regions,
            windows=windows,
            kind=kind,
            min_af=min_af,
            max_af=max_af,
            max_jitter=max_jitter,
            missing_contigs_hint="Re-run `gvl.write` against this store.",
            var_fields=var_fields,
        )

    @classmethod
    def from_store(
        cls,
        *,
        path: Path,
        store: "Svar3Store",
        store_path: Path,
        store_samples: list[str],
        contig_map: dict[str, str],
        reference: Reference | None,
        samples: list[str],
        ploidy: int,
        contigs: list[str],
        regions: NDArray[np.int32],
        windows: NDArray[np.int32] | None,
        kind: type = RaggedVariants,
        min_af: float | None = None,
        max_af: float | None = None,
        max_jitter: int = 0,
        missing_contigs_hint: str = "",
        var_fields: list[str] | None = None,
    ) -> "Svar3Haps":
        """Build the reconstructor from an open store and its computed metadata.

        Shared by :meth:`from_path` (metadata read from ``svar3_meta.json``) and
        :meth:`Dataset.from_svar3 <genvarloader.Dataset.from_svar3>` (metadata
        computed from the store and the regions).

        Args:
            path: The dataset path (the dataset directory, or the store itself
                for a write-free dataset).
            store: Query handle on the ``.svar3`` store.
            store_path: The store directory.
            store_samples: The store's sample names, in store order.
            contig_map: Dataset contig -> store contig.
            reference: The reference genome, if any.
            samples: The dataset's samples, in dataset order.
            ploidy: The store's ploidy.
            contigs: The dataset's contigs.
            regions: ``(R, 3)`` sorted input regions ``(contig, start, end)``.
            windows: ``(R, 3)`` stored fetch windows, or None to compute them per
                batch.
            kind: The initial output kind.
            min_af: Must be None (deprecated; SVAR3 has no AF filter).
            max_af: Must be None (deprecated; SVAR3 has no AF filter).
            max_jitter: The dataset's max_jitter.
            missing_contigs_hint: Appended to the missing-contigs error.
            var_fields: The variant fields to emit (see :meth:`prepare_var_fields`);
                None for ``alt``/``ilen``/``start``.

        Returns:
            The reconstructor.

        Raises:
            ValueError: ``min_af``/``max_af`` is set, a sample is not in the
                store, ``contig_map`` names a contig the store lacks, or
                ``var_fields`` is invalid.
        """
        reject_af(min_af, max_af)
        s2i = {s: i for i, s in enumerate(store_samples)}
        if missing := [s for s in samples if s not in s2i]:
            raise ValueError(
                f"Samples {missing} not found in the .svar3 store at {store_path}."
            )
        s_idx = np.array([s2i[s] for s in samples], np.uint32)
        sample_haps = s_idx[:, None] * np.uint32(ploidy) + np.arange(
            ploidy, dtype=np.uint32
        )

        if missing_c := sorted(set(contig_map.values()) - set(store.store_contigs())):
            raise ValueError(
                f"The .svar3 store at {store_path} lacks contigs {missing_c} that this"
                f" dataset was written against. {missing_contigs_hint}".rstrip()
            )

        haps = cls(
            path=path,
            reference=reference,
            kind=cast("type[_H]", kind),
            filter=None,
            min_af=min_af,
            max_af=max_af,
            store=store,
            store_path=store_path,
            ds_contigs=list(contigs),
            contig_map=contig_map,
            sample_haps=np.ascontiguousarray(sample_haps, np.uint32),
            input_regions=np.ascontiguousarray(regions, np.int32),
            max_jitter=max_jitter,
            windows=None
            if windows is None
            else np.ascontiguousarray(windows, np.int32),
            ploidy=ploidy,
            var_fields=list(_DEFAULT_VAR_FIELDS),
        )
        return haps if var_fields is None else haps.prepare_var_fields(var_fields)

    # ---- reconstructor entry ----

    def __call__(
        self,
        idx: NDArray[np.integer],
        r_idx: NDArray[np.integer],
        regions: NDArray[np.int32],
        output_length: Literal["ragged", "variable"] | int,
        jitter: int,
        rng: np.random.Generator,
        deterministic: bool,
        splice_plan: "SplicePlan | None" = None,
        flat: bool = False,
        to_rc: "NDArray[np.bool_] | None" = None,
        landmarks: LandmarkBatch | None = None,
    ) -> _H:
        if self.reference is None:
            raise ValueError(NO_REFERENCE_MSG)
        if issubclass(self.kind, FlatVariantWindows):
            if not flat:
                raise ValueError(
                    "with_seqs('variant-windows') requires the flat output format;"
                    " call with_output_format('flat')."
                )
            return cast(
                _H, svar3_variant_windows_flat(self, np.asarray(idx, np.intp), regions)
            )
        if issubclass(self.kind, RaggedVariants):
            if (
                not flat
                and self.flank_on_device
                and bool(self.flank_length)
                and self.token_lut is not None
            ):
                raise ValueError(
                    "VariantsOpt(deferred=True / device=...) requires the flat output"
                    " format; call with_output_format('flat')."
                )
            variants = svar3_variants_flat(self, np.asarray(idx, np.intp), regions)
            return cast(_H, variants if flat else variants.to_ragged())
        if issubclass(self.kind, RaggedAnnotatedHaps):
            _unsupported("with_seqs('annotated')")
        if self.hap_deferred:
            if splice_plan is not None:
                return cast(_H, self._payload_spliced(idx, regions, splice_plan, to_rc))
            return cast(
                _H,
                self._payload(
                    idx,
                    regions,
                    output_length,
                    rng,
                    deterministic,
                    to_rc,
                    landmarks,
                ),
            )
        if splice_plan is not None:
            return cast(_H, self._reconstruct_spliced(idx, regions, splice_plan, to_rc))
        haps, *_ = self.get_haps_and_shifts(
            idx=idx,
            regions=regions,
            output_length=output_length,
            rng=rng,
            deterministic=deterministic,
            splice_plan=None,
            to_rc=to_rc,
            landmarks=landmarks,
        )
        return cast(_H, haps)

    def _guard_unsupported(self) -> None:
        """Raise for the settings no SVAR3 read path supports.

        Raises:
            ValueError: ``min_af``/``max_af`` is set.
        """
        reject_af(self.min_af, self.max_af)

    @property
    def _exonic(self) -> bool:
        """Whether ``var_filter="exonic"`` is set.

        The Rust kernels then apply only the calls inside each read region (each
        exon when spliced).
        """
        return self.filter == "exonic"

    # ---- lengths ----

    def _cells(
        self, idx: NDArray[np.integer]
    ) -> tuple[NDArray[np.intp], NDArray[np.uint32]]:
        """Region index ``(b,)`` and store haplotypes ``(b, P)`` of each query."""
        R, S = len(self.input_regions), len(self.sample_haps)
        r_q, s_q = np.unravel_index(np.asarray(idx, np.intp), (R, S))
        return r_q, self.sample_haps[s_q]

    def _windows_for(
        self, r_q: NDArray[np.intp], cells_haps: NDArray[np.uint32]
    ) -> NDArray[np.int32]:
        """``(b, 3)`` ``(fetch_start, walk_end, fetch_end)`` rows of regions ``r_q``.

        The stored rows when :attr:`windows` is set. Otherwise ``fetch_end`` is
        computed with ``svar3_fetch_ends_rows`` from the same jittered
        start/end ``_write_from_svar3`` uses, each query over just its own
        haplotypes (its row of ``cells_haps``): ``b * P`` haplotype walks that
        read only the tiles they touch, with no contig-wide site table. It is
        past every call the reconstruct walk keeps for those haplotypes, and
        may differ from the write-time value (see ``src/svar3/extend.rs``). A
        region on a contig the store lacks gets ``fetch_end = walk_end``
        (nothing is queried for it).

        Args:
            r_q: ``(b,)`` region index of each query.
            cells_haps: ``(b, P)`` store haplotypes of each query.

        Returns:
            The ``(b, 3)`` int32 rows, C-contiguous.
        """
        r_q = np.asarray(r_q, np.intp)
        if self.windows is not None:
            return np.ascontiguousarray(self.windows[r_q], np.int32)
        reg = self.input_regions[r_q]
        mj = self.max_jitter
        out = np.empty((len(r_q), 3), np.int32)
        out[:, 0] = reg[:, 1] - mj
        out[:, 1] = reg[:, 2] + mj
        out[:, 2] = out[:, 1]
        for ci, qsel in self._contig_groups(reg):
            contig = self._ds_to_store[ci]
            if contig is None:
                continue
            starts = np.ascontiguousarray(out[qsel, 0])
            ends = np.ascontiguousarray(out[qsel, 1])
            haps = np.ascontiguousarray(cells_haps[qsel], np.uint32)
            span = int((ends - starts).clip(min=0).sum())
            out[qsel, 2] = svar3_fetch_ends_rows(
                self.store,
                contig,
                starts,
                ends,
                haps,
                should_parallelize(span * haps.shape[1]),
            )
        return out

    def _contig_groups(
        self, regions: NDArray[np.int32]
    ) -> list[tuple[int, NDArray[np.intp]]]:
        """``(dataset contig index, query positions)`` per contig, in query order."""
        cids = regions[:, 0]
        return [
            (int(ci), np.nonzero(cids == ci)[0].astype(np.intp))
            for ci in np.unique(cids)
        ]

    def _haplotype_diffs(
        self, idx: NDArray[np.integer], regions: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """``(b, P)`` haplotype length deltas over each query's read window."""
        regions = np.asarray(regions, np.int32)
        _, haps = self._cells(idx)
        diffs = np.zeros((len(regions), self.ploidy), np.int32)
        for ci, qsel in self._contig_groups(regions):
            contig = self._ds_to_store[ci]
            if contig is None:
                continue  # no store contig: every haplotype is the reference
            g_regions = np.ascontiguousarray(regions[qsel, 1:3], np.int32)
            # Gate on the haplotype bytes the read walks, as the reconstruct call does.
            span = int((g_regions[:, 1] - g_regions[:, 0]).clip(min=0).sum())
            d = svar3_hap_diffs(
                self.store,
                contig,
                g_regions,
                np.ascontiguousarray(haps[qsel], np.uint32),
                should_parallelize(span * self.ploidy),
                filter_exonic=self._exonic,
            )
            diffs[qsel] = np.asarray(d, np.int32)
        return diffs

    def _haplotype_ilens(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.integer],
        deterministic: bool,
        keep: NDArray[np.bool_] | None = None,
        keep_offsets: NDArray[np.integer] | None = None,
    ) -> NDArray[np.int32]:
        """Per-haplotype length deltas. Backs ``Dataset.haplotype_lengths``.

        The exonic filter is applied from :attr:`filter`, not a ``keep`` mask.

        Raises:
            ValueError: ``min_af``/``max_af`` is set, or a ``keep`` mask is given.
        """
        self._guard_unsupported()
        if keep is not None or keep_offsets is not None:
            _unsupported("A caller-supplied keep mask")
        return self._haplotype_diffs(idx, np.asarray(regions, np.int32))

    def haplotype_lengths_for_plan(
        self, idx: NDArray[np.integer], regions: NDArray[np.int32]
    ) -> NDArray[np.int32]:
        """Per-query haplotype lengths (reference span plus deltas).

        Raises:
            ValueError: ``min_af``/``max_af`` is set.
        """
        self._guard_unsupported()
        regions = np.asarray(regions, np.int32)
        lengths = regions[:, 2] - regions[:, 1]
        return (lengths[:, None] + self._haplotype_diffs(idx, regions)).astype(np.int32)

    # ---- reconstruct ----

    def get_haps_and_shifts(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.integer],
        output_length: Literal["ragged", "variable"] | int,
        rng: np.random.Generator,
        deterministic: bool,
        splice_plan: "SplicePlan | None" = None,
        to_rc: "NDArray[np.bool_] | None" = None,
        landmarks: LandmarkBatch | None = None,
    ) -> tuple[
        _H,
        NDArray[np.intp],
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.bool_] | None,
        NDArray[np.int64] | None,
    ]:
        """Reconstruct haplotypes and return the role's 7-tuple.

        ``geno_offset_idx`` is a placeholder (there are no stored genotypes);
        ``keep``/``keep_offsets`` are None. ``to_rc`` (per query) reverse-
        complements the marked queries' haplotypes in the kernel, as SVAR1's
        fused path does; seqpro's reverse-complement is not used because it
        always runs on rayon's global pool, which hangs in a forked DataLoader
        worker. Spliced reads go through :meth:`__call__`
        (:meth:`_reconstruct_spliced`), so ``splice_plan`` must be None.
        ``landmarks`` gets each landmark's index in the returned haplotypes.

        Raises:
            ValueError: A ``splice_plan`` is given.
        """
        self._guard_unsupported()
        if splice_plan is not None:
            _unsupported("get_haps_and_shifts with a splice plan")
        assert self.reference is not None, "haplotypes need a reference"
        regions = np.asarray(regions, np.int32)
        P = self.ploidy
        b = len(idx)
        r_q, haps = self._cells(idx)
        diffs, hap_lengths, shifts = self._draw_shifts(
            idx, regions, output_length, rng, deterministic
        )

        if isinstance(output_length, int):
            out_lengths = np.full((b, P), output_length, np.int64)
            ffi_len = int(output_length)
        else:
            out_lengths = hap_lengths.astype(np.int64)
            ffi_len = -1
        out_offsets = lengths_to_offsets(out_lengths, np.int64)
        total = int(out_offsets[-1])
        pad = np.uint8(self.reference.pad_char)

        rc = (
            None
            if to_rc is None or not bool(np.asarray(to_rc).any())
            else np.repeat(np.asarray(to_rc, np.bool_).reshape(b), P)
        )
        groups = self._contig_groups(regions)
        out: NDArray[np.uint8] | None = None
        for ci, qsel in groups:
            rows = (qsel[:, None] * P + np.arange(P)).ravel()
            ref_, ref_offsets = self._ref_for_contig(ci)
            g_regions = np.ascontiguousarray(regions[qsel, :3], np.int32)
            g_regions[:, 0] = 0  # index into the single-contig ref slice
            g_lens = out_lengths[qsel].ravel()
            g_off = lengths_to_offsets(g_lens, np.int64)
            marks = {} if landmarks is None else landmarks.kernel_args(qsel)
            g_data = np.asarray(
                reconstruct_haplotypes_from_svar3(
                    self.store,
                    self._ds_to_store[ci],
                    g_regions,
                    self._windows_for(r_q[qsel], haps[qsel]),
                    np.ascontiguousarray(haps[qsel], np.uint32),
                    np.ascontiguousarray(shifts[qsel], np.int32),
                    g_off,
                    ref_,
                    ref_offsets,
                    pad,
                    ffi_len,
                    should_parallelize(int(g_off[-1])),
                    filter_exonic=self._exonic,
                    to_rc=None if rc is None else np.ascontiguousarray(rc[rows]),
                    **marks,
                ),
                np.uint8,
            )
            if landmarks is not None:
                landmarks.store(qsel, marks)
            if len(groups) == 1:
                out = g_data
                break
            if out is None:
                out = np.empty(total, np.uint8)
            # Scatter the group's rows to their global (q * P + p) positions.
            dst = out_offsets[rows]
            within = np.arange(int(g_off[-1]), dtype=np.int64) - np.repeat(
                g_off[:-1], g_lens
            )
            out[np.repeat(dst, g_lens) + within] = g_data
        if out is None:
            out = np.empty(total, np.uint8)
        if landmarks is not None:
            landmarks.reverse(to_rc, out_lengths)

        flat = cast(
            "Ragged[np.bytes_]",
            _Flat.from_offsets(out, (b, P, None), out_offsets).view("S1"),
        )
        geno_offset_idx = np.repeat(np.asarray(idx, np.intp)[:, None], P, axis=1)
        return (
            cast(_H, flat),
            geno_offset_idx,
            shifts,
            diffs,
            hap_lengths,
            None,
            None,
        )

    def _draw_shifts(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.int32],
        output_length: Literal["ragged", "variable"] | int,
        rng: np.random.Generator,
        deterministic: bool,
    ) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
        """``(b, P)`` length deltas, haplotype lengths and shifts of each query.

        Same arithmetic and the same single RNG draw as
        ``Svar1Haps._prepare_request``, shared by the eager and deferred paths so
        both consume the generator identically.
        """
        lengths = (regions[:, 2] - regions[:, 1]).astype(np.int32)
        diffs = self._haplotype_diffs(idx, regions)
        hap_lengths = (lengths[:, None] + diffs).astype(np.int32)
        if deterministic or isinstance(output_length, str):
            shifts = np.zeros((len(regions), self.ploidy), np.int32)
        else:
            max_shift = diffs.clip(min=0)
            max_shift += (lengths - output_length).clip(min=0)[:, None]
            shifts = rng.integers(0, max_shift + 1, dtype=np.int32)
        return diffs, hap_lengths, shifts

    # ---- deferred (HapPayload) ----

    def _plan_rows(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.int32],
        shifts: NDArray[np.int32],
        ffi_len: int,
        landmarks: LandmarkBatch | None = None,
    ) -> dict[str, NDArray]:
        """Plan every ``(query, ploid)`` row, in ``q * P + p`` order.

        One ``plan_svar3_haplotype_segments`` call per contig group (each with
        its own ``ref_global_offset``), then the groups' rows are scattered to
        their global positions as :meth:`get_haps_and_shifts` does with bytes.
        ``landmarks`` gets each landmark's index before any reverse-complement.
        """
        assert self.reference is not None, "haplotypes need a reference"
        P = self.ploidy
        r_q, haps = self._cells(idx)
        pad = np.uint8(self.reference.pad_char)
        plans: list[dict[str, NDArray]] = []
        rows: list[NDArray[np.intp]] = []
        for ci, qsel in self._contig_groups(regions):
            ref_, ref_offsets = self._ref_for_contig(ci)
            g_regions = np.ascontiguousarray(regions[qsel, :3], np.int32)
            g_regions[:, 0] = 0  # index into the single-contig ref slice
            marks = {} if landmarks is None else landmarks.kernel_args(qsel)
            plans.append(
                plan_svar3_haplotype_segments(
                    self.store,
                    self._ds_to_store[ci],
                    g_regions,
                    self._windows_for(r_q[qsel], haps[qsel]),
                    np.ascontiguousarray(haps[qsel], np.uint32),
                    np.ascontiguousarray(shifts[qsel], np.int32),
                    ref_,
                    ref_offsets,
                    int(self.reference.offsets[ci]),
                    pad,
                    ffi_len,
                    should_parallelize(len(qsel) * P),
                    filter_exonic=self._exonic,
                    **marks,
                )
            )
            if landmarks is not None:
                landmarks.store(qsel, marks)
            rows.append((qsel[:, None] * P + np.arange(P)).ravel())
        plan = _concat_plans(plans)
        src = np.full(len(regions) * P, -1, np.intp)
        if rows:
            src[np.concatenate(rows)] = np.arange(len(src))
        # The contig groups partition the queries, so every row is planned once.
        assert (src >= 0).all(), "contig groups did not cover every query row"
        return _take_rows(plan, src)

    def _new_payload(
        self,
        plan: dict[str, NDArray],
        rc: NDArray[np.bool_],
        shape: tuple[int, ...],
        group_offsets: NDArray[np.int64] | None = None,
    ) -> HapPayload:
        ref = self.reference
        assert ref is not None
        return HapPayload.from_plan(
            plan,
            rc=rc,
            shape=shape,
            contig_lengths=np.diff(ref.offsets),
            pad_char=int(ref.pad_char),
            group_offsets=group_offsets,
            translate=self.hap_opt.translate,
        )

    def _payload(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.integer],
        output_length: Literal["ragged", "variable"] | int,
        rng: np.random.Generator,
        deterministic: bool,
        to_rc: NDArray[np.bool_] | None,
        landmarks: LandmarkBatch | None = None,
    ) -> HapPayload:
        """Plan unspliced haplotypes as a ``(b, P)`` :class:`HapPayload`.

        Rows, shifts (the same single RNG draw) and bytes match
        :meth:`get_haps_and_shifts`. ``to_rc`` sets per-row ``rc`` flags instead
        of reversing bytes; the query path pads ``"variable"`` output and fixes
        integer lengths on the payload afterwards, as it does for CPU bytes.
        ``landmarks`` gets each landmark's index in the haplotypes as built, that
        is with the ``rc`` flags applied.
        """
        self._guard_unsupported()
        regions = np.asarray(regions, np.int32)
        P = self.ploidy
        b = len(idx)
        _, _, shifts = self._draw_shifts(
            idx, regions, output_length, rng, deterministic
        )
        ffi_len = int(output_length) if isinstance(output_length, int) else -1
        plan = self._plan_rows(idx, regions, shifts, ffi_len, landmarks)
        if landmarks is not None:
            landmarks.reverse(to_rc, plan["row_len"].reshape(b, P))
        if to_rc is None:
            rc = np.zeros(b * P, np.bool_)
        else:
            rc = np.repeat(np.asarray(to_rc, np.bool_), P)
        return self._new_payload(plan, rc, (b, P))

    def _payload_spliced(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.integer],
        splice_plan: "SplicePlan",
        to_rc: "NDArray[np.bool_] | None",
    ) -> HapPayload:
        """Plan spliced haplotypes as a :class:`HapPayload`, one sequence per (transcript, sample, ploid).

        Mirrors :meth:`_reconstruct_spliced`: rows are planned unspliced (shifts
        are zero, as ``_getitem_spliced`` asserts ``jitter == 0`` and
        ``deterministic``), then gathered into the plan's permuted order, so row
        ``j`` is ``k = permutation[j]``. ``to_rc`` (per element, permuted order)
        becomes the ``rc`` flags and ``group_offsets`` the offsets of each (transcript, sample, ploid) spliced haplotype.
        """
        self._guard_unsupported()
        regions = np.asarray(regions, np.int32)
        P = self.ploidy
        b = len(idx)
        perm = np.asarray(splice_plan.permutation, np.intp)
        if len(perm) != b * P:
            raise AssertionError(
                f"splice permutation length {len(perm)} != n_queries*ploidy {b * P}"
            )
        plan = self._plan_rows(idx, regions, np.zeros((b, P), np.int32), -1)
        plan = _take_rows(plan, perm)
        rc = (
            np.zeros(len(perm), np.bool_)
            if to_rc is None
            else np.asarray(to_rc, np.bool_)
        )
        shape = tuple(int(d) for d in splice_plan.flat_out_shape if d is not None)
        return self._new_payload(
            plan, rc, shape, np.asarray(splice_plan.group_offsets, np.int64)
        )

    def _reconstruct_spliced(
        self,
        idx: NDArray[np.integer],
        regions: NDArray[np.integer],
        splice_plan: "SplicePlan",
        to_rc: "NDArray[np.bool_] | None",
    ) -> "Ragged[np.bytes_]":
        """Reconstruct spliced haplotypes straight into the plan's spliced layout.

        Each contig group's FFI call writes its rows to their spliced addresses in
        one shared buffer and reverse-complements the rows ``to_rc`` marks, as
        SVAR1's ``reconstruct_haplotypes_spliced_fused`` does. The plan's row index
        ``k = query * P + p`` (``_splice.build_splice_plan``) is the kernel's row
        index. ``_getitem_spliced`` asserts ``jitter == 0`` and ``deterministic``,
        so every shift is zero.

        Args:
            idx: Dataset indices of the queries.
            regions: ``(b, 4)`` query regions.
            splice_plan: The batch's splice plan.
            to_rc: Per-element reverse-complement mask in permuted order, or None.

        Returns:
            The spliced haplotypes, ``(len(permutation), None)``.
        """
        self._guard_unsupported()
        assert self.reference is not None, "haplotypes need a reference"
        regions = np.asarray(regions, np.int32)
        P = self.ploidy
        b = len(idx)
        perm = np.ascontiguousarray(splice_plan.permutation, np.int64)
        off = np.ascontiguousarray(splice_plan.permuted_out_offsets, np.int64)
        if len(perm) != b * P:
            raise AssertionError(
                f"splice permutation length {len(perm)} != n_queries*ploidy {b * P}"
            )
        rc = (
            None
            if to_rc is None or not bool(np.asarray(to_rc).any())
            else np.ascontiguousarray(to_rc, np.bool_)
        )
        r_q, haps = self._cells(idx)
        out = np.empty(int(off[-1]), np.uint8)
        pad = np.uint8(self.reference.pad_char)
        for ci, qsel in self._contig_groups(regions):
            ref_, ref_offsets = self._ref_for_contig(ci)
            g_regions = np.ascontiguousarray(regions[qsel, :3], np.int32)
            g_regions[:, 0] = 0  # index into the single-contig ref slice
            reconstruct_haplotypes_spliced_from_svar3(
                self.store,
                self._ds_to_store[ci],
                g_regions,
                self._windows_for(r_q[qsel], haps[qsel]),
                np.ascontiguousarray(haps[qsel], np.uint32),
                np.zeros((len(qsel), P), np.int32),
                qsel.astype(np.int64),
                perm,
                off,
                out,
                ref_,
                ref_offsets,
                pad,
                should_parallelize(int(off[-1])),
                rc,
                filter_exonic=self._exonic,
            )
        return cast(
            "Ragged[np.bytes_]",
            _Flat.from_offsets(out, (len(perm), None), off).view("S1"),
        )

    def _ref_for_contig(
        self, contig_idx: int
    ) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
        """The single-contig reference slice and its ``[0, len]`` offsets."""
        ref = self.reference
        assert ref is not None
        o_s, o_e = int(ref.offsets[contig_idx]), int(ref.offsets[contig_idx + 1])
        ref_ = np.ascontiguousarray(ref.reference[o_s:o_e], np.uint8)
        return ref_, np.array([0, o_e - o_s], np.int64)


_PLAN_SEG_KEYS = ("seg_out", "seg_len", "seg_kind", "seg_src")
_PLAN_DTYPES = {
    "seg_out": np.int64,
    "seg_len": np.int32,
    "seg_kind": np.uint8,
    "seg_src": np.int64,
    "row_len": np.int64,
    "alt_pool": np.uint8,
}


def _concat_plans(plans: list[dict[str, NDArray]]) -> dict[str, NDArray]:
    """Concatenate segment plans row-wise, rebasing ALT sources into one pool."""
    out: dict[str, NDArray] = {
        k: np.concatenate([np.asarray(p[k]) for p in plans]).astype(dt, copy=False)
        if plans
        else np.empty(0, dt)
        for k, dt in _PLAN_DTYPES.items()
    }
    if len(plans) > 1:
        alt_base = np.cumsum([0] + [len(p["alt_pool"]) for p in plans[:-1]])
        n_segs = [len(p["seg_out"]) for p in plans]
        base = np.repeat(np.asarray(alt_base, np.int64), n_segs)
        out["seg_src"] = out["seg_src"] + np.where(out["seg_kind"] == SEG_ALT, base, 0)
    counts = (
        np.concatenate([np.diff(p["row_seg_offsets"]) for p in plans])
        if plans
        else np.empty(0, np.int64)
    )
    out["row_seg_offsets"] = lengths_to_offsets(counts, np.int64)
    return out


def _take_rows(plan: dict[str, NDArray], order: NDArray[np.intp]) -> dict[str, NDArray]:
    """Gather a plan's rows (and their CSR segments) into ``order``."""
    rso = np.asarray(plan["row_seg_offsets"], np.int64)
    counts = np.diff(rso)[order]
    starts = rso[:-1][order]
    new_rso = lengths_to_offsets(counts, np.int64)
    seg = np.arange(int(new_rso[-1]), dtype=np.int64) + np.repeat(
        starts - new_rso[:-1], counts
    )
    out = {k: np.asarray(plan[k])[seg] for k in _PLAN_SEG_KEYS}
    out["row_seg_offsets"] = new_rso
    out["row_len"] = np.asarray(plan["row_len"], np.int64)[order]
    out["alt_pool"] = plan["alt_pool"]
    return out


@dataclass(slots=True)
class _Svar3TrackGroup:
    """One contig group's batch-constant inputs to ``realign_tracks_from_svar3``."""

    contig: str | None
    qsel: NDArray[np.intp]
    rows: NDArray[np.intp]
    regions: NDArray[np.int32]
    windows: NDArray[np.int32]
    haps: NDArray[np.uint32]
    shifts: NDArray[np.int32]
    track_offsets: NDArray[np.int64]
    """``(n + 1,)`` offsets of the per-query reference-space windows."""
    hap_track_offsets: NDArray[np.int64]
    """``(n * P + 1,)`` offsets of the per-(query, hap) windows (``per_hap``)."""
    out_lens: NDArray[np.int64]
    out_offsets: NDArray[np.int64]
    to_rc: NDArray[np.bool_] | None


@dataclass(slots=True)
class _Svar3TrackRealigner:
    """SVAR3 :class:`TrackRealigner`, run per contig group.

    Paints the reference-space track windows, realigns them with the store's
    calls, and scatters the rows to their global ``(b, P)`` positions.
    """

    store: "Svar3Store"
    groups: list[_Svar3TrackGroup]
    out_offsets: NDArray[np.int64]
    base_seed: int

    def fill(
        self,
        out: NDArray[np.float32],
        o_idx: NDArray[np.integer],
        intervals: "RaggedIntervals",
        params: NDArray[np.float64],
        strategy_id: int,
        per_hap: bool = False,
    ) -> None:
        """Write one track's realigned block into ``out`` (see :class:`TrackRealigner`).

        With ``per_hap``, each group paints one window per ``(query, hap)`` row,
        at the query's start, and each haplotype is realigned from its own.
        """
        o_idx = np.asarray(o_idx)
        params = np.ascontiguousarray(params, np.float64)
        for g in self.groups:
            P = g.haps.shape[1]
            if per_hap:
                g_o_idx = o_idx.reshape(-1, P)[g.qsel].ravel()
                g_starts = np.repeat(g.regions[:, 1], P)
                g_track_offsets = g.hap_track_offsets
            else:
                g_o_idx = o_idx[g.qsel]
                g_starts = g.regions[:, 1]
                g_track_offsets = g.track_offsets
            ref_tracks = np.empty(int(g_track_offsets[-1]), np.float32)
            intervals_to_tracks(
                offset_idxs=g_o_idx,
                starts=g_starts,
                itv_starts=intervals.starts.data,
                itv_ends=intervals.ends.data,
                itv_values=intervals.values.data,
                itv_offsets=intervals.starts.offsets,
                out=ref_tracks,
                out_offsets=g_track_offsets,
            )
            g_data = np.asarray(
                realign_tracks_from_svar3(
                    self.store,
                    g.contig,
                    g.regions,
                    g.windows,
                    g.haps,
                    g.shifts,
                    ref_tracks,
                    g_track_offsets,
                    g.out_offsets,
                    params,
                    int(strategy_id),
                    np.uint64(self.base_seed),
                    should_parallelize(int(g.out_offsets[-1]) * 4),
                    # GLOBAL batch row per local query, so seed-dependent fills
                    # match one call over the whole batch (issue #267).
                    query_seed=np.ascontiguousarray(g.qsel, np.int64),
                    to_rc=g.to_rc,
                    per_hap=per_hap,
                ),
                np.float32,
            )
            if len(self.groups) == 1:
                out[:] = g_data
                return
            # Scatter the group's rows to their global (q * P + p) positions.
            dst = self.out_offsets[g.rows]
            within = np.arange(len(g_data), dtype=np.int64) - np.repeat(
                g.out_offsets[:-1], g.out_lens
            )
            out[np.repeat(dst, g.out_lens) + within] = g_data
