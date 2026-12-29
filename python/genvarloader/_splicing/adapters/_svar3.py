from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from .._ir import (
    ScoreScale,
    SiteAnchor,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
)

if TYPE_CHECKING:
    from genoray import SparseVar3

    from ..._dataset._impl import Dataset

PresetName = Literal["openspliceai", "spliceai", "spliceai2", "pangolin"]

_STANDARD_SPLICEAI_MAP: dict[str, str] = {
    "ds_dg": "INFO/DS_DG",
    "dp_dg": "INFO/DP_DG",
    "ds_dl": "INFO/DS_DL",
    "dp_dl": "INFO/DP_DL",
    "ds_ag": "INFO/DS_AG",
    "dp_ag": "INFO/DP_AG",
    "ds_al": "INFO/DS_AL",
    "dp_al": "INFO/DP_AL",
}

_SPLICEAI2_FIELD_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ds_dg": (
        "INFO/donor_gain_delta_score_0",
        "FORMAT/donor_gain_delta_score_0",
        "donor_gain_delta_score_0",
    ),
    "dp_dg": (
        "INFO/donor_gain_dist_0",
        "FORMAT/donor_gain_dist_0",
        "donor_gain_dist_0",
    ),
    "ds_dl": (
        "INFO/donor_loss_delta_score_0",
        "FORMAT/donor_loss_delta_score_0",
        "donor_loss_delta_score_0",
    ),
    "dp_dl": (
        "INFO/donor_loss_dist_0",
        "FORMAT/donor_loss_dist_0",
        "donor_loss_dist_0",
    ),
    "ds_ag": (
        "INFO/acceptor_gain_delta_score_0",
        "FORMAT/acceptor_gain_delta_score_0",
        "acceptor_gain_delta_score_0",
    ),
    "dp_ag": (
        "INFO/acceptor_gain_dist_0",
        "FORMAT/acceptor_gain_dist_0",
        "acceptor_gain_dist_0",
    ),
    "ds_al": (
        "INFO/acceptor_loss_delta_score_0",
        "FORMAT/acceptor_loss_delta_score_0",
        "acceptor_loss_delta_score_0",
    ),
    "dp_al": (
        "INFO/acceptor_loss_dist_0",
        "FORMAT/acceptor_loss_dist_0",
        "acceptor_loss_dist_0",
    ),
}

_PANGOLIN_FIELD_RE = re.compile(
    r"^(?:(?:INFO|FORMAT)/)?PANGOLIN_(.+)_(GAIN_POS|LOSS_POS|GAIN|LOSS)$",
    re.IGNORECASE,
)

_PRESETS: dict[PresetName, dict[str, str]] = {
    "openspliceai": dict(_STANDARD_SPLICEAI_MAP),
    "spliceai": dict(_STANDARD_SPLICEAI_MAP),
    "spliceai2": {},
    "pangolin": {},
}

_AUTO_DETECT_ORDER: tuple[PresetName, ...] = (
    "spliceai2",
    "pangolin",
    "openspliceai",
    "spliceai",
)

_EVENT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ds_dg", "dp_dg", "donor_gain"),
    ("ds_dl", "dp_dl", "donor_loss"),
    ("ds_ag", "dp_ag", "acceptor_gain"),
    ("ds_al", "dp_al", "acceptor_loss"),
)

_VALID_LOGICAL_KEYS: frozenset[str] = frozenset(
    {k for ds_k, dp_k, _ in _EVENT_SPECS for k in (ds_k, dp_k)}
)

_EMPTY_DELTA_SCHEMA: dict[str, Any] = {
    "chrom": pl.String,
    "pos": pl.Int32,
    "ref": pl.String,
    "alt": pl.String,
    "strand": pl.String,
    "condition": pl.String,
    "event_type": pl.String,
    "delta_score": pl.Float32,
    "delta_pos": pl.Int32,
}


def _empty_deltas() -> VariantDeltas:
    return VariantDeltas(table=pl.DataFrame(schema=_EMPTY_DELTA_SCHEMA))


def _resolve_field_key(spec: str, available: Mapping[str, Any]) -> str | None:
    """Resolve a field spec (e.g. ``'INFO/DS_DG'``, ``'FORMAT/HAP_DG'``, or ``'DS_DG'``)."""
    if spec in available:
        return spec
    if "/" in spec:
        cat_raw, name = spec.split("/", 1)
        cat = cat_raw.lower()
        for key, sf in available.items():
            if sf.name == name and str(sf.category).lower() == cat:
                return key
        return None
    matches = [key for key, sf in available.items() if sf.name == spec]
    if len(matches) == 1:
        return matches[0]
    return None


def _discover_spliceai2_fields(available: Mapping[str, Any]) -> dict[str, str]:
    """Discover SpliceAI2 delta-score and distance fields in ``available``."""
    resolved: dict[str, str] = {}
    for logical_key, candidates in _SPLICEAI2_FIELD_CANDIDATES.items():
        for spec in candidates:
            actual = _resolve_field_key(spec, available)
            if actual is not None:
                resolved[logical_key] = actual
                break
    return resolved


def _discover_pangolin_fields(
    available: Mapping[str, Any],
) -> tuple[dict[str, dict[str, str]], tuple[str, ...]]:
    """Discover tissue-prefixed Pangolin fields grouped by ordered tissue name."""
    per_tissue: dict[str, dict[str, str]] = {}
    suffix_to_key = {
        "GAIN": "ds_dg",
        "GAIN_POS": "dp_dg",
        "LOSS": "ds_dl",
        "LOSS_POS": "dp_dl",
    }
    for key in sorted(available.keys()):
        m = _PANGOLIN_FIELD_RE.match(key)
        if m is None:
            continue
        tissue = m.group(1)
        suffix = m.group(2).upper()
        logical_key = suffix_to_key[suffix]
        per_tissue.setdefault(tissue, {})[logical_key] = key
    tissues = tuple(per_tissue.keys())
    return per_tissue, tissues


def _resolve_preset_from_store(
    preset: PresetName, available: Mapping[str, Any]
) -> tuple[dict[str, str], dict[str, dict[str, str]] | None, tuple[str, ...] | None]:
    """Resolve a preset against ``store.available_fields``.

    Returns ``(flat_field_map, tissue_field_maps, discovered_conditions)``.
    Raises ``ValueError`` if required fields for that preset are missing.
    """
    if preset == "spliceai2":
        discovered = _discover_spliceai2_fields(available)
        req_score_keys = ("ds_dg", "ds_dl", "ds_ag", "ds_al")
        missing = [k for k in req_score_keys if k not in discovered]
        if missing:
            raise ValueError(
                f"Missing required SpliceAI2 splicing fields in .svar3 store: {missing}. "
                f"Available fields: {sorted(available.keys())}."
            )
        return discovered, None, None

    if preset == "pangolin":
        per_tissue, tissues = _discover_pangolin_fields(available)
        if not tissues:
            raise ValueError(
                "No Pangolin tissue fields matching PANGOLIN_{tissue}_{GAIN,LOSS,GAIN_POS,LOSS_POS} "
                f"found in .svar3 store. Available fields: {sorted(available.keys())}."
            )
        flat: dict[str, str] = {}
        for t_map in per_tissue.values():
            for fk in t_map.values():
                flat[fk] = fk
        return flat, per_tissue, tissues

    resolved_map: dict[str, str] = {}
    missing_std: list[str] = []
    for logical_key, spec in _PRESETS[preset].items():
        actual = _resolve_field_key(spec, available)
        if actual is None:
            missing_std.append(f"{logical_key} ({spec})")
        else:
            resolved_map[logical_key] = actual
    if missing_std:
        raise ValueError(
            f"Missing required splicing fields in .svar3 store: {missing_std}. "
            f"Available fields: {sorted(available.keys())}."
        )
    return resolved_map, None, None


def _is_missing_int(value: Any, dtype: np.dtype[Any]) -> bool:
    if np.issubdtype(dtype, np.floating):
        return not bool(np.isfinite(float(value)))
    if np.issubdtype(dtype, np.signedinteger):
        return int(value) == int(np.iinfo(dtype).min)
    if np.issubdtype(dtype, np.unsignedinteger):
        return int(value) == int(np.iinfo(dtype).max)
    return False


def _decode_allele(raw: Any) -> str:
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        return bytes(raw).decode("ascii", errors="replace")
    return str(raw)


def _match_store_contig(contig_name: str, store_contigs: set[str]) -> str | None:
    if contig_name in store_contigs:
        return contig_name
    if contig_name.startswith("chr"):
        stripped = contig_name[3:]
        if stripped in store_contigs:
            return stripped
    else:
        prefixed = f"chr{contig_name}"
        if prefixed in store_contigs:
            return prefixed
    return None


class Svar3SpliceSource:
    """Per-haplotype splicing delta source backed by a ``genoray.SparseVar3`` store.

    Reads INFO and FORMAT splicing score/position fields directly for each
    queried ``(region, sample, ploid)`` cell so only variants actually carried
    by each haplotype are emitted.
    """

    def __init__(
        self,
        store: str | Path | SparseVar3,
        *,
        preset: PresetName | None = None,
        field_map: Mapping[str, str] | None = None,
        conditions: tuple[str, ...] | None = None,
        site_anchor: SiteAnchor = SiteAnchor.EXONIC_BOUNDARY,
    ) -> None:
        from genoray import SparseVar3

        if preset is not None and preset not in _PRESETS:
            raise ValueError(
                f"Unknown preset {preset!r}. Expected one of {sorted(_PRESETS)}."
            )
        if field_map is not None:
            unknown_keys = sorted(set(field_map.keys()) - _VALID_LOGICAL_KEYS)
            if unknown_keys:
                raise ValueError(
                    f"Unknown field_map key(s): {unknown_keys}. "
                    f"Valid keys: {sorted(_VALID_LOGICAL_KEYS)}."
                )

        base_store = store if isinstance(store, SparseVar3) else SparseVar3(store)
        available = base_store.available_fields

        tissue_field_maps: dict[str, dict[str, str]] | None = None
        discovered_conditions: tuple[str, ...] | None = None
        detected_preset = preset
        resolved_map: dict[str, str] = {}

        if preset is None and field_map is None:
            for cand in _AUTO_DETECT_ORDER:
                try:
                    resolved_map, tissue_field_maps, discovered_conditions = (
                        _resolve_preset_from_store(cand, available)
                    )
                    detected_preset = cand
                    break
                except ValueError:
                    continue
            if detected_preset is None:
                raise ValueError(
                    "Could not auto-detect a splicing preset from .svar3 store fields "
                    f"{sorted(available.keys())}. Tried presets: {list(_AUTO_DETECT_ORDER)}."
                )
        elif preset is not None and field_map is None:
            resolved_map, tissue_field_maps, discovered_conditions = (
                _resolve_preset_from_store(preset, available)
            )
        else:
            requested_map: dict[str, str] = {}
            if preset is not None:
                base_map, tissue_field_maps, discovered_conditions = (
                    _resolve_preset_from_store(preset, available)
                )
                if tissue_field_maps is None:
                    requested_map.update(base_map)
            assert field_map is not None
            requested_map.update(field_map)

            missing: list[str] = []
            for logical_key, spec in requested_map.items():
                actual = _resolve_field_key(spec, available)
                if actual is None:
                    missing.append(f"{logical_key} ({spec})")
                else:
                    resolved_map[logical_key] = actual

            if missing:
                raise ValueError(
                    f"Missing required splicing fields in .svar3 store: {missing}. "
                    f"Available fields: {sorted(available.keys())}."
                )

        if tissue_field_maps is not None:
            unique_keys = list(
                dict.fromkeys(
                    fk for t_map in tissue_field_maps.values() for fk in t_map.values()
                )
            )
        else:
            unique_keys = list(dict.fromkeys(resolved_map.values()))
        self._store: SparseVar3 = base_store.with_fields(unique_keys)
        self._store_contigs: set[str] = set(self._store.contigs)
        self._field_map: dict[str, str] = resolved_map
        self._tissue_field_maps: dict[str, dict[str, str]] | None = tissue_field_maps
        self._site_anchor: SiteAnchor = site_anchor
        if conditions is not None:
            self._conditions: tuple[str, ...] = tuple(conditions)
        elif discovered_conditions is not None:
            self._conditions = discovered_conditions
        else:
            self._conditions = ("agnostic",)
        model_id = (
            f"svar3:{detected_preset}"
            if detected_preset is not None
            else "svar3:custom"
        )
        self._metadata = SpliceMetadata(
            model_id=model_id,
            score_scale=ScoreScale.PROBABILITY,
            conditions=self._conditions,
            coord_space="genomic",
            site_anchor=site_anchor,
        )

    @classmethod
    def from_dataset(
        cls,
        ds: Dataset,
        *,
        preset: PresetName | None = None,
        field_map: Mapping[str, str] | None = None,
        conditions: tuple[str, ...] | None = None,
        site_anchor: SiteAnchor = SiteAnchor.EXONIC_BOUNDARY,
    ) -> Svar3SpliceSource:
        """Create a :class:`Svar3SpliceSource` sharing ``ds``'s ``.svar3`` store.

        Raises:
            ValueError: If ``ds`` is not backed by a ``.svar3`` store.
        """
        from ..._dataset._svar3_haps import Svar3Haps

        if not isinstance(ds._seqs, Svar3Haps):
            raise ValueError(
                "Svar3SpliceSource.from_dataset requires a .svar3-backed Dataset."
            )
        return cls(
            ds._seqs.store_path,
            preset=preset,
            field_map=field_map,
            conditions=conditions,
            site_anchor=site_anchor,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def is_sample_agnostic(self) -> bool:
        return False

    def fetch(
        self,
        regions: NDArray[np.int32],
        contig_names: Sequence[str],
        samples: Sequence[str],
        ploidy: int,
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        """Fetch per-haplotype :class:`VariantDeltas` in ``(region, sample, ploid)`` C-order."""
        regions = np.asarray(regions, dtype=np.int32)
        n_regions = int(regions.shape[0])
        sample_list = list(samples)
        n_samples = len(sample_list)
        n_total = n_regions * n_samples * ploidy

        if conditions is None:
            active_conditions = self._conditions
            meta = self._metadata
        else:
            active_conditions = tuple(conditions)
            unknown = [c for c in active_conditions if c not in self._conditions]
            if unknown:
                raise ValueError(
                    f"Unknown condition(s) {unknown}. Available: {list(self._conditions)}."
                )
            meta = SpliceMetadata(
                model_id=self._metadata.model_id,
                score_scale=self._metadata.score_scale,
                conditions=active_conditions,
                coord_space=self._metadata.coord_space,
                site_anchor=self._metadata.site_anchor,
                assembly=self._metadata.assembly,
                annotation_version=self._metadata.annotation_version,
            )

        out: list[SplicePrediction] = [
            SplicePrediction(metadata=meta, deltas=_empty_deltas())
            for _ in range(n_total)
        ]
        if n_total == 0:
            return out

        active_events_by_cond: list[tuple[str, str, str | None, str]] = []
        if self._tissue_field_maps is not None:
            for cond in active_conditions:
                t_map = self._tissue_field_maps.get(cond)
                if t_map is None:
                    continue
                for ds_key, dp_key, event_type in _EVENT_SPECS:
                    if ds_key in t_map:
                        active_events_by_cond.append(
                            (cond, t_map[ds_key], t_map.get(dp_key), event_type)
                        )
        else:
            for ds_key, dp_key, event_type in _EVENT_SPECS:
                if ds_key in self._field_map:
                    for cond in active_conditions:
                        active_events_by_cond.append(
                            (
                                cond,
                                self._field_map[ds_key],
                                self._field_map.get(dp_key),
                                event_type,
                            )
                        )
        if not active_events_by_cond:
            return out

        cids = regions[:, 0]
        for ci in np.unique(cids):
            ci_int = int(ci)
            contig_name = contig_names[ci_int]
            matched_contig = _match_store_contig(contig_name, self._store_contigs)
            if matched_contig is None:
                continue

            qsel = np.nonzero(cids == ci)[0]
            reg_pairs = [
                (int(regions[r, 1]), int(regions[r, 2])) for r in qsel.tolist()
            ]
            ragged = self._store.decode(matched_contig, reg_pairs, samples=sample_list)
            data = ragged.data
            offsets = np.asarray(ragged.offsets, dtype=np.int64)
            pos_arr = np.asarray(data["pos"], dtype=np.int32)
            allele_arr = data["allele"]
            store_ploidy = int(ragged.shape[2])
            eff_ploidy = min(ploidy, store_ploidy)

            for local_r, global_r in enumerate(qsel.tolist()):
                for s_idx in range(n_samples):
                    for p_idx in range(eff_ploidy):
                        cell_idx = (local_r * n_samples + s_idx) * store_ploidy + p_idx
                        start = int(offsets[cell_idx])
                        end = int(offsets[cell_idx + 1])
                        if start >= end:
                            continue

                        chroms: list[str] = []
                        poss: list[int] = []
                        refs: list[str] = []
                        alts: list[str] = []
                        strands: list[str] = []
                        conds: list[str] = []
                        events: list[str] = []
                        d_scores: list[float] = []
                        d_poss: list[int] = []

                        for v_idx in range(start, end):
                            v_pos = int(pos_arr[v_idx])
                            v_alt = _decode_allele(allele_arr[v_idx])
                            for (
                                cond,
                                score_key,
                                pos_key,
                                event_type,
                            ) in active_events_by_cond:
                                score_arr = data[score_key]
                                raw_val = float(score_arr[v_idx])
                                if not np.isfinite(raw_val):
                                    continue
                                if event_type.endswith("_loss") and raw_val != 0.0:
                                    delta_score = -abs(raw_val)
                                else:
                                    delta_score = raw_val

                                delta_pos = 0
                                if pos_key is not None:
                                    pos_field_arr = data[pos_key]
                                    raw_pos = pos_field_arr[v_idx]
                                    if not _is_missing_int(
                                        raw_pos, np.dtype(pos_field_arr.dtype)
                                    ):
                                        delta_pos = int(raw_pos)

                                chroms.append(contig_name)
                                poss.append(v_pos)
                                refs.append("")
                                alts.append(v_alt)
                                strands.append("+")
                                conds.append(cond)
                                events.append(event_type)
                                d_scores.append(delta_score)
                                d_poss.append(delta_pos)

                        if chroms:
                            df = pl.DataFrame(
                                {
                                    "chrom": pl.Series(chroms, dtype=pl.String),
                                    "pos": pl.Series(poss, dtype=pl.Int32),
                                    "ref": pl.Series(refs, dtype=pl.String),
                                    "alt": pl.Series(alts, dtype=pl.String),
                                    "strand": pl.Series(strands, dtype=pl.String),
                                    "condition": pl.Series(conds, dtype=pl.String),
                                    "event_type": pl.Series(events, dtype=pl.String),
                                    "delta_score": pl.Series(
                                        d_scores, dtype=pl.Float32
                                    ),
                                    "delta_pos": pl.Series(d_poss, dtype=pl.Int32),
                                }
                            )
                            out_idx = (global_r * n_samples + s_idx) * ploidy + p_idx
                            out[out_idx] = SplicePrediction(
                                metadata=meta, deltas=VariantDeltas(table=df)
                            )

        return out
