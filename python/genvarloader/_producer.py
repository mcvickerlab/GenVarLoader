"""Producer subprocess entrypoint for mode='double_buffered'."""

from __future__ import annotations

import os
import traceback
import warnings
from dataclasses import replace
from multiprocessing.shared_memory import SharedMemory
from typing import TYPE_CHECKING

import numpy as np

from ._shm_layout import write_chunk

if TYPE_CHECKING:
    from ._dataset._recipe import Svar3Recipe, WrittenRecipe


def _apply_schema(ds, schema: dict):
    """Reapply a serializable schema dict to a freshly rebuilt Dataset.

    ``ds`` is what a recipe's ``open`` returns (any recipe kind): the schema
    carries only settings, never how the dataset was opened.
    """
    if schema.get("splice_info") is False and ds.is_spliced:
        # The recipe re-spliced on open but the parent is unspliced: undo it
        # first, so every later setting applies to the unspliced rows.
        ds = ds.with_settings(splice_info=False)
    if schema.get("with_seqs", "UNSET") != "UNSET":
        if schema.get("window_opt") is not None:
            from ._dataset._flat_variants import VarWindowOpt

            ds = ds.with_seqs(VarWindowOpt(**schema["window_opt"]))
        elif schema["with_seqs"] == "variants" and schema.get("flank_length"):
            from ._dataset._options import VariantsOpt

            ds = ds.with_seqs(
                VariantsOpt(
                    flank_length=schema["flank_length"],
                    token_alphabet=schema["token_alphabet"],
                    unknown_token=schema["unknown_token"],
                    flank_source=schema.get("flank_source") or "reference",
                )
            )
        else:
            ds = ds.with_seqs(schema["with_seqs"])
    if "with_tracks" in schema:
        ds = ds.with_tracks(schema["with_tracks"])
    if schema.get("output_format") == "flat":
        ds = ds.with_output_format("flat")
    settings_kwargs: dict = {}
    if schema.get("deterministic") is not None:
        settings_kwargs["deterministic"] = schema["deterministic"]
    if schema.get("rc_neg") is not None:
        settings_kwargs["rc_neg"] = schema["rc_neg"]
    if schema.get("jitter") is not None:
        settings_kwargs["jitter"] = schema["jitter"]
    if schema.get("min_af") is not None:
        settings_kwargs["min_af"] = schema["min_af"]
    if schema.get("max_af") is not None:
        settings_kwargs["max_af"] = schema["max_af"]
    if schema.get("var_filter") is not None:
        settings_kwargs["var_filter"] = schema["var_filter"]
    var_fields = schema.get("var_fields")
    # Replay only a change from the reconstructor's current var_fields: a no-op
    # replay would just re-validate fields the backend already holds. (SVAR3 now
    # accepts var_fields from its available_var_fields like the other backends.)
    if var_fields is not None and list(var_fields) != list(
        getattr(ds._seqs, "var_fields", None) or []
    ):
        settings_kwargs["var_fields"] = var_fields
    if schema.get("unphased_union") is not None:
        settings_kwargs["unphased_union"] = schema["unphased_union"]
    if schema.get("dummy_variant") is not None:
        from ._dataset._flat_variants import DummyVariant

        settings_kwargs["dummy_variant"] = DummyVariant(**schema["dummy_variant"])
    if settings_kwargs:
        # min_af/max_af are deprecated; the parent already warned when they were
        # set, so replaying them here must not warn again in the worker.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="min_af/max_af", category=DeprecationWarning
            )
            ds = ds.with_settings(**settings_kwargs)
    if schema.get("output_length") is not None:
        ds = ds.with_len(schema["output_length"])
    regions = schema.get("region_subset_idxs")
    samples = schema.get("sample_subset_idxs")
    if regions is not None or samples is not None:
        ds = ds.subset_to(
            regions=None if regions is None else np.asarray(regions, np.intp),
            samples=None if samples is None else np.asarray(samples, np.intp),
        )
    # Last: the output settings it depends on are in place.
    if schema.get("landmarks") is not None:
        from ._dataset._landmarks import Landmarks

        coords = np.empty_like(schema["landmarks"])
        coords[ds._idxer.full_region_idxs] = schema["landmarks"]
        ds = replace(ds, _landmarks=Landmarks(coords, ds._seqs.stored_ploidy))
    return ds


def producer_main(
    recipe: WrittenRecipe | Svar3Recipe,
    schema: dict,
    shm_names: list[str],
    events: list[tuple],
    index_queue,
    exc_q,
) -> None:
    """Producer subprocess: rebuilds the dataset from its recipe, replays schema, writes chunks to shm slots."""
    try:
        if os.environ.get("GVL_TEST_PRODUCER_RAISE") == "1":
            raise RuntimeError("test-injected producer failure")

        reference_path = schema.get("reference_path")
        ref = None
        if reference_path is not None:
            from ._dataset._reference import Reference

            ref = Reference.from_path(
                reference_path, in_memory=schema.get("reference_in_memory", True)
            )
        ds = _apply_schema(recipe.open(ref), schema)

        shms = [SharedMemory(name=n) for n in shm_names]
        try:
            while True:
                item = index_queue.get()
                if item is None:
                    return
                slot_idx, r_idx, s_idx, _n_batches = item
                free, ready = events[slot_idx]
                free.wait()
                chunk = ds[r_idx, s_idx]
                arrays = list(chunk) if isinstance(chunk, tuple) else [chunk]
                write_chunk(shms[slot_idx].buf, arrays, n_instances=len(r_idx))
                free.clear()
                ready.set()
        finally:
            for s in shms:
                try:
                    s.close()
                except Exception:
                    pass
    except Exception as e:
        try:
            exc_q.put((type(e).__name__, str(e), traceback.format_exc()))
        except Exception:
            pass
