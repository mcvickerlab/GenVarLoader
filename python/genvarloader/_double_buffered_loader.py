"""mode='double_buffered' dataloader: subprocess producer + 2-slot shm ping-pong."""

from __future__ import annotations

import multiprocessing as mp
import os
import uuid
import weakref
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from multiprocessing.shared_memory import SharedMemory

from ._chunked import slice_chunk
from ._shm_layout import read_chunk, HEADER_RESERVED
from ._slot_overhead import slot_overhead_bytes

if TYPE_CHECKING:
    import torch.utils.data as td

    from ._dataset._impl import Dataset
    from ._torch import EpochPlanner


def _cleanup(shms: list, producer_ref) -> None:
    """Finalizer: terminate producer and release/unlink shm slots."""
    proc = producer_ref() if callable(producer_ref) else None
    if proc is not None:
        try:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        except Exception:
            pass
    for shm in shms:
        try:
            shm.close()
        except Exception:
            pass
        try:
            shm.unlink()
        except Exception:
            pass


def _build_producer_schema(ds: "Dataset") -> dict:
    """Build the serializable schema dict the producer subprocess replays.

    Factored out of ``_spawn_producer`` so it is a pure function of ``ds``
    (no process spawn, no recipe needed), which lets
    tests exercise the exact schema-emission logic directly and feed the
    result straight into ``_producer._apply_schema`` for a full round trip.

    Args:
        ds: The dataset the producer subprocess should replay.

    Returns:
        A plain dict of JSON/pickle-safe primitives describing how to
        rebuild ``ds`` from ``ds._recipe.open(reference)`` (a written or an
        ``Dataset.from_svar3`` dataset alike). If the recipe carries
        ``splice_info`` (so it rebuilds a spliced dataset) the schema has
        ``"splice_info": False``, which the producer replays to match the
        (necessarily unspliced) ``ds``.

    Raises:
        ValueError: If ``ds`` is currently spliced, or uses a non-default track
            ``insertion_fill`` strategy, neither of which ``mode='double_buffered'``
            supports.
    """
    from ._dataset._reconstruct import Haps
    from ._dataset._insertion_fill import Repeat5p

    if ds.is_spliced:
        raise ValueError(
            "mode='double_buffered' is not supported when splice_info is set; "
            "use mode='buffered' instead."
        )
    tracks = ds._tracks
    if tracks is not None and tracks.insertion_fill:
        non_default = {
            name: fill
            for name, fill in tracks.insertion_fill.items()
            if not isinstance(fill, Repeat5p)
        }
        if non_default:
            raise ValueError(
                "mode='double_buffered' is not supported when non-default insertion_fill "
                f"strategies are set ({list(non_default)}); use mode='buffered' instead."
            )

    schema: dict = {
        "with_seqs": ds.sequence_type,
        "with_tracks": ds.active_tracks if ds.active_tracks else False,
        "deterministic": ds.deterministic,
        "rc_neg": ds.rc_neg,
        "jitter": ds.jitter,
        "output_format": ds.output_format,
    }
    # A recipe opened with ``splice_info`` rebuilds a spliced dataset; when the
    # parent has since turned splicing off, the producer must turn it off too.
    recipe = ds._recipe
    if recipe is not None and recipe.splice_info is not None:
        schema["splice_info"] = False
    if ds.output_length != "ragged":
        schema["output_length"] = ds.output_length
    # The loader indexes the producer's dataset with the parent's (subset)
    # positions, so the producer must see the same subset. Subset indices are
    # full-dataset input indices: replayed on the fresh dataset, they select
    # the same rows in the same order.
    idxer = ds._idxer
    if idxer.region_subset_idxs is not None:
        schema["region_subset_idxs"] = np.asarray(idxer.region_subset_idxs).tolist()
    if idxer.sample_subset_idxs is not None:
        schema["sample_subset_idxs"] = np.asarray(idxer.sample_subset_idxs).tolist()

    seqs = ds._seqs
    if isinstance(seqs, Haps):
        if seqs.min_af is not None:
            schema["min_af"] = seqs.min_af
        if seqs.max_af is not None:
            schema["max_af"] = seqs.max_af
        if seqs.filter is not None:
            schema["var_filter"] = seqs.filter
        if hasattr(seqs, "var_fields"):
            schema["var_fields"] = list(seqs.var_fields)
        if seqs.unphased_union:
            # Folds ploidy -> 1 for "variants"/"variant-windows" output (see
            # Dataset.with_settings' unphased_union docs). The parent process
            # sizes the shm slot from the folded ploidy-1 shape, so the
            # producer subprocess MUST replay this setting -- otherwise it
            # decodes at the on-disk ploidy and emits mismatched (larger)
            # rows, which either overflows the slot or silently diverges from
            # mode="buffered"/mode=None output.
            schema["unphased_union"] = True

        # Key Config A vs Config B on the actual output kind
        # (``ds.sequence_type``), not on ``seqs.window_opt`` truthiness:
        # ``Haps.window_opt`` is never cleared when the builder chain
        # switches away from ``with_seqs(VarWindowOpt(...))`` (see
        # ``_impl.py``'s ``with_seqs``), so a chain like
        # ``.with_seqs(opt).with_seqs(VariantsOpt(flank_length=...))``
        # leaves a *stale* non-None
        # ``window_opt`` sitting alongside an *active* flank config.
        # Branching on truthiness would silently take the Config-A branch
        # and drop the real flank settings from the schema.
        window_opt = getattr(seqs, "window_opt", None)
        if ds.sequence_type == "variant-windows" and window_opt is not None:
            schema["window_opt"] = {
                "flank_length": window_opt.flank_length,
                "token_alphabet": window_opt.token_alphabet,
                "unknown_token": window_opt.unknown_token,
                "ref": window_opt.ref,
                "alt": window_opt.alt,
                "flank_source": window_opt.flank_source,
            }
        elif (
            ds.sequence_type == "variants"
            and getattr(seqs, "flank_length", None)
            and seqs.token_lut is not None
        ):
            # Plain-variants ride-along flank tokens (Config B). ``Haps``
            # stores the normalized ``token_alphabet`` alongside the derived
            # LUT (see ``_haps.py``), so read it directly instead of
            # inverting the LUT.
            schema["flank_length"] = seqs.flank_length
            schema["token_alphabet"] = seqs.token_alphabet
            schema["unknown_token"] = seqs.unknown_token
            schema["flank_source"] = seqs.flank_source

        dummy_variant = getattr(seqs, "dummy_variant", None)
        if dummy_variant is not None:
            # Emitted as a plain field dict (not the DummyVariant object itself)
            # to match the window_opt/flank-tokens pattern above -- the producer
            # subprocess rebuilds it via ``DummyVariant(**schema["dummy_variant"])``.
            schema["dummy_variant"] = {
                "start": dummy_variant.start,
                "ilen": dummy_variant.ilen,
                "dosage": dummy_variant.dosage,
                "ref": dummy_variant.ref,
                "alt": dummy_variant.alt,
                "info": dict(dummy_variant.info),
            }

    ref = getattr(ds, "reference", None)
    if ref is not None:
        ref_path = getattr(ref, "path", None)
        if ref_path is not None:
            schema["reference_path"] = str(ref_path)
            # Detect whether the reference was opened as a memmap (in_memory=False).
            # If so, tell the producer subprocess to do the same, ensuring
            # identical data is returned for the same (r, s) indices.
            ref_data = getattr(ref, "reference", None)
            schema["reference_in_memory"] = not isinstance(ref_data, np.memmap)

    if ds._landmarks is not None:
        # In input order over the full dataset. The producer applies its own map to
        # its sorted order, which may break ties between equal regions differently.
        schema["landmarks"] = ds._landmarks.coords[ds._idxer.full_region_idxs]

    return schema


def _reshape_ragged_for_chunk(views: list, n_instances: int) -> list:
    """Re-introduce the ploidy axis on any Ragged / _Flat that the shm reader flattened to (n_groups, None).

    _FlatVariants / RaggedVariants already carry ploidy (regular_size) and are left unchanged.
    FlatVariantWindows is likewise a passthrough: the shm reader builds its per-slot
    shapes directly as (b, rs, None, None), so no reshape is needed.
    """
    from seqpro.rag import Ragged

    from ._ragged import RaggedAnnotatedHaps
    from ._flat import _Flat, _FlatAnnotatedHaps
    from ._dataset._flat_variants import FlatVariantWindows
    from ._dataset._rag_variants import RaggedVariants

    def _reshape_one(arr):
        # RaggedVariants is a record Ragged that already carries the ploidy axis;
        # it is now a Ragged subclass, so it would otherwise enter the generic
        # `isinstance(arr, Ragged)` branch below, which assumes a single-field
        # Ragged with .data/.offsets (invalid on a record). Leave it unchanged.
        if isinstance(arr, RaggedVariants):
            return arr
        if isinstance(arr, Ragged):
            n_groups = arr.shape[0]
            if (
                n_groups != n_instances
                and n_instances > 0
                and n_groups % n_instances == 0
            ):
                ploidy = n_groups // n_instances
                arr = Ragged.from_offsets(
                    arr.data, (n_instances, ploidy, None), arr.offsets
                )
            return arr
        if isinstance(arr, _Flat):
            n_groups = arr.shape[0]
            if (
                n_groups != n_instances
                and n_instances > 0
                and n_groups % n_instances == 0
            ):
                ploidy = n_groups // n_instances
                arr = arr.reshape((n_instances, ploidy))
            return arr
        return arr

    result: list = []
    for arr in views:
        if isinstance(arr, FlatVariantWindows):
            # The shm reader already builds correct (b, rs, None, None) per-slot
            # shapes from regular_size; don't let the generic branches mangle it.
            result.append(arr)
            continue
        if isinstance(arr, RaggedAnnotatedHaps):
            arr = RaggedAnnotatedHaps(
                haps=_reshape_one(arr.haps),
                var_idxs=_reshape_one(arr.var_idxs),
                ref_coords=_reshape_one(arr.ref_coords),
            )
        elif isinstance(arr, _FlatAnnotatedHaps):
            arr = _FlatAnnotatedHaps(
                haps=_reshape_one(arr.haps),
                var_idxs=_reshape_one(arr.var_idxs),
                ref_coords=_reshape_one(arr.ref_coords),
            )
        else:
            arr = _reshape_one(arr)
        result.append(arr)
    return result


class _DoubleBufferedIterable:
    """Iterable that reads chunks from a pair of shared-memory slots.

    The producer subprocess writes chunks into alternating slots; the consumer
    reads and yields mini-batches. Events coordinate access: ``free[i]`` means
    the consumer has finished reading slot ``i`` (producer may write); ``ready[i]``
    means the producer has filled slot ``i`` (consumer may read).
    """

    def __init__(
        self,
        dataset: "Dataset",
        epochs: "EpochPlanner",
        finish_batch: Callable,
        copy: bool,
        heartbeat_seconds: float,
    ) -> None:
        self._dataset = dataset
        self._epochs = epochs
        self._finish_batch = finish_batch
        self._copy = copy
        self._heartbeat = heartbeat_seconds
        # Identifies the newest iterator; older ones must stop using the slots.
        self._epoch = 0
        # Slots whose chunk was requested but not released yet, oldest first.
        self._in_flight: deque[int] = deque()

        # Each epoch has its own order, hence its own peak chunk size, but no chunk
        # exceeds slot_bytes. Untouched shm pages take no memory, so slots larger
        # than the chunks they end up holding cost nothing.
        capacity = HEADER_RESERVED + epochs.slot_bytes + slot_overhead_bytes(dataset)
        suffix = uuid.uuid4().hex[:8]
        self._shm_names = [f"gvl-{os.getpid()}-{suffix}-{i}" for i in range(2)]
        self._shms = [
            SharedMemory(create=True, name=n, size=capacity) for n in self._shm_names
        ]

        ctx = mp.get_context("spawn")
        self._ctx = ctx
        # events[i] = (free_event, ready_event); free starts set, ready starts clear.
        self._events: list[tuple] = [(ctx.Event(), ctx.Event()) for _ in range(2)]
        for free, ready in self._events:
            free.set()
            ready.clear()

        self._index_queue = ctx.Queue()
        self._exc_q: mp.Queue = ctx.Queue()
        self._producer: mp.Process | None = None

        shm_snapshot = list(self._shms)
        producer_holder: list[mp.Process | None] = [None]

        def _producer_getter():
            return producer_holder[0]

        self._producer_holder = producer_holder
        # weakref.finalize handles cleanup both on garbage collection AND at
        # interpreter exit, without retaining a strong reference. Do NOT also
        # atexit.register(self.close): a bound method keeps the loader alive for
        # the whole process, so per-loader producers + shm would accumulate
        # (e.g. one loader per bench cell) until exit and exhaust RAM.
        weakref.finalize(self, _cleanup, shm_snapshot, _producer_getter)

    def _spawn_producer(self) -> None:
        from ._producer import producer_main

        ds = self._dataset
        schema = _build_producer_schema(ds)

        recipe = ds._recipe
        if recipe is None:
            raise RuntimeError(
                "mode='double_buffered' requires a dataset opened with Dataset.open or"
                " Dataset.from_svar3; the dummy in-memory dataset cannot be rebuilt"
                " in the producer subprocess."
            )

        proc = self._ctx.Process(
            target=producer_main,
            args=(
                recipe,
                schema,
                list(self._shm_names),
                self._events,
                self._index_queue,
                self._exc_q,
            ),
            daemon=True,
        )
        proc.start()
        self._producer = proc
        self._producer_holder[0] = proc

    def _request(self, slot_idx: int, chunk: tuple) -> None:
        """Ask the producer to write ``chunk`` into a free slot."""
        self._index_queue.put((slot_idx, *chunk))
        self._in_flight.append(slot_idx)

    def _wait_oldest(self) -> int:
        """Wait until the oldest requested chunk is written and return its slot."""
        assert self._producer is not None
        slot_idx = self._in_flight[0]
        _free, ready = self._events[slot_idx]
        while not ready.wait(timeout=self._heartbeat):
            if not self._producer.is_alive():
                raise self._reraise_or_die()
        if not self._exc_q.empty():
            raise self._reraise_or_die()
        return slot_idx

    def _release_oldest(self) -> None:
        """Hand the oldest requested chunk's slot back to the producer."""
        free, ready = self._events[self._in_flight.popleft()]
        ready.clear()
        free.set()

    def __iter__(self):
        idx, plan = self._epochs.draw()
        batch_idxs = slice_chunk(idx, plan.batch_size)
        self._epoch += 1
        epoch = self._epoch

        if self._producer is None:
            self._spawn_producer()

        # An epoch that was stopped early leaves requested chunks behind.
        while self._in_flight:
            self._wait_oldest()
            self._release_oldest()

        flat = self._dataset.output_format == "flat"
        chunks = list(plan)

        # At most one request per slot is outstanding, so there is little to drain
        # if this epoch is stopped early. The producer handles requests in order,
        # so chunk i always lands in slot i % 2.
        for i, chunk in enumerate(chunks[:2]):
            self._request(i, chunk)

        for i in range(len(chunks)):
            slot_idx = self._wait_oldest()

            _n_inst, views = read_chunk(
                self._shms[slot_idx].buf, copy=self._copy, flat=flat
            )
            views = _reshape_ragged_for_chunk(views, int(_n_inst))
            chunk_output: object = tuple(views) if len(views) > 1 else views[0]

            # A chunk is whole batches. Its batches come first in the zip, so that none
            # of the epoch's indices are lost when it ends.
            for batch, batch_idx in zip(
                slice_chunk(chunk_output, plan.batch_size), batch_idxs
            ):
                yield self._finish_batch(batch, batch_idx)
                if self._epoch != epoch:
                    raise RuntimeError(
                        "This mode='double_buffered' iterator was replaced by a newer"
                        " iterator over the same loader. Use one loader per"
                        " concurrent iterator."
                    )

            self._release_oldest()
            if i + 2 < len(chunks):
                self._request(slot_idx, chunks[i + 2])

    def _reraise_or_die(self) -> RuntimeError:
        """Build a RuntimeError from exc_q contents or a generic ProducerDied."""
        try:
            if not self._exc_q.empty():
                tname, msg, tb = self._exc_q.get_nowait()
                return RuntimeError(f"ProducerError ({tname}): {msg}\n{tb}")
        except Exception:
            pass
        return RuntimeError(
            "ProducerDied: producer subprocess exited without an exception in the queue"
        )

    def __len__(self) -> int:
        return len(self._epochs)

    def close(self) -> None:
        """Shut down the producer and release shared-memory resources."""
        producer = self._producer
        if producer is not None and producer.is_alive():
            try:
                self._index_queue.put(None)
                producer.join(timeout=5)
                if producer.is_alive():
                    producer.terminate()
                    producer.join(timeout=2)
            except Exception:
                pass

        for shm in self._shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        # Clear list so finalizer is idempotent.
        self._shms.clear()  # idempotent: prevents double-unlink in finalizer


def make_double_buffered_dataset(
    dataset: "Dataset",
    epochs: "EpochPlanner",
    finish_batch: Callable,
    copy: bool = True,
    heartbeat_seconds: float = 60.0,
) -> "td.IterableDataset":
    """Create a PyTorch IterableDataset backed by the double-buffered producer.

    Args:
        dataset: The gvl Dataset to read from (opened with :meth:`Dataset.open`
            or :meth:`Dataset.from_svar3`; the producer rebuilds it from its recipe).
        epochs: Draws the order and chunks of each epoch. Its ``slot_bytes`` sizes
            each of the two shared-memory slots.
        finish_batch: Called as ``finish_batch(batch, idx)`` on every mini-batch,
            with its indices from the sampler, in the consuming process; its return
            value is yielded.
        copy: If True (default), batches own their data. If False, zero-copy views
            are returned — valid only until the next batch is yielded.
        heartbeat_seconds: Seconds to wait per slot before checking producer liveness.
    """
    import torch.utils.data as td

    class _DBTorchDataset(td.IterableDataset):
        def __init__(self_inner) -> None:
            self_inner._impl = _DoubleBufferedIterable(
                dataset,
                epochs,
                finish_batch,
                copy,
                heartbeat_seconds,
            )

        def __iter__(self_inner):
            return iter(self_inner._impl)

        def __len__(self_inner) -> int:
            return len(self_inner._impl)

    return _DBTorchDataset()
