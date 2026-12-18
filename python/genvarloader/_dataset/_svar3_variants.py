"""SVAR3 ``"variants"`` output: flat per-cell variant records.

A cell (one query's ploid) gets exactly the calls the haplotype reconstruction
consumes for it (``svar3_variants``; see ``src/svar3/variants.rs``), so its
records and its reconstructed haplotype always agree. The fields and their
order match SVAR1's :func:`~._flat_variants.get_variants_flat`: ``alt``,
``start``, then ``ref`` and ``ilen`` when requested, then the requested stored
INFO/FORMAT fields in ``var_fields`` order. The FFI returns each stored field
as raw little-endian bytes per call; they are viewed with the dtype the store
records (:meth:`Svar3Haps.var_field_dtype`). INFO is the site's value, FORMAT
the sample's; a missing value is the dtype's sentinel or the field's default,
as in ``SparseVar3.decode``.

genoray stores no anchor base for a pure deletion; the FFI recovers it from the
reference, so a deletion's ``alt`` is its anchor base as in SVAR1. ``ref`` is
read from the reference too: ``reference[start : start + 1 + max(-ilen, 0)]``.
Both need a reference, which :meth:`Svar3Haps.__call__` checks first.

Reverse-complementing for ``rc_neg`` stays in ``_query.py``, as for SVAR1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from genoray._types import POS_TYPE
from numpy.typing import NDArray

from .._flat import _Flat
from .._threads import should_parallelize
from .._utils import lengths_to_offsets
from ..genvarloader import svar3_variant_sizes, svar3_variants
from ._flat_variants import (
    _assemble_variant_buffers_rust,
    _FlatAlleles,
    _FlatVariants,
    FlatVariantWindows,
    FlatWindow,
    _gather_alleles,
    VarWindowOpt,
    _WINDOW_FIELD_NAMES,
)

if TYPE_CHECKING:
    from .._gpu._payload import WindowPayload
    from ._svar3_haps import Svar3Haps


def svar3_variants_flat(
    haps: "Svar3Haps", idx: NDArray[np.integer], regions: NDArray[np.integer]
) -> "_FlatVariants | WindowPayload":
    """The ``(b, P, ~v)`` variant records of each query, as :class:`_FlatVariants`.

    One ``svar3_variants`` call per contig group; the groups' cells are then
    gathered back to batch order (cell ``q * P + p``) by the shared allele
    assembly kernel. Then, as SVAR1's ``get_variants_flat``: the exonic filter
    (a mask over the gathered records, before assembly), the unphased-union
    fold, the allele/flank-token assembly, and the empty-group dummy fill.

    Args:
        haps: The SVAR3 reconstructor. Must have a reference.
        idx: Flat ``(region, sample)`` dataset indices of the queries.
        regions: ``(b, 3+)`` query regions ``(contig, start, end, ...)``. The read
            window comes from the region index; ``start``/``end`` bound only the
            exonic filter.

    Returns:
        The records, with fields ``alt``, ``start``, then ``ref``, ``ilen`` and
        the stored INFO/FORMAT fields that are in ``haps.var_fields``, plus
        ``flank_tokens`` when flank tokens are requested; ``(b, 1, ~v)`` under
        ``unphased_union``. A ``WindowPayload`` instead for deferred/device
        flank tokens (``VariantsOpt(deferred=True / device=...)``).

    Raises:
        ValueError: ``min_af``/``max_af`` is set.
    """
    from ._svar3_haps import _BUILTIN_VAR_FIELDS

    haps._guard_unsupported(variants=True)
    want_flank = bool(haps.flank_length) and haps.token_lut is not None
    ref = haps.reference
    assert ref is not None, "SVAR3 variants need a reference"

    b = len(idx)
    regions = np.asarray(regions, np.int32)
    want_ref = "ref" in haps.var_fields
    stored = [f for f in haps.var_fields if f not in _BUILTIN_VAR_FIELDS]
    g = _gather_svar3_records(haps, idx, regions, want_ref=want_ref)
    rec, row_offsets, eff_P = g.rec, g.row_offsets, g.eff_P
    all_pos, all_ilen = g.pos, g.ilen

    L = int(haps.flank_length or 0)
    flank_deferred = want_flank and haps.flank_on_device
    build_flank = want_flank and not flank_deferred
    v_contigs = g.v_contigs if want_flank else np.zeros(len(rec), np.int32)
    bufs = _assemble_variant_buffers_rust(
        0,  # variants mode
        rec,
        row_offsets,
        g.alt,
        g.alt_offsets,
        g.ref,
        g.ref_offsets,
        want_ref,  # want_ref_bytes
        build_flank,  # want_flank
        0,  # ref_mode (unused in variants mode)
        0,  # alt_mode (unused)
        L,
        haps.token_lut,
        v_contigs,
        all_pos,
        all_ilen,
        np.ascontiguousarray(ref.reference, np.uint8)
        if build_flank
        else np.zeros(0, np.uint8),
        np.ascontiguousarray(ref.offsets, np.int64)
        if build_flank
        else np.zeros(1, np.int64),
        ref.pad_char,
        want_flank and haps.flank_source == "haplotype",  # hap_flanks
    )

    shape: tuple[int | None, ...] = (b, eff_P, None)
    alt_data, alt_seq_off = bufs["alt"]
    fields: dict[str, Any] = {
        "alt": _FlatAlleles(
            np.asarray(alt_data, np.uint8),
            np.asarray(alt_seq_off, np.int64),
            row_offsets,
            shape,
        ),
        "start": _Flat.from_offsets(all_pos[rec].astype(POS_TYPE), shape, row_offsets),
    }
    if want_ref:
        ref_data, ref_seq_off = bufs["ref"]
        fields["ref"] = _FlatAlleles(
            np.asarray(ref_data, np.uint8),
            np.asarray(ref_seq_off, np.int64),
            row_offsets,
            shape,
        )
    if "ilen" in haps.var_fields:
        fields["ilen"] = _Flat.from_offsets(all_ilen[rec], shape, row_offsets)
    for f in stored:
        vals = g.fields[f][rec]
        fields[f] = _Flat.from_offsets(vals, shape, row_offsets)
    flat = _FlatVariants(fields)
    if "flank_tokens" in bufs:
        tok, off = bufs["flank_tokens"]
        flat.flank_tokens = _Flat.from_offsets(
            tok, (b, eff_P, None, 2 * L), np.asarray(off, np.int64)
        )
    # Empty-group dummy fill (scalars, alleles and flank tokens), as SVAR1.
    if haps.dummy_variant is not None:
        flat = flat.fill_empty_groups(haps.dummy_variant, unk=haps.unknown_token)
    if flank_deferred:
        return _flank_payload(
            haps, flat, rec, row_offsets, v_contigs, all_pos, all_ilen
        )
    return flat


def svar3_variant_windows_flat(
    haps: "Svar3Haps", idx: NDArray[np.integer], regions: NDArray[np.integer]
) -> "FlatVariantWindows | WindowPayload":
    """The ``(b, P, ~v)`` allele windows of each query, as :class:`FlatVariantWindows`.

    Mirrors the windows branch of SVAR1's ``get_variants_flat``: the gathered
    records (:func:`_gather_svar3_records`, including the exonic filter and the
    unphased-union fold) go through the shared allele/flank kernel in windows
    mode, with reference-source flanks. The scalar fields are ``start``,
    ``ilen`` when requested, then the requested stored INFO/FORMAT fields; the
    alleles themselves are only emitted as window/token buffers.

    Args:
        haps: The SVAR3 reconstructor. Must have a reference and a
            :class:`~genvarloader.VarWindowOpt`.
        idx: Flat ``(region, sample)`` dataset indices of the queries.
        regions: ``(b, 3+)`` query regions ``(contig, start, end, ...)``. The
            read window comes from the region index; ``start``/``end`` bound
            only the exonic filter.

    Returns:
        The windows, shaped ``(b, P, ~v, ~tokens)`` (``P`` is 1 under
        ``unphased_union``). With ``VarWindowOpt(deferred=True / device=...)``,
        a CPU ``kind="windows"`` ``WindowPayload`` carrying the inputs of the
        window build instead.

    Raises:
        ValueError: ``min_af``/``max_af`` is set.
    """
    from ._svar3_haps import _BUILTIN_VAR_FIELDS

    haps._guard_unsupported(variants=True)
    opt = haps.window_opt
    assert opt is not None and haps.token_lut is not None
    ref = haps.reference
    assert ref is not None, "SVAR3 variant windows need a reference"

    b = len(idx)
    regions = np.asarray(regions, np.int32)
    stored = [f for f in haps.var_fields if f not in _BUILTIN_VAR_FIELDS]
    g = _gather_svar3_records(
        haps,
        idx,
        regions,
        want_ref=opt.ref == "allele",
    )
    L = opt.flank_length
    shape: tuple[int | None, ...] = (b, g.eff_P, None)
    fields: dict[str, Any] = {
        "start": _Flat.from_offsets(g.pos[g.rec].astype(POS_TYPE), shape, g.row_offsets)
    }
    if "ilen" in haps.var_fields:
        fields["ilen"] = _Flat.from_offsets(g.ilen[g.rec], shape, g.row_offsets)
    for f in stored:
        fields[f] = _Flat.from_offsets(g.fields[f][g.rec], shape, g.row_offsets)
    if opt.on_device:
        # deferred=True (or a device): hand back the per-call inputs as a CPU
        # WindowPayload instead of assembling the windows here.
        return _svar3_windows_payload(haps, opt, g, fields)
    bufs = _assemble_variant_buffers_rust(
        1,  # windows mode
        g.rec,
        g.row_offsets,
        g.alt,
        g.alt_offsets,
        g.ref if opt.ref == "allele" else None,
        g.ref_offsets if opt.ref == "allele" else None,
        False,  # want_ref_bytes (windows mode emits tokens, not raw bytes)
        False,  # want_flank
        1 if opt.ref == "window" else 2,
        1 if opt.alt == "window" else 2,
        L,
        haps.token_lut,
        g.v_contigs,
        g.pos,
        g.ilen,
        np.ascontiguousarray(ref.reference, np.uint8),
        np.ascontiguousarray(ref.offsets, np.int64),
        ref.pad_char,
        opt.flank_source == "haplotype",  # hap_flanks
    )
    win = FlatVariantWindows(fields)
    wshape = (b, g.eff_P, None, None)
    for name, (data, seq_off) in bufs.items():
        setattr(
            win,
            name,
            FlatWindow(data, np.asarray(seq_off, np.int64), g.row_offsets, wshape),
        )
    if haps.dummy_variant is not None:
        win = win.fill_empty_groups(
            haps.dummy_variant, unk=haps.unknown_token, flank_length=L
        )
    return win


def _svar3_windows_payload(
    haps: "Svar3Haps",
    opt: VarWindowOpt,
    recs: "_Svar3Records",
    fields: dict[str, Any],
) -> "WindowPayload":
    """Build the ``kind="windows"`` ``WindowPayload`` at the variant-windows seam.

    The SVAR3 counterpart of ``_flat_variants._windows_payload``: the same
    payload, built from the gathered records instead of SVAR1's static arrays.
    The ALT (and, for ``ref="allele"``, REF) bytes are gathered by record into
    contiguous per-call buffers.

    Args:
        haps: The SVAR3 reconstructor, with a reference and token LUT.
        opt: The active window options.
        recs: The gathered records of the batch.
        fields: Scalar window fields (``start``, ``ilen``, stored fields), before
            any dummy fill.

    Returns:
        The payload, whose ``row_offsets`` are the records' (before dummy fill).
    """
    from .._gpu._payload import WindowPayload

    ref = haps.reference
    assert haps.token_lut is not None and haps.unknown_token is not None
    assert ref is not None
    wfields = dict(fields)
    if haps.dummy_variant is not None:
        wfields = (
            FlatVariantWindows(wfields)
            .fill_empty_groups(
                haps.dummy_variant,
                unk=haps.unknown_token,
                flank_length=opt.flank_length,
            )
            .fields
        )
    # CPU attribute order (_WINDOW_FIELD_NAMES): ref_window, alt_window, ref, alt.
    wanted = {
        "ref_window" if opt.ref == "window" else "ref",
        "alt_window" if opt.alt == "window" else "alt",
    }
    outputs = tuple(n for n in _WINDOW_FIELD_NAMES if n in wanted)
    alt_bytes, alt_offsets = _gather_alleles(recs.rec, recs.alt, recs.alt_offsets)
    ref_bytes = ref_offsets = None
    if opt.ref == "allele":
        assert recs.ref is not None and recs.ref_offsets is not None
        ref_bytes, ref_offsets = _gather_alleles(recs.rec, recs.ref, recs.ref_offsets)
    return WindowPayload.from_arrays(
        kind="windows",
        outputs=outputs,
        flank_length=opt.flank_length,
        lut=haps.token_lut,
        pad_char=ref.pad_char,
        unknown_token=haps.unknown_token,
        contig_lengths=np.diff(np.asarray(ref.offsets, np.int64)),
        v_contigs=recs.v_contigs,
        starts=recs.pos[recs.rec],
        ilens=recs.ilen[recs.rec],
        row_offsets=recs.row_offsets,
        fields=wfields,
        alt_bytes=alt_bytes,
        alt_offsets=alt_offsets,
        ref_bytes=ref_bytes,
        ref_offsets=ref_offsets,
        dummy=haps.dummy_variant,
    )


@dataclass
class _Svar3Records:
    """The gathered, filtered calls of a batch, in batch order.

    Attributes:
        rec: Record index of each output call, in row order (after the exonic
            filter and the unphased-union fold).
        row_offsets: ``(b * eff_P + 1,)`` offsets of each row's calls in ``rec``.
        eff_P: Rows per query: the ploidy, or 1 under ``unphased_union``.
        pos: Start of every gathered record (indexed by ``rec``).
        ilen: Indel length of every gathered record (indexed by ``rec``).
        alt: Flat ALT bytes of every record (a deletion carries its anchor base).
        alt_offsets: ``(n + 1,)`` byte offsets of each record's ALT.
        ref: Flat REF bytes of every record, or ``None`` when not gathered.
        ref_offsets: ``(n + 1,)`` byte offsets of each record's REF, or ``None``.
        fields: Stored INFO/FORMAT values of every record, by field name.
        v_contigs: Real dataset contig index of each output call, ``len(rec)``.
    """

    rec: NDArray[np.int32]
    row_offsets: NDArray[np.int64]
    eff_P: int
    pos: NDArray[np.int32]
    ilen: NDArray[np.int32]
    alt: NDArray[np.uint8]
    alt_offsets: NDArray[np.int64]
    ref: NDArray[np.uint8] | None
    ref_offsets: NDArray[np.int64] | None
    fields: dict[str, NDArray]
    v_contigs: NDArray[np.int32]


def _gather_svar3_records(
    haps: "Svar3Haps",
    idx: NDArray[np.integer],
    regions: NDArray[np.integer],
    *,
    want_ref: bool,
) -> _Svar3Records:
    """Decode and gather the calls of each query into batch order.

    One ``svar3_variants`` call per contig group; the groups' cells are then
    gathered back to batch order (cell ``q * P + p``). Then the exonic filter
    (a mask over the gathered records) and the unphased-union fold, as SVAR1's
    ``get_variants_flat``.

    Args:
        haps: The SVAR3 reconstructor. Must have a reference.
        idx: Flat ``(region, sample)`` dataset indices of the queries.
        regions: ``(b, 3+)`` int32 query regions ``(contig, start, end, ...)``.
        want_ref: Also materialize REF allele bytes from the reference.

    Returns:
        The gathered records.
    """
    from ._svar3_haps import _BUILTIN_VAR_FIELDS

    ref = haps.reference
    assert ref is not None, "SVAR3 variants need a reference"
    stored = [f for f in haps.var_fields if f not in _BUILTIN_VAR_FIELDS]
    P = haps.ploidy
    b = len(idx)
    regions = np.asarray(regions, np.int32)
    r_q, cell_haps = haps._cells(idx)

    rows: list[NDArray[np.intp]] = []
    cell_lens: list[NDArray[np.int64]] = []
    pos: list[NDArray[np.int32]] = []
    ilen: list[NDArray[np.int32]] = []
    alt_lens: list[NDArray[np.int64]] = []
    alt: list[NDArray[np.uint8]] = []
    ref_lens: list[NDArray[np.int64]] = []
    ref_bytes: list[NDArray[np.uint8]] = []
    field_vals: dict[str, list[NDArray]] = {f: [] for f in stored}
    for ci, qsel in haps._contig_groups(regions):
        ref_, ref_offsets = haps._ref_for_contig(ci)
        g_haps = np.ascontiguousarray(cell_haps[qsel], np.uint32)
        windows = haps._windows_for(r_q[qsel], g_haps)
        d = svar3_variants(
            haps.store,
            haps._ds_to_store[ci],
            windows,
            g_haps,
            stored,
            ref_,
            ref_offsets,
            should_parallelize(_window_work(windows, P)),
        )
        g_pos = np.asarray(d["pos"], np.int32)
        g_ilen = np.asarray(d["ilen"], np.int32)
        rows.append((qsel[:, None] * P + np.arange(P)).ravel())
        cell_lens.append(np.diff(np.asarray(d["cell_offsets"], np.int64)))
        pos.append(g_pos)
        ilen.append(g_ilen)
        alt_lens.append(np.diff(np.asarray(d["alt_offsets"], np.int64)))
        alt.append(np.asarray(d["alt"], np.uint8))
        for f in stored:
            raw = np.asarray(d[f"field:{f}"], np.uint8)
            field_vals[f].append(raw.view(haps.var_field_dtype(f).newbyteorder("<")))
        if want_ref:
            lens, data = _ref_alleles(ref_, g_pos, g_ilen, np.uint8(ref.pad_char))
            ref_lens.append(lens)
            ref_bytes.append(data)

    # Gather the groups' cells, concatenated in group order, into batch order.
    src_cell = np.empty(b * P, np.intp)
    if rows:
        src_cell[np.concatenate(rows)] = np.arange(b * P)
    all_cell_lens = _cat(cell_lens, np.int64)
    rec, row_offsets = _take_cells(all_cell_lens, src_cell)
    all_pos = _cat(pos, np.int32)
    all_ilen = _cat(ilen, np.int32)

    # Exonic keeps calls inside their row; otherwise clip to calls overlapping it
    # (#202), the same set SVAR1's get_variants_flat keeps. Without the clip a row
    # carries every call the haplotype walk fetched, including ones past the
    # region end that only the deletion-extended fetch window reaches.
    rec, row_offsets = _region_keep(
        rec,
        row_offsets,
        all_pos,
        all_ilen,
        regions,
        P,
        contained=haps.filter == "exonic",
    )

    # Unphased union: fold the C-order (b, P) rows onto b rows by keeping every
    # P-th offset, exactly as SVAR1 does (get_variants_flat): ploid 0's calls
    # then ploid 1's, no sort and no dedup.
    eff_P = P
    if haps.unphased_union:
        row_offsets = np.ascontiguousarray(row_offsets[::P])
        eff_P = 1

    v_contigs = np.repeat(np.repeat(regions[:, 0], eff_P), np.diff(row_offsets)).astype(
        np.int32
    )
    return _Svar3Records(
        rec=rec,
        row_offsets=row_offsets,
        eff_P=eff_P,
        pos=all_pos,
        ilen=all_ilen,
        alt=_cat(alt, np.uint8),
        alt_offsets=lengths_to_offsets(_cat(alt_lens, np.int64), np.int64),
        ref=_cat(ref_bytes, np.uint8) if want_ref else None,
        ref_offsets=lengths_to_offsets(_cat(ref_lens, np.int64), np.int64)
        if want_ref
        else None,
        fields={f: _cat(field_vals[f], haps.var_field_dtype(f)) for f in stored},
        v_contigs=v_contigs,
    )


def _region_keep(
    rec: NDArray[np.int32],
    row_offsets: NDArray[np.int64],
    pos: NDArray[np.int32],
    ilen: NDArray[np.int32],
    regions: NDArray[np.int32],
    ploidy: int,
    *,
    contained: bool,
) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """Keep the records that overlap (or lie inside) their query's ``[start, end)`` row.

    A call spans ``[start, start + max(-ilen, 0) + 1)``. With ``contained`` (the
    SVAR2 exonic rule, ``var_filter="exonic"``) a call is kept when that span lies
    inside the row: for a spliced dataset each row is one exon. Otherwise a call is
    kept when the span overlaps the row, SVAR1's region clip (#202).

    Args:
        rec: Record index of each output call, in row order.
        row_offsets: ``(b * ploidy + 1,)`` offsets of each row's records.
        pos: Start of every record (indexed by ``rec``).
        ilen: Indel length of every record (indexed by ``rec``).
        regions: ``(b, 3+)`` query rows ``(contig, start, end, ...)``.
        ploidy: Rows per query.
        contained: Require containment instead of overlap.

    Returns:
        The kept records and their row offsets.
    """
    n_rows = len(row_offsets) - 1
    row = np.repeat(np.arange(n_rows, dtype=np.intp), np.diff(row_offsets))
    q = row // ploidy
    start = pos[rec].astype(np.int64)
    end = start + np.maximum(-ilen[rec].astype(np.int64), 0) + 1
    r_start = regions[q, 1].astype(np.int64)
    r_end = regions[q, 2].astype(np.int64)
    if contained:
        keep = (start >= r_start) & (end <= r_end)
    else:
        keep = (start < r_end) & (end > r_start)
    counts = np.bincount(row[keep], minlength=n_rows)
    return np.ascontiguousarray(rec[keep]), lengths_to_offsets(counts, np.int64)


def _flank_payload(
    haps: "Svar3Haps",
    flat: _FlatVariants,
    rec: NDArray[np.int32],
    row_offsets: NDArray[np.int64],
    v_contigs: NDArray[np.int32],
    pos: NDArray[np.int32],
    ilen: NDArray[np.int32],
) -> "WindowPayload":
    """The ``kind="variants"`` ``WindowPayload`` of deferred/device flank tokens.

    The SVAR3 counterpart of ``_flat_variants._flank_payload``: the same
    payload, built from the gathered records instead of SVAR1's static arrays.
    ``flat`` must already be dummy-filled; ``row_offsets`` must not be.
    """
    from .._gpu._payload import WindowPayload

    ref = haps.reference
    assert haps.token_lut is not None and haps.unknown_token is not None
    assert ref is not None
    return WindowPayload.from_arrays(
        kind="variants",
        outputs=("flank_tokens",),
        flank_length=int(haps.flank_length or 0),
        lut=haps.token_lut,
        pad_char=ref.pad_char,
        unknown_token=haps.unknown_token,
        contig_lengths=np.diff(np.asarray(ref.offsets, np.int64)),
        v_contigs=v_contigs,
        starts=pos[rec],
        ilens=ilen[rec],
        row_offsets=row_offsets,
        fields=flat.fields,
        dummy=haps.dummy_variant,
    )


def svar3_variant_payload(
    haps: "Svar3Haps", idx: NDArray[np.integer], regions: NDArray[np.integer]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Per-query record count, REF span and ALT bytes of :func:`svar3_variants_flat`.

    Sized with ``svar3_variant_sizes``, which counts the same records without
    building them. A pure deletion's ALT (its anchor base) counts 1 byte.

    Args:
        haps: The SVAR3 reconstructor.
        idx: Flat ``(region, sample)`` dataset indices of the queries.
        regions: ``(b, 3+)`` query regions; only the contig column is read.

    Returns:
        ``(n_calls, ref_span, alt_bytes)``, each ``(b,)`` int64 summed over ploidy.
        ``ref_span`` sums ``1 + max(-ilen, 0)``, which is also the byte length
        of the ``ref`` field.
    """
    P = haps.ploidy
    b = len(idx)
    regions = np.asarray(regions, np.int32)
    r_q, cell_haps = haps._cells(idx)
    out = tuple(np.zeros(b, np.int64) for _ in range(3))
    for ci, qsel in haps._contig_groups(regions):
        g_haps = np.ascontiguousarray(cell_haps[qsel], np.uint32)
        windows = haps._windows_for(r_q[qsel], g_haps)
        sizes = svar3_variant_sizes(
            haps.store,
            haps._ds_to_store[ci],
            windows,
            g_haps,
            should_parallelize(_window_work(windows, P)),
        )
        for o, s in zip(out, sizes):
            o[qsel] = np.asarray(s, np.int64).sum(-1)
    return out


def _window_work(windows: NDArray[np.int32], ploidy: int) -> int:
    """Reference bases the store walks for ``windows`` over every ploid."""
    return int((windows[:, 2] - windows[:, 0]).clip(min=0).sum()) * ploidy


def _ref_alleles(
    ref_: NDArray[np.uint8],
    pos: NDArray[np.int32],
    ilen: NDArray[np.int32],
    pad: np.uint8,
) -> tuple[NDArray[np.int64], NDArray[np.uint8]]:
    """REF allele lengths and bytes ``ref_[pos : pos + 1 + max(-ilen, 0)]``.

    Bases past the contig end are ``pad``.
    """
    lens = (1 + np.maximum(-ilen.astype(np.int64), 0)).astype(np.int64)
    off = lengths_to_offsets(lens, np.int64)
    at = np.repeat(pos.astype(np.int64), lens) + (
        np.arange(int(off[-1]), dtype=np.int64) - np.repeat(off[:-1], lens)
    )
    inside = at < len(ref_)
    data = np.full(len(at), pad, np.uint8)
    data[inside] = ref_[at[inside]]
    return lens, data


def anchor_empty_deletions(
    alt: NDArray[np.uint8],
    alt_off: NDArray[np.int64],
    pos: NDArray[np.int32],
    ilen: NDArray[np.int32],
    ref_: NDArray[np.uint8],
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Give every empty-ALT pure deletion its anchor base ``ref_[pos]``.

    SVAR2/SVAR3 do not store a deletion's anchor base (it is recoverable from
    the reference), so a decoded pure deletion has an empty ALT. Every deletion
    needs its anchor to be left-aligned and normalized, so the ALT is replaced
    by the single base at ``pos``.

    Args:
        alt: Flat ALT bytes of ``n`` variants.
        alt_off: ``(n + 1,)`` per-variant byte offsets into ``alt``.
        pos: ``(n,)`` 0-based variant starts, indexing ``ref_``.
        ilen: ``(n,)`` indel lengths.
        ref_: Reference bytes of the contig the variants are on.

    Returns:
        ``(alt, alt_off)`` with the anchor bytes inserted; the inputs are returned
        unchanged when no ALT is an empty deletion.

    Raises:
        ValueError: An empty deletion's ``pos`` is outside ``ref_``.
    """
    lens = np.diff(alt_off)
    mask = (lens == 0) & (ilen < 0)
    if not mask.any():
        return alt, alt_off
    new_off = lengths_to_offsets(lens + mask, np.int64)
    new_alt = np.empty(int(new_off[-1]), np.uint8)
    anchor_at = new_off[:-1][mask]
    at = pos[mask].astype(np.int64)
    if (at < 0).any() or (at >= len(ref_)).any():
        raise ValueError(
            "A deletion's anchor position is outside the reference contig; is the"
            " reference the one the variants were called against?"
        )
    new_alt[anchor_at] = ref_[at]
    keep = np.ones(len(new_alt), np.bool_)
    keep[anchor_at] = False
    new_alt[keep] = alt
    return new_alt, new_off


def _take_cells(
    cell_lens: NDArray[np.int64], order: NDArray[np.intp]
) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """Record indices and row offsets that gather cells ``order`` of a CSR layout."""
    starts = lengths_to_offsets(cell_lens, np.int64)[:-1][order]
    counts = cell_lens[order]
    row_offsets = lengths_to_offsets(counts, np.int64)
    rec = np.arange(int(row_offsets[-1]), dtype=np.int64) + np.repeat(
        starts - row_offsets[:-1], counts
    )
    if len(rec) and int(rec.max()) > np.iinfo(np.int32).max:
        raise ValueError(
            f"SVAR3 variants: record index {int(rec.max())} exceeds the int32 limit"
            f" ({np.iinfo(np.int32).max}); query fewer regions/samples per batch."
        )
    return rec.astype(np.int32), row_offsets


def _cat(parts: list[NDArray], dtype: "type | np.dtype") -> NDArray:
    if not parts:
        return np.empty(0, dtype)
    return np.concatenate(parts).astype(dtype, copy=False)
