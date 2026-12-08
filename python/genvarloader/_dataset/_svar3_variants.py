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

from typing import TYPE_CHECKING, Any

import numpy as np
from genoray._types import POS_TYPE
from numpy.typing import NDArray

from .._flat import _Flat
from .._threads import should_parallelize
from .._utils import lengths_to_offsets
from ..genvarloader import svar3_variant_sizes, svar3_variants
from ._flat_variants import _assemble_variant_buffers_rust, _FlatAlleles, _FlatVariants

if TYPE_CHECKING:
    from ._svar3_haps import Svar3Haps


def svar3_variants_flat(
    haps: "Svar3Haps", idx: NDArray[np.integer], regions: NDArray[np.integer]
) -> _FlatVariants:
    """The ``(b, P, ~v)`` variant records of each query, as :class:`_FlatVariants`.

    One ``svar3_variants`` call per contig group; the groups' cells are then
    gathered back to batch order (cell ``q * P + p``) by the shared allele
    assembly kernel.

    Args:
        haps: The SVAR3 reconstructor. Must have a reference.
        idx: Flat ``(region, sample)`` dataset indices of the queries.
        regions: ``(b, 3+)`` query regions ``(contig, start, end, ...)``; only the
            contig column is read (the read window comes from the region index).

    Returns:
        The records, with fields ``alt``, ``start``, then ``ref``, ``ilen`` and
        the stored INFO/FORMAT fields that are in ``haps.var_fields``.

    Raises:
        ValueError: An option this output does not support on SVAR3 yet is set.
    """
    from ._svar3_haps import _BUILTIN_VAR_FIELDS, _unsupported

    haps._guard_unsupported()
    if haps.unphased_union:
        _unsupported("with_settings(unphased_union=True) with variants output")
    if haps.dummy_variant is not None:
        _unsupported("dummy_variant")
    if haps.flank_length:
        _unsupported("VariantsOpt flank tokens")
    ref = haps.reference
    assert ref is not None, "SVAR3 variants need a reference"

    P = haps.ploidy
    b = len(idx)
    regions = np.asarray(regions, np.int32)
    r_q, cell_haps = haps._cells(idx)
    want_ref = "ref" in haps.var_fields
    stored = [f for f in haps.var_fields if f not in _BUILTIN_VAR_FIELDS]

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

    bufs = _assemble_variant_buffers_rust(
        0,  # variants mode
        rec,
        row_offsets,
        _cat(alt, np.uint8),
        lengths_to_offsets(_cat(alt_lens, np.int64), np.int64),
        _cat(ref_bytes, np.uint8) if want_ref else None,
        lengths_to_offsets(_cat(ref_lens, np.int64), np.int64) if want_ref else None,
        want_ref,  # want_ref_bytes
        False,  # want_flank
        0,  # ref_mode (unused in variants mode)
        0,  # alt_mode (unused)
        0,  # flank_len
        None,  # lut
        np.zeros(len(rec), np.int32),  # v_contigs (flank tokens only)
        all_pos,
        all_ilen,
        np.zeros(0, np.uint8),  # reference (flank tokens only)
        np.zeros(1, np.int64),
        0,
    )

    shape: tuple[int | None, ...] = (b, P, None)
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
        vals = _cat(field_vals[f], haps.var_field_dtype(f))[rec]
        fields[f] = _Flat.from_offsets(vals, shape, row_offsets)
    return _FlatVariants(fields)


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
    return rec.astype(np.int32), row_offsets


def _cat(parts: list[NDArray], dtype: "type | np.dtype") -> NDArray:
    if not parts:
        return np.empty(0, dtype)
    return np.concatenate(parts).astype(dtype, copy=False)
