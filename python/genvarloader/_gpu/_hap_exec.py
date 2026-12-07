"""CPU executor for haplotype segment plans (numpy only; never imports torch).

A plan from ``plan_svar3_haplotype_segments`` describes each haplotype row as
copy segments: REF bytes from the concatenated reference, ALT bytes from the
plan's ``alt_pool``, or PAD. :func:`execute_segments_cpu` runs a plan with plain
numpy gathers. It is the reference (oracle) the GPU gather kernel is tested
against, so it stays simple rather than fast.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SEG_REF = 0
"""``seg_kind`` of a reference copy (``seg_src`` indexes the packed reference)."""
SEG_ALT = 1
"""``seg_kind`` of an ``alt_pool`` copy (``seg_src`` indexes ``alt_pool``)."""
SEG_PAD = 2
"""``seg_kind`` of a run of the pad character (``seg_src`` is 0)."""


def execute_segments_cpu(
    plan: dict[str, NDArray],
    ref_packed_bytes: NDArray[np.uint8],
    ref_global_offsets: NDArray[np.int64],
    pad_char: int,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Execute a haplotype segment plan on the CPU.

    Args:
        plan: The dict ``plan_svar3_haplotype_segments`` returns (``seg_out``,
            ``seg_len``, ``seg_kind``, ``seg_src``, ``row_seg_offsets``,
            ``row_len``, ``alt_pool``).
        ref_packed_bytes: The concatenated plain (one byte per base, not 2-bit)
            reference that REF ``seg_src`` indexes, e.g. ``Reference.reference``.
        ref_global_offsets: Contig offsets into ``ref_packed_bytes``
            (``Reference.offsets``, ``n_contigs + 1``). Used to check that every
            REF segment lies inside the reference.
        pad_char: The byte PAD segments write.

    Returns:
        The flat haplotype bytes and the ``(n_rows + 1,)`` row offsets into them.

    Raises:
        ValueError: If the segments do not tile every row exactly (see
            :func:`check_tiling`), a REF segment falls outside the reference, or
            an ALT segment outside ``alt_pool``.
    """
    seg_out = np.asarray(plan["seg_out"], np.int64)
    seg_len = np.asarray(plan["seg_len"], np.int64)
    seg_kind = np.asarray(plan["seg_kind"], np.uint8)
    seg_src = np.asarray(plan["seg_src"], np.int64)
    rso = np.asarray(plan["row_seg_offsets"], np.int64)
    row_len = np.asarray(plan["row_len"], np.int64)
    alt_pool = np.asarray(plan["alt_pool"], np.uint8)
    ref = np.asarray(ref_packed_bytes, np.uint8)
    check_tiling(seg_out, seg_len, rso, row_len)

    row_offsets = np.zeros(len(row_len) + 1, np.int64)
    np.cumsum(row_len, out=row_offsets[1:])
    out = np.empty(int(row_offsets[-1]), np.uint8)

    # Absolute output start of each segment: its row's offset plus seg_out.
    seg_row = np.repeat(np.arange(len(row_len)), np.diff(rso))
    seg_dst = row_offsets[seg_row] + seg_out

    ref_end = int(np.asarray(ref_global_offsets, np.int64)[-1])
    for kind, src in ((SEG_REF, ref), (SEG_ALT, alt_pool), (SEG_PAD, None)):
        m = seg_kind == kind
        lens, dst = seg_len[m], seg_dst[m]
        # Element j of a segment goes to dst + j, from seg_src + j.
        within = np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens)
        dst_idx = np.repeat(dst, lens) + within
        if src is None:
            out[dst_idx] = pad_char
            continue
        s, e = seg_src[m], seg_src[m] + lens
        limit = ref_end if kind == SEG_REF else len(alt_pool)
        if len(s) and (s.min() < 0 or e.max() > limit):
            what = "reference" if kind == SEG_REF else "alt_pool"
            raise ValueError(f"a segment reads outside the {what}")
        out[dst_idx] = src[np.repeat(s, lens) + within]
    return out, row_offsets


def check_tiling(
    seg_out: NDArray[np.int64],
    seg_len: NDArray[np.integer],
    row_seg_offsets: NDArray[np.int64],
    row_len: NDArray[np.int64],
) -> None:
    """Check that each row's segments tile ``[0, row_len)`` exactly.

    Row ``r`` owns segments ``row_seg_offsets[r]:row_seg_offsets[r + 1]``. They must
    be in order and contiguous (each starts where the previous one ends, the first
    at 0), have non-negative lengths, and sum to ``row_len[r]``.

    Args:
        seg_out: Start of each segment within its row.
        seg_len: Length of each segment.
        row_seg_offsets: Segment CSR offsets, ``n_rows + 1`` entries.
        row_len: Length of each row.

    Raises:
        ValueError: If the segments do not tile every row exactly.
    """
    seg_out = np.asarray(seg_out, np.int64)
    seg_len = np.asarray(seg_len, np.int64)
    rso = np.asarray(row_seg_offsets, np.int64)
    row_len = np.asarray(row_len, np.int64)
    n_seg = len(seg_out)
    ok = (
        len(seg_len) == n_seg
        and len(rso) == len(row_len) + 1
        and int(rso[0]) == 0
        and int(rso[-1]) == n_seg
        and bool((np.diff(rso) >= 0).all())
        and bool((seg_len >= 0).all())
    )
    if ok:
        # Bytes before each segment (and before each row's first segment).
        before = np.zeros(n_seg + 1, np.int64)
        np.cumsum(seg_len, out=before[1:])
        seg_row = np.repeat(np.arange(len(row_len)), np.diff(rso))
        ok = bool(
            np.array_equal(seg_out, before[:-1] - before[rso[seg_row]])
            and np.array_equal(before[rso[1:]] - before[rso[:-1]], row_len)
        )
    if not ok:
        raise ValueError(
            "the plan's segments do not tile each row exactly (they must be in"
            " order, contiguous from 0, and sum to row_len)"
        )
