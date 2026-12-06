"""Triton kernels over a 2-bit packed reference.

Imports triton at module scope, so only import this module lazily (from code
that already needs a GPU reference). See :mod:`genvarloader._gpu._pack` for the
packing layout.
"""

from __future__ import annotations

import triton
import triton.language as tl

__all__ = ["_decode", "ref_bytes_kernel"]


@triton.jit
def _decode(
    g,
    packed_ptr,
    runs_start_ptr,
    runs_end_ptr,
    runs_byte_ptr,
    n_runs,
    n_iter,
):
    """Decode global reference positions to bytes.

    ``g`` is an int64 tensor of global positions into the concatenated reference;
    every lane must be in ``[0, total_length)`` (callers clamp out-of-contig lanes
    and replace them with the pad byte afterwards). ``n_iter`` must be
    ``ceil(log2(n_runs + 1))`` (i.e. ``n_runs.bit_length()``) so the binary search
    over the run table converges.
    """
    word = tl.load(packed_ptr + (g >> 2)).to(tl.int32)
    code = (word >> ((g & 3) * 2).to(tl.int32)) & 3
    base = tl.where(
        code == 0, 65, tl.where(code == 1, 67, tl.where(code == 2, 71, 84))
    ).to(tl.uint8)

    # Upper bound: number of run starts <= g.
    lo = tl.zeros_like(g)
    hi = tl.zeros_like(g) + n_runs
    for _ in range(n_iter):
        active = lo < hi
        mid = (lo + hi) // 2
        s = tl.load(runs_start_ptr + mid, mask=active, other=0)
        go_right = active & (s <= g)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(active & ~go_right, mid, hi)
    k = lo - 1
    has = k >= 0
    k = tl.where(has, k, 0)
    r_end = tl.load(runs_end_ptr + k, mask=has, other=0)
    in_run = has & (g < r_end)
    r_byte = tl.load(runs_byte_ptr + k, mask=in_run, other=0)
    return tl.where(in_run, r_byte, base)


@triton.jit
def ref_bytes_kernel(
    out_ptr,
    ctg_offset,
    ctg_len,
    start,
    length,
    pad_char,
    packed_ptr,
    runs_start_ptr,
    runs_end_ptr,
    runs_byte_ptr,
    n_runs,
    n_iter,
    BLOCK: tl.constexpr,
):
    """Write ``ref[start, start + length)`` of one contig to ``out_ptr``.

    Positions outside ``[0, ctg_len)`` are written as ``pad_char``.
    """
    pid = tl.program_id(0)
    i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    lane = i < length
    pos = i + start
    in_ctg = lane & (pos >= 0) & (pos < ctg_len)
    g = tl.where(in_ctg, pos + ctg_offset, 0)
    byte = _decode(
        g, packed_ptr, runs_start_ptr, runs_end_ptr, runs_byte_ptr, n_runs, n_iter
    )
    byte = tl.where(in_ctg, byte, pad_char).to(tl.uint8)
    tl.store(out_ptr + i, byte, mask=lane)
