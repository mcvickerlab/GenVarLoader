"""Triton kernels over a 2-bit packed reference.

Imports triton at module scope, so only import this module lazily (from code
that already needs a GPU reference). See :mod:`genvarloader._gpu._pack` for the
packing layout.
"""

from __future__ import annotations

import triton
import triton.language as tl

__all__ = ["_decode", "ref_bytes_kernel", "window_tokens_kernel"]

# ``window_tokens_kernel`` output kinds (one per output, in its meta row).
KIND_REF_WINDOW = 0
KIND_ALT_WINDOW = 1
KIND_FLANK = 2
KIND_REF_ALLELE = 3
KIND_ALT_ALLELE = 4

# ``window_tokens_kernel`` meta table: a header of element indices into the
# staging buffer, then one ``(kind, out_base, off_idx)`` row per output.
HDR_CONTIGS = 0  # int32 v_contigs
HDR_STARTS = 1  # int32 starts
HDR_ILENS = 2  # int32 ilens
HDR_DUMMY = 3  # uint8 is_dummy
HDR_ALT = 4  # uint8 ALT bytes
HDR_ALT_OFF = 5  # int64 ALT offsets
HDR_REF = 6  # uint8 stored REF bytes
HDR_REF_OFF = 7  # int64 stored REF offsets
HDR_LEN = 8
META_COLS = 3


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


@triton.jit
def window_tokens_kernel(
    out_ptr,
    b8_ptr,
    b32_ptr,
    b64_ptr,
    lut_ptr,
    ctg_offsets_ptr,
    pad_char,
    unk,
    L,
    packed_ptr,
    runs_start_ptr,
    runs_end_ptr,
    runs_byte_ptr,
    n_runs,
    n_iter,
    BLOCK: tl.constexpr,
):
    """Write every requested output's tokens for one variant, in one launch.

    Every per-variant input lives in one staging buffer, passed three times as
    ``b8``/``b32``/``b64`` (uint8/int32/int64 views of the same bytes). The int64
    meta table at the start of the buffer holds a header of element indices
    (``HDR_*``) locating each input, then one ``(kind, out_base, off_idx)`` row per
    output.

    Grid ``(n_variants, n_outputs)``: program ``(i, k)`` writes variant ``i`` of
    output ``k`` to ``out[out_base + off[i], out_base + off[i + 1])``, where ``off``
    is ``b64[off_idx:]``, that output's ``n + 1`` token offsets. Lanes loop over
    the span in ``BLOCK`` chunks, ``j`` being a lane's offset in the span. With
    ``ref(p)`` the reference byte at contig position ``p`` (``pad_char`` outside
    ``[0, contig_len)``) and ``end = start - min(ilen, 0) + 1``:

    - ``KIND_REF_WINDOW``: ``lut[ref(start - L + j)]``.
    - ``KIND_ALT_WINDOW``: ``ref[start-L, start) . ALT . ref[end, end+L)`` through
      the LUT, where an empty ALT with ``ilen < 0`` is replaced by ``ref(start)``.
    - ``KIND_FLANK``: ``ref[start-L, start) | ref[end, end+L)`` through the LUT.
    - ``KIND_REF_ALLELE`` / ``KIND_ALT_ALLELE``: ``lut[allele[allele_off[i] + j]]``
      over the stored REF or the ALT allele bytes.

    Dummy variants (``is_dummy[i] != 0``) get ``unk`` for the whole span and never
    read the reference or allele buffers. Allele buffers an output does not use
    are never read, so their header indices may be anything in the buffer.
    """
    i = tl.program_id(0).to(tl.int64)
    m = b64_ptr + 8 + tl.program_id(1).to(tl.int64) * 3  # HDR_LEN, META_COLS
    kind = tl.load(m)
    out_base = tl.load(m + 1)
    off_ptr = b64_ptr + tl.load(m + 2)
    o0 = tl.load(off_ptr + i)
    span = tl.load(off_ptr + i + 1) - o0
    o0 = o0 + out_base
    dummy = tl.load(b8_ptr + tl.load(b64_ptr + 3) + i) != 0
    tok_ty = out_ptr.dtype.element_ty

    start = tl.load(b32_ptr + tl.load(b64_ptr + 1) + i).to(tl.int64)
    ilen = tl.load(b32_ptr + tl.load(b64_ptr + 2) + i).to(tl.int64)
    end = start - tl.minimum(ilen, 0) + 1
    c = tl.load(b32_ptr + tl.load(b64_ptr + 0) + i).to(tl.int64)
    ctg_off = tl.load(ctg_offsets_ptr + c)
    ctg_len = tl.load(ctg_offsets_ptr + c + 1) - ctg_off
    alt_ptr = b8_ptr + tl.load(b64_ptr + 4)
    ref_ptr = b8_ptr + tl.load(b64_ptr + 6)
    is_alt = (kind == 1) | (kind == 4)
    a0 = o0 * 0
    a_len = o0 * 0
    if is_alt:
        alt_off_ptr = b64_ptr + tl.load(b64_ptr + 5)
        a0 = tl.load(alt_off_ptr + i)
        a_len = tl.load(alt_off_ptr + i + 1) - a0
    elif kind == 3:
        ref_off_ptr = b64_ptr + tl.load(b64_ptr + 7)
        a0 = tl.load(ref_off_ptr + i)
        a_len = tl.load(ref_off_ptr + i + 1) - a0
    anchored = (a_len == 0) & (ilen < 0)
    a_seg = tl.where(anchored, 1, a_len)
    # Allele lanes start at j = L inside an ALT window, at j = 0 for a bare allele.
    a0 = a0 - tl.where(kind == 1, L, 0)

    lanes = tl.arange(0, BLOCK).to(tl.int64)
    for b in range(0, span, BLOCK):
        j = b + lanes
        lane = j < span
        live = lane & ~dummy
        left = start - L + j
        pos = tl.where(
            kind == 1,
            tl.where(j < L, left, tl.where(j < L + a_seg, start, end + j - L - a_seg)),
            tl.where((kind == 2) & (j >= L), end + j - L, left),
        )
        use_allele = ((kind == 1) & (j >= L) & (j < L + a_seg) & ~anchored) | (
            (kind >= 3) & (j >= 0)
        )
        in_ctg = live & ~use_allele & (pos >= 0) & (pos < ctg_len)
        g = tl.where(in_ctg, pos + ctg_off, 0)
        ref_b = _decode(
            g,
            packed_ptr,
            runs_start_ptr,
            runs_end_ptr,
            runs_byte_ptr,
            n_runs,
            n_iter,
        )
        ref_b = tl.where(in_ctg, ref_b, pad_char).to(tl.uint8)
        a_mask = live & use_allele
        alt_b = tl.load(alt_ptr + a0 + j, mask=a_mask & is_alt, other=0)
        stored_ref_b = tl.load(ref_ptr + a0 + j, mask=a_mask & ~is_alt, other=0)
        byte = tl.where(use_allele, tl.where(is_alt, alt_b, stored_ref_b), ref_b)
        tok = tl.load(lut_ptr + byte.to(tl.int32), mask=live, other=0)
        tok = tl.where(dummy, unk, tok).to(tok_ty)
        tl.store(out_ptr + o0 + j, tok, mask=lane)
