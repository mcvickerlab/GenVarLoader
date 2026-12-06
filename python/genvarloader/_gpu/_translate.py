"""DNA -> protein translation on device (standard genetic code).

torch and triton are imported inside functions so importing this module stays
free of both; see :func:`genvarloader._gpu._deps._require_gpu_extra`.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

from ._deps import _require_gpu_extra

if TYPE_CHECKING:
    import torch

__all__ = ["_codon_lut", "translate_on_device"]

_BLOCK = 1024
_BASES = "ACGT"


def _codon_lut(device: str | torch.device) -> torch.Tensor:
    """The standard codon table as a ``uint8[64]`` lookup on ``device``.

    Index ``16 * b0 + 4 * b1 + b2`` with ``A=0, C=1, G=2, T=3``; values are ASCII
    amino acids (``*`` for stops), from ``seqpro.alphabets.canonical_codons_to_aas``.

    Args:
        device: Device to place the table on.

    Returns:
        The lookup table.
    """
    import torch

    return _host_lut().to(torch.device(device))


@lru_cache(maxsize=1)
def _host_lut() -> torch.Tensor:
    import torch
    from seqpro.alphabets import canonical_codons_to_aas

    lut = torch.zeros(64, dtype=torch.uint8)
    for codon, aa in canonical_codons_to_aas.items():
        b0, b1, b2 = (_BASES.index(c) for c in codon.upper())
        lut[16 * b0 + 4 * b1 + b2] = ord(aa)
    if (lut == 0).any():
        raise RuntimeError("canonical_codons_to_aas does not cover all 64 codons.")
    return lut


def translate_on_device(
    seqs: torch.Tensor, offsets: torch.Tensor, *, truncate_stop: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Translate ragged DNA rows to protein on the rows' device.

    Each row ``seqs[offsets[i]:offsets[i + 1]]`` is read in frame from its first
    base and translated with the standard genetic code. Byte-identical to
    ``seqpro.AA.translate(..., unknown="X")`` on the same rows trimmed to a
    multiple of 3:

    - Partial codons are floored: a row of length ``n`` yields ``n // 3`` amino
      acids, so rows shorter than 3 bases give empty proteins.
    - Translation is case-insensitive; any codon containing a byte outside
      ``ACGTacgt`` (e.g. ``N``, IUPAC codes, ``-``) becomes ``X``.
    - Stop codons (``TAA``, ``TAG``, ``TGA``) become ``*``.

    Needs the ``gpu`` extra (torch and triton) and a CUDA device (a CPU device
    works only under the Triton interpreter, ``TRITON_INTERPRET=1``). Every
    computation stays on the input device, with one host sync per call: reading
    the output length, or with ``truncate_stop=True`` the boolean compaction of
    the truncated rows.

    Args:
        seqs: 1-D ``uint8`` tensor of ASCII nucleotides on a CUDA device.
        offsets: 1-D ``int64`` tensor of ``n_rows + 1`` row boundaries into
            ``seqs``, on the same device. Must be non-decreasing and within
            ``[0, len(seqs)]``; this is not checked (doing so would need a host
            sync), and violating it reads out of bounds.
        truncate_stop: If True, cut each row right after its first stop codon
            (the ``*`` is kept), matching ``seqpro``'s ``truncate_stop``.

    Returns:
        ``(aa, aa_offsets)``: a 1-D ``uint8`` tensor of ASCII amino acids and its
        1-D ``int64`` row boundaries (length ``n_rows + 1``, starting at 0), both
        on the input device.

    Raises:
        ImportError: If the ``gpu`` extra (torch and triton) is not installed.
        TypeError: If ``seqs`` is not ``uint8`` or ``offsets`` is not ``int64``.
        ValueError: If the inputs are not 1-D, ``offsets`` is empty, or the two
            tensors are on different devices.
        ValueError: If the device is not CUDA and the Triton interpreter
            (``TRITON_INTERPRET=1``) is not enabled.
    """
    _require_gpu_extra()
    import torch
    import triton

    from ._kernels import translate_kernel

    if seqs.dtype != torch.uint8:
        raise TypeError(f"seqs must be uint8, got {seqs.dtype}.")
    if offsets.dtype != torch.int64:
        raise TypeError(f"offsets must be int64, got {offsets.dtype}.")
    if seqs.ndim != 1 or offsets.ndim != 1:
        raise ValueError("seqs and offsets must both be 1-D.")
    if offsets.numel() == 0:
        raise ValueError("offsets must have length n_rows + 1 >= 1.")
    if seqs.device != offsets.device:
        raise ValueError(
            f"seqs and offsets must be on the same device, got {seqs.device} and"
            f" {offsets.device}."
        )
    if seqs.device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError(
            f"translate_on_device on a {seqs.device.type} device requires the Triton"
            " interpreter (TRITON_INTERPRET=1); move the tensors to a CUDA device."
        )

    device = seqs.device
    seqs = seqs.contiguous()
    offsets = offsets.contiguous()
    n_rows = offsets.numel() - 1

    n_codons = torch.diff(offsets) // 3
    aa_offsets = torch.zeros(n_rows + 1, dtype=torch.int64, device=device)
    torch.cumsum(n_codons, 0, out=aa_offsets[1:])

    # Translate into an upper-bound buffer sized without a host sync: all rows
    # lie inside ``seqs``, so there are at most ``len(seqs) // 3`` codons.
    ub = seqs.numel() // 3
    if n_rows == 0 or ub == 0:
        return torch.empty(0, dtype=torch.uint8, device=device), aa_offsets

    j = torch.arange(ub, dtype=torch.int64, device=device)
    # Row owning output codon j: first row whose end is past j (skips empty rows).
    rows = torch.searchsorted(aa_offsets[1:], j, right=True).clamp_(max=n_rows - 1)
    full = torch.empty(ub, dtype=torch.uint8, device=device)
    grid = (triton.cdiv(ub, _BLOCK),)
    translate_kernel[grid](
        full,
        seqs,
        offsets,
        aa_offsets,
        rows,
        _codon_lut(device),
        n_rows,
        ub,
        ord("X"),
        BLOCK=_BLOCK,
    )

    if not truncate_stop:
        return full[: int(aa_offsets[-1].item())], aa_offsets

    valid = j < aa_offsets[-1]
    local = j - aa_offsets[rows]
    big = torch.iinfo(torch.int64).max
    star_at = torch.where(valid & (full == ord("*")), local, big)
    # Last kept codon per row: its first stop, else its last codon.
    last = n_codons - 1
    last.scatter_reduce_(0, rows, star_at, reduce="amin")
    new_len = last + 1
    keep = valid & (local < new_len[rows])
    new_offsets = torch.zeros_like(aa_offsets)
    torch.cumsum(new_len, 0, out=new_offsets[1:])
    return full[keep], new_offsets
