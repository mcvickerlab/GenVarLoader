"""CPU-side ``HapPayload``: a haplotype segment plan for a deferred device build.

numpy only: this module must never import torch or triton, so a payload can be
built (and pickled) inside DataLoader workers or torch-less environments. The
device step lives in ``_gpu._hap_build`` and is imported lazily by
:meth:`HapPayload.to_device`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._hap_exec import SEG_ALT, SEG_PAD, SEG_REF, check_tiling

if TYPE_CHECKING:
    import torch

    from ._reference import GpuReference

__all__ = ["DeviceHaps", "HapPayload"]


@dataclass(frozen=True)
class HapPayload:
    """A picklable, CPU-only batch of haplotypes planned as copy segments.

    Each output row (one haplotype, or one spliced element) is a run of
    segments: REF bytes from the reference, ALT bytes from :attr:`alt_pool`, or
    the pad byte. :func:`build_haplotypes` gathers them on a device. Rows flagged
    in :attr:`rc` are reverse-complemented there; no bytes move on the host.

    Build with :meth:`HapPayload.from_plan`, not the constructor.

    Attributes:
        seg_out: Start of each segment within its row.
        seg_len: Length of each segment.
        seg_kind: Kind of each segment: 0 REF, 1 ALT, 2 PAD.
        seg_src: Source offset of each segment: for REF a global position in the
            concatenated reference (``Reference.offsets`` coordinates), for ALT an
            offset into :attr:`alt_pool`, 0 for PAD.
        row_seg_offsets: Segment CSR offsets per row, ``n_rows + 1`` entries.
        alt_pool: The ALT allele bytes ALT segments copy from.
        row_offsets: Output byte offsets of each row, ``n_rows + 1`` entries.
        rc: Whether each row is reverse-complemented.
        shape: Outer shape of the output, e.g. ``(batch, ploidy)``. Its product is
            the number of rows, or of groups when :attr:`group_offsets` is set.
        group_offsets: For spliced output, byte offsets of each group (transcript)
            of consecutive rows, as ``SplicePlan.group_offsets``; else ``None``.
        fixed_length: Length of every output sequence when fixed, else ``None``.
        pad_char: Byte PAD segments write.
        token_lut: Optional 256-entry byte-to-token table (uint8 or int32),
            applied last.
        contig_lengths: Length of every reference contig, to check the
            ``GpuReference`` matches.
        translate: Whether the device build translates each output sequence
            (each whole spliced transcript haplotype when spliced) to protein, as
            ``ds.with_seqs(HapOpt(..., translate=True))`` sets. A translated payload
            is ragged and has no token LUT.
    """

    seg_out: NDArray[np.int64]
    seg_len: NDArray[np.int32]
    seg_kind: NDArray[np.uint8]
    seg_src: NDArray[np.int64]
    row_seg_offsets: NDArray[np.int64]
    alt_pool: NDArray[np.uint8]
    row_offsets: NDArray[np.int64]
    rc: NDArray[np.bool_]
    shape: tuple[int, ...]
    group_offsets: NDArray[np.int64] | None
    fixed_length: int | None
    pad_char: int
    token_lut: NDArray | None
    contig_lengths: NDArray[np.int64]
    translate: bool = False

    @classmethod
    def from_plan(
        cls,
        plan: dict[str, NDArray],
        *,
        rc: NDArray[np.bool_],
        shape: tuple[int, ...],
        contig_lengths: NDArray[np.integer],
        pad_char: int,
        group_offsets: NDArray[np.integer] | None = None,
        fixed_length: int | None = None,
        token_lut: NDArray | None = None,
        translate: bool = False,
    ) -> HapPayload:
        """Build a payload from a ``plan_svar3_haplotype_segments`` plan.

        Args:
            plan: The plan dict (``seg_out``, ``seg_len``, ``seg_kind``,
                ``seg_src``, ``row_seg_offsets``, ``row_len``, ``alt_pool``).
            rc: Whether each row is reverse-complemented.
            shape: Outer output shape; its product must equal the number of rows,
                or of groups when ``group_offsets`` is given.
            contig_lengths: Length of every reference contig.
            pad_char: Byte PAD segments write.
            group_offsets: Spliced regroup byte offsets (``SplicePlan`` sense);
                every entry must be a row boundary.
            fixed_length: If set, every output sequence (row, or group) must be
                exactly this long and the device output is ``(*shape, L)``.
            token_lut: Optional 256-entry uint8 or int32 byte-to-token table.
            translate: Translate each output sequence to protein on the device
                (see :attr:`translate`).

        Returns:
            The payload.

        Raises:
            ValueError: If the plan's segments do not tile every row, a segment
                reads outside the reference or ``alt_pool``, or ``rc``, ``shape``,
                ``group_offsets``, ``fixed_length`` or ``token_lut`` is
                inconsistent with the plan; or ``translate`` is set with a
                ``fixed_length`` or ``token_lut``.
        """
        seg_out = np.ascontiguousarray(plan["seg_out"], np.int64)
        seg_len = np.ascontiguousarray(plan["seg_len"], np.int32)
        seg_kind = np.ascontiguousarray(plan["seg_kind"], np.uint8)
        seg_src = np.ascontiguousarray(plan["seg_src"], np.int64)
        rso = np.ascontiguousarray(plan["row_seg_offsets"], np.int64)
        row_len = np.asarray(plan["row_len"], np.int64)
        alt_pool = np.ascontiguousarray(plan["alt_pool"], np.uint8)
        contig_lengths = np.ascontiguousarray(contig_lengths, np.int64)
        n_rows = len(row_len)

        check_tiling(seg_out, seg_len, rso, row_len)
        if len(seg_kind) != len(seg_out) or len(seg_src) != len(seg_out):
            raise ValueError("seg_kind and seg_src need one entry per segment.")
        if not np.isin(seg_kind, (SEG_REF, SEG_ALT, SEG_PAD)).all():
            raise ValueError("seg_kind must be 0 (REF), 1 (ALT) or 2 (PAD).")
        ref_total = int(contig_lengths.sum())
        for kind, limit, what in (
            (SEG_REF, ref_total, "reference"),
            (SEG_ALT, len(alt_pool), "alt_pool"),
        ):
            m = (seg_kind == kind) & (seg_len > 0)
            s = seg_src[m]
            if len(s) and (s.min() < 0 or (s + seg_len[m]).max() > limit):
                raise ValueError(f"a segment reads outside the {what}")

        row_offsets = np.zeros(n_rows + 1, np.int64)
        np.cumsum(row_len, out=row_offsets[1:])
        rc = np.ascontiguousarray(rc, np.bool_).reshape(-1)
        if len(rc) != n_rows:
            raise ValueError(f"rc has {len(rc)} entries for {n_rows} rows.")

        shape = tuple(int(d) for d in shape)
        if group_offsets is not None:
            group_offsets = np.ascontiguousarray(group_offsets, np.int64)
            pos = np.searchsorted(row_offsets, group_offsets)
            if (
                len(group_offsets) == 0
                or group_offsets[0] != 0
                or group_offsets[-1] != row_offsets[-1]
                or (np.diff(group_offsets) < 0).any()
                or (pos >= len(row_offsets)).any()
                or not np.array_equal(
                    row_offsets[np.minimum(pos, n_rows)], group_offsets
                )
            ):
                raise ValueError(
                    "group_offsets must be non-decreasing row boundaries from 0 to"
                    " the total length."
                )
            out_offsets = group_offsets
        else:
            out_offsets = row_offsets
        n_out = len(out_offsets) - 1
        if int(np.prod(shape, dtype=np.int64)) != n_out:
            raise ValueError(
                f"shape {shape} does not hold the payload's {n_out} sequences."
            )
        if fixed_length is not None:
            fixed_length = int(fixed_length)
            if (np.diff(out_offsets) != fixed_length).any():
                raise ValueError(
                    f"fixed_length={fixed_length} but not every sequence has it."
                )
        if token_lut is not None:
            token_lut = np.ascontiguousarray(token_lut)
            if token_lut.shape != (256,) or token_lut.dtype not in (
                np.uint8,
                np.int32,
            ):
                raise ValueError("token_lut must be a 256-entry uint8 or int32 array.")
        translate = bool(translate)
        if translate and (fixed_length is not None or token_lut is not None):
            raise ValueError(
                "A translated payload must have ragged length and no token LUT."
            )

        return cls(
            seg_out=seg_out,
            seg_len=seg_len,
            seg_kind=seg_kind,
            seg_src=seg_src,
            row_seg_offsets=rso,
            alt_pool=alt_pool,
            row_offsets=row_offsets,
            rc=rc,
            shape=shape,
            group_offsets=group_offsets,
            fixed_length=fixed_length,
            pad_char=int(pad_char),
            token_lut=token_lut,
            contig_lengths=contig_lengths,
            translate=translate,
        )

    @property
    def n_rows(self) -> int:
        """Number of rows (haplotypes, or spliced elements)."""
        return len(self.row_offsets) - 1

    def reshape(self, shape: tuple[int, ...]) -> HapPayload:
        """Reshape the outer dims; rows stay in C order.

        Args:
            shape: The new outer shape, with the same number of sequences.

        Returns:
            A new payload sharing every array.

        Raises:
            ValueError: If ``shape`` holds a different number of sequences.
        """
        if isinstance(shape, int):
            shape = (shape,)
        shape = tuple(int(d) for d in shape)
        if -1 in shape:
            known = int(np.prod([d for d in shape if d != -1], dtype=np.int64))
            n = int(np.prod(self.shape, dtype=np.int64))
            shape = tuple(n // known if d == -1 and known else d for d in shape)
        if int(np.prod(shape, dtype=np.int64)) != int(
            np.prod(self.shape, dtype=np.int64)
        ):
            raise ValueError(f"cannot reshape outer shape {self.shape} to {shape}")
        return replace(self, shape=shape)

    def squeeze(self, axis: int | None = None) -> HapPayload:
        """Drop size-1 outer dims.

        Args:
            axis: The axis to squeeze, or ``None`` for every size-1 outer axis.

        Returns:
            A new payload sharing every array.

        Raises:
            ValueError: If ``axis`` does not have size 1.
        """
        if axis is None:
            shape = tuple(d for d in self.shape if d != 1)
        else:
            ax = axis % len(self.shape)
            if self.shape[ax] != 1:
                raise ValueError(f"cannot squeeze axis {axis} of size {self.shape[ax]}")
            shape = self.shape[:ax] + self.shape[ax + 1 :]
        return replace(self, shape=shape)

    @property
    def out_offsets(self) -> NDArray[np.int64]:
        """Byte offsets of each output sequence: per group when spliced, else per row."""
        return (
            self.group_offsets if self.group_offsets is not None else self.row_offsets
        )

    def _check_not_translated(self, op: str) -> None:
        if self.translate:
            raise ValueError(
                f"{op} needs DNA output, but this payload is translated to protein"
                " (HapOpt(translate=True)), which requires output length 'ragged'."
            )

    def to_fixed(self, length: int) -> HapPayload:
        """Mark every output sequence as ``length`` long (``(*shape, length)`` on device).

        The payload-side twin of the CPU ``to_fixed`` step for an integer
        ``output_length``: the planner already wrote fixed-length rows.

        Args:
            length: The length every sequence must have.

        Returns:
            A new payload sharing every array.

        Raises:
            ValueError: If some sequence is not ``length`` long, or the payload is
                translated (protein output must have ragged length).
        """
        self._check_not_translated("to_fixed")
        length = int(length)
        if (np.diff(self.out_offsets) != length).any():
            raise ValueError(f"to_fixed({length}) but not every sequence has it.")
        return replace(self, fixed_length=length)

    def pad_to_max(self, pad_byte: int = ord("N")) -> HapPayload:
        """Right-pad every output sequence to the longest one with ``pad_byte``.

        The payload-side twin of the CPU ``"variable"`` output step
        (``to_padded(b"N")``): each sequence gets one extra row after its own
        rows, holding the pad. The pad row is never reverse-complemented, so the
        pad stays on the right of a reverse-complemented sequence, as on the CPU.

        Args:
            pad_byte: The byte to pad with. PAD segments write it when it equals
                :attr:`pad_char`; otherwise ALT segments copy it from a run
                appended to :attr:`alt_pool`.

        Returns:
            A new fixed-length payload with one group per output sequence.

        Raises:
            ValueError: If the payload is translated (protein output must have
                ragged length).
        """
        self._check_not_translated("pad_to_max")
        out_off = self.out_offsets
        n_seq = len(out_off) - 1
        seq_len = np.diff(out_off)
        L = int(seq_len.max()) if n_seq else 0
        pad_len = (L - seq_len).astype(np.int64)
        # Old-row index each sequence's pad row is inserted before (one past its
        # last row). Zero-length rows on a boundary may land in either group:
        # they hold no bytes and no segments, so the output is the same.
        if self.group_offsets is None:
            seq_end = np.arange(1, n_seq + 1, dtype=np.int64)
        else:
            seq_end = np.searchsorted(self.row_offsets[1:], out_off[1:], side="right")
        has_pad = pad_len > 0

        alt_pool = self.alt_pool
        if int(pad_byte) == self.pad_char:
            kind, src = SEG_PAD, 0
        else:
            kind, src = SEG_ALT, len(alt_pool)
            alt_pool = np.concatenate([alt_pool, np.full(L, pad_byte, np.uint8)])
        at = self.row_seg_offsets[seq_end][has_pad]
        seg_counts = np.insert(
            np.diff(self.row_seg_offsets), seq_end, has_pad.astype(np.int64)
        )
        rso = np.zeros(len(seg_counts) + 1, np.int64)
        np.cumsum(seg_counts, out=rso[1:])
        plan = {
            "seg_out": np.insert(self.seg_out, at, 0),
            "seg_len": np.insert(self.seg_len, at, pad_len[has_pad]),
            "seg_kind": np.insert(self.seg_kind, at, kind),
            "seg_src": np.insert(self.seg_src, at, src),
            "row_seg_offsets": rso,
            "row_len": np.insert(np.diff(self.row_offsets), seq_end, pad_len),
            "alt_pool": alt_pool,
        }
        return HapPayload.from_plan(
            plan,
            rc=np.insert(self.rc, seq_end, False),
            shape=self.shape,
            contig_lengths=self.contig_lengths,
            pad_char=self.pad_char,
            group_offsets=np.arange(n_seq + 1, dtype=np.int64) * L,
            fixed_length=L,
            token_lut=self.token_lut,
        )

    def reverse_masked(self, mask: NDArray[np.bool_]) -> HapPayload:
        """Flag selected rows for reverse complement; no bytes move.

        ``mask`` has one entry per outer instance and is broadcast across any
        inner axes in C order (as ``_Flat.reverse_masked`` does). Flags are
        toggled, so applying the same mask twice is a no-op.

        Args:
            mask: Per-instance reverse-complement mask.

        Returns:
            A new payload with updated :attr:`rc`.

        Raises:
            ValueError: If the payload is spliced (its rows are reverse-complemented
                per element when planned), or ``mask`` does not divide the rows.
        """
        if self.group_offsets is not None:
            raise ValueError("reverse_masked is not supported on a spliced payload.")
        m = np.ascontiguousarray(mask, np.bool_).reshape(-1)
        n = self.n_rows
        if m.size != n:
            factor, rem = divmod(n, m.size) if m.size else (0, n)
            if rem != 0 or m.size == 0:
                raise ValueError(
                    f"mask has {m.size} entries but {n} rows (not an integer multiple)."
                )
            m = np.repeat(m, factor)
        return replace(self, rc=self.rc ^ m)

    def to_device(self, gpu_ref: GpuReference) -> DeviceHaps:
        """Gather the haplotypes on ``gpu_ref``'s device (needs torch and triton).

        Args:
            gpu_ref: A ``GpuReference`` built from the same reference genome.

        Returns:
            The device haplotypes; protein when :attr:`translate` is set.

        Raises:
            ValueError: If ``gpu_ref`` has different contig lengths.
            ImportError: If the ``gpu`` extra (torch and triton) is not installed.
        """
        from ._deps import _require_gpu_extra

        _require_gpu_extra()
        from ._hap_build import build_haplotypes

        return build_haplotypes(self, gpu_ref)


@dataclass(frozen=True)
class DeviceHaps:
    """Haplotype bytes (or tokens, or protein) on a torch device, from :func:`build_haplotypes`.

    With ``ds.with_seqs(HapOpt(..., translate=True))`` (a payload with
    :attr:`HapPayload.translate` set), :attr:`data` holds protein instead of DNA:
    each spliced transcript haplotype translated with the standard genetic code
    (``*`` for stops, ``X`` for codons with a non-``ACGT`` byte, the trailing
    partial codon dropped), and :attr:`offsets` are its amino-acid offsets, one
    per (transcript, sample, ploid) haplotype (``prod(shape) + 1`` entries,
    row-major over :attr:`shape`). :attr:`shape` is unchanged.

    Attributes:
        data: uint8 bytes, or tokens in the token LUT's dtype, or uint8 ASCII
            amino acids when translated. Flat when ragged, ``(*shape, L)`` when
            the payload has a fixed length.
        offsets: int64 offsets, one more than the number of sequences, row-major
            over :attr:`shape`; when spliced each sequence is a whole spliced
            transcript haplotype (amino-acid offsets when translated). ``None`` when fixed length.
        shape: Outer shape of the output.
    """

    data: torch.Tensor
    offsets: torch.Tensor | None
    shape: tuple[int, ...]
