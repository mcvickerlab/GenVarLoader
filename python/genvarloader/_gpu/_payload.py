"""CPU-side ``WindowPayload``: per-variant inputs for a deferred window/flank-token build.

numpy only: this module must never import torch or triton, so a payload can be
built (and pickled) inside DataLoader workers or torch-less environments. The
device step lives in ``_gpu._build`` and is imported lazily by
:meth:`WindowPayload.to_device`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .._dataset._flat_variants import DummyVariant


_WINDOW_OUTPUTS = ("ref_window", "alt_window", "ref", "alt")


@dataclass(frozen=True)
class WindowPayload:
    """A picklable, CPU-only batch of per-variant inputs for building window tokens.

    Returned by ``ds[...]`` in place of the variant-window output when
    ``VarWindowOpt(build="deferred")`` is set (``kind="windows"``), or in place of the
    flat variants output when ``with_settings(flank_build="deferred")`` is set and
    flank tokens are requested (``kind="variants"``). Every output offset is
    precomputed here, so finishing the build on a device needs no host sync.

    Per-variant arrays (``v_contigs``, ``starts``, ``ilens``, ``is_dummy`` and the
    allele byte buffers) have one entry per *output* variant, dummy variants
    included. ``fields`` holds the same field objects the eager CPU path returns
    (after any dummy fill): for ``kind="windows"`` the scalar fields of
    ``_FlatVariantWindows``; for ``kind="variants"`` the full ``_FlatVariants.fields``
    dict (alleles included, in the CPU insertion order).

    Attributes:
        kind: ``"windows"`` (variant-windows output) or ``"variants"`` (flank tokens).
        outputs: Token outputs to build, in CPU attribute order.
        flank_length: Flank length ``L`` on each side of a variant.
        lut: 256-entry byte-to-token lookup table.
        pad_char: Byte used for reference positions outside a contig.
        unknown_token: Token written for every position of a dummy variant.
        contig_lengths: Length of every reference contig.
        v_contigs: Contig index of each variant.
        starts: 0-based start of each variant.
        ilens: Indel length of each variant.
        alt_bytes: Concatenated ALT allele bytes (``kind="windows"`` only).
        alt_offsets: Offsets into ``alt_bytes``, ``n + 1`` entries.
        ref_bytes: Concatenated stored REF allele bytes (only for ``ref="allele"``).
        ref_offsets: Offsets into ``ref_bytes``, ``n + 1`` entries.
        is_dummy: Whether each variant is an inserted dummy variant.
        out_offsets: Per-output token offsets, ``n + 1`` entries each.
        row_offsets: Variant offsets per ``(instance, ploid)`` row.
        fields: Field objects, identical to the eager CPU path's.
        variants_extra: Reserved for other ``_FlatVariants`` attributes; carried
            through ``reshape``/``squeeze`` unchanged otherwise.
    """

    kind: Literal["windows", "variants"]
    outputs: tuple[str, ...]
    flank_length: int
    lut: NDArray
    pad_char: int
    unknown_token: int
    contig_lengths: NDArray[np.int64]
    v_contigs: NDArray[np.int32]
    starts: NDArray[np.int32]
    ilens: NDArray[np.int32]
    alt_bytes: NDArray[np.uint8] | None
    alt_offsets: NDArray[np.int64] | None
    ref_bytes: NDArray[np.uint8] | None
    ref_offsets: NDArray[np.int64] | None
    is_dummy: NDArray[np.bool_]
    out_offsets: dict[str, NDArray[np.int64]]
    row_offsets: NDArray[np.int64]
    fields: dict[str, Any]
    variants_extra: dict[str, Any]

    @classmethod
    def from_arrays(
        cls,
        *,
        kind: Literal["windows", "variants"],
        outputs: tuple[str, ...],
        flank_length: int,
        lut: NDArray,
        pad_char: int,
        unknown_token: int,
        contig_lengths: NDArray,
        v_contigs: NDArray,
        starts: NDArray,
        ilens: NDArray,
        row_offsets: NDArray,
        fields: dict[str, Any],
        alt_bytes: NDArray | None = None,
        alt_offsets: NDArray | None = None,
        ref_bytes: NDArray | None = None,
        ref_offsets: NDArray | None = None,
        dummy: DummyVariant | None = None,
        variants_extra: dict[str, Any] | None = None,
    ) -> WindowPayload:
        """Build a payload from per-selected-variant arrays (before any dummy fill).

        When ``dummy`` is set, one dummy variant is inserted into every empty row
        (mirroring the CPU ``fill_empty_groups``), and ``is_dummy`` marks it.
        ``fields`` must already be dummy-filled (they are the CPU path's objects).

        Args:
            kind: ``"windows"`` or ``"variants"``.
            outputs: Token outputs to build, in CPU attribute order.
            flank_length: Flank length ``L``.
            lut: 256-entry byte-to-token lookup table.
            pad_char: Out-of-contig reference byte.
            unknown_token: Token id for dummy variants.
            contig_lengths: Length of every reference contig.
            v_contigs: Contig index per selected variant.
            starts: Start per selected variant.
            ilens: Indel length per selected variant.
            row_offsets: Variant offsets per row, before dummy fill.
            fields: Field objects as the CPU path builds them (after dummy fill).
            alt_bytes: Concatenated ALT bytes per selected variant.
            alt_offsets: Offsets into ``alt_bytes``.
            ref_bytes: Concatenated stored REF bytes per selected variant.
            ref_offsets: Offsets into ``ref_bytes``.
            dummy: Dummy variant to insert into empty rows, if any.
            variants_extra: Extra ``_FlatVariants`` attributes for ``kind="variants"``.

        Returns:
            The payload.

        Raises:
            ValueError: If ``kind`` or an output name is invalid, or a required
                allele buffer is missing.
        """
        if kind not in ("windows", "variants"):
            raise ValueError(f"kind must be 'windows' or 'variants', got {kind!r}")
        valid = _WINDOW_OUTPUTS if kind == "windows" else ("flank_tokens",)
        bad = [o for o in outputs if o not in valid]
        if bad:
            raise ValueError(f"invalid outputs for kind={kind!r}: {bad}")
        if any(o in ("alt_window", "alt") for o in outputs) and (
            alt_bytes is None or alt_offsets is None
        ):
            raise ValueError("alt outputs require alt_bytes and alt_offsets.")
        if "ref" in outputs and (ref_bytes is None or ref_offsets is None):
            raise ValueError("outputs 'ref' requires ref_bytes and ref_offsets.")

        row_offsets = np.ascontiguousarray(row_offsets, np.int64)
        v_contigs = np.ascontiguousarray(v_contigs, np.int32)
        starts = np.ascontiguousarray(starts, np.int32)
        ilens = np.ascontiguousarray(ilens, np.int32)
        if alt_bytes is not None:
            alt_bytes = np.ascontiguousarray(alt_bytes, np.uint8)
            alt_offsets = np.ascontiguousarray(alt_offsets, np.int64)
        if ref_bytes is not None:
            ref_bytes = np.ascontiguousarray(ref_bytes, np.uint8)
            ref_offsets = np.ascontiguousarray(ref_offsets, np.int64)

        n_real = len(starts)
        if not (len(v_contigs) == len(ilens) == n_real == int(row_offsets[-1])):
            raise ValueError(
                "v_contigs, starts and ilens must have one entry per selected variant."
            )

        is_dummy = np.zeros(n_real, np.bool_)
        empty = np.diff(row_offsets) == 0 if dummy is not None else None
        has_dummy = empty is not None and bool(empty.any())
        if has_dummy:
            assert dummy is not None and empty is not None
            ins = row_offsets[:-1][empty]  # insertion points, variant index space
            pos = ins + np.arange(len(ins))  # positions in the filled arrays
            n = n_real + len(ins)
            is_dummy = np.zeros(n, np.bool_)
            is_dummy[pos] = True
            v_contigs = _insert(v_contigs, is_dummy, 0)
            starts = _insert(starts, is_dummy, dummy.start)
            ilens = _insert(ilens, is_dummy, dummy.ilen)
            if alt_bytes is not None:
                assert alt_offsets is not None
                alt_bytes, alt_offsets = _insert_alleles(
                    alt_bytes, alt_offsets, is_dummy, dummy.alt
                )
            if ref_bytes is not None:
                assert ref_offsets is not None
                ref_bytes, ref_offsets = _insert_alleles(
                    ref_bytes, ref_offsets, is_dummy, dummy.ref
                )
            new_lengths = np.where(empty, 1, np.diff(row_offsets))
            row_offsets = np.zeros(len(row_offsets), np.int64)
            np.cumsum(new_lengths, out=row_offsets[1:])

        L = int(flank_length)
        out_offsets: dict[str, NDArray[np.int64]] = {}
        for name in outputs:
            # Dummy spans are only patched in when a dummy was inserted.
            d_len = None
            if name == "ref_window":
                lens = 2 * L + 1 - np.minimum(ilens.astype(np.int64), 0)
                d_len = 2 * L + (len(dummy.ref) if dummy is not None else 0)
            elif name == "alt_window":
                assert alt_offsets is not None
                alt_len = np.diff(alt_offsets)
                lens = 2 * L + np.where((alt_len == 0) & (ilens < 0), 1, alt_len)
                d_len = 2 * L + (len(dummy.alt) if dummy is not None else 0)
            elif name == "ref":
                assert ref_offsets is not None
                lens = np.diff(ref_offsets)
            elif name == "alt":
                assert alt_offsets is not None
                lens = np.diff(alt_offsets)
            else:  # flank_tokens
                lens = np.full(len(starts), 2 * L, np.int64)
            if has_dummy and d_len is not None:
                lens = np.where(is_dummy, d_len, lens)
            off = np.zeros(len(starts) + 1, np.int64)
            np.cumsum(lens, out=off[1:])
            out_offsets[name] = off

        return cls(
            kind=kind,
            outputs=tuple(outputs),
            flank_length=L,
            lut=np.asarray(lut),
            pad_char=int(pad_char),
            unknown_token=int(unknown_token),
            contig_lengths=np.ascontiguousarray(contig_lengths, np.int64),
            v_contigs=v_contigs,
            starts=starts,
            ilens=ilens,
            alt_bytes=alt_bytes,
            alt_offsets=alt_offsets,
            ref_bytes=ref_bytes,
            ref_offsets=ref_offsets,
            is_dummy=is_dummy,
            out_offsets=out_offsets,
            row_offsets=row_offsets,
            fields=dict(fields),
            variants_extra=dict(variants_extra or {}),
        )

    @property
    def shape(self) -> tuple[int | None, ...]:
        """Output shape, ``(*outer, None)``, as on the eager CPU output."""
        return self.fields["start"].shape

    def reshape(self, shape) -> WindowPayload:
        """Reshape the outer dims of every field object (and ``variants_extra``).

        Args:
            shape: The new outer (fixed) dims, as for ``_FlatVariantWindows.reshape``.

        Returns:
            A new payload; the per-variant arrays are shared.
        """
        return replace(
            self,
            fields={k: v.reshape(shape) for k, v in self.fields.items()},
            variants_extra={
                k: v.reshape(shape) for k, v in self.variants_extra.items()
            },
        )

    def squeeze(self, axis: int | None = None) -> WindowPayload:
        """Squeeze outer dims of every field object (and ``variants_extra``).

        Args:
            axis: The axis to squeeze, or ``None`` for every size-1 outer axis.

        Returns:
            A new payload; the per-variant arrays are shared.
        """
        return replace(
            self,
            fields={k: v.squeeze(axis) for k, v in self.fields.items()},
            variants_extra={k: v.squeeze(axis) for k, v in self.variants_extra.items()},
        )

    def reverse_masked(self, mask: NDArray[np.bool_]) -> WindowPayload:
        """Reverse-complement the allele fields of selected rows, as the CPU path does.

        Windows are reference-oriented, so ``kind="windows"`` is returned unchanged.
        For ``kind="variants"`` the ``alt``/``ref`` allele fields are reverse-complemented
        exactly like ``_FlatVariants.reverse_masked`` (flank tokens are not).

        Args:
            mask: Per-instance reverse-complement mask.

        Returns:
            The (possibly new) payload.
        """
        if self.kind == "windows":
            return self
        from .._dataset._flat_variants import _FlatVariants

        fv = _FlatVariants(dict(self.fields)).reverse_masked(mask)
        return replace(self, fields=fv.fields)

    def to_device(self, gpu_ref):
        """Finish the build on ``gpu_ref``'s device (needs torch and triton).

        Args:
            gpu_ref: A ``GpuReference`` built from the same reference genome.

        Returns:
            The device-backed ``_FlatVariantWindows`` or ``_FlatVariants``.

        Raises:
            ImportError: If the ``gpu`` extra (torch and triton) is not installed.
        """
        from ._deps import _require_gpu_extra

        _require_gpu_extra()
        from ._build import build_windows

        return build_windows(self, gpu_ref)


def _insert(a: NDArray, is_dummy: NDArray[np.bool_], fill) -> NDArray:
    out = np.empty(len(is_dummy), a.dtype)
    out[~is_dummy] = a
    out[is_dummy] = fill
    return out


def _insert_alleles(
    data: NDArray[np.uint8],
    offsets: NDArray[np.int64],
    is_dummy: NDArray[np.bool_],
    allele: bytes,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    lens = np.empty(len(is_dummy), np.int64)
    lens[~is_dummy] = np.diff(offsets)
    lens[is_dummy] = len(allele)
    new_off = np.zeros(len(is_dummy) + 1, np.int64)
    np.cumsum(lens, out=new_off[1:])
    new_data = np.empty(int(new_off[-1]), np.uint8)
    # Byte-level mask of the positions owned by dummy variants.
    owner = np.repeat(is_dummy, lens)
    new_data[~owner] = data
    if len(allele):
        new_data[owner] = np.tile(np.frombuffer(allele, np.uint8), int(is_dummy.sum()))
    return new_data, new_off
