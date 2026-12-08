"""Typed output options for :meth:`Dataset.with_seqs <genvarloader.Dataset.with_seqs>`.

An option object both selects the output kind and carries that kind's settings,
so a setting can never be attached to an output it does not apply to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import seqpro as sp

__all__ = ["HapOpt", "VariantsOpt"]


@dataclass(frozen=True)
class HapOpt:
    """Options for haplotype output: ``with_seqs(HapOpt(...))``.

    Passing a ``HapOpt`` to :meth:`with_seqs <genvarloader.Dataset.with_seqs>`
    selects :code:`"haplotypes"` output; ``with_seqs("haplotypes")`` is the same
    as ``with_seqs(HapOpt())``, which works on every backend and builds the
    haplotypes on the CPU. ``device``, ``deferred`` and ``translate`` need an
    SVAR3 (``.svar3``) dataset; ``with_seqs`` raises ``ValueError`` on any other
    backend.

    ``device`` (e.g. ``"cuda:0"``; a ``torch.device`` is stored as its ``str``)
    builds the haplotypes on that device: ``ds[...]`` returns
    :class:`DeviceHaps <genvarloader.DeviceHaps>` whose bytes equal the CPU
    output. Setting it raises ``ImportError`` right away if the ``gpu`` extra
    (torch and triton) is not installed.

    ``deferred=True`` makes ``ds[...]`` return a picklable, CPU-only
    :class:`HapPayload <genvarloader.HapPayload>` (a plan of copy segments) to be
    gathered on a device later with
    :func:`build_haplotypes <genvarloader.build_haplotypes>`,
    :meth:`HapPayload.to_device <genvarloader.HapPayload.to_device>` or
    ``to_dataloader(device=...)``. It needs neither torch nor triton.

    Both device and deferred builds work with every output length, jitter,
    ``deterministic``, ``rc_neg`` and spliced datasets. They cannot be combined
    with tracks.

    ``translate=True`` translates spliced haplotypes to protein on the device, so
    it needs ``device`` or ``deferred``. The device output
    (:class:`DeviceHaps <genvarloader.DeviceHaps>` from ``ds[...]``, from
    :func:`build_haplotypes <genvarloader.build_haplotypes>` /
    :meth:`HapPayload.to_device <genvarloader.HapPayload.to_device>`, or from
    ``to_dataloader(device=...)``) then holds protein: ``data`` is the uint8 ASCII
    amino acids of each (transcript, sample, ploid) haplotype and ``offsets`` the
    int64 amino-acid offsets, one per (transcript, sample, ploid) haplotype
    (``prod(shape) + 1`` entries, row-major over ``shape``); ``shape`` is
    unchanged. Each haplotype is read in frame from its first base with the
    standard genetic code: the trailing partial codon is dropped, stops are ``*``
    (translation does not stop at them) and any codon with a byte outside
    ``ACGTacgt`` is ``X`` (byte-identical to
    ``seqpro.AA.translate(..., unknown="X")`` on the haplotype trimmed to a
    multiple of 3). The result is the real protein only when the splice regions
    are CDS segments (as :func:`get_splice_bed <genvarloader.get_splice_bed>`
    writes) and ``rc_neg=True`` (the default), so minus-strand transcripts are
    reverse-complemented; UTR-containing exons or ``rc_neg=False`` give a
    byte-correct but meaningless translation. Translation needs a splice map
    (``splice_info``) and output length :code:`"ragged"`, else ``ValueError``.

    Args:
        device: Device to build haplotypes on, or ``None`` for the CPU.
        deferred: Return a CPU :class:`HapPayload <genvarloader.HapPayload>`
            to be built on a device later. Exclusive with ``device``.
        translate: Translate spliced haplotypes to protein on the device.

    Raises:
        ValueError: If ``deferred=True`` is combined with a ``device``, or
            ``translate=True`` is set without ``device`` or ``deferred``.
        ImportError: If ``device`` is set and the ``gpu`` extra is not installed.
    """

    device: str | None = None
    deferred: bool = False
    translate: bool = False

    def __post_init__(self) -> None:
        _normalize_device_deferred(self, "HapOpt", "HapPayload")
        object.__setattr__(self, "translate", bool(self.translate))
        if self.translate and not self.on_device:
            raise ValueError(
                "HapOpt(translate=True) translates on the device: set device=... or"
                " deferred=True (eager CPU builds do not translate)."
            )
        _require_gpu_extra_for(self)

    @property
    def on_device(self) -> bool:
        """Whether haplotypes are built off the CPU eager path (a ``device`` or ``deferred``)."""
        return self.deferred or self.device is not None


@dataclass(frozen=True)
class VariantsOpt:
    """Options for variants output with ride-along flank tokens: ``with_seqs(VariantsOpt(...))``.

    Passing a ``VariantsOpt`` to :meth:`with_seqs <genvarloader.Dataset.with_seqs>`
    selects :code:`"variants"` output and adds a ``flank_tokens`` field to the
    flat variants output (:code:`with_output_format("flat")`): for every variant,
    the ``flank_length`` bases on each side, tokenized, shape
    ``(batch, ploidy, ~variants, 2 * flank_length)``. It replaces the deprecated
    ``with_settings(flank_length=..., token_alphabet=..., unknown_token=...,
    flank_source=...)``.

    ``token_alphabet`` accepts a ``str``, ``bytes``, or ``seqpro.NucleotideAlphabet``
    (e.g. ``seqpro.alphabets.DNA``) and is normalized to ``bytes`` on construction;
    position ``i`` in the alphabet maps to token ``i`` and every other byte maps to
    ``unknown_token``.

    ``flank_source`` picks where the flank bases come from. ``"reference"``
    (default) uses the reference genome. ``"haplotype"`` uses the individual's
    haplotype: the other ALT calls in the same ``(region, sample, ploid)`` row are
    applied, so ``flank5 . ALT . flank3`` is exactly the haplotype around the
    variant. Only variants within the queried region are applied (flank bases past
    the region edge stay reference). Incompatible with ``unphased_union``. On an
    SVAR3 dataset, only the calls of that row's own haplotype (after ``var_filter``) are applied.

    ``device`` (e.g. ``"cuda:0"``; a ``torch.device`` is stored as its ``str``)
    builds the flank tokens on that device. ``deferred=True`` makes ``ds[...]``
    return a picklable, CPU-only ``WindowPayload`` (``kind="variants"``) carrying
    their inputs instead, to be finished on a device later (e.g. with
    ``to_dataloader(device=...)``); it needs neither torch nor triton. Both need
    the flat output format and cannot be combined with tracks,
    ``flank_source="haplotype"`` or an SVAR2 (``.svar2``) dataset.

    Args:
        flank_length: Number of flank bases on each side of a variant.
        token_alphabet: Characters that define the token alphabet.
        unknown_token: Token for bytes outside ``token_alphabet``.
        flank_source: ``"reference"`` or ``"haplotype"`` flank bases.
        device: Device to build the flank tokens on, or ``None`` for the CPU.
        deferred: Return a CPU ``WindowPayload`` to be built on a device later.
            Exclusive with ``device``.

    Raises:
        ValueError: If ``deferred=True`` is combined with a ``device``,
            ``flank_source`` is not ``"reference"``/``"haplotype"``,
            ``flank_source="haplotype"`` is combined with ``device`` or
            ``deferred``, or ``flank_length`` is negative.
        ImportError: If ``device`` is set and the ``gpu`` extra is not installed.
    """

    flank_length: int
    token_alphabet: "str | bytes | sp.NucleotideAlphabet"
    unknown_token: int
    flank_source: Literal["reference", "haplotype"] = "reference"
    device: str | None = None
    deferred: bool = False

    def __post_init__(self) -> None:
        if self.flank_length < 0:
            raise ValueError(
                f"flank_length must be non-negative, got {self.flank_length}."
            )
        _check_flank_source(self, "VariantsOpt", "WindowPayload")
        _require_gpu_extra_for(self)
        _normalize_alphabet(self)

    @property
    def on_device(self) -> bool:
        """Whether flank tokens are built off the CPU eager path (a ``device`` or ``deferred``)."""
        return self.deferred or self.device is not None


def _normalize_device_deferred(opt: Any, name: str, payload: str) -> None:
    """Store ``device`` as ``str`` and ``deferred`` as ``bool``; reject both set."""
    if opt.device is not None:
        # Store as text so the option never needs torch (accepts torch.device).
        object.__setattr__(opt, "device", str(opt.device))
    object.__setattr__(opt, "deferred", bool(opt.deferred))
    if opt.deferred and opt.device is not None:
        raise ValueError(
            f"{name}(deferred=True) builds a CPU {payload} to finish on a device"
            " later; it cannot be combined with device=. Set one of them."
        )


def _check_flank_source(opt: Any, name: str, payload: str) -> None:
    """Shared ``flank_source`` / ``device`` / ``deferred`` validation of the flank options."""
    if opt.flank_source not in ("reference", "haplotype"):
        raise ValueError(
            f"flank_source must be 'reference' or 'haplotype', got {opt.flank_source!r}"
        )
    _normalize_device_deferred(opt, name, payload)
    if opt.flank_source == "haplotype" and opt.on_device:
        raise ValueError(
            f"{name}(flank_source='haplotype') is not supported with deferred=True"
            " or device=...; use the eager CPU path (device=None, deferred=False)."
        )


def _require_gpu_extra_for(opt: Any) -> None:
    """Raise ``ImportError`` now if ``opt.device`` is set and the ``gpu`` extra is missing."""
    if opt.device is not None:
        from .._gpu._deps import _require_gpu_extra

        _require_gpu_extra()


def _normalize_alphabet(opt: Any) -> None:
    """Normalize ``opt.token_alphabet`` to the raw ``bytes`` downstream consumers expect."""
    from ._flat_variants import _normalize_token_alphabet

    object.__setattr__(
        opt, "token_alphabet", _normalize_token_alphabet(opt.token_alphabet)
    )
