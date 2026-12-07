"""Typed output options for :meth:`Dataset.with_seqs <genvarloader.Dataset.with_seqs>`.

An option object both selects the output kind and carries that kind's settings,
so a setting can never be attached to an output it does not apply to.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["HapOpt"]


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
    with tracks or with a deferred/device flank-token build
    (``with_settings(flank_build=...)`` / ``flank_device``).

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
        if self.device is not None:
            # Store as text so HapOpt never needs torch (accepts torch.device).
            object.__setattr__(self, "device", str(self.device))
        object.__setattr__(self, "deferred", bool(self.deferred))
        object.__setattr__(self, "translate", bool(self.translate))
        if self.deferred and self.device is not None:
            raise ValueError(
                "HapOpt(deferred=True) builds a CPU HapPayload to finish on a device"
                " later; it cannot be combined with device=. Set one of them."
            )
        if self.translate and not self.on_device:
            raise ValueError(
                "HapOpt(translate=True) translates on the device: set device=... or"
                " deferred=True (eager CPU builds do not translate)."
            )
        if self.device is not None:
            from .._gpu._deps import _require_gpu_extra

            _require_gpu_extra()

    @property
    def on_device(self) -> bool:
        """Whether haplotypes are built off the CPU eager path (a ``device`` or ``deferred``)."""
        return self.deferred or self.device is not None
