from __future__ import annotations

import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._ir import (
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SpliceMetadata,
    SplicePrediction,
    normalize_site_positions,
)

PANGOLIN_CONDITIONS: tuple[str, ...] = ("heart", "liver", "brain", "testis")

_ASCII_TO_ACGT: NDArray[np.uint8] = np.full(256, 4, dtype=np.uint8)
_ASCII_TO_ACGT[ord("A")] = 0
_ASCII_TO_ACGT[ord("a")] = 0
_ASCII_TO_ACGT[ord("C")] = 1
_ASCII_TO_ACGT[ord("c")] = 1
_ASCII_TO_ACGT[ord("G")] = 2
_ASCII_TO_ACGT[ord("g")] = 2
_ASCII_TO_ACGT[ord("T")] = 3
_ASCII_TO_ACGT[ord("t")] = 3

_ONEHOT_BASIS_4: NDArray[np.float32] = np.zeros((5, 4), dtype=np.float32)
_ONEHOT_BASIS_4[:4, :4] = np.eye(4, dtype=np.float32)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Neural splicing adapters require optional dependency 'torch'. "
            "Install PyTorch to use GeneRegSplicePredictor, SpliceAI2Predictor, "
            "OpenSpliceAIPredictor, or PangolinPredictor."
        ) from exc
    return torch


def _as_bytes_list(seqs: Sequence[bytes] | Ragged[np.bytes_]) -> list[bytes]:
    if isinstance(seqs, Ragged):
        data = np.asarray(seqs.data)
        offsets = np.asarray(seqs.offsets)
        return [
            data[int(offsets[i]) : int(offsets[i + 1])].tobytes()
            for i in range(len(offsets) - 1)
        ]
    out: list[bytes] = []
    for s in seqs:
        if isinstance(s, bytes):
            out.append(s)
        elif isinstance(s, (bytearray, memoryview)):
            out.append(bytes(s))
        else:
            out.append(str(s).encode("ascii"))
    return out


def encode_dna_4ch(seq: bytes | str) -> NDArray[np.float32]:
    """One-hot encode DNA to channels-first ``(4, L)`` float32 ``[A, C, G, T]``.

    Lowercase ``acgt`` are encoded identically to uppercase ``ACGT``.
    ``N`` and all other IUPAC / unknown symbols map to all-zeros.
    """
    raw = seq.encode("ascii") if isinstance(seq, str) else seq
    idx = _ASCII_TO_ACGT[np.frombuffer(raw, dtype=np.uint8)]
    return _ONEHOT_BASIS_4[idx].T.copy()


def encode_dna_14ch(seq: bytes | str) -> NDArray[np.float32]:
    """Encode DNA to SpliceAI2's 14-channel ``(14, L)`` float32 representation.

    Channels ``0..3`` carry ``[A, C, G, T]`` one-hot (lowercase supported,
    ``N``/IUPAC mapped to all-zeros); channels ``4..13`` are zero-filled.
    """
    raw = seq.encode("ascii") if isinstance(seq, str) else seq
    length = len(raw)
    out = np.zeros((14, length), dtype=np.float32)
    idx = _ASCII_TO_ACGT[np.frombuffer(raw, dtype=np.uint8)]
    out[:4] = _ONEHOT_BASIS_4[idx].T
    return out


def _sigmoid(x: NDArray[np.float32]) -> NDArray[np.float32]:
    clipped = np.clip(x, -88.0, 88.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32, copy=False)


def _pad_batch_right(
    encoded: list[NDArray[np.float32]], *, multiple: int = 1
) -> tuple[NDArray[np.float32], list[int]]:
    orig_lengths = [int(arr.shape[1]) for arr in encoded]
    max_len = max(orig_lengths) if orig_lengths else 0
    if multiple > 1 and max_len % multiple != 0:
        max_len = ((max_len + multiple - 1) // multiple) * multiple
    n_ch = int(encoded[0].shape[0])
    batch = np.zeros((len(encoded), n_ch, max_len), dtype=np.float32)
    for i, arr in enumerate(encoded):
        batch[i, :, : arr.shape[1]] = arr
    return batch, orig_lengths


def _trim_slice(seq_len: int, context_flank: int) -> tuple[int, int]:
    if seq_len < 2 * context_flank:
        raise ValueError(
            f"Sequence length ({seq_len}) is shorter than 2 * context_flank "
            f"({2 * context_flank})."
        )
    return context_flank, seq_len - context_flank


def _resolve_conditions(
    all_conditions: tuple[str, ...], requested: Sequence[str] | None
) -> tuple[tuple[str, ...], list[int]]:
    if requested is None:
        return all_conditions, list(range(len(all_conditions)))
    if len(requested) == 0:
        raise ValueError("conditions must not be empty when specified.")
    indices: list[int] = []
    for cond in requested:
        if cond not in all_conditions:
            raise ValueError(
                f"unknown condition {cond!r}; available conditions: {list(all_conditions)}."
            )
        indices.append(all_conditions.index(cond))
    return tuple(requested), indices


def _validate_predict_inputs(
    seq_list: list[bytes], strands: NDArray[np.int8]
) -> NDArray[np.int8]:
    strand_arr = np.asarray(strands, dtype=np.int8)
    if strand_arr.ndim != 1 or strand_arr.shape[0] != len(seq_list):
        raise ValueError(
            f"strands must be 1-D with length matching seqs ({len(seq_list)}), "
            f"got shape {strand_arr.shape}."
        )
    return strand_arr


def _accepted_kwargs(callable_obj: Any) -> frozenset[str] | None:
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return None
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return None
    return frozenset(sig.parameters.keys())


class GeneRegSplicePredictor:
    """Adapter wrapping ``gr_oracle.splice_torch.GeneRegSpliceModel``.

    Consumes a ``SpliceModelOutput`` with ``site_logits`` of shape ``(B, 5, L)``
    ``(None, D+, A+, D-, A-)`` and optional ``donor_ssu``, ``acceptor_ssu``,
    ``boundary_efficiency``, ``donor_pos``, ``acceptor_pos``,
    ``valid_pair_mask``, ``pair_logits``, and ``dag_mu_intron``.
    """

    def __init__(
        self,
        model: Any,
        *,
        rbp_expression: NDArray[np.float32] | None = None,
        protocol_id: int = 0,
        nmd_state_id: int = 0,
        context_flank: int | None = None,
        device: str = "cpu",
        batch_size: int = 4,
        use_dag_marginals: bool = False,
        model_id: str = "genereg_splice",
        conditions: tuple[str, ...] = ("agnostic",),
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self._model = model
        self._rbp_expression = rbp_expression
        self._protocol_id = protocol_id
        self._nmd_state_id = nmd_state_id
        self._device = device
        self._batch_size = batch_size
        self._use_dag_marginals = use_dag_marginals
        if context_flank is None:
            model_flank = getattr(model, "context_flank", None)
            if isinstance(model_flank, int) and model_flank >= 0:
                context_flank = model_flank
            else:
                ctx_len = getattr(model, "context_len", None)
                scored_len = getattr(model, "scored_len", None)
                if (
                    isinstance(ctx_len, int)
                    and isinstance(scored_len, int)
                    and ctx_len >= scored_len
                ):
                    context_flank = (ctx_len - scored_len) // 2
                else:
                    context_flank = 0
        if context_flank < 0:
            raise ValueError(f"context_flank must be >= 0, got {context_flank}.")
        self._context_flank = context_flank
        self._metadata = SpliceMetadata(
            model_id=model_id,
            score_scale=ScoreScale.LOGIT,
            conditions=conditions,
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        )
        self._model_kwargs = _accepted_kwargs(model)

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def context_flank(self) -> int:
        return self._context_flank

    def _call_model(self, torch: Any, x_tensor: Any) -> Any:
        kwargs: dict[str, Any] = {}
        accepted = self._model_kwargs
        if self._rbp_expression is not None and (
            accepted is None or "rbp_expression" in accepted
        ):
            kwargs["rbp_expression"] = torch.as_tensor(
                self._rbp_expression, dtype=torch.float32, device=self._device
            )
        if accepted is not None and "protocol_id" in accepted:
            kwargs["protocol_id"] = self._protocol_id
        if accepted is not None and "nmd_state_id" in accepted:
            kwargs["nmd_state_id"] = self._nmd_state_id
        return self._model(x_tensor, **kwargs)

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        seq_list = _as_bytes_list(seqs)
        _validate_predict_inputs(seq_list, strands)
        if not seq_list:
            return []

        selected_conds, cond_indices = _resolve_conditions(
            self._metadata.conditions, conditions
        )
        out_meta = SpliceMetadata(
            model_id=self._metadata.model_id,
            score_scale=self._metadata.score_scale,
            conditions=selected_conds,
            coord_space=self._metadata.coord_space,
            site_anchor=self._metadata.site_anchor,
            assembly=self._metadata.assembly,
            annotation_version=self._metadata.annotation_version,
        )
        n_cond = len(cond_indices)

        torch = _require_torch()
        results: list[SplicePrediction] = []
        flank = self._context_flank

        with torch.no_grad():
            for start in range(0, len(seq_list), self._batch_size):
                end = min(start + self._batch_size, len(seq_list))
                chunk_seqs = seq_list[start:end]
                encoded = [encode_dna_4ch(s) for s in chunk_seqs]
                batch_np, orig_lengths = _pad_batch_right(encoded)
                x_tensor = torch.from_numpy(batch_np).to(
                    device=self._device, dtype=torch.float32
                )
                out = self._call_model(torch, x_tensor)

                site_logits = out.site_logits.detach().cpu().numpy().astype(np.float32)
                donor_ssu = (
                    out.donor_ssu.detach().cpu().numpy().astype(np.float32)
                    if getattr(out, "donor_ssu", None) is not None
                    else None
                )
                acceptor_ssu = (
                    out.acceptor_ssu.detach().cpu().numpy().astype(np.float32)
                    if getattr(out, "acceptor_ssu", None) is not None
                    else None
                )
                boundary_eff = (
                    out.boundary_efficiency.detach().cpu().numpy().astype(np.float32)
                    if getattr(out, "boundary_efficiency", None) is not None
                    else None
                )

                using_dag_marginals = (
                    self._use_dag_marginals
                    and getattr(out, "dag_mu_intron", None) is not None
                )
                raw_pair_tensor = (
                    getattr(out, "dag_mu_intron", None)
                    if using_dag_marginals
                    else getattr(out, "pair_logits", None)
                )
                donor_pos_t = getattr(out, "donor_pos", None)
                acceptor_pos_t = getattr(out, "acceptor_pos", None)
                valid_mask_t = getattr(out, "valid_pair_mask", None)

                pair_scores_np = (
                    raw_pair_tensor.detach().cpu().numpy().astype(np.float32)
                    if raw_pair_tensor is not None
                    else None
                )
                donor_pos_np = (
                    donor_pos_t.detach().cpu().numpy().astype(np.int32)
                    if donor_pos_t is not None
                    else None
                )
                acceptor_pos_np = (
                    acceptor_pos_t.detach().cpu().numpy().astype(np.int32)
                    if acceptor_pos_t is not None
                    else None
                )
                valid_mask_np = (
                    valid_mask_t.detach().cpu().numpy().astype(bool)
                    if valid_mask_t is not None
                    else None
                )

                out_len = int(site_logits.shape[-1])
                padded_len = int(batch_np.shape[-1])
                already_trimmed = out_len < padded_len and flank > 0

                for i in range(end - start):
                    orig_len = orig_lengths[i]
                    lo, hi = _trim_slice(orig_len, flank)
                    tx_len = hi - lo
                    sl = slice(0, tx_len) if already_trimmed else slice(lo, hi)

                    # Input sequences are already in 5'->3' sense orientation, so
                    # always extract sense-strand donor/acceptor channels (D+, A+).
                    donor_1d = site_logits[i, 1, sl].copy()
                    acceptor_1d = site_logits[i, 2, sl].copy()
                    donor_arr = np.tile(donor_1d[None, :], (n_cond, 1))
                    acceptor_arr = np.tile(acceptor_1d[None, :], (n_cond, 1))

                    d_usage = (
                        np.tile(donor_ssu[i, sl].copy()[None, :], (n_cond, 1))
                        if donor_ssu is not None
                        else None
                    )
                    a_usage = (
                        np.tile(acceptor_ssu[i, sl].copy()[None, :], (n_cond, 1))
                        if acceptor_ssu is not None
                        else None
                    )
                    ir_arr = (
                        np.tile(boundary_eff[i, sl].copy()[None, :], (n_cond, 1))
                        if boundary_eff is not None
                        else None
                    )

                    sites = SiteSignals(
                        donor=donor_arr,
                        acceptor=acceptor_arr,
                        donor_usage=d_usage,
                        acceptor_usage=a_usage,
                        intron_retention=ir_arr,
                    )

                    junctions: JunctionEdges | None = None
                    if (
                        pair_scores_np is not None
                        and donor_pos_np is not None
                        and acceptor_pos_np is not None
                        and valid_mask_np is not None
                    ):
                        mask_i = valid_mask_np[i]
                        di, ai = np.nonzero(mask_i)
                        shift = 0 if already_trimmed else flank
                        d_pos = donor_pos_np[i, di] - np.int32(shift)
                        a_pos = acceptor_pos_np[i, ai] - np.int32(shift)
                        # Canonical EXONIC_BOUNDARY -> 0-based [intron_start, intron_end)
                        intron_starts = (d_pos + np.int32(1)).astype(np.int32)
                        intron_ends = a_pos.astype(np.int32)
                        keep = (
                            (intron_starts >= 0)
                            & (intron_ends <= tx_len)
                            & (intron_ends > intron_starts)
                        )
                        kept_starts = intron_starts[keep].copy()
                        kept_ends = intron_ends[keep].copy()
                        kept_scores = pair_scores_np[i, di[keep], ai[keep]].astype(
                            np.float32, copy=True
                        )
                        if using_dag_marginals:
                            p = np.clip(kept_scores, 1e-6, 1.0 - 1e-6)
                            kept_scores = np.log(p / (1.0 - p)).astype(np.float32)
                        junctions = JunctionEdges(
                            intron_starts=kept_starts,
                            intron_ends=kept_ends,
                            scores=np.tile(kept_scores[None, :], (n_cond, 1)),
                        )

                    results.append(
                        SplicePrediction(
                            metadata=out_meta,
                            sites=sites,
                            junctions=junctions,
                        )
                    )

        return results


class SpliceAI2Predictor:
    """Adapter wrapping an ensemble of SpliceAI2 1D+2D models.

    Encodes DNA to 14 channels, pads sequence length to a multiple of 16,
    averages ``forward_1d`` and ``forward_2d`` across ensemble models, trims
    ``context_flank``, and converts ``INTRONIC_BOUNDARY`` sites to canonical
    ``EXONIC_BOUNDARY`` coordinates via :func:`normalize_site_positions`.
    """

    def __init__(
        self,
        models: Sequence[Any],
        *,
        assembly: str = "GRCh38",
        site_prob_cutoff: float = 0.01,
        context_flank: int = 65_536,
        device: str = "cpu",
        batch_size: int = 2,
        model_id: str = "spliceai2",
    ) -> None:
        if len(models) == 0:
            raise ValueError("SpliceAI2Predictor requires at least one model.")
        if context_flank < 0:
            raise ValueError(f"context_flank must be >= 0, got {context_flank}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self._models = list(models)
        self._site_prob_cutoff = float(site_prob_cutoff)
        self._context_flank = context_flank
        self._device = device
        self._batch_size = batch_size
        self._metadata = SpliceMetadata(
            model_id=model_id,
            score_scale=ScoreScale.LOGIT,
            conditions=("agnostic",),
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
            assembly=assembly,
        )

    @classmethod
    def from_checkpoints(
        cls,
        checkpoint_dirs: Sequence[str | Path],
        *,
        assembly: str = "GRCh38",
        site_prob_cutoff: float = 0.01,
        context_flank: int = 65_536,
        device: str = "cpu",
        batch_size: int = 2,
    ) -> SpliceAI2Predictor:
        """Load local SpliceAI2 checkpoints without downloading gated weights."""
        if len(checkpoint_dirs) == 0:
            raise ValueError("checkpoint_dirs must contain at least one path.")
        try:
            from spliceai2.model import SpliceAI2
        except ImportError as exc:
            raise ImportError(
                "SpliceAI2Predictor.from_checkpoints requires optional dependency "
                "'spliceai2'. Install spliceai2 or pass pre-loaded model objects."
            ) from exc
        models = [
            SpliceAI2.load_from_checkpoint(str(ckpt)).to(device).eval()
            for ckpt in checkpoint_dirs
        ]
        return cls(
            models,
            assembly=assembly,
            site_prob_cutoff=site_prob_cutoff,
            context_flank=context_flank,
            device=device,
            batch_size=batch_size,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def context_flank(self) -> int:
        return self._context_flank

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        seq_list = _as_bytes_list(seqs)
        _validate_predict_inputs(seq_list, strands)
        if not seq_list:
            return []
        _resolve_conditions(self._metadata.conditions, conditions)

        torch = _require_torch()
        results: list[SplicePrediction] = []
        flank = self._context_flank

        with torch.no_grad():
            for start in range(0, len(seq_list), self._batch_size):
                end = min(start + self._batch_size, len(seq_list))
                chunk_seqs = seq_list[start:end]
                encoded = [encode_dna_14ch(s) for s in chunk_seqs]
                batch_np, orig_lengths = _pad_batch_right(encoded, multiple=16)
                x_tensor = torch.from_numpy(batch_np).to(
                    device=self._device, dtype=torch.float32
                )

                out_1d_sum: NDArray[np.float32] | None = None
                for model in self._models:
                    pred_1d = (
                        model.forward_1d(x_tensor)
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    if out_1d_sum is None:
                        out_1d_sum = pred_1d.copy()
                    else:
                        out_1d_sum += pred_1d
                assert out_1d_sum is not None
                out_1d = out_1d_sum / np.float32(len(self._models))

                for i in range(end - start):
                    orig_len = orig_lengths[i]
                    lo, hi = _trim_slice(orig_len, flank)
                    tx_len = hi - lo

                    d_intronic = out_1d[i, 0, lo:hi].copy()
                    a_intronic = out_1d[i, 1, lo:hi].copy()

                    # Input sequences are already in 5'->3' sense orientation
                    # and outputs are in 5'->3' haplotype-local [0, L_tx) coords.
                    raw_pos = np.arange(tx_len, dtype=np.int32)
                    d_mapped = normalize_site_positions(
                        raw_pos,
                        is_donor=True,
                        source_anchor=SiteAnchor.INTRONIC_BOUNDARY,
                        strand=1,
                    )
                    a_mapped = normalize_site_positions(
                        raw_pos,
                        is_donor=False,
                        source_anchor=SiteAnchor.INTRONIC_BOUNDARY,
                        strand=1,
                    )

                    d_canon = np.full((1, tx_len), -np.inf, dtype=np.float32)
                    a_canon = np.full((1, tx_len), -np.inf, dtype=np.float32)
                    d_valid = (d_mapped >= 0) & (d_mapped < tx_len)
                    a_valid = (a_mapped >= 0) & (a_mapped < tx_len)
                    d_canon[0, d_mapped[d_valid]] = d_intronic[d_valid]
                    a_canon[0, a_mapped[a_valid]] = a_intronic[a_valid]

                    d_cand = np.flatnonzero(
                        _sigmoid(d_intronic) >= self._site_prob_cutoff
                    ).astype(np.int32)
                    a_cand = np.flatnonzero(
                        _sigmoid(a_intronic) >= self._site_prob_cutoff
                    ).astype(np.int32)

                    if d_cand.size > 0 and a_cand.size > 0:
                        d_t = torch.from_numpy((d_cand + flank).astype(np.int64)).to(
                            device=self._device
                        )
                        a_t = torch.from_numpy((a_cand + flank).astype(np.int64)).to(
                            device=self._device
                        )
                        x_i = x_tensor[i : i + 1]
                        out_2d_sum: NDArray[np.float32] | None = None
                        for model in self._models:
                            pred_2d = (
                                model.forward_2d(x_i, d_t, a_t)
                                .detach()
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )
                            if out_2d_sum is None:
                                out_2d_sum = pred_2d.copy()
                            else:
                                out_2d_sum += pred_2d
                        assert out_2d_sum is not None
                        out_2d = out_2d_sum / np.float32(len(self._models))

                        d_grid, a_grid = np.meshgrid(d_cand, a_cand, indexing="ij")
                        d_flat = d_grid.ravel()
                        a_flat = a_grid.ravel()
                        intron_starts = d_flat
                        intron_ends = a_flat + np.int32(1)

                        keep = (
                            (intron_starts >= 0)
                            & (intron_ends <= tx_len)
                            & (intron_ends > intron_starts)
                        )
                        scores_flat = (
                            d_intronic[d_flat] + out_2d.ravel() + a_intronic[a_flat]
                        ).astype(np.float32, copy=False)
                        junctions = JunctionEdges(
                            intron_starts=intron_starts[keep].astype(
                                np.int32, copy=True
                            ),
                            intron_ends=intron_ends[keep].astype(np.int32, copy=True),
                            scores=scores_flat[keep][None, :].copy(),
                        )
                    else:
                        junctions = JunctionEdges(
                            intron_starts=np.empty(0, dtype=np.int32),
                            intron_ends=np.empty(0, dtype=np.int32),
                            scores=np.empty((1, 0), dtype=np.float32),
                        )

                    results.append(
                        SplicePrediction(
                            metadata=self._metadata,
                            sites=SiteSignals(donor=d_canon, acceptor=a_canon),
                            junctions=junctions,
                        )
                    )

        return results


class OpenSpliceAIPredictor:
    """Adapter wrapping OpenSpliceAI models returning ``(B, 3, L)`` probabilities.

    Channel order is ``[neither, acceptor, donor]`` in canonical
    ``EXONIC_BOUNDARY`` coordinates.
    """

    def __init__(
        self,
        models: Sequence[Any],
        *,
        context_flank: int = 5_000,
        device: str = "cpu",
        batch_size: int = 8,
        model_id: str = "openspliceai",
    ) -> None:
        if len(models) == 0:
            raise ValueError("OpenSpliceAIPredictor requires at least one model.")
        if context_flank < 0:
            raise ValueError(f"context_flank must be >= 0, got {context_flank}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self._models = list(models)
        self._context_flank = context_flank
        self._device = device
        self._batch_size = batch_size
        self._metadata = SpliceMetadata(
            model_id=model_id,
            score_scale=ScoreScale.PROBABILITY,
            conditions=("agnostic",),
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def context_flank(self) -> int:
        return self._context_flank

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        seq_list = _as_bytes_list(seqs)
        _validate_predict_inputs(seq_list, strands)
        if not seq_list:
            return []
        _resolve_conditions(self._metadata.conditions, conditions)

        torch = _require_torch()
        results: list[SplicePrediction] = []
        flank = self._context_flank

        with torch.no_grad():
            for start in range(0, len(seq_list), self._batch_size):
                end = min(start + self._batch_size, len(seq_list))
                encoded = [encode_dna_4ch(s) for s in seq_list[start:end]]
                batch_np, orig_lengths = _pad_batch_right(encoded)
                x_tensor = torch.from_numpy(batch_np).to(
                    device=self._device, dtype=torch.float32
                )

                out_sum: NDArray[np.float32] | None = None
                for model in self._models:
                    pred = model(x_tensor).detach().cpu().numpy().astype(np.float32)
                    if out_sum is None:
                        out_sum = pred.copy()
                    else:
                        out_sum += pred
                assert out_sum is not None
                avg = out_sum / np.float32(len(self._models))
                already_trimmed = (
                    int(avg.shape[-1]) < int(batch_np.shape[-1]) and flank > 0
                )

                for i in range(end - start):
                    lo, hi = _trim_slice(orig_lengths[i], flank)
                    sl = slice(0, hi - lo) if already_trimmed else slice(lo, hi)
                    acceptor = avg[i, 1, sl].copy()[None, :]
                    donor = avg[i, 2, sl].copy()[None, :]
                    results.append(
                        SplicePrediction(
                            metadata=self._metadata,
                            sites=SiteSignals(donor=donor, acceptor=acceptor),
                        )
                    )

        return results


class PangolinPredictor:
    """Adapter wrapping Pangolin models across 4 tissue conditions.

    Emits raw unmasked ``SiteSignals(splice_any=..., donor_usage=...,
    acceptor_usage=...)`` with fresh per-call arrays (zero shared buffers).
    """

    def __init__(
        self,
        models: Sequence[Any],
        *,
        context_flank: int = 5_000,
        device: str = "cpu",
        batch_size: int = 8,
        conditions: tuple[str, ...] = PANGOLIN_CONDITIONS,
        model_id: str = "pangolin",
    ) -> None:
        if len(models) == 0:
            raise ValueError("PangolinPredictor requires at least one model.")
        if context_flank < 0:
            raise ValueError(f"context_flank must be >= 0, got {context_flank}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self._models = list(models)
        self._context_flank = context_flank
        self._device = device
        self._batch_size = batch_size
        self._metadata = SpliceMetadata(
            model_id=model_id,
            score_scale=ScoreScale.PROBABILITY,
            conditions=conditions,
            coord_space="haplotype",
            site_anchor=SiteAnchor.EXONIC_BOUNDARY,
        )

    @property
    def metadata(self) -> SpliceMetadata:
        return self._metadata

    @property
    def context_flank(self) -> int:
        return self._context_flank

    def predict(
        self,
        seqs: Sequence[bytes] | Ragged[np.bytes_],
        strands: NDArray[np.int8],
        *,
        conditions: Sequence[str] | None = None,
    ) -> list[SplicePrediction]:
        seq_list = _as_bytes_list(seqs)
        _validate_predict_inputs(seq_list, strands)
        if not seq_list:
            return []
        selected_conds, cond_indices = _resolve_conditions(
            self._metadata.conditions, conditions
        )
        out_meta = SpliceMetadata(
            model_id=self._metadata.model_id,
            score_scale=self._metadata.score_scale,
            conditions=selected_conds,
            coord_space=self._metadata.coord_space,
            site_anchor=self._metadata.site_anchor,
            assembly=self._metadata.assembly,
            annotation_version=self._metadata.annotation_version,
        )

        torch = _require_torch()
        results: list[SplicePrediction] = []
        flank = self._context_flank
        n_total_cond = len(self._metadata.conditions)

        with torch.no_grad():
            for start in range(0, len(seq_list), self._batch_size):
                end = min(start + self._batch_size, len(seq_list))
                encoded = [encode_dna_4ch(s) for s in seq_list[start:end]]
                batch_np, orig_lengths = _pad_batch_right(encoded)
                x_tensor = torch.from_numpy(batch_np).to(
                    device=self._device, dtype=torch.float32
                )

                out_sum: NDArray[np.float32] | None = None
                for model in self._models:
                    pred = model(x_tensor).detach().cpu().numpy().astype(np.float32)
                    if out_sum is None:
                        out_sum = pred.copy()
                    else:
                        out_sum += pred
                assert out_sum is not None
                avg = out_sum / np.float32(len(self._models))
                n_ch = int(avg.shape[1])
                already_trimmed = (
                    int(avg.shape[-1]) < int(batch_np.shape[-1]) and flank > 0
                )

                if n_ch == n_total_cond:
                    splice_all = avg
                    usage_all: NDArray[np.float32] | None = None
                elif n_ch == 2 * n_total_cond:
                    splice_all = avg[:, 0::2, :]
                    usage_all = avg[:, 1::2, :]
                elif n_ch == 3 * n_total_cond:
                    splice_all = avg[:, 1::3, :]
                    usage_all = avg[:, 2::3, :]
                else:
                    raise ValueError(
                        f"Unexpected Pangolin channel count {n_ch} for "
                        f"{n_total_cond} conditions (expected {n_total_cond}, "
                        f"{2 * n_total_cond}, or {3 * n_total_cond})."
                    )

                for i in range(end - start):
                    lo, hi = _trim_slice(orig_lengths[i], flank)
                    sl = slice(0, hi - lo) if already_trimmed else slice(lo, hi)
                    splice_any = splice_all[i, cond_indices, sl].copy()
                    if usage_all is not None:
                        d_usage = usage_all[i, cond_indices, sl].copy()
                        a_usage = usage_all[i, cond_indices, sl].copy()
                    else:
                        d_usage = None
                        a_usage = None
                    results.append(
                        SplicePrediction(
                            metadata=out_meta,
                            sites=SiteSignals(
                                splice_any=splice_any,
                                donor_usage=d_usage,
                                acceptor_usage=a_usage,
                            ),
                        )
                    )

        return results
