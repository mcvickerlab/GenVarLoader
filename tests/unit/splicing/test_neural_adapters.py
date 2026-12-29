from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from genvarloader._splicing._ir import ScoreScale, SiteAnchor
from genvarloader._splicing._protocols import SplicePredictor


def test_import_neural_adapters_is_lazy_without_torch() -> None:
    code = (
        "import ast, pathlib, sys\n"
        "banned = {'torch', 'spliceai2', 'openspliceai', 'pangolin', 'gr_oracle', 'maxentpy', 'zarr'}\n"
        "for rel in (\n"
        "    'python/genvarloader/_splicing/adapters/__init__.py',\n"
        "    'python/genvarloader/_splicing/adapters/_neural.py',\n"
        "):\n"
        "    tree = ast.parse(pathlib.Path(rel).read_text())\n"
        "    for node in tree.body:\n"
        "        if isinstance(node, ast.Import):\n"
        "            for alias in node.names:\n"
        "                root = alias.name.split('.')[0]\n"
        "                assert root not in banned, f'{rel} eagerly imports {alias.name}'\n"
        "        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:\n"
        "            root = node.module.split('.')[0]\n"
        "            assert root not in banned, f'{rel} eagerly imports {node.module}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_neural_adapter_runtime_requires_torch_without_crashing_on_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from genvarloader._splicing.adapters import OpenSpliceAIPredictor

    pred = OpenSpliceAIPredictor([_MockOpenSpliceAIModel(flank=1)], context_flank=1)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="torch"):
        pred.predict([b"ACGT"], np.array([1], dtype=np.int8))


@dataclass
class _MockSpliceModelOutput:
    site_logits: torch.Tensor
    donor_ssu: torch.Tensor | None = None
    acceptor_ssu: torch.Tensor | None = None
    boundary_efficiency: torch.Tensor | None = None
    donor_pos: torch.Tensor | None = None
    acceptor_pos: torch.Tensor | None = None
    valid_pair_mask: torch.Tensor | None = None
    pair_logits: torch.Tensor | None = None
    dag_mu_intron: torch.Tensor | None = None


class _MockGeneRegModel:
    def __init__(self, flank: int = 2) -> None:
        self.flank = flank
        self.last_x: torch.Tensor | None = None

    def __call__(self, x: torch.Tensor) -> _MockSpliceModelOutput:
        self.last_x = x.detach().clone()
        bsz, _ch, length = x.shape
        site_logits = torch.full((bsz, 5, length), -5.0, dtype=torch.float32)
        # Put sense + donor at local offset 1 (full idx flank+1) and acceptor at local 5 (full idx flank+5)
        site_logits[:, 1, self.flank + 1] = 4.0  # D+
        site_logits[:, 2, self.flank + 5] = 3.5  # A+
        # Put sense - donor at local offset 2 and acceptor at local 6
        site_logits[:, 3, self.flank + 2] = 2.5  # D-
        site_logits[:, 4, self.flank + 6] = 2.0  # A-

        donor_ssu = torch.full((bsz, length), 0.1, dtype=torch.float32)
        donor_ssu[:, self.flank + 1] = 0.85
        acceptor_ssu = torch.full((bsz, length), 0.2, dtype=torch.float32)
        acceptor_ssu[:, self.flank + 5] = 0.9
        boundary_efficiency = torch.full((bsz, length), 0.05, dtype=torch.float32)
        boundary_efficiency[:, self.flank + 1] = 0.4

        donor_pos = torch.tensor(
            [[self.flank + 1, self.flank + 3]] * bsz, dtype=torch.int64
        )
        acceptor_pos = torch.tensor(
            [[self.flank + 5, self.flank + 6]] * bsz, dtype=torch.int64
        )
        valid_pair_mask = torch.tensor(
            [[[True, False], [False, True]]] * bsz, dtype=torch.bool
        )
        pair_logits = torch.tensor(
            [[[2.5, -9.0], [-9.0, 1.2]]] * bsz, dtype=torch.float32
        )
        dag_mu_intron = torch.tensor(
            [[[0.8, 0.0], [0.0, 0.3]]] * bsz, dtype=torch.float32
        )

        return _MockSpliceModelOutput(
            site_logits=site_logits,
            donor_ssu=donor_ssu,
            acceptor_ssu=acceptor_ssu,
            boundary_efficiency=boundary_efficiency,
            donor_pos=donor_pos,
            acceptor_pos=acceptor_pos,
            valid_pair_mask=valid_pair_mask,
            pair_logits=pair_logits,
            dag_mu_intron=dag_mu_intron,
        )


def test_genereg_adapter_emits_sites_and_junctions() -> None:
    from genvarloader._splicing.adapters import GeneRegSplicePredictor

    model = _MockGeneRegModel(flank=2)
    pred = GeneRegSplicePredictor(model, context_flank=2, batch_size=2)
    assert isinstance(pred, SplicePredictor)
    assert pred.context_flank == 2
    assert pred.metadata.score_scale is ScoreScale.LOGIT
    assert pred.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY

    # L_tx = 8, total = 2 + 8 + 2 = 12
    seqs = [b"ACgtNRacGTac", b"ACGTACGTACGT"]
    strands = np.array([1, -1], dtype=np.int8)
    out = pred.predict(seqs, strands)
    assert len(out) == 2

    # Check one-hot encoding handled lowercase and N/IUPAC -> zeros
    assert model.last_x is not None
    # pos 2 is 'g' -> ch 2; pos 4 is 'N' -> all zeros; pos 5 is 'R' -> all zeros
    assert torch.allclose(model.last_x[0, :, 2], torch.tensor([0.0, 0.0, 1.0, 0.0]))
    assert torch.allclose(model.last_x[0, :, 4], torch.zeros(4))
    assert torch.allclose(model.last_x[0, :, 5], torch.zeros(4))

    p0 = out[0]
    assert p0.sites is not None
    assert p0.sites.donor is not None and p0.sites.acceptor is not None
    assert p0.sites.donor.shape == (1, 8)
    assert p0.sites.donor[0, 1] == pytest.approx(4.0)
    assert p0.sites.acceptor[0, 5] == pytest.approx(3.5)
    assert p0.sites.donor_usage is not None
    assert p0.sites.donor_usage[0, 1] == pytest.approx(0.85)
    assert p0.sites.acceptor_usage is not None
    assert p0.sites.acceptor_usage[0, 5] == pytest.approx(0.9)
    assert p0.sites.intron_retention is not None
    assert p0.sites.intron_retention[0, 1] == pytest.approx(0.4)

    assert p0.junctions is not None
    # Exonic donor d=1 -> intron_start=2; exonic acceptor a=5 -> intron_end=5
    np.testing.assert_array_equal(
        p0.junctions.intron_starts, np.array([2, 4], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        p0.junctions.intron_ends, np.array([5, 6], dtype=np.int32)
    )
    np.testing.assert_allclose(
        p0.junctions.scores, np.array([[2.5, 1.2]], dtype=np.float32)
    )

    # Minus-strand item is already 5'->3' sense, so it still extracts D+ / A+
    p1 = out[1]
    assert p1.sites is not None
    assert p1.sites.donor is not None and p1.sites.acceptor is not None
    assert p1.sites.donor[0, 1] == pytest.approx(4.0)
    assert p1.sites.acceptor[0, 5] == pytest.approx(3.5)

    # DAG marginals switch: probabilities are converted to logits so ScoreScale.LOGIT stays accurate
    pred_dag = GeneRegSplicePredictor(model, context_flank=2, use_dag_marginals=True)
    out_dag = pred_dag.predict([seqs[0]], np.array([1], dtype=np.int8))
    assert out_dag[0].junctions is not None
    expected_logits = np.log(
        np.array([0.8, 0.3], dtype=np.float32)
        / (1.0 - np.array([0.8, 0.3], dtype=np.float32))
    )[None, :]
    np.testing.assert_allclose(out_dag[0].junctions.scores, expected_logits, atol=1e-6)


class _MockSpliceAI2Model:
    def __init__(self, flank: int = 4) -> None:
        self.flank = flank
        self.seen_lengths: list[int] = []
        self.last_x: torch.Tensor | None = None

    def forward_1d(self, x: torch.Tensor) -> torch.Tensor:
        self.last_x = x.detach().clone()
        bsz, ch, length = x.shape
        assert ch == 14
        self.seen_lengths.append(length)
        out = torch.full((bsz, 2, length), -10.0, dtype=torch.float32)
        # Intronic donor at local 3 (full flank+3), intronic acceptor at local 7 (full flank+7)
        out[:, 0, self.flank + 3] = 3.0
        out[:, 1, self.flank + 7] = 4.0
        return out

    def forward_2d(
        self,
        x: torch.Tensor,
        donor_idxs: torch.Tensor,
        acceptor_idxs: torch.Tensor,
    ) -> torch.Tensor:
        return torch.full(
            (donor_idxs.shape[0], acceptor_idxs.shape[0]), 1.5, dtype=torch.float32
        )


def test_spliceai2_adapter_pads_trims_and_converts_anchor() -> None:
    from genvarloader._splicing.adapters import SpliceAI2Predictor

    flank = 4
    model = _MockSpliceAI2Model(flank=flank)
    pred = SpliceAI2Predictor(
        [model],
        context_flank=flank,
        site_prob_cutoff=0.5,
        batch_size=2,
    )
    assert isinstance(pred, SplicePredictor)
    assert pred.context_flank == flank
    assert pred.metadata.score_scale is ScoreScale.LOGIT
    assert pred.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY
    assert pred.metadata.assembly == "GRCh38"

    # L_tx = 11, full = 4 + 11 + 4 = 19 (not multiple of 16 -> padded to 32)
    seq_plus = b"acgt" + b"ACGTNRYacgt" + b"tgca"
    seq_minus = b"ACGT" + b"ACGTACGTACG" + b"TGCA"
    out = pred.predict([seq_plus, seq_minus], np.array([1, -1], dtype=np.int8))
    assert len(out) == 2
    assert model.seen_lengths == [32]

    # 14-channel encoding: lowercase 'a' at 4+7=11 -> ch0=1; 'N','R','Y' at 4+4..4+6 -> all zeros
    assert model.last_x is not None
    assert model.last_x.shape == (2, 14, 32)
    assert torch.allclose(
        model.last_x[0, :4, 4 + 7], torch.tensor([1.0, 0.0, 0.0, 0.0])
    )
    assert torch.allclose(model.last_x[0, :, 4 + 4], torch.zeros(14))
    assert torch.allclose(model.last_x[0, :, 4 + 5], torch.zeros(14))
    assert torch.allclose(model.last_x[0, :, 4 + 6], torch.zeros(14))

    # Review Focus #1: INTRONIC_BOUNDARY -> EXONIC_BOUNDARY
    # On + strand: donor 3 -> 2, acceptor 7 -> 8
    p_plus = out[0]
    assert p_plus.sites is not None
    assert p_plus.sites.donor is not None and p_plus.sites.acceptor is not None
    assert p_plus.sites.donor.shape == (1, 11)
    assert p_plus.sites.donor[0, 2] == pytest.approx(3.0)
    assert p_plus.sites.acceptor[0, 8] == pytest.approx(4.0)
    assert p_plus.junctions is not None
    np.testing.assert_array_equal(
        p_plus.junctions.intron_starts, np.array([3], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        p_plus.junctions.intron_ends, np.array([8], dtype=np.int32)
    )
    # out_tx = out_ss[d] + out_2d + out_ss[a] = 3.0 + 1.5 + 4.0 = 8.5
    np.testing.assert_allclose(
        p_plus.junctions.scores, np.array([[8.5]], dtype=np.float32)
    )

    # Minus-strand item is already 5'->3' sense: same d-1, a+1 and [3, 8) intron
    p_minus = out[1]
    assert p_minus.sites is not None
    assert p_minus.sites.donor is not None and p_minus.sites.acceptor is not None
    assert p_minus.sites.donor[0, 2] == pytest.approx(3.0)
    assert p_minus.sites.acceptor[0, 8] == pytest.approx(4.0)
    assert p_minus.junctions is not None
    np.testing.assert_array_equal(
        p_minus.junctions.intron_starts, np.array([3], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        p_minus.junctions.intron_ends, np.array([8], dtype=np.int32)
    )
    np.testing.assert_allclose(
        p_minus.junctions.scores, np.array([[8.5]], dtype=np.float32)
    )


class _MockOpenSpliceAIModel:
    def __init__(self, flank: int = 3) -> None:
        self.flank = flank
        self.last_x: torch.Tensor | None = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.last_x = x.detach().clone()
        bsz, ch, length = x.shape
        assert ch == 4
        out = torch.zeros((bsz, 3, length), dtype=torch.float32)
        out[:, 0, :] = 0.9  # neither
        out[:, 1, self.flank + 4] = 0.75  # acceptor
        out[:, 2, self.flank + 1] = 0.85  # donor
        return out


def test_openspliceai_adapter_extracts_channels() -> None:
    from genvarloader._splicing.adapters import OpenSpliceAIPredictor

    model = _MockOpenSpliceAIModel(flank=3)
    pred = OpenSpliceAIPredictor([model], context_flank=3, batch_size=4)
    assert isinstance(pred, SplicePredictor)
    assert pred.metadata.score_scale is ScoreScale.PROBABILITY
    assert pred.metadata.site_anchor is SiteAnchor.EXONIC_BOUNDARY

    # L_tx = 6, full = 12
    out = pred.predict([b"acgTNkacgtGC"], np.array([1], dtype=np.int8))
    assert len(out) == 1
    assert model.last_x is not None
    assert torch.allclose(model.last_x[0, :, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(model.last_x[0, :, 4], torch.zeros(4))
    assert torch.allclose(model.last_x[0, :, 5], torch.zeros(4))

    p = out[0]
    assert p.sites is not None
    assert p.sites.donor is not None and p.sites.acceptor is not None
    assert p.sites.donor.shape == (1, 6)
    assert p.sites.donor[0, 1] == pytest.approx(0.85)
    assert p.sites.acceptor[0, 4] == pytest.approx(0.75)


class _MockPangolinModel:
    def __init__(self, flank: int = 2) -> None:
        self.flank = flank
        self.call_count = 0
        self.last_x: torch.Tensor | None = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.call_count += 1
        self.last_x = x.detach().clone()
        bsz, ch, length = x.shape
        assert ch == 4
        # (B, 8, L): 4 tissues * (p_splice, usage)
        out = torch.zeros((bsz, 8, length), dtype=torch.float32)
        base = float(self.call_count) * 0.1
        for t in range(4):
            out[:, 2 * t, self.flank + t] = base + 0.05 * (t + 1)
            out[:, 2 * t + 1, self.flank + t] = 0.5 + 0.05 * t
        return out


def test_pangolin_adapter_preserves_conditions_and_no_shared_buffer() -> None:
    from genvarloader._splicing.adapters import PangolinPredictor

    model = _MockPangolinModel(flank=2)
    pred = PangolinPredictor([model], context_flank=2, batch_size=2)
    assert isinstance(pred, SplicePredictor)
    assert pred.metadata.conditions == ("heart", "liver", "brain", "testis")
    assert pred.metadata.score_scale is ScoreScale.PROBABILITY

    seq = b"acgtnwac"  # L_tx = 4, full = 8
    out1 = pred.predict([seq], np.array([1], dtype=np.int8))
    out2 = pred.predict([seq], np.array([1], dtype=np.int8))

    assert model.last_x is not None
    assert torch.allclose(model.last_x[0, :, 4], torch.zeros(4))
    assert torch.allclose(model.last_x[0, :, 5], torch.zeros(4))

    s1 = out1[0].sites
    s2 = out2[0].sites
    assert s1 is not None and s2 is not None
    assert s1.splice_any is not None and s2.splice_any is not None
    assert s1.splice_any.shape == (4, 4)
    assert s1.donor_usage is not None and s1.acceptor_usage is not None

    # Mutating out1 must not affect out2
    snap2 = s2.splice_any.copy()
    s1.splice_any[:] = -999.0
    np.testing.assert_array_equal(s2.splice_any, snap2)
    assert not np.shares_memory(s1.splice_any, s2.splice_any)

    # Condition filtering
    out_sub = pred.predict(
        [seq], np.array([1], dtype=np.int8), conditions=["brain", "heart"]
    )
    assert out_sub[0].metadata.conditions == ("brain", "heart")
    assert out_sub[0].sites is not None
    assert out_sub[0].sites.splice_any is not None
    assert out_sub[0].sites.splice_any.shape == (2, 4)


def test_adapters_reject_empty_model_list_and_bad_conditions() -> None:
    from genvarloader._splicing.adapters import (
        OpenSpliceAIPredictor,
        PangolinPredictor,
        SpliceAI2Predictor,
    )

    with pytest.raises(ValueError, match="at least one model"):
        SpliceAI2Predictor([])
    with pytest.raises(ValueError, match="at least one model"):
        OpenSpliceAIPredictor([])
    with pytest.raises(ValueError, match="at least one model"):
        PangolinPredictor([])

    pred = PangolinPredictor([_MockPangolinModel(flank=1)], context_flank=1)
    with pytest.raises(ValueError, match="unknown"):
        pred.predict([b"ACGT"], np.array([1], dtype=np.int8), conditions=["kidney"])


def test_spliceai2_from_checkpoints_missing_dep_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from genvarloader._splicing.adapters import SpliceAI2Predictor

    monkeypatch.setitem(sys.modules, "spliceai2", None)
    monkeypatch.setitem(sys.modules, "spliceai2.model", None)
    with pytest.raises(ImportError, match="spliceai2"):
        SpliceAI2Predictor.from_checkpoints(["/nonexistent/ckpt"])
