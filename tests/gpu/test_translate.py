"""``translate_on_device`` must be byte-identical to ``seqpro.AA.translate``."""

import numpy as np
import pytest
import torch

from genvarloader import translate_on_device
from genvarloader._gpu._translate import _codon_lut


def _oracle(rows: list[bytes], truncate_stop: bool) -> list[bytes]:
    import seqpro as sp
    from seqpro.rag import Ragged

    trimmed = [r[: len(r) - len(r) % 3] for r in rows]
    data = np.frombuffer(b"".join(trimmed), "S1")
    lengths = np.array([len(r) for r in trimmed], np.int64)
    aa = sp.AA.translate(
        Ragged.from_lengths(data, lengths), truncate_stop=truncate_stop, unknown="X"
    )
    return [bytes(np.asarray(aa[i]).tobytes()) for i in range(len(rows))]


def _run(
    rows: list[bytes], device: str, truncate_stop: bool = False
) -> tuple[list[bytes], torch.Tensor]:
    data = np.frombuffer(b"".join(rows), np.uint8).copy()
    offsets = np.zeros(len(rows) + 1, np.int64)
    offsets[1:] = np.cumsum([len(r) for r in rows])
    seqs = torch.from_numpy(data).to(device)
    offs = torch.from_numpy(offsets).to(device)
    aa, aa_offsets = translate_on_device(seqs, offs, truncate_stop=truncate_stop)
    assert aa.dtype == torch.uint8 and aa_offsets.dtype == torch.int64
    assert aa.device.type == seqs.device.type
    assert aa_offsets.device.type == seqs.device.type
    assert aa_offsets.shape == (len(rows) + 1,)
    aa_np = aa.cpu().numpy()
    ao = aa_offsets.cpu().numpy()
    assert ao[0] == 0 and (np.diff(ao) >= 0).all() and ao[-1] == aa_np.size
    out = [aa_np[ao[i] : ao[i + 1]].tobytes() for i in range(len(rows))]
    return out, aa_offsets


def _random_rows(rng: np.random.Generator, n: int, max_len: int) -> list[bytes]:
    alphabet = np.frombuffer(b"ACGTacgtNR-", np.uint8)
    # Mostly ACGT so most codons are real, with some IUPAC/gap bytes mixed in.
    p = np.array([0.2, 0.2, 0.2, 0.2, 0.035, 0.035, 0.035, 0.035, 0.02, 0.02, 0.02])
    lengths = rng.integers(0, max_len + 1, n)
    return [rng.choice(alphabet, int(n_), p=p).tobytes() for n_ in lengths]


@pytest.mark.parametrize("truncate_stop", [False, True])
def test_translate_matches_seqpro_random(device, truncate_stop):
    rng = np.random.default_rng(0)
    rows = _random_rows(rng, 500, 40)
    assert {len(r) % 3 for r in rows} == {0, 1, 2}
    out, _ = _run(rows, device, truncate_stop)
    assert out == _oracle(rows, truncate_stop)


def test_translate_truncate_stop(device):
    rows = [b"ATGTAAATG", b"TAGCCC", b"ATGCCC", b"", b"AT"]
    out, _ = _run(rows, device, truncate_stop=True)
    assert out == [b"M*", b"*", b"MP", b"", b""]
    assert out == _oracle(rows, True)


def test_translate_case_and_unknown(device):
    rows = [b"atgTaA", b"ATN", b"aTr", b"A-G", b"GGG"]
    out, _ = _run(rows, device)
    assert out == [b"M*", b"X", b"X", b"X", b"G"]


def test_translate_short_and_empty_rows(device):
    rows = [b"", b"A", b"AC", b"ACG", b"", b"AC"]
    out, aa_offsets = _run(rows, device)
    assert out == [b"", b"", b"", b"T", b"", b""]
    assert aa_offsets.tolist() == [0, 0, 0, 0, 1, 1, 1]

    for ts in (False, True):
        seqs = torch.zeros(0, dtype=torch.uint8, device=device)
        offs = torch.zeros(1, dtype=torch.int64, device=device)
        aa, aa_offsets = translate_on_device(seqs, offs, truncate_stop=ts)
        assert aa.numel() == 0
        assert aa_offsets.tolist() == [0]


@pytest.mark.parametrize("truncate_stop", [False, True])
def test_translate_long_row_boundaries(device, truncate_stop):
    rng = np.random.default_rng(1)
    long = rng.choice(np.frombuffer(b"ACGT", np.uint8), 10_000).tobytes()
    alphabet = np.frombuffer(b"ACGTacgtN", np.uint8)
    rows = [long] + [rng.choice(alphabet, 7).tobytes() for _ in range(1000)]
    out, _ = _run(rows, device, truncate_stop)
    assert out == _oracle(rows, truncate_stop)


def test_translate_offsets_not_starting_at_zero(device):
    # offsets may index a sub-range of a larger buffer
    buf = b"GGGATGAAATAG"
    seqs = torch.from_numpy(np.frombuffer(buf, np.uint8).copy()).to(device)
    offs = torch.tensor([3, 9, 12], dtype=torch.int64, device=device)
    aa, aa_offsets = translate_on_device(seqs, offs)
    assert aa.cpu().numpy().tobytes() == b"MK*"
    assert aa_offsets.tolist() == [0, 2, 3]


def test_codon_lut_standard_table():
    lut = _codon_lut("cpu")
    assert lut.dtype == torch.uint8 and lut.shape == (64,)
    assert lut[16 * 3 + 4 * 0 + 0] == ord("*")  # TAA
    assert lut[0] == ord("K")  # AAA
    assert lut[16 * 0 + 4 * 3 + 2] == ord("M")  # ATG
    assert lut[16 * 3 + 4 * 2 + 0] == ord("*")  # TGA
    assert lut[16 * 3 + 4 * 0 + 2] == ord("*")  # TAG


def test_cpu_device_requires_interpreter(monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    seqs = torch.frombuffer(bytearray(b"ATGAAA"), dtype=torch.uint8)
    offs = torch.tensor([0, 6], dtype=torch.int64)
    with pytest.raises(ValueError, match="TRITON_INTERPRET"):
        translate_on_device(seqs, offs)
