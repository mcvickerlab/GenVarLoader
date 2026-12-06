from pathlib import Path

import numpy as np
import pytest

import genvarloader._gpu._reference as gpu_ref_mod
from genvarloader._dataset._reference import Reference
from genvarloader._fasta_cache import _cache_dir_for
from genvarloader._gpu import GpuReference

CACHE_NAME = "twobit-v1.npz"


@pytest.fixture
def fasta(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    c2 = bytearray(rng.choice(np.frombuffer(b"ACGT", np.uint8), 1000).tobytes())
    c2[400:407] = b"NNNNNNN"  # run in the middle of an ACGT contig
    seqs = {
        "c0": b"N",  # length-1 contig, a run touching the next contig's start run
        "c1": b"NNACGRYKMTANN",  # runs at start/end + IUPAC bytes in the middle
        "c2": bytes(c2),
    }
    assert [len(s) for s in seqs.values()] == [1, 13, 1000]
    fa = tmp_path / "ref.fa"
    with open(fa, "wb") as f:
        for name, s in seqs.items():
            f.write(b">" + name.encode() + b"\n")
            for i in range(0, len(s), 60):
                f.write(s[i : i + 60] + b"\n")
    return fa


@pytest.fixture
def ref(fasta: Path) -> Reference:
    return Reference.from_path(fasta)


def _expected(ref: Reference, c: int, s: int, e: int) -> np.ndarray:
    o_s, o_e = ref.offsets[c], ref.offsets[c + 1]
    out = np.full(max(e - s, 0), ref.pad_char, np.uint8)
    lo, hi = max(s, 0), min(e, o_e - o_s)
    if hi > lo:
        out[lo - s : hi - s] = ref.reference[o_s + lo : o_s + hi]
    return out


def _windows(length: int) -> list[tuple[int, int]]:
    edges = sorted({-5, -1, 0, 1, 2, 3, length - 2, length - 1, length, length + 4})
    wins = [(s, e) for s in edges for e in edges if e >= s]
    wins += [(395, 410), (398, 402), (405, 412), (0, length), (-3, length + 3)]
    return [(s, e) for s, e in wins if e - s <= length + 16]


def test_fetch_matches_reference(ref, device):
    gref = GpuReference.from_reference(ref, device, cache=False)
    for c, name in enumerate(ref.contigs):
        length = int(ref.offsets[c + 1] - ref.offsets[c])
        for s, e in _windows(length):
            got = gref.fetch(c, s, e)
            assert got.device.type == device and str(got.dtype) == "torch.uint8"
            exp = _expected(ref, c, s, e)
            np.testing.assert_array_equal(
                got.cpu().numpy(), exp, err_msg=f"{name}:{s}-{e}"
            )
            if s < e and s <= length:
                # The CPU Reference agrees, including its padding. (It cannot
                # fetch windows starting past the contig end, hence the guard.)
                np.testing.assert_array_equal(
                    ref.fetch(name, s, e).data.view(np.uint8), exp
                )


def test_contig_lengths(ref, device):
    gref = GpuReference.from_reference(ref, device, cache=False)
    np.testing.assert_array_equal(gref.contig_lengths, np.diff(ref.offsets))
    assert gref.pad_char == ord("N")
    assert gref.nbytes > 0


def _assert_same(a: GpuReference, b: GpuReference):
    for attr in ("packed", "ctg_offsets", "runs_start", "runs_end", "runs_byte"):
        x, y = getattr(a, attr), getattr(b, attr)
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x.cpu().numpy(), y.cpu().numpy())


def test_cache_roundtrip(ref, fasta, device, monkeypatch):
    cache_file = _cache_dir_for(fasta) / CACHE_NAME
    assert not cache_file.exists()
    first = GpuReference.from_reference(ref, device, cache=True)
    assert cache_file.exists()

    def _no_pack(*args, **kwargs):
        raise AssertionError("cache hit must not re-pack")

    with monkeypatch.context() as m:
        m.setattr(gpu_ref_mod, "pack_2bit", _no_pack)
        second = GpuReference.from_reference(ref, device, cache=True)
    _assert_same(first, second)

    # A cache whose contig offsets disagree with the reference is rebuilt.
    with np.load(cache_file) as z:
        data = dict(z)
    data["ctg_offsets"] = data["ctg_offsets"] + 1
    np.savez(cache_file, **data)
    calls = []
    real_pack = gpu_ref_mod.pack_2bit

    def _counting_pack(*args, **kwargs):
        calls.append(1)
        return real_pack(*args, **kwargs)

    monkeypatch.setattr(gpu_ref_mod, "pack_2bit", _counting_pack)
    third = GpuReference.from_reference(ref, device, cache=True)
    assert calls == [1]
    _assert_same(first, third)
    with np.load(cache_file) as z:
        np.testing.assert_array_equal(z["ctg_offsets"], ref.offsets)

    # A corrupt cache file is rebuilt, not raised.
    cache_file.write_bytes(b"not an npz")
    fourth = GpuReference.from_reference(ref, device, cache=True)
    assert calls == [1, 1]
    _assert_same(first, fourth)


def test_cpu_device_requires_interpreter(ref, monkeypatch):
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    with pytest.raises(ValueError, match="TRITON_INTERPRET"):
        GpuReference.from_reference(ref, "cpu")


def test_fetch_without_runs(tmp_path, device):
    """A pure-ACGT reference has an empty run table; kernels must still work."""
    fa = tmp_path / "acgt.fa"
    fa.write_bytes(b">c0\nACGTTGCAA\n")
    ref = Reference.from_path(fa)
    gref = GpuReference.from_reference(ref, device, cache=False)
    assert gref.runs_start.numel() == 0
    np.testing.assert_array_equal(
        gref.fetch(0, -2, 11).cpu().numpy(), _expected(ref, 0, -2, 11)
    )
