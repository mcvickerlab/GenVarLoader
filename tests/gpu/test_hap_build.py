"""``build_haplotypes``: device-gathered haplotypes vs the CPU segment executor.

The oracle is ``execute_segments_cpu`` on random, valid segment plans over the
``ref`` fixture, followed by a host-side reverse complement (gvl's ``_COMP``) of
the ``rc`` rows. Device bytes must be identical.
"""

import pickle

import numpy as np
import pytest
import torch

import genvarloader as gvl
from genvarloader._gpu import GpuReference
from genvarloader._gpu._hap_build import build_haplotypes
from genvarloader._gpu._hap_exec import (
    SEG_ALT,
    SEG_PAD,
    SEG_REF,
    execute_segments_cpu,
)
from genvarloader._gpu._hap_payload import DeviceHaps, HapPayload
from genvarloader._ragged import _COMP
from tests.dataset import test_svar3_dataset as _fx

src = _fx.src
stores = _fx.stores
written = _fx.written

_ALT_ALPHABET = np.frombuffer(b"ACGTACGTNacgtRYK", np.uint8)
_LONG_ROW = 20_000


def _random_plan(ref, rng, n_rows: int, long_row: bool = False) -> dict:
    """A valid segment plan over ``ref``: every row's segments tile it exactly."""
    ctg_len = np.diff(ref.offsets)
    seg_out, seg_len, seg_kind, seg_src = [], [], [], []
    rso, row_len, alt_pool = [0], [], []
    n_alt = 0
    long_at = int(rng.integers(n_rows)) if long_row and n_rows else -1
    for r in range(n_rows):
        if r == long_at:
            target = _LONG_ROW + int(rng.integers(0, 50))
            n_seg = None
        else:
            target = None
            n_seg = int(rng.choice([0, 0, 1, 2, 3, 5, 8]))
        pos = 0
        k = 0
        while (target is not None and pos < target) or (
            target is None and k < (n_seg or 0)
        ):
            kind = int(rng.choice([SEG_REF, SEG_REF, SEG_ALT, SEG_PAD]))
            hi = 600 if target is not None else 40
            length = int(rng.integers(0 if rng.random() < 0.05 else 1, hi))
            if target is not None:
                length = min(length, target - pos)
            if kind == SEG_REF:
                c = int(rng.integers(len(ctg_len)))
                length = min(length, int(ctg_len[c]))
                p = int(rng.integers(0, int(ctg_len[c]) - length + 1))
                src = int(ref.offsets[c]) + p
            elif kind == SEG_ALT:
                alt_pool.append(rng.choice(_ALT_ALPHABET, length).astype(np.uint8))
                src = n_alt
                n_alt += length
            else:
                src = 0
            seg_out.append(pos)
            seg_len.append(length)
            seg_kind.append(kind)
            seg_src.append(src)
            pos += length
            k += 1
        rso.append(len(seg_out))
        row_len.append(pos)
    return {
        "seg_out": np.array(seg_out, np.int64),
        "seg_len": np.array(seg_len, np.int32),
        "seg_kind": np.array(seg_kind, np.uint8),
        "seg_src": np.array(seg_src, np.int64),
        "row_seg_offsets": np.array(rso, np.int64),
        "row_len": np.array(row_len, np.int64),
        "alt_pool": np.concatenate(alt_pool) if alt_pool else np.zeros(0, np.uint8),
    }


def _oracle(plan, ref, rc, pad_char):
    data, off = execute_segments_cpu(
        plan, ref.reference.view(np.uint8), ref.offsets, pad_char
    )
    data = data.copy()
    for r in np.flatnonzero(rc):
        s, e = off[r], off[r + 1]
        data[s:e] = _COMP[data[s:e][::-1]]
    return data, off


def _payload(plan, ref, rc, shape=None, **kw) -> HapPayload:
    n = len(plan["row_len"])
    return HapPayload.from_plan(
        plan,
        rc=rc,
        shape=(n,) if shape is None else shape,
        contig_lengths=np.diff(ref.offsets),
        pad_char=ref.pad_char,
        **kw,
    )


def test_gpu_reference_offsets_match_reference(ref, device):
    """Ruling 2: REF ``seg_src`` is in ``Reference.offsets`` coordinates, which must be
    exactly the coordinates ``GpuReference`` decodes (no translation needed)."""
    gref = GpuReference.from_reference(ref, device, cache=False)
    np.testing.assert_array_equal(
        gref.ctg_offsets.cpu().numpy(), np.asarray(ref.offsets, np.int64)
    )


def _check_gather_random(ref, device, n_iter):
    gref = GpuReference.from_reference(ref, device, cache=False)
    rng = np.random.default_rng(0)
    n_long = 0
    for t in range(n_iter):
        long_row = t % 20 == 7
        n_rows = int(rng.integers(0, 12))
        if long_row:
            n_rows = max(n_rows, 1)
        plan = _random_plan(ref, rng, n_rows, long_row)
        n_long += int((plan["row_len"] >= _LONG_ROW).any())
        rc = rng.random(n_rows) < 0.5
        exp, exp_off = _oracle(plan, ref, rc, ref.pad_char)
        out = build_haplotypes(_payload(plan, ref, rc), gref)
        assert isinstance(out, DeviceHaps)
        assert out.data.device.type == device and out.data.dtype == torch.uint8
        assert out.shape == (n_rows,)
        assert out.offsets is not None
        np.testing.assert_array_equal(out.offsets.cpu().numpy(), exp_off)
        np.testing.assert_array_equal(out.data.cpu().numpy(), exp, err_msg=f"{t=}")
    assert n_long >= 5


def test_gather_matches_cpu_executor_random(ref, device):
    _check_gather_random(ref, device, 100)


@pytest.mark.slow
def test_gather_matches_cpu_executor_random_many(ref, device):
    _check_gather_random(ref, device, 300)


def test_fixed_length_shape(ref, device):
    gref = GpuReference.from_reference(ref, device, cache=False)
    rng = np.random.default_rng(1)
    plan = _random_plan(ref, rng, 6)
    # Make every row exactly 50 bytes: one PAD segment tops each row up.
    plan = _pad_rows_to(plan, 50)
    rc = rng.random(6) < 0.5
    exp, _ = _oracle(plan, ref, rc, ref.pad_char)
    out = build_haplotypes(_payload(plan, ref, rc, (3, 2), fixed_length=50), gref)
    assert tuple(out.data.shape) == (3, 2, 50)
    assert out.offsets is None
    assert out.shape == (3, 2)
    np.testing.assert_array_equal(out.data.cpu().numpy().reshape(-1), exp)


def test_empty_payload(ref, device):
    gref = GpuReference.from_reference(ref, device, cache=False)
    plan = _random_plan(ref, np.random.default_rng(2), 0)
    out = build_haplotypes(_payload(plan, ref, np.zeros(0, np.bool_)), gref)
    assert out.data.numel() == 0
    assert out.offsets is not None and out.offsets.tolist() == [0]


@pytest.mark.parametrize("lut_dtype", [np.uint8, np.int32])
def test_token_lut_applied(ref, device, lut_dtype):
    gref = GpuReference.from_reference(ref, device, cache=False)
    rng = np.random.default_rng(3)
    plan = _random_plan(ref, rng, 10)
    rc = rng.random(10) < 0.5
    lut = rng.permutation(256).astype(lut_dtype)
    if lut_dtype == np.uint8:
        lut = rng.integers(0, 256, 256).astype(np.uint8)
    exp, _ = _oracle(plan, ref, rc, ref.pad_char)
    out = build_haplotypes(_payload(plan, ref, rc, token_lut=lut), gref)
    exp_dtype = torch.uint8 if lut_dtype == np.uint8 else torch.int32
    assert out.data.dtype == exp_dtype
    np.testing.assert_array_equal(out.data.cpu().numpy(), lut[exp])


def test_spliced_group_offsets(ref, device):
    """With ``group_offsets``, ``DeviceHaps.offsets`` are the per-group offsets."""
    gref = GpuReference.from_reference(ref, device, cache=False)
    rng = np.random.default_rng(4)
    plan = _random_plan(ref, rng, 7)
    rc = rng.random(7) < 0.5
    exp, off = _oracle(plan, ref, rc, ref.pad_char)
    groups = off[[0, 2, 2, 5, 7]]
    out = build_haplotypes(_payload(plan, ref, rc, (2, 2), group_offsets=groups), gref)
    np.testing.assert_array_equal(out.offsets.cpu().numpy(), groups)
    np.testing.assert_array_equal(out.data.cpu().numpy(), exp)


def test_wrong_reference_raises(ref, device, tmp_path):
    fa = tmp_path / "other.fa"
    fa.write_bytes(b">c0\nACGTACGT\n")
    other = GpuReference.from_reference(
        gvl.Reference.from_path(fa), device, cache=False
    )
    plan = _random_plan(ref, np.random.default_rng(5), 3)
    with pytest.raises(ValueError, match="contig lengths"):
        build_haplotypes(_payload(plan, ref, np.zeros(3, np.bool_)), other)


def test_payload_pickles(ref):
    rng = np.random.default_rng(6)
    plan = _random_plan(ref, rng, 8)
    p = _payload(
        plan,
        ref,
        rng.random(8) < 0.5,
        (4, 2),
        token_lut=np.arange(256, dtype=np.int32),
    )
    q = pickle.loads(pickle.dumps(p))
    assert q.shape == p.shape and q.pad_char == p.pad_char
    assert q.fixed_length == p.fixed_length and q.group_offsets is None
    for name in (
        "seg_out",
        "seg_len",
        "seg_kind",
        "seg_src",
        "row_seg_offsets",
        "alt_pool",
        "row_offsets",
        "rc",
        "token_lut",
        "contig_lengths",
    ):
        np.testing.assert_array_equal(getattr(q, name), getattr(p, name), name)


def test_payload_shape_ops(ref):
    rng = np.random.default_rng(7)
    plan = _random_plan(ref, rng, 6)
    p = _payload(plan, ref, np.zeros(6, np.bool_), (3, 2))
    assert p.reshape((6,)).shape == (6,)
    assert p.reshape((1, 3, 2)).squeeze(0).shape == (3, 2)
    assert p.reshape((1, 3, 2)).squeeze().shape == (3, 2)
    with pytest.raises(ValueError):
        p.reshape((4,))
    # One mask entry per instance, broadcast across the inner axis; rc is XOR-ed.
    q = p.reverse_masked(np.array([True, False, True]))
    np.testing.assert_array_equal(q.rc, [1, 1, 0, 0, 1, 1])
    np.testing.assert_array_equal(q.reverse_masked(np.ones(6, np.bool_)).rc, ~q.rc)
    np.testing.assert_array_equal(p.rc, np.zeros(6, np.bool_))  # p unchanged


def test_payload_to_device_matches_build(ref, device):
    gref = GpuReference.from_reference(ref, device, cache=False)
    rng = np.random.default_rng(8)
    plan = _random_plan(ref, rng, 5)
    p = _payload(plan, ref, rng.random(5) < 0.5)
    a, b = p.to_device(gref), gvl.build_haplotypes(p, gref)
    assert torch.equal(a.data, b.data) and torch.equal(a.offsets, b.offsets)


def test_payload_rejects_bad_plans(ref):
    rng = np.random.default_rng(9)
    plan = _random_plan(ref, rng, 4)
    plan = _pad_rows_to(plan, 30)
    rc = np.zeros(4, np.bool_)
    with pytest.raises(ValueError):
        _payload(plan, ref, rc, (3,))  # rows != prod(shape)
    with pytest.raises(ValueError):
        _payload(plan, ref, rc[:3])  # rc length
    with pytest.raises(ValueError):
        _payload(plan, ref, rc, fixed_length=31)
    bad = dict(plan, row_len=plan["row_len"] + 1)
    with pytest.raises(ValueError, match="tile"):
        _payload(bad, ref, rc)
    bad = dict(plan, seg_src=np.where(plan["seg_kind"] == SEG_REF, 10**9, 0))
    with pytest.raises(ValueError, match="outside"):
        _payload(bad, ref, rc)


def _pad_rows_to(plan: dict, length: int) -> dict:
    """Truncate or PAD-extend every row of ``plan`` to exactly ``length`` bytes."""
    rso, row_len = plan["row_seg_offsets"], plan["row_len"]
    keep_rows = []
    out = {k: [] for k in ("seg_out", "seg_len", "seg_kind", "seg_src")}
    new_rso = [0]
    for r in range(len(row_len)):
        pos = 0
        for s in range(rso[r], rso[r + 1]):
            take = min(int(plan["seg_len"][s]), length - pos)
            if take <= 0:
                break
            out["seg_out"].append(pos)
            out["seg_len"].append(take)
            out["seg_kind"].append(plan["seg_kind"][s])
            out["seg_src"].append(plan["seg_src"][s])
            pos += take
        if pos < length:
            out["seg_out"].append(pos)
            out["seg_len"].append(length - pos)
            out["seg_kind"].append(SEG_PAD)
            out["seg_src"].append(0)
        new_rso.append(len(out["seg_out"]))
        keep_rows.append(length)
    return {
        "seg_out": np.array(out["seg_out"], np.int64),
        "seg_len": np.array(out["seg_len"], np.int32),
        "seg_kind": np.array(out["seg_kind"], np.uint8),
        "seg_src": np.array(out["seg_src"], np.int64),
        "row_seg_offsets": np.array(new_rso, np.int64),
        "row_len": np.array(keep_rows, np.int64),
        "alt_pool": plan["alt_pool"],
    }


def test_hapopt_deferred_returns_payload(written, src):
    """``with_seqs(HapOpt(deferred=True))`` survives later length/settings changes."""
    _, ref = src
    _, p3 = written
    ds = gvl.Dataset.open(p3, reference=ref).with_seqs(gvl.HapOpt(deferred=True))
    assert isinstance(ds[0, 0], HapPayload)
    ds = ds.with_len(50).with_settings(jitter=1)
    assert isinstance(ds[[0, 1], :], HapPayload)
