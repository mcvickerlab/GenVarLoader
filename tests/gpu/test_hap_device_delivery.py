"""SVAR3 haplotypes delivered on a device: ``ds[...]``, ``HapPayload``, DataLoader.

The eager CPU ``ds[...]`` is the oracle: every device build must equal it byte for
byte, with the same shape, across output lengths, jitter, ``rc_neg``, random
shifts (same seed, so the same single RNG draw) and spliced datasets. Fixtures
come from ``tests/dataset/test_svar3_dataset.py``.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch.utils.data as td

import genvarloader as gvl
from genvarloader._gpu._loader import DeviceDataLoader
from genvarloader._gpu._reference import get_gpu_reference
from tests.dataset import test_svar3_dataset as _fx

src = _fx.src
stores = _fx.stores
written = _fx.written
spliced_written = _fx.spliced_written

_SEED = 1234
_SPLICE = ("transcript_id", "exon_number")

# Index forms the L1 parity tests use: the full batch, single cells, a row, a
# column, and unsorted mixed-contig fancy indices.
_INDICES = [
    (slice(None), slice(None)),
    (0, 0),
    (6, 2),
    (3, slice(None)),
    (slice(None), 1),
    ([12, 0, 5, 14], [2, 0, 1, 1]),
    ([13, 1, 10], slice(None)),
]


def _open(path, ref, **kw):
    return gvl.Dataset.open(path, reference=ref, rng=_SEED, **kw).with_seqs(
        "haplotypes"
    )


def _configure(ds, output_length, jitter, deterministic, rc_neg):
    return ds.with_settings(
        jitter=jitter, deterministic=deterministic, rc_neg=rc_neg
    ).with_len(output_length)


def _assert_dev_equal(dev, cpu) -> None:
    assert isinstance(dev, gvl.DeviceHaps), type(dev)
    data = dev.data.cpu().numpy()
    if isinstance(cpu, np.ndarray):
        assert dev.offsets is None
        assert data.shape == cpu.shape, (data.shape, cpu.shape)
        assert np.array_equal(data, cpu.view(np.uint8)), "dense bytes differ"
        return
    assert dev.shape == tuple(cpu.shape[:-1]), (dev.shape, cpu.shape)
    assert dev.offsets is not None
    np.testing.assert_array_equal(
        dev.offsets.cpu().numpy(), np.asarray(cpu.offsets).ravel()
    )
    want = np.asarray(cpu.data).view(np.uint8)
    if not np.array_equal(data, want):
        bad = np.nonzero(data != want)[0]
        raise AssertionError(f"bytes differ at {bad[:10]}")


def _check_parity(written, src, device, output_length, jitter, deterministic, rc_neg):
    _, ref = src
    _, p3 = written
    cpu = _configure(_open(p3, ref), output_length, jitter, deterministic, rc_neg)
    dev = _configure(_open(p3, ref), output_length, jitter, deterministic, rc_neg)
    dev = dev.with_seqs(gvl.HapOpt(device=device))
    # Two passes: the second draws from an advanced RNG on both sides.
    for _ in range(2):
        for r, s in _INDICES:
            _assert_dev_equal(dev[r, s], cpu[r, s])


# The brief asked for 64; the fixture caps output at 56 (min region 50 + 2 *
# max_jitter 3), so the L1 parity lengths 50 and 7 stand in for it.
_LENGTHS = ["ragged", "variable", 50, 7]
# Default: each output length twice; the (jitter, deterministic, rc_neg) triples
# are a 4-row orthogonal array, so every pair of those axes sees all 4 value combos.
# The full 32-way cross product is the slow tier.
_TRIPLES = [(0, True, True), (0, False, False), (3, True, False), (3, False, True)]
_PAIRWISE = [
    (length, *_TRIPLES[(i + k) % 4])
    for i, length in enumerate(_LENGTHS)
    for k in (0, 2)
]


@pytest.mark.parametrize("output_length,jitter,deterministic,rc_neg", _PAIRWISE)
def test_device_parity_matrix(
    written, src, device, output_length, jitter, deterministic, rc_neg
):
    _check_parity(written, src, device, output_length, jitter, deterministic, rc_neg)


@pytest.mark.slow
@pytest.mark.parametrize("rc_neg", [True, False])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("jitter", [0, 3])
@pytest.mark.parametrize("output_length", _LENGTHS)
def test_device_parity_matrix_full(
    written, src, device, output_length, jitter, deterministic, rc_neg
):
    _check_parity(written, src, device, output_length, jitter, deterministic, rc_neg)


@pytest.mark.parametrize("output_length", ["ragged", "variable"])
@pytest.mark.parametrize("rc_neg", [True, False])
def test_device_parity_spliced(spliced_written, src, device, rc_neg, output_length):
    _, ref = src
    _, p3 = spliced_written
    cpu = _open(p3, ref, splice_info=_SPLICE).with_settings(rc_neg=rc_neg)
    cpu = cpu.with_len(output_length)
    dev = cpu.with_seqs(gvl.HapOpt(device=device))
    _assert_dev_equal(dev[:, :], cpu[:, :])
    for t, s in [(0, 0), (1, 2), (3, 1), ([2, 0], [2, 0]), (slice(None), 1)]:
        _assert_dev_equal(dev[t, s], cpu[t, s])
    # Per transcript: one row of offsets per (transcript, sample, ploid).
    out = dev[:, :]
    if output_length == "ragged":
        assert out.shape == (4, 3, 2)
        assert out.offsets is not None and len(out.offsets) == 4 * 3 * 2 + 1


@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
def test_device_parity_edges(written, src, device, output_length):
    _, ref = src
    _, p3 = written
    cpu = _configure(_open(p3, ref), output_length, 3, False, True)
    dev = _configure(_open(p3, ref), output_length, 3, False, True)
    dev = dev.with_seqs(gvl.HapOpt(device=device))
    first = _fx._region_idx("chr1", 0, 60)  # contig start, jittered below 0
    last = _fx._region_idx("chr2", 50, 100)  # deletion running to the contig end
    nostore = _fx._region_idx("chr3", 40, 100)  # chr3 has no store contig
    for r, s in [
        (first, slice(None)),
        (last, slice(None)),
        (nostore, slice(None)),
        ([nostore, last, first, 9], [0, 1, 2, 0]),
        ([last, nostore], slice(None)),
    ]:
        _assert_dev_equal(dev[r, s], cpu[r, s])


def test_device_parity_empty_index(written, src, device):
    _, ref = src
    _, p3 = written
    for output_length in ("ragged", "variable", 50):
        cpu = _open(p3, ref).with_len(output_length)
        dev = cpu.with_seqs(gvl.HapOpt(device=device))
        empty = np.array([], np.intp)
        _assert_dev_equal(dev[empty, empty], cpu[empty, empty])


def test_deferred_payload_roundtrip(written, src, device):
    _, ref = src
    _, p3 = written
    for output_length in ("ragged", "variable", 50):
        base = _open(p3, ref).with_settings(rc_neg=True).with_len(output_length)
        pay = base.with_seqs(gvl.HapOpt(deferred=True))[[13, 1, 10], :]
        assert isinstance(pay, gvl.HapPayload)
        pay2 = pickle.loads(pickle.dumps(pay))
        gref = get_gpu_reference(base.reference, device)
        got = gvl.build_haplotypes(pay2, gref)
        want = base.with_seqs(gvl.HapOpt(device=device))[[13, 1, 10], :]
        assert got.shape == want.shape
        assert np.array_equal(got.data.cpu().numpy(), want.data.cpu().numpy())
        _assert_dev_equal(got, base[[13, 1, 10], :])


def _check_payload(x):
    # Runs inside the DataLoader workers: they must hold a deferred CPU payload.
    assert isinstance(x, gvl.HapPayload), type(x)
    return x


def _loader_main(p3: str, ref: str, device: str, output_length) -> None:
    """Run in a fresh interpreter by :func:`test_dataloader_device`.

    The parent runs a parallel read first, which starts rayon's global pools, so
    the forked workers' reads (including the deferred-payload segment planner)
    must stay off those pools or they hang.
    """
    cpu = _open(p3, ref).with_settings(rc_neg=True).with_len(output_length)
    cpu.with_settings(parallel=True)[:, :]
    loaders = (
        cpu.to_dataloader(batch_size=4, num_workers=2, device=device),
        cpu.with_seqs(gvl.HapOpt(device=device)).to_dataloader(
            batch_size=4, num_workers=2, transform=_check_payload
        ),
        cpu.to_dataloader(batch_size=4, device=device),
    )
    runs = []
    for dl in loaders:
        assert isinstance(dl, DeviceDataLoader)
        runs.append(list(dl))
    n_batches = -(-len(cpu) // 4)
    for batches in runs:
        assert len(batches) == n_batches > 1
        for i, batch in enumerate(batches):
            idx = np.arange(i * 4, min((i + 1) * 4, len(cpu)))
            r, s = np.unravel_index(idx, cpu.shape)
            _assert_dev_equal(batch, cpu[r, s])

    # Landmark positions ride along with the device haplotypes.
    starts = _fx._BED["chromStart"].to_numpy()
    marked = cpu.with_landmarks(starts[:, None] + np.array([0, 5, 20]))
    batches = list(marked.to_dataloader(batch_size=4, num_workers=2, device=device))
    assert len(batches) == n_batches
    for i, (haps, pos) in enumerate(batches):
        idx = np.arange(i * 4, min((i + 1) * 4, len(cpu)))
        r, s = np.unravel_index(idx, cpu.shape)
        want_haps, want_pos = marked[r, s]
        _assert_dev_equal(haps, want_haps)
        assert (want_pos >= 0).any()
        np.testing.assert_array_equal(np.asarray(pos), want_pos)


# The 50 (fixed-length) case differs only in output shape, which the in-process
# parity matrix covers; its subprocess run is slow-tier.
@pytest.mark.parametrize(
    "output_length", ["ragged", pytest.param(50, marks=pytest.mark.slow)]
)
def test_dataloader_device(written, src, device, output_length):
    _, ref = src
    _, p3 = written
    root = Path(__file__).parents[2]
    code = (
        "from tests.gpu.test_hap_device_delivery import _loader_main; "
        f"_loader_main({str(p3)!r}, {str(ref)!r}, {str(device)!r}, {output_length!r})"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("DataLoader workers hung after a parallel read in the parent")
    assert res.returncode == 0, res.stderr[-4000:]


def test_pair_dataloader_device(written, src, device):
    _, ref = src
    _, p3 = written
    ds = _open(p3, ref)
    rng = np.random.default_rng(0)
    r, s = rng.integers(0, ds.shape[0], 20), rng.integers(0, ds.shape[1], 20)
    r[7], s[7] = r[0], s[0]  # a repeated pair
    pairs = gvl.PairDataset(ds, r, s)
    dl = pairs.to_dataloader(
        batch_size=6, shuffle=True, device=device, return_indices=True
    )
    assert isinstance(dl, DeviceDataLoader)
    seen = []
    for haps, idx in dl:
        idx = np.asarray(idx)
        _assert_dev_equal(haps, ds[r[idx], s[idx]])
        seen.extend(idx.tolist())
    assert sorted(seen) == list(range(20)) != seen
    for mode in ("buffered", "double_buffered"):
        with pytest.raises(ValueError, match="mode="):
            pairs.to_dataloader(mode=mode, device=device)


class _Wrap(td.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return 1

    def __getitem__(self, i):
        return self.ds[0, 0]


def test_hapopt_device_in_worker_raises(written, src, device):
    _, ref = src
    _, p3 = written
    dev = _open(p3, ref).with_seqs(gvl.HapOpt(device=device))
    # Fork is safe here: the worker raises before any SVAR3 read.
    dl = td.DataLoader(_Wrap(dev), batch_size=None, num_workers=1)
    with pytest.raises(RuntimeError, match=r"HapOpt\(deferred=True\)"):
        next(iter(dl))


def test_hap_opt_errors(written, stores, src, device, tmp_path):
    _, ref = src
    p1, p3 = written
    # SVAR1 (and any non-SVAR3 backend).
    for opt in (gvl.HapOpt(deferred=True), gvl.HapOpt(device=device)):
        with pytest.raises(ValueError, match="SVAR3"):
            _open(p1, ref).with_seqs(opt)
    ds = _open(p3, ref)
    # with_settings no longer carries device/deferred flank-token builds.
    for kw in ("flank_build", "flank_device"):
        with pytest.raises(TypeError):
            ds.with_settings(**{kw: device})
    # Any other output kind resets the haplotype build to the CPU default.
    plain = ds.with_seqs(gvl.HapOpt(deferred=True)).with_seqs("haplotypes")
    assert not isinstance(plain[0, 0], gvl.HapPayload)
    ann = ds.with_seqs(gvl.HapOpt(deferred=True)).with_seqs("annotated")
    assert not ann._seqs.hap_deferred
    # Buffered loader modes.
    for mode in ("buffered", "double_buffered"):
        with pytest.raises(ValueError, match="mode="):
            ds.to_dataloader(mode=mode, device=device)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="mode="):
            ds.with_seqs(gvl.HapOpt(device=device)).to_dataloader(mode=mode)  # type: ignore[arg-type]
    # Tracks.
    import pyBigWig

    _, svar3 = stores
    bws = {}
    for i, s in enumerate(["S0", "S1", "S2"]):
        p = tmp_path / f"{s}.bw"
        with pyBigWig.open(str(p), "w") as bw:
            bw.addHeader([(c, len(q)) for c, q in _fx._REF.items()], maxZooms=0)
            bw.addEntries(["chr1"], [0], ends=[200], values=[float(i + 1)])
        bws[s] = str(p)
    path = tmp_path / "trk.gvl"
    gvl.write(path, _fx._BED, variants=svar3, tracks=gvl.BigWigs("bw", bws))
    tds = gvl.Dataset.open(path, reference=ref).with_seqs("haplotypes")
    with pytest.raises(ValueError, match="Tracks"):
        tds.with_tracks("bw").with_seqs(gvl.HapOpt(device=device))
    with pytest.raises(ValueError, match="Tracks"):
        tds.with_seqs(gvl.HapOpt(deferred=True)).with_tracks("bw")
    # to_dataloader(device=) with tracks: same error as ds[...] with a device HapOpt.
    with pytest.raises(ValueError, match="Tracks"):
        tds.with_tracks("bw").to_dataloader(batch_size=2, device=device)
