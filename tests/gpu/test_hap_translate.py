"""``with_settings(hap_translate=True)``: spliced SVAR3 haplotypes as protein on device.

The oracle is the eager CPU spliced haplotype from plain ``ds[...]``, trimmed to a
multiple of 3 and translated with ``seqpro.AA.translate(..., unknown="X")``. The
device protein must equal it for every (transcript, sample, ploid) cell, through
``hap_device``, the deferred ``HapPayload`` path and ``to_dataloader(device=)``.
Fixtures come from ``tests/dataset/test_svar3_dataset.py``.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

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


def _open(path, ref, **kw):
    return gvl.Dataset.open(path, reference=ref, rng=_SEED, **kw).with_seqs(
        "haplotypes"
    )


def _protein(cpu) -> tuple[np.ndarray, np.ndarray]:
    """Translate a CPU ragged haplotype output: ``(aa bytes, aa_offsets)``."""
    import seqpro as sp
    from seqpro.rag import Ragged

    offsets = np.asarray(cpu.offsets).ravel()
    data = np.asarray(cpu.data).view(np.uint8)
    rows = [
        data[offsets[i] : offsets[i + 1]].tobytes() for i in range(len(offsets) - 1)
    ]
    trimmed = [r[: len(r) - len(r) % 3] for r in rows]
    lengths = np.array([len(r) for r in trimmed], np.int64)
    flat = np.frombuffer(b"".join(trimmed), "S1")
    aa = sp.AA.translate(Ragged.from_lengths(flat, lengths), unknown="X")
    aa_rows = [np.asarray(aa[i]).tobytes() for i in range(len(rows))]
    aa_offsets = np.zeros(len(rows) + 1, np.int64)
    aa_offsets[1:] = np.cumsum([len(a) for a in aa_rows])
    return np.frombuffer(b"".join(aa_rows), np.uint8), aa_offsets


def _assert_protein(dev, cpu) -> None:
    assert isinstance(dev, gvl.DeviceHaps), type(dev)
    assert dev.shape == tuple(cpu.shape[:-1]), (dev.shape, cpu.shape)
    assert dev.offsets is not None
    want, want_off = _protein(cpu)
    got_off = dev.offsets.cpu().numpy()
    got = dev.data.cpu().numpy()
    np.testing.assert_array_equal(got_off, want_off)
    if not np.array_equal(got, want):
        bad = np.nonzero(got != want)[0]
        raise AssertionError(f"protein differs at {bad[:10]}")


@pytest.mark.parametrize("rc_neg", [True, False])
def test_translate_parity_spliced(spliced_written, src, device, rc_neg):
    _, ref = src
    _, p3 = spliced_written
    cpu = _open(p3, ref, splice_info=_SPLICE).with_settings(rc_neg=rc_neg, jitter=0)
    dev = cpu.with_settings(hap_device=device, hap_translate=True)
    full_cpu = cpu[:, :]
    full = dev[:, :]
    assert full.shape == (4, 3, 2)
    assert full.data.dtype.itemsize == 1 and full.offsets.dtype.itemsize == 8
    _assert_protein(full, full_cpu)
    # Every (transcript, haplotype) cell, one at a time.
    offs = np.asarray(full_cpu.offsets).ravel()
    lens = np.diff(offs)
    assert (lens % 3 != 0).any(), "fixture should exercise partial codons"
    n_t, n_s = full_cpu.shape[:2]
    for t in range(n_t):
        for s in range(n_s):
            _assert_protein(dev[t, s], cpu[t, s])
    for t, s in [([2, 0], [2, 0]), (slice(None), 1), (3, slice(None))]:
        _assert_protein(dev[t, s], cpu[t, s])


def test_translate_deferred_payload(spliced_written, src, device):
    _, ref = src
    _, p3 = spliced_written
    cpu = _open(p3, ref, splice_info=_SPLICE).with_settings(rc_neg=True)
    deferred = cpu.with_settings(hap_build="deferred", hap_translate=True)
    pay = deferred[[3, 0, 2], :]
    assert isinstance(pay, gvl.HapPayload)
    assert pay.translate is True
    pay2 = pickle.loads(pickle.dumps(pay))
    assert pay2.translate is True
    gref = get_gpu_reference(cpu.reference, device)
    want = cpu[[3, 0, 2], :]
    _assert_protein(pay2.to_device(gref), want)
    _assert_protein(gvl.build_haplotypes(pay2, gref), want)
    # The untranslated payload still builds DNA.
    plain = cpu.with_settings(hap_build="deferred")[[3, 0, 2], :]
    assert plain.translate is False
    dna = plain.to_device(gref)
    assert np.array_equal(dna.data.cpu().numpy(), np.asarray(want.data).view(np.uint8))


def test_translate_errors(written, spliced_written, src, device):
    _, ref = src
    _, p3 = written
    p1s, p3s = spliced_written
    spl = _open(p3s, ref, splice_info=_SPLICE)
    # Not SVAR3.
    with pytest.raises(ValueError, match="SVAR3"):
        _open(p1s, ref, splice_info=_SPLICE).with_settings(hap_translate=True)
    # Turning it off is a no-op anywhere.
    _open(p1s, ref, splice_info=_SPLICE).with_settings(hap_translate=False)
    # Not haplotypes output.
    with pytest.raises(ValueError, match="haplotypes"):
        spl.with_seqs("reference").with_settings(hap_translate=True)
    with pytest.raises(ValueError, match="haplotypes"):
        spl.with_seqs("annotated").with_settings(hap_translate=True)
    with pytest.raises(ValueError, match="haplotypes"):
        spl.with_settings(hap_translate=True).with_seqs("annotated")
    # No splice map.
    with pytest.raises(ValueError, match="splice"):
        _open(p3, ref).with_settings(hap_device=device, hap_translate=True)
    with pytest.raises(ValueError, match="splice"):
        spl.with_settings(hap_translate=True).with_settings(splice_info=False)
    # Not ragged.
    for length in ("variable", 50):
        with pytest.raises(ValueError, match="ragged"):
            spl.with_len(length).with_settings(hap_translate=True)
        with pytest.raises(ValueError, match="ragged"):
            spl.with_settings(hap_translate=True).with_len(length)
    # No device or deferred path: eager ds[...] cannot translate.
    eager = spl.with_settings(hap_translate=True)
    with pytest.raises(ValueError, match="device"):
        eager[0, 0]
    with pytest.raises(ValueError, match="device"):
        spl.with_settings(hap_device=device, hap_translate=True).with_settings(
            hap_build="eager"
        )[0, 0]
    # Turning it back off restores the plain DNA paths.
    off = eager.with_settings(hap_translate=False)
    assert off[0, 0].shape == spl[0, 0].shape
    # A translated payload must stay ragged.
    pay = spl.with_settings(hap_build="deferred", hap_translate=True)[:, :]
    with pytest.raises(ValueError, match="ragged"):
        pay.pad_to_max()
    with pytest.raises(ValueError, match="ragged"):
        pay.to_fixed(3)


def _check_translate_payload(x):
    # Runs inside the DataLoader workers: a deferred CPU payload with the flag.
    assert isinstance(x, gvl.HapPayload), type(x)
    assert x.translate is True
    return x


def _loader_main(p3: str, ref: str, device: str) -> None:
    """Run in a fresh interpreter by :func:`test_translate_dataloader`.

    Iterates every loader before the parent touches the dataset: forked workers
    hang in the SVAR3 Rust reads once this process has run one in parallel.
    """
    cpu = _open(p3, ref, splice_info=_SPLICE).with_settings(rc_neg=True)
    tr = cpu.with_settings(hap_translate=True)
    loaders = (
        tr.to_dataloader(batch_size=4, num_workers=2, device=device),
        tr.with_settings(hap_device=device).to_dataloader(
            batch_size=4, num_workers=2, transform=_check_translate_payload
        ),
        tr.with_settings(hap_build="deferred").to_dataloader(
            batch_size=4, device=device
        ),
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
            _assert_protein(batch, cpu[r, s])


def test_translate_dataloader(spliced_written, src, device):
    _, ref = src
    _, p3 = spliced_written
    root = Path(__file__).parents[2]
    code = (
        "from tests.gpu.test_hap_translate import _loader_main; "
        f"_loader_main({str(p3)!r}, {str(ref)!r}, {str(device)!r})"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stderr[-4000:]


_EDGE_BED = pl.DataFrame(
    {
        "chrom": ["chr1", "chr1", "chr2", "chr1", "chr3"],
        "chromStart": [10, 3, 90, 60, 0],
        "chromEnd": [12, 7, 110, 61, 4],
        "strand": ["+", "-", "+", "+", "+"],
        "transcript_id": ["Tshort", "Tfour", "Tpastend", "Tone", "Tone"],
        "exon_number": [1, 1, 1, 1, 2],
    }
)


def test_translate_edge_cells(stores, src, device, tmp_path):
    """Spliced cells of 2 and 4 bases, and one padded with N past the contig end."""
    _, ref = src
    _, svar3 = stores
    path = tmp_path / "edge.gvl"
    gvl.write(path, _EDGE_BED, variants=svar3)
    cpu = _open(path, ref, splice_info=_SPLICE)
    dev = cpu.with_settings(hap_device=device, hap_translate=True)
    want = cpu[:, :]
    lens = np.asarray(want.lengths)
    dna = np.asarray(want.data).view(np.uint8)
    assert (lens < 3).any(), lens
    assert (dna == ord("N")).any(), "expected N padding past the contig end"
    got = dev[:, :]
    _assert_protein(got, want)
    aa = got.data.cpu().numpy()
    assert (aa == ord("X")).any(), "a codon with N must translate to X"
    assert (np.diff(got.offsets.cpu().numpy()) == 0).any(), "short cell -> empty row"
