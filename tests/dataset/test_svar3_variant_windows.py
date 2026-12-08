"""SVAR3 ``"variant-windows"`` output (reference flanks).

The oracle is SVAR1: the parity BED written through a ``.svar`` store and read
with ``with_seqs(VarWindowOpt(...))``. The SVAR3 side is the same data read
written (``Dataset.open``) and write-free (``Dataset.from_svar3``).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import genvarloader as gvl
from genvarloader._dataset._flat_variants import _FlatVariantWindows
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _MAX_JITTER
from tests.dataset.test_svar3_variants import _svar1, _svar3, _to_lists, _variants

src = _parity.src
stores = _parity.stores
written = _parity.written

_ROOT = Path(__file__).parents[2]
_WINDOWS = ("ref_window", "alt_window", "ref", "alt")
_L = 8


def _opt(ref_mode="window", alt_mode="window", **kw) -> gvl.VarWindowOpt:
    return gvl.VarWindowOpt(
        flank_length=_L,
        token_alphabet="ACGT",
        unknown_token=4,
        ref=ref_mode,
        alt=alt_mode,
        **kw,
    )


def _windows_ds(ds, opt, **settings):
    ds = ds.with_output_format("flat").with_seqs(opt)
    return ds.with_settings(**settings) if settings else ds


def _assert_windows_equal(a: _FlatVariantWindows, b: _FlatVariantWindows) -> None:
    assert isinstance(a, _FlatVariantWindows) and isinstance(b, _FlatVariantWindows)
    for name in _WINDOWS:
        wa, wb = getattr(a, name), getattr(b, name)
        assert (wa is None) == (wb is None), name
        if wa is None:
            continue
        assert np.array_equal(np.asarray(wa.data), np.asarray(wb.data)), name
        assert np.array_equal(np.asarray(wa.seq_offsets), np.asarray(wb.seq_offsets))
        assert np.array_equal(np.asarray(wa.var_offsets), np.asarray(wb.var_offsets))
        assert wa.shape == wb.shape, name
    assert list(a.fields) == list(b.fields)
    for k in a.fields:
        fa, fb = a.fields[k], b.fields[k]
        assert fa.shape == fb.shape, k
        assert np.array_equal(np.asarray(fa.data), np.asarray(fb.data)), k
    assert a.shape == b.shape


@pytest.mark.parametrize("which", ["written", "from_svar3"])
@pytest.mark.parametrize(
    "ref_mode,alt_mode",
    [
        ("window", "window"),
        ("allele", "window"),
        ("window", "allele"),
        ("allele", "allele"),
    ],
)
@pytest.mark.parametrize("union", [False, True])
@pytest.mark.parametrize("dummy", [None, gvl.DummyVariant()], ids=["nodummy", "dummy"])
@pytest.mark.parametrize("fields", [None, ["ref", "ilen"]], ids=["default", "ref_ilen"])
def test_svar3_windows_match_svar1(
    which, ref_mode, alt_mode, union, dummy, fields, written, stores, src
):
    _, ref = src
    opt = _opt(ref_mode, alt_mode)
    kw: dict = {"unphased_union": union, "dummy_variant": dummy}
    if fields is not None:
        kw["var_fields"] = fields
    ds1 = _windows_ds(_svar1(written, ref), opt, **kw)
    ds3 = _windows_ds(_svar3(which, written, stores, ref), opt, **kw)
    got, want = ds3[:, :], ds1[:, :]
    assert isinstance(want, _FlatVariantWindows)
    assert len(want.fields["start"].data) > 0, "fixture has no calls"
    _assert_windows_equal(got, want)


def test_svar3_windows_multi_contig_batch(written, stores, src):
    _, ref = src
    opt = _opt()
    chroms = np.asarray(_BED["chrom"])
    picks = [int(np.flatnonzero(chroms == c)[-1]) for c in ("chr3", "chr1", "chr2")]
    picks += [int(np.flatnonzero(chroms == "chr1")[0])]
    assert len({chroms[i] for i in picks}) == 3
    ds1 = _windows_ds(_svar1(written, ref), opt)
    ds3 = _windows_ds(_svar3("from_svar3", written, stores, ref), opt)
    _assert_windows_equal(ds3[picks, :], ds1[picks, :])


def test_svar3_windows_fixture_has_deletions(written, stores, src):
    """Review focus 5: a deletion whose flank reaches before the region start."""
    _, ref = src
    ds = _variants(
        _svar3("from_svar3", written, stores, ref), ["alt", "ilen", "start"]
    ).with_output_format("flat")
    _, cols = _to_lists(ds[:, :])
    P = 2
    starts = np.asarray(_BED["chromStart"])
    n_samples = len(ds.samples)
    found = False
    for row, (st, il) in enumerate(zip(cols["start"], cols["ilen"])):
        r = row // (P * n_samples)
        found |= any(i < 0 and s < starts[r] + _L for s, i in zip(st, il))
    assert found


def test_svar3_windows_exonic_matches_variants(written, stores, src):
    """P3-D1: windows apply var_filter='exonic' exactly as 'variants' does."""
    _, ref = src
    base = _svar3("from_svar3", written, stores, ref).with_settings(var_filter="exonic")
    win = _windows_ds(base, _opt())[:, :]
    var = base.with_seqs("variants").with_output_format("flat")[:, :]
    assert isinstance(win, _FlatVariantWindows)
    assert np.array_equal(
        np.asarray(win.fields["start"].data), np.asarray(var.fields["start"].data)
    )
    assert np.array_equal(
        np.asarray(win.fields["start"].offsets), np.asarray(var.fields["start"].offsets)
    )
    unfiltered = _windows_ds(_svar3("from_svar3", written, stores, ref), _opt())[:, :]
    assert len(win.fields["start"].data) < len(unfiltered.fields["start"].data)


@pytest.mark.parametrize(
    "ref_mode,alt_mode",
    [
        ("window", "window"),
        ("allele", "window"),
        ("window", "allele"),
        ("allele", "allele"),
    ],
)
@pytest.mark.parametrize("union", [False, True])
@pytest.mark.parametrize("dummy", [None, gvl.DummyVariant()], ids=["nodummy", "dummy"])
def test_svar3_windows_deferred_payload_matches_svar1(
    ref_mode, alt_mode, union, dummy, written, stores, src
):
    """The deferred ``WindowPayload`` of SVAR3 equals SVAR1's, array for array."""
    _, ref = src
    opt = _opt(ref_mode, alt_mode, deferred=True)
    kw: dict = {"unphased_union": union, "dummy_variant": dummy}
    ds1 = _windows_ds(_svar1(written, ref), opt, **kw)
    ds3 = _windows_ds(_svar3("from_svar3", written, stores, ref), opt, **kw)
    got, want = ds3[:, :], ds1[:, :]
    assert type(got) is type(want)
    assert len(want.starts) > 0, "fixture has no calls"
    assert got.outputs == want.outputs
    for name in (
        "starts",
        "ilens",
        "row_offsets",
        "alt_bytes",
        "alt_offsets",
        "ref_bytes",
        "ref_offsets",
        "v_contigs",
        "contig_lengths",
        "is_dummy",
    ):
        a, b = getattr(got, name), getattr(want, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert np.array_equal(a, b), name
    assert list(got.fields) == list(want.fields)
    for k, f in want.fields.items():
        assert got.fields[k].shape == f.shape, k
        assert np.array_equal(np.asarray(got.fields[k].data), np.asarray(f.data)), k


@pytest.mark.parametrize("which", ["written", "from_svar3"])
@pytest.mark.parametrize("deferred", [False, True])
def test_svar3_windows_require_flat_output(which, deferred, written, stores, src):
    """As SVAR1: variant windows under ragged output raise, deferred or not."""
    _, ref = src
    ds = _svar3(which, written, stores, ref).with_seqs(_opt(deferred=deferred))
    with pytest.raises(ValueError, match="flat"):
        ds[:, :]


def _loader_main(mode: str, svar3: str, ref: str) -> None:
    """Run in a fresh interpreter by the test; raises on any mismatch."""
    ds = _windows_ds(
        gvl.Dataset.from_svar3(svar3, _BED, reference=ref, max_jitter=_MAX_JITTER),
        _opt(),
    )
    want = ds[:, :]
    want_start = np.asarray(want.fields["start"].data)
    dl = ds.to_dataloader(batch_size=4, mode=mode)
    for _ in range(2):
        starts, win = [], []
        for batch in dl:
            starts.append(np.asarray(batch.fields["start"].data))
            win.append(np.asarray(batch.ref_window.data))
        assert np.array_equal(np.concatenate(starts), want_start)
        assert np.array_equal(np.concatenate(win), np.asarray(want.ref_window.data))


@pytest.mark.parametrize("mode", ["buffered", "double_buffered"])
def test_svar3_windows_buffered_loader_matches_getitem(mode, stores, src):
    pytest.importorskip("torch")
    _, ref = src
    _, svar3 = stores
    code = (
        "from tests.dataset.test_svar3_variant_windows import _loader_main; "
        f"_loader_main({mode!r}, {str(svar3)!r}, {str(ref)!r})"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{mode} loader hung")
    assert res.returncode == 0, res.stderr[-4000:]
