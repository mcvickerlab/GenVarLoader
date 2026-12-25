"""``PairDataset``: element ``i`` is ``dataset[r_idx[i], s_idx[i]]``."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _assert_same

# The parity module's fixtures (the store pair, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written
written_tracks = _parity.written_tracks

_N = 40
_rng = np.random.default_rng(0)
# 16 regions x 3 samples, so 40 draws repeat pairs; the duplicated head forces it.
_R = _rng.integers(0, _BED.height, _N)
_S = _rng.integers(0, 3, _N)
_R[5], _S[5] = _R[0], _S[0]
_COORDS = _BED["chromStart"].to_numpy()[:, None] + 2 + np.arange(3)

_MASK = _rng.random(_N) < 0.3
_SELECTIONS = [slice(3, 17), [5, 0, 5], _MASK, np.array([-1, 2]), slice(None, None, -7)]

_WINDOWS = gvl.VarWindowOpt(flank_length=4, token_alphabet="ACGT", unknown_token=4)
_KINDS = {
    "reference": lambda ds: ds.with_seqs("reference"),
    "haplotypes": lambda ds: ds.with_seqs("haplotypes"),
    "landmarks": lambda ds: ds.with_seqs("haplotypes").with_landmarks(_COORDS),
    "variants": lambda ds: ds.with_seqs("variants"),
    "annotated": lambda ds: ds.with_seqs("annotated"),
    "variable": lambda ds: ds.with_seqs("haplotypes").with_len("variable"),
    "fixed": lambda ds: ds.with_seqs("annotated").with_len(20),
    "flat": lambda ds: ds.with_seqs("haplotypes").with_output_format("flat"),
    "flat-variants": lambda ds: ds.with_output_format("flat").with_seqs("variants"),
    "variant-windows": lambda ds: ds.with_output_format("flat").with_seqs(_WINDOWS),
}
_TRACK_KINDS = {
    "haps+tracks": lambda ds: ds.with_seqs("haplotypes").with_tracks("bw"),
    "tracks": lambda ds: ds.with_seqs(None).with_tracks("bw"),
    "intervals": lambda ds: ds.with_seqs(None).with_tracks("bw", kind="intervals"),
}


def _same(a, b) -> None:
    """Equality of any query output."""
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    elif isinstance(a, gvl.RaggedVariants):
        assert a.shape == b.shape
        assert a.fields == b.fields
        for f in a.fields:
            assert a[f].to_ak().to_list() == b[f].to_ak().to_list(), f
    elif isinstance(a, gvl.FlatVariants):
        _same(a.to_ragged(), b.to_ragged())
    elif isinstance(a, gvl.FlatVariantWindows):
        x, y = a.to_ragged(), b.to_ragged()
        assert x.keys() == y.keys()
        for f in x:
            assert x[f].to_ak().to_list() == y[f].to_ak().to_list(), f
    elif isinstance(a, (gvl.AnnotatedHaps, gvl.RaggedAnnotatedHaps)):
        for f in ("haps", "var_idxs", "ref_coords"):
            _same(getattr(a, f), getattr(b, f))
    elif isinstance(a, gvl.RaggedIntervals):
        for f in ("starts", "ends", "values"):
            _same(getattr(a, f), getattr(b, f))
    elif isinstance(a, gvl.FlatRagged):
        assert a.shape == b.shape
        _same(a.to_ragged(), b.to_ragged())
    elif isinstance(a, np.ndarray):
        _assert_same(a, b)
    else:
        assert a.shape == b.shape
        _assert_same(a, b)


def _leading(out) -> int:
    """Batch size of a query output."""
    first = out[0] if isinstance(out, tuple) else out
    return first.shape[0]


def _open(written, src, backend: int = 1) -> gvl.Dataset:
    """``written``'s SVAR3 dataset, or with ``backend=0`` its SVAR1 one."""
    return gvl.Dataset.open(written[backend], reference=src[1])


def _check_reads(ds) -> None:
    pairs = gvl.PairDataset(ds, _R, _S)
    assert len(pairs) == _N
    for i in range(_N):
        _same(pairs[i], ds[int(_R[i]), int(_S[i])])
    for sel in _SELECTIONS:
        got = pairs[sel]
        _same(got, ds[_R[sel], _S[sel]])
        assert _leading(got) == len(_R[sel])
    assert _leading(pairs[:0]) == 0


@pytest.mark.parametrize("kind", list(_KINDS))
def test_reads_match_dataset(written, src, kind):
    # SVAR3 has no annotated output.
    backend = 0 if kind in ("annotated", "fixed") else 1
    _check_reads(_KINDS[kind](_open(written, src, backend)))


@pytest.mark.parametrize("kind", list(_TRACK_KINDS))
def test_track_reads_match_dataset(written_tracks, src, kind):
    _check_reads(_TRACK_KINDS[kind](_open(written_tracks, src)))


def test_indices_are_relative_to_a_subset(written, src):
    ds = _open(written, src).subset_to(regions=[5, 0, 9], samples=["S2", "S0"])
    pairs = gvl.PairDataset(ds, [0, -1, 1], [1, 0, -1])
    np.testing.assert_array_equal(pairs.r_idx, [0, 2, 1])
    np.testing.assert_array_equal(pairs.s_idx, [1, 0, 1])
    assert pairs.r_idx.dtype == pairs.s_idx.dtype == np.intp
    _same(pairs[:], ds[[0, 2, 1], [1, 0, 1]])


def test_empty(written, src):
    pairs = gvl.PairDataset(_open(written, src), [], [])
    assert len(pairs) == 0
    assert _leading(pairs[:]) == 0


def test_table_and_indices_are_kept(written, src):
    r, s = np.array([3, 1, 3]), np.array([0, 2, 0])
    table = pl.DataFrame({"label": [1.0, 2.0, 3.0]})
    pairs = gvl.PairDataset(_open(written, src), r, s, table=table)
    r[0] = 0  # the caller's arrays are copied
    assert pairs.table is not None and pairs.table.equals(table)
    np.testing.assert_array_equal(pairs.r_idx, [3, 1, 3])
    assert gvl.PairDataset(pairs.dataset, r, s).table is None


def test_index_edges(written, src):
    ds = _open(written, src)
    pairs = gvl.PairDataset(ds, _R, _S)
    _same(pairs[-1], ds[int(_R[-1]), int(_S[-1])])
    _same(pairs[np.int64(2)], ds[int(_R[2]), int(_S[2])])
    for bad in (len(pairs), -len(pairs) - 1, [0, len(pairs)]):
        with pytest.raises(IndexError):
            pairs[bad]
    assert _leading(pairs[:0]) == 0
    with pytest.raises(IndexError):
        pairs[np.ones(len(pairs) - 1, bool)]
    # A pair dataset is one-dimensional.
    with pytest.raises(IndexError):
        pairs[0, 1]


def test_forwarding_returns_new_pairs(written_tracks, src):
    ds = _open(written_tracks, src).with_seqs("haplotypes").with_tracks(False)
    table = pl.DataFrame({"label": np.arange(_N)})
    pairs = gvl.PairDataset(ds, _R, _S, table=table)
    forwarded = [
        (pairs.with_len(50), ds.with_len(50)),
        (pairs.with_seqs("reference"), ds.with_seqs("reference")),
        (pairs.with_tracks("bw"), ds.with_tracks("bw")),
        (
            pairs.with_settings(rc_neg=False, splice_info=False),
            ds.with_settings(rc_neg=False),
        ),
    ]
    for new, want in forwarded:
        assert new is not pairs
        assert new.table is not None and new.table.equals(table)
        np.testing.assert_array_equal(new.r_idx, pairs.r_idx)
        np.testing.assert_array_equal(new.s_idx, pairs.s_idx)
        _same(new[:], want[_R, _S])
    # The original is unchanged.
    assert pairs.dataset is ds
    _same(pairs[:], ds[_R, _S])


@pytest.mark.parametrize(
    "r_idx, s_idx, match",
    [
        ([0, 1], [0], "same length"),
        ([[0, 1]], [[0, 1]], "1-D"),
        (0, 0, "1-D"),
        ([0.0], [0], "integers"),
        ([0], [1.5], "integers"),
        (np.array([True]), [0], "integers"),
        ([16], [0], "region"),
        ([-17], [0], "region"),
        ([0], [3], "sample"),
        ([0], [-4], "sample"),
    ],
)
def test_bad_indices_raise(written, src, r_idx, s_idx, match):
    with pytest.raises(ValueError, match=match):
        gvl.PairDataset(_open(written, src), r_idx, s_idx)


def test_wrong_table_height_raises(written, src):
    with pytest.raises(ValueError, match="rows"):
        gvl.PairDataset(_open(written, src), [0], [0], table=pl.DataFrame({"a": []}))


def test_splicing_raises(stores, src, tmp_path):
    bed = _BED.with_columns(
        transcript=pl.Series([f"T{i // 2}" for i in range(_BED.height)]),
    )
    path = tmp_path / "spliced.gvl"
    gvl.write(path, bed, variants=stores[1])
    ds = gvl.Dataset.open(path, reference=src[1]).with_seqs("haplotypes")
    pairs = gvl.PairDataset(ds, [0], [0])
    with pytest.raises(ValueError, match="[Ss]plic"):
        pairs.with_settings(splice_info="transcript")
    spliced = ds.with_settings(splice_info="transcript")
    assert spliced.is_spliced
    with pytest.raises(ValueError, match="[Ss]plic"):
        gvl.PairDataset(spliced, [0], [0])


def test_with_landmarks_absent(written, src):
    pairs = gvl.PairDataset(_open(written, src), [0], [0])
    assert not hasattr(pairs, "with_landmarks")
