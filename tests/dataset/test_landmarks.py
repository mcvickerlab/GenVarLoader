"""``Dataset.with_landmarks``: landmark positions returned with SVAR3 haplotypes.

The oracle is SVAR1 ``with_seqs("annotated")`` over the same variants: a landmark's
position is where its coordinate first appears (in reference orientation) in the
row's per-base reference coordinates.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl
import pytest

import genvarloader as gvl
from genvarloader._types import AnnotatedHaps
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import (
    _BED,
    _MAX_JITTER,
    _REF,
    _SEED,
    _SPLICE,
    _SPLICE_BED,
    _assert_same,
    _configure,
    _open_pair,
)

# The parity module's fixtures (the store pair, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written
written_tracks = _parity.written_tracks

_N_SAMPLES = 3
_PLOIDY = 2
_NEG = (_BED["strand"] == "-").to_numpy()

# Every coordinate from 4 bp before to 4 bp after each region (more than the
# jitter), so rows differ in length and some fall outside the contig.
_SITES = pl.Series(
    "sites",
    [
        list(range(s - 4, e + 4))
        for s, e in zip(_BED["chromStart"], _BED["chromEnd"], strict=True)
    ],
)


def _pad(rows, K: int | None = None) -> np.ndarray:
    """``(n, K)`` matrix of ``rows``, short rows filled with -1."""
    rows = [[] if r is None else list(r) for r in rows]
    K = max(map(len, rows)) if K is None else K
    out = np.full((len(rows), K), -1, np.int64)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


_COORDS = _pad(_SITES)


def _open3(written, ref, **kw):
    """The written SVAR3 dataset with haplotype output and a fresh seeded RNG."""
    return gvl.Dataset.open(written[1], reference=ref, rng=_SEED, **kw).with_seqs(
        "haplotypes"
    )


def _with_sites(ds):
    return ds.with_region_columns(sites=_SITES).with_landmarks("sites")


def _annotated_rows(ann) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(var_idxs, ref_coords)`` of each haplotype row, unpadded for ragged output."""
    if isinstance(ann, AnnotatedHaps):
        L = ann.haps.shape[-1]
        return list(
            zip(ann.var_idxs.reshape(-1, L), ann.ref_coords.reshape(-1, L), strict=True)
        )
    var, ref = ann.var_idxs.to_packed(), ann.ref_coords.to_packed()
    off = np.asarray(var.offsets).ravel()
    v, r = np.asarray(var.data), np.asarray(ref.data)
    return [(v[a:b], r[a:b]) for a, b in zip(off[:-1], off[1:], strict=True)]


def _assert_matches_annotated(pos, ann, shifted: bool) -> None:
    """Compare ``pos`` of a ``ds[:, :]`` read with SVAR1's annotated output.

    With ``shifted``, a shift can cut an allele's first base while later inserted
    bases remain. They carry the same reference coordinate, so when the match is an
    allele byte at the row's (reference-orientation) start, -1 is also accepted.
    """
    R, K = _COORDS.shape
    assert pos.dtype == np.int32
    assert pos.shape == (R, _N_SAMPLES, _PLOIDY, K)
    rows = _annotated_rows(ann)
    assert len(rows) == R * _N_SAMPLES * _PLOIDY
    n_hit = n_deleted = 0
    for i, ((var, ref), got) in enumerate(zip(rows, pos.reshape(-1, K), strict=True)):
        r = i // (_N_SAMPLES * _PLOIDY)
        first = len(ref) - 1 if _NEG[r] else 0
        contig_len = len(_REF[_BED["chrom"][r]])
        for g, p in zip(_COORDS[r], got, strict=True):
            hits = np.flatnonzero(ref == g) if 0 <= g < contig_len else []
            if len(hits) == 0:
                assert p == -1, (i, g, p)
                n_deleted += _BED["chromStart"][r] <= g < _BED["chromEnd"][r]
                continue
            want = hits[-1] if _NEG[r] else hits[0]
            if shifted and want == first and var[want] >= 0:
                assert p in (-1, want), (i, g, p, want)
                continue
            assert p == want, (i, g, p, want)
            n_hit += 1
    assert n_hit > 1000 and n_deleted > 0


def _check_against_svar1(written, ref, output_length, jitter, deterministic, **kw):
    ds1, ds3 = _open_pair(written, ref, **kw)
    plain = _open_pair(written, ref, **kw)[1]
    # "variable" pads the "ragged" rows after the fact, so positions index the latter.
    ann_length = "ragged" if output_length == "variable" else output_length
    ds1 = _configure(ds1, ann_length, jitter, deterministic, True).with_seqs(
        "annotated"
    )
    ds3, plain = (
        _configure(d, output_length, jitter, deterministic, True) for d in (ds3, plain)
    )
    ds3 = _with_sites(ds3)
    # Two batches: the second draws from an advanced RNG on every side.
    for _ in range(2):
        haps, pos = ds3[:, :]
        _assert_same(haps, plain[:, :])
        _assert_matches_annotated(
            pos, ds1[:, :], isinstance(output_length, int) and not deterministic
        )


@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("jitter", [0, 3])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
def test_matches_svar1_annotated(written, src, output_length, jitter, deterministic):
    _check_against_svar1(written, src[1], output_length, jitter, deterministic)


@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
def test_exonic(written, src, output_length):
    _check_against_svar1(written, src[1], output_length, 3, False, var_filter="exonic")
    # The filter changes some position.
    plain = _with_sites(_open3(written, src[1]))
    exonic = plain.with_settings(var_filter="exonic")
    assert not np.array_equal(plain[:, :][1], exonic[:, :][1])


@pytest.mark.parametrize("output_length", ["ragged", 50])
def test_from_svar3_equals_written(written, stores, src, output_length):
    _, ref = src
    free = gvl.Dataset.from_svar3(
        stores[1],
        _BED.with_columns(_SITES),
        reference=ref,
        max_jitter=_MAX_JITTER,
        rng=_SEED,
    ).with_landmarks("sites")
    ds = _with_sites(_open3(written, ref))
    ds, free = (_configure(d, output_length, 3, False, True) for d in (ds, free))
    (h, pos), (free_h, free_pos) = ds[:, :], free[:, :]
    _assert_same(h, free_h)
    np.testing.assert_array_equal(pos, free_pos)


def test_region_order(stores, src):
    """``pos`` follows the BED's own order, which is not the on-disk order."""
    _, ref = src
    perm = np.random.default_rng(0).permutation(_BED.height)
    bed = _BED.with_columns(_SITES)
    in_order = gvl.Dataset.from_svar3(stores[1], bed, reference=ref)
    shuffled = gvl.Dataset.from_svar3(stores[1], bed[perm], reference=ref)
    assert not np.array_equal(
        shuffled._idxer.full_region_idxs, np.arange(_BED.height)
    ), "the BED is already in on-disk order"
    want = in_order.with_landmarks("sites")[:, :][1]
    by_column = shuffled.with_landmarks("sites")
    by_array = shuffled.with_landmarks(_COORDS[perm])
    for i in range(_BED.height):
        for s in range(_N_SAMPLES):
            np.testing.assert_array_equal(by_column[i, s][1], want[perm[i], s])
            np.testing.assert_array_equal(by_array[i, s][1], want[perm[i], s])


def test_column_and_array_inputs_agree(written, src):
    ds = _open3(written, src[1])
    mid = (_BED["chromStart"] + 20).cast(pl.UInt32)
    # Order and duplicates are kept; null entries, null rows and short rows are -1.
    lists = [[s + 30, None, s + 2, s + 30] for s in _BED["chromStart"]]
    lists[1], lists[2], lists[3] = None, [], lists[3][:1]
    ds = ds.with_region_columns(
        mid=mid, lists=pl.Series(lists, dtype=pl.List(pl.Int64))
    )

    one = ds.with_landmarks("mid")[:, :][1]
    assert one.shape == (_BED.height, _N_SAMPLES, _PLOIDY, 1)
    assert (one >= 0).any()
    np.testing.assert_array_equal(
        one, ds.with_landmarks(mid.to_numpy()[:, None])[:, :][1]
    )

    many = ds.with_landmarks("lists")[:, :][1]
    assert many.shape == (_BED.height, _N_SAMPLES, _PLOIDY, 4)
    array = _pad([[-1 if g is None else g for g in r or []] for r in lists], 4)
    np.testing.assert_array_equal(many, ds.with_landmarks(array)[:, :][1])
    assert (many[1:3] == -1).all() and (many[3, ..., 1:] == -1).all()
    assert (many[..., 1] == -1).all()
    np.testing.assert_array_equal(many[4:, ..., 0], many[4:, ..., 3])
    assert (many[4:, ..., 0] >= 0).any() and (many[4:, ..., 2] >= 0).any()


def test_null_int_column_entry(written, src):
    values = (_BED["chromStart"] + 20).to_list()
    values[0] = None
    ds = _open3(written, src[1]).with_region_columns(site=pl.Series(values))
    pos = ds.with_landmarks("site")[:, :][1]
    assert (pos[0] == -1).all() and (pos[1:] >= 0).any()


def test_array_column(written, src):
    """A ``pl.Array`` column, which a 2-D NumPy array becomes, is a list column."""
    coords = _BED["chromStart"].to_numpy()[:, None] + np.array([2, 20, 30])
    rows = coords.tolist()
    rows[1], rows[4][1] = None, None
    ds = _open3(written, src[1]).with_region_columns(
        full=pl.Series(coords),
        nulls=pl.Series(rows, dtype=pl.Array(pl.Int64, 3)),
        empty=pl.Series([None] * _BED.height, dtype=pl.Array(pl.Int64, 3)),
    )
    assert all(isinstance(ds.regions[c].dtype, pl.Array) for c in ("full", "nulls"))

    want = ds.with_landmarks(coords)[:, :][1]
    assert all((want[..., k] >= 0).any() for k in range(3))
    np.testing.assert_array_equal(ds.with_landmarks("full")[:, :][1], want)

    want[1], want[4, ..., 1] = -1, -1
    np.testing.assert_array_equal(ds.with_landmarks("nulls")[:, :][1], want)

    # K is the array's width, even with every row null.
    empty = ds.with_landmarks("empty")[:, :][1]
    assert empty.shape == want.shape and (empty == -1).all()


@pytest.mark.parametrize(
    "dtype, hidden",
    [(np.int32, None), (np.int64, 2**40), (np.uint64, 2**63)],
)
def test_masked_array(written, src, dtype, hidden):
    """Masked entries give -1, whatever data they hide."""
    ds = _open3(written, src[1])
    coords = _BED["chromStart"].to_numpy()[:, None] + np.array([2, 20])
    mask = np.zeros(coords.shape, bool)
    mask[0, 0] = mask[3, 1] = mask[5] = True
    data = coords.astype(dtype)
    if hidden is not None:
        data[mask] = hidden
    before = data.copy()
    masked = np.ma.array(data, mask=mask)

    want = ds.with_landmarks(coords)[:, :][1]
    assert (want[0, ..., 0] >= 0).any() and (want[5] >= 0).any()
    want[np.broadcast_to(mask[:, None, None, :], want.shape)] = -1
    np.testing.assert_array_equal(ds.with_landmarks(masked)[:, :][1], want)
    # So do masked rows in a list.
    np.testing.assert_array_equal(ds.with_landmarks(list(masked))[:, :][1], want)
    np.testing.assert_array_equal(masked.data, before)


def test_index_shapes(written, src):
    ds = _with_sites(_open3(written, src[1]))
    K = _COORDS.shape[1]
    full = ds[:, :][1]
    assert full.shape == (_BED.height, _N_SAMPLES, _PLOIDY, K)
    r, s = np.array([[0, 5], [15, 11]]), np.array([[2, 0], [1, 1]])
    for idx, want in [
        ((0, 0), full[0, 0]),
        ((slice(2), slice(3)), full[:2, :3]),
        ((r, s), full[r, s]),
        (([4, 12], [2, 0]), full[[4, 12], [2, 0]]),
        (3, full[3]),
        (([6, 1], slice(None)), full[[6, 1]]),
    ]:
        haps, pos = ds[idx]
        assert pos.shape == want.shape, idx
        assert pos.shape[:-1] == haps.shape[:-1], idx
        np.testing.assert_array_equal(pos, want)


def test_subset(written, src):
    ds = _open3(written, src[1]).with_region_columns(sites=_SITES)
    full = ds.with_landmarks("sites")
    want = full[:, :][1]
    sel = [12, 3, 0]

    sub = full.subset_to(regions=sel, samples=["S2", "S0"])
    np.testing.assert_array_equal(sub[:, :][1], want[sel][:, [2, 0]])
    np.testing.assert_array_equal(sub.to_full_dataset()[:, :][1], want)

    # A column covers every region, even when set on a subset.
    by_column = ds.subset_to(regions=sel).with_landmarks("sites")
    np.testing.assert_array_equal(by_column[:, :][1], want[sel])
    np.testing.assert_array_equal(by_column.to_full_dataset()[:, :][1], want)

    # An array covers the subset only.
    by_array = ds.subset_to(regions=sel).with_landmarks(_COORDS[sel])
    np.testing.assert_array_equal(by_array[:, :][1], want[sel])
    elsewhere = np.full_like(want, -1)
    elsewhere[sel] = want[sel]
    np.testing.assert_array_equal(by_array.to_full_dataset()[:, :][1], elsewhere)


def test_repeated_region_conflict_raises(written, src):
    ds = _open3(written, src[1]).subset_to(regions=[0, 0])
    with pytest.raises(ValueError, match="repeat"):
        ds.with_landmarks(np.array([[10], [11]]))
    pos = ds.with_landmarks(np.array([[10], [10]]))[:, 0][1]
    np.testing.assert_array_equal(pos[0], pos[1])
    assert (pos >= 0).any()


def test_settings_after_landmarks_are_kept(written, src):
    base = _open3(written, src[1])
    want = _with_sites(base)[:, :][1]
    ds = _with_sites(base)
    for length in ("variable", "ragged"):
        ds = ds.with_len(length)
        np.testing.assert_array_equal(ds[:, :][1], want)
    fixed = ds.with_len(50)
    np.testing.assert_array_equal(
        fixed[:, :][1], _with_sites(base.with_len(50))[:, :][1]
    )
    plus = ds.with_settings(rc_neg=False)
    np.testing.assert_array_equal(plus[~_NEG, :][1], want[~_NEG])
    assert not np.array_equal(plus[_NEG, :][1], want[_NEG])
    payload, pos = ds.with_seqs(gvl.HapOpt(deferred=True))[:, :]
    assert isinstance(payload, gvl.HapPayload)
    np.testing.assert_array_equal(pos, want)
    haps, pos = ds.with_output_format("flat")[:, :]
    assert isinstance(haps, gvl.FlatRagged)
    np.testing.assert_array_equal(pos, want)


def test_none_turns_off(written, src):
    base = _open3(written, src[1])
    ds = _with_sites(base)
    assert isinstance(ds[0, 0], tuple)
    off = ds.with_landmarks(None)
    assert not isinstance(off[0, 0], tuple)
    _assert_same(off[:, :], base[:, :])
    # Turning off is allowed where landmarks are not.
    assert not isinstance(ds.with_seqs("reference").with_landmarks(None)[0, 0], tuple)


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("dtype", [pl.List(pl.Int32), None])
def test_empty_rows(written, src, dtype, deferred):
    empty = pl.Series([[]] * _BED.height, dtype=dtype)
    ds = _open3(written, src[1]).with_region_columns(sites=empty)
    ds = ds.with_landmarks("sites")
    if deferred:
        ds = ds.with_seqs(gvl.HapOpt(deferred=True))
    assert ds[[0, 1, 13], [0, 1, 2]][1].shape == (3, _PLOIDY, 0)
    assert ds[:, :][1].shape == (_BED.height, _N_SAMPLES, _PLOIDY, 0)
    assert ds[0, 0][1].shape == (_PLOIDY, 0)


@pytest.mark.parametrize(
    "landmarks, match",
    [
        ("floats", "integer"),
        ("float_lists", "integer"),
        ("chrom", "integer"),
        ("float_arrays", "integer"),
        ("nested_arrays", "integer"),
        ("too_big", "int32"),
        ("absent", "absent"),
        (np.zeros((_BED.height, 1)), "integer"),
        (np.zeros(_BED.height, np.int32), "n_regions, K"),
        (np.zeros((_BED.height - 1, 1), np.int32), "n_regions, K"),
        (np.full((_BED.height, 1), 2**31), "int32"),
        (np.full((_BED.height, 1), -(2**31) - 1), "int32"),
        (np.full((_BED.height, 1), 2**63, np.uint64), "int32"),
    ],
)
def test_bad_values_raise(written, src, landmarks, match):
    ds = _open3(written, src[1]).with_region_columns(
        floats=pl.lit(1.0),
        float_lists=pl.Series([[1.0]] * _BED.height),
        too_big=pl.lit(2**31),
        float_arrays=pl.Series(np.ones((_BED.height, 2))),
        nested_arrays=pl.Series(np.ones((_BED.height, 2, 2), np.int64)),
    )
    with pytest.raises(ValueError, match=match):
        ds.with_landmarks(landmarks)


@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
def test_deferred_pos_equals_eager(written, src, output_length, deterministic):
    eager, deferred = (
        _with_sites(
            _configure(_open3(written, src[1]), output_length, 3, deterministic, True)
        )
        for _ in range(2)
    )
    deferred = deferred.with_seqs(gvl.HapOpt(deferred=True))
    for _ in range(2):
        want = eager[:, :][1]
        payload, pos = deferred[:, :]
        assert isinstance(payload, gvl.HapPayload)
        np.testing.assert_array_equal(pos, want)
        assert (pos[_NEG] >= 0).any() and (pos[~_NEG] >= 0).any()


@pytest.mark.parametrize("output_length", ["ragged", "variable", 50])
@pytest.mark.parametrize("realign", [True, False])
def test_tracks(written_tracks, src, output_length, realign):
    ds = _with_sites(_open3(written_tracks, src[1])).with_tracks("bw")
    ds = ds.with_settings(realign_tracks=realign).with_len(output_length)
    haps, tracks, pos = ds[:, :]
    want_haps, want_pos = ds.with_tracks(False)[:, :]
    _assert_same(haps, want_haps)
    np.testing.assert_array_equal(pos, want_pos)
    _assert_same(tracks, ds.with_landmarks(None)[:, :][1])
    if not (realign and output_length == 50):
        return
    # pos indexes the realigned track: it holds the value of the landmark's own base.
    r, s, p, k = np.nonzero(pos >= 0)
    g = _COORDS[r, k]
    contig = np.array([list(_REF).index(c) for c in _BED["chrom"]])[r]
    want = np.where(g % 7 == 3, 0, 1000 * contig + g + 0.25 * s + 1)
    got = tracks.reshape(_BED.height, _N_SAMPLES, _PLOIDY, 50)[r, s, p, pos[r, s, p, k]]
    # Past the region end a fixed-length track may read 0 (nothing was stored there).
    stored = g < _BED["chromEnd"].to_numpy()[r]
    assert stored.sum() > 1000
    np.testing.assert_allclose(got[stored], want[stored])


_WINDOWS = gvl.VarWindowOpt(flank_length=2, token_alphabet=b"ACGT", unknown_token=4)

# setting -> (apply it to a dataset, what the error names)
_UNSUPPORTED = {
    "spliced": (lambda ds: ds.with_settings(splice_info=_SPLICE), "splice_info"),
    "translate": (
        lambda ds: ds.with_settings(splice_info=_SPLICE).with_seqs(
            gvl.HapOpt(deferred=True, translate=True)
        ),
        "translate",
    ),
    "reference": (lambda ds: ds.with_seqs("reference"), "'reference'"),
    "annotated": (lambda ds: ds.with_seqs("annotated"), "'annotated'"),
    "variants": (lambda ds: ds.with_seqs("variants"), "'variants'"),
    "windows": (
        lambda ds: ds.with_seqs(_WINDOWS).with_output_format("flat"),
        "'variant-windows'",
    ),
}


def _assert_refused(ds, match: str) -> None:
    """Every entry point that uses the landmarks refuses the dataset's settings."""
    with pytest.raises(ValueError, match=match):
        ds[0, 0]
    with pytest.raises(ValueError, match=match):
        ds._output_bytes_per_instance()
    with pytest.raises(ValueError, match=match):
        ds.to_dataloader()


@pytest.mark.parametrize("setting", [*_UNSUPPORTED, "svar1", "no_seqs"])
def test_unsupported_raise_in_either_order(
    setting, stores, written, written_tracks, src
):
    _, ref = src
    if setting == "svar1":  # the backend cannot change after with_landmarks
        ds = gvl.Dataset.open(written[0], reference=ref).with_seqs("haplotypes")
        with pytest.raises(ValueError, match="SVAR1"):
            ds.with_landmarks(_COORDS)
        return
    if setting == "no_seqs":
        ds = _open3(written_tracks, ref).with_tracks("bw")
        apply, match = (lambda ds: ds.with_seqs(None)), r"with_seqs\(None\)"
    else:
        ds = gvl.Dataset.from_svar3(stores[1], _SPLICE_BED, reference=ref)
        apply, match = _UNSUPPORTED[setting]
    ds = ds.with_region_columns(site=pl.col("chromStart"))
    assert isinstance(ds.with_landmarks("site")[0, 0], tuple)
    with pytest.raises(ValueError, match=match):
        apply(ds).with_landmarks("site")
    _assert_refused(apply(ds.with_landmarks("site")), match)


def test_with_len_keeps_every_field(written, src):
    """``with_len`` lists every field by hand; none may be dropped."""
    ds = _with_sites(_open3(written, src[1]))
    for length in ("ragged", "variable", 50):
        out = ds.with_len(length)
        for f in dataclasses.fields(ds):
            if f.name != "output_length":
                assert getattr(out, f.name) is getattr(ds, f.name), f.name
