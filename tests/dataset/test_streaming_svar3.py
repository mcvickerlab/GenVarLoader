"""``StreamingDataset(variants="*.svar3")`` (issue #463).

The oracles are ``Dataset.from_svar3`` (write-free) and the same store written with
``gvl.write`` and reopened with ``Dataset.open``: every streamed batch must be
byte-identical to the oracle queried with the same ``(region, sample)`` index arrays.
Streaming has no strand handling, so oracles run with ``rc_neg=False``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import genvarloader as gvl
from tests.dataset import test_svar3_dataset as _parity
from tests.dataset.test_svar3_dataset import _BED, _MAX_JITTER

src = _parity.src
stores = _parity.stores
written = _parity.written

_PLOIDY = 2


def _sorted_samples(svar3: Path) -> list[str]:
    from genoray import SparseVar3

    return sorted(SparseVar3(svar3).available_samples)


def _oracle(which: str, stores, written, ref: Path):
    """The SVAR3 oracle, samples in sorted order (streaming's `samples` order)."""
    svar3 = stores[1]
    if which == "written":
        ds = gvl.Dataset.open(written[1], reference=ref, rc_neg=False)
        return ds.subset_to(samples=_sorted_samples(svar3))
    return gvl.Dataset.from_svar3(
        svar3,
        _BED,
        reference=ref,
        max_jitter=_MAX_JITTER,
        samples=_sorted_samples(svar3),
        rc_neg=False,
    )


def _stream(stores, ref: Path, **kw) -> gvl.StreamingDataset:
    return gvl.StreamingDataset(_BED, reference=ref, variants=stores[1], **kw)


def _assert_ragged_same(got, exp) -> None:
    if isinstance(exp, np.ndarray):  # fixed-length oracle (with_len(int)) is dense
        got = got.to_padded(b"N")
        assert got.shape == exp.shape, (got.shape, exp.shape)
        assert np.array_equal(got.view("u1"), exp.view("u1"))
        return
    assert got.shape == exp.shape, (got.shape, exp.shape)
    assert np.array_equal(np.asarray(got.offsets), np.asarray(exp.offsets))
    assert np.array_equal(
        np.asarray(got.data).view("u1"), np.asarray(exp.data).view("u1")
    )


def _assert_variants_same(got, exp) -> int:
    n = 0
    for name in ("alt", "ilen", "start"):
        g, e = getattr(got, name), getattr(exp, name)
        assert g.shape == e.shape, name
        assert np.array_equal(np.asarray(g.lengths), np.asarray(e.lengths)), name
    n_rows = got.start.shape[0]
    for b in range(n_rows):
        for h in range(_PLOIDY):
            assert list(got.alt[b][h]) == list(exp.alt[b][h])
            for name in ("ilen", "start"):
                assert np.array_equal(
                    np.asarray(getattr(got, name)[b][h]),
                    np.asarray(getattr(exp, name)[b][h]),
                )
            n += len(list(got.alt[b][h]))
    return n


def _assert_dict_same(got: dict, exp: dict) -> int:
    assert set(got) == set(exp)
    for k in got:
        assert got[k].shape == exp[k].shape, k
        fill = np.iinfo(got[k].dtype).max if got[k].dtype.kind in "iu" else -1
        assert np.array_equal(got[k].to_padded(fill), exp[k].to_padded(fill)), k
    return int(np.asarray(got["start"].lengths).sum())


def _drive(sds, oracle, batch_size: int, check) -> tuple[set, int]:
    seen: set[tuple[int, int]] = set()
    total = 0
    for data, r_idx, s_idx in sds.to_iter(batch_size=batch_size, return_indices=True):
        r, s = np.asarray(r_idx), np.asarray(s_idx)
        out = check(data, oracle[r, s])
        total += out or 0
        seen.update(zip(r.tolist(), s.tolist()))
    return seen, total


def _all_cells(sds) -> set[tuple[int, int]]:
    return {(r, s) for r in range(sds.shape[0]) for s in range(sds.shape[1])}


@pytest.mark.parametrize("which", ["from_svar3", "written"])
@pytest.mark.parametrize("batch_size", [1, 5, 64])
def test_haplotypes_match(src, stores, written, which, batch_size):
    _, ref = src
    sds = _stream(stores, ref).with_seqs("haplotypes")
    assert sds.samples == _sorted_samples(stores[1])
    oracle = _oracle(which, stores, written, ref).with_seqs("haplotypes")
    seen, _ = _drive(sds, oracle, batch_size, _assert_ragged_same)
    assert seen == _all_cells(sds)


@pytest.mark.parametrize("length", [50, 7])
def test_with_len_matches(src, stores, written, length):
    _, ref = src
    sds = _stream(stores, ref).with_seqs("haplotypes").with_len(length)
    oracle = _oracle("from_svar3", stores, written, ref).with_len(length)
    seen, _ = _drive(sds, oracle, 8, _assert_ragged_same)
    assert seen == _all_cells(sds)


@pytest.mark.parametrize("max_mem", ["512MB", 3 * _PLOIDY * 16 * 2])
def test_window_chunking_does_not_change_output(src, stores, written, max_mem):
    """A tiny `max_mem` forces many (region, sample) windows; output is unchanged."""
    _, ref = src
    sds = _stream(stores, ref, max_mem=max_mem).with_seqs("haplotypes")
    if max_mem != "512MB":
        assert sds._window_regions * sds._window_samples < len(sds)
    oracle = _oracle("from_svar3", stores, written, ref).with_seqs("haplotypes")
    seen, _ = _drive(sds, oracle, 4, _assert_ragged_same)
    assert seen == _all_cells(sds)
    assert sds.n_batches(4) == sum(1 for _ in sds.to_iter(batch_size=4))


@pytest.mark.parametrize("which", ["from_svar3", "written"])
@pytest.mark.parametrize(
    "fields", [None, ["alt", "ilen", "start", "ref"]], ids=["default", "ref"]
)
def test_variants_match(src, stores, written, which, fields):
    _, ref = src
    sds = _stream(stores, ref).with_seqs("variants")
    oracle = _oracle(which, stores, written, ref).with_seqs("variants")
    if fields is not None:
        sds = sds.with_settings(var_fields=fields)
        oracle = oracle.with_settings(var_fields=fields)
    seen, total = _drive(sds, oracle, 7, _assert_variants_same)
    assert seen == _all_cells(sds)
    assert total > 0, "vacuous pass"


@pytest.mark.parametrize(
    "ref_mode,alt_mode", [("window", "window"), ("allele", "allele")]
)
def test_variant_windows_match(src, stores, written, ref_mode, alt_mode):
    _, ref = src
    opt = gvl.VarWindowOpt(
        flank_length=8,
        token_alphabet=b"ACGT",
        unknown_token=4,
        ref=ref_mode,
        alt=alt_mode,
    )
    sds = _stream(stores, ref).with_seqs("variant-windows", opt)
    oracle = (
        _oracle("from_svar3", stores, written, ref)
        .with_output_format("flat")
        .with_seqs(opt)
    )
    seen, total = _drive(
        sds, oracle, 6, lambda got, exp: _assert_dict_same(got, exp.to_ragged())
    )
    assert seen == _all_cells(sds)
    assert total > 0


def test_jitter_translates_regions(src, stores, written):
    """`jitter>0` translates each region by one per-region offset (reproducible)."""
    _, ref = src
    j = 3
    sds = _stream(stores, ref, jitter=j).with_settings(rng=7)
    runs = [
        [
            np.asarray(d.data).tobytes()
            for d in sds.to_iter(batch_size=16, return_indices=False)
        ]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    # Oracle: the same offsets drawn by streaming, applied to the BED.
    offs = np.random.default_rng(7).integers(-j, j + 1, size=_BED.height)
    starts = np.maximum(_BED["chromStart"].to_numpy() + offs, 0)
    widths = (_BED["chromEnd"] - _BED["chromStart"]).to_numpy()
    import polars as pl

    shifted = _BED.with_columns(
        chromStart=pl.Series(starts), chromEnd=pl.Series(starts + widths)
    )
    oracle = gvl.Dataset.from_svar3(
        stores[1],
        shifted,
        reference=ref,
        samples=_sorted_samples(stores[1]),
        rc_neg=False,
    ).with_seqs("haplotypes")
    seen, _ = _drive(sds, oracle, 16, _assert_ragged_same)
    assert seen == _all_cells(sds)


def test_jitter_variants_and_len(src, stores):
    _, ref = src
    sds = _stream(stores, ref, jitter=3).with_settings(rng=1).with_seqs("variants")
    assert sum(1 for _ in sds.to_iter(batch_size=16)) == sds.n_batches(16)
    sds = _stream(stores, ref, jitter=3).with_settings(rng=1).with_len(50)
    for d in sds.to_iter(batch_size=16, return_indices=False):
        assert np.all(np.asarray(d.lengths) == 50)


def test_rejections(src, stores):
    _, ref = src
    base = _stream(stores, ref)
    with pytest.raises(ValueError, match="annotated"):
        next(iter(base.with_seqs("annotated").to_iter(batch_size=4)))
    with pytest.raises(ValueError, match="AF|af"):
        next(
            iter(
                base.with_seqs("variants")
                .with_settings(min_af=0.1)
                .to_iter(batch_size=4)
            )
        )
    with pytest.raises(ValueError, match="reference"):
        gvl.StreamingDataset(_BED, variants=stores[1])
    with pytest.raises(ValueError, match="var_fields"):
        base.with_seqs("variants").with_settings(var_fields=["nope"])


@pytest.fixture(scope="module")
def cold_store(stores, tmp_path_factory) -> Path:
    """A cold (compressed) copy of the SVAR3 store (genoray#239 cold tier).

    Skips when the installed genoray has no ``SparseVar3.compress``; xfails when the
    Python genoray can write cold stores but the Rust ``genoray_core`` GenVarLoader
    links cannot yet read them (it needs a pin at a release containing #239).
    """
    from genoray import SparseVar3

    if not hasattr(SparseVar3, "compress"):
        pytest.skip("installed genoray has no SparseVar3.compress (genoray#239)")
    cold = tmp_path_factory.mktemp("svar3_cold") / "cold.svar3"
    SparseVar3(stores[1]).compress(cold)
    try:
        from genvarloader.genvarloader import Svar3Store

        Svar3Store(str(cold))
    except (OSError, ValueError) as e:
        assert "cold_chunks" in str(e)
        pytest.xfail(f"linked genoray_core cannot read cold stores: {e}")
    return cold


def test_cold_store_streams_identically(src, stores, cold_store):
    _, ref = src
    hot = _stream(stores, ref).with_seqs("haplotypes")
    cold = gvl.StreamingDataset(_BED, reference=ref, variants=cold_store).with_seqs(
        "haplotypes"
    )
    n = 0
    for (a, ra, sa), (b, rb, sb) in zip(
        hot.to_iter(batch_size=8, return_indices=True),
        cold.to_iter(batch_size=8, return_indices=True),
    ):
        assert np.array_equal(ra, rb) and np.array_equal(sa, sb)
        _assert_ragged_same(b, a)
        n += len(ra)
    assert n == len(hot)


def test_cold_store_variants_and_from_svar3(src, stores, cold_store):
    _, ref = src
    kw = dict(reference=ref, max_jitter=_MAX_JITTER, rc_neg=False)
    hot_ds = gvl.Dataset.from_svar3(stores[1], _BED, **kw).with_seqs("variants")
    cold_ds = gvl.Dataset.from_svar3(cold_store, _BED, **kw).with_seqs("variants")
    r, s = np.repeat(np.arange(len(_BED)), 3), np.tile(np.arange(3), len(_BED))
    assert _assert_variants_same(cold_ds[r, s], hot_ds[r, s]) > 0
    sds = gvl.StreamingDataset(_BED, reference=ref, variants=cold_store).with_seqs(
        "variants"
    )
    oracle = gvl.Dataset.from_svar3(
        stores[1], _BED, samples=_sorted_samples(stores[1]), **kw
    ).with_seqs("variants")
    _, total = _drive(sds, oracle, 8, _assert_variants_same)
    assert total > 0


written_tracks = _parity.written_tracks


def _bigwigs(written_tracks) -> gvl.BigWigs:
    d = written_tracks[1].parent
    return gvl.BigWigs("bw", {f"S{i}": str(d / f"S{i}.bw") for i in range(3)})


def _assert_tracks_same(got, exp) -> None:
    if isinstance(exp, np.ndarray):  # with_len(int): dense on both sides
        assert np.array_equal(np.asarray(got), exp)
        return
    assert got.shape == exp.shape, (got.shape, exp.shape)
    assert np.array_equal(np.asarray(got.lengths), np.asarray(exp.lengths))
    assert np.array_equal(
        np.asarray(got.to_packed().data), np.asarray(exp.to_packed().data)
    )


def _mixed_check(data, exp) -> None:
    _assert_ragged_same(data[0], exp[0])
    _assert_tracks_same(data[1], exp[1])


@pytest.mark.parametrize("batch_size", [1, 5, 64])
def test_realigned_tracks_match_written(src, stores, written_tracks, batch_size):
    _, ref = src
    sds = _stream(stores, ref, tracks=_bigwigs(written_tracks)).with_seqs("haplotypes")
    oracle = gvl.Dataset.open(written_tracks[1], reference=ref, rc_neg=False)
    oracle = oracle.with_tracks("bw")
    seen, _ = _drive(sds, oracle, batch_size, _mixed_check)
    assert seen == _all_cells(sds)


def test_realigned_tracks_with_len(src, stores, written_tracks):
    """Fixed length: haplotypes always match; tracks match wherever no deletion
    shortens a haplotype below the region. Past a deletion-shrunk haplotype's
    natural length streaming zero-fills (issue #398), while this fixture's written
    dataset (``extend_to_length=True``, ``max_jitter>0``) may hold signal out to its
    stored extent -- the documented #376 difference -- so any mismatch must be a
    streaming zero."""
    _, ref = src
    length = 50
    sds = _stream(stores, ref, tracks=_bigwigs(written_tracks)).with_len(length)
    oracle = gvl.Dataset.open(written_tracks[1], reference=ref, rc_neg=False)
    oracle = oracle.with_tracks("bw").with_len(length)
    region_len = (_BED["chromEnd"] - _BED["chromStart"]).to_numpy()
    n_exact = 0
    for data, r_idx, s_idx in sds.to_iter(batch_size=8, return_indices=True):
        r, s = np.asarray(r_idx), np.asarray(s_idx)
        exp_h, exp_t = oracle[r, s]
        _assert_ragged_same(data[0], exp_h)
        got_t = np.asarray(data[1])
        assert got_t.shape == np.asarray(exp_t).shape
        no_del = (oracle.haplotype_lengths(r, s) >= region_len[r, None]).all(1)
        exp_t = np.asarray(exp_t)
        assert np.array_equal(got_t[no_del], exp_t[no_del])
        assert (got_t[got_t != exp_t] == 0).all()
        n_exact += int(no_del.sum())
    assert n_exact > 0


def test_unrealigned_tracks_and_unsupported_combos(src, stores, written_tracks):
    _, ref = src
    tracks = _bigwigs(written_tracks)
    sds = _stream(stores, ref, tracks=tracks).with_settings(realign_tracks=False)
    for data, _, _ in sds.to_iter(batch_size=8, return_indices=True):
        assert data[1].shape[1] == 1
    with pytest.raises(NotImplementedError, match="tracks="):
        next(iter(_stream(stores, ref, tracks=tracks).with_seqs("variants").to_iter(4)))
    with pytest.raises(ValueError, match="realign_tracks"):
        sds = _stream(stores, ref, tracks=tracks).with_seqs(
            "variant-windows",
            gvl.VarWindowOpt(flank_length=8, token_alphabet=b"ACGT", unknown_token=4),
        )
        next(iter(sds.to_iter(4)))


@pytest.mark.parametrize("seed", [0, 7])
def test_jitter_with_realigned_tracks(src, stores, written_tracks, seed):
    """Jitter + re-aligned tracks (issue #383): both halves equal an un-jittered
    stream over the BED translated by the stream's own per-region offsets."""
    import polars as pl

    _, ref = src
    j = 3
    tracks = _bigwigs(written_tracks)
    sds = _stream(stores, ref, tracks=tracks, jitter=j).with_settings(rng=seed)
    offs = sds._region_jitter_offsets(sds._rng_gen())
    # `_region_jitter_offsets` is indexed in sorted-region order; map to BED rows.
    bed_offs = np.empty_like(offs)
    bed_offs[sds._sort_order] = offs
    assert (bed_offs != 0).any()
    base = _BED["chromStart"].to_numpy().astype(np.int64)
    bed_offs = np.maximum(bed_offs, -base)  # `_jitter_region_bounds` clamps start >= 0
    starts = base + bed_offs
    widths = (_BED["chromEnd"] - _BED["chromStart"]).to_numpy()
    shifted = _BED.with_columns(
        chromStart=pl.Series(starts), chromEnd=pl.Series(starts + widths)
    )
    plain = gvl.StreamingDataset(
        shifted, reference=ref, variants=stores[1], tracks=tracks
    )
    exp = {
        (int(r), int(s)): (h, t)
        for (h_b, t_b), rr, ss in plain.to_iter(batch_size=1, return_indices=True)
        for h, t, r, s in [(h_b, t_b, rr[0], ss[0])]
    }
    n = 0
    for (h_b, t_b), rr, ss in sds.to_iter(batch_size=1, return_indices=True):
        h, t = exp[(int(rr[0]), int(ss[0]))]
        _assert_ragged_same(h_b, h)
        _assert_tracks_same(t_b, t)
        n += 1
    assert n == len(_all_cells(sds))
