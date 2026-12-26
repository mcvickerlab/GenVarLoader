"""``PairDataset``: element ``i`` is ``dataset[r_idx[i], s_idx[i]]``."""

from __future__ import annotations

import subprocess
from pathlib import Path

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


def test_batched_rows_match_single_reads(written, src):
    # A different offset in each region, so that the positions differ too.
    coords = _COORDS + np.arange(_BED.height)[:, None]
    ds = _open(written, src).with_seqs("haplotypes").with_landmarks(coords)
    # Distinct regions and distinct samples.
    pairs = gvl.PairDataset(ds, [0, 4, 10], [0, 1, 2])
    order = [2, 0, 1, 2]
    singles = [pairs[i] for i in range(len(pairs))]
    reads = [(haps.to_ak().to_list(), pos.tolist()) for haps, pos in singles]
    for x, y in ((0, 1), (0, 2), (1, 2)):
        assert reads[x][0] != reads[y][0]
        assert reads[x][1] != reads[y][1]
    haps, pos = pairs[order]
    for k, i in enumerate(order):
        assert (haps[k].to_ak().to_list(), pos[k].tolist()) == reads[i]


# ---- from_svar3 ----

# Indices into _BED and the store's samples. Shuffled, so that first-seen region and
# sample order differ from the BED's sorted order, and both contigs are interleaved.
_TR = np.concatenate([[13, 2, 11, 0, 13], _R])
_TS = np.concatenate([[2, 0, 2, 1, 2], _S])


def _table(r=_TR, s=_TS, names=("S0", "S1", "S2")) -> pl.DataFrame:
    """A pair table of ``_BED``'s regions ``r`` and samples ``s``."""
    return _BED[r].with_columns(
        sample=pl.Series(np.array(names)[s]),
        label=pl.Series(np.arange(len(r))),
    )


def _grid(stores, src, bed=_BED, **kwargs) -> gvl.Dataset:
    return gvl.Dataset.from_svar3(stores[1], bed, src[1], **kwargs)


def _from(stores, src, table, **kwargs) -> gvl.PairDataset:
    return gvl.PairDataset.from_svar3(stores[1], table, src[1], **kwargs)


def test_from_svar3_matches_grid(stores, src):
    table = _table()
    pairs = _from(stores, src, table)
    grid = _grid(stores, src)
    assert len(pairs) == table.height
    for i in range(len(pairs)):
        _same(pairs[i], grid[int(_TR[i]), int(_TS[i])])
    _same(pairs[:], grid[_TR, _TS])
    assert pairs.table is not None and pairs.table.equals(table)


def test_merges_regions_and_samples(stores, src):
    r, s = np.array([13, 2, 13, 2, 13]), np.array([2, 0, 0, 0, 2])
    pairs = _from(stores, src, _table(r, s))
    assert pairs.dataset.shape == (2, 2)
    # First-seen order.
    assert pairs.dataset.samples == ["S2", "S0"]
    assert pairs.dataset.regions["chromStart"].to_list() == [
        _BED["chromStart"][13],
        _BED["chromStart"][2],
    ]
    np.testing.assert_array_equal(pairs.r_idx, [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(pairs.s_idx, [0, 1, 1, 1, 0])


def test_same_coordinates_different_strand_or_landmarks_stay_separate(stores, src):
    # (strand, landmark) of each row; all rows have the same coordinates.
    rows = [("-", 9), ("+", 30), ("+", 9), ("-", 30), ("+", 30), ("-", 9), ("+", None)]
    table = pl.DataFrame(
        {
            "chrom": "chr1",
            "chromStart": 5,
            "chromEnd": 55,
            "strand": [strand for strand, _ in rows],
            "sample": "S0",
            "site": [site for _, site in rows],
        }
    )
    pairs = _from(stores, src, table, landmarks="site")
    assert pairs.dataset.n_regions == 5
    np.testing.assert_array_equal(pairs.r_idx, [0, 1, 2, 3, 1, 0, 4])
    for i, (strand, site) in enumerate(rows):
        bed = table.head(1).with_columns(strand=pl.lit(strand))
        coords = np.array([[-1 if site is None else site]])
        want = _grid(stores, src, bed).with_landmarks(coords)
        _same(pairs[i], want[0, 0])


@pytest.mark.parametrize("suffix", ["csv", "tsv", "txt", "parquet", "arrow", "ipc"])
def test_table_formats(stores, src, tmp_path, suffix):
    table = _table().with_columns(site=pl.col("chromStart") + 3)
    path = tmp_path / f"pairs.{suffix}"
    if suffix == "parquet":
        table.write_parquet(path)
    elif suffix in ("arrow", "ipc"):
        table.write_ipc(path)
    else:
        table.write_csv(path, separator="," if suffix == "csv" else "\t")
    pairs = _from(stores, src, path, landmarks="site")
    _same(pairs[:], _from(stores, src, table, landmarks="site")[:])
    assert pairs.table is not None and pairs.table.equals(table)


def test_list_landmarks_from_parquet(stores, src, tmp_path):
    sites = [[int(x), int(x) + 4][: i % 3] for i, x in enumerate(_BED["chromStart"])]
    table = _table().with_columns(
        sites=pl.Series([sites[r] for r in _TR], dtype=pl.List(pl.Int64))
    )
    path = tmp_path / "pairs.parquet"
    table.write_parquet(path)
    pairs = _from(stores, src, path, landmarks="sites")
    bed = _BED.with_columns(sites=pl.Series(sites, dtype=pl.List(pl.Int64)))
    got = pairs[:]
    _same(got, _grid(stores, src, bed).with_landmarks("sites")[_TR, _TS])
    assert got[1].shape == (len(_TR), 2, 2)


@pytest.mark.parametrize("row", [[], None], ids=["empty", "null"])
def test_no_row_has_a_landmark(stores, src, row):
    dtype = pl.List(pl.Int64)
    table = _table().with_columns(sites=pl.Series([row] * len(_TR), dtype=dtype))
    pairs = _from(stores, src, table, landmarks="sites")
    bed = _BED.with_columns(sites=pl.Series([row] * _BED.height, dtype=dtype))
    got = pairs[:]
    _same(got, _grid(stores, src, bed).with_landmarks("sites")[_TR, _TS])
    assert got[1].shape == (len(_TR), 2, 0)


@pytest.fixture(scope="module")
def numbered_store(src, tmp_path_factory) -> Path:
    """The parity store with its samples renamed to numbers."""
    d = tmp_path_factory.mktemp("svar3_pairs_numbered")
    vcf = d / "in.vcf"
    vcf.write_text(_parity._vcf_text().replace("S0\tS1\tS2", "1001\t0002\t1003"))
    bcf = d / "in.bcf"
    subprocess.run(
        ["bcftools", "norm", "-f", str(src[1]), "-Ob", "-o", str(bcf), str(vcf)],
        check=True,
    )
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    return _parity._svar3_from(bcf, src[1], d / "store.svar3")


def test_integer_samples(numbered_store, stores, src):
    s = np.where(_TS == 1, 2, _TS)  # "0002" is not an integer
    table = _table(_TR, s).with_columns(
        sample=pl.Series(np.array([1001, 2, 1003])[s], dtype=pl.Int64)
    )
    pairs = gvl.PairDataset.from_svar3(numbered_store, table, src[1])
    assert sorted(pairs.dataset.samples) == ["1001", "1003"]
    _same(pairs[:], _grid(stores, src)[_TR, s])
    assert pairs.table is not None and pairs.table.equals(table)


def test_integer_chrom(stores, src):
    keep = _BED["chrom"].to_numpy()[_TR] != "chr3"
    r, s = _TR[keep], _TS[keep]
    table = _table(r, s).with_columns(
        pl.col("chrom").str.strip_prefix("chr").cast(pl.Int64)
    )
    pairs = _from(stores, src, table)
    _same(pairs[:], _grid(stores, src)[r, s])
    assert pairs.table is not None and pairs.table.equals(table)


def test_whole_float_coordinates(stores, src):
    # As pandas makes them; ``Dataset.from_svar3`` takes them too.
    table = _table().with_columns(pl.col("chromStart", "chromEnd").cast(pl.Float64))
    _same(_from(stores, src, table)[:], _grid(stores, src)[_TR, _TS])


def test_empty_region(stores, src):
    # ``gvl.write`` and ``Dataset.from_svar3`` take chromEnd == chromStart.
    bed = _BED[[2]].with_columns(chromEnd=pl.col("chromStart"))
    table = bed.with_columns(sample=pl.lit("S1"))
    haps = _from(stores, src, table)[:]
    _same(haps, _grid(stores, src, bed)[[0], [1]])
    assert haps.to_ak().to_list() == [[b"", b""]]


def test_csv_reads_sample_and_chrom_as_strings(numbered_store, stores, src, tmp_path):
    # As integers, "0002" would lose its zeros and contig "1" would not be a name.
    table = _table(names=("1001", "0002", "1003")).with_columns(
        chrom=pl.col("chrom").str.strip_prefix("chr")
    )
    table = table.filter(pl.col("chrom").is_in(["1", "2"]))
    path = tmp_path / "pairs.csv"
    table.write_csv(path)
    pairs = gvl.PairDataset.from_svar3(numbered_store, path, src[1])
    keep = _BED["chrom"].to_numpy()[_TR] != "chr3"
    _same(pairs[:], _grid(stores, src)[_TR[keep], _TS[keep]])


def _with_null(column: str) -> pl.DataFrame:
    return _table().with_columns(
        pl.when(pl.int_range(pl.len()) != 3).then(pl.col(column)).alias(column)
    )


def _with(row: int, **values) -> pl.DataFrame:
    """``_table()`` with other values in one row."""
    return _table().with_columns(
        pl.when(pl.int_range(pl.len()) == row)
        .then(pl.lit(value))
        .otherwise(pl.col(column))
        .alias(column)
        for column, value in values.items()
    )


@pytest.mark.parametrize(
    "table, match",
    [
        *(
            (_table().drop(c), f"'{c}'")
            for c in ("chrom", "chromStart", "chromEnd", "sample")
        ),
        (_table().with_columns(sample=pl.lit("nobody")), "nobody"),
        *(
            (_with_null(c), f"'{c}'")
            for c in ("chrom", "chromStart", "chromEnd", "sample", "strand")
        ),
        (_table().clear(), "empty"),
        (_with(3, strand="*"), r"'strand'.*'\*'"),
        (_table().with_columns(strand=pl.lit(1)), r"'strand'.*'1'"),
        *(
            (_with(3, **{c: value}), f"'{c}'.*integers")
            for c in ("chromStart", "chromEnd")
            for value in (20.5, float("nan"), float("inf"))
        ),
        (_table().with_columns(pl.col("chromEnd").cast(pl.String)), "'chromEnd'.*int"),
        (_with(3, chromEnd=-1), "'chromEnd'.*'chromStart'.*row 3"),
        (_with(3, chromStart=2**31, chromEnd=2**31 + 10), "'chromStart'.*int32.*row 3"),
        (_with(3, chromEnd=2**31), "'chromEnd'.*int32.*row 3"),
        (_with(3, chromStart=-(2**31) - 1), "'chromStart'.*int32.*row 3"),
        (_with(3, chromEnd=float(2**31)), "'chromEnd'.*int32.*row 3"),
    ],
)
def test_bad_tables_raise(stores, src, table, match):
    with pytest.raises(ValueError, match=match):
        _from(stores, src, table)


@pytest.mark.parametrize("suffix", ["csv", "tsv", "txt"])
def test_zero_byte_table_raises(stores, src, tmp_path, suffix):
    path = tmp_path / f"pairs.{suffix}"
    path.touch()
    with pytest.raises(ValueError, match="empty"):
        _from(stores, src, path)


def test_missing_landmarks_column_raises(stores, src):
    with pytest.raises(ValueError, match="nope"):
        _from(stores, src, _table(), landmarks="nope")


def test_seeded_jitter_and_shifts(stores, src):
    kwargs = dict(max_jitter=_parity._MAX_JITTER, jitter=2, deterministic=False)

    def read(rng):
        pairs = _from(stores, src, _table(), rng=rng, **kwargs)
        return pairs.with_len(40)[:]

    want = _grid(stores, src, rng=7, **kwargs).with_len(40)[_TR, _TS]
    _same(read(7), want)
    assert not np.array_equal(read(8), want)


def test_from_svar3_forwards_settings(stores, src):
    pairs = _from(stores, src, _table(), rc_neg=False, var_fields=["alt", "start"])
    ds = pairs.dataset
    assert not ds.rc_neg
    assert ds.active_var_fields == ["alt", "start"]
    want = _grid(stores, src, rc_neg=False)
    _same(pairs[:], want[_TR, _TS])
