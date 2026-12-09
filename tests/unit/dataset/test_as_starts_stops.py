import numpy as np
from genvarloader._dataset._genotypes import _as_starts_stops


def _expected(o):
    o = np.asarray(o, np.int64)
    return np.stack([o[:-1], o[1:]])


def test_1d_int64_zero_copy():
    o = np.arange(11, dtype=np.int64) * 3
    r = _as_starts_stops(o)
    assert r.shape == (2, 10) and r.dtype == np.int64
    assert np.shares_memory(r, o)
    np.testing.assert_array_equal(r, _expected(o))


def test_1d_view_is_readonly():
    r = _as_starts_stops(np.arange(5, dtype=np.int64))
    assert r.flags.writeable is False


def test_1d_memmap_zero_copy(tmp_path):
    p = tmp_path / "o.npy"
    np.arange(6, dtype=np.int64).tofile(p)
    o = np.memmap(p, dtype=np.int64, mode="r")
    r = _as_starts_stops(o)
    assert np.shares_memory(r, o)
    np.testing.assert_array_equal(r, _expected(o))


def test_1d_noncontiguous_values():
    base = np.arange(20, dtype=np.int64)
    o = base[::2]
    np.testing.assert_array_equal(_as_starts_stops(o), _expected(o))


def test_2d_int64_passthrough():
    s = np.ascontiguousarray(_expected(np.arange(7)))
    assert np.shares_memory(_as_starts_stops(s), s)


def test_idempotent_no_copy():
    o = np.arange(9, dtype=np.int64)
    r2 = _as_starts_stops(_as_starts_stops(o))
    assert np.shares_memory(r2, o)
    np.testing.assert_array_equal(r2, _expected(o))


def test_non_int64_converted():
    o = np.array([0, 2, 5, 9], dtype=np.int32)
    r = _as_starts_stops(o)
    assert r.dtype == np.int64
    np.testing.assert_array_equal(r, _expected(o))


def test_single_offset_gives_zero_rows():
    r = _as_starts_stops(np.array([0], dtype=np.int64))
    assert r.shape == (2, 0)


def test_empty_1d_gives_zero_rows():
    r = _as_starts_stops(np.array([], dtype=np.int64))
    assert r.shape == (2, 0)


def test_2d_non_int64_converted():
    o = np.array([[0, 2, 5], [2, 5, 9]], dtype=np.int32)
    r = _as_starts_stops(o)
    assert r.dtype == np.int64
    np.testing.assert_array_equal(r, o)
