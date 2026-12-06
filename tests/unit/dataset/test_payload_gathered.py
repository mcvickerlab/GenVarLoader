"""`_gathered`: reuse a field's data as the payload's starts/ilens only when safe."""

import numpy as np

from genvarloader._dataset._flat_variants import _gathered
from genvarloader._flat import _Flat

GLOBAL = np.array([10, 20, 30, 40, 50], np.int32)
V_IDXS = np.array([4, 0, 2], np.int64)


def _field(data):
    return _Flat.from_offsets(data, (1, 1, None), np.array([0, len(data)], np.int64))


def test_reuses_matching_field_data():
    data = GLOBAL[V_IDXS]
    out = _gathered(_field(data), GLOBAL, V_IDXS)
    assert out is data


def test_gathers_without_field():
    np.testing.assert_array_equal(_gathered(None, GLOBAL, V_IDXS), [50, 10, 30])


def test_gathers_on_dtype_mismatch():
    out = _gathered(_field(GLOBAL[V_IDXS].astype(np.int64)), GLOBAL, V_IDXS)
    assert out.dtype == np.int32
    np.testing.assert_array_equal(out, [50, 10, 30])


def test_gathers_when_field_has_dummy_rows():
    # A dummy-filled field has more entries than selected variants.
    data = np.array([50, 0, 10, 30], np.int32)
    out = _gathered(_field(data), GLOBAL, V_IDXS)
    assert out is not data
    np.testing.assert_array_equal(out, [50, 10, 30])
