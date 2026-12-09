"""``execute_segments_cpu`` rejects plans whose segments do not tile each row."""

import numpy as np
import pytest
from genvarloader._gpu._hap_exec import SEG_PAD, SEG_REF, execute_segments_cpu

REF = np.frombuffer(b"ACGTACGTAC", np.uint8)
OFFSETS = np.array([0, 10], np.int64)


def _plan(seg_out, seg_len, row_len, rso):
    n = len(seg_out)
    return {
        "seg_out": np.array(seg_out, np.int64),
        "seg_len": np.array(seg_len, np.int32),
        "seg_kind": np.array([SEG_REF, SEG_PAD] * n, np.uint8)[:n],
        "seg_src": np.zeros(n, np.int64),
        "row_seg_offsets": np.array(rso, np.int64),
        "row_len": np.array(row_len, np.int64),
        "alt_pool": np.zeros(0, np.uint8),
    }


def test_valid_plan_runs():
    # Row 0: REF[0,3) + PAD 2; row 1 empty; row 2: REF[0,4).
    plan = _plan([0, 3, 0], [3, 2, 4], [5, 0, 4], [0, 2, 2, 3])
    plan["seg_kind"] = np.array([SEG_REF, SEG_PAD, SEG_REF], np.uint8)
    data, off = execute_segments_cpu(plan, REF, OFFSETS, ord("N"))
    assert data.tobytes() == b"ACGNNACGT"
    assert off.tolist() == [0, 5, 5, 9]


@pytest.mark.parametrize(
    "seg_out, seg_len, row_len, rso",
    [
        ([0, 4], [3, 2], [6], [0, 2]),  # gap between segments
        ([0, 2], [3, 2], [5], [0, 2]),  # overlap
        ([0, 3], [3, 2], [6], [0, 2]),  # segments short of row_len
        ([0, 3], [3, 2], [4], [0, 2]),  # segments past row_len
        ([1, 3], [2, 2], [5], [0, 2]),  # first segment not at 0
        ([3, 0], [2, 3], [5], [0, 2]),  # out of order
        ([0], [3], [3, 0], [0, 1]),  # row_seg_offsets too short
    ],
)
def test_untiled_plan_raises(seg_out, seg_len, row_len, rso):
    with pytest.raises(ValueError, match="tile"):
        execute_segments_cpu(
            _plan(seg_out, seg_len, row_len, rso), REF, OFFSETS, ord("N")
        )
