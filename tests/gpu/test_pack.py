import numpy as np
import pytest

from genvarloader._gpu._pack import pack_2bit, unpack_2bit

rng = np.random.default_rng(0)


@pytest.mark.parametrize(
    "seq",
    [
        b"",
        b"A",
        b"ACGT",
        b"ACGTA",
        b"NNNNACGTNNRYacgt",
        bytes(rng.choice(np.frombuffer(b"ACGTN", np.uint8), 10_001)),
    ],
    ids=["empty", "A", "ACGT", "ACGTA", "runs-iupac-lower", "random-10001"],
)
def test_pack_roundtrip(seq):
    a = np.frombuffer(seq, np.uint8)
    packed, rs, re, rb = pack_2bit(a)
    assert packed.dtype == np.uint8 and len(packed) == (len(a) + 3) // 4
    np.testing.assert_array_equal(unpack_2bit(packed, rs, re, rb, len(a)), a)


def test_pack_bit_layout():
    packed, rs, *_ = pack_2bit(np.frombuffer(b"ACGTTGCA", np.uint8))
    assert packed.tolist() == [0b11100100, 0b00011011] and len(rs) == 0


def test_runs_are_maximal_same_byte():
    _, rs, re, rb = pack_2bit(np.frombuffer(b"ANNNRRNA", np.uint8))
    assert rs.tolist() == [1, 4, 6] and re.tolist() == [4, 6, 7] and bytes(rb) == b"NRN"


def test_runs_merge_across_chunks():
    """Packing and runs are identical whatever chunk size is used."""
    a = np.frombuffer(
        bytes(rng.choice(np.frombuffer(b"ACGTNNNR", np.uint8), 4099)), np.uint8
    )
    whole = pack_2bit(a)
    chunked = pack_2bit(a, chunk_size=8)
    for x, y in zip(whole, chunked):
        np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(unpack_2bit(*chunked, len(a)), a)
