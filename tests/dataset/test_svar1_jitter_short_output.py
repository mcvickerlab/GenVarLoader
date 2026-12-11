"""SVAR1 haplotypes when the jittered leading pad is longer than the output.

With ``max_jitter = jitter = 10`` a region starting at position 0 can be
jittered to ``ref_start = -10``, a 10-byte leading pad. With a fixed output
length shorter than that pad (7 or 9) the reconstruction kernel used to write
the full pad and panic ("range end index 10 out of range for slice of length
7"). The correct output is the pure-Python reference's: numpy slicing clamps
the pad to the output, so the row is all pad.

Fixed-length haplotypes are start-anchored and the kernel only truncates, so
with the same RNG seed a short output must equal the first ``L`` bytes of a
long one. That holds for every row, including the ones that are all pad.
"""

from __future__ import annotations

import numpy as np
import pytest

import genvarloader as gvl
from tests.dataset.test_svar3_dataset import _BED, src  # noqa: F401

_JITTER = 10
_SEED = 1234
_LONG = 50  # longest allowed: min region length (50) + 2 * max_jitter - 2 * jitter


@pytest.fixture(scope="module")
def svar1_jitter10(src, tmp_path_factory):  # noqa: F811
    from genoray import VCF, SparseVar

    bcf, _ = src
    d = tmp_path_factory.mktemp("svar1_jitter10")
    store = d / "store.svar"
    SparseVar.from_vcf(store, VCF(bcf), max_mem="64m", overwrite=True)
    path = d / "ds.gvl"
    gvl.write(path, _BED, variants=SparseVar(store), max_jitter=_JITTER)
    return path


def _haps(path, ref, length: int) -> np.ndarray:
    ds = (
        gvl.Dataset.open(path, reference=ref, rng=_SEED)
        .with_seqs("haplotypes")
        .with_settings(jitter=_JITTER, deterministic=True, rc_neg=False)
        .with_len(length)
    )
    return np.asarray(ds[:, :])


# 7 and 9 are shorter than the maximum leading pad (10); 25 > 2 * jitter is a
# control that never needed clamping.
@pytest.mark.parametrize("output_length", [7, 9, 25])
def test_svar1_haps_jitter_pad_longer_than_output(svar1_jitter10, src, output_length):  # noqa: F811
    _, ref = src
    short = _haps(svar1_jitter10, ref, output_length)
    long = _haps(svar1_jitter10, ref, _LONG)
    if output_length < _JITTER:
        # the seed must actually produce a leading pad longer than the output
        all_pad = (long[..., : output_length + 1] == b"N").all(-1)
        assert all_pad.any(), "seed never jitters a pad past the output length"
    assert short.shape == long.shape[:-1] + (output_length,)
    np.testing.assert_array_equal(
        short.view("u1"), long[..., :output_length].view("u1")
    )
