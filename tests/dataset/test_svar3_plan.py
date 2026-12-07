"""SVAR3 haplotype segment plans executed on the CPU equal the CPU kernel's bytes.

``plan_svar3_haplotype_segments`` shares ``reconstruct_haplotype_core`` with
``reconstruct_haplotypes_from_svar3`` through a sink, so executing its copy
segments (``execute_segments_cpu``) must reproduce the CPU haplotypes byte for
byte. Fixtures come from ``test_svar3_dataset``.
"""

from __future__ import annotations

import numpy as np
import pytest

import genvarloader as gvl
from genvarloader._gpu._hap_exec import execute_segments_cpu
from genvarloader._utils import lengths_to_offsets
from genvarloader.genvarloader import (
    plan_svar3_haplotype_segments,
    reconstruct_haplotypes_from_svar3,
    svar3_hap_diffs,
)
from tests.dataset import test_svar3_dataset as _fx

src = _fx.src
stores = _fx.stores
written = _fx.written

_PAD = 78  # b"N"


def _groups(written, ref, jitter: int):
    """Per contig group: (contig idx, store contig, FFI args shared by both entries)."""
    _, p3 = written
    ds = gvl.Dataset.open(p3, reference=ref).with_seqs("haplotypes")
    h = ds._seqs
    reference = ds._seqs.reference
    R, S = len(h.windows), len(h.sample_haps)
    idx = np.arange(R * S)
    regions = np.asarray(ds._full_regions[np.repeat(np.arange(R), S)][:, :3], np.int32)
    regions[:, 1:3] -= jitter  # a jittered read (negative starts at chromStart 0)
    r_q, haps = h._cells(idx)
    out = []
    for ci, qsel in h._contig_groups(regions):
        ref_, ref_off = h._ref_for_contig(ci)
        g = np.ascontiguousarray(regions[qsel], np.int32)
        g[:, 0] = 0
        out.append(
            (
                ci,
                h._ds_to_store[ci],
                g,
                np.ascontiguousarray(h.windows[r_q[qsel]], np.int32),
                np.ascontiguousarray(haps[qsel], np.uint32),
                ref_,
                ref_off,
            )
        )
    return h, reference, out


def _cpu(h, contig, g, win, haps, shifts, ref_, ref_off, output_length):
    P = haps.shape[1]
    if output_length >= 0:
        lens = np.full(len(g) * P, output_length, np.int64)
    else:
        diffs = np.zeros((len(g), P), np.int32)
        if contig is not None:
            diffs = np.asarray(
                svar3_hap_diffs(
                    h.store, contig, np.ascontiguousarray(g[:, 1:3]), haps, False
                )
            )
        lens = ((g[:, 2] - g[:, 1])[:, None] + diffs).ravel().astype(np.int64)
    off = lengths_to_offsets(lens, np.int64)
    data = reconstruct_haplotypes_from_svar3(
        h.store, contig, g, win, haps, shifts, off, ref_, ref_off,
        np.uint8(_PAD), output_length, False,
    )  # fmt: skip
    return np.asarray(data, np.uint8), off


def _check(h, reference, ci, contig, g, win, haps, ref_, ref_off, output_length, rng):
    shifts = rng.integers(0, 11, haps.shape, dtype=np.int32)
    want, want_off = _cpu(h, contig, g, win, haps, shifts, ref_, ref_off, output_length)
    for parallel in (False, True):
        plan = plan_svar3_haplotype_segments(
            h.store, contig, g, win, haps, shifts, ref_, ref_off,
            int(reference.offsets[ci]), np.uint8(_PAD), output_length, parallel,
        )  # fmt: skip
        got, got_off = execute_segments_cpu(
            plan, reference.reference, reference.offsets, _PAD
        )
        np.testing.assert_array_equal(got_off, want_off)
        np.testing.assert_array_equal(np.diff(want_off), plan["row_len"])
        assert np.array_equal(got, want), "planned bytes differ from the CPU kernel"


@pytest.mark.parametrize("jitter", [0, 3])
@pytest.mark.parametrize("output_length", [-1, 50])
def test_plan_matches_svar3_cpu(written, src, output_length, jitter):
    _, ref = src
    h, reference, groups = _groups(written, ref, jitter)
    rng = np.random.default_rng(0)
    for ci, contig, g, win, haps, ref_, ref_off in groups:
        _check(
            h, reference, ci, contig, g, win, haps, ref_, ref_off, output_length, rng
        )


@pytest.mark.parametrize("output_length", [-1, 50])
def test_plan_matches_svar3_cpu_no_store_contig(written, src, output_length):
    """``contig=None``: every haplotype is the reference."""
    _, ref = src
    h, reference, groups = _groups(written, ref, 0)
    rng = np.random.default_rng(0)
    for ci, _, g, win, haps, ref_, ref_off in groups:
        _check(h, reference, ci, None, g, win, haps, ref_, ref_off, output_length, rng)


def test_plan_layout(written, src):
    """Segments are per-row CSR, tile each row, and PAD rows point at 0."""
    _, ref = src
    h, reference, groups = _groups(written, ref, 3)
    ci, contig, g, win, haps, ref_, ref_off = groups[0]
    shifts = np.zeros(haps.shape, np.int32)
    plan = plan_svar3_haplotype_segments(
        h.store, contig, g, win, haps, shifts, ref_, ref_off,
        int(reference.offsets[ci]), np.uint8(_PAD), -1, False,
    )  # fmt: skip
    assert plan["seg_out"].dtype == np.int64
    assert plan["seg_len"].dtype == np.int32
    assert plan["seg_kind"].dtype == np.uint8
    assert plan["seg_src"].dtype == np.int64
    assert plan["row_seg_offsets"].dtype == np.int64
    assert plan["row_len"].dtype == np.int64
    assert plan["alt_pool"].dtype == np.uint8
    rso = plan["row_seg_offsets"]
    assert len(rso) == haps.size + 1 and rso[0] == 0
    assert (plan["seg_len"] > 0).all()
    assert set(np.unique(plan["seg_kind"])) <= {0, 1, 2}
    assert (plan["seg_kind"] == 1).any(), "fixture should yield ALT segments"
    assert (plan["seg_src"][plan["seg_kind"] == 2] == 0).all()
    for r in range(haps.size):
        s, e = rso[r], rso[r + 1]
        ends = plan["seg_out"][s:e] + plan["seg_len"][s:e]
        assert plan["seg_out"][s] == 0
        np.testing.assert_array_equal(plan["seg_out"][s + 1 : e], ends[:-1])
        assert ends[-1] == plan["row_len"][r]
