"""`svar3_variants` / `svar3_variant_sizes` FFI and `Svar3Store.fields()`.

The oracle is genoray's `SparseVar3.decode(..., regions_overlap="variant")`
over each row's `[fetch_start, fetch_end)`, truncated by the same length walk
the haplotype path applies (`_walk_keep_len`, a mirror of
`src/svar3/reconstruct.rs::walk_keep_len`). A pure deletion's ALT is the
anchor base `reference[pos]`, never empty.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import genvarloader as gvl
from genvarloader.genvarloader import Svar3Store
from tests.dataset import test_svar3_dataset as _parity

# The parity module's fixtures (the source BCF/FASTA, the stores, the written datasets).
src = _parity.src
stores = _parity.stores
written = _parity.written

_ROOT = Path(__file__).parents[2]


def _walk_keep_len(pos, ilen, qs: int, qe: int) -> int:
    """Number of leading calls SVAR1's write-time length walk keeps."""
    q_len = qe - qs
    last_v_end = qs
    written_ = 0
    for i, (p, il) in enumerate(zip(pos, ilen)):
        p, il = int(p), int(il)
        add1 = int(p >= qs)
        if p >= qs:
            past = p >= qe
            written_ += p - last_v_end
            if past and written_ >= q_len:
                return i
            written_ += max(il, 0) + add1
            if past and written_ >= q_len:
                return i + 1
        last_v_end = max(last_v_end, p - min(il, 0) + add1)
    return len(pos)


def _groups(written, src):
    """Per store contig: (store, contig, windows, haps, ref_, ref_offsets, path)."""
    _, ref = src
    _, p3 = written
    h = gvl.Dataset.open(p3, reference=ref)._seqs
    stored = np.load(p3 / "regions.npy")
    S = len(h.sample_haps)
    out = []
    for ci, rsel in h._contig_groups(h.input_regions):
        contig = h._ds_to_store[ci]
        if contig is None:
            continue
        w = np.stack(
            [
                h.input_regions[rsel, 1] - h.max_jitter,
                h.input_regions[rsel, 2] + h.max_jitter,
                stored[rsel, 2],
            ],
            axis=1,
        ).astype(np.int32)
        windows = np.ascontiguousarray(np.repeat(w, S, axis=0))
        haps = np.ascontiguousarray(np.tile(h.sample_haps, (len(rsel), 1)), np.uint32)
        ref_, ref_offsets = h._ref_for_contig(ci)
        out.append((h.store, contig, windows, haps, ref_, ref_offsets))
    assert len(out) >= 2
    return out


def _cells(res: dict, k: int):
    """(pos, ilen, [alt bytes]) of flat cell ``k``."""
    o = res["cell_offsets"]
    s, e = int(o[k]), int(o[k + 1])
    ao = res["alt_offsets"]
    alts = [bytes(res["alt"][ao[i] : ao[i + 1]]) for i in range(s, e)]
    return res["pos"][s:e].tolist(), res["ilen"][s:e].tolist(), alts


def _oracle(svar3_path: Path, contig: str, windows, haps, ref_, fields=None):
    """Per flat cell: list of decode records truncated by the walk."""
    from genoray import SparseVar3

    sv = SparseVar3(svar3_path, fields=fields)
    n, P = haps.shape
    out = []
    for q in range(n):
        fs, we, fe = (int(x) for x in windows[q])
        recs = (
            sv.decode(
                contig,
                [(max(fs, 0), max(fe, 0))],
                haplotypes=[int(x) for x in haps[q]],
                regions_overlap="variant",
            )
            .to_ak()
            .tolist()[0]
        )
        for p in range(P):
            calls = recs[p]
            kept = _walk_keep_len(
                [c["pos"] for c in calls], [c["ilen"] for c in calls], fs, we
            )
            out.append(calls[:kept])
    return out


def test_svar3_variants_matches_decode(written, src, stores):
    from genvarloader.genvarloader import svar3_variants

    _, svar3 = stores
    n_del = 0
    for store, contig, windows, haps, ref_, ref_off in _groups(written, src):
        res = svar3_variants(store, contig, windows, haps, [], ref_, ref_off, False)
        n, P = haps.shape
        assert res["cell_offsets"].shape == (n * P + 1,)
        assert res["cell_offsets"].dtype == np.int64
        assert res["pos"].dtype == np.int32 and res["ilen"].dtype == np.int32
        assert res["alt_offsets"].dtype == np.int64 and res["alt"].dtype == np.uint8
        want = _oracle(svar3, contig, windows, haps, ref_)
        for k, calls in enumerate(want):
            pos, ilen, alts = _cells(res, k)
            assert pos == [c["pos"] for c in calls], (contig, k)
            assert ilen == [c["ilen"] for c in calls], (contig, k)
            exp_alt = [
                c["allele"] if c["allele"] else bytes(ref_[c["pos"] : c["pos"] + 1])
                for c in calls
            ]
            assert alts == exp_alt, (contig, k)
            n_del += sum(1 for c in calls if not c["allele"])
        # Parallel and serial agree.
        par = svar3_variants(store, contig, windows, haps, [], ref_, ref_off, True)
        for key in res:
            np.testing.assert_array_equal(res[key], par[key])
    assert n_del > 0, "fixture must exercise pure deletions"


def test_svar3_variants_no_contig_is_empty(written, src):
    from genvarloader.genvarloader import svar3_variants

    store, _, windows, haps, ref_, ref_off = _groups(written, src)[0]
    res = svar3_variants(store, None, windows, haps, [], ref_, ref_off, False)
    n, P = haps.shape
    np.testing.assert_array_equal(res["cell_offsets"], np.zeros(n * P + 1))
    assert len(res["pos"]) == len(res["alt"]) == 0
    np.testing.assert_array_equal(res["alt_offsets"], [0])


def test_svar3_variant_sizes_match_variants(written, src):
    from genvarloader.genvarloader import svar3_variant_sizes, svar3_variants

    for store, contig, windows, haps, ref_, ref_off in _groups(written, src):
        res = svar3_variants(store, contig, windows, haps, [], ref_, ref_off, False)
        n_calls, ref_span, alt_bytes = svar3_variant_sizes(
            store, contig, windows, haps, False
        )
        n, P = haps.shape
        for a in (n_calls, ref_span, alt_bytes):
            assert a.shape == (n, P) and a.dtype == np.int64
        o, ao = res["cell_offsets"], res["alt_offsets"]
        np.testing.assert_array_equal(n_calls.ravel(), np.diff(o))
        span = 1 + np.maximum(-res["ilen"].astype(np.int64), 0)
        exp_span = [span[o[k] : o[k + 1]].sum() for k in range(n * P)]
        np.testing.assert_array_equal(ref_span.ravel(), exp_span)
        np.testing.assert_array_equal(alt_bytes.ravel(), ao[o[1:]] - ao[o[:-1]])
        par = svar3_variant_sizes(store, contig, windows, haps, True)
        for a, b in zip((n_calls, ref_span, alt_bytes), par):
            np.testing.assert_array_equal(a, b)


_FIELDS_VCF = "\n".join(
    [
        "##fileformat=VCFv4.2",
        "##contig=<ID=chr1,length=40>",
        '##INFO=<ID=AF,Number=A,Type=Float,Description="AF">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1",
        "chr1\t3\t.\tA\tC\t.\t.\tAF=0.25\tGT:DS\t1|0:1.5\t0|1:0.5",
        "chr1\t8\t.\tCAG\tC\t.\t.\tAF=0.5\tGT:DS\t0|1:0.75\t1|1:.",
        "chr1\t15\t.\tG\tGTT\t.\t.\tAF=0.125\tGT:DS\t1|1:2\t0|0:0",
    ]
)
_FIELDS_REF = "TTAGGGTCAGTTTCGAAACCGGTTAACCGGTTAACCGGTT"


@pytest.fixture(scope="module")
def fields_store(tmp_path_factory) -> tuple[Path, Path]:
    from genoray import SparseVar3

    d = tmp_path_factory.mktemp("svar3_fields")
    ref = d / "ref.fa"
    ref.write_text(f">chr1\n{_FIELDS_REF}\n")
    subprocess.run(["samtools", "faidx", str(ref)], check=True)
    vcf = d / "in.vcf"
    vcf.write_text(_FIELDS_VCF + "\n")
    bcf = d / "in.bcf"
    subprocess.run(["bcftools", "view", "-Ob", "-o", str(bcf), str(vcf)], check=True)
    subprocess.run(["bcftools", "index", str(bcf)], check=True)
    out = d / "f.svar3"
    SparseVar3.from_vcf(
        out,
        bcf,
        reference=ref,
        tile_size=16,
        overwrite=True,
        info_fields=["AF"],
        format_fields=["DS"],
    )
    return out, ref


def test_svar3_store_fields_lists_stored(fields_store):
    path, _ = fields_store
    fields = Svar3Store(str(path)).fields()
    by_name = {f[0]: f for f in fields}
    assert set(by_name) == {"AF", "DS"}
    assert by_name["AF"][1:3] == ("INFO", "float32")
    assert by_name["DS"][1:3] == ("FORMAT", "float32")
    for f in fields:
        assert f[3] is None or isinstance(f[3], float)


def test_svar3_store_fields_empty_without_fields(stores):
    _, svar3 = stores
    assert Svar3Store(str(svar3)).fields() == []


def test_svar3_variants_fields_match_decode(fields_store):
    from genvarloader.genvarloader import svar3_variants

    path, _ = fields_store
    store = Svar3Store(str(path))
    ref_ = np.frombuffer(_FIELDS_REF.encode(), np.uint8)
    ref_off = np.array([0, len(ref_)], np.int64)
    windows = np.array([[0, 40, 40], [5, 20, 40]], np.int32)
    haps = np.array([[0, 1], [2, 3]], np.uint32)
    res = svar3_variants(
        store, "chr1", windows, haps, ["DS", "AF"], ref_, ref_off, False
    )
    want = _oracle(path, "chr1", windows, haps, ref_, fields=["DS", "AF"])
    dtypes = {f[0]: np.dtype(f[2]) for f in store.fields()}
    o = res["cell_offsets"]
    n_seen = 0
    for name in ("DS", "AF"):
        vals = res[f"field:{name}"].view(dtypes[name])
        assert len(vals) == len(res["pos"])
        for k, calls in enumerate(want):
            got = vals[o[k] : o[k + 1]]
            exp = np.array([c[name] for c in calls], dtypes[name])
            np.testing.assert_array_equal(got, exp)
            n_seen += len(calls)
    assert n_seen > 0
    # The deletion's ALT is its anchor base.
    pos, ilen, alts = _cells(res, 1)
    assert -2 in ilen
    assert alts[ilen.index(-2)] == _FIELDS_REF[7].encode()


def test_svar3_variants_unknown_field_raises(fields_store):
    from genvarloader.genvarloader import svar3_variants

    path, _ = fields_store
    store = Svar3Store(str(path))
    ref_ = np.frombuffer(_FIELDS_REF.encode(), np.uint8)
    ref_off = np.array([0, len(ref_)], np.int64)
    windows = np.array([[0, 40, 40]], np.int32)
    haps = np.array([[0, 1]], np.uint32)
    with pytest.raises(ValueError, match="no field 'XX'; available: .*AF"):
        svar3_variants(store, "chr1", windows, haps, ["AF", "XX"], ref_, ref_off, False)


def test_svar3_variants_bad_inputs_raise(fields_store):
    from genvarloader.genvarloader import svar3_variants

    path, _ = fields_store
    store = Svar3Store(str(path))
    ref_ = np.frombuffer(_FIELDS_REF.encode(), np.uint8)
    haps = np.array([[0, 1]], np.uint32)
    with pytest.raises(ValueError, match="windows"):
        svar3_variants(
            store,
            "chr1",
            np.zeros((2, 3), np.int32),
            haps,
            [],
            ref_,
            np.array([0, 40], np.int64),
            False,
        )
    with pytest.raises(ValueError, match="ref_offsets"):
        svar3_variants(
            store,
            "chr1",
            np.zeros((1, 3), np.int32),
            haps,
            [],
            ref_,
            np.array([0, 20, 40], np.int64),
            False,
        )
    with pytest.raises(ValueError, match="out of range"):
        svar3_variants(
            store,
            "chr1",
            np.zeros((1, 3), np.int32),
            np.array([[0, 9]], np.uint32),
            [],
            ref_,
            np.array([0, 40], np.int64),
            False,
        )


# Parent reads with parallel=True (starting rayon's global pool), then forks; the
# child's read must not hang on the pool it inherited without threads. The child
# passes `should_parallelize(...)` as its flag, as every gvl caller does: it is
# False in a forked child even when parallelism is forced, and genoray's batch
# read (which always uses rayon) must then run on gvl's private serial pool.
_FORK_SCRIPT = """
import os, sys
import numpy as np
from genvarloader._threads import should_parallelize
from genvarloader.genvarloader import Svar3Store, svar3_variant_sizes, svar3_variants

path, ref_path = sys.argv[1], sys.argv[2]
seq = "".join(l.strip() for l in open(ref_path) if not l.startswith(">"))
ref_ = np.frombuffer(seq.encode(), np.uint8)
ref_off = np.array([0, len(ref_)], np.int64)
store = Svar3Store(path)
windows = np.array([[0, 40, 40], [5, 20, 40]] * 64, np.int32)
haps = np.array([[0, 1], [2, 3]] * 64, np.uint32)

def run():
    par = should_parallelize(1 << 40)
    v = svar3_variants(store, "chr1", windows, haps, ["AF", "DS"], ref_, ref_off, par)
    s = svar3_variant_sizes(store, "chr1", windows, haps, par)
    return v, s

assert should_parallelize(1 << 40)
want_v, want_s = run()
pid = os.fork()
if pid == 0:
    try:
        assert not should_parallelize(1 << 40)
        got_v, got_s = run()
        ok = all(np.array_equal(want_v[k], got_v[k]) for k in want_v) and all(
            np.array_equal(a, b) for a, b in zip(want_s, got_s)
        )
        os._exit(0 if ok else 3)
    except BaseException:
        os._exit(4)
_, status = os.waitpid(pid, 0)
code = os.waitstatus_to_exitcode(status)
assert code == 0, code
print("OK")
"""


def test_svar3_variants_fork_safe(fields_store):
    path, ref = fields_store
    proc = subprocess.Popen(
        [sys.executable, "-c", _FORK_SCRIPT, str(path), str(ref)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        cwd=_ROOT,
    )
    try:
        out, err = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        pytest.fail("svar3_variants hung in a forked child after a parallel read")
    assert proc.returncode == 0, err[-3000:]
    assert out.startswith("OK"), out
