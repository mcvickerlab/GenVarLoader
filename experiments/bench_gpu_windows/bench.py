"""Benchmark GPU variant windows / flank tokens against the CPU (Rust) path.

Three measurements, each preceded by a byte-parity check against the CPU oracle:

1. **Build** (``config=build_kernel`` / ``build_staged``): window tokens for
   ``ref="window", alt="window"`` over ``n_var`` variants sampled from the real
   1kg chr21/22 variant table, at flank ``L``. CPU is the Rust FFI
   ``assemble_variant_buffers`` (single-threaded, what ``ds[...]`` calls).
   ``build_kernel`` times only the Triton kernel launches with every payload
   array already resident on the device (the spec's "payload already on the
   GPU"), including the Python/Triton host launch cost; ``build_graph`` replays
   the same launches from a CUDA graph (device execution time only);
   ``build_staged`` times the public ``gvl.build_windows`` call, which
   also packs the host payload into a pinned buffer and copies it over.
2. **End-to-end** (``config=e2e``): ``ds[...]`` eager followed by copying every
   output buffer ``.to(device)``, against ``ds[...]`` deferred followed by
   ``payload.to_device(gpu_ref)``, on the 1kg SVAR dataset. ``e2e_getitem`` splits
   out the ``ds[...]`` part alone (eager vs deferred), ``e2e_finish`` the rest
   (``.to(device)`` vs ``to_device``).
3. **Reference**: ``GpuReference.nbytes`` and pack/upload time for chr21/22 and,
   when given ``--hg38``, a full hg38 FASTA (written to ``reference.csv``).

GPU times use ``torch.cuda.Event`` pairs; CPU times ``time.perf_counter``. Each
number is the median over ``--reps`` repetitions after ``--warmup`` warm-ups.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import fields as dc_fields
from dataclasses import is_dataclass, replace
from pathlib import Path

import numpy as np
import torch
import triton

import genvarloader as gvl
from genvarloader._dataset._flat_flanks import build_token_lut
from genvarloader._dataset._flat_variants import _assemble_variant_buffers_rust
from genvarloader._flat import _Flat
from genvarloader._gpu._build import _MAX_BLOCK, _MIN_BLOCK, _Stager
from genvarloader._gpu._kernels import (
    KIND_ALT_WINDOW,
    KIND_REF_WINDOW,
    window_tokens_kernel,
)
from genvarloader._gpu._pack import pack_2bit
from genvarloader._gpu._reference import _nonempty

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))  # experiments/
import _sysinfo  # noqa: E402

KG = REPO / "tests" / "data" / "1kg"
PVAR = KG / "filtered.pvar"
DATASET = KG / "phased_1kg.svar.gvl"
REF_FA = REPO / "tests" / "data" / "fasta" / "hg38.fa.bgz"

N_VARS = (350, 4096, 16384)
FLANKS = (16, 128)
E2E_TARGETS = (350, 4096)
PRIMARY = [f"chr{c}" for c in [*range(1, 23), "X", "Y", "M"]]


# --- timing -------------------------------------------------------------------


def time_cpu(fn, warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1e3)


def time_gpu(fn, warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return float(np.median(ts))


def time_wall_sync(fn, warmup: int, reps: int) -> float:
    def run():
        fn()
        torch.cuda.synchronize()

    torch.cuda.synchronize()
    return time_cpu(run, warmup, reps)


# --- real variant table -------------------------------------------------------


def load_variants(ref) -> dict:
    """Global variant arrays (FFI layout) from the 1kg chr21/22 PVAR."""
    contig_idx = {c: i for i, c in enumerate(ref.contigs)}
    g_contigs, starts, ilens = [], [], []
    alt_parts, ref_parts = [], []
    with open(PVAR, "rb") as f:
        for line in f:
            if line.startswith(b"#"):
                continue
            chrom, pos, _, r, a = line.rstrip(b"\n").split(b"\t")[:5]
            if b"," in a:
                continue
            g_contigs.append(contig_idx["chr" + chrom.decode().removeprefix("chr")])
            starts.append(int(pos) - 1)
            ilens.append(len(a) - len(r))
            alt_parts.append(a)
            ref_parts.append(r)

    def offs(parts):
        o = np.zeros(len(parts) + 1, np.int64)
        np.cumsum([len(p) for p in parts], out=o[1:])
        return o

    return dict(
        g_contigs=np.array(g_contigs, np.int32),
        starts=np.array(starts, np.int32),
        ilens=np.array(ilens, np.int32),
        alt=np.frombuffer(b"".join(alt_parts), np.uint8).copy(),
        alt_off=offs(alt_parts),
        ref_b=np.frombuffer(b"".join(ref_parts), np.uint8).copy(),
        ref_off=offs(ref_parts),
    )


def sample_case(var: dict, n_var: int, rng) -> dict:
    """``n_var`` variants in rows of 0-30 (mean ~15), position-sorted within rows."""
    counts = []
    while sum(counts) < n_var:
        counts.append(int(rng.integers(0, 31)))
    counts[-1] -= sum(counts) - n_var
    row_offsets = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=row_offsets[1:])
    n_glob = len(var["starts"])
    v_idxs = np.concatenate(
        [np.sort(rng.choice(n_glob, c, replace=False)) for c in counts]
    ).astype(np.int32)
    return dict(var, v_idxs=v_idxs, row_offsets=row_offsets)


def _gather(v_idxs, data, offsets):
    lens = np.diff(offsets)[v_idxs]
    off = np.zeros(len(v_idxs) + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    out = np.concatenate([data[offsets[v] : offsets[v + 1]] for v in v_idxs])
    return out.astype(np.uint8), off


def make_payload(c, L, lut, ref) -> gvl.WindowPayload:
    v = c["v_idxs"]
    alt_b, alt_o = _gather(v, c["alt"], c["alt_off"])
    n_rows = len(c["row_offsets"]) - 1
    starts = c["starts"][v]
    return gvl.WindowPayload.from_arrays(
        kind="windows",
        outputs=("ref_window", "alt_window"),
        flank_length=L,
        lut=lut,
        pad_char=ref.pad_char,
        unknown_token=4,
        contig_lengths=np.diff(ref.offsets),
        v_contigs=c["g_contigs"][v],
        starts=starts,
        ilens=c["ilens"][v],
        row_offsets=c["row_offsets"],
        fields={"start": _Flat(starts, c["row_offsets"], (n_rows, None))},
        alt_bytes=alt_b,
        alt_offsets=alt_o,
    )


def ffi(c, L, lut, ref):
    return _assemble_variant_buffers_rust(
        1,
        c["v_idxs"],
        c["row_offsets"],
        c["alt"],
        c["alt_off"],
        c["ref_b"],
        c["ref_off"],
        False,
        False,
        1,
        1,
        L,
        lut,
        c["g_contigs"][c["v_idxs"]],
        c["starts"],
        c["ilens"],
        ref.reference,
        ref.offsets,
        ref.pad_char,
    )


def prestaged_launcher(pay: gvl.WindowPayload, gref):
    """Stage ``pay`` on the device once; return a fn that only allocates + launches.

    Mirrors the kernel-launch half of ``genvarloader._gpu._build.build_windows``
    for ``outputs=("ref_window", "alt_window")`` (uint8 tokens).
    """
    stage = _Stager()
    k = dict(
        lut=stage.add(np.ascontiguousarray(pay.lut, np.uint8)),
        contigs=stage.add(pay.v_contigs),
        starts=stage.add(pay.starts),
        ilens=stage.add(pay.ilens),
        dummy=stage.add(pay.is_dummy.view(np.uint8)),
        alt=stage.add(pay.alt_bytes),
        alt_off=stage.add(pay.alt_offsets),
        **{name: stage.add(pay.out_offsets[name]) for name in pay.outputs},
    )
    get = stage.to(gref.device)
    d = {name: get(key) for name, key in k.items()}
    torch.cuda.synchronize()
    n = len(pay.starts)
    kargs = gref.kernel_args()
    plan = []
    for name, kind in (
        ("ref_window", KIND_REF_WINDOW),
        ("alt_window", KIND_ALT_WINDOW),
    ):
        host_off = pay.out_offsets[name]
        max_len = int(np.diff(host_off).max())
        block = min(max(triton.next_power_of_2(max_len), _MIN_BLOCK), _MAX_BLOCK)
        plan.append((name, kind, int(host_off[-1]), block))
    a_data, a_off = _nonempty(d["alt"]), _nonempty(d["alt_off"])

    def launch():
        out = {}
        for name, kind, total, block in plan:
            data = torch.empty(total, dtype=torch.uint8, device=gref.device)
            window_tokens_kernel[(n,)](
                data,
                d[name],
                d["contigs"],
                d["starts"],
                d["ilens"],
                d["dummy"],
                a_data,
                a_off,
                d["lut"],
                gref.ctg_offsets,
                gref.pad_char,
                pay.unknown_token,
                pay.flank_length,
                *kargs,
                KIND=kind,
                BLOCK=block,
            )
            out[name] = (data, d[name])
        return out

    return launch


def capture_graph(launch):
    """Capture ``launch`` in a CUDA graph: replay time is device time, no host launch."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        launch()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch()
    return graph.replay, out


def assert_eq(a, b, what):
    a = a.cpu().numpy() if isinstance(a, torch.Tensor) else a
    if a.dtype != b.dtype or not np.array_equal(a, b):
        raise AssertionError(f"parity failure: {what}")


def bench_build(ref, gref, var, args, rows):
    lut, _ = build_token_lut("ACGT", 4)
    rng = np.random.default_rng(0)
    for n_var in N_VARS:
        c = sample_case(var, n_var, rng)
        for L in FLANKS:
            pay = make_payload(c, L, lut, ref)
            cpu = ffi(c, L, lut, ref)
            # Parity: public build and the pre-staged kernel launcher.
            out = gvl.build_windows(pay, gref)
            launch = prestaged_launcher(pay, gref)
            kout = launch()
            for name, (data, off) in cpu.items():
                w = getattr(out, name)
                assert_eq(w.data, data, f"build n={n_var} L={L} {name}")
                assert_eq(w.seq_offsets, off, f"build n={n_var} L={L} {name} off")
                assert_eq(w.var_offsets, c["row_offsets"], f"build {name} rows")
                assert_eq(kout[name][0], data, f"kernel n={n_var} L={L} {name}")
                assert_eq(kout[name][1], off, f"kernel n={n_var} L={L} {name} off")
            cpu_ms = time_cpu(lambda: ffi(c, L, lut, ref), args.warmup, args.reps)
            k_ms = time_gpu(launch, args.warmup, args.reps)
            s_ms = time_gpu(
                lambda: gvl.build_windows(pay, gref), args.warmup, args.reps
            )
            replay, gout = capture_graph(launch)
            replay()
            for name, (data, off) in cpu.items():
                assert_eq(gout[name][0], data, f"graph n={n_var} L={L} {name}")
            d_ms = time_gpu(replay, args.warmup, args.reps)
            n_tok = sum(len(d) for d, _ in cpu.values())
            print(
                f"build n_var={n_var:>6} L={L:>3} tokens={n_tok:>9}  cpu {cpu_ms:8.3f} ms"
                f"  kernel {k_ms:7.3f} ms ({cpu_ms / k_ms:6.1f}x)"
                f"  graph {d_ms:7.3f} ms ({cpu_ms / d_ms:6.1f}x)"
                f"  staged {s_ms:7.3f} ms ({cpu_ms / s_ms:6.1f}x)  [parity ok]"
            )
            rows.append(("build_kernel", n_var, L, cpu_ms, k_ms))
            rows.append(("build_graph", n_var, L, cpu_ms, d_ms))
            rows.append(("build_staged", n_var, L, cpu_ms, s_ms))


# --- end-to-end on the 1kg dataset ---------------------------------------------


def _to_device(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).to(device)
    return x


def eager_to_device(out, device):
    """Copy every buffer of an eager ``_FlatVariantWindows`` to ``device``."""
    moved = []
    for w in out._present().values():
        moved += [_to_device(a, device) for a in (w.data, w.seq_offsets, w.var_offsets)]
    for obj in out.fields.values():
        if isinstance(obj, np.ndarray):
            moved.append(_to_device(obj, device))
        elif is_dataclass(obj):
            moved += [_to_device(getattr(obj, f.name), device) for f in dc_fields(obj)]
    return moved


def assert_windows_equal(dev, cpu, what):
    assert dev.shape == cpu.shape, what
    for name in ("ref_window", "alt_window", "ref", "alt"):
        w, cw = getattr(dev, name), getattr(cpu, name)
        assert (w is None) == (cw is None), what
        if cw is None:
            continue
        for attr in ("data", "seq_offsets", "var_offsets"):
            assert_eq(getattr(w, attr), getattr(cw, attr), f"{what} {name}.{attr}")
    for k, cobj in cpu.fields.items():
        dobj = dev.fields[k]
        if isinstance(cobj, np.ndarray):
            assert_eq(dobj, cobj, f"{what} field {k}")
            continue
        for f in dc_fields(cobj):
            b = getattr(cobj, f.name)
            if isinstance(b, np.ndarray):
                assert_eq(getattr(dobj, f.name), b, f"{what} field {k}.{f.name}")


def pick_instances(counts: np.ndarray, target: int, rng) -> np.ndarray:
    order = rng.permutation(counts.size)
    cum = np.cumsum(counts.reshape(-1)[order])
    k = int(np.searchsorted(cum, target)) + 1
    return np.sort(order[:k])


def bench_e2e(ref, gref, args, rows):
    device = gref.device
    base = gvl.Dataset.open(DATASET, reference=ref).with_output_format("flat")
    rng = np.random.default_rng(1)
    probe = base.with_seqs(
        "variant-windows",
        gvl.VarWindowOpt(
            flank_length=16, token_alphabet="ACGT", unknown_token=4, build="deferred"
        ),
    )[:, :]
    counts = np.diff(probe.row_offsets).reshape(*base.shape, -1).sum(-1)
    print(f"1kg dataset {base.shape}: {counts.sum()} variants total")
    targets = [(t, pick_instances(counts, t, rng)) for t in E2E_TARGETS]
    targets.append((int(counts.sum()), np.arange(counts.size)))  # whole dataset
    for L in FLANKS:
        opt = gvl.VarWindowOpt(
            flank_length=L, token_alphabet="ACGT", unknown_token=4
        )  # ref=alt="window"
        eager = base.with_seqs("variant-windows", opt)
        deferred = base.with_seqs("variant-windows", replace(opt, build="deferred"))
        for target, flat in targets:
            r, s = np.unravel_index(flat, base.shape)
            cpu_out = eager[r, s]
            pay = deferred[r, s]
            n_var = len(pay.starts)
            assert_windows_equal(pay.to_device(gref), cpu_out, f"e2e n={n_var} L={L}")

            def cpu_path():
                return eager_to_device(eager[r, s], device)

            def gpu_path():
                return deferred[r, s].to_device(gref)

            cpu_ms = time_wall_sync(cpu_path, args.warmup, args.reps)
            gpu_ms = time_wall_sync(gpu_path, args.warmup, args.reps)
            gi_cpu = time_cpu(lambda: eager[r, s], args.warmup, args.reps)
            gi_gpu = time_cpu(lambda: deferred[r, s], args.warmup, args.reps)
            fin_cpu = time_wall_sync(
                lambda: eager_to_device(cpu_out, device), args.warmup, args.reps
            )
            fin_gpu = time_wall_sync(
                lambda: pay.to_device(gref), args.warmup, args.reps
            )
            print(
                f"e2e n_var={n_var:>6} (n_inst={len(flat)}) L={L:>3}"
                f"  cpu {cpu_ms:8.3f} ms  gpu {gpu_ms:8.3f} ms ({cpu_ms / gpu_ms:5.2f}x)"
                f" | getitem eager {gi_cpu:.3f} / deferred {gi_gpu:.3f}"
                f" | finish .to {fin_cpu:.3f} / to_device {fin_gpu:.3f}  [parity ok]"
            )
            rows.append(("e2e", n_var, L, cpu_ms, gpu_ms))
            rows.append(("e2e_getitem", n_var, L, gi_cpu, gi_gpu))
            rows.append(("e2e_finish", n_var, L, fin_cpu, fin_gpu))


# --- reference ------------------------------------------------------------------


def bench_reference(name, ref, device, ref_rows):
    t0 = time.perf_counter()
    arrays = pack_2bit(ref.reference)
    pack_s = time.perf_counter() - t0
    del arrays
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gref = gvl.GpuReference.from_reference(ref, device, cache=False)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    n_bases = int(ref.offsets[-1])
    print(
        f"reference {name}: {len(ref.contigs)} contigs, {n_bases / 1e9:.3f} Gb,"
        f" GpuReference.nbytes={gref.nbytes / 1e9:.4f} GB"
        f" ({gref.runs_start.numel()} non-ACGT runs), pack {pack_s:.2f} s,"
        f" from_reference(cache=False) {total_s:.2f} s"
    )
    ref_rows.append(
        (
            name,
            len(ref.contigs),
            n_bases,
            gref.nbytes,
            int(gref.runs_start.numel()),
            round(pack_s, 3),
            round(total_s, 3),
        )
    )
    return gref


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument(
        "--hg38",
        type=Path,
        default=None,
        help="Full hg38 FASTA (its .gvlfa cache is built next to it if missing).",
    )
    args = ap.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA device"
    device = torch.device("cuda:0")
    print(
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"
        f" -> {torch.cuda.get_device_name(device)}; torch {torch.__version__},"
        f" triton {triton.__version__}"
    )
    _sysinfo.write_and_log(
        HERE,
        extra={
            "gpu": torch.cuda.get_device_name(device),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    )

    ref_rows: list[tuple] = []
    ref = gvl.Reference.from_path(REF_FA)
    gref = bench_reference("hg38_chr21_chr22", ref, device, ref_rows)
    if args.hg38 is not None:
        full = gvl.Reference.from_path(args.hg38)
        bench_reference(f"hg38_full ({args.hg38.name})", full, device, ref_rows)
        del full
        prim = gvl.Reference.from_path(args.hg38, contigs=PRIMARY)
        bench_reference("hg38_primary (chr1-22,X,Y,M)", prim, device, ref_rows)
        del prim
        torch.cuda.empty_cache()

    rows: list[tuple] = []
    var = load_variants(ref)
    print(f"{len(var['starts'])} real chr21/22 variants loaded from {PVAR.name}")
    bench_build(ref, gref, var, args, rows)
    bench_e2e(ref, gref, args, rows)

    with open(HERE / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "n_var", "L", "cpu_ms", "gpu_ms", "speedup"])
        for cfg, n, L, c, g in rows:
            w.writerow([cfg, n, L, f"{c:.4f}", f"{g:.4f}", f"{c / g:.2f}"])
    with open(HERE / "reference.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "reference",
                "n_contigs",
                "n_bases",
                "nbytes",
                "n_runs",
                "pack_s",
                "total_s",
            ]
        )
        w.writerows(ref_rows)
    print(f"wrote {HERE / 'results.csv'} and {HERE / 'reference.csv'}")


if __name__ == "__main__":
    main()
