"""Rayon retest for haplotype reconstruction with a pre-faulted output buffer.

Tests whether first-touch page faults on a freshly allocated output buffer hide
Rayon speedup. `parallel` is passed as a literal bool straight to Rust, bypassing
`should_parallelize` (whose 1 MiB floor kept older measurements serial).
"""

import argparse
import os
import resource
import time
from pathlib import Path

import numpy as np

COLUMNS = "threads,kernel,alloc,parallel,batch,length,total_bytes,min_ms,median_ms,gbps,loadavg1,nproc,minflt_per_rep"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="tests/data/1kg/phased_1kg.svar.gvl")
    p.add_argument("--reference", default="tests/data/fasta/hg38.fa.bgz")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--length", type=int, default=10000)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--csv", required=True)
    a = p.parse_args()

    # Rayon's global pool reads this once per process; GVL overwrites RAYON_NUM_THREADS
    # from its own resolved count, so both must agree. Set before importing genvarloader.
    os.environ["GVL_NUM_THREADS"] = os.environ["RAYON_NUM_THREADS"] = str(a.threads)

    import genvarloader as gvl
    from genvarloader import genvarloader as ffi
    from genvarloader._dataset import _haps

    ds = gvl.Dataset.open(a.dataset, reference=a.reference)
    ds = ds.with_seqs("haplotypes").with_settings(rc_neg=False)
    length = a.length
    try:
        ds_l = ds.with_len(length)
    except ValueError:
        length = int((ds.regions[:, 2] - ds.regions[:, 1]).min())
        ds_l = ds.with_len(length)
    print(f"output length used: {length}")

    rng = np.random.default_rng(a.seed)
    r = rng.integers(0, ds_l.n_regions, a.batch)
    s = rng.integers(0, ds_l.n_samples, a.batch)

    captured = {}
    orig = _haps.reconstruct_haplotypes_fused

    def spy(**kw):
        ret = orig(**kw)
        captured.setdefault("calls", []).append((kw, ret))
        return ret

    _haps.reconstruct_haplotypes_fused = spy
    try:
        ds_l[r, s]
    finally:
        _haps.reconstruct_haplotypes_fused = orig
    assert len(captured.get("calls", [])) == 1, (
        "fused kernel not called exactly once; haplotype read does not use it"
    )
    kw, (fused_out, out_offsets) = captured["calls"][0]
    total = int(out_offsets[-1])
    print(f"total_bytes={total} batch={a.batch}")

    def run_fused(parallel):
        return orig(**{**kw, "parallel": parallel})

    def run_core(out, parallel):
        ffi.reconstruct_haplotypes_from_sparse(
            out,
            out_offsets,
            kw["regions"],
            kw["shifts"],
            kw["geno_offset_idx"],
            kw["geno_offsets"],
            kw["geno_v_idxs"],
            kw["v_starts"],
            kw["ilens"],
            kw["alt_alleles"],
            kw["alt_offsets"],
            kw["ref_"],
            kw["ref_offsets"],
            kw["pad_char"],
            kw["keep"],
            kw["keep_offsets"],
            None,
            None,
            parallel,
        )

    # Correctness gate (core output must equal fused output).
    chk = np.zeros(total, np.uint8)
    run_core(chk, False)
    assert np.array_equal(chk, np.asarray(fused_out).view(np.uint8)), (
        "correctness gate failed: core != fused"
    )
    print("correctness gate passed")

    def time_fn(fn):
        for _ in range(a.warmup):
            fn()
        ts = []
        f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        for _ in range(a.reps):
            t0 = time.perf_counter_ns()
            fn()
            ts.append(time.perf_counter_ns() - t0)
        f1 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        return np.array(ts), (f1 - f0) / a.reps

    prefault = np.empty(total, np.uint8)
    prefault[:] = 0

    def fresh(par):
        def f():
            out = np.empty(total, np.uint8)
            run_core(out, par)

        return f

    configs = []
    for par in (False, True):
        configs.append(("fused", "rust-uninit", par, lambda par=par: run_fused(par)))
        configs.append(("core", "fresh", par, fresh(par)))
        configs.append(
            ("core", "prefault", par, lambda par=par: run_core(prefault, par))
        )

    path = Path(a.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a") as f:
        if new:
            f.write(COLUMNS + "\n")
        for kernel, alloc, par, fn in configs:
            load = os.getloadavg()[0]
            ts, minflt = time_fn(fn)
            mn = ts.min()
            f.write(
                f"{a.threads},{kernel},{alloc},{par},{a.batch},{length},{total},"
                f"{mn / 1e6:.4f},{np.median(ts) / 1e6:.4f},{total / mn:.4f},"
                f"{load:.2f},{os.cpu_count()},{minflt:.1f}\n"
            )
            print(
                kernel, alloc, par, f"min {mn / 1e6:.3f} ms", f"minflt/rep {minflt:.1f}"
            )


if __name__ == "__main__":
    main()
