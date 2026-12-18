"""Benchmark GPU SVAR3 haplotype delivery against the CPU DataLoader path at Borzoi scale.

Dataset: an SVAR3 store built (``SparseVar3.from_vcf``) from the 1kGP chr21/22
fixture (5 samples, diploid), written with ``gvl.write`` over ``--n-regions``
random 524,288 bp windows, opened with ``.with_seqs("haplotypes").with_len(524288)``.

Per config (batch size B, DataLoader workers W), end-to-end batches/s of:

* **CPU:** ``to_dataloader(batch_size=B, num_workers=W)``, every batch moved to
  the GPU with ``.to("cuda")``, ``torch.cuda.synchronize()`` before stopping the clock.
* **GPU:** ``to_dataloader(batch_size=B, num_workers=W, device="cuda")``; workers
  build deferred payloads, the main process gathers on the GPU.

The GPU output is checked byte-for-byte against the CPU batch before timing. One
warm-up epoch, then ``--reps`` timed epochs of ``--batches`` batches; the median is reported.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

import genvarloader as gvl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))  # experiments/
import _sysinfo  # noqa: E402

KG = REPO / "tests" / "data" / "1kg"
BCF = KG / "filtered.bcf"
REF_FA = REPO / "tests" / "data" / "fasta" / "hg38.fa.bgz"
L = 524288
BATCH_SIZES = (2, 8, 16)
WORKERS = (4, 8)


def build_dataset(work: Path, n_regions: int) -> gvl.Dataset:
    from genoray import SparseVar3

    work.mkdir(parents=True, exist_ok=True)
    store = work / "store.svar3"
    if not store.exists():
        SparseVar3.from_vcf(store, BCF, reference=REF_FA, tile_size=16, overwrite=True)
    rng = np.random.default_rng(0)
    lens = {"chr21": 46709983, "chr22": 50818468}
    chroms = rng.choice(list(lens), n_regions)
    starts = np.array([rng.integers(0, lens[c] - L) for c in chroms])
    bed = pl.DataFrame(
        {
            "chrom": chroms,
            "chromStart": starts,
            "chromEnd": starts + L,
            "name": ["."] * n_regions,
            "score": ["."] * n_regions,
            "strand": rng.choice(["+", "-"], n_regions),
        }
    )
    path = work / f"ds{n_regions}.gvl"
    if not path.exists():
        gvl.write(path, bed, variants=store)
    return (
        gvl.Dataset.open(path, reference=REF_FA, rng=0)
        .with_seqs("haplotypes")
        .with_len(L)
    )


def to_cuda(x):
    """Move a CPU batch to the GPU; S1 numpy haplotypes become uint8 cuda tensors."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind == "S":
            x = x.view(np.uint8)
        return torch.from_numpy(np.ascontiguousarray(x)).to("cuda", non_blocking=True)
    if isinstance(x, torch.Tensor):
        return x.to("cuda", non_blocking=True)
    if isinstance(x, (list, tuple)):
        return type(x)(to_cuda(i) for i in x)
    if isinstance(x, dict):
        return {k: to_cuda(v) for k, v in x.items()}
    return x


def run_epoch(dl, n_batches: int, cpu: bool) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    last = None
    for b in itertools.islice(dl, n_batches):
        if cpu:
            last = to_cuda(b)
            assert isinstance(last, torch.Tensor) and last.is_cuda, type(last)
        else:
            last = b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del last
    return n_batches / dt


def _bytes(x) -> np.ndarray:
    x = getattr(x, "data", x)
    x = x.cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    return np.ascontiguousarray(x).reshape(-1).view(np.uint8)


def check_parity(ds, B: int) -> None:
    cpu_b = next(iter(ds.to_dataloader(batch_size=B, num_workers=0)))
    gpu_b = next(iter(ds.to_dataloader(batch_size=B, num_workers=0, device="cuda")))
    dev = to_cuda(cpu_b)
    assert isinstance(dev, torch.Tensor) and dev.is_cuda, type(dev)
    assert np.array_equal(_bytes(cpu_b), _bytes(gpu_b)), "GPU haplotypes differ"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-regions", type=int, default=400)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--work", type=Path, default=Path("/root/gvl_bench_hap_scratch"))
    args = ap.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA device"
    name = torch.cuda.get_device_name(0)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {name}")
    _sysinfo.write_and_log(
        HERE,
        extra={
            "gpu": name,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    )
    ds = build_dataset(args.work, args.n_regions)
    print(f"dataset {ds.shape} regions x samples, output length {L}")
    ds[0, 0]  # touch the data once (serial) before any forking

    rows = []
    for B in BATCH_SIZES:
        n_batches = min(args.batches, len(ds) // B)
        assert n_batches >= 50, f"only {n_batches} batches at B={B}"
        check_parity(ds, B)
        for W in WORKERS:
            res = {}
            for label, kw in (("cpu", {}), ("gpu", {"device": "cuda"})):
                dl = ds.to_dataloader(batch_size=B, num_workers=W, drop_last=True, **kw)
                is_cpu = label == "cpu"
                run_epoch(dl, n_batches, is_cpu)  # warm-up
                reps = [run_epoch(dl, n_batches, is_cpu) for _ in range(args.reps)]
                res[label] = float(np.median(reps))
            sp = res["gpu"] / res["cpu"]
            print(
                f"B={B:>2} W={W}: cpu {res['cpu']:7.2f} b/s  gpu {res['gpu']:7.2f} b/s"
                f"  speedup {sp:5.2f}x  ({n_batches} batches)  [parity ok]",
                flush=True,
            )
            rows.append((f"B{B}_W{W}", B, W, L, res["cpu"], res["gpu"], sp))

    with open(HERE / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "samples", "W", "L", "cpu_bps", "gpu_bps", "speedup"])
        for cfg, B, W, ln, c, g, s in rows:
            w.writerow([cfg, B, W, ln, f"{c:.3f}", f"{g:.3f}", f"{s:.2f}"])
    print(f"wrote {HERE / 'results.csv'}")


if __name__ == "__main__":
    main()
