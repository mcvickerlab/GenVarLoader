r"""Is the track read on the critical path of the mixed streaming drive (issue #378)?

`RustTable.count/intervals` and the BigWig `count_intervals`/`bigwig_intervals`
FFI calls hold the GIL for the whole query. Before releasing it (and making the
drive overlap the track read with variant work), measure whether the track read
matters at all, the way SVAR2 PR-3 was gated.

For a `vcfixture bulk` VCF cohort (reuses `bench_streaming.py`'s fixture
helpers), drives `StreamingDataset(...).to_iter(batch_size)` over the SAME
variants with four track configurations and reports, best/median-of-N:

  - wall          -- full sweep wall time
  - read_window / window / batch -- seconds inside the track FFI read, the
                     per-window track composition (read + realign inputs), and
                     the per-batch rasterize+realign (see `_Timer`)

`variants` is the no-track baseline; `table`, `bigwig`, `both` add tracks. The
critical-path question is answered by `wall(table) - wall(variants)` vs
`read_window`: if the track read is serial with the consumer, the wall delta is
about `read_window` (nothing overlaps it); the GIL only matters if something ELSE
in Python could run during it, and the engine's producer thread is a Rust
thread that never needs the GIL.

Generate the fixture first (shared node; keep it small):
    N=1000 SIZE=20MB CONTIGS=chr1 OUT_DIR=/tmp/gil378 \
        bash benchmarking/streaming/gen_fixtures.sh vcf
Run:
    python benchmarking/streaming/mixed_track_gil.py --fixture-dir /tmp/gil378 \
        --n 1000 --repeats 5
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyBigWig

sys.path.insert(0, str(Path(__file__).parent))
import bench_streaming as bs  # noqa: E402

import genvarloader as gvl  # noqa: E402
from genvarloader._dataset import _track_stream  # noqa: E402


def _samples_of(bcf: Path) -> list[str]:
    import subprocess

    out = subprocess.run(
        ["bcftools", "query", "-l", str(bcf)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return out.split()


def _make_table(
    samples: list[str], contig: str, span: int, per_sample: int, seed: int
) -> gvl.Table:
    rng = np.random.default_rng(seed)
    n = len(samples) * per_sample
    starts = rng.integers(0, span - 200, n).astype(np.int32)
    lens = rng.integers(20, 200, n).astype(np.int32)
    df = pl.DataFrame(
        {
            "sample_id": np.repeat(samples, per_sample),
            "chrom": [contig] * n,
            "start": starts,
            "end": starts + lens,
            "value": rng.random(n, dtype=np.float32),
        }
    )
    return gvl.Table("tbl", df)


def _make_bigwigs(
    samples: list[str], contig: str, span: int, per_sample: int, seed: int, out: Path
) -> gvl.BigWigs:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = {}
    for s in samples:
        p = out / f"{s}.bw"
        if not p.exists():
            starts = np.unique(rng.integers(0, span - 200, per_sample)).astype(np.int64)
            ends = starts + rng.integers(20, 200, len(starts))
            ends = np.minimum(ends, np.append(starts[1:], span))
            keep = ends > starts
            with pyBigWig.open(str(p), "w") as bw:
                bw.addHeader([(contig, span)])
                bw.addEntries(
                    [contig] * int(keep.sum()),
                    starts[keep].tolist(),
                    ends=ends[keep].tolist(),
                    values=rng.random(int(keep.sum())).astype(np.float32).tolist(),
                )
        paths[s] = str(p)
    return gvl.BigWigs("bw", paths)


class _Timer:
    """Accumulates wall time spent in the track-related drive stages.

    Stages: `read_window` (`_TrackBackend.read_window`, the FFI track read this
    issue is about), `window` (`StreamingDataset._mixed_track_window`, the whole
    per-window composition incl. the realign-input read and interval coercion),
    and `batch` (`StreamingDataset._mixed_tracks_batch`, per-batch rasterize +
    realign). Nested stages double-count by design (`window` contains
    `read_window`).
    """

    _targets = (
        ("read_window", _track_stream._TrackBackend, "read_window"),
        ("window", gvl.StreamingDataset, "_mixed_track_window"),
        ("batch", gvl.StreamingDataset, "_mixed_tracks_batch"),
    )

    def __init__(self) -> None:
        self.total = {k: 0.0 for k, _, _ in self._targets}
        self._orig: dict[str, object] = {}

    def __enter__(self):
        for key, cls, attr in self._targets:
            orig = getattr(cls, attr)
            self._orig[key] = orig

            def timed(*a, _orig=orig, _key=key, **k):
                t = time.perf_counter()
                try:
                    return _orig(*a, **k)
                finally:
                    self.total[_key] += time.perf_counter() - t

            setattr(cls, attr, timed)
        return self

    def __exit__(self, *exc):
        for key, cls, attr in self._targets:
            setattr(cls, attr, self._orig[key])


def _drive(sds, batch_size: int) -> tuple[float, dict[str, float], int]:
    with _Timer() as tm:
        t0 = time.perf_counter()
        rows = 0
        for _data, r, _s in sds.to_iter(batch_size=batch_size):
            rows += len(r)
        wall = time.perf_counter() - t0
    return wall, dict(tm.total), rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fixture-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-regions", type=int, default=256)
    ap.add_argument("--region-len", type=int, default=16384)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument(
        "--intervals-per-sample",
        type=int,
        default=50_000,
        help="Track intervals per sample over the contig span.",
    )
    ap.add_argument(
        "--configs",
        nargs="+",
        default=["variants", "table", "bigwig", "both"],
        choices=["variants", "table", "bigwig", "both"],
    )
    args = ap.parse_args()

    fdir = args.fixture_dir
    variants = bs._filtered_variants_for_dataset("vcf", fdir, args.n)
    lens = bs._contig_lengths(fdir / f"bench_{args.n}.bcf")
    ref = fdir / f"bench_{args.n}.ref.fa"
    bs._build_reference(lens, ref, seed=0)
    bed = bs._make_bed(lens, args.n_regions, args.region_len)
    contig, span = next(iter(lens.items()))
    samples = _samples_of(fdir / f"bench_{args.n}.bcf")

    table = bigwigs = None
    if any(c in ("table", "both") for c in args.configs):
        table = _make_table(samples, contig, span, args.intervals_per_sample, 1)
    if any(c in ("bigwig", "both") for c in args.configs):
        bigwigs = _make_bigwigs(
            samples, contig, span, args.intervals_per_sample, 2, fdir / "bw"
        )
    tracks_for = {
        "variants": None,
        "table": table,
        "bigwig": bigwigs,
        "both": [table, bigwigs],
    }

    print(
        f"n={args.n} regions={len(bed)} region_len={args.region_len} "
        f"batch={args.batch_size} intervals/sample={args.intervals_per_sample}"
    )
    for cfg in args.configs:
        walls: list[float] = []
        stages: dict[str, list[float]] = {k: [] for k, _, _ in _Timer._targets}
        rows = 0
        for _ in range(args.repeats):
            sds = gvl.StreamingDataset(
                bed, reference=ref, variants=variants, tracks=tracks_for[cfg]
            ).with_seqs("haplotypes")
            w, t, rows = _drive(sds, args.batch_size)
            walls.append(w)
            for k, v in t.items():
                stages[k].append(v)
        line = (
            f"{cfg:9s} rows={rows} wall best/med/max="
            f"{min(walls):.3f}/{statistics.median(walls):.3f}/{max(walls):.3f}s"
        )
        for k, v in stages.items():
            line += f"  {k}={min(v):.2f}-{max(v):.2f}s"
        print(line)


if __name__ == "__main__":
    main()
