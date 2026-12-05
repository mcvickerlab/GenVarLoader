"""Print the README results table and verdict ratios from results.csv."""

import csv
import sys

path = (
    sys.argv[1] if len(sys.argv) > 1 else "experiments/bench_rayon_prefault/results.csv"
)
rows = list(csv.DictReader(open(path)))
d = {(int(r["threads"]), r["kernel"], r["alloc"], r["parallel"]): r for r in rows}
print("| threads | kernel | alloc | parallel | min ms | GB/s |")
print("|---|---|---|---|---|---|")
for r in rows:
    print(
        f"| {r['threads']} | {r['kernel']} | {r['alloc']} | {r['parallel']} | "
        f"{float(r['min_ms']):.3f} | {float(r['gbps']):.2f} |"
    )
print()
print("serial/parallel speedup (min ms), core kernel:")
for t in (1, 2, 4, 8, 16, 32):
    out = []
    for al in ("prefault", "fresh"):
        s = float(d[(t, "core", al, "False")]["min_ms"])
        p = float(d[(t, "core", al, "True")]["min_ms"])
        out.append(f"{al}={s / p:.2f}x")
    print(f"T={t}: " + ", ".join(out))
print(
    "loadavg1 range:",
    min(float(r["loadavg1"]) for r in rows),
    max(float(r["loadavg1"]) for r in rows),
)
print("total_bytes:", rows[0]["total_bytes"], "length:", rows[0]["length"])
