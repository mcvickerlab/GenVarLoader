"""figwig and bigWig fixture writers for the `gvl.FigWigs` tests.

`write_fw` writes C3-style files (somatic-gene-reg `haptracks.fwio.track_meta`): one
float32 track per name with the attributes `name, dtype, sample, assay, kind`.
"""

from pathlib import Path

import numpy as np

C3_ATTRS = ("name", "dtype", "sample", "assay", "kind")


def write_fw(
    path: Path,
    chrom_sizes: dict[str, int],
    signals: dict[str, dict[str, np.ndarray]],
    *,
    sample: str | None,
    assay: str = "atac",
    dtypes: dict[str, str] | None = None,
    extra: dict[str, dict] | None = None,
) -> Path:
    """Write a figwig file whose tracks are `signals`, in `signals` order.

    Args:
        path: output path.
        chrom_sizes: contig lengths, in file order.
        signals: `signals[track_name][contig]` is the full per-base array of that contig.
        sample: the `sample` attribute of every track; None omits it.
        assay: the `assay` attribute of every track.
        dtypes: declared dtype per track name (default float32).
        extra: per track name, attributes merged into (and overriding) the defaults.
    """
    import figwig

    dtypes = dtypes or {}
    extra = extra or {}
    names = list(signals)
    meta = []
    for n in names:
        m: dict = {
            "name": n,
            "dtype": dtypes.get(n, "float32"),
            "assay": assay,
            "kind": "density" if n == "assignable" else "signal",
        }
        if sample is not None:
            m["sample"] = sample
        m.update(extra.get(n, {}))
        meta.append(m)
    w = figwig.FigWigWriter(path, dict(chrom_sizes), meta, n_jobs=1)
    for c in chrom_sizes:
        arr = np.stack([np.asarray(signals[n][c]) for n in names])
        w.write([c], [0], arr[None])
    w.close()
    return path


def write_bw(
    path: Path, chrom_sizes: dict[str, int], signal: dict[str, np.ndarray]
) -> Path:
    """Write a bigWig with one entry per non-zero base (no explicit zeros)."""
    import pyBigWig

    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([(c, int(n)) for c, n in chrom_sizes.items()], maxZooms=0)
        for c in chrom_sizes:
            vals = np.asarray(signal[c], dtype=np.float64)
            pos = np.flatnonzero(vals)
            if len(pos) == 0:
                continue
            bw.addEntries(
                [c] * len(pos),
                pos.tolist(),
                ends=(pos + 1).tolist(),
                values=vals[pos].tolist(),
            )
    return path
