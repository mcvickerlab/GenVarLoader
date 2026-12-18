"""Multi-track outputs must be laid out ``(batch, track, [ploidy], length)``.

Regression for a bug where per-track blocks were filled track-major
(``[t0: b0 b1 ...][t1: b0 b1 ...]``) while the offsets/shape claimed
``(b, t, ...)``-major, so ``ds.with_tracks(["a", "b"])[r, s][:, 0]`` returned a
mix of tracks and items instead of track ``a``.
"""

import genvarloader as gvl
import numpy as np
import polars as pl
import pytest

SAMPLES = ["s0", "s1", "s2"]
COLS = ["sample_id", "chrom", "start", "end", "value"]


def _table(name: str, sign: int, contigs: dict[str, int], step: int) -> gvl.Table:
    """Unique value per (sample, contig, position bin) so any misplacement shows."""
    rows = []
    for si, s in enumerate(SAMPLES):
        for ci, (c, end) in enumerate(contigs.items()):
            for p in range(0, end, step):
                v = sign * (1e7 * si + 1e6 * ci + p / step + 1)
                rows.append((s, c, p, p + step, v))
    return gvl.Table(name, pl.DataFrame(rows, schema=COLS, orient="row"))


def _assert_tracks_match(both, single, track: int):
    """``both[:, track]`` must equal the single-track read ``single[:, 0]``."""
    if hasattr(both, "to_padded"):  # ragged: pad both to compare (NaN == NaN here)
        both, single = both.to_padded(np.nan), single.to_padded(np.nan)
    np.testing.assert_array_equal(np.asarray(both)[:, track], np.asarray(single)[:, 0])


@pytest.fixture(scope="module")
def tracks_only_ds(tmp_path_factory):
    contigs = {"chr1": 2000}
    bed = pl.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "chromStart": [0, 100, 300, 500],
            "chromEnd": [50, 170, 340, 560],  # ragged lengths
        }
    )
    out = tmp_path_factory.mktemp("multi_track") / "tracks_only.gvl"
    gvl.write(
        out,
        bed,
        tracks=[_table("a", 1, contigs, 10), _table("b", -1, contigs, 10)],
    )
    return gvl.Dataset.open(out)


@pytest.mark.parametrize("output_length", [40, "ragged"])
def test_tracks_only_multi_track_order(tracks_only_ds, output_length):
    ds = tracks_only_ds.with_len(output_length)
    r = np.arange(4).repeat(3)
    s = np.tile(np.arange(3), 4)
    both = ds.with_tracks(["a", "b"])[r, s]
    for t, name in enumerate(["a", "b"]):
        _assert_tracks_match(both, ds.with_tracks(name)[r, s], t)


@pytest.fixture(scope="module")
def haps_tracks_ds(source_bed, vcf_dir, reference, tmp_path_factory):
    from genoray import VCF

    contigs = {"chr1": 2_000_000, "chr2": 2_000_000}
    out = tmp_path_factory.mktemp("multi_track") / "haps_tracks.gvl"
    gvl.write(
        path=out,
        bed=source_bed,
        variants=VCF(vcf_dir / "filtered_source.vcf.gz"),
        tracks=[_table("a", 1, contigs, 1000), _table("b", -1, contigs, 1000)],
    )
    return gvl.Dataset.open(out, reference=reference)


@pytest.mark.parametrize("output_length", [16, "ragged"])
def test_haps_tracks_multi_track_order(haps_tracks_ds, output_length):
    ds = haps_tracks_ds.with_len(output_length)
    n_r, n_s = ds.n_regions, ds.n_samples
    r = np.arange(n_r).repeat(n_s)
    s = np.tile(np.arange(n_s), n_r)
    _, both = ds.with_tracks(["a", "b"])[r, s]
    for t, name in enumerate(["a", "b"]):
        _, single = ds.with_tracks(name)[r, s]
        _assert_tracks_match(both, single, t)
