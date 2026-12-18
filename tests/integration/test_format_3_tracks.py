"""Format 3.0 stores track intervals in the compact encoded layout; format 2.0
(legacy struct-of-arrays) datasets still open and read identically."""

from __future__ import annotations

import json
import shutil

import numpy as np

import genvarloader as gvl
from genvarloader._dataset._track_codec import (
    ENCODING_FILE,
    decode_track_dir,
    is_encoded,
)
from genvarloader._dataset._write import DATASET_FORMAT_VERSION


def test_dataset_version_is_3(track_dataset_path):
    assert str(DATASET_FORMAT_VERSION) == "3.1.0"
    meta = json.loads((track_dataset_path / "metadata.json").read_text())
    assert meta["format_version"] == str(DATASET_FORMAT_VERSION)


def test_encoded_files_present_and_legacy_absent(track_dataset_path):
    track_dir = track_dataset_path / "intervals" / "cov"
    assert is_encoded(track_dir)
    for name in (
        ENCODING_FILE,
        "rows.npy",
        "anchors.npy",
        "gaps.bin",
        "lengths.bin",
        "values.bin",
    ):
        assert (track_dir / name).exists(), name
    for name in (
        "starts.npy",
        "ends.npy",
        "values.npy",
        "offsets.npy",
        "intervals.npy",
    ):
        assert not (track_dir / name).exists(), name
    # the fixture's values are small integers -> stored as one byte each
    meta = json.loads((track_dir / ENCODING_FILE).read_text())
    assert meta["values"] == {"dtype": "|u1", "scale": 1}


def _to_format_2(src, dst):
    shutil.copytree(src, dst)
    for track_dir in (dst / "intervals").iterdir():
        legacy = track_dir.with_name(track_dir.name + ".legacy")
        decode_track_dir(track_dir, legacy)
        shutil.rmtree(track_dir)
        legacy.rename(track_dir)
    meta = json.loads((dst / "metadata.json").read_text())
    meta["format_version"] = "2.0.0"
    (dst / "metadata.json").write_text(json.dumps(meta))


def test_format_2_dataset_reads_identically(track_dataset_path, reference, tmp_path):
    v2 = tmp_path / "v2.gvl"
    _to_format_2(track_dataset_path, v2)
    assert (v2 / "intervals" / "cov" / "starts.npy").exists()

    for mode in ("tracks", "intervals"):
        new = gvl.Dataset.open(track_dataset_path, reference=reference)
        old = gvl.Dataset.open(v2, reference=reference)
        new = new.with_seqs(None).with_tracks("cov", mode)
        old = old.with_seqs(None).with_tracks("cov", mode)
        r = np.arange(new.n_regions)
        for s in range(new.n_samples):
            a, b = new[r, s], old[r, s]
            if mode == "tracks":
                np.testing.assert_array_equal(np.asarray(a.data), np.asarray(b.data))
            else:
                for f in ("starts", "ends", "values"):
                    np.testing.assert_array_equal(
                        np.asarray(getattr(a, f).data), np.asarray(getattr(b, f).data)
                    )
        np.testing.assert_array_equal(new.n_intervals(r, 0), old.n_intervals(r, 0))


def test_update_bumps_format_2_dataset(track_dataset_path, tmp_path):
    import polars as pl

    v2 = tmp_path / "v2.gvl"
    _to_format_2(track_dataset_path, v2)
    annot = pl.DataFrame(
        {"chrom": ["chr1"], "chromStart": [0], "chromEnd": [2_000_000], "score": [1.5]}
    )
    gvl.update(v2, annot_tracks={"a": annot})
    assert is_encoded(v2 / "annot_intervals" / "a")
    assert not is_encoded(v2 / "intervals" / "cov")  # untouched legacy track
    assert json.loads((v2 / "metadata.json").read_text())["format_version"] == str(
        DATASET_FORMAT_VERSION
    )
    gvl.Dataset.open(v2)  # mixed legacy + encoded tracks open fine


def test_migrate_compacts_format_2(track_dataset_path, tmp_path):
    v2 = tmp_path / "v2.gvl"
    _to_format_2(track_dataset_path, v2)
    gvl.migrate(v2)
    assert is_encoded(v2 / "intervals" / "cov")
    assert json.loads((v2 / "metadata.json").read_text())["format_version"] == str(
        DATASET_FORMAT_VERSION
    )
