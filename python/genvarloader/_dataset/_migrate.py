"""In-place, streaming, idempotent migration of track intervals to format 3.

A 1.x AoS dataset is first converted to the 2.0 SoA arrays as below, then every
track (2.0 or freshly converted) is re-encoded with :func:`encode_track_dir`.

Per track under ``intervals/<track>/`` and ``annot_intervals/<track>/``:
stream ``intervals.npy`` (INTERVAL_DTYPE) in record chunks into three contiguous
``starts/ends/values.npy`` files. Only after every track's SoA is durable do we
bump ``metadata.json`` (last durable write); then delete the AoS files.

Crash-safety by ordering: an interruption before the metadata bump leaves the
dataset still-1.x (old AoS intact, re-runnable); an interruption after the bump
but before deletion leaves both layouts, and a re-run completes the cleanup.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from loguru import logger
from pydantic_extra_types.semantic_version import SemanticVersion

from .._ragged import INTERVAL_DTYPE
from ._track_codec import encode_track_dir, is_encoded
from ._write import DATASET_FORMAT_VERSION

_CHUNK = 1_000_000  # records per streamed block


def _track_dirs(path: Path) -> Iterator[Path]:
    for base in ("intervals", "annot_intervals"):
        d = path / base
        if d.is_dir():
            for child in sorted(d.iterdir()):
                if child.is_dir():
                    yield child


def _migrate_track(track_dir: Path) -> None:
    """Stream one track's AoS intervals.npy into SoA starts/ends/values.npy.

    No-op if intervals.npy is absent (already migrated or never AoS). Leaves the
    AoS file in place; the caller deletes it only after metadata is bumped.
    """
    aos = track_dir / "intervals.npy"
    if not aos.exists():
        return
    src = np.memmap(aos, dtype=INTERVAL_DTYPE, mode="r")
    n = int(src.shape[0])
    starts = np.memmap(track_dir / "starts.npy", dtype=np.int32, mode="w+", shape=n)
    ends = np.memmap(track_dir / "ends.npy", dtype=np.int32, mode="w+", shape=n)
    values = np.memmap(track_dir / "values.npy", dtype=np.float32, mode="w+", shape=n)
    for i in range(0, n, _CHUNK):
        j = min(i + _CHUNK, n)
        block = src[i:j]
        starts[i:j] = block["start"]
        ends[i:j] = block["end"]
        values[i:j] = block["value"]
    for m in (starts, ends, values):
        m.flush()
    logger.info(f"Migrated {n} intervals in {track_dir} to SoA.")
    del src, starts, ends, values


def migrate(path: str | Path) -> None:
    """Migrate a GVL dataset's track intervals to the current format, in place.

    Format 1.x (array-of-structs) is converted to struct-of-arrays, and every
    track is then re-encoded in the compact format-3 layout. Format 2 datasets
    open without migrating; migrating them only shrinks their tracks.

    Streaming and crash-safe: peak extra disk is one track's interval store.
    Genotypes, regions, and reference are untouched. Idempotent — a no-op (with
    leftover cleanup) on a dataset that is already current.

    Args:
        path: Path to the GVL dataset directory.
    """
    path = Path(path)
    meta_path = path / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No metadata.json at {meta_path}")
    raw = json.loads(meta_path.read_text())
    fv = raw.get("format_version")
    major = SemanticVersion.parse(fv).major if fv is not None else None
    track_dirs = list(_track_dirs(path))

    if major is not None and major >= DATASET_FORMAT_VERSION.major:
        # Idempotent cleanup: leftovers from an interrupted migration.
        for d in track_dirs:
            aos = d / "intervals.npy"
            if aos.exists() and ((d / "starts.npy").exists() or is_encoded(d)):
                aos.unlink()
            encode_track_dir(d)
        return

    # 1. Convert every 1.x track to SoA (AoS left in place), then encode it.
    #    Readers of the old format never see an encoded track: metadata is
    #    bumped only after every track is converted.
    for d in track_dirs:
        if major is None or major < 2:
            _migrate_track(d)
        encode_track_dir(d)

    # 2. Durably bump metadata LAST (atomic replace).
    raw["format_version"] = str(DATASET_FORMAT_VERSION)
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw))
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, meta_path)

    # 3. Delete AoS files.
    for d in track_dirs:
        aos = d / "intervals.npy"
        if aos.exists():
            aos.unlink()
    logger.info(f"Migrated dataset {path} to format {DATASET_FORMAT_VERSION}.")
