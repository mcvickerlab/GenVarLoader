"""Compact, lossless on-disk encoding for track intervals (dataset format 3).

A legacy (format 2) track directory holds four raw arrays: ``starts`` (i32),
``ends`` (i32), ``values`` (f32) and ``offsets`` (i64, ``n_rows + 1``), where a
row is one ``(region, sample)`` cell (or one region for annotation tracks).

An encoded track directory instead holds:

- ``encoding.json`` — how each column below is stored (its presence marks the
  directory as encoded; it is written last).
- ``rows.npy`` — i64 ``(n_rows, 2)``, each row's ``[lo, hi)`` slice of the
  interval stream below. Rows may share intervals: BigWig tracks are written
  as one stream per cluster of overlapping regions and sample, so overlapping
  regions store their common intervals once.
- ``bounds.npy`` — optional i32 ``(n_regions, 2)`` ``[start, end)`` per region.
  When present, decoded intervals are clipped to their row's region, which
  reproduces exactly what a per-region query returns.
- ``anchors.npy`` — i32 ``(n_rows,)``, start of each row's first interval (0 for
  an empty row).
- ``gaps.bin`` — ``start[k] - end[k-1]`` in the stream; only gaps between two
  intervals of the same row are read (others are stored as 0).
- ``lengths.bin`` — ``end - start``.
- ``values.bin`` — interval values.

``gaps`` and ``lengths`` use the unsigned dtype (u8/u16/u32) that minimises
total bytes; entries that do not fit (or are negative, e.g. overlapping Table
intervals) hold the dtype's max as a sentinel, with the true value in the
sidecar ``<column>_exc_idx.npy`` / ``<column>_exc_val.npy`` (both i64, sorted by
index). ``values`` use the narrowest of u8/i8/u16/i16 at a decimal scale
(``value = int / scale``, scale 1..10⁴) or f16/f32 that reproduces every value
exactly — e.g. phyloP (3 decimals) → i16 at scale 1000, mappability → u8 at 100.

Decoding reproduces the per-row legacy ``starts``/``ends``/``values`` exactly (a ``-0.0``
value may decode as ``0.0``), so every consumer sees the same intervals.
Readers decode only the rows a batch asks for (:func:`gather_rows`); legacy
directories stay zero-copy memmaps.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from seqpro.rag import Ragged

from .._ragged import RaggedIntervals
from .._utils import lengths_to_offsets

ENCODING_FILE = "encoding.json"
ENCODING_VERSION = 1
_LEGACY = ("starts", "ends", "values")
_CHUNK = 1 << 24
_EXC_BYTES = 16  # one i64 index + one i64 value per exception

_INT_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.uint32))
_SCALES = (1, 10, 100, 1000, 10000)
# (dtype, scale) value encodings, in order of preference among equal sizes
_VALUE_ENCODINGS = tuple(
    sorted(
        [(np.dtype(dt), s) for s in _SCALES for dt in (np.uint8, np.int8)]
        + [(np.dtype(dt), s) for s in _SCALES for dt in (np.uint16, np.int16)]
        + [(np.dtype(np.float16), 1), (np.dtype(np.float32), 1)],
        key=lambda e: e[0].itemsize,
    )
)


def is_encoded(track_dir: Path) -> bool:
    """Whether ``track_dir`` holds an encoded (format 3) track."""
    return (Path(track_dir) / ENCODING_FILE).exists()


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------


class _IntFit:
    """Counts, per candidate dtype, the entries that would become exceptions."""

    def __init__(self) -> None:
        self.n = 0
        self.n_exc = {dt: 0 for dt in _INT_DTYPES}

    def update(self, x: NDArray[np.int64]) -> None:
        self.n += len(x)
        for dt in _INT_DTYPES:
            sentinel = np.iinfo(dt).max
            self.n_exc[dt] += int(((x < 0) | (x >= sentinel)).sum())

    def best(self) -> np.dtype:
        return min(
            _INT_DTYPES,
            key=lambda dt: self.n * dt.itemsize + self.n_exc[dt] * _EXC_BYTES,
        )


def _decode_values(q: NDArray, dtype: np.dtype, scale: int) -> NDArray[np.float32]:
    if scale == 1:
        return q.astype(np.float32)
    return (q.astype(np.float64) / scale).astype(np.float32)


class _ValueFit:
    """Tracks which value encodings reproduce every value seen so far."""

    def __init__(self) -> None:
        self.ok = dict.fromkeys(_VALUE_ENCODINGS, True)

    def update(self, v: NDArray[np.float32]) -> None:
        if len(v) == 0:
            return
        finite = bool(np.isfinite(v).all())
        v64 = v.astype(np.float64)
        rounded = {s: np.round(v64 * s) for s in _SCALES} if finite else {}
        for enc, still in self.ok.items():
            if not still:
                continue
            dt, scale = enc
            if dt == np.float32:
                continue
            if dt.kind == "f":
                with np.errstate(over="ignore"):
                    rt = v.astype(dt).astype(np.float32)
                self.ok[enc] = bool(((rt == v) | (np.isnan(rt) & np.isnan(v))).all())
                continue
            if not finite:
                self.ok[enc] = False
                continue
            q = rounded[scale]
            info = np.iinfo(dt)
            if q.min() < info.min or q.max() > info.max:
                self.ok[enc] = False
                continue
            self.ok[enc] = bool((_decode_values(q.astype(dt), dt, scale) == v).all())

    def best(self) -> tuple[np.dtype, int]:
        return next(enc for enc in _VALUE_ENCODINGS if self.ok[enc])


def _load_rows(d: Path) -> NDArray[np.int64]:
    """``(n_rows, 2)`` ``[lo, hi)`` row slices of a raw (unencoded) track dir.

    A format 2 / Table / annotation dir has ``offsets.npy`` (disjoint rows); a
    BigWig dir written as shared streams has ``rows.npy``.
    """
    if (d / "offsets.npy").exists():
        off = np.fromfile(d / "offsets.npy", np.int64)
        return np.stack([off[:-1], off[1:]], axis=1)
    return np.fromfile(d / "rows.npy", np.int64).reshape(-1, 2)


class _Joined:
    """Which stream positions ``k`` are preceded, within some row, by ``k - 1``.

    Only those gaps are ever read back; every other gap is stored as 0.
    """

    def __init__(self, rows: NDArray[np.int64]) -> None:
        lo, hi = rows[:, 0], rows[:, 1]
        multi = hi - lo >= 2
        self.plus = np.sort(lo[multi] + 1)
        self.minus = np.sort(hi[multi])

    def chunk(self, a: int, b: int) -> NDArray[np.bool_]:
        carry = int(np.searchsorted(self.plus, a)) - int(np.searchsorted(self.minus, a))
        p = self.plus[np.searchsorted(self.plus, a) : np.searchsorted(self.plus, b)]
        m = self.minus[np.searchsorted(self.minus, a) : np.searchsorted(self.minus, b)]
        diff = np.bincount(p - a, minlength=b - a) - np.bincount(m - a, minlength=b - a)
        return (carry + np.cumsum(diff)) > 0


def _chunk_fields(starts, ends, joined: _Joined, a: int, b: int):
    """Gaps and lengths (i64) for stream positions ``[a, b)``."""
    s = np.asarray(starts[a:b], np.int64)
    e = np.asarray(ends[a:b], np.int64)
    prev_end = np.empty_like(e)
    prev_end[1:] = e[:-1]
    prev_end[0] = ends[a - 1] if a > 0 else 0
    return np.where(joined.chunk(a, b), s - prev_end, 0), e - s


class _IntWriter:
    def __init__(self, d: Path, name: str, dtype: np.dtype) -> None:
        self.d, self.name, self.dtype = d, name, dtype
        self.sentinel = np.iinfo(dtype).max
        self.f = open(d / f"{name}.bin", "wb")
        self.exc_idx: list[NDArray[np.int64]] = []
        self.exc_val: list[NDArray[np.int64]] = []
        self.n_exc = 0

    def write(self, x: NDArray[np.int64], a: int) -> None:
        bad = (x < 0) | (x >= self.sentinel)
        if bad.any():
            pos = np.flatnonzero(bad)
            self.exc_idx.append(pos + a)
            self.exc_val.append(x[pos])
            self.n_exc += len(pos)
            x = np.where(bad, self.sentinel, x)
        x.astype(self.dtype).tofile(self.f)

    def close(self) -> dict:
        self.f.close()
        if self.n_exc:
            np.concatenate(self.exc_idx).tofile(self.d / f"{self.name}_exc_idx.npy")
            np.concatenate(self.exc_val).tofile(self.d / f"{self.name}_exc_val.npy")
        return {"dtype": self.dtype.str, "n_exc": self.n_exc}


def _nonempty(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def _memmap(p: Path, dtype) -> NDArray:
    if not _nonempty(p):
        return np.empty(0, dtype)
    return np.memmap(p, dtype=dtype, mode="r")


def _remove_legacy(d: Path) -> None:
    for name in (*_LEGACY, "offsets"):
        (d / f"{name}.npy").unlink(missing_ok=True)


def encode_track_dir(track_dir: Path) -> None:
    """Re-encode a legacy track directory in place (no-op if already encoded).

    Crash-safe: the encoded files are complete before ``encoding.json`` lands,
    and the legacy files are removed only after it does.
    """
    d = Path(track_dir)
    if is_encoded(d):
        _remove_legacy(d)  # leftovers from an interrupted encode
        return
    rows = _load_rows(d)
    joined = _Joined(rows)
    starts = _memmap(d / "starts.npy", np.int32)
    ends = _memmap(d / "ends.npy", np.int32)
    values = _memmap(d / "values.npy", np.float32)
    n = len(starts)

    # pass 1: choose encodings
    gap_fit, len_fit, val_fit = _IntFit(), _IntFit(), _ValueFit()
    for a in range(0, n, _CHUNK):
        b = min(a + _CHUNK, n)
        gaps, lens = _chunk_fields(starts, ends, joined, a, b)
        if len(lens) and int(lens.min()) < 0:
            raise ValueError(f"Interval with end < start in {d}.")
        gap_fit.update(gaps)
        len_fit.update(lens)
        val_fit.update(np.asarray(values[a:b]))
    val_dt, scale = val_fit.best()

    # pass 2: write
    anchors = np.zeros(len(rows), np.int32)
    nonempty = rows[:, 1] > rows[:, 0]
    if n:
        anchors[nonempty] = starts[rows[nonempty, 0]]
    anchors.tofile(d / "anchors.npy")
    rows_tmp = d / "rows.npy.tmp"
    rows.tofile(rows_tmp)
    os.replace(rows_tmp, d / "rows.npy")
    gw = _IntWriter(d, "gaps", gap_fit.best())
    lw = _IntWriter(d, "lengths", len_fit.best())
    with open(d / "values.bin", "wb") as fv:
        for a in range(0, n, _CHUNK):
            b = min(a + _CHUNK, n)
            gaps, lens = _chunk_fields(starts, ends, joined, a, b)
            gw.write(gaps, a)
            lw.write(lens, a)
            v = np.asarray(values[a:b])
            if val_dt.kind == "f":
                v.astype(val_dt).tofile(fv)
            else:
                np.round(v.astype(np.float64) * scale).astype(val_dt).tofile(fv)
    meta = {
        "version": ENCODING_VERSION,
        "gaps": gw.close(),
        "lengths": lw.close(),
        "values": {"dtype": val_dt.str, "scale": scale},
    }
    del starts, ends, values
    tmp = d / (ENCODING_FILE + ".tmp")
    tmp.write_text(json.dumps(meta))
    os.replace(tmp, d / ENCODING_FILE)
    _remove_legacy(d)


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _IntColumn:
    data: NDArray
    exc_idx: NDArray[np.int64]
    exc_val: NDArray[np.int64]


@dataclass(frozen=True)
class _ValueColumn:
    data: NDArray
    scale: int
    lut: NDArray[np.float32]
    """Decoded value of every 1/2-byte code (empty for f32 columns)."""


def _value_lut(dtype: np.dtype, scale: int) -> NDArray[np.float32]:
    if dtype.itemsize == 4:
        return np.empty(0, np.float32)
    codes = np.arange(1 << (8 * dtype.itemsize), dtype=np.uint64)
    codes = codes.astype(f"<u{dtype.itemsize}").view(dtype)
    if dtype.kind == "f":
        return codes.astype(np.float32)
    return _decode_values(codes, dtype, scale)


def _bytes(a: NDArray) -> NDArray[np.uint8]:
    return a.view(np.uint8) if len(a) else np.empty(0, np.uint8)


@dataclass(frozen=True)
class EncodedIntervals:
    """Read-side view of an encoded track (see module docstring).

    ``shape`` mirrors the legacy ``RaggedIntervals`` shape — ``(n_regions,
    n_samples, None)`` for sample tracks, ``(n_regions, None)`` for annotation
    tracks — so row ``r * n_samples + s`` is cell ``(r, s)``.
    """

    rows: NDArray[np.int64]
    """``(n_rows, 2)`` ``[lo, hi)`` slices into the interval stream."""
    bounds: NDArray[np.int32] | None
    """``(n_regions, 2)`` clip bounds per region, or None if rows are pre-clipped."""
    anchors: NDArray[np.int32]
    gaps: _IntColumn
    lengths: _IntColumn
    values: _ValueColumn
    shape: tuple

    def row_lengths(self, rows: NDArray[np.integer]) -> NDArray[np.int64]:
        r = self.rows[np.asarray(rows, np.int64)]
        return (r[:, 1] - r[:, 0]).astype(np.int64)

    @property
    def _n_samples(self) -> int:
        # bounds are per region; rows are region-major (region * n_samples + sample)
        assert self.bounds is not None
        return max(1, len(self.rows) // max(1, len(self.bounds)))

    def decode(
        self, rows: NDArray[np.integer]
    ) -> tuple[
        NDArray[np.int32], NDArray[np.int32], NDArray[np.float32], NDArray[np.int64]
    ]:
        """Decode ``rows`` into packed legacy ``(starts, ends, values, offsets)``."""
        from ..genvarloader import decode_track_rows

        rows = np.ascontiguousarray(rows, np.int64)
        g, ln, v = self.gaps, self.lengths, self.values
        if self.bounds is None:
            clip = np.empty(0, np.int32)
        else:
            clip = np.ascontiguousarray(self.bounds[rows // self._n_samples]).ravel()
        return decode_track_rows(
            rows,
            self.rows.reshape(-1),
            self.anchors,
            _bytes(g.data),
            g.data.dtype.itemsize,
            g.exc_idx,
            g.exc_val,
            _bytes(ln.data),
            ln.data.dtype.itemsize,
            ln.exc_idx,
            ln.exc_val,
            _bytes(v.data),
            v.data.dtype.itemsize,
            v.lut,
            clip,
            True,
        )


def _open_int_column(d: Path, name: str, meta: dict) -> _IntColumn:
    if meta["n_exc"]:
        exc_idx = np.fromfile(d / f"{name}_exc_idx.npy", np.int64)
        exc_val = np.fromfile(d / f"{name}_exc_val.npy", np.int64)
    else:
        exc_idx = exc_val = np.empty(0, np.int64)
    return _IntColumn(
        _memmap(d / f"{name}.bin", np.dtype(meta["dtype"])), exc_idx, exc_val
    )


def open_encoded(track_dir: Path, shape: tuple | None = None) -> EncodedIntervals:
    """Open an encoded track directory for reading."""
    d = Path(track_dir)
    meta = json.loads((d / ENCODING_FILE).read_text())
    if meta.get("version") != ENCODING_VERSION:
        raise ValueError(
            f"Track at {d} uses encoding version {meta.get('version')}; this "
            f"genvarloader reads version {ENCODING_VERSION}. Upgrade genvarloader."
        )
    rows = _memmap(d / "rows.npy", np.int64).reshape(-1, 2)
    bounds = None
    if (d / "bounds.npy").exists():
        bounds = _memmap(d / "bounds.npy", np.int32).reshape(-1, 2)
    vmeta = meta["values"]
    val_dt = np.dtype(vmeta["dtype"])
    return EncodedIntervals(
        rows=rows,
        bounds=bounds,
        anchors=_memmap(d / "anchors.npy", np.int32),
        gaps=_open_int_column(d, "gaps", meta["gaps"]),
        lengths=_open_int_column(d, "lengths", meta["lengths"]),
        values=_ValueColumn(
            _memmap(d / "values.bin", val_dt),
            int(vmeta["scale"]),
            _value_lut(val_dt, int(vmeta["scale"])),
        ),
        shape=shape if shape is not None else (len(rows), None),
    )


def decode_track_dir(src: Path, dst: Path) -> None:
    """Write the legacy (format 2) layout of encoded track ``src`` into ``dst``."""
    itv = open_encoded(Path(src))
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    lens = np.asarray(itv.rows[:, 1] - itv.rows[:, 0])
    offsets = lengths_to_offsets(lens)
    n_rows = len(lens)
    with (
        open(dst / "starts.npy", "wb") as fs,
        open(dst / "ends.npy", "wb") as fe,
        open(dst / "values.npy", "wb") as fv,
    ):
        a = 0
        while a < n_rows:
            # ~_CHUNK intervals per step, at least one row
            b = int(np.searchsorted(offsets, offsets[a] + _CHUNK, side="right")) - 1
            b = min(max(b, a + 1), n_rows)
            s, e, v, _ = itv.decode(np.arange(a, b, dtype=np.int64))
            s.tofile(fs)
            e.tofile(fe)
            v.tofile(fv)
            a = b
    offsets.tofile(dst / "offsets.npy")


# ---------------------------------------------------------------------------
# read helpers
# ---------------------------------------------------------------------------

TrackIntervals = RaggedIntervals | EncodedIntervals
"""What :class:`~genvarloader._dataset._tracks.Tracks` holds per track."""


def gather_rows(
    itvs: TrackIntervals, rows: NDArray[np.integer]
) -> tuple[RaggedIntervals, NDArray[np.integer]]:
    """Intervals and row indices to hand a paint/realign kernel for ``rows``.

    Legacy tracks pass through unchanged (zero-copy). Encoded tracks decode just
    ``rows`` into a packed ``(len(rows), None)`` :class:`RaggedIntervals` and
    return ``arange(len(rows))`` as the new row indices.
    """
    if isinstance(itvs, RaggedIntervals):
        return itvs, rows
    s, e, v, off = itvs.decode(rows)
    shape = (len(off) - 1, None)
    packed = RaggedIntervals(
        Ragged.from_offsets(s, shape, off),
        Ragged.from_offsets(e, shape, off),
        Ragged.from_offsets(v, shape, off),
    )
    return packed, np.arange(len(off) - 1, dtype=np.int64)


def row_lengths(itvs: TrackIntervals, rows: NDArray[np.integer]) -> NDArray[np.int64]:
    """Number of intervals in each of ``rows`` (flat row indices)."""
    if isinstance(itvs, EncodedIntervals):
        return itvs.row_lengths(rows)
    off = np.asarray(itvs.starts.offsets)
    rows = np.asarray(rows, np.int64)
    return (off[rows + 1] - off[rows]).astype(np.int64)


def load_track_arrays(
    track_dir: Path,
) -> tuple[
    NDArray[np.int64], NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]
]:
    """Whole track as legacy ``(offsets, starts, ends, values)`` arrays, either layout."""
    d = Path(track_dir)
    if is_encoded(d):
        itv = open_encoded(d)
        n_rows = len(itv.rows)
        s, e, v, off = itv.decode(np.arange(n_rows, dtype=np.int64))
        return off, s, e, v
    return (
        np.fromfile(d / "offsets.npy", np.int64),
        np.fromfile(d / "starts.npy", np.int32),
        np.fromfile(d / "ends.npy", np.int32),
        np.fromfile(d / "values.npy", np.float32),
    )
