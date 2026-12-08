"""Resolution and integrity for the GVL dataset -> .svar3 back-reference.

Mirrors _svar2_link.py, but the fingerprint covers the store's CONTENT, not
its layout: sample names, ploidy, contig names, and per-contig site count.
A store re-converted from the same data (e.g. after a genoray format bump)
still verifies; an appended store (new samples or sites) does not, because the
dataset's write-time region extension was computed for the old content.
"""

from __future__ import annotations

import os
from pathlib import Path

from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from ..genvarloader import Svar3Store


class Svar3Fingerprint(BaseModel):
    samples: list[str]
    ploidy: int
    contigs: list[str]
    n_sites: dict[str, int]


class Svar3Link(BaseModel):
    relative_path: str
    absolute_path: str
    fingerprint: Svar3Fingerprint


def _svar3_store_fingerprint(
    store_path: Path, store: "Svar3Store | None" = None
) -> Svar3Fingerprint:
    """Read the content fingerprint of the ``.svar3`` store at ``store_path``.

    Reads through gvl's compiled Rust ``Svar3Store``, so it needs no Python
    ``genoray.SparseVar3``.

    Args:
        store_path: Path to the ``.svar3`` store.
        store: An open handle on that store, opened for every store contig, to
            reuse. Opened here when None.

    Returns:
        The store's sample names, ploidy, contig names (store order), and the
        number of site ids on each contig.
    """
    if store is None:
        from ..genvarloader import Svar3Store

        store = Svar3Store(str(store_path))
    contigs = list(store.store_contigs())
    return Svar3Fingerprint(
        samples=list(store.samples()),
        ploidy=int(store.ploidy()),
        contigs=contigs,
        n_sites={c: int(store.n_sites(c)) for c in contigs},
    )


def _resolve_svar3(
    gvl_path: Path,
    link: Svar3Link | None,
    override: Path | str | None,
) -> Path:
    """Resolve the .svar3 directory referenced by a GVL dataset.

    Order: override -> link.relative_path -> link.absolute_path -> sibling *.svar3.
    Raises FileNotFoundError if none resolve to a directory.
    """
    if override is not None:
        p = Path(override)
        if not p.is_dir():
            raise FileNotFoundError(
                f"svar3 override path does not exist or is not a directory: {p}"
            )
        return p

    if link is not None:
        rel = (gvl_path / link.relative_path).resolve()
        if rel.is_dir():
            return rel
        absp = Path(link.absolute_path)
        if absp.is_dir():
            return absp

    siblings = sorted(gvl_path.parent.glob("*.svar3"))
    if len(siblings) == 1:
        return siblings[0]

    expected = Path(link.absolute_path).name if link is not None else "<unknown>.svar3"
    raise FileNotFoundError(
        f"Could not locate svar3 '{expected}' for GVL dataset at {gvl_path}. "
        f"Tried: stored relative path, stored absolute path, sibling *.svar3. "
        f"Pass `svar3=` to `Dataset.open(...)` to override."
    )


def _verify_svar3_fingerprint(
    store_path: Path, link: Svar3Link | None, store: "Svar3Store | None" = None
) -> None:
    """Compare the recorded fingerprint against the resolved svar3 store.

    No-op when ``link`` is None. Raises ValueError on mismatch. ``store``, if
    given, is an open handle (on every store contig) to reuse.
    """
    if link is None:
        return

    exp = link.fingerprint
    obs = _svar3_store_fingerprint(store_path, store)
    if obs == exp:
        return

    mismatches: list[str] = []
    if obs.samples != exp.samples:
        added = len(set(obs.samples) - set(exp.samples))
        removed = len(set(exp.samples) - set(obs.samples))
        mismatches.append(
            f"samples: expected {len(exp.samples)}, observed {len(obs.samples)}"
            f" ({added} added, {removed} removed"
            + (", same names reordered" if not (added or removed) else "")
            + ")"
        )
    if obs.ploidy != exp.ploidy:
        mismatches.append(f"ploidy: expected {exp.ploidy}, observed {obs.ploidy}")
    if obs.contigs != exp.contigs:
        mismatches.append(f"contigs: expected {exp.contigs}, observed {obs.contigs}")
    for c in exp.contigs:
        if c in obs.n_sites and obs.n_sites[c] != exp.n_sites.get(c):
            mismatches.append(
                f"n_sites[{c}]: expected {exp.n_sites.get(c)}, observed {obs.n_sites[c]}"
            )
    raise ValueError(
        f"svar3 fingerprint mismatch at {store_path}: "
        + "; ".join(mismatches)
        + ". The store's content changed (e.g. samples or sites were appended) "
        "since this dataset was written, so its stored region extension no "
        "longer matches the store. Re-run `gvl.write` against the current store."
    )


def make_svar3_link(
    gvl_path: Path, store: Path, handle: "Svar3Store | None" = None
) -> Svar3Link:
    """Build a :class:`Svar3Link` recording the on-disk relationship between a gvl dataset and the ``.svar3`` store it reads from.

    Args:
        gvl_path: Path to the gvl dataset directory.
        store: Path to the ``.svar3`` store the dataset links to.
        handle: An open handle on that store (every store contig) to reuse for
            the fingerprint. Opened here when None.

    Returns:
        Svar3Link: Relative/absolute paths to the store plus its content
            fingerprint (samples, ploidy, contigs, per-contig site count), used
            to detect a moved or modified store on open.
    """
    resolved = store.resolve()
    return Svar3Link(
        relative_path=os.path.relpath(resolved, start=gvl_path).replace(os.sep, "/"),
        absolute_path=str(resolved),
        fingerprint=_svar3_store_fingerprint(resolved, handle),
    )
