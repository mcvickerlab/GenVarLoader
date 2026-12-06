"""Fixtures for the Triton GPU-kernel tests.

By default the kernels run under the Triton interpreter on CPU tensors
(``TRITON_INTERPRET=1``), so they get coverage on machines without a GPU. Set
``GVL_TEST_CUDA=1`` to run them on a real CUDA device instead.
"""

import os

if os.environ.get("GVL_TEST_CUDA") != "1":
    # Must happen before triton.jit decorates any kernel.
    os.environ.setdefault("TRITON_INTERPRET", "1")

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from genvarloader._dataset._reference import Reference

# `pytest.importorskip` at conftest scope aborts the whole session instead of
# skipping, so without the `gpu` extra (e.g. the py31x envs) this directory is
# simply not collected. CI covers it in the dev env's "triton kernels" job.
if any(importlib.util.find_spec(m) is None for m in ("torch", "triton")):
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(scope="session")
def device() -> str:
    return "cuda" if os.environ.get("GVL_TEST_CUDA") == "1" else "cpu"


@pytest.fixture
def fasta(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    c2 = bytearray(rng.choice(np.frombuffer(b"ACGT", np.uint8), 1000).tobytes())
    c2[400:407] = b"NNNNNNN"  # run in the middle of an ACGT contig
    seqs = {
        "c0": b"N",  # length-1 contig, a run touching the next contig's start run
        "c1": b"NNACGRYKMTANN",  # runs at start/end + IUPAC bytes in the middle
        "c2": bytes(c2),
    }
    assert [len(s) for s in seqs.values()] == [1, 13, 1000]
    fa = tmp_path / "ref.fa"
    with open(fa, "wb") as f:
        for name, s in seqs.items():
            f.write(b">" + name.encode() + b"\n")
            for i in range(0, len(s), 60):
                f.write(s[i : i + 60] + b"\n")
    return fa


@pytest.fixture
def ref(fasta: Path) -> Reference:
    return Reference.from_path(fasta)
