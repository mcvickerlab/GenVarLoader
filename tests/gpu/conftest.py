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


@pytest.fixture(scope="session")
def phased_svar3_store(synthetic_case, tmp_path_factory) -> Path:
    """An SVAR3 store over the same variants as ``phased_svar_gvl``."""
    from genoray import SparseVar3

    out = tmp_path_factory.mktemp("gpu_svar3") / "store.svar3"
    SparseVar3.from_vcf(
        out,
        synthetic_case.vcf_path,
        reference=synthetic_case.ref_path,
        tile_size=16,
        overwrite=True,
    )
    return out


@pytest.fixture(scope="module")
def ds3(phased_svar3_store, synthetic_case, reference):
    """The SVAR3 counterpart of the ``ds`` fixtures (flat output, same regions)."""
    import genvarloader as gvl

    return gvl.Dataset.from_svar3(
        phased_svar3_store, synthetic_case.bed_path, reference=reference, max_jitter=2
    ).with_output_format("flat")
