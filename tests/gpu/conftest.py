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

import pytest

# `pytest.importorskip` at conftest scope aborts the whole session instead of
# skipping, so without the `gpu` extra (e.g. the py31x envs) this directory is
# simply not collected. CI covers it in the dev env's "triton kernels" job.
if any(importlib.util.find_spec(m) is None for m in ("torch", "triton")):
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(scope="session")
def device() -> str:
    return "cuda" if os.environ.get("GVL_TEST_CUDA") == "1" else "cpu"
