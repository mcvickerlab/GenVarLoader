"""``import genvarloader`` must not import triton or initialize CUDA.

Runs in a fresh interpreter so other tests' imports cannot mask a regression.
"""

import subprocess
import sys

_SCRIPT = """
import sys
import genvarloader as gvl

def check(where):
    assert "genvarloader._gpu._hap_build" not in sys.modules, where
    assert "triton" not in sys.modules, f"triton imported by {where}"
    torch = sys.modules.get("torch")
    if torch is not None:
        assert not torch.cuda.is_initialized(), f"CUDA initialized by {where}"

check("import genvarloader")
# The lazy GPU exports resolve without importing triton or touching CUDA.
gvl.GpuReference, gvl.WindowPayload, gvl.build_windows
gvl.HapPayload, gvl.DeviceHaps, gvl.build_haplotypes
check("the lazy GPU exports")
# Deferred option objects are CPU-only: no torch/triton needed or imported.
gvl.HapOpt(deferred=True)
gvl.VariantsOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4, deferred=True)
gvl.VarWindowOpt(flank_length=2, token_alphabet="ACGT", unknown_token=4, deferred=True)
check("the deferred option objects")
from genvarloader import *  # noqa: F403
check("from genvarloader import *")
"""


def test_import_hygiene():
    res = subprocess.run(
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert res.returncode == 0, res.stderr
