from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._maxent import MaxEntScanPredictor
    from ._neural import (
        GeneRegSplicePredictor,
        OpenSpliceAIPredictor,
        PangolinPredictor,
        SpliceAI2Predictor,
    )
    from ._svar3 import Svar3SpliceSource
    from ._tabular import from_spliceai2_tsv, from_table, from_vcf, from_zarr

__all__ = [
    "GeneRegSplicePredictor",
    "MaxEntScanPredictor",
    "OpenSpliceAIPredictor",
    "PangolinPredictor",
    "SpliceAI2Predictor",
    "Svar3SpliceSource",
    "from_spliceai2_tsv",
    "from_table",
    "from_vcf",
    "from_zarr",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GeneRegSplicePredictor": ("._neural", "GeneRegSplicePredictor"),
    "SpliceAI2Predictor": ("._neural", "SpliceAI2Predictor"),
    "OpenSpliceAIPredictor": ("._neural", "OpenSpliceAIPredictor"),
    "PangolinPredictor": ("._neural", "PangolinPredictor"),
    "MaxEntScanPredictor": ("._maxent", "MaxEntScanPredictor"),
    "from_vcf": ("._tabular", "from_vcf"),
    "from_spliceai2_tsv": ("._tabular", "from_spliceai2_tsv"),
    "from_table": ("._tabular", "from_table"),
    "from_zarr": ("._tabular", "from_zarr"),
    "Svar3SpliceSource": ("._svar3", "Svar3SpliceSource"),
}


def __getattr__(name: str) -> object:
    if name in _LAZY_EXPORTS:
        import importlib

        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
