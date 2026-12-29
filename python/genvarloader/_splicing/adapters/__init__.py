from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._gvlsplice import (
        GvlSpliceSource,
        from_gvlsplice,
        write_gvlsplice_deltas,
        write_gvlsplice_predictions,
    )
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
    "GvlSpliceSource",
    "MaxEntScanPredictor",
    "OpenSpliceAIPredictor",
    "PangolinPredictor",
    "SpliceAI2Predictor",
    "Svar3SpliceSource",
    "from_gvlsplice",
    "from_spliceai2_tsv",
    "from_table",
    "from_vcf",
    "from_zarr",
    "write_gvlsplice_deltas",
    "write_gvlsplice_predictions",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "GeneRegSplicePredictor": ("._neural", "GeneRegSplicePredictor"),
    "GvlSpliceSource": ("._gvlsplice", "GvlSpliceSource"),
    "SpliceAI2Predictor": ("._neural", "SpliceAI2Predictor"),
    "OpenSpliceAIPredictor": ("._neural", "OpenSpliceAIPredictor"),
    "PangolinPredictor": ("._neural", "PangolinPredictor"),
    "MaxEntScanPredictor": ("._maxent", "MaxEntScanPredictor"),
    "from_gvlsplice": ("._gvlsplice", "from_gvlsplice"),
    "from_vcf": ("._tabular", "from_vcf"),
    "from_spliceai2_tsv": ("._tabular", "from_spliceai2_tsv"),
    "from_table": ("._tabular", "from_table"),
    "from_zarr": ("._tabular", "from_zarr"),
    "Svar3SpliceSource": ("._svar3", "Svar3SpliceSource"),
    "write_gvlsplice_deltas": ("._gvlsplice", "write_gvlsplice_deltas"),
    "write_gvlsplice_predictions": ("._gvlsplice", "write_gvlsplice_predictions"),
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
