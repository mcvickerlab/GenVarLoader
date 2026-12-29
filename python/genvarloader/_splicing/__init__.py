from __future__ import annotations

from typing import TYPE_CHECKING

from ._coords import AltSpliceMap, lift_ref_to_hap
from ._decoder import ViterbiDecoder
from ._ir import (
    REQUIRED_DELTA_COLUMNS,
    VALID_EVENT_TYPES,
    JunctionEdges,
    ScoreScale,
    SiteAnchor,
    SiteSignals,
    SplicedIsoforms,
    SpliceMetadata,
    SplicePrediction,
    VariantDeltas,
    normalize_site_positions,
)
from ._materialize import predict_splicing
from ._protocols import SpliceDecoder, SplicePredictionSource, SplicePredictor

if TYPE_CHECKING:
    from .adapters import (
        GeneRegSplicePredictor,
        GvlSpliceSource,
        MaxEntScanPredictor,
        OpenSpliceAIPredictor,
        PangolinPredictor,
        SpliceAI2Predictor,
        Svar3SpliceSource,
        from_gvlsplice,
        from_spliceai2_tsv,
        from_table,
        from_vcf,
        from_zarr,
        write_gvlsplice_deltas,
        write_gvlsplice_predictions,
    )

_LAZY_ADAPTERS: frozenset[str] = frozenset(
    {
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
    }
)


def __getattr__(name: str) -> object:
    if name in _LAZY_ADAPTERS:
        from . import adapters

        value = getattr(adapters, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LAZY_ADAPTERS)


__all__ = [
    "REQUIRED_DELTA_COLUMNS",
    "VALID_EVENT_TYPES",
    "AltSpliceMap",
    "GeneRegSplicePredictor",
    "GvlSpliceSource",
    "JunctionEdges",
    "MaxEntScanPredictor",
    "OpenSpliceAIPredictor",
    "PangolinPredictor",
    "ScoreScale",
    "SiteAnchor",
    "SiteSignals",
    "SpliceAI2Predictor",
    "SpliceDecoder",
    "SpliceMetadata",
    "SplicePrediction",
    "SplicePredictionSource",
    "SplicePredictor",
    "SplicedIsoforms",
    "Svar3SpliceSource",
    "VariantDeltas",
    "ViterbiDecoder",
    "from_gvlsplice",
    "from_spliceai2_tsv",
    "from_table",
    "from_vcf",
    "from_zarr",
    "lift_ref_to_hap",
    "normalize_site_positions",
    "predict_splicing",
    "write_gvlsplice_deltas",
    "write_gvlsplice_predictions",
]
