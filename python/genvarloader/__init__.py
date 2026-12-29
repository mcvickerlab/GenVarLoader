# ruff: noqa: E402  cap_threads() must run before the first rust parallel call
import importlib.metadata
from typing import Any

from ._threads import cap_threads

cap_threads()

from seqpro.bed import read as read_bedlike
from seqpro.bed import with_len as with_length
from seqpro.rag import Ragged

from . import data_registry
from ._bigwig import BigWigs
from ._dataset._concat import concat
from ._dataset._flat_variants import DummyVariant, VarWindowOpt
from ._dataset._flat_variants import _FlatAlleles as FlatAlleles
from ._dataset._flat_variants import _FlatVariants as FlatVariants
from ._dataset._flat_variants import FlatVariantWindows, FlatWindow
from ._dataset._impl import ArrayDataset, Dataset, RaggedDataset
from ._dataset._options import HapOpt, VariantsOpt
from ._dataset._pairs import PairDataset
from ._dataset._insertion_fill import (
    Constant,
    FlankSample,
    InsertionFill,
    Interpolate,
    Repeat5p,
    Repeat5pNormalized,
)
from ._dataset._rag_variants import RaggedVariants
from ._dataset._reference import RefDataset, Reference
from ._dataset._migrate import migrate
from ._dataset._streaming import StreamingDataset
from ._dataset._svar_link import migrate_svar_link
from ._dataset._write import get_splice_bed, update, write
from ._dummy import get_dummy_dataset
from ._figwig import FigWigs
from ._flat import _Flat as FlatRagged
from ._flat import _FlatAnnotatedHaps as FlatAnnotatedHaps
from ._ragged import FlatIntervals, RaggedAnnotatedHaps, RaggedIntervals
from ._table import Table
from ._torch import StratifiedSampler, to_nested_tensor
from ._types import AnnotatedHaps, StrIdx
from ._variants._sitesonly import DatasetWithSites, SitesSchema, sites_vcf_to_table

__version__ = importlib.metadata.version("genvarloader")

# GPU symbols resolve lazily so `import genvarloader` never imports torch/triton
# (and never initializes CUDA) for them.
_LAZY_GPU = {
    "DeviceHaps",
    "GpuReference",
    "HapPayload",
    "WindowPayload",
    "build_haplotypes",
    "build_windows",
    "translate_on_device",
}

_LAZY_SPLICING = {
    "splicing",
    "SplicedIsoforms",
    "ViterbiDecoder",
    "Svar3SpliceSource",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_GPU:
        from . import _gpu

        value = getattr(_gpu, name)
        globals()[name] = value
        return value
    if name in _LAZY_SPLICING:
        from . import _splicing

        value = _splicing if name == "splicing" else getattr(_splicing, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _LAZY_GPU | _LAZY_SPLICING)


__all__ = [
    "AnnotatedHaps",
    "ArrayDataset",
    "BigWigs",
    "Constant",
    "Dataset",
    "DatasetWithSites",
    "DeviceHaps",
    "DummyVariant",
    "FigWigs",
    "FlankSample",
    "FlatAlleles",
    "FlatAnnotatedHaps",
    "FlatIntervals",
    "FlatRagged",
    "FlatVariantWindows",
    "FlatWindow",
    "FlatVariants",
    "GpuReference",
    "HapOpt",
    "HapPayload",
    "InsertionFill",
    "Interpolate",
    "PairDataset",
    "Ragged",
    "RaggedAnnotatedHaps",
    "RaggedDataset",
    "RaggedIntervals",
    "RaggedVariants",
    "RefDataset",
    "Reference",
    "Repeat5p",
    "Repeat5pNormalized",
    "SitesSchema",
    "SplicedIsoforms",
    "StratifiedSampler",
    "StreamingDataset",
    "StrIdx",
    "Svar3SpliceSource",
    "Table",
    "VarWindowOpt",
    "VariantsOpt",
    "ViterbiDecoder",
    "WindowPayload",
    "build_haplotypes",
    "build_windows",
    "concat",
    "data_registry",
    "get_dummy_dataset",
    "get_splice_bed",
    "migrate",
    "migrate_svar_link",
    "read_bedlike",
    "sites_vcf_to_table",
    "splicing",
    "to_nested_tensor",
    "translate_on_device",
    "update",
    "with_length",
    "write",
]
