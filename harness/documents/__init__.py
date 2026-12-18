"""版本化文档处理流水线的 Python 接口。"""

from .fetch import Download
from .pipeline import DocumentPipeline
from .types import (
    Adapters,
    Asset,
    Index,
    IndexItem,
    Observation,
    OcrLine,
    Parsed,
    Parser,
    PipelineError,
    Scope,
    Snapshot,
    Source,
    SourceBlock,
)

__all__ = [
    "Adapters",
    "Asset",
    "DocumentPipeline",
    "Download",
    "Index",
    "IndexItem",
    "Observation",
    "OcrLine",
    "Parsed",
    "Parser",
    "PipelineError",
    "Scope",
    "Snapshot",
    "Source",
    "SourceBlock",
]
