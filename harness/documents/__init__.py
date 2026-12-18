"""版本化文档处理流水线的 Python 接口。"""

from .adapters import chat_adapters, tesseract_ocr
from .fetch import Download
from .ocr import (
    oxr_parser,
    paddleocr_hybrid_parser,
    paddleocr_image_ocr,
    paddleocr_parser,
)
from .parsing import canonical_format, parse_pdf
from .pipeline import DocumentPipeline
from .types import (
    Adapters,
    Asset,
    AttachmentText,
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
    "AttachmentText",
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
    "canonical_format",
    "chat_adapters",
    "oxr_parser",
    "paddleocr_hybrid_parser",
    "paddleocr_image_ocr",
    "paddleocr_parser",
    "parse_pdf",
    "tesseract_ocr",
]
