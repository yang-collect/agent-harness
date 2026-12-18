"""将 Docker OCR 服务的版面块转成文档库已有的 Markdown 和定位。"""

import http.client
import json
import math
from collections.abc import Callable
from contextlib import ExitStack
from io import BytesIO
from urllib.parse import urlencode, urlsplit, urlunsplit
from uuid import uuid4

from .parsing import (
    MarkdownBuilder,
    PdfOcrBlock,
    add_retained_table,
    parse_pdf,
)
from .types import Asset, OcrLine, Parsed, Parser, PipelineError, Snapshot

_IMAGES = frozenset({"png", "jpg", "webp", "bmp"})
_FIGURES = {"image", "picture", "figure", "chart"}
_HEADINGS = {"doc_title": "#", "title": "#", "paragraph_title": "##"}
_MAX_RESPONSE_BYTES = 32 * 1024 * 1024


def _post(url: str, body: bytes, content_type: str, timeout: float) -> dict:
    endpoint = urlsplit(url)
    if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
        raise PipelineError("invalid_config", "OCR endpoint must use HTTP or HTTPS")
    connection_class = (
        http.client.HTTPSConnection
        if endpoint.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = connection_class(endpoint.hostname, endpoint.port, timeout=timeout)
    target = urlunsplit(("", "", endpoint.path or "/", endpoint.query, ""))
    try:
        connection.request(
            "POST", target, body=body, headers={"Content-Type": content_type}
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise PipelineError(
                    "ocr_http_error",
                    f"OCR service returned HTTP {response.status}",
                    retryable=response.status in {408, 429} or response.status >= 500,
                )
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except (OSError, http.client.HTTPException) as error:
        raise PipelineError(
            "ocr_unavailable", "OCR service request failed", retryable=True
        ) from error
    finally:
        connection.close()
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise PipelineError(
            "ocr_invalid_result", "OCR service response exceeds the size limit"
        )
    try:
        result = json.loads(raw)
        if isinstance(result, dict):
            return result
    except ValueError:
        pass
    raise PipelineError("ocr_invalid_result", "OCR service returned invalid JSON")


def _region(bbox, width: float = 1, height: float = 1) -> list[float] | None:
    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or not all(
            type(value) in {float, int} and math.isfinite(value) for value in bbox
        )
        or width <= 0
        or height <= 0
    ):
        return None
    region = [
        min(1.0, max(0.0, value / size))
        for value, size in zip(bbox, (width, height, width, height), strict=True)
    ]
    x0, y0, x1, y1 = region
    return region if x0 < x1 and y0 < y1 else None


def paddleocr_image_ocr(
    url: str, *, timeout: float = 90
) -> Callable[[Asset], tuple[OcrLine, ...]]:
    """为图片任务提供逐行文本和图片内坐标。"""

    def recognize(asset: Asset) -> tuple[OcrLine, ...]:
        result = _post(url, asset.data, "application/octet-stream", timeout)
        try:
            lines = result["lines"]
            if not isinstance(lines, list):
                raise TypeError
            output = []
            for line in lines:
                text = line["text"].strip()
                box = line["region"]
                if not isinstance(box, list) or _region(box) != box:
                    raise ValueError
                confidence = line.get("confidence")
                if confidence is not None and (
                    type(confidence) not in {int, float} or not 0 <= confidence <= 1
                ):
                    raise ValueError
                if text:
                    output.append(OcrLine(text, tuple(box), confidence))
            return tuple(output)
        except (
            AttributeError,
            KeyError,
            OverflowError,
            TypeError,
            ValueError,
        ) as error:
            raise PipelineError(
                "ocr_invalid_result", "Invalid PaddleOCR text line data"
            ) from error

    return recognize


def _read_pages(snapshot: Snapshot, pages: list[dict]) -> Parsed:
    """按服务返回的阅读顺序写入版面块，遇到图片区域时再打开原件裁图。"""
    builder = MarkdownBuilder()
    assets = []
    is_pdf = snapshot.format == "pdf"
    with ExitStack() as stack:
        source = None
        for page_num, page in enumerate(pages, 1):
            if page["page"] != page_num:
                raise ValueError("OCR response pages must be consecutive")
            image = None
            for index, block in enumerate(page["blocks"], 1):
                label = block["label"].casefold()
                locator = {
                    "type": "pdf" if is_pdf else "image",
                    "page": page_num,
                    "block_type": label,
                }
                region = block["bbox"]
                if region:
                    locator["region"] = region
                content = block["content"].strip()
                if label in _FIGURES and region:
                    from PIL import Image, ImageOps

                    if source is None:
                        if is_pdf:
                            import pymupdf

                            try:
                                source = stack.enter_context(
                                    pymupdf.open(stream=snapshot.data, filetype="pdf")
                                )
                            except pymupdf.FileDataError as error:
                                raise PipelineError(
                                    "source_invalid",
                                    "PDF document could not be opened",
                                ) from error
                        else:
                            try:
                                source = stack.enter_context(
                                    Image.open(BytesIO(snapshot.data))
                                )
                            except OSError as error:
                                raise PipelineError(
                                    "source_invalid",
                                    "Image document could not be opened",
                                ) from error
                    if image is None:
                        if is_pdf:
                            original_page = source[page_num - 1]
                            rect = original_page.rect
                            scale = min(2, 2400 / max(rect.width, rect.height))
                            pixmap = original_page.get_pixmap(
                                matrix=pymupdf.Matrix(scale, scale)
                            )
                            image = Image.frombytes(
                                "RGB", (pixmap.width, pixmap.height), pixmap.samples
                            )
                        else:
                            source.seek(page_num - 1)
                            image = ImageOps.exif_transpose(source)
                    x0, y0, x1, y1 = region
                    crop = image.crop(
                        (
                            math.floor(x0 * image.width),
                            math.floor(y0 * image.height),
                            math.ceil(x1 * image.width),
                            math.ceil(y1 * image.height),
                        )
                    )
                    crop.thumbnail((1600, 1600))
                    binary = BytesIO()
                    crop.convert("RGB").save(binary, format="PNG")
                    key = f"page-{page_num}-figure-{index}"
                    assets.append(
                        Asset(key, binary.getvalue(), "image/png", location=(locator,))
                    )
                    content = f"![Figure](asset://{key})"
                if content:
                    if label in _HEADINGS and not content.startswith("#"):
                        content = f"{_HEADINGS[label]} {content}"
                    if label == "table":
                        locator["table"] = index
                        if "<tr" in content.casefold():
                            add_retained_table(
                                content,
                                builder,
                                lambda row, location=locator: {**location, "row": row},
                            )
                            builder.add("\n\n")
                            continue
                    if block.get("format") == "latex" and not content.startswith("$"):
                        content = f"$$\n{content}\n$$"
                    builder.add(content + "\n\n", locator)
    return builder.parsed(assets)


def _paddle_pages(url: str, data: bytes, fmt: str, timeout: float) -> list[dict]:
    endpoint = urlsplit(url)
    query = urlencode({"format": fmt})
    if endpoint.query:
        query = f"{endpoint.query}&{query}"
    result = _post(
        endpoint._replace(query=query).geturl(),
        data,
        "application/octet-stream",
        timeout,
    )
    return result["pages"]


def paddleocr_parser(url: str, *, timeout: float = 900) -> Parser:
    def read(snapshot: Snapshot) -> Parsed:
        try:
            pages = _paddle_pages(url, snapshot.data, snapshot.format, timeout)
            for page in pages:
                for block in page["blocks"]:
                    block["bbox"] = _region(block["bbox"])
            return _read_pages(snapshot, pages)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            raise PipelineError(
                "ocr_invalid_result", "Invalid PaddleOCR page or block data"
            ) from error

    return Parser("paddleocr", "1", _IMAGES | {"pdf", "tiff"}, read, default=False)


def paddleocr_hybrid_parser(url: str, *, timeout: float = 90) -> Parser:
    """只把 PDF 解析器选中的缺字页交给 PaddleOCR 版面服务。"""

    def recognize_page(data: bytes) -> list[PdfOcrBlock]:
        try:
            pages = _paddle_pages(url, data, "png", timeout)
            # 服务处理单张栅格图，原 PDF 页号由调用方补回。
            if len(pages) != 1 or pages[0]["page"] != 1:
                raise ValueError
            blocks = []
            for block in pages[0]["blocks"]:
                region = _region(block["bbox"])
                blocks.append(
                    PdfOcrBlock(
                        block["label"].casefold(),
                        block["content"].strip(),
                        tuple(region) if region is not None else None,
                    )
                )
            return blocks
        except (
            AttributeError,
            IndexError,
            KeyError,
            OverflowError,
            TypeError,
            ValueError,
        ) as error:
            raise PipelineError(
                "ocr_invalid_result", "Invalid PaddleOCR single-page result"
            ) from error

    def read(snapshot: Snapshot) -> Parsed:
        return parse_pdf(snapshot, recognize_page=recognize_page)

    return Parser("pdf-hybrid", "1", frozenset({"pdf"}), read, default=False)


def oxr_parser(url: str, *, api_key: str = "dummy", timeout: float = 900) -> Parser:
    def read(snapshot: Snapshot) -> Parsed:
        boundary = uuid4().hex
        delimiter = f"--{boundary}\r\n".encode()
        fields = {
            "api_key": api_key,
            "output_formats": "json",
            "element_formats": '{"table":"html"}',
        }
        parts = [
            delimiter
            + f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in fields.items()
        ]
        parts.extend(
            (
                delimiter,
                f'Content-Disposition: form-data; name="file"; filename="source.{snapshot.format}"\r\n'.encode(),
                b"Content-Type: application/octet-stream\r\n\r\n",
                snapshot.data,
                f"\r\n--{boundary}--\r\n".encode(),
            )
        )
        result = _post(
            url, b"".join(parts), f"multipart/form-data; boundary={boundary}", timeout
        )
        if result.get("code") != 0:
            raise PipelineError("ocr_failed", "OXR could not parse the document")
        try:
            pages = [
                {
                    "page": page["page_num"] + 1,
                    "blocks": [
                        {
                            "label": block["type"],
                            "content": block["content"],
                            "format": block["format"],
                            "bbox": _region(
                                block["bbox"],
                                page["page_size"]["w"],
                                page["page_size"]["h"],
                            ),
                        }
                        for block in page["blocks"]
                    ],
                }
                for page in result["data"]["result"]["outputs"]["json"]["pages"]
            ]
            return _read_pages(snapshot, pages)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            raise PipelineError(
                "ocr_invalid_result", "Invalid OXR page or block data"
            ) from error

    return Parser("oxr", "1", _IMAGES | {"pdf"}, read, default=False)
