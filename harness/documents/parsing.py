"""原件解析、Markdown 规范化以及来源坐标映射。"""

import base64
import binascii
import csv
import io
import json
import math
import mimetypes
import re
import zipfile
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from html.parser import HTMLParser
from itertools import accumulate
from pathlib import PurePosixPath
from threading import Lock
from urllib.parse import unquote, urljoin, urlsplit

from .chunking import code_spans
from .fetch import Download
from .markdown_links import ImageReference, image_references
from .text import normalize_document_text
from .types import Asset, Parsed, Parser, PipelineError, Snapshot, SourceBlock

_FORMAT_ALIASES = {
    "text": "txt",
    "markdown": "md",
    "htm": "html",
    "jpeg": "jpg",
    "tif": "tiff",
    "wave": "wav",
    "x-markdown": "md",
}
_IMAGES = frozenset({"png", "jpg", "gif", "webp", "bmp", "tiff", "avif"})
_OFFICE = frozenset({"docx", "xlsx", "pptx"})
_MIMES = {
    "text/plain": "txt",
    "text/markdown": "md",
    "text/csv": "csv",
    "text/html": "html",
    "application/xhtml+xml": "html",
    "application/pdf": "pdf",
    "application/json": "json",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
}
_TABLE = re.compile(r"<table\b[^>]*>[\s\S]*?</table\s*>", re.IGNORECASE)
_ROW = re.compile(r"<tr\b[^>]*>[\s\S]*?</tr\s*>", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(
    r"^\s*(?:图\s*\d+|(?:Figure|Fig\.)\s+\d+)(?!\d)", re.IGNORECASE
)
_PDF_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_PDF_WRAPPED_WORD = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\n([A-Za-z0-9_]+)")
_PDF_WRAPPED_YEARS = re.compile(r"(\b[12]\d{3}[–—-][12]\d{2})\n(\d)\b")
_PDF_TABLE_LOCK = Lock()


def canonical_format(value: str) -> str:
    name = value.strip().lower().lstrip(".")
    return _MIMES.get(name) or _FORMAT_ALIASES.get(
        name.rsplit("/", 1)[-1], name.rsplit("/", 1)[-1]
    )


def detect_format(download: Download, url: str) -> str:
    for signature, fmt in (
        (b"%PDF-", "pdf"),
        (b"\x89PNG\r\n\x1a\n", "png"),
        (b"\xff\xd8\xff", "jpg"),
        (b"GIF87a", "gif"),
        (b"GIF89a", "gif"),
        (b"ID3", "mp3"),
        (b"fLaC", "flac"),
    ):
        if download.data.startswith(signature):
            return fmt
    if download.data.startswith(b"RIFF"):
        if download.data[8:12] == b"WEBP":
            return "webp"
        if download.data[8:12] == b"WAVE":
            return "wav"
    if (
        download.media_type.startswith(("image/", "audio/"))
        or download.media_type in _MIMES
        and download.media_type != "text/plain"
    ):
        return canonical_format(download.media_type)
    path = download.filename or unquote(urlsplit(url).path)
    suffix = PurePosixPath(path).suffix
    if suffix:
        return canonical_format(suffix)
    return canonical_format(download.media_type)


_CJK_IDEOGRAPH = re.compile(r"[\u3400-\u9fff]")


def decode(data: bytes, *, html: bool = False) -> str:
    if data.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return data.decode("utf-32")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        if html:
            charset = re.search(
                rb"charset\s*=\s*[\"']?([\w-]+)", data[:4096], re.IGNORECASE
            )
            if charset:
                try:
                    return data.decode(charset[1].decode("ascii"))
                except (UnicodeError, LookupError):
                    pass
        # 中文 GBK/GB18030 字节在 cp1252 下只会被静默替换成乱码入库;
        # 先按 gb18030 严格解码,且要求结果确有汉字,再把 cp1252 兜底。
        try:
            text = data.decode("gb18030")
        except UnicodeDecodeError:
            text = None
        if text is not None and _CJK_IDEOGRAPH.search(text):
            return text
        return data.decode("cp1252", errors="replace")


class MarkdownBuilder:
    """追加 Markdown 片段，同时为带定位的片段记录输出区间。"""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.blocks: list[SourceBlock] = []
        self.offset = 0

    def add(self, text: str, locator: dict | None = None) -> None:
        end = self.offset + len(text)
        if text and locator:
            self.blocks.append(SourceBlock((self.offset, end), locator))
        self.parts.append(text)
        self.offset = end

    def parsed(self, assets: Iterable[Asset] = ()) -> Parsed:
        return Parsed("".join(self.parts), tuple(assets), tuple(self.blocks))


def _line_text(markdown: str, kind: str) -> Parsed:
    builder = MarkdownBuilder()
    for line_number, match in enumerate(
        re.finditer(r"[^\r\n]*(?:\r\n|\r|\n|$)", markdown), 1
    ):
        builder.add(match[0], {"type": kind, "line": line_number})
    return builder.parsed()


def _cell(value: object) -> str:
    return (
        str(value if value is not None else "")
        .replace("|", r"\|")
        .replace("\n", "<br>")
        .replace("\r", "")
    )


def _table_rows(
    rows: list[list],
    builder: MarkdownBuilder,
    locator: Callable[[int], dict],
    *,
    header: bool = True,
) -> None:
    width = max(map(len, rows), default=0)
    if not width:
        return
    if not header:
        builder.add("| " + " | ".join([""] * width) + " |\n")
        builder.add("| " + " | ".join(["---"] * width) + " |\n")
    for i, row in enumerate(rows, 1):
        cells = [_cell(value) for value in row] + [""] * (width - len(row))
        builder.add("| " + " | ".join(cells) + " |\n", locator(i))
        if header and i == 1:
            builder.add("| " + " | ".join(["---"] * width) + " |\n")


def _read_text(snapshot: Snapshot) -> Parsed:
    text = decode(snapshot.data)
    if snapshot.format == "csv":
        builder = MarkdownBuilder()
        # 字段长度上限按原件大小放宽，避免长字段被默认 128KB 限制误判为损坏。
        csv.field_size_limit(max(csv.field_size_limit(), len(snapshot.data)))
        try:
            rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
        except csv.Error as error:
            raise PipelineError(
                "source_invalid", f"CSV document could not be parsed: {error}"
            ) from error
        _table_rows(rows, builder, lambda row: {"type": "csv", "row": row})
        return builder.parsed()
    if snapshot.format == "json":
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError as error:
            raise PipelineError(
                "source_invalid", f"JSON document could not be parsed: {error}"
            ) from error
        return Parsed(
            text, source_blocks=(SourceBlock((0, len(text)), {"type": "json"}),)
        )
    return _line_text(text, snapshot.format)


@dataclass
class _Element:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list["_Element | str"] = field(default_factory=list)

    def descendants(self, tag: str) -> Iterable["_Element"]:
        for node in self.children:
            if isinstance(node, _Element):
                if node.tag == tag:
                    yield node
                yield from node.descendants(tag)


class _HTML(HTMLParser):
    _VOID = frozenset(
        {
            "area",
            "base",
            "br",
            "col",
            "embed",
            "hr",
            "img",
            "input",
            "link",
            "meta",
            "param",
            "source",
            "track",
            "wbr",
        }
    )

    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Element("")
        self.stack = [self.root]
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag in {"td", "th", "tr", "li", "p"}:
            stop = {
                "td": {"td", "th"},
                "th": {"td", "th"},
                "tr": {"tr"},
                "li": {"li"},
                "p": {"p"},
            }[tag]
            for node in reversed(self.stack[1:]):
                if node.tag in stop:
                    self.handle_endtag(node.tag)
                    break
                if node.tag in {"table", "tr", "ul", "ol"}:
                    break
        node = _Element(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in self._VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def _inline(node: _Element | str) -> str:
    if isinstance(node, str):
        return re.sub(r"\s+", " ", node)
    if node.tag in {
        "head",
        "script",
        "style",
        "noscript",
        "template",
        "nav",
        "footer",
        "aside",
        "svg",
    }:
        return ""
    if node.tag == "img":
        return (
            f"![{node.attrs.get('alt') or ''}](<{node.attrs['src']}>)"
            if node.attrs.get("src")
            else ""
        )
    if node.tag == "br":
        return "\n"
    content = "".join(map(_inline, node.children))
    if node.tag == "a" and node.attrs.get("href") and content.strip():
        return f"[{content}](<{node.attrs['href']}>)"
    if node.tag in {"code", "strong", "b", "em", "i"} and content.strip():
        delimiter = {"code": "`", "strong": "**", "b": "**", "em": "*", "i": "*"}[
            node.tag
        ]
        return delimiter + content + delimiter
    return content


def _rows(table: _Element) -> tuple[list[list[str]], bool, bool]:
    rows, merged, header = [], False, False
    for row in table.descendants("tr"):
        cells = [
            cell
            for cell in row.children
            if isinstance(cell, _Element) and cell.tag in {"td", "th"}
        ]
        if not rows:
            header = any(cell.tag == "th" for cell in cells)
        merged |= any(
            any(
                cell.attrs.get(attr) not in {None, "", "1"}
                for attr in ("colspan", "rowspan")
            )
            for cell in cells
        )
        rows.append([_inline(cell).strip() for cell in cells])
    return rows, merged, header


def _retained_table(raw: str) -> str:
    raw = re.sub(r"\s*(<tr\b)", r"\n\1", raw.strip(), flags=re.IGNORECASE)
    return re.sub(r"(</tr\s*>)\s*", r"\1\n", raw, flags=re.IGNORECASE)


def _serialize(node: _Element | str) -> str:
    from html import escape

    if isinstance(node, str):
        return escape(node)
    attrs = "".join(
        f' {key}="{escape(value, quote=True)}"'
        for key, value in node.attrs.items()
        if value is not None
    )
    opening = f"<{node.tag}{attrs}>"
    if node.tag in _HTML._VOID:
        return opening
    return opening + "".join(map(_serialize, node.children)) + f"</{node.tag}>"


def add_retained_table(
    raw: str, builder: MarkdownBuilder, locator: Callable[[int], dict]
) -> None:
    start = 0
    for i, match in enumerate(_ROW.finditer(raw), 1):
        builder.add(raw[start : match.start()])
        builder.add(match[0], locator(i))
        start = match.end()
    builder.add(raw[start:])


def _html(snapshot: Snapshot) -> Parsed:
    root = _HTML(decode(snapshot.data, html=True)).root
    if snapshot.kind == "web_url":
        root = (
            next(root.descendants("main"), None)
            or next(root.descendants("article"), None)
            or root
        )
    root = next(root.descendants("body"), root)
    builder = MarkdownBuilder()
    paragraph = table_number = 0
    ignored = {
        "head",
        "script",
        "style",
        "noscript",
        "template",
        "nav",
        "footer",
        "aside",
        "svg",
    }
    containers = {
        "",
        "html",
        "body",
        "main",
        "article",
        "section",
        "div",
        "ul",
        "ol",
        "dl",
    }

    def add(content: str, prefix: str = "") -> None:
        nonlocal paragraph
        if content.strip():
            paragraph += 1
            builder.add(
                prefix + content.strip() + "\n\n",
                {"type": "html", "paragraph": paragraph},
            )

    def walk(node: _Element) -> None:
        nonlocal table_number
        if node.tag in ignored:
            return
        if node.tag == "table":
            rows, merged, header = _rows(node)
            table_number += 1

            def locator(row: int) -> dict:
                return {"type": "html", "table": table_number, "row": row}

            if merged:
                add_retained_table(_retained_table(_serialize(node)), builder, locator)
            else:
                _table_rows(rows, builder, locator, header=header)
            builder.add("\n\n")
        elif re.fullmatch(r"h[1-6]", node.tag):
            add(_inline(node), "#" * int(node.tag[1]) + " ")
        elif node.tag == "li":
            add(_inline(node), "- ")
        elif node.tag == "pre":
            add(
                "".join(
                    part if isinstance(part, str) else _inline(part)
                    for part in node.children
                ),
                "```\n",
            )
            builder.add("```\n\n")
        elif node.tag in containers or any(
            isinstance(child, _Element) and child.tag == "table"
            for child in node.children
        ):
            buffer = []
            for child in node.children:
                if isinstance(child, _Element) and child.tag in containers | {
                    "table",
                    "p",
                    "li",
                    "pre",
                    "blockquote",
                    "h1",
                    "h2",
                    "h3",
                    "h4",
                    "h5",
                    "h6",
                }:
                    add("".join(buffer))
                    buffer.clear()
                    walk(child)
                else:
                    buffer.append(_inline(child))
            add("".join(buffer))
        else:
            add(_inline(node))

    walk(root)
    return builder.parsed()


def _image(snapshot: Snapshot) -> Parsed:
    key = "image-1"
    media = (
        mimetypes.guess_type(f"file.{snapshot.format}")[0] or "application/octet-stream"
    )
    locator = {"type": "image", "asset": key}
    return Parsed(
        f"![Image](asset://{key})",
        (Asset(key, snapshot.data, media, location=(locator,)),),
    )


def pdf_page_kind(area_ratio: float, text_length: int) -> str:
    return (
        "scanned_page"
        if area_ratio >= 0.50 or text_length < 10 and area_ratio >= 0.10
        else "text"
    )


def _pdf_needs_ocr(text: str, largest_image_ratio: float) -> bool:
    if not text:
        return largest_image_ratio >= 0.10
    return text.count("\ufffd") * 2 >= len(text)


@dataclass
class _PdfTable:
    bounds: tuple[float, float, float, float]
    rows: list[list[str]]
    row_bounds: list[tuple[float, float, float, float]]
    from_ocr: bool = False
    html: str | None = None
    has_region: bool = True


@dataclass(frozen=True)
class PdfOcrBlock:
    label: str
    content: str
    region: tuple[float, float, float, float] | None


@dataclass
class _PdfTablePosition:
    page: int
    header: tuple[str, ...]
    left: float
    right: float
    bottom: float

    def precedes(self, current: "_PdfTablePosition", top: float) -> bool:
        # 分页时浏览器会重印表头，用连续页、表头和列域共同判定续表。
        return (
            self.page + 1 == current.page
            and self.header == current.header
            and self.bottom >= 0.85
            and top <= 0.15
            and abs(self.left - current.left) <= 3
            and abs(self.right - current.right) <= 3
        )


def _pdf_tables(page) -> list[_PdfTable]:
    tables = []
    # PyMuPDF 的表格识别会使用库级状态。
    with _PDF_TABLE_LOCK:
        for table in page.find_tables(strategy="lines_strict").tables:
            # 明确的边框可避免把代码背景和插图线条当成单元格。
            if table.row_count < 2 or table.col_count < 2:
                continue
            rows = table.extract()
            if any(cell is None for row in rows for cell in row):
                continue
            if not all(cell.strip() for cell in rows[0]):
                continue
            tables.append(_PdfTable(table.bbox, rows, [row.bbox for row in table.rows]))
    return tables


def _pdf_region(page, bounds) -> list[float]:
    # 文本和表格坐标以未旋转页为准，阅读器定位使用显示坐标。
    rect = page.rect
    region = type(rect)(bounds) * page.rotation_matrix & rect
    if region.is_empty:
        return []
    return [
        (region.x0 - rect.x0) / rect.width,
        (region.y0 - rect.y0) / rect.height,
        (region.x1 - rect.x0) / rect.width,
        (region.y1 - rect.y0) / rect.height,
    ]


def _pdf_table_cell(text: str, words: Counter[str]) -> str:
    # 从同一 PDF 的文字层找得到完整词时，恢复被单元格折断的单词。
    def join_word(match: re.Match) -> str:
        left, right = match.groups()
        candidate = left + right
        if words[candidate] > max(words[left], words[right]):
            return candidate
        return match[0]

    text = _PDF_WRAPPED_WORD.sub(join_word, text)
    # 中文和跨行的年份区间无需补空格。
    text = re.sub(r"(?<=[\u3400-\u9fff])\n(?=[\u3400-\u9fff])", "", text)
    return _cell(_PDF_WRAPPED_YEARS.sub(r"\1\2", text))


def _write_pdf_table(
    builder: MarkdownBuilder,
    page,
    table: _PdfTable,
    table_number: int,
    previous_row: int,
    words: Counter[str],
) -> int:
    locator = {"type": "pdf", "page": page.number + 1, "table": table_number}
    if table.from_ocr and table.has_region:
        locator["region_kind"] = "table"
    if table.html is not None:
        if table.has_region:
            locator["region"] = _pdf_region(page, table.bounds)
        add_retained_table(
            _retained_table(table.html),
            builder,
            lambda row: {**locator, "row": row},
        )
        builder.add("\n")
        return len(table.rows)
    start = 1 if previous_row else 0
    for offset in range(start, len(table.rows)):
        row_number = previous_row + offset - start + 1
        row = table.rows[offset]
        row_locator = {**locator, "row": row_number}
        if table.has_region:
            row_locator["region"] = _pdf_region(page, table.row_bounds[offset])
        cells = [
            _cell(cell) if table.from_ocr else _pdf_table_cell(cell, words)
            for cell in row
        ]
        builder.add("| " + " | ".join(cells) + " |\n", row_locator)
        if row_number == 1:
            builder.add("| " + " | ".join(["---"] * len(row)) + " |\n")
    return previous_row + len(table.rows) - start


def _pdf_scan_image(page, *, scale_limit: float = 2):
    longest_edge = max(page.rect.width, page.rect.height)
    scale = min(scale_limit, 2400 / longest_edge)
    return page.get_pixmap(matrix=type(page.rotation_matrix)(scale, scale))


def _pdf_asset_transform(page, image) -> list[float] | None:
    """构造从图片归一化坐标到 PDF 显示页归一化坐标的仿射变换。"""
    matrix = type(page.rotation_matrix)(*image["transform"]) * page.rotation_matrix
    rect = page.rect
    a, b, c, d, e, f = matrix
    transform = [
        a / rect.width,
        b / rect.height,
        c / rect.width,
        d / rect.height,
        (e - rect.x0) / rect.width,
        (f - rect.y0) / rect.height,
    ]
    a, b, c, d, e, f = transform
    if all(
        -1e-6 <= coordinate <= 1 + 1e-6
        for x in (0, 1)
        for y in (0, 1)
        for coordinate in (a * x + c * y + e, b * x + d * y + f)
    ):
        return transform
    return None


def _pdf_native_entries(page, locator, blocks, tables, *, include_figures, layout):
    rect_type = type(page.rect)
    table_rects = [rect_type(table.bounds) for table in tables]
    entries = [(table.bounds[1], table.bounds[0], table, locator) for table in tables]
    assets = []
    for x0, y0, x1, y1, text, *_ in blocks:
        bounds = rect_type(x0, y0, x1, y1)
        area = bounds.get_area()
        if area and any(
            (bounds & table).get_area() >= area * 0.75 for table in table_rects
        ):
            continue
        location = dict(locator)
        if region := _pdf_region(page, bounds):
            location["region"] = region
        entries.append((y0, x0, text, location))
    if not include_figures:
        return entries, assets
    for image in page.get_image_info(xrefs=True):
        if not image["xref"]:
            continue
        region = _pdf_region(page, image["bbox"])
        if layout and not region:
            continue
        extracted = page.parent.extract_image(image["xref"])
        if not extracted:
            continue
        key = f"figure-{sha256(extracted['image']).hexdigest()}"
        location = dict(locator)
        if region:
            location["region"] = region
        if layout:
            location["asset"] = key
            if transform := _pdf_asset_transform(page, image):
                location["asset_transform"] = transform
        assets.append(
            Asset(
                key,
                extracted["image"],
                f"image/{extracted['ext']}",
                location=(location,),
            )
        )
        x0, y0, *_ = image["bbox"]
        entries.append((y0, x0, f"![Figure](asset://{key})\n", location))
    return entries, assets


def _pdf_ocr_entries(page, blocks: list[PdfOcrBlock], raster, locator: dict):
    entries, assets, warnings = [], [], []
    rect = page.rect
    for index, block in enumerate(blocks, 1):
        content = block.content
        region = block.region
        location = {**locator, "ocr": True}
        bounds = None
        if region:
            bounds = type(rect)(
                *[
                    v * size
                    for v, size in zip(
                        region, (rect.width, rect.height) * 2, strict=True
                    )
                ]
            )
            location["region"] = list(region)
        if block.label in {"image", "picture", "figure", "chart"} and bounds:
            # 裁图和定位都以实际渲染后的像素边界为准。
            x0 = int(region[0] * raster.width)
            y0 = int(region[1] * raster.height)
            x1 = min(raster.width, math.ceil(region[2] * raster.width))
            y1 = min(raster.height, math.ceil(region[3] * raster.height))
            pixmap = type(raster)(raster.colorspace, (x0, y0, x1, y1), False)
            pixmap.copy(raster, pixmap.irect)
            key = f"page-{page.number + 1}-ocr-figure-{index}"
            extent = [
                x0 / raster.width,
                y0 / raster.height,
                x1 / raster.width,
                y1 / raster.height,
            ]
            left, top, right, bottom = extent
            location = {
                **location,
                "asset": key,
                "region": extent,
                "asset_transform": [right - left, 0, 0, bottom - top, left, top],
            }
            assets.append(
                Asset(key, pixmap.tobytes("png"), "image/png", location=(location,))
            )
            content = f"![Figure](asset://{key})\n"
        elif block.label == "table":
            table = next(_HTML(content).root.descendants("table"), None)
            rows, merged, _ = _rows(table) if table else ([], False, False)
            if not any(cell.strip() for row in rows for cell in row):
                warnings.append(
                    f"PDF page {page.number + 1}: OCR returned an empty table"
                )
                continue
            regular = (
                len(rows) > 1
                and len(rows[0]) > 1
                and all(cell.strip() for cell in rows[0])
                and all(len(row) == len(rows[0]) for row in rows)
                and not merged
            )
            if not regular:
                warnings.append(
                    f"PDF page {page.number + 1}: OCR table grid needs review"
                )
            table_box = (bounds or rect) * page.derotation_matrix
            if bounds is None:
                warnings.append(f"PDF page {page.number + 1}: OCR table has no region")
            content = _PdfTable(
                tuple(table_box),
                rows,
                [tuple(table_box)] * len(rows),
                from_ocr=True,
                html=content if not regular else None,
                has_region=bounds is not None,
            )
        elif content:
            prefix = {"doc_title": "# ", "title": "# ", "paragraph_title": "## "}.get(
                block.label, ""
            )
            content = (prefix if not content.startswith("#") else "") + content + "\n\n"
        if content:
            entries.append((0, 0, content, location))
    return entries, assets, warnings


def parse_pdf(
    snapshot: Snapshot,
    *,
    layout: bool = True,
    recognize_page: Callable[[bytes], list[PdfOcrBlock]] | None = None,
) -> Parsed:
    """按页组装 PDF 正文、表格与图片，可对缺少可用文字的页调用 OCR。"""
    try:
        import pymupdf
    except ImportError as error:
        raise PipelineError(
            "adapter_unavailable", "Install the documents extra to parse PDF"
        ) from error
    builder = MarkdownBuilder()
    assets = []
    warnings = []
    table_number = table_row = 0
    previous_table = None
    words: Counter[str] = Counter()
    counted_words = False
    try:
        document = pymupdf.open(stream=snapshot.data, filetype="pdf")
    except pymupdf.FileDataError as error:
        raise PipelineError(
            "source_invalid", "PDF document could not be opened"
        ) from error
    with document:
        for i, page in enumerate(document, 1):
            if i > 1 and previous_table is None:
                builder.add("\n\n")
            locator = {"type": "pdf", "page": i}
            rect = page.rect
            rotation = page.rotation_matrix
            images = page.get_image_info()
            areas = [
                (pymupdf.Rect(image["bbox"]) * rotation & rect).get_area()
                for image in images
            ]
            ratio = sum(areas) / rect.get_area() if rect.get_area() else 0
            blocks = [
                block for block in page.get_text("blocks", sort=True) if block[6] == 0
            ]
            text_length = sum(len(block[4].strip()) for block in blocks)
            fallback = False
            raster = None
            if recognize_page is not None:
                # 混合模式同时考虑文字质量和最大单张图片的覆盖率。
                text = "".join("".join(block[4].split()) for block in blocks)
                largest_image_ratio = (
                    max(areas, default=0) / rect.get_area() if rect.get_area() else 0
                )
                fallback = _pdf_needs_ocr(text, largest_image_ratio)
                scanned = fallback
            else:
                scanned = pdf_page_kind(ratio, text_length) == "scanned_page" and (
                    not layout or text_length < 10
                )
            if fallback:
                raster = _pdf_scan_image(page)
                recognized = recognize_page(raster.tobytes("png"))
                entries, crops, page_warnings = _pdf_ocr_entries(
                    page, recognized, raster, locator
                )
                assets.extend(crops)
                warnings.extend(page_warnings)
                scanned = not any(
                    isinstance(entry[2], _PdfTable) or "asset" not in entry[3]
                    for entry in entries
                )
                if scanned:
                    warnings.append(f"PDF page {i}: layout OCR returned no text")
            else:
                tables = _pdf_tables(page) if layout and not scanned else []
                if tables and not counted_words:
                    words.update(
                        word
                        for source_page in document
                        for word in _PDF_WORD.findall(source_page.get_text())
                    )
                    counted_words = True
                entries, figures = _pdf_native_entries(
                    page,
                    locator,
                    blocks,
                    tables,
                    include_figures=not scanned,
                    layout=layout,
                )
                assets.extend(figures)
            figure = None
            for _, _, content, location in sorted(entries, key=lambda entry: entry[:2]):
                if isinstance(content, _PdfTable):
                    header = tuple("".join(cell.split()) for cell in content.rows[0])
                    bounds = pymupdf.Rect(content.bounds) * rotation & rect
                    position = _PdfTablePosition(
                        i, header, bounds.x0, bounds.x1, bounds.y1 / rect.height
                    )
                    continuation = (
                        content.html is None
                        and content.has_region
                        and previous_table is not None
                        and previous_table.precedes(position, bounds.y0 / rect.height)
                    )
                    if not continuation:
                        if (
                            content.from_ocr
                            and content.has_region
                            and previous_table
                            and previous_table.page == i - 1
                            and bounds.y0 <= rect.height * 0.15
                        ):
                            warnings.append(
                                f"PDF page {i}: OCR table continuation needs review"
                            )
                        table_number += 1
                        table_row = 0
                        builder.add("\n\n")
                    table_row = _write_pdf_table(
                        builder, page, content, table_number, table_row, words
                    )
                    previous_table = (
                        position
                        if content.html is None and content.has_region
                        else None
                    )
                    figure = None
                    continue
                if previous_table is not None:
                    builder.add("\n")
                    previous_table = None
                if "asset" in location:
                    builder.add("\n")
                    figure = location
                elif figure is not None:
                    if (
                        _FIGURE_CAPTION.match(content)
                        and "region" in location
                        and "region" in figure
                    ):
                        left, top, right, _ = location["region"]
                        fig_left, _, fig_right, fig_bottom = figure["region"]
                        if (
                            -0.02 <= top - fig_bottom <= 0.04
                            and left < fig_right
                            and right > fig_left
                        ):
                            location["asset"] = figure["asset"]
                    figure = None
                builder.add(content, location)
                if content.startswith("![Figure]") and layout:
                    builder.add("\n")
            if scanned:
                if previous_table is not None:
                    builder.add("\n\n")
                previous_table = None
                key = f"page-{i}"
                image = (raster or _pdf_scan_image(page)).tobytes("png")
                if layout:
                    locator = {
                        **locator,
                        "region": [0, 0, 1, 1],
                        "asset_transform": [1, 0, 0, 1, 0, 0],
                    }
                assets.append(
                    Asset(key, image, "image/png", "scanned_page", (locator,))
                )
                builder.add(f"![Page {i}](asset://{key})", locator)
    return replace(builder.parsed(assets), warnings=tuple(warnings))


_DOCX_HEADING_NAME = re.compile(r"(?:heading|标题)\s*([1-6])", re.IGNORECASE)
_DOCX_HEADING_ID = re.compile(r"(?:heading)?\s*([1-6])", re.IGNORECASE)


def _docx_heading_level(style) -> int:
    """从样式名或样式 ID 识别标题层级,兼容英文与中文(含 WPS)模板命名。

    中文 Word 会以本地化样式名("标题 1")保存,部分模板小写 "heading 1";
    WPS 生成的内置标题样式 ID 为纯数字,由 builtin 标记排除同名自定义样式。
    """
    if style is None:
        return 0
    if match := _DOCX_HEADING_NAME.fullmatch(style.name or ""):
        return int(match[1])
    style_id = style.style_id or ""
    if match := _DOCX_HEADING_NAME.fullmatch(style_id):
        return int(match[1])
    if style.builtin and (match := _DOCX_HEADING_ID.fullmatch(style_id)):
        return int(match[1])
    return 0


def _office(snapshot: Snapshot) -> Parsed:
    try:
        with zipfile.ZipFile(io.BytesIO(snapshot.data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > 128 * 1024 * 1024:
                raise PipelineError(
                    "source_too_large", "Expanded Office document exceeds 128 MiB"
                )
    except zipfile.BadZipFile as error:
        raise PipelineError(
            "source_invalid", "Office document is not a valid archive"
        ) from error
    builder = MarkdownBuilder()
    stream = io.BytesIO(snapshot.data)
    try:
        if snapshot.format == "docx":
            from docx import Document
            from docx.table import Table

            document = Document(stream)
            assets = []
            for i, element in enumerate(document.iter_inner_content(), 1):
                if isinstance(element, Table):
                    _table_rows(
                        [[cell.text for cell in row.cells] for row in element.rows],
                        builder,
                        lambda row, table=i: {
                            "type": "docx",
                            "table": table,
                            "row": row,
                        },
                    )
                    builder.add("\n")
                else:
                    level = _docx_heading_level(element.style)
                    prefix = f"{'#' * level} " if level else ""
                    locator = {"type": "docx", "paragraph": i}
                    builder.add(prefix + element.text + "\n\n", locator)
                    for blip in element._element.xpath(".//a:blip"):
                        relation = blip.get(
                            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
                        )
                        if relation and relation in document.part.related_parts:
                            image = document.part.related_parts[relation]
                            key = f"figure-{sha256(image.blob).hexdigest()}"
                            assets.append(
                                Asset(
                                    key,
                                    image.blob,
                                    image.content_type,
                                    location=(locator,),
                                )
                            )
                            builder.add(f"![Figure](asset://{key})\n", locator)
            return builder.parsed(assets)
        if snapshot.format == "xlsx":
            from openpyxl import load_workbook

            book = load_workbook(stream, read_only=True, data_only=True)
            try:
                for sheet in book.worksheets:
                    builder.add(f"## {sheet.title}\n\n")
                    rows = []
                    for row in sheet.values:
                        if (
                            len(row) > 16384
                            or (len(rows) + 1) * max(len(row), 1) > 2_000_000
                        ):
                            raise PipelineError(
                                "source_too_large", "Worksheet exceeds the cell limit"
                            )
                        rows.append(list(row))
                    _table_rows(
                        rows,
                        builder,
                        lambda row, sheet_name=sheet.title: {
                            "type": "xlsx",
                            "sheet": sheet_name,
                            "row": row,
                        },
                    )
                    builder.add("\n")
            finally:
                book.close()
        else:
            from pptx import Presentation
            from pptx.enum.shapes import MSO_SHAPE_TYPE

            assets = []
            for i, slide in enumerate(Presentation(stream).slides, 1):
                title = slide.shapes.title
                for j, shape in enumerate(slide.shapes, 1):
                    locator = {"type": "pptx", "page": i, "shape": j}
                    if shape.has_table:
                        _table_rows(
                            [
                                [cell.text for cell in row.cells]
                                for row in shape.table.rows
                            ],
                            builder,
                            lambda row, location=locator: {**location, "row": row},
                        )
                    elif shape.has_text_frame:
                        prefix = (
                            "## "
                            if title is not None and shape.shape_id == title.shape_id
                            else ""
                        )
                        builder.add(prefix + shape.text + "\n\n", locator)
                    elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                        image = shape.image
                        key = f"figure-{sha256(image.blob).hexdigest()}"
                        assets.append(
                            Asset(
                                key, image.blob, image.content_type, location=(locator,)
                            )
                        )
                        builder.add(f"![Figure](asset://{key})\n\n", locator)
            return builder.parsed(assets)
    except ImportError as error:
        raise PipelineError(
            "adapter_unavailable",
            "Install the documents extra to parse Office documents",
        ) from error
    except (ValueError, KeyError) as error:
        # 归档有效但结构损坏（docx/xlsx/pptx 加载失败）归为来源数据问题。
        raise PipelineError(
            "source_invalid",
            f"Office document could not be parsed ({type(error).__name__}: {error})",
        ) from error
    return builder.parsed()


def builtin_parsers() -> tuple[Parser, ...]:
    return (
        Parser("text", "1", frozenset({"txt", "md", "csv", "json"}), _read_text),
        Parser("html", "1", frozenset({"html"}), _html),
        Parser("image", "1", _IMAGES, _image),
        Parser("pdf", "2", frozenset({"pdf"}), parse_pdf),
        Parser(
            "pdf",
            "1",
            frozenset({"pdf"}),
            partial(parse_pdf, layout=False),
            default=False,
        ),
        Parser("office", "1", _OFFICE, _office),
    )


@dataclass(frozen=True)
class Edit:
    """描述一次 Markdown 替换及来源定位的迁移规则。

    mappings 每项为输入的绝对起止下标与替换文本内的相对起止下标。
    transfer 为真时，覆盖完整旧区间的定位可映射到整段替换文本。
    """

    start: int
    end: int
    replacement: str
    transfer: bool = False
    mappings: tuple[tuple[int, int, int, int], ...] = ()


def _coalesce(blocks: Iterable[SourceBlock]) -> tuple[SourceBlock, ...]:
    by_locator: dict[str, list[SourceBlock]] = {}
    for block in blocks:
        by_locator.setdefault(json.dumps(block.locator, sort_keys=True), []).append(
            block
        )
    result = []
    for group in by_locator.values():
        merged: list[SourceBlock] = []
        for block in sorted(group, key=lambda block: block.span):
            if merged and block.span[0] <= merged[-1].span[1]:
                previous = merged.pop()
                block = SourceBlock(
                    (previous.span[0], max(previous.span[1], block.span[1])),
                    block.locator,
                )
            merged.append(block)
        result.extend(merged)
    return tuple(sorted(result, key=lambda block: block.span))


def apply_edits(parsed: Parsed, edits: Iterable[Edit]) -> Parsed:
    """按输入坐标应用有序且互不重叠的编辑，同步重算来源区间。"""
    previous = offset = 0
    markdown, mapped = [], []
    blocks = sorted(parsed.source_blocks, key=lambda block: block.span)
    active: list[SourceBlock] = []
    cursor = 0

    def overlaps(start: int, end: int) -> list[SourceBlock]:
        nonlocal cursor, active
        active = [block for block in active if block.span[1] > start]
        while cursor < len(blocks) and blocks[cursor].span[0] < end:
            if blocks[cursor].span[1] > start:
                active.append(blocks[cursor])
            cursor += 1
        return active

    def original(start: int, end: int) -> None:
        markdown.append(parsed.markdown[start:end])
        if start == end:
            return
        for block in overlaps(start, end):
            lo, hi = max(start, block.span[0]), min(end, block.span[1])
            mapped.append(SourceBlock((lo + offset, hi + offset), block.locator))

    for edit in edits:
        if not previous <= edit.start < edit.end <= len(parsed.markdown):
            raise ValueError("Edits must be ordered and non-overlapping")
        original(previous, edit.start)
        markdown.append(edit.replacement)
        base = edit.start + offset
        for block in overlaps(edit.start, edit.end):
            if (
                edit.transfer
                and block.span[0] <= edit.start
                and block.span[1] >= edit.end
            ):
                mapped.append(
                    SourceBlock((base, base + len(edit.replacement)), block.locator)
                )
                continue
            matched = False
            for lo, hi, new_lo, new_hi in edit.mappings:
                if block.span[0] <= lo and hi <= block.span[1]:
                    mapped.append(
                        SourceBlock((base + new_lo, base + new_hi), block.locator)
                    )
                    matched = True
            if not matched:
                # 缺少显式映射时，仅迁移能够唯一匹配的原文片段。
                lo, hi = max(edit.start, block.span[0]), min(edit.end, block.span[1])
                fragment = parsed.markdown[lo:hi]
                index = edit.replacement.find(fragment)
                if (
                    fragment.strip()
                    and index >= 0
                    and edit.replacement.find(fragment, index + 1) == -1
                ):
                    mapped.append(
                        SourceBlock(
                            (base + index, base + index + len(fragment)), block.locator
                        )
                    )
        offset += len(edit.replacement) - (edit.end - edit.start)
        previous = edit.end
    original(previous, len(parsed.markdown))
    return replace(parsed, markdown="".join(markdown), source_blocks=_coalesce(mapped))


def _outside_code(markdown: str) -> Iterable[tuple[int, int]]:
    cursor = 0
    for start, end in code_spans(markdown):
        yield cursor, start
        cursor = end
    yield cursor, len(markdown)


def _markdown_images(markdown: str) -> Iterable[ImageReference]:
    if "![" in markdown:
        for start, end in _outside_code(markdown):
            yield from image_references(markdown, start, end)


def mask_image_references(markdown: str) -> str:
    """去掉索引文本中的图片引用，同时保留切块使用的码点下标。"""
    parts = []
    cursor = 0
    for reference in _markdown_images(markdown):
        parts.append(markdown[cursor : reference.start])
        lines = markdown[reference.start : reference.end].split("\n")
        parts.append("\n".join(" " * len(line) for line in lines))
        cursor = reference.end
    if not parts:
        return markdown
    parts.append(markdown[cursor:])
    return "".join(parts)


def _table_edits(markdown: str) -> Iterable[Edit]:
    matches = (
        match
        for start, end in _outside_code(markdown)
        for match in _TABLE.finditer(markdown, start, end)
    )
    for match in matches:
        raw = match[0]
        table = next(_HTML(raw).root.descendants("table"))
        rows, merged, header = _rows(table)
        builder = MarkdownBuilder()
        if merged:
            add_retained_table(_retained_table(raw), builder, lambda row: {"row": row})
        elif rows:
            _table_rows(rows, builder, lambda row: {"row": row}, header=header)
        else:
            continue
        old_rows = list(_ROW.finditer(raw))
        mappings = (
            tuple(
                (match.start() + old.start(), match.start() + old.end(), *new.span)
                for old, new in zip(old_rows, builder.blocks)
            )
            if len(old_rows) == len(builder.blocks)
            else ()
        )
        yield Edit(
            match.start(),
            match.end(),
            "".join(builder.parts).rstrip("\n") + "\n",
            mappings=mappings,
        )


def normalize(
    parsed: Parsed,
    snapshot: Snapshot,
    fetch: Callable[[str], Download],
    max_bytes: int,
    generated_max_bytes: int | None = None,
) -> Parsed:
    """统一换行、表格与图片引用，并保留定位以供切块生成证据。

    generated_max_bytes 单独约束解析器渲染出的扫描页等生成型资产,
    缺省时与原件限额一致。
    """
    parsed = replace(parsed, markdown=normalize_document_text(parsed.markdown))
    for block in parsed.source_blocks:
        if not 0 <= block.span[0] < block.span[1] <= len(parsed.markdown):
            raise PipelineError(
                "invalid_source_span", "Parser supplied an invalid source block span"
            )
    parsed = apply_edits(
        parsed,
        (
            Edit(m.start(), m.end(), "\n", True)
            for m in re.finditer("\r\n?", parsed.markdown)
        ),
    )
    parsed = apply_edits(parsed, _table_edits(parsed.markdown))
    refs = {}
    assets: dict[str, Asset] = {}
    generated_limit = max_bytes if generated_max_bytes is None else generated_max_bytes

    def add_asset(asset: Asset) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._~-]+", asset.key):
            raise PipelineError("invalid_asset", "Asset key must be URL-safe")
        limit = generated_limit if asset.kind == "scanned_page" else max_bytes
        if len(asset.data) > limit:
            raise PipelineError(
                "source_too_large", "Image asset exceeds the byte limit"
            )
        other = assets.get(asset.key)
        locations = list(other.location) if other else []
        if other and (asset.data, asset.kind, asset.media_type) != (
            other.data,
            other.kind,
            other.media_type,
        ):
            raise PipelineError(
                "invalid_asset",
                "A parser reused an asset key with different content",
            )
        for location in asset.location:
            if location not in locations:
                locations.append(location)
        assets[asset.key] = replace(asset, location=tuple(locations))
        refs.update((reference, asset.key) for reference in asset.references)

    for asset in parsed.assets:
        add_asset(asset)
    edits = []
    locations = EvidenceResolver(parsed)
    warnings = list(parsed.warnings)
    downloaded = {}
    for reference in _markdown_images(parsed.markdown):
        target = reference.target
        span = (reference.start, reference.end)
        key = (
            target.removeprefix("asset://")
            if target.startswith("asset://")
            else refs.get(target)
        )
        if key is None:
            url = urljoin(snapshot.url or "", target)
            locator = tuple(block.locator for block in locations.overlaps(span))
            if target.startswith("data:image/"):
                header, _, data = target.partition(",")
                try:
                    if (
                        not header.endswith(";base64")
                        or len(data) > (max_bytes + 2) // 3 * 4
                    ):
                        raise ValueError
                    raw = base64.b64decode(data, validate=True)
                except (ValueError, binascii.Error) as error:
                    raise PipelineError(
                        "invalid_asset", "Invalid inline image data"
                    ) from error
                media = header[5:].removesuffix(";base64")
            elif url.startswith(("http://", "https://")):
                if url not in downloaded:
                    try:
                        result = fetch(url)
                        if not result.media_type.startswith("image/"):
                            raise PipelineError(
                                "invalid_asset", "External URL did not return an image"
                            )
                        downloaded[url] = result
                    except (PipelineError, OSError):
                        warnings.append(
                            f"External image could not be downloaded: {url}"
                        )
                        downloaded[url] = None
                if not (result := downloaded[url]):
                    continue
                raw, media = result.data, result.media_type
            else:
                continue
            key = f"image-{sha256(media.encode() + raw).hexdigest()}"
            add_asset(Asset(key, raw, media, location=locator))
        if key not in assets:
            raise PipelineError("invalid_asset", f"Unknown asset key {key}")
        if assets[key].kind == "image":
            asset_locations = list(assets[key].location)
            for block in locations.overlaps(span):
                if block.locator not in asset_locations:
                    asset_locations.append(block.locator)
            assets[key] = replace(assets[key], location=tuple(asset_locations))
        replacement = f"![{reference.label}](asset://{key})"
        if replacement != parsed.markdown[slice(*span)]:
            edits.append(Edit(*span, replacement, True))
    return apply_edits(
        replace(parsed, assets=tuple(assets.values()), warnings=tuple(warnings)), edits
    )


class EvidenceResolver:
    """查找与块区间相交的来源片段，并标记未覆盖的正文。"""

    def __init__(self, parsed: Parsed) -> None:
        self.markdown = parsed.markdown
        self.blocks = sorted(parsed.source_blocks, key=lambda block: block.span)
        self.starts = [block.span[0] for block in self.blocks]
        # 用前缀最大结束点做二分，保留起点更早但仍相交的来源区间。
        self.ends = list(accumulate((block.span[1] for block in self.blocks), max))

    def overlaps(self, span: tuple[int, int]) -> Iterable[SourceBlock]:
        start, end = span
        for i in range(bisect_right(self.ends, start), bisect_left(self.starts, end)):
            if self.blocks[i].span[1] > start:
                yield self.blocks[i]

    def evidence(self, span: tuple[int, int], revision: int) -> list[dict]:
        start, end = span
        parts = sorted(
            (
                (max(start, block.span[0]), min(end, block.span[1]), block.locator)
                for block in self.overlaps(span)
            ),
            key=lambda entry: entry[:2],
        )
        cursor, partial = start, False
        for lo, hi, _ in parts:
            partial |= bool(self.markdown[cursor:lo].strip())
            cursor = max(hi, cursor)
        partial |= bool(self.markdown[cursor:end].strip())
        return [
            {
                "source_revision": revision,
                "locator": locator,
                "quote": self.markdown[lo:hi],
                "partial": partial,
            }
            for lo, hi, locator in parts
        ]
