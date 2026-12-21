"""原件解析、Markdown 规范化以及来源坐标映射。"""

import base64
import binascii
import csv
import io
import json
import mimetypes
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
from itertools import accumulate
from pathlib import PurePosixPath
from threading import Lock
from urllib.parse import unquote, urljoin, urlsplit

from .fetch import Download
from .markdown_links import ImageReference, code_spans, image_references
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




# 表格保留与归一化复用 HTML 解析的内部实现;html_parser 只依赖本模块
# 上方已定义的契约与助手,此处导入不会形成加载环。
from .html_parser import (  # noqa: E402
    _ROW,
    _TABLE,
    _rows,
    first_table,
    retained_table,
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
        table = first_table(raw)
        if table is None:
            continue
        rows, merged, header = _rows(table)
        builder = MarkdownBuilder()
        if merged:
            add_retained_table(retained_table(raw), builder, lambda row: {"row": row})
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


# 拆分后的解析器模块在包内按需加载;这里通过模块 __getattr__ 保持
# "from .parsing import parse_pdf" 等既有导入路径不变(纯移动,零调用方改动)。
_FACADE_NAMES = {
    "parse_pdf": "parse_pdf",
    "PdfOcrBlock": "PdfOcrBlock",
    "pdf_page_kind": "pdf_page_kind",
    "_pdf_needs_ocr": "_pdf_needs_ocr",
    "add_retained_table": "add_retained_table",
}


def __getattr__(name: str):
    target = _FACADE_NAMES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "add_retained_table":
        from .html_parser import add_retained_table
        return add_retained_table
    from . import pdf_parser
    return getattr(pdf_parser, name)


def _load_parsers() -> tuple[Parser, ...]:
    # 延迟加载各解析器模块,避免 parsing(契约层)与解析器互相依赖成环。
    from .html_parser import _html
    from .office_parser import _office
    from .pdf_parser import parse_pdf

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


def builtin_parsers() -> tuple[Parser, ...]:
    return _load_parsers()

