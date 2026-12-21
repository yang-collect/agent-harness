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
from urllib.parse import unquote, urljoin, urlsplit

from .fetch import Download
from .markdown_links import (
    ImageReference,
    code_spans,
    image_references,
    math_spans,
)
from .tables import (
    ROW,
    TABLE,
    add_retained_table,
    first_table,
    render_table_rows,
    retained_table,
    table_rows,
)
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
    """把 MIME 类型或扩展名统一为规范格式名。

    已知 MIME 直接映射为扩展名，别名表修正同义写法；未登记的名字
    小写返回，MIME 形式取斜杠后的子类型。
    """
    name = value.strip().lower().lstrip(".")
    return _MIMES.get(name) or _FORMAT_ALIASES.get(
        name.rsplit("/", 1)[-1], name.rsplit("/", 1)[-1]
    )


def detect_format(download: Download, url: str) -> str:
    """判定下载原件的格式名。

    依次尝试文件头魔数、已知 MIME 类型、文件名或 URL 路径后缀，
    均未命中时以 media_type 兜底。
    """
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
    """把原件字节解码为文本，按 BOM、UTF-8、声明编码依次尝试。

    html 为真时先在头部 4KB 内查找 charset 声明；无 BOM 且非 UTF-8
    时优先按 gb18030 严格解码且要求结果含汉字，最后以 cp1252
    替换式兜底，避免中文被静默替换入库。
    """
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
        """初始化空的输出片段、定位区间列表与当前偏移。"""
        self.parts: list[str] = []
        self.blocks: list[SourceBlock] = []
        self.offset = 0

    def add(self, text: str, locator: dict | None = None) -> None:
        """追加一段 Markdown 文本并推进偏移，带定位的非空文本登记区间。"""
        end = self.offset + len(text)
        if text and locator:
            self.blocks.append(SourceBlock((self.offset, end), locator))
        self.parts.append(text)
        self.offset = end

    def parsed(self, assets: Iterable[Asset] = ()) -> Parsed:
        """拼接全部片段，连同资产与登记的来源区间构造 Parsed 返回。"""
        return Parsed("".join(self.parts), tuple(assets), tuple(self.blocks))


def _line_text(markdown: str, kind: str) -> Parsed:
    """按行拆分文本，为每一行登记行号定位后返回 Parsed。"""
    builder = MarkdownBuilder()
    for line_number, match in enumerate(
        re.finditer(r"[^\r\n]*(?:\r\n|\r|\n|$)", markdown), 1
    ):
        builder.add(match[0], {"type": kind, "line": line_number})
    return builder.parsed()


def _read_text(snapshot: Snapshot) -> Parsed:
    """解析文本类快照，返回带定位的 Parsed。

    CSV 逐行渲染为管道表并登记行定位，JSON 重新缩进后登记整段
    区间，其余格式逐行登记行号；解析失败抛出 source_invalid。
    """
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
        render_table_rows(rows, builder, lambda row: {"type": "csv", "row": row})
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
    """把图片快照登记为资产，正文只留一个指向该资产的图片引用。"""
    key = "image-1"
    media = (
        mimetypes.guess_type(f"file.{snapshot.format}")[0] or "application/octet-stream"
    )
    locator = {"type": "image", "asset": key}
    return Parsed(
        f"![Image](asset://{key})",
        (Asset(key, snapshot.data, media, location=(locator,)),),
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
    """合并同一来源定位下相交或相邻的区间，返回按跨度排序的元组。"""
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
        """返回与 [start, end) 相交的来源块，游标随区间推进增量维护。"""
        nonlocal cursor, active
        active = [block for block in active if block.span[1] > start]
        while cursor < len(blocks) and blocks[cursor].span[0] < end:
            if blocks[cursor].span[1] > start:
                active.append(blocks[cursor])
            cursor += 1
        return active

    def original(start: int, end: int) -> None:
        """把区间原文追加到输出，并把相交来源块映射到输出坐标。"""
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
    """产出全文中代码与数学区间之外的 (起, 止) 子区间。"""
    # 围栏/行内代码与 $$ 数学区间一并排除;两来源可能重叠或嵌套(如数学块
    # 内的行内代码),按起点排序后合并,与切块的受保护区间语义一致。
    excluded = sorted([*code_spans(markdown), *math_spans(markdown)])
    cursor = 0
    for start, end in excluded:
        if end <= cursor:
            continue
        start = max(start, cursor)
        yield cursor, start
        cursor = end
    yield cursor, len(markdown)


def _markdown_images(markdown: str) -> Iterable[ImageReference]:
    """收集正文中的图片引用，代码与数学区间内的引用一律跳过。"""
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
    """为正文中的每个表格生成规范化替换编辑，产出 Edit 序列。

    含合并单元格的表格整段保留原 HTML，无有效行的表格跳过，
    其余重新渲染为管道表，并登记新旧行区间的映射。
    """
    matches = (
        match
        for start, end in _outside_code(markdown)
        for match in TABLE.finditer(markdown, start, end)
    )
    for match in matches:
        raw = match[0]
        table = first_table(raw)
        if table is None:
            continue
        rows, merged, header = table_rows(table)
        builder = MarkdownBuilder()
        if merged:
            add_retained_table(retained_table(raw), builder, lambda row: {"row": row})
        elif rows:
            render_table_rows(rows, builder, lambda row: {"row": row}, header=header)
        else:
            continue
        old_rows = list(ROW.finditer(raw))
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
        """登记解析器产出的资产并维护引用映射。

        校验 key 合法性与字节数上限，生成型扫描页单独限额；同一
        key 重复登记要求内容一致，否则抛出 invalid_asset。定位按
        key 合并去重，引用映射 refs 同步更新。
        """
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
                    # base64 每 3 字节编码为 4 字符,(max_bytes+2)//3*4 即
                    # max_bytes 字节编码后的长度上限;先按长度拒绝超大 data URI
                    # 再严格解码,避免无效负载先占内存。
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
        """保存原文与按起点排序的来源块，并预计算前缀最大结束点。"""
        self.markdown = parsed.markdown
        self.blocks = sorted(parsed.source_blocks, key=lambda block: block.span)
        self.starts = [block.span[0] for block in self.blocks]
        # 用前缀最大结束点做二分，保留起点更早但仍相交的来源区间。
        self.ends = list(accumulate((block.span[1] for block in self.blocks), max))

    def overlaps(self, span: tuple[int, int]) -> Iterable[SourceBlock]:
        """用二分定位候选范围，产出与给定区间相交的来源块。"""
        start, end = span
        for i in range(bisect_right(self.ends, start), bisect_left(self.starts, end)):
            if self.blocks[i].span[1] > start:
                yield self.blocks[i]

    def evidence(self, span: tuple[int, int], revision: int) -> list[dict]:
        """生成区间内的证据条目，含修订号、定位、交集原文与 partial 标记。

        partial 为真表示区间内存在未被来源块覆盖的非空白文字，
        即证据可能不完整。
        """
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
}


def __getattr__(name: str):
    """把旧导入路径转发到 pdf_parser 模块，未登记的名字抛出 AttributeError。"""
    target = _FACADE_NAMES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import pdf_parser
    return getattr(pdf_parser, name)


def _load_parsers() -> tuple[Parser, ...]:
    """延迟导入各格式解析器并返回内置解析器元组，避免与解析器模块成环。"""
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
    """返回全部内置解析器，按格式与版本供解析入口分发。"""
    return _load_parsers()

