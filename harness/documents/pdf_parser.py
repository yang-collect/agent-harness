"""PDF 解析:文字层抽取、表格还原与 OCR 版面映射。"""

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from threading import Lock

from .html_parser import FIGURE_CAPTION
from .parsing import MarkdownBuilder
from .tables import (
    add_retained_table,
    cell,
    first_table,
    retained_table,
    table_rows,
)
from .types import Asset, Parsed, PipelineError, Snapshot

_PDF_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_PDF_WRAPPED_WORD = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\n([A-Za-z0-9_]+)")
_PDF_WRAPPED_YEARS = re.compile(r"(\b[12]\d{3}[–—-][12]\d{2})\n(\d)\b")
_PDF_TABLE_LOCK = Lock()


def pdf_page_kind(area_ratio: float, text_length: int) -> str:
    """按图片覆盖率和文字长度判定页型，返回 scanned_page 或 text。"""
    # 扫描页判定:图片覆盖过半(>=0.50)必为扫描页;文字近乎缺失(<10 字符)且
    # 有明显图片(>=0.10)时兜底。and 先于 or 结合,两支分别是「图像为主」与
    # 「几乎无字」两种形态。
    return (
        "scanned_page"
        if area_ratio >= 0.50 or text_length < 10 and area_ratio >= 0.10
        else "text"
    )


def _pdf_needs_ocr(text: str, largest_image_ratio: float) -> bool:
    """判断页面文字是否差到需要 OCR 兜底。

    无文字时仅当最大图片覆盖率不低于 0.10 才兜底；有文字时替换
    字符占比过半即视为文字层损坏，需要 OCR。
    """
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


# 续表判定阈值:上一表底部接近页底、续页表头接近页顶,且左右列域对齐(容差 px)。
_TABLE_BOTTOM_MARGIN = 0.85
_TABLE_TOP_MARGIN = 0.15
_TABLE_COLUMN_TOLERANCE_PX = 3


@dataclass
class _PdfTablePosition:
    page: int
    header: tuple[str, ...]
    left: float
    right: float
    bottom: float

    def precedes(self, current: "_PdfTablePosition", top: float) -> bool:
        """判定上一表是否为当前表的跨页续表。

        要求页码连续、表头一致、上一表贴近页底且当前表贴近页顶，
        左右列域在容差内对齐；top 为当前表顶部的归一化页内位置。
        """
        # 分页时浏览器会重印表头，用连续页、表头和列域共同判定续表。
        return (
            self.page + 1 == current.page
            and self.header == current.header
            and self.bottom >= _TABLE_BOTTOM_MARGIN
            and top <= _TABLE_TOP_MARGIN
            and abs(self.left - current.left) <= _TABLE_COLUMN_TOLERANCE_PX
            and abs(self.right - current.right) <= _TABLE_COLUMN_TOLERANCE_PX
        )


def _pdf_tables(page) -> list[_PdfTable]:
    """抽取页面中结构完整的表格，返回 _PdfTable 列表。

    PyMuPDF 的表格识别使用库级状态，须在锁内调用；少于 2 行 2 列、
    含 None 单元格或首行表头为空的表格一律丢弃。
    """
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
    """把未旋转页坐标换算为显示页上的归一化区域，空区域返回空列表。"""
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


class _WordCounts:
    """表格断词恢复用词频:首次查询才整本统计一次,无折断词的表格零成本。"""

    def __init__(self, document) -> None:
        """暂存文档对象，词频统计延迟到首次查询才执行。"""
        self._document = document
        self._counts: Counter[str] | None = None

    def __getitem__(self, word: str) -> int:
        """首次查询时统计全文档词频一次，之后直接查缓存。"""
        if self._counts is None:
            self._counts = Counter(
                word
                for page in self._document
                for word in _PDF_WORD.findall(page.get_text())
            )
        return self._counts[word]


def _pdf_table_cell(text: str, words: _WordCounts) -> str:
    """清洗表格单元格文本，并恢复被换行折断的英文单词。

    先按全文词频拼接跨行折断的单词，再合并中文之间的换行与年份
    区间断行，最后经 cell 转义。
    """
    # 从同一 PDF 的文字层找得到完整词时，恢复被单元格折断的单词。
    def join_word(match: re.Match) -> str:
        """尝试拼接折断词，仅当拼接结果在全文词频更高时才替换。"""
        left, right = match.groups()
        candidate = left + right
        if words[candidate] > max(words[left], words[right]):
            return candidate
        return match[0]

    text = _PDF_WRAPPED_WORD.sub(join_word, text)
    # 中文和跨行的年份区间无需补空格。
    text = re.sub(r"(?<=[\u3400-\u9fff])\n(?=[\u3400-\u9fff])", "", text)
    return cell(_PDF_WRAPPED_YEARS.sub(r"\1\2", text))


def _write_pdf_table(
    builder: MarkdownBuilder,
    page,
    table: _PdfTable,
    table_number: int,
    previous_row: int,
    words: Counter[str],
) -> int:
    """把表格写成 Markdown 管道表并登记定位，返回累计行号。

    带 HTML 的保留表整段经 add_retained_table 输出；普通表在
    previous_row 非零时跳过重印的表头续写，首个数据行后补分隔行。
    """
    locator = {"type": "pdf", "page": page.number + 1, "table": table_number}
    if table.from_ocr and table.has_region:
        locator["region_kind"] = "table"
    if table.html is not None:
        if table.has_region:
            locator["region"] = _pdf_region(page, table.bounds)
        add_retained_table(
            retained_table(table.html),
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
            cell(value) if table.from_ocr else _pdf_table_cell(value, words)
            for value in row
        ]
        builder.add("| " + " | ".join(cells) + " |\n", row_locator)
        if row_number == 1:
            builder.add("| " + " | ".join(["---"] * len(row)) + " |\n")
    return previous_row + len(table.rows) - start


def _pdf_scan_image(page, *, scale_limit: float = 2):
    """把页面渲染为位图，最长边不超过 2400px 且放大不超过 scale_limit 倍。"""
    # 最长边压到 2400px、放大不超过 scale_limit(默认 2 倍):限制栅格内存与
    # 扫描页资产体积。ocr._read_pages 裁图用同一公式,两处阈值须同步调整;
    # region 已归一化,与服务端自己的渲染比例无需一致。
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
    """收集页面原生内容块与图片，返回待排序条目及图片资产列表。

    条目为 (y0, x0, 内容, 定位) 元组，落在表格区域内的文字块跳过；
    include_figures 为真时抽取可导出的图片登记为 figure 资产，
    layout 模式下附带资产 key 与坐标变换。
    """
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
    """把 OCR 识别的版面块转换为输出条目，返回条目、资产与告警。

    图片类块从渲染位图裁出对应区域登记为资产；表格块解析为规整
    网格或保留原 HTML，异常情况记入告警；标题类块按层级补
    Markdown 前缀。
    """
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
            table = first_table(content)
            rows, merged, _ = table_rows(table) if table else ([], False, False)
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
    try:
        document = pymupdf.open(stream=snapshot.data, filetype="pdf")
    except pymupdf.FileDataError as error:
        raise PipelineError(
            "source_invalid", "PDF document could not be opened"
        ) from error
    with document:
        words = _WordCounts(document)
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
                # 版面 OCR 的产物里,表格与文本块都算可读结构;只有整页仅剩
                # 图片块(每个条目的 location 都带 asset)时才按扫描页处理,
                # 补挂整页原图充当正文。
                scanned = not any(
                    isinstance(entry[2], _PdfTable) or "asset" not in entry[3]
                    for entry in entries
                )
                if scanned:
                    warnings.append(f"PDF page {i}: layout OCR returned no text")
            else:
                tables = _pdf_tables(page) if layout and not scanned else []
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
                        # OCR 表格的表头/列域常有识别噪声,precede 的严格续表判定
                        # 会失配;此处降级为「相邻页且表贴页顶」并仅告警不合并,
                        # 交人工复核。0.15 即 _TABLE_TOP_MARGIN(续表判定的页顶阈值)。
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
                        FIGURE_CAPTION.match(content)
                        and "region" in location
                        and "region" in figure
                    ):
                        left, top, right, _ = location["region"]
                        fig_left, _, fig_right, fig_bottom = figure["region"]
                        # 题注归属:紧随图形之后的「图 N/Figure N」写回上一个
                        # 图形的 asset,证据定位才能指到图。垂直容差为归一化
                        # 页高(题注顶允许比图底高 0.02 或低 0.04),水平方向
                        # 须与图形区间相交。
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
