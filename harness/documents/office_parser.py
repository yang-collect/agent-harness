"""Office 文档(docx/xlsx/pptx)解析。"""

import io
import re
import zipfile

from .parsing import MarkdownBuilder, _table_rows
from .types import Asset, Parsed, PipelineError, Snapshot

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
