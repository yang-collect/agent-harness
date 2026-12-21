"""Office 文档(docx/xlsx/pptx)解析。"""

import io
import re
import zipfile
from hashlib import sha256

from .parsing import MarkdownBuilder
from .tables import render_table_rows
from .types import Asset, Parsed, PipelineError, Snapshot

_DOCX_HEADING_NAME = re.compile(r"(?:heading|标题)\s*([1-6])", re.IGNORECASE)
_DOCX_HEADING_ID = re.compile(r"(?:heading)?\s*([1-6])", re.IGNORECASE)
# 解压后内容总量的上限,防范 Office 包内的 ZIP 炸弹。
_MAX_EXPANDED_BYTES = 128 * 1024 * 1024


def _iter_docx_images(element):
    """收集段落元素中的图片引用节点(a:blip)。

    依赖 python-docx 的内部 XML 元素属性(element._element);该库升级若
    改动此内部结构,图片会静默丢失而非报错——test_office_pictures_become_assets
    以带图 docx 钉住此路径,升级时先核对该测试。
    """
    return element._element.xpath(".//a:blip")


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
    """按 docx、xlsx、pptx 三种格式解包 Office 文件并写入 Markdown。

    解包前先检查解压总量以防 ZIP 炸弹；docx 逐段落写正文并登记
    内嵌图片，xlsx 逐工作表渲染表格，pptx 逐形状写文本、表格与
    图片。归档无效或 OOXML 部件缺失归为 source_invalid，缺可选
    依赖抛 adapter_unavailable。
    """
    try:
        with zipfile.ZipFile(io.BytesIO(snapshot.data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > _MAX_EXPANDED_BYTES:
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
            from docx.opc.exceptions import PackageNotFoundError
            from docx.table import Table

            try:
                document = Document(stream)
            # 各库对"合法 ZIP 但缺 OOXML 部件"抛裸 KeyError,与 BadZipFile
            # 一并归为 source_invalid。
            except (zipfile.BadZipFile, KeyError, PackageNotFoundError) as error:
                raise PipelineError(
                    "source_invalid", "Office document is not a valid docx"
                ) from error
            assets = []
            for i, element in enumerate(document.iter_inner_content(), 1):
                if isinstance(element, Table):
                    render_table_rows(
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
                    for blip in _iter_docx_images(element):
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
            from openpyxl.utils.exceptions import InvalidFileException

            try:
                book = load_workbook(stream, read_only=True, data_only=True)
            # openpyxl 对"合法 ZIP 但缺 OOXML 部件"同样抛裸 KeyError。
            except (zipfile.BadZipFile, KeyError, InvalidFileException) as error:
                raise PipelineError(
                    "source_invalid", "Office document is not a valid xlsx"
                ) from error
            try:
                for sheet in book.worksheets:
                    builder.add(f"## {sheet.title}\n\n")
                    rows = []
                    for row in sheet.values:
                        # 16384 是 Excel 单表的列上限;200 万为累计单元格渲染
                        # 预算:read_only 模式行宽来自 used range,可能含大量
                        # 空尾列,不设预算会把 Markdown 撑爆,超限显式报
                        # source_too_large。
                        if (
                            len(row) > 16384
                            or (len(rows) + 1) * max(len(row), 1) > 2_000_000
                        ):
                            raise PipelineError(
                                "source_too_large", "Worksheet exceeds the cell limit"
                            )
                        rows.append(list(row))
                    render_table_rows(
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
            from pptx.exc import PackageNotFoundError

            try:
                presentation = Presentation(stream)
            # 各库对"合法 ZIP 但缺 OOXML 部件"抛裸 KeyError,与 BadZipFile
            # 一并归为 source_invalid。
            except (zipfile.BadZipFile, KeyError, PackageNotFoundError) as error:
                raise PipelineError(
                    "source_invalid", "Office document is not a valid pptx"
                ) from error
            assets = []
            for i, slide in enumerate(presentation.slides, 1):
                title = slide.shapes.title
                for j, shape in enumerate(slide.shapes, 1):
                    locator = {"type": "pptx", "page": i, "shape": j}
                    if shape.has_table:
                        render_table_rows(
                            [
                                [cell.text for cell in row.cells]
                                for row in shape.table.rows
                            ],
                            builder,
                            lambda row, location=locator: {**location, "row": row},
                        )
                    elif shape.has_text_frame:
                        # python-pptx 每次访问都返回新的 Shape 代理对象,不能用
                        # is 判等;同一占位符只能靠 shape_id 识别,命中即为标题。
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
