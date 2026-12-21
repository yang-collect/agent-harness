"""HTML 轻量 DOM 构建与表格抽取、保留、渲染助手。

解析器按格式拆分后的共享底层:契约层(parsing)与各格式解析器都从这里
取表格助手。本模块只依赖标准库,不反向引用包内任何模块,因此所有名字
均为公开命名,供跨模块导入。
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .parsing import MarkdownBuilder

# 表格块与单行的整体匹配;规范化层与保留表回填共用。
TABLE = re.compile(r"<table\b[^>]*>[\s\S]*?</table\s*>", re.IGNORECASE)
ROW = re.compile(r"<tr\b[^>]*>[\s\S]*?</tr\s*>", re.IGNORECASE)
# 行内序列化与整树遍历都整体跳过的非正文元素;两处判定必须使用同一集合。
IGNORED_ELEMENTS = frozenset(
    {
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
)


@dataclass
class Element:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list["Element | str"] = field(default_factory=list)

    def descendants(self, tag: str) -> Iterable["Element"]:
        """深度优先遍历并产出所有匹配标签的后代元素。"""
        for node in self.children:
            if isinstance(node, Element):
                if node.tag == tag:
                    yield node
                yield from node.descendants(tag)


class HtmlTree(HTMLParser):
    """把 HTML 片段建成 Element 树;td/th/tr/li/p 缺失结束标签时自动闭合。"""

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
        """解析 HTML 文本，构建以合成根节点 root 起始的 Element 树。"""
        super().__init__(convert_charrefs=True)
        self.root = Element("")
        self.stack = [self.root]
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        """登记开标签节点；td、th、tr、li、p 缺失结束标签时自动闭合。

        向上查找须先闭合的同类未闭合标签，遇到 table、tr、ul、ol
        等屏障标签即停止上溯，避免把表格行或列表项整体拆散；void
        标签不入栈。
        """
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
                # 屏障标签:跨过 table/tr/ul/ol 闭合会把表格行、列表项整体拆散,
                # 遇到即停止上溯,留给 handle_endtag 按正常闭合处理。
                if node.tag in {"table", "tr", "ul", "ol"}:
                    break
        node = Element(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in self._VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        """闭合最近的同名开标签及其上方未闭合的后代，悬空结束标签忽略。"""
        # 匹配到最近同名开标签后,其上方未闭合的后代一并隐式闭合;
        # 悬空结束标签(无对应开标签)直接忽略,不视为解析错误。
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_startendtag(self, tag, attrs):
        """自闭合标签按开标签登记后立即闭合出栈。"""
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        """把文本数据追加为栈顶节点的子节点。"""
        self.stack[-1].children.append(data)


def inline(node: Element | str) -> str:
    """把节点序列化为行内 Markdown 文本。

    文本压缩连续空白；img 转图片引用，br 转换行，链接与强调等
    按语义包裹行内标记；IGNORED_ELEMENTS 中的元素整体跳过。
    """
    if isinstance(node, str):
        return re.sub(r"\s+", " ", node)
    if node.tag in IGNORED_ELEMENTS:
        return ""
    if node.tag == "img":
        return (
            f"![{node.attrs.get('alt') or ''}](<{node.attrs['src']}>)"
            if node.attrs.get("src")
            else ""
        )
    if node.tag == "br":
        return "\n"
    content = "".join(map(inline, node.children))
    if node.tag == "a" and node.attrs.get("href") and content.strip():
        return f"[{content}](<{node.attrs['href']}>)"
    if node.tag in {"code", "strong", "b", "em", "i"} and content.strip():
        delimiter = {"code": "`", "strong": "**", "b": "**", "em": "*", "i": "*"}[
            node.tag
        ]
        return delimiter + content + delimiter
    return content


def table_rows(table: Element) -> tuple[list[list[str]], bool, bool]:
    """提取表格节点的行文本,以及是否存在合并单元格、首行是否为表头。"""
    rows, merged, header = [], False, False
    for row in table.descendants("tr"):
        cells = [
            cell
            for cell in row.children
            if isinstance(cell, Element) and cell.tag in {"td", "th"}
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
        rows.append([inline(cell).strip() for cell in cells])
    return rows, merged, header


def first_table(raw: str) -> "Element | None":
    """返回 HTML 片段中的第一个表格节点;片段无表格时为 None。"""
    return next(HtmlTree(raw).root.descendants("table"), None)


def retained_table(raw: str) -> str:
    """规范化保留表 HTML，在每对 tr 标签前后插入换行便于逐行定位。"""
    raw = re.sub(r"\s*(<tr\b)", r"\n\1", raw.strip(), flags=re.IGNORECASE)
    return re.sub(r"(</tr\s*>)\s*", r"\1\n", raw, flags=re.IGNORECASE)


def serialize(node: Element | str) -> str:
    """把节点序列化回 HTML 文本，文本与属性值均做 HTML 转义。"""
    from html import escape

    if isinstance(node, str):
        return escape(node)
    attrs = "".join(
        f' {key}="{escape(value, quote=True)}"'
        for key, value in node.attrs.items()
        if value is not None
    )
    opening = f"<{node.tag}{attrs}>"
    if node.tag in HtmlTree._VOID:
        return opening
    return opening + "".join(map(serialize, node.children)) + f"</{node.tag}>"


def add_retained_table(
    raw: str, builder: "MarkdownBuilder", locator: Callable[[int], dict]
) -> None:
    """把保留表 HTML 逐行写入 builder，tr 行单独登记行定位。"""
    start = 0
    for i, match in enumerate(ROW.finditer(raw), 1):
        builder.add(raw[start : match.start()])
        builder.add(match[0], locator(i))
        start = match.end()
    builder.add(raw[start:])


def cell(value: object) -> str:
    """清洗单元格文本，转义竖线、把换行改写为 <br> 并去掉回车符。"""
    return (
        str(value if value is not None else "")
        .replace("|", r"\|")
        .replace("\n", "<br>")
        .replace("\r", "")
    )


def render_table_rows(
    rows: list[list],
    builder: "MarkdownBuilder",
    locator: Callable[[int], dict],
    *,
    header: bool = True,
) -> None:
    """把行列表渲染为 Markdown 管道表;无表头时先合成空表头分隔。"""
    width = max(map(len, rows), default=0)
    if not width:
        return
    if not header:
        builder.add("| " + " | ".join([""] * width) + " |\n")
        builder.add("| " + " | ".join(["---"] * width) + " |\n")
    for i, row in enumerate(rows, 1):
        cells = [cell(value) for value in row] + [""] * (width - len(row))
        builder.add("| " + " | ".join(cells) + " |\n", locator(i))
        if header and i == 1:
            builder.add("| " + " | ".join(["---"] * width) + " |\n")
