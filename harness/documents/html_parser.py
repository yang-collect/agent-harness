"""HTML 解析:清洗为 Markdown,并保留表格区域供 OCR 结果回填。"""

import re

from .parsing import MarkdownBuilder, decode
from .tables import (
    IGNORED_ELEMENTS,
    Element,
    HtmlTree,
    add_retained_table,
    inline,
    render_table_rows,
    retained_table,
    serialize,
    table_rows,
)
from .types import Parsed, Snapshot

FIGURE_CAPTION = re.compile(
    r"^\s*(?:图\s*\d+|(?:Figure|Fig\.)\s+\d+)(?!\d)", re.IGNORECASE
)


def _html(snapshot: Snapshot) -> Parsed:
    """把 HTML 清洗为 Markdown，保留表格区域供 OCR 结果回填。

    网页快照优先收进 main 或 article 正文容器，上传的 HTML 保持
    原样；随后从 body 开始深度遍历，段落与表格逐个编号生成
    html 类型定位。
    """
    root = HtmlTree(decode(snapshot.data, html=True)).root
    if snapshot.kind == "web_url":
        # 网页快照优先收进 main/article 正文容器,剔除导航、页脚等站点骨架;
        # 上传的 HTML 通常是内容片段,没有这些标签,保持原样解析。
        root = (
            next(root.descendants("main"), None)
            or next(root.descendants("article"), None)
            or root
        )
    root = next(root.descendants("body"), root)
    builder = MarkdownBuilder()
    paragraph = table_number = 0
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
        """写入一段非空正文，并递增段落序号作为定位。"""
        nonlocal paragraph
        if content.strip():
            paragraph += 1
            builder.add(
                prefix + content.strip() + "\n\n",
                {"type": "html", "paragraph": paragraph},
            )

    def walk(node: Element) -> None:
        """深度遍历元素树，按标签类型走对应的转换分支。

        忽略集内标签直接跳过；表格按有无合并单元格走保留或渲染
        路径；标题、列表项、代码块与正文容器各自递归或直转。
        """
        nonlocal table_number
        if node.tag in IGNORED_ELEMENTS:
            return
        if node.tag == "table":
            rows, merged, header = table_rows(node)
            table_number += 1

            def locator(row: int) -> dict:
                """为表格行生成带表序号的行级定位。"""
                return {"type": "html", "table": table_number, "row": row}

            if merged:
                add_retained_table(retained_table(serialize(node)), builder, locator)
            else:
                render_table_rows(rows, builder, locator, header=header)
            builder.add("\n\n")
        elif re.fullmatch(r"h[1-6]", node.tag):
            add(inline(node), "#" * int(node.tag[1]) + " ")
        elif node.tag == "li":
            add(inline(node), "- ")
        elif node.tag == "pre":
            add(
                "".join(
                    part if isinstance(part, str) else inline(part)
                    for part in node.children
                ),
                "```\n",
            )
            builder.add("```\n\n")
        elif node.tag in containers or any(
            isinstance(child, Element) and child.tag == "table"
            for child in node.children
        ):
            buffer = []
            for child in node.children:
                if isinstance(child, Element) and child.tag in containers | {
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
                    buffer.append(inline(child))
            add("".join(buffer))
        else:
            add(inline(node))

    walk(root)
    return builder.parsed()
