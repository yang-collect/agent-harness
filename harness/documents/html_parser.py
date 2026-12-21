"""HTML 解析:清洗为 Markdown,并保留表格区域供 OCR 结果回填。"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from html.parser import HTMLParser

from .parsing import MarkdownBuilder, decode
from .types import Parsed, Snapshot

_TABLE = re.compile(r"<table\b[^>]*>[\s\S]*?</table\s*>", re.IGNORECASE)
_ROW = re.compile(r"<tr\b[^>]*>[\s\S]*?</tr\s*>", re.IGNORECASE)
FIGURE_CAPTION = re.compile(
    r"^\s*(?:图\s*\d+|(?:Figure|Fig\.)\s+\d+)(?!\d)", re.IGNORECASE
)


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


def first_table(raw: str) -> "_Element | None":
    """返回 HTML 片段中的第一个表格节点;片段无表格时为 None。"""
    return next(_HTML(raw).root.descendants("table"), None)


def retained_table(raw: str) -> str:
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
