"""识别 Markdown 引用与代码区间的码点区间。"""

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

_DELIMITERS = re.compile(r"""\\[^\n]|[][()>"'\n]""")
_BARE = re.compile(r"(?:\\[^\n]|[^\s()\\])++")
_WHITESPACE = re.compile(r"\s*")
_HORIZONTAL = re.compile(r"[ \t]*")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
# 行内代码与 $$..$$ 数学区间,供切块的受保护区间与解析证据映射共享。
INLINE_CODE_PATTERN = re.compile(r"(?<!`)(`+)(?!`)[^\n]+?(?<!`)\1(?!`)|\$\$[\s\S]*?\$\$")


def fence_marker(line: str) -> re.Match | None:
    """识别一行是否以围栏代码块开始(三个及以上反引号或波浪线)。"""
    return _FENCE.match(line)


def fence_closes(marker: re.Match, opening: str) -> bool:
    """判断围栏行是否关闭由 ``opening`` 开始的代码块。"""
    return (
        marker[1][0] == opening[0]
        and len(marker[1]) >= len(opening)
        and not marker[2].strip()
    )


def code_spans(markdown: str) -> Iterator[tuple[int, int]]:
    """产出围栏代码块与行内代码的码点区间。"""
    opening = ""
    start = 0
    for line in re.finditer(r"[^\n]+(?:\n|$)", markdown):
        marker = fence_marker(line[0].rstrip("\n"))
        if marker and not opening:
            opening, start = marker[1], line.start()
        elif marker and fence_closes(marker, opening):
            yield start, line.end()
            opening = ""
        elif not opening:
            for match in INLINE_CODE_PATTERN.finditer(line[0]):
                if match[1]:
                    yield line.start() + match.start(), line.start() + match.end()
    if opening:
        yield start, len(markdown)


_MATH = re.compile(r"\$\$[\s\S]*?\$\$")


def math_spans(markdown: str) -> Iterator[tuple[int, int]]:
    """产出 $$..$$ 数学区间的码点区间(可跨行)。

    与切块的保护判定同源(INLINE_CODE_PATTERN 的数学分支):规范化中的
    表格重写与图片引用改写同样不进入数学区间,保证数学块内的类 Markdown
    结构(如伪装表格、示意图引用)原样保留,不破坏 LaTeX 渲染。
    """
    yield from ((match.start(), match.end()) for match in _MATH.finditer(markdown))


@dataclass(frozen=True)
class ImageReference:
    start: int
    end: int
    label: str
    target: str


class _Delimiters:
    """预先配对行内分隔符，供引用扫描复用位置索引。"""

    def __init__(self, markdown: str, start: int, end: int) -> None:
        """单趟扫描区间内的分隔符，配对括号并登记换行、引号等位置索引。

        方括号与圆括号用栈配对成起止字典；换行清空未配对的括号
        栈，使链接标签不能跨行；转义叹号位置单独记录供扫描期排除。
        """
        self.brackets: dict[int, int] = {}
        self.parentheses: dict[int, int] = {}
        self.positions: dict[str, list[int]] = {char: [] for char in "\n>\"'"}
        self.escaped_bangs: set[int] = set()
        brackets: list[int] = []
        parentheses: list[int] = []
        for token in _DELIMITERS.finditer(markdown, start, end):
            char, offset = token[0], token.start()
            if char == "[":
                brackets.append(offset)
            elif char == "]" and brackets:
                self.brackets[brackets.pop()] = offset
            elif char == "(":
                parentheses.append(offset)
            elif char == ")" and parentheses:
                self.parentheses[parentheses.pop()] = offset
            elif char in self.positions:
                self.positions[char].append(offset)
                if char == "\n":
                    # 链接/图片标签不许跨行:换行即清空未配对的括号栈。
                    brackets.clear()
                    parentheses.clear()
            elif char == r"\!":
                # 转义叹号:其后即使紧跟 [ 也不是图片,记录 ! 的位置供扫描期排除。
                self.escaped_bangs.add(offset + 1)

    def next_on_line(self, char: str, start: int, end: int) -> int | None:
        """返回 start 之后同行内下一个指定字符的位置，没有则返回 None。"""
        positions = self.positions[char]
        index = bisect_right(positions, start)
        if index == len(positions):
            return None
        found = positions[index]
        newlines = self.positions["\n"]
        line = bisect_right(newlines, start)
        line_end = newlines[line] if line < len(newlines) else end
        return found if found < line_end else None


def link_ranges(markdown: str) -> Iterator[tuple[int, int]]:
    """返回显式链接和图片的区间，供切块保护与正文判断使用。"""
    if "[" not in markdown:
        return
    delimiters = _Delimiters(markdown, 0, len(markdown))
    for start, label_end in sorted(delimiters.brackets.items()):
        target = label_end + 1
        end = delimiters.parentheses.get(target, delimiters.brackets.get(target))
        if end is not None:
            if (
                start
                and markdown[start - 1] == "!"
                and start - 1 not in delimiters.escaped_bangs
            ):
                start -= 1
            yield start, end + 1


def _bare_end(
    markdown: str,
    start: int,
    end: int,
    parentheses: dict[int, int],
    cached_ends: dict[int, int],
) -> int:
    """沿裸地址与圆括号路径前进，返回引用目标地址的终点位置。

    每步要么吞一段裸地址字符，要么跳过一对圆括号；已缓存终点
    的位置直接复用，并把沿途经过的位置回填同一终点。
    """
    # 后续引用可能走过同一段地址，复用已经确认的终点。
    visited = []
    cursor = start
    while cursor not in cached_ends:
        if match := _BARE.match(markdown, cursor, end):
            following = match.end()
        elif cursor in parentheses:
            following = parentheses[cursor] + 1
        else:
            break
        visited.append(cursor)
        cursor = following
    result = cached_ends.get(cursor, cursor)
    for offset in visited:
        cached_ends[offset] = result
    return result


def image_references(
    markdown: str, start: int = 0, end: int | None = None
) -> Iterator[ImageReference]:
    """提取带目标地址的图片引用，返回整段引用在 Markdown 中的区间。"""
    if end is None:
        end = len(markdown)
    if markdown.find("![", start, end) < 0:
        return
    delimiters = _Delimiters(markdown, start, end)
    bare_ends: dict[int, int] = {}

    @cache
    def reference_end(after: int) -> int | None:
        """判断目标地址之后能否以右圆括号收尾，返回闭括号后的位置。

        允许地址后先出现一行内的成对引号标题；找不到收尾闭括号
        时返回 None。
        """
        title = _HORIZONTAL.match(markdown, after, end).end()
        if title > after and markdown[title : title + 1] in {'"', "'"}:
            title_end = delimiters.next_on_line(markdown[title], title, end)
            if title_end is None:
                return None
            after = title_end + 1
        finish = _WHITESPACE.match(markdown, after, end).end()
        return finish + 1 if finish < end and markdown[finish] == ")" else None

    cursor = start
    for label, closing in sorted(delimiters.brackets.items()):
        bang = label - 1
        opening = closing + 1
        if (
            bang < cursor
            or markdown[bang] != "!"
            or bang in delimiters.escaped_bangs
            or opening >= end
            or markdown[opening] != "("
        ):
            continue
        target = _WHITESPACE.match(markdown, opening + 1, end).end()
        angle = (
            delimiters.next_on_line(">", target, end)
            if markdown[target : target + 1] == "<"
            else None
        )
        finish = reference_end(angle + 1) if angle is not None else None
        if finish is not None and angle > target + 1:
            lo, hi = target + 1, angle
        else:
            lo = target
            hi = _bare_end(markdown, target, end, delimiters.parentheses, bare_ends)
            if lo == hi:
                continue
            finish = reference_end(hi)
        if finish is not None:
            cursor = finish
            yield ImageReference(
                bang, cursor, markdown[label + 1 : closing], markdown[lo:hi]
            )
