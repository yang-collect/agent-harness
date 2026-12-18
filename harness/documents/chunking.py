"""以 Markdown 码点区间实现切块、策略选择及模型长度限制。"""

import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from itertools import pairwise

from .markdown_links import link_ranges
from .types import Chunk, PipelineError, SplitTrace

_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_HEADING = re.compile(r"^(#{1,6})[ \t]+\S")
_STRUCTURE = {
    "number": re.compile(
        r"^(?:\d+(?:\.\d+){1,3}\.?|(?:\d+|[IVXLCDM]+)\.)[ \t]+\S", re.IGNORECASE
    ),
    "chapter": re.compile(
        r"^(?:第\s*[零〇一二三四五六七八九十百千万两\d]+\s*[章节節部分篇]|(?:Chapter|Section|Part|Kapitel|Abschnitt|Teil)[ \t]+(?:\d+|[IVXLCDM]+)\b)",
        re.IGNORECASE,
    ),
    "uppercase": re.compile(r"^[A-Z][A-Z -]{3,80}:?$"),
    "rule": re.compile(r"^([-*=_])\1{2,}$"),
    "footer": re.compile(
        r"^(?:(?:Page|Seite)\s+\d+\s+(?:of|von)\s+\d+|页码\s*\d+)\s*$", re.IGNORECASE
    ),
}
_INLINE = re.compile(r"(?<!`)(`+)(?!`)[^\n]+?(?<!`)\1(?!`)|\$\$[\s\S]*?\$\$")
_ROW = re.compile(r"(?<!\\)\|")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_OVERLAP_BOUNDARIES = (
    re.compile(r"\n\n+"),
    re.compile(r"\n"),
    re.compile(r"[。！？.!?]+[ \t]*"),
)


def _fence_end(marker: re.Match, opening: str) -> bool:
    return (
        marker[1][0] == opening[0]
        and len(marker[1]) >= len(opening)
        and not marker[2].strip()
    )


def code_spans(markdown: str) -> Iterator[tuple[int, int]]:
    opening = ""
    start = 0
    for line in re.finditer(r"[^\n]+(?:\n|$)", markdown):
        marker = _FENCE.match(line[0].rstrip("\n"))
        if marker and not opening:
            opening, start = marker[1], line.start()
        elif marker and _fence_end(marker, opening):
            yield start, line.end()
            opening = ""
        elif not opening:
            for match in _INLINE.finditer(line[0]):
                if match[1]:
                    yield line.start() + match.start(), line.start() + match.end()
    if opening:
        yield start, len(markdown)


class Structure:
    """预扫描标题、表格和受保护的区间，供切块策略共享。"""

    def __init__(self, markdown: str) -> None:
        self.markdown = markdown
        self.headings: list[tuple[int, int, str]] = []
        self.markers: list[tuple[int, str]] = []
        self.tables: list[tuple[int, int, int]] = []
        protected = [(m.start(), m.end()) for m in _INLINE.finditer(markdown)]
        protected.extend(link_ranges(markdown))
        lines = markdown.split("\n")
        self.line_count = len(lines) - int(len(lines) > 1 and lines[-1] == "")
        offset = 0
        fence = None
        table = None
        for i, line in enumerate(lines):
            end = min(offset + len(line) + 1, len(markdown))
            marker = _FENCE.match(line)
            if fence is not None:
                start, opening = fence
                if marker and _fence_end(marker, opening):
                    protected.append((start, end))
                    fence = None
            elif marker:
                fence = (offset, marker[1])
                table = None
            else:
                if heading := _HEADING.match(line):
                    self.headings.append((offset, len(heading[1]), line.strip()))
                for name, pattern in _STRUCTURE.items():
                    if pattern.match(line.strip()):
                        self.markers.append((offset, name))
                self.markers.extend(
                    (offset + m.start(), "page") for m in re.finditer(r"\f", line)
                )
                if table and i > table[0] and _ROW.search(line):
                    if i == table[0] + 1:
                        protected.append((table[1], end))
                        self.tables.append((table[1], end, end))
                    else:
                        protected.append((offset, end))
                        self.tables[-1] = (table[1], self.tables[-1][1], end)
                elif (
                    i + 1 < len(lines)
                    and _ROW.search(line)
                    and _TABLE_SEPARATOR.match(lines[i + 1])
                ):
                    table = (i, offset)
                else:
                    table = None
            offset = end
        if fence:
            protected.append((fence[0], len(markdown)))
        self.protected: list[tuple[int, int]] = []
        for start, end in sorted(protected):
            if self.protected and start < self.protected[-1][1]:
                previous = self.protected.pop()
                start, end = previous[0], max(previous[1], end)
            self.protected.append((start, end))
        self.starts = [start for start, _ in self.protected]
        self.table_headers = [header for _, header, _ in self.tables]
        self.markers.extend(
            (m.end(), "blank") for m in re.finditer(r"\n{3,}", markdown)
        )

    def inside_protected(self, point: int) -> bool:
        i = bisect_right(self.starts, point) - 1
        return i >= 0 and self.protected[i][0] < point < self.protected[i][1]

    def prefix(self, point: int) -> str:
        i = bisect_right(self.table_headers, point) - 1
        if i >= 0:
            start, header, end = self.tables[i]
            if point < end:
                return self.markdown[start:header]
        return ""


def _ordinary(
    text: str, start: int, end: int, size: int, separators: list[str]
) -> Iterator[tuple[int, int]]:
    if end - start <= size:
        if start < end:
            yield start, end
        return
    for i, separator in enumerate(separators):
        cut = text.find(separator, start, end)
        if cut == -1 or cut + len(separator) == end:
            continue
        while cut >= 0:
            boundary = cut + len(separator)
            yield from _ordinary(text, start, boundary, size, separators[i + 1 :])
            start = boundary
            cut = text.find(separator, start, end)
        yield from _ordinary(text, start, end, size, separators[i + 1 :])
        return
    yield from _hard_split(text, start, end, size)


def _hard_split(
    text: str, start: int, end: int, size: int
) -> Iterator[tuple[int, int]]:
    while end - start > size:
        ceiling = start + size
        cut = max(text.rfind("\n", start, ceiling), text.rfind(" ", start, ceiling)) + 1
        if cut <= start:
            cut = ceiling
        yield start, cut
        start = cut
    if start < end:
        yield start, end


def _overlap_start(
    structure: Structure,
    start: int,
    end: int,
    following_end: int,
    size: int,
    overlap: int,
) -> int:
    if not overlap:
        return end
    lower = max(start + 1, end - overlap, following_end - size)
    for pattern in _OVERLAP_BOUNDARIES:
        for boundary in pattern.finditer(
            structure.markdown, max(start, lower - 3), end
        ):
            point = boundary.end()
            if (
                lower <= point < end
                and not structure.inside_protected(point)
                and structure.markdown[point:end].strip()
            ):
                return point
    return end


def _recursive(
    structure: Structure,
    start: int,
    end: int,
    size: int,
    overlap: int,
    separators: list[str],
) -> list[Chunk]:
    text = structure.markdown

    def units():
        cursor = start
        first = max(0, bisect_right(structure.starts, start) - 1)
        for i in range(first, len(structure.protected)):
            lo, hi = structure.protected[i]
            if hi <= start:
                continue
            if lo >= end:
                break
            lo, hi = max(lo, start), min(hi, end)
            yield from _ordinary(text, cursor, lo, size, separators)
            # 尽量整段保留链接、代码和表格行，特长区间仍需强制拆分。
            if hi - lo > 7500:
                yield from _hard_split(text, lo, hi, 7500)
            else:
                yield lo, hi
            cursor = hi
        yield from _ordinary(text, cursor, end, size, separators)

    chunks = []
    chunk_start = chunk_end = start
    for lo, hi in units():
        if chunk_end > chunk_start and hi - chunk_start > size:
            chunks.append(
                Chunk(
                    (chunk_start, chunk_end),
                    context_prefix=structure.prefix(chunk_start),
                )
            )
            chunk_start = _overlap_start(
                structure, chunk_start, chunk_end, hi, size, overlap
            )
        chunk_end = hi
        if hi - lo > size:
            chunks.append(Chunk((lo, hi), context_prefix=structure.prefix(lo)))
            chunk_start = hi
    if chunk_end > chunk_start:
        chunks.append(
            Chunk(
                (chunk_start, chunk_end), context_prefix=structure.prefix(chunk_start)
            )
        )
    return chunks


def _heading(
    structure: Structure, size: int, overlap: int, separators: list[str]
) -> list[Chunk]:
    counts = Counter(level for _, level, _ in structure.headings)
    main = next(
        (level for level in sorted(counts) if counts[level] >= 3),
        max(counts, default=0),
    )
    path: list[tuple[int, str]] = []
    paths = {}
    for offset, level, title in structure.headings:
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        paths[offset] = tuple(title for _, title in path)
    points = sorted(
        {0, len(structure.markdown)}
        | {
            offset
            for offset, level, _ in structure.headings
            if level <= main and not structure.inside_protected(offset)
        }
    )
    if len(points) <= 2:
        return _recursive(
            structure, 0, len(structure.markdown), size, overlap, separators
        )
    headings = list(paths)
    chunks: list[Chunk] = []
    for start, end in pairwise(points):
        for chunk in _recursive(structure, start, end, size, overlap, separators):
            index = bisect_right(headings, chunk.span[0]) - 1
            chunk.heading_path = paths[headings[index]] if index >= 0 else ()
            if chunks:
                previous = chunks[-1]
                prefix = []
                for first, second in zip(previous.heading_path, chunk.heading_path):
                    if first != second:
                        break
                    prefix.append(first)
                if (
                    prefix
                    and previous.span[1] == chunk.span[0]
                    and previous.span[1] - previous.span[0] < max(200, size // 2)
                    and chunk.span[1] - previous.span[0] <= size
                ):
                    chunks[-1] = replace(
                        previous,
                        span=(previous.span[0], chunk.span[1]),
                        heading_path=tuple(prefix),
                    )
                    continue
            chunks.append(chunk)
    return chunks


def _heuristic(
    structure: Structure, size: int, overlap: int, separators: list[str]
) -> list[Chunk]:
    points = sorted(
        {0, len(structure.markdown)}
        | {
            point
            for point, _ in structure.markers
            if not structure.inside_protected(point)
        }
    )
    if len(points) <= 2:
        return _recursive(
            structure, 0, len(structure.markdown), size, overlap, separators
        )
    chunks = []
    start = points[0]
    for lo, hi in pairwise(points):
        if hi - lo > size:
            if start < lo:
                chunks.append(
                    Chunk((start, lo), context_prefix=structure.prefix(start))
                )
            chunks.extend(_recursive(structure, lo, hi, size, overlap, separators))
            start = hi
        elif lo - start >= max(50, size // 4) and hi - start > size:
            chunks.append(Chunk((start, lo), context_prefix=structure.prefix(start)))
            start = _overlap_start(structure, start, lo, hi, size, overlap)
    if start < points[-1]:
        chunks.append(
            Chunk((start, points[-1]), context_prefix=structure.prefix(start))
        )
    return chunks


def _candidates(structure: Structure, strategy: str) -> list[str]:
    if strategy != "auto":
        return [strategy, "recursive"] if strategy != "recursive" else ["recursive"]
    result = []
    if (
        len(structure.headings) >= 3
        and len(structure.headings) / structure.line_count > 0.005
    ):
        result.append("heading")
    types = [kind for _, kind in structure.markers if kind not in {"footer", "blank"}]
    if "page" in types or "chapter" in types or len(types) >= 5:
        result.append("heuristic")
    return [*result, "recursive"]


def _rejection(length: int, size: int, chunks: list[Chunk]) -> str | None:
    lengths = [chunk.span[1] - chunk.span[0] for chunk in chunks]
    if not lengths:
        return "empty"
    if length > 2 * size and len(lengths) == 1:
        return "long_document_single_chunk"
    if sum(n < 50 for n in lengths[:-1]) > max(2, len(lengths) // 4):
        return "too_many_short_chunks"
    if length > size and max(lengths) < size // 4:
        return "chunks_too_short"
    if max(lengths) > 2 * size:
        return "chunk_too_long"
    return None


def split(
    markdown: str, config: dict, size: int, overlap: int
) -> tuple[list[Chunk], SplitTrace]:
    return _split(Structure(markdown), config, size, overlap)


def _split(
    structure: Structure, config: dict, size: int, overlap: int
) -> tuple[list[Chunk], SplitTrace]:
    markdown = structure.markdown
    trace = SplitTrace(_candidates(structure, config["strategy"]))
    overlap = min(overlap, size // 2)
    separators = config["separators"]
    for candidate in trace.candidates:
        if candidate == "recursive":
            chunks = _recursive(structure, 0, len(markdown), size, overlap, separators)
        else:
            chunks = {"heading": _heading, "heuristic": _heuristic}[candidate](
                structure, size, overlap, separators
            )
        chunks = [chunk for chunk in chunks if markdown[slice(*chunk.span)].strip()]
        reason = _rejection(len(markdown), size, chunks)
        if candidate == "recursive" or reason is None:
            trace.selected = candidate
            return chunks, trace
        trace.rejected[candidate] = reason
    raise AssertionError("Recursive strategy must be available")


def make_chunks(markdown: str, config: dict) -> tuple[list[Chunk], list[SplitTrace]]:
    """生成正文及可选父块，所有区间统一使用整篇 Markdown 的下标。"""
    if config["mode"] == "flat":
        chunks, trace = split(markdown, config, config["size"], config["overlap"])
        return chunks, [trace]
    structure = Structure(markdown)
    parents, trace = _split(structure, config, config["parent_size"], config["overlap"])
    traces = [trace]
    chunks = []
    child_size = config["child_size"]
    for parent in parents:
        children, trace = split(
            markdown[slice(*parent.span)], config, child_size, child_size // 5
        )
        traces.append(trace)
        parent_index = None
        # 子块与候选父块完全重合时，复用子块作为唯一正文块。
        if len(children) != 1 or children[0].span != (
            0,
            parent.span[1] - parent.span[0],
        ):
            parent_index = len(chunks)
            chunks.append(replace(parent, kind="parent"))
        for child in children:
            overlap = max(
                (
                    n
                    for n in range(
                        1, min(len(parent.heading_path), len(child.heading_path)) + 1
                    )
                    if parent.heading_path[-n:] == child.heading_path[:n]
                ),
                default=0,
            )
            chunks.append(
                replace(
                    child,
                    parent=parent_index,
                    span=tuple(parent.span[0] + point for point in child.span),
                    heading_path=parent.heading_path + child.heading_path[overlap:],
                    context_prefix=child.context_prefix
                    or structure.prefix(parent.span[0] + child.span[0]),
                )
            )
    return chunks, traces


def index_text(title: str, headings: tuple[str, ...], prefix: str, body: str) -> str:
    return (
        (title.strip() + "\n" if title.strip() else "")
        + ("\n".join(headings) + "\n\n" if headings else "")
        + prefix
        + body
    )


def fit_chunk(
    markdown: str, chunk: Chunk, title: str, fits: Callable[[str], bool]
) -> list[tuple[Chunk, str]]:
    body = markdown[slice(*chunk.span)]
    # 展示用的路径和表头留在 Chunk 中。预算裁剪仅影响索引请求。
    for headings, prefix, label in (
        (chunk.heading_path, chunk.context_prefix, title),
        (chunk.heading_path, "", title),
        ((), "", title),
        ((), "", ""),
    ):
        text = index_text(label, headings, prefix, body)
        if fits(text):
            return [(chunk, text)]

    start, end = chunk.span
    result = []
    # 上下文全部裁掉后仍超限，按预算寻找能容纳的正文前缀。
    while start < end:
        if fits(markdown[start:end]):
            cut = end
        else:
            low, high = start, end
            while low + 1 < high:
                middle = (low + high) // 2
                if fits(markdown[start:middle]):
                    low = middle
                else:
                    high = middle
            if low == start:
                raise PipelineError(
                    "index_input_limit", "One code point exceeds the index input limit"
                )
            cut = low
            for separator in ("\n\n", "\n", " "):
                boundary = markdown.rfind(separator, start, low)
                if boundary >= start and fits(
                    markdown[start : boundary + len(separator)]
                ):
                    cut = boundary + len(separator)
                    break
        piece = markdown[start:cut]
        if piece.strip():
            result.append((replace(chunk, span=(start, cut)), piece))
        start = cut
    return result
