"""文档流水线与适配器共用的数据结构。"""

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


class PipelineError(Exception):
    """供调用方识别错误码、供 worker 判定是否重试的流水线错误。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        stage: str = "submission",
    ) -> None:
        """记录错误码、消息、是否可重试与出错阶段。"""
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.stage = stage

    def as_dict(self, stage: str | None = None) -> dict:
        """转成可序列化字典，传入 stage 时覆盖默认出错阶段。"""
        return {
            "code": self.code,
            "message": str(self),
            "stage": stage or self.stage,
            "retryable": self.retryable,
        }


@dataclass(frozen=True)
class Scope:
    """租户与知识库共同划定的文档范围。"""

    tenant: str
    knowledge_base: str

    def __post_init__(self) -> None:
        """校验租户与知识库均为非空白字符串，否则抛出 invalid_scope。"""
        if not all(
            isinstance(value, str) and value.strip()
            for value in (self.tenant, self.knowledge_base)
        ):
            raise PipelineError(
                "invalid_scope", "Tenant and knowledge base are required"
            )


@dataclass(frozen=True)
class Source:
    """提交输入。本地来源携带内容，远程来源由 worker 下载。"""

    kind: Literal["manual", "upload", "external", "file_url", "web_url"]
    data: str | bytes | None = None
    format: str | None = None
    url: str | None = None
    connector_id: str | None = None
    external_id: str | None = None


@dataclass(frozen=True)
class Snapshot:
    """解析器读取的原件快照，revision 在同一文档内递增。"""

    revision: int
    kind: str
    format: str
    data: bytes
    url: str | None = None


@dataclass(frozen=True)
class AttachmentText:
    """指定发布版本的标题和按字符预算截取的正文。"""

    title: str
    text: str
    truncated: bool


@dataclass(frozen=True)
class SourceBlock:
    """将 Markdown 的半开码点区间 [start, end) 映射到原件定位。"""

    span: tuple[int, int]
    locator: dict


@dataclass(frozen=True)
class Asset:
    """可在多处出现的图片资源，location 记录各处原件定位。"""

    key: str
    data: bytes
    media_type: str
    kind: Literal["scanned_page", "image"] = "image"
    location: tuple[dict, ...] = ()
    references: tuple[str, ...] = ()


@dataclass(frozen=True)
class Parsed:
    """解析产物，source_blocks 的下标相对于此处的 markdown。"""

    markdown: str
    assets: tuple[Asset, ...] = ()
    source_blocks: tuple[SourceBlock, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Parser:
    """带版本的格式适配器，default 控制是否参与自动选择。"""

    name: str
    version: str
    formats: frozenset[str]
    read: Callable[[Snapshot], Parsed]
    default: bool = True


@dataclass(frozen=True)
class Observation:
    caption: str = ""
    text_kind: Literal["none", "short", "block"] | None = None
    data_visual: bool | None = None


@dataclass(frozen=True)
class OcrLine:
    """图片内的一行文字，region 为归一化的左、上、右、下坐标。"""

    text: str
    region: tuple[float, float, float, float]
    confidence: float | None = None


@dataclass
class Adapters:
    """图片和内容生成任务的可选回调，逐行 OCR 优先于纯文本 OCR。"""

    observe: Callable[[Asset], Observation] | None = None
    caption: Callable[[Asset], str] | None = None
    ocr: Callable[[Asset], str] | None = None
    summary: Callable[[list[dict]], Any] | None = None
    questions: Callable[[list[dict], int], Mapping[str, Sequence[str]]] | None = None
    graph: Callable[[dict], Any] | None = None
    wiki: Callable[[dict, list[dict]], Any] | None = None
    ocr_lines: Callable[[Asset], Sequence[OcrLine]] | None = None


@dataclass(frozen=True)
class IndexItem:
    """索引条目，多个条目可通过 chunk_id 指向同一个证据块。"""

    id: str
    scope: Scope
    document_id: str
    generation: str
    chunk_id: str
    text: str


class Index(Protocol):
    """替换索引时实现此接口，候选按分数降序、块 ID 升序输出。

    external_state 必须显式声明:True 表示索引在数据库之外维护可检索副本,
    退役清理走事务外删除加保留期重扫;False 表示与文档库同库,退役在
    同一事务内清理。默认实现 PostgresIndex 为 False。
    """

    max_tokens: int
    external_state: bool

    def count_tokens(self, text: str) -> int:
        """按实现方的口径统计文本 token 量，供提交前计量。"""
        ...
    def check_quota(self, scope: Scope, items: Sequence[IndexItem]) -> None:
        """检查这批条目是否超出实现方的配额，超额时抛错。"""
        ...
    def upsert(self, items: Sequence[IndexItem]) -> None:
        """把条目写入索引，条目已存在则更新其词项。"""
        ...
    def verify(self, ids: Sequence[str]) -> bool:
        """检查这些条目 ID 是否都已登记在索引中。"""
        ...
    def delete(self, ids: Sequence[str]) -> None:
        """按条目 ID 从索引中删除词项。"""
        ...
    def delete_generation(self, generation: str) -> None:
        """删除指定版本登记的全部索引条目。"""
        ...
    def candidates(self, scope: Scope, query: str) -> Iterable[tuple[str, float]]:
        """逐条返回条目 ID 与分数，同分时按其对应的块 ID 升序。

        实现可能在调用方事务之外自开连接(例如镜像库或独立检索服务),
        搜索层不会传入或要求复用本地事务连接;候选由搜索层一次性收集
        并关闭后,才开启本地只读事务做可见性映射。
        """


@dataclass
class Chunk:
    """切块中间结果，parent 指向分块列表中的父块位置。"""

    span: tuple[int, int]
    heading_path: tuple[str, ...] = ()
    context_prefix: str = ""
    kind: Literal["text", "parent"] = "text"
    parent: int | None = None


@dataclass
class SplitTrace:
    """记录候选策略、回退原因和最终采用的策略。"""

    candidates: list[str]
    rejected: dict[str, str] = field(default_factory=dict)
    selected: str = "recursive"


def dump(value) -> str:
    """跨事务复用的紧凑 JSON 序列化,供暂存状态与任务产物落库。"""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def scope_key(scope: Scope) -> str:
    """把范围序列化成 JSON 键，作为行数据按租户与知识库划分的依据。"""
    return dump([scope.tenant, scope.knowledge_base])
