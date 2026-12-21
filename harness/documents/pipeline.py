"""文档提交、版本管理与范围受限的检索入口。"""

import json
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from hashlib import sha256
from itertools import batched
from urllib.parse import urlsplit
from uuid import uuid4

from sqlalchemy import Integer, and_, case, cast, func, literal, select, union_all
from sqlalchemy.dialects.postgresql import JSONB

from .config import effective_config
from .fetch import Download, RemoteFetcher
from .index import PostgresIndex, visible_index_entries
from .parsing import builtin_parsers, canonical_format
from .reading_order import chunks_with_assets, reading_order
from .schema import (
    assets,
    attempts,
    chunks,
    documents,
    generations,
    requests,
    sources,
    task_outputs,
    tasks,
)
from .store import Store
from .types import (
    Adapters,
    Asset,
    AttachmentText,
    Index,
    Parser,
    PipelineError,
    Scope,
    Source,
    dump,
    scope_key,
)
from .worker import Worker
from .workflow import DocumentWorkflow

_DEFAULT_INDEX = object()
# 外部索引候选的事务外收集上限:候选按相关性降序,超出部分命中概率低;
# 放弃无限早停,换取本地只读快照不被外部索引的延迟长期占用。
_SEARCH_CANDIDATE_LIMIT = 1000
# PostgreSQL 的 btrim 默认只裁空格。这里使用 Python str.strip() 的空白字符集。
_TEXT_WHITESPACE = (
    "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000"
)


def _read_chunk(row) -> dict:
    """把块的数据库行整理为对外字典：合并 span、反序列化 JSON 列并剔除任务归属字段。"""
    chunk = dict(row)
    start, end = chunk.pop("span_start"), chunk.pop("span_end")
    chunk["span"] = [start, end] if start is not None else None
    chunk["heading_path"] = json.loads(chunk["heading_path"])
    chunk["evidence"] = json.loads(chunk["evidence"])
    chunk["index_ready"] = bool(chunk["index_ready"])
    chunk.pop("task_key", None)
    chunk.pop("lease_epoch", None)
    return chunk


def _resolve_parser(
    fmt: str,
    config: dict,
    parsers: Mapping[tuple[str, str], Parser],
    defaults: Mapping[str, Parser],
) -> Parser:
    """按配置的 parser_rules 匹配格式对应的解析器，无命中时回退默认表。

    规则未指定版本且与默认解析器同名时直接复用默认项；规则命中但
    找不到支持该格式的解析器抛 invalid_config，完全没有命中且默认
    表也没有该格式抛 unsupported_format。
    """
    for rule in config["parser_rules"]:
        if canonical_format(rule["format"]) != fmt:
            continue
        default = defaults.get(fmt)
        if rule.get("version") is None and default and default.name == rule["parser"]:
            return default
        parser = (
            parsers.get((rule["parser"], rule["version"]))
            if rule.get("version")
            else next(
                (
                    p
                    for (name, _), p in parsers.items()
                    if name == rule["parser"]
                    and fmt in map(canonical_format, p.formats)
                ),
                None,
            )
        )
        if parser is None or fmt not in map(canonical_format, parser.formats):
            raise PipelineError(
                "invalid_config",
                "Configured parser is unavailable",
                stage="parsing",
            )
        return parser
    if fmt not in defaults:
        raise PipelineError(
            "unsupported_format",
            f"Unsupported document format: {fmt}",
            stage="parsing",
        )
    return defaults[fmt]


def _parser_selection(
    fmt: str,
    config: dict,
    *,
    parsers: Mapping[tuple[str, str], Parser],
    defaults: Mapping[str, Parser],
) -> dict:
    """解析器选择的包装：失败不抛错，而是返回携带 error 的字典。"""
    try:
        parser = _resolve_parser(fmt, config, parsers, defaults)
    except PipelineError as error:
        return {"error": error.as_dict()}
    return {"name": parser.name, "version": parser.version}


class DocumentPipeline:
    """连接文档存储与适配器，提供提交、读写版本和驱动 worker 的入口。"""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "harness_documents",
        # 哨兵默认值区分三态:缺省用内置 Postgres 索引,显式 None 禁用索引,
        # 其余为外部索引实现;两种索引的读快照策略不同。
        index: Index | None | object = _DEFAULT_INDEX,
        parsers: Iterable[Parser] = (),
        adapters: Adapters | None = None,
        fetch: Callable[[str], Download] | None = None,
        allowed_hosts: set[str] | None = None,
        knowledge_config: Mapping[Scope, dict] | None = None,
        # 默认与 deploy/documents/ocr/paddle_service.py 的请求体上限同源;
        # OCR 服务以 HARNESS_DOCUMENT_MAX_SOURCE_BYTES 对齐,调整时两侧同步。
        max_source_bytes: int = 25 * 1024 * 1024,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """组装存储、索引、解析器表、适配器与 worker，构成完整流水线。

        index 参数支持三态：缺省用内置 Postgres 索引，显式 None 禁用
        索引，其余为外部索引实现；解析器按名称与版本注册，同键以先
        注册者优先，标记为 default 的解析器按其支持的格式建立默认
        映射。
        """
        if type(max_source_bytes) is not int or max_source_bytes <= 0:
            raise ValueError("max_source_bytes must be a positive integer")
        self.store = Store(dsn, schema)
        self._default_index = (
            PostgresIndex(self.store) if index is _DEFAULT_INDEX else None
        )
        self.index = self._default_index if index is _DEFAULT_INDEX else index
        registered = [*parsers, *builtin_parsers()]
        self.parsers = {}
        for parser in registered:
            self.parsers.setdefault((parser.name, parser.version), parser)
        self.default_parsers = {}
        for parser in self.parsers.values():
            if parser.default:
                for name in parser.formats:
                    self.default_parsers.setdefault(canonical_format(name), parser)
        self.adapters = adapters or Adapters()
        self.max_source_bytes = max_source_bytes
        self.fetch = fetch or RemoteFetcher(allowed_hosts or set(), max_source_bytes)
        self.knowledge_config = knowledge_config or {}
        self._parser_selection = partial(
            _parser_selection, parsers=self.parsers, defaults=self.default_parsers
        )
        self.workflow = DocumentWorkflow(self.store, clock=clock)
        self.worker = Worker(
            workflow=self.workflow,
            store=self.store,
            index=self.index,
            adapters=self.adapters,
            parsers=self.parsers,
            select_parser=self._parser_selection,
            fetch=self.fetch,
            max_source_bytes=self.max_source_bytes,
        )

    def close(self) -> None:
        """关闭底层存储的连接池。"""
        self.store.close()

    def _source_input(
        self, source: Source
    ) -> tuple[bytes | None, str | None, str | None, str | None]:
        """校验提交来源，拆出内容字节、格式、内容哈希与外部标识。

        external 来源必须携带 connector_id 与 external_id，连接器字段
        不允许出现在本地来源上；远程来源要求合法的 HTTP(S) URL 且不得
        携带内联数据；本地内容编码为 UTF-8 字节并做大小上限校验。
        远程来源返回的内容字节与哈希为 None。
        """
        external = None
        if source.kind == "external":
            if not source.connector_id or not source.external_id:
                raise PipelineError(
                    "invalid_source",
                    "External sources require connector_id and external_id",
                )
            external = dump([source.connector_id, source.external_id])
        elif source.connector_id is not None or source.external_id is not None:
            raise PipelineError(
                "invalid_source", "Connector fields require an external source"
            )
        if source.kind in {"file_url", "web_url"}:
            try:
                parts = urlsplit(source.url or "")
                valid = (
                    parts.scheme in {"http", "https"}
                    and parts.hostname
                    and parts.username is None
                )
            except ValueError:
                valid = False
            if not valid or source.data is not None:
                raise PipelineError(
                    "invalid_url", "Remote sources require an HTTP(S) URL"
                )
            fmt = (
                "html"
                if source.kind == "web_url"
                else canonical_format(source.format)
                if source.format
                else None
            )
            return None, fmt, None, external
        if (
            source.kind not in {"manual", "upload", "external"}
            or source.url is not None
        ):
            raise PipelineError("invalid_source", "Invalid local source")
        fmt = "md" if source.kind == "manual" else canonical_format(source.format or "")
        if (
            source.kind == "manual"
            and source.format
            and canonical_format(source.format) != "md"
        ):
            raise PipelineError("invalid_source", "Manual content uses Markdown")
        if not isinstance(source.data, (str, bytes)):
            raise PipelineError("invalid_source", "Source content is required")
        if isinstance(source.data, str):
            if len(source.data) > self.max_source_bytes:
                raise PipelineError("source_too_large", "Source exceeds the byte limit")
            try:
                raw = source.data.encode("utf-8")
            except UnicodeError as error:
                raise PipelineError(
                    "invalid_source", "Source is not valid Unicode"
                ) from error
        else:
            raw = source.data
        if len(raw) > self.max_source_bytes:
            raise PipelineError("source_too_large", "Source exceeds the byte limit")
        return raw, fmt, sha256(raw).hexdigest(), external

    @staticmethod
    def _document(conn, scope: Scope, document_id: str, *, lock: bool = False):
        """按范围读取文档行，可按需加行锁，未找到时抛 not_found。"""
        query = select(documents).where(
            documents.c.scope == scope_key(scope), documents.c.id == document_id
        )
        if lock:
            query = query.with_for_update()
        row = conn.execute(query).mappings().one_or_none()
        if row is None:
            raise PipelineError("not_found", "Document not found")
        return row

    @staticmethod
    def _request(conn, scope: Scope, key: str, fingerprint: dict):
        """校验请求键并做幂等判定，返回请求哈希与可重放的既有结果。

        键必须为非空且不含空字符的字符串；指纹序列化后的哈希与既有
        记录不一致抛 request_conflict，一致则返回首次提交的处理结果。
        """
        if not isinstance(key, str) or not key.strip() or "\x00" in key:
            raise PipelineError(
                "invalid_request_key", "A non-empty request key is required"
            )
        try:
            digest = sha256(dump(fingerprint).encode()).hexdigest()
        except (TypeError, ValueError) as error:
            raise PipelineError(
                "invalid_config", "Request fields must be valid JSON"
            ) from error
        row = (
            conn.execute(
                select(requests).where(
                    requests.c.scope == scope_key(scope), requests.c.key == key
                )
            )
            .mappings()
            .one_or_none()
        )
        if row and row["request_hash"] != digest:
            raise PipelineError(
                "request_conflict",
                "Request key is already used for a different request",
            )
        return digest, DocumentPipeline._submission(row) if row else None

    @staticmethod
    def _submission(row) -> dict:
        """从请求行提取文档、轮次与状态，构造可重放的提交结果。"""
        return {name: row[name] for name in ("document_id", "attempt_id", "status")}

    def submit(
        self,
        scope: Scope,
        source: Source,
        title: str,
        overrides: dict | None = None,
        *,
        request_key: str,
    ) -> dict:
        """登记提交请求，保存本地原件或远程来源，并返回处理轮次。

        同内容(哈希、格式与解析配置一致)的重复提交复用既有轮次:
        幂等语义以首次提交为准,重复提交携带的新标题不生效;
        需要更换解析配置时使用 reprocess。
        """
        raw, fmt, content_hash, external = self._source_input(source)
        fingerprint = {
            "op": "submit",
            "kind": source.kind,
            "format": fmt,
            "url": source.url,
            "content_hash": content_hash,
            "external": external,
            "title": title,
            "overrides": overrides if overrides is not None else {},
        }
        if not isinstance(title, str) or "\x00" in title:
            raise PipelineError("invalid_title", "Title must be a string")
        with self.store.transaction() as conn:
            # 先锁范围，再重放幂等记录或锁定待复用的文档。
            self.store.lock_scope(conn, scope_key(scope))
            digest, replay = self._request(conn, scope, request_key, fingerprint)
            if replay:
                return replay
            config = effective_config(self.knowledge_config.get(scope), overrides)
            resolved = None
            if raw is not None:
                resolved = self._parser_selection(fmt, config)
                if "error" in resolved and fmt not in self.default_parsers:
                    raise PipelineError(
                        "unsupported_format", f"Unsupported document format: {fmt}"
                    )
            existing = self._candidate_document(
                conn, scope, source, fmt, content_hash, external
            )
            if (
                existing
                and existing["content_hash"] == content_hash
                and existing["format"] == fmt
            ):
                result = self._reuse_or_new_attempt(
                    conn, existing, title, config, resolved
                )
            else:
                result = self._register_new_revision(
                    conn,
                    scope,
                    existing,
                    source,
                    title,
                    fmt,
                    raw,
                    content_hash,
                    external,
                    config,
                    resolved,
                )
            conn.execute(
                requests.insert().values(
                    scope=scope_key(scope),
                    key=request_key,
                    request_hash=digest,
                    **result,
                )
            )
            return result

    @staticmethod
    def _candidate_document(
        conn,
        scope: Scope,
        source: Source,
        fmt: str,
        content_hash: str,
        external: str | None,
    ) -> dict | None:
        """查找候选文档并锁定其当前轮次;外部同步按来源身份,上传按内容摘要。"""
        skey = scope_key(scope)
        candidate = None
        if external:
            candidate = conn.scalar(
                select(documents.c.id).where(
                    documents.c.scope == skey, documents.c.external_key == external
                )
            )
        elif source.kind == "upload":
            candidate = conn.scalar(
                select(documents.c.id)
                .join(
                    sources,
                    and_(
                        sources.c.document_id == documents.c.id,
                        sources.c.revision == documents.c.latest_source_revision,
                    ),
                )
                .where(
                    documents.c.scope == skey,
                    documents.c.external_key.is_(None),
                    sources.c.kind == "upload",
                    sources.c.format == fmt,
                    sources.c.content_hash == content_hash,
                )
                .order_by(documents.c.id)
                .limit(1)
            )
        existing = None
        if candidate is not None:
            existing = dict(DocumentPipeline._document(conn, scope, candidate, lock=True))
            existing.update(
                conn.execute(
                    select(
                        attempts.c.status,
                        attempts.c.effective_config,
                        attempts.c.resolved_parser,
                        sources.c.content_hash,
                        sources.c.format,
                    )
                    .join(
                        sources,
                        and_(
                            sources.c.document_id == attempts.c.document_id,
                            sources.c.revision == attempts.c.source_revision,
                        ),
                    )
                    .where(attempts.c.id == existing["current_attempt"])
                )
                .mappings()
                .one()
            )
        return existing

    def _reuse_or_new_attempt(
        self, conn, existing: dict, title: str, config, resolved
    ) -> dict:
        """同内容重复提交:轮次健康且配置未变则原样复用(标题以首次为准),
        否则更新标题并在同 revision 上起新轮次。"""
        document_id = existing["id"]
        revision = existing["latest_source_revision"]
        if (
            existing["status"] not in {"failed", "cancelled"}
            and existing["effective_config"] == dump(config)
            and existing["resolved_parser"] == dump(resolved)
        ):
            return {
                "document_id": document_id,
                "attempt_id": existing["current_attempt"],
                "status": existing["status"],
            }
        conn.execute(
            documents.update()
            .where(documents.c.id == document_id)
            .values(title=title)
        )
        return self.workflow.new_attempt(
            conn,
            document_id,
            existing["current_attempt"],
            revision,
            config,
            resolved,
        )

    def _register_new_revision(
        self,
        conn,
        scope: Scope,
        existing: dict | None,
        source: Source,
        title: str,
        fmt: str,
        raw: bytes | None,
        content_hash: str,
        external: str | None,
        config,
        resolved,
    ) -> dict:
        """无候选或内容已变化:登记/更新文档与来源 revision,并起新轮次。"""
        document_id = existing["id"] if existing else uuid4().hex
        if existing:
            conn.execute(
                documents.update()
                .where(documents.c.id == document_id)
                .values(title=title)
            )
        else:
            conn.execute(
                documents.insert().values(
                    id=document_id,
                    scope=scope_key(scope),
                    title=title,
                    external_key=external,
                )
            )
        revision = None
        if raw is not None:
            revision = (
                existing["latest_source_revision"] if existing else 0
            ) + 1
            conn.execute(
                sources.insert().values(
                    document_id=document_id,
                    revision=revision,
                    kind=source.kind,
                    format=fmt,
                    data=raw,
                    content_hash=content_hash,
                )
            )
        remote = (
            {"kind": source.kind, "url": source.url, "format": fmt}
            if revision is None
            else None
        )
        return self.workflow.new_attempt(
            conn,
            document_id,
            existing["current_attempt"] if existing else None,
            revision,
            config,
            resolved,
            remote,
        )

    def reprocess(
        self,
        scope: Scope,
        document_id: str,
        overrides: dict | None = None,
        *,
        request_key: str,
    ) -> dict:
        """以当前轮次的原件或待下载 URL 为输入，重新解析配置并起新轮次。"""
        with self.store.transaction() as conn:
            self.store.lock_scope(conn, scope_key(scope))
            document = self._document(conn, scope, document_id, lock=True)
            digest, replay = self._request(
                conn,
                scope,
                request_key,
                {
                    "op": "reprocess",
                    "document_id": document_id,
                    "overrides": overrides if overrides is not None else {},
                },
            )
            if replay:
                return replay
            config = effective_config(self.knowledge_config.get(scope), overrides)
            previous = (
                conn.execute(
                    select(attempts).where(attempts.c.id == document["current_attempt"])
                )
                .mappings()
                .one()
            )
            fmt = conn.scalar(
                select(sources.c.format).where(
                    sources.c.document_id == document_id,
                    sources.c.revision == previous["source_revision"],
                )
            )
            result = self.workflow.new_attempt(
                conn,
                document_id,
                previous["id"],
                previous["source_revision"],
                config,
                self._parser_selection(fmt, config) if fmt is not None else None,
                json.loads(previous["remote_source"] or "null"),
            )
            conn.execute(
                requests.insert().values(
                    scope=scope_key(scope),
                    key=request_key,
                    request_hash=digest,
                    **result,
                )
            )
            return result

    def cancel(self, scope: Scope, document_id: str, attempt_id: str) -> dict:
        """锁定文档后取消指定轮次的在途任务。"""
        with self.store.transaction() as conn:
            document = self._document(conn, scope, document_id, lock=True)
            return self.workflow.cancel_attempt(conn, document, attempt_id)

    def set_enabled(self, scope: Scope, document_id: str, enabled: bool) -> None:
        """锁定文档后更新其是否可被检索的开关。"""
        with self.store.transaction() as conn:
            self._document(conn, scope, document_id, lock=True)
            conn.execute(
                documents.update()
                .where(documents.c.id == document_id)
                .values(enabled=enabled)
            )

    def list_documents(
        self, scope: Scope, limit: int = 25, offset: int = 0
    ) -> list[dict]:
        """按当前轮次更新时间列出范围内的文档。"""
        with self.store.transaction(write=False) as conn:
            rows = conn.execute(
                select(
                    documents.c.id.label("document_id"),
                    documents.c.title,
                    attempts.c.status,
                    attempts.c.stage,
                )
                .join(attempts, attempts.c.id == documents.c.current_attempt)
                .where(documents.c.scope == scope_key(scope))
                .order_by(attempts.c.updated_at.desc(), documents.c.id)
                .limit(limit)
                .offset(offset)
            ).mappings()
            return [dict(row) for row in rows]

    def get_status(self, scope: Scope, document_id: str) -> dict:
        """读取当前轮次进度和活动版本的搜索状态，两者可来自不同轮次。"""
        with self.store.transaction(write=False) as conn:
            document = self._document(conn, scope, document_id)
            attempt_id = document["current_attempt"]
            attempt = (
                conn.execute(select(attempts).where(attempts.c.id == attempt_id))
                .mappings()
                .one()
            )
            ready = conn.scalar(
                select(generations.c.index_ready).where(
                    generations.c.id == document["active_generation"]
                )
            )
            # 计数走 SQL 聚合;错误明细仍需取行,但只拉 error 非空的那部分。
            kind = func.split_part(tasks.c.key, "/", 1).label("kind")
            counts: dict[str, dict[str, int]] = {}
            for kind_name, state, total in conn.execute(
                select(kind, tasks.c.state, func.count())
                .where(tasks.c.attempt_id == attempt_id)
                .group_by(kind, tasks.c.state)
            ).all():
                counts.setdefault(kind_name, {})[state] = total
            errors = [
                {"task": task["key"], **json.loads(task["error"])}
                for task in conn.execute(
                    select(tasks.c.key, tasks.c.error)
                    .where(
                        tasks.c.attempt_id == attempt_id,
                        tasks.c.error.is_not(None),
                    )
                    .order_by(tasks.c.key)
                ).mappings()
                if task["key"].split("/", 1)[0] != "main"
            ]
            return {
                "title": document["title"],
                "attempt_id": attempt_id,
                "status": attempt["status"],
                "searchable": bool(document["enabled"] and ready),
                "active_generation": document["active_generation"],
                "stage": attempt["stage"],
                "error": json.loads(attempt["error"] or "null"),
                "task_counts": counts,
                "task_errors": errors,
            }

    def search(self, scope: Scope, query: str, k: int = 10) -> list[dict]:
        """在关系库中过滤索引候选，按块去重后取可见的前 k 个命中。

        外部索引的候选在只读事务之外先行收集并关闭:外部实现可能自开第二条
        连接(甚至指向别的库),逐批消费会让本地连接池的读快照被外部延迟
        长期占用,并发搜索直接触发 PoolTimeout。收集有候选上限,放弃无限
        早停,换取快照只在可见性映射的短事务内存活。
        """
        if k <= 0 or not query.strip() or self.index is None:
            return []
        if self._default_index is not None and self.index is self._default_index:
            with self.store.transaction(write=False) as conn:
                return self._default_index.search(conn, scope, query, k)
        limit = max(_SEARCH_CANDIDATE_LIMIT, k)
        collected: list[tuple[str, float]] = []
        candidates = iter(self.index.candidates(scope, query))
        try:
            for batch in batched(candidates, 100):
                collected.extend(batch)
                if len(collected) >= limit:
                    break
        finally:
            if close := getattr(candidates, "close", None):
                close()
        if not collected:
            return []
        hits: dict[str, dict] = {}
        with self.store.transaction(write=False) as conn:
            rows = visible_index_entries(conn, scope, [entry_id for entry_id, _ in collected])
            for entry_id, score in collected:
                if entry_id not in rows:
                    continue
                chunk_id, parent_id = rows[entry_id]
                hits.setdefault(
                    chunk_id,
                    {
                        "chunk_id": chunk_id,
                        "score": score,
                        "parent_id": parent_id,
                    },
                )
        return sorted(hits.values(), key=lambda hit: (-hit["score"], hit["chunk_id"]))[:k]

    @staticmethod
    def _visible_chunk(conn, scope, chunk_id):
        """读取范围内已发布版本中已提交的块，附带文档与原件版本信息。

        引用按块 ID 回读，块所属版本可能已被后续发布替换；块不可见时
        抛 not_found。
        """
        # 引用按块 ID 回读，块所属版本可能已被后续发布替换。
        row = (
            conn.execute(
                select(chunks, generations.c.document_id, generations.c.source_revision)
                .join_from(chunks, generations, generations.c.id == chunks.c.generation)
                .join(documents, documents.c.id == generations.c.document_id)
                .where(
                    chunks.c.id == chunk_id,
                    documents.c.scope == scope_key(scope),
                    generations.c.published_at.is_not(None),
                    chunks.c.committed_at.is_not(None),
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise PipelineError("not_found", "Chunk not found")
        return row

    def read_evidence(self, scope: Scope, chunk_id: str) -> dict:
        """返回块的正文、来源原件标识与去重后的定位点列表。"""
        with self.store.transaction(write=False) as conn:
            chunk = _read_chunk(self._visible_chunk(conn, scope, chunk_id))
            locators = [
                part["locator"] for part in chunk["evidence"] if part["locator"]
            ]
            locators = list({dump(locator): locator for locator in locators}.values())
            original = {
                "document_id": chunk["document_id"],
                "source_revision": chunk["source_revision"],
            }
            return {"chunk": chunk, "original": original, "locations": locators}

    def read_context(self, scope: Scope, chunk_ids: Iterable[str]) -> dict:
        """返回命中块和同版本的父块、相邻块，共享上下文按 ID 去重。

        关联块以一次 IN 查询取回,避免命中块与关联块的逐行往返。
        """
        with self.store.transaction(write=False) as conn:
            chunks = [
                self._visible_chunk(conn, scope, chunk_id)
                for chunk_id in dict.fromkeys(chunk_ids)
            ]
            related_ids = {
                related
                for chunk in chunks
                for field in ("parent_id", "previous_id", "next_id")
                if (related := chunk[field])
            }
            related = {}
            if related_ids:
                rows = conn.execute(
                    select(
                        chunks,
                        generations.c.document_id,
                        generations.c.source_revision,
                    )
                    .join_from(
                        chunks, generations, generations.c.id == chunks.c.generation
                    )
                    .join(documents, documents.c.id == generations.c.document_id)
                    .where(
                        chunks.c.id.in_(related_ids),
                        documents.c.scope == scope_key(scope),
                        generations.c.published_at.is_not(None),
                        chunks.c.committed_at.is_not(None),
                    )
                ).mappings()
                related = {row["id"]: dict(row) for row in rows}
            context = {}
            for chunk in chunks:
                for field in ("parent_id", "previous_id", "next_id"):
                    related_id = chunk[field]
                    if related_id and related_id not in context:
                        row = related.get(related_id)
                        if row is not None and row["generation"] == chunk["generation"]:
                            context[related_id] = _read_chunk(row)
            return {
                "chunks": [_read_chunk(chunk) for chunk in chunks],
                "context": context,
            }

    def read_original(self, scope: Scope, document_id: str, revision: int) -> dict:
        """读取文档指定 revision 的原始来源内容，不存在时抛 not_found。"""
        with self.store.transaction(write=False) as conn:
            self._document(conn, scope, document_id)
            source = (
                conn.execute(
                    select(
                        sources.c.kind,
                        sources.c.format,
                        sources.c.data,
                        sources.c.url,
                        sources.c.content_hash,
                    ).where(
                        sources.c.document_id == document_id,
                        sources.c.revision == revision,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if source is None:
                raise PipelineError("not_found", "Source revision not found")
            return dict(source)

    def read_asset(
        self, scope: Scope, document_id: str, generation: str, key: str
    ) -> Asset:
        """读取已发布版本中的资产并构造 Asset 返回，不存在时抛 not_found。"""
        with self.store.transaction(write=False) as conn:
            self._document(conn, scope, document_id)
            row = (
                conn.execute(
                    select(assets)
                    .join(generations)
                    .where(
                        generations.c.document_id == document_id,
                        generations.c.id == generation,
                        generations.c.published_at.is_not(None),
                        assets.c.key == key,
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise PipelineError("not_found", "Asset not found")
            return Asset(
                key,
                row["data"],
                row["media_type"],
                row["kind"],
                tuple(json.loads(row["location"])),
            )

    def read_generation(
        self,
        scope: Scope,
        document_id: str,
        generation: str | None = None,
    ) -> dict:
        """读取发布版本的正文、资源、块和任务产物。"""
        with self.store.transaction(write=False) as conn:
            result = self._read_version_content(conn, scope, document_id, generation)
            generation = result["generation"]
            result["chunks"] = [
                _read_chunk(chunk)
                for chunk in conn.execute(
                    select(chunks)
                    .where(
                        chunks.c.generation == generation,
                        chunks.c.committed_at.is_not(None),
                    )
                    .order_by(chunks.c.kind, chunks.c.seq)
                ).mappings()
            ]
            result["outputs"] = {
                output["task_key"]: json.loads(output["value"])
                for output in conn.execute(
                    select(task_outputs).where(task_outputs.c.generation == generation)
                ).mappings()
            }
            return result

    def read_preview(
        self, scope: Scope, document_id: str, generation: str | None = None
    ) -> dict:
        """读取工作台所需的 Markdown、资源和按原文排列的图片 OCR。"""
        with self.store.transaction(write=False) as conn:
            result = self._read_version_content(conn, scope, document_id, generation)
            result["image_ocr"] = list(
                conn.scalars(
                    self._image_ocr(result["generation"], chunks.c.body).order_by(
                        *reading_order()
                    )
                )
            )
            return result

    def read_attachment_text(
        self, scope: Scope, document_id: str, generation: str, *, max_chars: int
    ) -> AttachmentText:
        """在数据库中按字符截取固定版本的附件正文。"""
        if type(max_chars) is not int or max_chars < 0:
            raise ValueError("max_chars must be a non-negative integer")
        with self.store.transaction(write=False) as conn:
            row = self._published_version(
                conn,
                scope,
                document_id,
                generation,
                cast(generations.c.metadata, JSONB)["title"].astext.label("title"),
            )
            generation = row["id"]
            segments = union_all(
                select(
                    literal(0).label("position"),
                    func.btrim(generations.c.markdown, _TEXT_WHITESPACE).label("body"),
                ).where(generations.c.id == generation),
                self._image_ocr(
                    generation,
                    func.row_number().over(order_by=reading_order()),
                    func.btrim(chunks.c.body, _TEXT_WHITESPACE),
                ),
            ).subquery()
            # 前面的每段都计入分隔符，再扣掉第一段之前不存在的两个换行符。
            offset = func.coalesce(
                func.sum(func.char_length(segments.c.body) + 2).over(
                    order_by=segments.c.position,
                    rows=(None, -1),
                )
                - 2,
                0,
            )
            ordered = (
                select(segments.c.position, segments.c.body, offset.label("start"))
                .where(segments.c.body != "")
                .subquery()
            )
            body = case(
                (ordered.c.start == 0, ordered.c.body),
                else_=literal("\n\n").concat(ordered.c.body),
            )
            # 预算多留 1 个字符:取回后以 len(excerpt) > max_chars 判定是否截断。
            # 2**31-1 为 PostgreSQL int4 上限,防止超大 max_chars 溢出 left() 的长度参数。
            budget = max_chars + 1
            length = cast(func.least(budget - ordered.c.start, 2**31 - 1), Integer)
            parts = conn.scalars(
                select(func.left(body, length))
                .where(ordered.c.start < budget)
                .order_by(ordered.c.position)
            )
            excerpt = "".join(parts)
            return AttachmentText(
                row["title"] or "未命名文档",
                excerpt[:max_chars],
                len(excerpt) > max_chars,
            )

    @staticmethod
    def _published_version(conn, scope: Scope, document_id: str, generation, *fields):
        """读取已发布版本行，generation 为 None 时取文档当前活动版本。

        额外字段经 *fields 一并查出；版本不存在或未发布抛 not_found。
        """
        version = documents.c.active_generation if generation is None else generation
        row = (
            conn.execute(
                select(generations.c.id, *fields)
                .join(documents, documents.c.id == generations.c.document_id)
                .where(
                    documents.c.id == document_id,
                    documents.c.scope == scope_key(scope),
                    generations.c.id == version,
                    generations.c.published_at.is_not(None),
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise PipelineError("not_found", "Published generation not found")
        return row

    @staticmethod
    def _image_ocr(generation: str, *fields):
        """构造查询指定版本已提交 image_ocr 块的 SELECT，字段经 *fields 定制。"""
        return (
            select(*fields)
            .select_from(chunks_with_assets)
            .where(
                chunks.c.generation == generation,
                chunks.c.kind == "image_ocr",
                chunks.c.committed_at.is_not(None),
            )
        )

    def _read_version_content(self, conn, scope, document_id, generation):
        """读取发布版本的核心内容：Markdown、元数据与按序排列的资产清单。"""
        row = self._published_version(
            conn,
            scope,
            document_id,
            generation,
            generations.c.source_revision,
            generations.c.markdown,
            generations.c.metadata,
        )
        saved_assets = [
            {
                "key": asset["key"],
                "kind": asset["kind"],
                "media_type": asset["media_type"],
                "locations": json.loads(asset["location"]),
            }
            for asset in conn.execute(
                select(
                    assets.c.key,
                    assets.c.kind,
                    assets.c.media_type,
                    assets.c.location,
                )
                .where(assets.c.generation == row["id"])
                .order_by(assets.c.seq)
            ).mappings()
        ]
        return {
            "generation": row["id"],
            "source_revision": row["source_revision"],
            "markdown": row["markdown"],
            "metadata": json.loads(row["metadata"]),
            "assets": saved_assets,
        }

    def run_once(self, stage: str | None = None) -> bool:
        """处理一个到期任务，支持独立部署某个阶段的 worker。"""
        return self.worker.run_once(stage)
