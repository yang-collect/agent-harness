"""文档提交、版本管理与范围受限的检索入口。"""

import json
from collections.abc import Callable, Iterable, Mapping
from hashlib import sha256
from itertools import batched
from urllib.parse import urlsplit
from uuid import uuid4

from sqlalchemy import Double, and_, cast, extract, func, select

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
from .store import Store, dump, scope_key
from .types import Adapters, Asset, Index, Parser, PipelineError, Scope, Source
from .worker import Worker

_IN_FLIGHT = ("pending", "processing", "finalizing")
_DEFAULT_INDEX = object()


def _read_chunk(row) -> dict:
    chunk = dict(row)
    start, end = chunk.pop("span_start"), chunk.pop("span_end")
    chunk["span"] = [start, end] if start is not None else None
    chunk["heading_path"] = json.loads(chunk["heading_path"])
    chunk["evidence"] = json.loads(chunk["evidence"])
    chunk["index_ready"] = bool(chunk["index_ready"])
    chunk.pop("task_key", None)
    chunk.pop("lease_epoch", None)
    return chunk


class DocumentPipeline:
    """连接文档存储与适配器，提供提交、读写版本和驱动 worker 的入口。"""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str = "harness_documents",
        index: Index | None | object = _DEFAULT_INDEX,
        parsers: Iterable[Parser] = (),
        adapters: Adapters | None = None,
        fetch: Callable[[str], Download] | None = None,
        allowed_hosts: set[str] | None = None,
        knowledge_config: Mapping[Scope, dict] | None = None,
        max_source_bytes: int = 25 * 1024 * 1024,
        clock: Callable[[], float] | None = None,
    ) -> None:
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
        self.clock = clock
        self.worker = Worker(self)

    def _now(self, conn) -> float:
        if self.clock is not None:
            return self.clock()
        return conn.scalar(
            select(cast(extract("epoch", func.clock_timestamp()), Double))
        )

    def close(self) -> None:
        self.store.close()

    def _resolve_parser(self, fmt: str, config: dict) -> Parser:
        for rule in config["parser_rules"]:
            if canonical_format(rule["format"]) != fmt:
                continue
            default = self.default_parsers.get(fmt)
            if (
                rule.get("version") is None
                and default
                and default.name == rule["parser"]
            ):
                return default
            parser = (
                self.parsers.get((rule["parser"], rule["version"]))
                if rule.get("version")
                else next(
                    (
                        p
                        for (name, _), p in self.parsers.items()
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
        if fmt not in self.default_parsers:
            raise PipelineError(
                "unsupported_format",
                f"Unsupported document format: {fmt}",
                stage="parsing",
            )
        return self.default_parsers[fmt]

    def _parser_selection(self, fmt: str, config: dict) -> dict:
        try:
            parser = self._resolve_parser(fmt, config)
        except PipelineError as error:
            return {"error": error.as_dict()}
        return {"name": parser.name, "version": parser.version}

    def _source_input(
        self, source: Source
    ) -> tuple[bytes | None, str | None, str | None, str | None]:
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
        return {name: row[name] for name in ("document_id", "attempt_id", "status")}

    def _new_attempt(
        self, conn, document_id, previous, revision, config, resolved, remote=None
    ) -> dict:
        """在同一事务内替换当前轮次并排入主任务，发布由 worker 完成。"""
        now = self._now(conn)
        attempt_id = uuid4().hex
        if previous:
            changed = conn.execute(
                attempts.update()
                .where(attempts.c.id == previous, attempts.c.status.in_(_IN_FLIGHT))
                .values(status="superseded", updated_at=now)
            ).rowcount
            if changed:
                self._stop_tasks(conn, previous)
        conn.execute(
            attempts.insert().values(
                id=attempt_id,
                document_id=document_id,
                source_revision=revision,
                remote_source=dump(remote) if remote else None,
                effective_config=dump(config),
                resolved_parser=dump(resolved) if resolved is not None else None,
                status="pending",
                stage="submission",
                updated_at=now,
            )
        )
        conn.execute(
            documents.update()
            .where(documents.c.id == document_id)
            .values(current_attempt=attempt_id, latest_source_revision=revision)
        )
        conn.execute(
            tasks.insert().values(
                attempt_id=attempt_id, key="main", stage="main", next_run_at=now
            )
        )
        return {
            "document_id": document_id,
            "attempt_id": attempt_id,
            "status": "pending",
        }

    @staticmethod
    def _stop_tasks(conn, attempt_id):
        conn.execute(
            tasks.update()
            .where(
                tasks.c.attempt_id == attempt_id,
                tasks.c.state.in_(("queued", "running")),
            )
            .values(state="skipped", lease_until=None)
        )

    def submit(
        self,
        scope: Scope,
        source: Source,
        title: str,
        overrides: dict | None = None,
        request_key: str = "",
    ) -> dict:
        """登记提交请求，保存本地原件或远程来源，并返回处理轮次。"""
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
            skey = scope_key(scope)
            candidate = None
            # 外部同步按来源身份查找文档，普通上传按格式和内容摘要查找。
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
                existing = dict(self._document(conn, scope, candidate, lock=True))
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
            if (
                existing
                and existing["content_hash"] == content_hash
                and existing["format"] == fmt
            ):
                document_id = existing["id"]
                revision = existing["latest_source_revision"]
                if (
                    existing["status"] not in {"failed", "cancelled"}
                    and existing["effective_config"] == dump(config)
                    and existing["resolved_parser"] == dump(resolved)
                ):
                    result = {
                        "document_id": document_id,
                        "attempt_id": existing["current_attempt"],
                        "status": existing["status"],
                    }
                else:
                    conn.execute(
                        documents.update()
                        .where(documents.c.id == document_id)
                        .values(title=title)
                    )
                    result = self._new_attempt(
                        conn,
                        document_id,
                        existing["current_attempt"],
                        revision,
                        config,
                        resolved,
                    )
            else:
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
                            scope=skey,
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
                result = self._new_attempt(
                    conn,
                    document_id,
                    existing["current_attempt"] if existing else None,
                    revision,
                    config,
                    resolved,
                    remote,
                )
            conn.execute(
                requests.insert().values(
                    scope=skey, key=request_key, request_hash=digest, **result
                )
            )
            return result

    def reprocess(
        self,
        scope: Scope,
        document_id: str,
        overrides: dict | None = None,
        request_key: str = "",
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
            result = self._new_attempt(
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
        with self.store.transaction() as conn:
            document = self._document(conn, scope, document_id, lock=True)
            status = conn.scalar(
                select(attempts.c.status).where(
                    attempts.c.id == attempt_id, attempts.c.document_id == document_id
                )
            )
            if status is None:
                raise PipelineError("not_found", "Attempt not found")
            if document["current_attempt"] == attempt_id and status in _IN_FLIGHT:
                conn.execute(
                    attempts.update()
                    .where(attempts.c.id == attempt_id)
                    .values(status="cancelled", updated_at=self._now(conn))
                )
                self._stop_tasks(conn, attempt_id)
                status = "cancelled"
            return {
                "document_id": document_id,
                "attempt_id": attempt_id,
                "status": status,
            }

    def set_enabled(self, scope: Scope, document_id: str, enabled: bool) -> None:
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
            counts: dict[str, dict[str, int]] = {}
            errors = []
            for task in conn.execute(
                select(tasks.c.key, tasks.c.state, tasks.c.error)
                .where(tasks.c.attempt_id == attempt_id)
                .order_by(tasks.c.key)
            ).mappings():
                kind = task["key"].split("/", 1)[0]
                group = counts.setdefault(kind, {})
                group[task["state"]] = group.get(task["state"], 0) + 1
                if task["error"] and kind != "main":
                    errors.append({"task": task["key"], **json.loads(task["error"])})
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
        """在关系库中过滤索引候选，按块去重后取可见的前 k 个命中。"""
        if k <= 0 or not query.strip() or self.index is None:
            return []
        hits: dict[str, dict] = {}
        with self.store.transaction(write=False) as conn:
            if self._default_index is not None and self.index is self._default_index:
                return self._default_index.search(conn, scope, query, k)
            candidates = iter(self.index.candidates(scope, query))
            try:
                for batch in batched(candidates, 100):
                    rows = visible_index_entries(
                        conn, scope, [entry_id for entry_id, _ in batch]
                    )
                    for entry_id, score in batch:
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
                        if len(hits) == k:
                            break
                    if len(hits) == k:
                        break
            finally:
                if close := getattr(candidates, "close", None):
                    close()
        return sorted(hits.values(), key=lambda hit: (-hit["score"], hit["chunk_id"]))

    @staticmethod
    def _visible_chunk(conn, scope, chunk_id):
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
        """返回命中块和同版本的父块、相邻块，共享上下文按 ID 去重。"""
        with self.store.transaction(write=False) as conn:
            chunks = [
                self._visible_chunk(conn, scope, chunk_id)
                for chunk_id in dict.fromkeys(chunk_ids)
            ]
            context = {}
            for chunk in chunks:
                for field in ("parent_id", "previous_id", "next_id"):
                    related_id = chunk[field]
                    if related_id and related_id not in context:
                        related = self._visible_chunk(conn, scope, related_id)
                        if related["generation"] == chunk["generation"]:
                            context[related_id] = _read_chunk(related)
            return {
                "chunks": [_read_chunk(chunk) for chunk in chunks],
                "context": context,
            }

    def read_original(self, scope: Scope, document_id: str, revision: int) -> dict:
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
        *,
        include_details: bool = True,
    ) -> dict:
        with self.store.transaction(write=False) as conn:
            document = self._document(conn, scope, document_id)
            generation = generation or document["active_generation"]
            row = (
                conn.execute(
                    select(generations).where(
                        generations.c.id == generation,
                        generations.c.document_id == document_id,
                        generations.c.published_at.is_not(None),
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise PipelineError("not_found", "Published generation not found")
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
                    .where(assets.c.generation == generation)
                    .order_by(assets.c.seq)
                ).mappings()
            ]
            result = {
                "generation": generation,
                "source_revision": row["source_revision"],
                "markdown": row["markdown"],
                "metadata": json.loads(row["metadata"]),
                "assets": saved_assets,
            }
            if include_details:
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
                        select(task_outputs).where(
                            task_outputs.c.generation == generation
                        )
                    ).mappings()
                }
            else:
                result["image_ocr"] = list(
                    conn.scalars(
                        select(chunks.c.body)
                        .select_from(chunks_with_assets)
                        .where(
                            chunks.c.generation == generation,
                            chunks.c.kind == "image_ocr",
                            chunks.c.committed_at.is_not(None),
                        )
                        .order_by(*reading_order())
                    )
                )
            return result

    def run_once(self, stage: str | None = None) -> bool:
        """处理一个到期任务，支持独立部署某个阶段的 worker。"""
        return self.worker.run_once(stage)
