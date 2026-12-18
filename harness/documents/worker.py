"""持久化任务的认领、租约续期、发布及衍生任务。"""

import json
import logging
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from threading import Event, Thread
from typing import TYPE_CHECKING

from sqlalchemy import Text, and_, any_, func, literal, or_, select
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.exc import DataError, DBAPIError, NoResultFound, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from .chunking import fit_chunk, make_chunks
from .index import PostgresIndex
from .markdown_links import link_ranges
from .parsing import (
    EvidenceResolver,
    canonical_format,
    detect_format,
    mask_image_references,
    normalize,
)
from .reading_order import chunks_with_assets, reading_order
from .schema import (
    assets as asset_table,
)
from .schema import (
    attempts,
    documents,
    image_actions,
    index_items,
    sources,
    task_outputs,
)
from .schema import (
    chunks as chunk_table,
)
from .schema import (
    generations as generation_table,
)
from .schema import (
    tasks as task_table,
)
from .store import dump, lock_document, scope_key
from .text import normalize_document_text
from .types import (
    Asset,
    Chunk,
    IndexItem,
    Observation,
    OcrLine,
    PipelineError,
    Scope,
    Snapshot,
)

if TYPE_CHECKING:
    from .pipeline import DocumentPipeline

_LOGGER = logging.getLogger(__name__)
_CURRENT_TASKS = task_table.join(attempts).join(
    documents, documents.c.current_attempt == attempts.c.id
)
_ASSET_REF = re.compile(r"\(asset://([\w.~\-]+)\)")
_URL = re.compile(r"<https?://[^<>\n]++>|(?:https?://|asset://)\S++")
_WORD = re.compile(r"\w")


class LeaseLost(Exception):
    # 任务已失去提交资格，由当前持有者或过期处理流程结算。
    pass


@dataclass
class Lease:
    attempt: str
    key: str
    stage: str
    epoch: int
    deliveries: int
    document: str
    scope: Scope
    title: str
    revision: int | None
    config: dict
    payload: object

    @property
    def generation(self) -> str:
        """主任务每次认领使用单独的版本 ID，隔离不同投递的暂存结果。"""
        return f"{self.attempt}-{self.epoch}"


def _error(error: Exception, stage: str) -> PipelineError:
    if isinstance(error, PipelineError):
        return error
    status = getattr(error, "status_code", getattr(error, "code", None))
    if status is None and (response := getattr(error, "response", None)) is not None:
        status = getattr(response, "status_code", None)
    retryable = isinstance(
        error, (TimeoutError, ConnectionError, OperationalError, PoolTimeout)
    ) or (isinstance(status, int) and (status == 429 or 500 <= status < 600))
    if not retryable:
        retryable = any(
            cls.__name__
            in {
                "TimeoutException",
                "ConnectError",
                "NetworkError",
                "ReadTimeout",
                "APIConnectionError",
            }
            for cls in type(error).__mro__
        )
    if retryable:
        return PipelineError(
            "temporary_failure",
            "An adapter is temporarily unavailable",
            retryable=True,
            stage=stage,
        )
    return PipelineError(
        f"{stage}_failed",
        f"An adapter failed during {stage} ({type(error).__name__})",
        stage=stage,
    )


def _chunk_id(generation: str, kind: str, seq: int) -> str:
    return f"{generation}/{kind}/{seq:010}"


def _as_chunk(row) -> dict:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "body": row["body"],
        "span": [row["span_start"], row["span_end"]]
        if row["span_start"] is not None
        else None,
        "heading_path": json.loads(row["heading_path"]),
        "evidence": json.loads(row["evidence"]),
    }


def _has_text(body: str) -> bool:
    start = 0
    for lo, hi in link_ranges(body):
        if lo > start and _WORD.search(_URL.sub("", body[start:lo])):
            return True
        start = max(start, hi)
    return bool(_WORD.search(_URL.sub("", body[start:])))


class Worker:
    def __init__(self, pipeline: "DocumentPipeline") -> None:
        self.pipeline = pipeline
        self.store = pipeline.store
        self.index = pipeline.index
        self.adapters = pipeline.adapters
        self._next_cleanup = 0.0

    def _assert_lease(
        self, conn, lease: Lease, *, lock: bool = True, heartbeat: bool = False
    ):
        """发布前校验轮次、原件与租约。续租允许内存中的快照版本稍后更新。"""
        if lock:
            lock_document(conn, lease.scope, lease.document)
        now = self.pipeline._now(conn)
        query = (
            select(
                documents.c.active_generation,
                attempts.c.resolved_parser,
                attempts.c.remote_source,
                attempts.c.stage,
                task_table.c.lease_until,
            )
            .select_from(_CURRENT_TASKS)
            .where(
                task_table.c.attempt_id == lease.attempt,
                task_table.c.key == lease.key,
                task_table.c.state == "running",
                task_table.c.lease_epoch == lease.epoch,
                task_table.c.lease_until > now,
                documents.c.id == lease.document,
                documents.c.id == attempts.c.document_id,
                documents.c.scope == scope_key(lease.scope),
                documents.c.latest_source_revision.is_not_distinct_from(
                    attempts.c.source_revision
                ),
                attempts.c.status.in_(("processing", "finalizing")),
            )
        )
        if not heartbeat:
            query = query.where(
                attempts.c.source_revision.is_not_distinct_from(lease.revision)
            )
        row = conn.execute(query).mappings().one_or_none()
        if row is None:
            raise LeaseLost
        return row

    def _reap_expired(self) -> None:
        with self.store.transaction() as conn:
            now = self.pipeline._now(conn)
            expired = (
                conn.execute(
                    select(
                        task_table.c.attempt_id,
                        task_table.c.key,
                        documents.c.id.label("document_id"),
                    )
                    .select_from(_CURRENT_TASKS)
                    .where(
                        task_table.c.state == "running", task_table.c.lease_until <= now
                    )
                    .order_by(task_table.c.lease_until)
                    .limit(100)
                    .with_for_update(of=documents, skip_locked=True)
                )
                .mappings()
                .all()
            )
            for candidate in expired:
                # 用锁定文档后的新快照读取任务，包含刚提交的续租与结算。
                row = (
                    conn.execute(
                        select(
                            task_table,
                            attempts.c.effective_config,
                            attempts.c.stage.label("attempt_stage"),
                            documents.c.active_generation,
                        )
                        .select_from(_CURRENT_TASKS)
                        .where(
                            documents.c.id == candidate["document_id"],
                            task_table.c.attempt_id == candidate["attempt_id"],
                            task_table.c.key == candidate["key"],
                            task_table.c.state == "running",
                            task_table.c.lease_until <= now,
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                if row is None:
                    continue
                config = json.loads(row["effective_config"])
                error_stage = (
                    row["attempt_stage"] if row["stage"] == "main" else row["stage"]
                )
                self._retry_or_fail(
                    conn,
                    row["attempt_id"],
                    row["key"],
                    row["stage"],
                    row["deliveries"],
                    config,
                    row["active_generation"],
                    PipelineError(
                        "lease_expired", "Task lease expired", retryable=True
                    ).as_dict(error_stage),
                )

    def _claim(self, stage: str | None) -> Lease | None:
        self._reap_expired()
        with self.store.transaction() as conn:
            due = (
                select(
                    task_table,
                    attempts.c.document_id,
                    attempts.c.source_revision,
                    attempts.c.effective_config,
                    documents.c.scope,
                    documents.c.title,
                )
                .select_from(_CURRENT_TASKS)
                .where(
                    task_table.c.state == "queued",
                    attempts.c.status.in_(("pending", "processing", "finalizing")),
                )
                .order_by(
                    task_table.c.next_run_at, task_table.c.attempt_id, task_table.c.key
                )
                .limit(1)
            )
            if stage is not None:
                due = due.where(task_table.c.stage == stage)
            # 所有状态变更先锁文档，认领时跳过已有写事务的文档。
            candidate = conn.scalar(
                due.with_only_columns(documents.c.id)
                .where(task_table.c.next_run_at <= self.pipeline._now(conn))
                .with_for_update(of=documents, skip_locked=True)
            )
            if candidate is None:
                return None
            now = self.pipeline._now(conn)
            task = (
                conn.execute(
                    due.where(
                        documents.c.id == candidate, task_table.c.next_run_at <= now
                    )
                )
                .mappings()
                .one_or_none()
            )
            if task is None:
                return None
            config = json.loads(task["effective_config"])
            conn.execute(
                task_table.update()
                .where(
                    task_table.c.attempt_id == task["attempt_id"],
                    task_table.c.key == task["key"],
                )
                .values(
                    state="running",
                    deliveries=task_table.c.deliveries + 1,
                    lease_epoch=task_table.c.lease_epoch + 1,
                    lease_until=now + config["tasks"]["lease_seconds"],
                    error=None,
                )
            )
            if task["stage"] == "main":
                conn.execute(
                    attempts.update()
                    .where(attempts.c.id == task["attempt_id"])
                    .values(
                        status="processing", stage="parsing", error=None, updated_at=now
                    )
                )
            return Lease(
                task["attempt_id"],
                task["key"],
                task["stage"],
                task["lease_epoch"] + 1,
                task["deliveries"] + 1,
                task["document_id"],
                Scope(*json.loads(task["scope"])),
                task["title"],
                task["source_revision"],
                config,
                json.loads(task["payload"] or "null"),
            )

    def _heartbeat(self, lease: Lease, stopped: Event) -> None:
        interval = min(20, lease.config["tasks"]["lease_seconds"] / 3)
        while not stopped.wait(interval):
            try:
                with self.store.transaction() as conn:
                    row = self._assert_lease(conn, lease, heartbeat=True)
                    deadline = (
                        self.pipeline._now(conn)
                        + lease.config["tasks"]["lease_seconds"]
                    )
                    if row["lease_until"] < deadline:
                        conn.execute(
                            task_table.update()
                            .where(
                                task_table.c.attempt_id == lease.attempt,
                                task_table.c.key == lease.key,
                            )
                            .values(lease_until=deadline)
                        )
            except LeaseLost:
                return
            except (DBAPIError, PoolTimeout):
                _LOGGER.exception("Failed to renew document task lease")

    def run_once(self, stage: str | None = None) -> bool:
        if stage not in {None, "main", "images", "enrichment"}:
            raise ValueError("stage must be main, images, or enrichment")
        lease = self._claim(stage)
        if lease is None:
            self._maybe_cleanup()
            return False
        stopped = Event()
        heartbeat = Thread(target=self._heartbeat, args=(lease, stopped), daemon=True)
        heartbeat.start()
        try:
            if lease.stage == "main":
                self._main(lease)
            elif lease.stage == "images":
                self._image(lease)
            else:
                self._enrich(lease)
        except LeaseLost:
            pass
        except Exception as error:  # noqa: BLE001 - persist adapter failures at the worker boundary
            self._fail(lease, error)
        finally:
            stopped.set()
            heartbeat.join()
        self._maybe_cleanup()
        return True

    def _phase(self, lease: Lease, stage: str) -> None:
        with self.store.transaction() as conn:
            self._assert_lease(conn, lease)
            conn.execute(
                attempts.update()
                .where(attempts.c.id == lease.attempt)
                .values(stage=stage, updated_at=self.pipeline._now(conn))
            )

    def _snapshot(self, lease: Lease) -> tuple[Snapshot, dict]:
        """复用已保存的原件与解析器版本，首次下载后先持久化再解析。"""
        with self.store.transaction(write=False) as conn:
            active = self._assert_lease(conn, lease, lock=False)
            resolved = json.loads(active["resolved_parser"] or "null")
            if lease.revision is not None:
                source = (
                    conn.execute(
                        select(sources).where(
                            sources.c.document_id == lease.document,
                            sources.c.revision == lease.revision,
                        )
                    )
                    .mappings()
                    .one()
                )
                return Snapshot(
                    source["revision"],
                    source["kind"],
                    source["format"],
                    source["data"],
                    source["url"],
                ), resolved
            remote = json.loads(active["remote_source"])
        download = self.pipeline.fetch(remote["url"])
        raw = download.data
        if len(raw) > self.pipeline.max_source_bytes:
            raise PipelineError(
                "source_too_large", "Remote source exceeds the byte limit"
            )
        if not raw:
            raise PipelineError("empty_document", "Remote source is empty")
        fmt = (
            canonical_format(remote["format"])
            if remote["format"]
            else detect_format(download, remote["url"])
        )
        resolved = self.pipeline._parser_selection(fmt, lease.config)
        digest = sha256(raw).hexdigest()
        with self.store.transaction() as conn:
            self._assert_lease(conn, lease)
            revision = conn.scalar(
                select(func.coalesce(func.max(sources.c.revision), 0) + 1).where(
                    sources.c.document_id == lease.document
                )
            )
            conn.execute(
                sources.insert().values(
                    document_id=lease.document,
                    revision=revision,
                    kind=remote["kind"],
                    format=fmt,
                    data=raw,
                    url=remote["url"],
                    content_hash=digest,
                )
            )
            conn.execute(
                attempts.update()
                .where(attempts.c.id == lease.attempt)
                .values(
                    source_revision=revision,
                    resolved_parser=dump(resolved),
                    updated_at=self.pipeline._now(conn),
                )
            )
            conn.execute(
                documents.update()
                .where(documents.c.id == lease.document)
                .values(latest_source_revision=revision)
            )
        lease.revision = revision
        return Snapshot(revision, remote["kind"], fmt, raw, remote["url"]), resolved

    def _fits(self, text: str) -> bool:
        return self.index.count_tokens(text) <= self.index.max_tokens

    def _index_enabled(self, lease: Lease) -> bool:
        enabled = lease.config["index"]["enabled"]
        if enabled and (
            self.index is None
            or type(getattr(self.index, "max_tokens", None)) is not int
            or self.index.max_tokens <= 0
            or not all(
                callable(getattr(self.index, method, None))
                for method in (
                    "count_tokens",
                    "check_quota",
                    "upsert",
                    "verify",
                    "delete",
                    "delete_generation",
                    "candidates",
                )
            )
        ):
            raise PipelineError(
                "invalid_config",
                "An index adapter with a positive input limit is required",
            )
        return enabled

    def _main(self, lease: Lease) -> None:
        snapshot, resolved = self._snapshot(lease)
        if not snapshot.data:
            raise PipelineError("empty_document", "Source is empty")
        if "error" in resolved:
            problem = resolved["error"]
            raise PipelineError(problem["code"], problem["message"])
        parser = self.pipeline.parsers.get((resolved["name"], resolved["version"]))
        if parser is None:
            raise PipelineError(
                "invalid_config", "The pinned parser version is unavailable"
            )
        parsed = normalize(
            parser.read(snapshot),
            snapshot,
            self.pipeline.fetch,
            self.pipeline.max_source_bytes,
        )
        self._phase(lease, "chunking")
        chunks, traces = make_chunks(parsed.markdown, lease.config["chunking"])
        image_config = lease.config["image"]
        assets = (
            parsed.assets
            if image_config["enabled"]
            and (image_config["caption"] or image_config["ocr"])
            else ()
        )
        if not chunks and not assets:
            raise PipelineError(
                "empty_document", "Document has no text or processable assets"
            )
        self._phase(lease, "indexing")
        enabled = self._index_enabled(lease)
        index_markdown = (
            mask_image_references(parsed.markdown) if enabled else parsed.markdown
        )
        generation = lease.generation
        rows, items = [], []
        parents = {}
        proof = EvidenceResolver(parsed)
        counts: Counter = Counter()
        previous: dict[str, dict] = {}
        for offset, chunk in enumerate(chunks):
            pieces = [(chunk, None)]
            if (
                enabled
                and chunk.kind == "text"
                and index_markdown[slice(*chunk.span)].strip()
            ):
                pieces = fit_chunk(index_markdown, chunk, lease.title, self._fits)
            for piece, index_body in pieces:
                seq = counts[piece.kind]
                counts[piece.kind] += 1
                chunk_id = _chunk_id(generation, piece.kind, seq)
                if piece.kind == "parent":
                    parents[offset] = chunk_id
                row = {
                    "id": chunk_id,
                    "generation": generation,
                    "kind": piece.kind,
                    "seq": seq,
                    "body": parsed.markdown[slice(*piece.span)],
                    "span_start": piece.span[0],
                    "span_end": piece.span[1],
                    "heading_path": dump(piece.heading_path),
                    "context_prefix": piece.context_prefix,
                    "parent_id": parents.get(piece.parent),
                    "previous_id": None,
                    "next_id": None,
                    "evidence": dump(proof.evidence(piece.span, snapshot.revision)),
                    "index_ready": index_body is not None,
                }
                if prev := previous.get(piece.kind):
                    row["previous_id"] = prev["id"]
                    prev["next_id"] = chunk_id
                previous[piece.kind] = row
                rows.append(row)
                if index_body is not None:
                    items.append(
                        IndexItem(
                            chunk_id,
                            lease.scope,
                            lease.document,
                            generation,
                            chunk_id,
                            index_body,
                        )
                    )
        positions = {}
        for match in _ASSET_REF.finditer(parsed.markdown):
            positions.setdefault(match[1], match.start())
        # 先暂存内容和索引条目标识，索引适配器随后在事务外写入。
        with self.store.transaction() as conn:
            self._assert_lease(conn, lease)
            conn.execute(
                generation_table.insert().values(
                    id=generation,
                    document_id=lease.document,
                    attempt_id=lease.attempt,
                    source_revision=snapshot.revision,
                    lease_epoch=lease.epoch,
                    markdown=parsed.markdown,
                    metadata=dump(
                        {
                            "title": lease.title,
                            "parser": resolved,
                            "split": [asdict(trace) for trace in traces],
                            "warnings": parsed.warnings,
                        }
                    ),
                )
            )
            self._insert_chunks(conn, rows)
            for i, asset in enumerate(parsed.assets):
                conn.execute(
                    asset_table.insert().values(
                        generation=generation,
                        key=asset.key,
                        kind=asset.kind,
                        media_type=asset.media_type,
                        data=asset.data,
                        location=dump(asset.location),
                        seq=i,
                        position=positions.get(asset.key),
                    )
                )
            self._stage_items(conn, lease, items)
        if enabled:
            self._write_index(lease, items)
        # 整批索引可读后，在一次事务内发布内容、切换版本并安排后续任务。
        with self.store.transaction() as conn:
            self._assert_lease(conn, lease)
            now = self.pipeline._now(conn)
            conn.execute(
                generation_table.update()
                .where(generation_table.c.id == generation)
                .values(published_at=now, index_ready=bool(items))
            )
            conn.execute(
                documents.update()
                .where(documents.c.id == lease.document)
                .values(active_generation=generation)
            )
            conn.execute(
                chunk_table.update()
                .where(chunk_table.c.generation == generation)
                .values(committed_at=now)
            )
            conn.execute(
                index_items.update()
                .where(index_items.c.generation == generation)
                .values(committed=True)
            )
            self._settle(
                conn, lease.attempt, lease.key, "succeeded", result_ref=generation
            )
            if assets:
                conn.execute(
                    task_table.insert().values(stage="images"),
                    [
                        {
                            "attempt_id": lease.attempt,
                            "key": f"image/{asset.key}",
                            "payload": dump(asset.key),
                            "next_run_at": now,
                        }
                        for asset in assets
                    ],
                )
                self._attempt_state(conn, lease.attempt, "processing", "images")
            else:
                self._plan_enrichment(conn, lease.attempt, generation, lease.config)

    @staticmethod
    def _insert_chunks(conn, rows: list[dict]) -> None:
        if rows:
            conn.execute(
                chunk_table.insert(),
                [{"task_key": None, "lease_epoch": None, **row} for row in rows],
            )

    @staticmethod
    def _stage_items(conn, lease: Lease, items: list[IndexItem]) -> None:
        if items:
            conn.execute(
                index_items.insert().values(
                    task_key=lease.key, lease_epoch=lease.epoch
                ),
                [
                    {
                        "id": item.id,
                        "generation": item.generation,
                        "chunk_id": item.chunk_id,
                    }
                    for item in items
                ],
            )

    def _write_index(self, lease: Lease, items: list[IndexItem]) -> None:
        """检查配额并逐批写入，每批确认可读后才能进入发布事务。"""
        self.index.check_quota(lease.scope, items)
        size = lease.config["index"]["batch_size"]
        for i in range(0, len(items), size):
            with self.store.transaction(write=False) as conn:
                self._assert_lease(conn, lease, lock=False)
            batch = items[i : i + size]
            self.index.upsert(batch)
            if not self.index.verify([item.id for item in batch]):
                raise PipelineError(
                    "index_not_ready", "Index batch is not readable", retryable=True
                )

    def _attempt_state(self, conn, attempt, status, stage, error=None):
        conn.execute(
            attempts.update()
            .where(attempts.c.id == attempt)
            .values(
                status=status,
                stage=stage,
                error=dump(error) if error is not None else None,
                updated_at=self.pipeline._now(conn),
            )
        )

    @staticmethod
    def _settle(conn, attempt, key, state, error=None, result_ref=None) -> None:
        conn.execute(
            task_table.update()
            .where(task_table.c.attempt_id == attempt, task_table.c.key == key)
            .values(
                state=state,
                lease_until=None,
                error=dump(error) if error is not None else None,
                result_ref=result_ref,
            )
        )

    def _retry_or_fail(
        self, conn, attempt, key, stage, deliveries, config, generation, error
    ) -> None:
        task = config["tasks"]
        if error["retryable"] and deliveries < task["max_deliveries"]:
            delays = task["retry_delay_seconds"]
            delay = delays[min(deliveries - 1, len(delays) - 1)] if delays else 0
            conn.execute(
                task_table.update()
                .where(task_table.c.attempt_id == attempt, task_table.c.key == key)
                .values(
                    state="queued",
                    lease_until=None,
                    next_run_at=self.pipeline._now(conn) + delay,
                    error=dump(error),
                )
            )
            if stage == "main":
                self._attempt_state(conn, attempt, "processing", error["stage"], error)
        else:
            result = None
            if stage == "images":
                try:
                    with conn.begin_nested():
                        self._recover_image(
                            conn, attempt, key, generation, config["image"], error
                        )
                except (DataError, NoResultFound) as recovery_error:
                    if (
                        isinstance(recovery_error, DataError)
                        and recovery_error.connection_invalidated
                    ):
                        raise
                    error = PipelineError(
                        "image_recovery_failed",
                        "Saved image artifacts could not be recovered",
                    ).as_dict(stage)
                else:
                    result = key
            self._settle(conn, attempt, key, "failed", error, result)
            if stage == "main":
                self._attempt_state(conn, attempt, "failed", error["stage"], error)
            else:
                self._advance(conn, attempt, stage, generation, config)

    def _fail(self, lease: Lease, error: Exception) -> None:
        try:
            with self.store.transaction() as conn:
                row = self._assert_lease(conn, lease)
                stage = row["stage"] if lease.stage == "main" else lease.stage
                problem = _error(error, stage).as_dict(stage)
                self._retry_or_fail(
                    conn,
                    lease.attempt,
                    lease.key,
                    lease.stage,
                    lease.deliveries,
                    lease.config,
                    row["active_generation"],
                    problem,
                )
        except LeaseLost:
            return
        if not isinstance(error, PipelineError):
            _LOGGER.warning(
                "Document task %s failed during %s (%s)",
                lease.key,
                stage,
                type(error).__name__,
            )

    def _advance(self, conn, attempt, stage, generation, config) -> None:
        # 当前阶段所有任务都结算后推进，任务失败也计入结算。
        pending = conn.scalar(
            select(
                select(task_table.c.key)
                .where(
                    task_table.c.attempt_id == attempt,
                    task_table.c.stage == stage,
                    task_table.c.state.in_(("queued", "running")),
                )
                .exists()
            )
        )
        if pending:
            return
        if stage == "images":
            self._plan_enrichment(conn, attempt, generation, config)
        elif stage == "enrichment":
            self._attempt_state(conn, attempt, "completed", "done")

    def _plan_enrichment(
        self, conn, attempt: str, generation: str, config: dict
    ) -> None:
        settings = config["enrichment"]
        tasks = []
        if any(settings.values()):
            rows = conn.execute(
                select(
                    chunk_table.c.id,
                    chunk_table.c.kind,
                    chunk_table.c.body,
                    chunk_table.c.index_ready,
                )
                .select_from(chunks_with_assets)
                .where(
                    chunk_table.c.generation == generation,
                    chunk_table.c.committed_at.is_not(None),
                    chunk_table.c.kind.in_(("text", "image_ocr")),
                )
                .order_by(*reading_order())
            ).mappings()
            eligible = [
                (row["id"], row["kind"], row["index_ready"])
                for row in rows
                if _has_text(row["body"])
            ]
            ids = [item[0] for item in eligible]
            if ids and settings["summary"]:
                tasks.append(("summary", ids))
            if ids and settings["wiki"]:
                tasks.append(("wiki", ids))
            if settings["questions"] and config["index"]["enabled"]:
                targets = [
                    chunk_id
                    for chunk_id, kind, ready in eligible
                    if kind == "text" and ready
                ]
                tasks.extend(
                    (f"questions/{i // 20}", targets[i : i + 20])
                    for i in range(0, len(targets), 20)
                )
            if settings["graph"]:
                tasks.extend((f"graph/{chunk_id}", [chunk_id]) for chunk_id in ids)
        if tasks:
            now = self.pipeline._now(conn)
            conn.execute(
                insert(task_table)
                .values(attempt_id=attempt, stage="enrichment", next_run_at=now)
                .on_conflict_do_nothing(
                    index_elements=[task_table.c.attempt_id, task_table.c.key]
                ),
                [{"key": key, "payload": dump(payload)} for key, payload in tasks],
            )
        self._attempt_state(
            conn,
            attempt,
            "finalizing" if tasks else "completed",
            "enrichment" if tasks else "done",
        )

    def _published_input(self, conn, lease: Lease, *, lock: bool = True):
        """将后续任务绑定到其轮次发布的活动版本及原件快照。"""
        active = self._assert_lease(conn, lease, lock=lock)
        generation = active["active_generation"]
        row = (
            conn.execute(
                select(generation_table).where(
                    generation_table.c.id == generation,
                    generation_table.c.attempt_id == lease.attempt,
                    generation_table.c.document_id == lease.document,
                    generation_table.c.source_revision == lease.revision,
                    generation_table.c.published_at.is_not(None),
                )
            )
            .mappings()
            .one_or_none()
        )
        if row is None:
            raise LeaseLost
        return row

    def _finish(
        self, conn, lease, generation, state, output, error=None, *, publish_items=True
    ):
        self._published_input(conn, lease)
        if output is not None:
            conn.execute(
                task_outputs.insert().values(
                    generation=generation, task_key=lease.key, value=dump(output)
                )
            )
        if publish_items:
            updated = conn.execute(
                index_items.update()
                .where(
                    index_items.c.generation == generation,
                    index_items.c.task_key == lease.key,
                    index_items.c.lease_epoch == lease.epoch,
                )
                .values(committed=True)
            ).rowcount
            if updated:
                conn.execute(
                    generation_table.update()
                    .where(generation_table.c.id == generation)
                    .values(index_ready=True)
                )
        self._settle(
            conn,
            lease.attempt,
            lease.key,
            state,
            error,
            lease.key if output is not None else None,
        )
        self._advance(conn, lease.attempt, lease.stage, generation, lease.config)

    def _derived_items(
        self, lease: Lease, generation: str, chunk_id: str, text: str, tag: str
    ) -> list[IndexItem]:
        pieces = fit_chunk(text, Chunk((0, len(text))), lease.title, self._fits)
        return [
            IndexItem(
                f"{generation}/{lease.key}/{lease.epoch}/{tag}/{i}",
                lease.scope,
                lease.document,
                generation,
                chunk_id,
                value,
            )
            for i, (_, value) in enumerate(pieces)
        ]

    def _action(self, lease, action, saved, results, function, transform):
        """复用已保存的动作结果，持久化成功及不可重试的失败。"""
        if action in saved:
            results[action] = saved[action]
            return
        try:
            if function is None:
                raise PipelineError(
                    "adapter_unavailable", f"Image {action} adapter is unavailable"
                )
            value = {"state": "succeeded", "value": transform(function())}
        except Exception as error:  # noqa: BLE001 - settle actions independently
            value = {
                "state": "failed",
                "error": _error(error, "images").as_dict("images"),
            }
        results[action] = value
        if value["state"] == "succeeded" or not value["error"]["retryable"]:
            with self.store.transaction() as conn:
                self._published_input(conn, lease)
                conn.execute(
                    insert(image_actions)
                    .values(
                        attempt_id=lease.attempt,
                        task_key=lease.key,
                        action=action,
                        value=dump(value),
                    )
                    .on_conflict_do_nothing()
                )

    def _image(self, lease: Lease) -> None:
        with self.store.transaction(write=False) as conn:
            generation = self._published_input(conn, lease, lock=False)["id"]
            row = (
                conn.execute(
                    select(asset_table).where(
                        asset_table.c.generation == generation,
                        asset_table.c.key == lease.payload,
                    )
                )
                .mappings()
                .one()
            )
            saved = self._saved_actions(conn, lease.attempt, lease.key)
        asset = Asset(
            row["key"],
            row["data"],
            row["media_type"],
            row["kind"],
            tuple(json.loads(row["location"])),
        )
        self._process_image(lease, generation, asset, saved)

    @staticmethod
    def _saved_actions(conn, attempt, key) -> dict:
        return {
            row["action"]: json.loads(row["value"])
            for row in conn.execute(
                select(image_actions.c.action, image_actions.c.value).where(
                    image_actions.c.attempt_id == attempt,
                    image_actions.c.task_key == key,
                )
            ).mappings()
        }

    def _recover_image(self, conn, attempt, key, generation, options, error) -> None:
        """图片任务终止时，将已保存的 OCR 或描述发布为可读块。"""
        asset = (
            conn.execute(
                select(
                    asset_table.c.key,
                    asset_table.c.kind,
                    asset_table.c.location,
                    generation_table.c.source_revision,
                )
                .join_from(asset_table, generation_table)
                .where(
                    asset_table.c.generation == generation,
                    asset_table.c.key == key.removeprefix("image/"),
                    generation_table.c.attempt_id == attempt,
                    generation_table.c.published_at.is_not(None),
                )
            )
            .mappings()
            .one()
        )
        actions = self._saved_actions(conn, attempt, key)
        locations = json.loads(asset["location"])
        ocr, ocr_evidence = _read_image_ocr(actions, asset["key"], locations)
        observed = actions.get("observe", {}).get("value", {})
        caption = (
            actions.get("caption", {}).get("value", "")
            or observed.get("caption", "").strip()
        )
        if options["ocr"]:
            actions.setdefault("ocr", {"state": "failed", "error": error})
        if options["caption"] and not {"caption", "observe"} & actions.keys():
            actions["caption"] = {"state": "failed", "error": error}
        rows = []
        for kind, value, evidence in (
            ("image_ocr", ocr, ocr_evidence),
            (
                "image_caption",
                caption if options["caption"] else "",
                [(caption, loc) for loc in locations],
            ),
        ):
            if value:
                rows.append(
                    self._image_row(
                        generation,
                        key,
                        None,
                        asset["source_revision"],
                        evidence,
                        f"{generation}/{key}/recovered/{kind}",
                        kind,
                        value,
                        False,
                    )
                )
        self._insert_chunks(conn, rows)
        self._commit_image_rows(conn, generation, rows, False)
        conn.execute(
            task_outputs.insert().values(
                generation=generation,
                task_key=key,
                value=dump(
                    {
                        "asset": asset["key"],
                        "actions": actions,
                        "missing_text": asset["kind"] == "scanned_page"
                        and options["ocr"]
                        and not ocr,
                        "chunk_ids": [row["id"] for row in rows],
                    }
                ),
            )
        )

    @staticmethod
    def _image_row(
        generation, key, epoch, revision, evidence, chunk_id, kind, body, indexed
    ) -> dict:
        return {
            "id": chunk_id,
            "generation": generation,
            "kind": kind,
            "seq": 0,
            "body": body,
            "span_start": None,
            "span_end": None,
            "heading_path": "[]",
            "context_prefix": None,
            "parent_id": None,
            "previous_id": None,
            "next_id": None,
            "index_ready": indexed,
            "task_key": key,
            "lease_epoch": epoch,
            "evidence": dump(
                [
                    {
                        "source_revision": revision,
                        "locator": location,
                        "quote": quote,
                        "partial": False,
                    }
                    for quote, location in evidence
                ]
            ),
        }

    def _commit_image_rows(self, conn, generation, rows, indexed) -> None:
        # 并行图片任务可先暂存，再在文档行锁内分配已提交的顺序号。
        for row in rows:
            seq = conn.scalar(
                select(func.count())
                .select_from(chunk_table)
                .where(
                    chunk_table.c.generation == generation,
                    chunk_table.c.kind == row["kind"],
                    chunk_table.c.committed_at.is_not(None),
                )
            )
            conn.execute(
                chunk_table.update()
                .where(chunk_table.c.id == row["id"])
                .values(
                    seq=seq,
                    committed_at=self.pipeline._now(conn),
                    index_ready=and_(chunk_table.c.index_ready, indexed),
                )
            )

    def _process_image(self, lease, generation, asset, saved) -> None:
        options = lease.config["image"]
        actions: dict = {}
        outputs: dict[str, str] = {}
        allow_ocr = options["ocr"]
        # 扫描页直接进入 OCR 分支。普通图片在 smartocr 模式下复用一次视觉观察。
        if options["policy"] == "smartocr" and (
            asset.kind != "scanned_page" or options["caption"]
        ):
            observed = {}
            if (
                self.adapters.observe
                or options["caption"]
                and self.adapters.caption is None
            ):
                self._action(
                    lease,
                    "observe",
                    saved,
                    actions,
                    (lambda: self.adapters.observe(asset))
                    if self.adapters.observe
                    else None,
                    _observation,
                )
                observed = actions["observe"].get("value", {})
            if options["caption"] and observed.get("caption", "").strip():
                outputs["image_caption"] = observed["caption"].strip()
            if asset.kind != "scanned_page":
                text_kind, data_visual = (
                    observed.get("text_kind"),
                    observed.get("data_visual"),
                )
                should_ocr = text_kind == "block" or data_visual is True
                unknown = (
                    text_kind not in {"none", "short", "block"} or data_visual is None
                )
                allow_ocr &= should_ocr or (unknown and options["ocr_on_unobserved"])
        if options["caption"] and (
            options["policy"] == "default"
            or self.adapters.observe is None
            and self.adapters.caption is not None
        ):
            self._action(
                lease,
                "caption",
                saved,
                actions,
                (lambda: self.adapters.caption(asset))
                if self.adapters.caption
                else None,
                _image_text,
            )
            if caption := actions["caption"].get("value"):
                outputs["image_caption"] = caption
        if allow_ocr or "ocr" in saved:
            recognize_lines, recognize = self.adapters.ocr_lines, self.adapters.ocr
            self._action(
                lease,
                "ocr",
                saved,
                actions,
                (lambda: recognize_lines(asset))
                if recognize_lines
                else (lambda: recognize(asset))
                if recognize
                else None,
                _image_ocr_lines if recognize_lines else _image_text,
            )
        else:
            actions["ocr"] = {"state": "skipped"}
        ocr, ocr_evidence = _read_image_ocr(actions, asset.key, asset.location)
        if ocr:
            outputs["image_ocr"] = ocr
        errors = [
            result["error"]
            for result in actions.values()
            if result["state"] == "failed"
        ]
        if (
            any(error["retryable"] for error in errors)
            and lease.deliveries < lease.config["tasks"]["max_deliveries"]
        ):
            raise PipelineError(
                "image_action_failed",
                "An image action is temporarily unavailable",
                retryable=True,
            )

        items, chunks = [], []
        for i, (kind, value) in enumerate(outputs.items()):
            chunk_id = f"{generation}/{lease.key}/{lease.epoch}/{kind}"
            if lease.config["index"]["enabled"]:
                try:
                    items.extend(
                        self._derived_items(lease, generation, chunk_id, value, str(i))
                    )
                except Exception as error:
                    problem = _error(error, "images")
                    if (
                        problem.retryable
                        and lease.deliveries < lease.config["tasks"]["max_deliveries"]
                    ):
                        raise problem from error
                    errors.append(problem.as_dict("images"))
            chunks.append(
                self._image_row(
                    generation,
                    lease.key,
                    lease.epoch,
                    lease.revision,
                    ocr_evidence
                    if kind == "image_ocr"
                    else [(value, loc) for loc in asset.location],
                    chunk_id,
                    kind,
                    value,
                    any(item.chunk_id == chunk_id for item in items),
                )
            )
        with self.store.transaction() as conn:
            self._published_input(conn, lease)
            self._insert_chunks(conn, chunks)
            self._stage_items(conn, lease, items)
        indexed = True
        try:
            if items:
                self._write_index(lease, items)
        except LeaseLost:
            raise
        except Exception as error:
            problem = _error(error, "images")
            if (
                problem.retryable
                and lease.deliveries < lease.config["tasks"]["max_deliveries"]
            ):
                raise problem from error
            indexed = False
            errors.append(problem.as_dict("images"))
        with self.store.transaction() as conn:
            self._published_input(conn, lease)
            self._commit_image_rows(conn, generation, chunks, indexed)
            state = (
                "failed"
                if errors
                else "skipped"
                if not outputs
                and all(x["state"] == "skipped" for x in actions.values())
                else "succeeded"
            )
            self._finish(
                conn,
                lease,
                generation,
                state,
                {
                    "asset": asset.key,
                    "actions": actions,
                    "missing_text": asset.kind == "scanned_page"
                    and options["ocr"]
                    and "image_ocr" not in outputs,
                    "chunk_ids": [chunk["id"] for chunk in chunks],
                },
                errors[0] if errors else None,
                publish_items=indexed,
            )

    def _enrich(self, lease: Lease) -> None:
        kind = lease.key.split("/", 1)[0]
        fn = getattr(self.adapters, kind)
        if fn is None:
            raise PipelineError(
                "adapter_unavailable", f"Enrichment adapter is unavailable: {kind}"
            )
        with self.store.transaction(write=False) as conn:
            generation = self._published_input(conn, lease, lock=False)["id"]
            rows = conn.execute(
                select(chunk_table).where(
                    chunk_table.c.id == any_(literal(lease.payload, ARRAY(Text))),
                    chunk_table.c.generation == generation,
                    chunk_table.c.committed_at.is_not(None),
                )
            ).mappings()
            by_id = {row["id"]: row for row in rows}
            if set(lease.payload) - by_id.keys():
                raise LeaseLost
            chunks = [_as_chunk(by_id[chunk_id]) for chunk_id in lease.payload]
        items = []
        if kind == "summary":
            value = fn(chunks)
        elif kind == "wiki":
            citations = [chunk["id"] for chunk in chunks]
            meta = {
                "title": lease.title,
                "document_id": lease.document,
                "generation": generation,
                "source_revision": lease.revision,
                "scope": asdict(lease.scope),
                "idempotency_key": f"{generation}/{lease.key}",
            }
            value = {"content": fn(meta, chunks), "chunk_ids": citations}
        elif kind == "graph":
            chunk = chunks[0]
            chunk["idempotency_key"] = f"{generation}/{lease.key}"
            value = {"graph": fn(chunk), "chunk_id": chunk["id"]}
        else:
            questions = fn(chunks, 3)
            value = {}
            for pos, chunk in enumerate(chunks):
                chunk_id = chunk["id"]
                values = questions.get(chunk_id, ())
                if not isinstance(values, (list, tuple)) or any(
                    not isinstance(q, str) for q in values
                ):
                    raise PipelineError(
                        "invalid_model_output",
                        "Questions must be a list of strings per chunk",
                    )
                unique = list(dict.fromkeys(q.strip() for q in values if q.strip()))[:3]
                for i, question in enumerate(unique):
                    items.extend(
                        self._derived_items(
                            lease, generation, chunk_id, question, f"{pos}/{i}"
                        )
                    )
                value[chunk_id] = unique
        if items:
            with self.store.transaction() as conn:
                self._published_input(conn, lease)
                self._stage_items(conn, lease, items)
            self._write_index(lease, items)
        with self.store.transaction() as conn:
            self._finish(conn, lease, generation, "succeeded", value)

    def _maybe_cleanup(self) -> None:
        now = time.monotonic()
        if now < self._next_cleanup:
            return
        self._next_cleanup = now + 10
        try:
            self.cleanup()
        except Exception:
            _LOGGER.exception("Failed to clean staged document results")

    def cleanup(self) -> None:
        with self.store.connection() as conn:
            now = self.pipeline._now(conn)
            # 租约过期先由认领流程在文档行锁内结算。回收器只处理已失效的认领，
            # 避免把正在提交事务的发布产物判为过期暂存。
            generations = conn.scalars(
                select(generation_table.c.id)
                .join(
                    task_table,
                    and_(
                        task_table.c.attempt_id == generation_table.c.attempt_id,
                        task_table.c.key == "main",
                    ),
                )
                .where(
                    generation_table.c.published_at.is_(None),
                    generation_table.c.cleanup_at <= now,
                    or_(
                        task_table.c.state != "running",
                        task_table.c.lease_epoch != generation_table.c.lease_epoch,
                    ),
                )
                .order_by(generation_table.c.cleanup_at, generation_table.c.id)
                .limit(100)
            ).all()
            entries = conn.scalars(
                select(index_items.c.id)
                .join(generation_table)
                .join(
                    task_table,
                    and_(
                        task_table.c.attempt_id == generation_table.c.attempt_id,
                        task_table.c.key == index_items.c.task_key,
                    ),
                )
                .where(
                    generation_table.c.published_at.is_not(None),
                    index_items.c.committed.is_(False),
                    index_items.c.cleanup_at <= now,
                    or_(
                        task_table.c.state != "running",
                        task_table.c.lease_epoch != index_items.c.lease_epoch,
                    ),
                )
                .order_by(index_items.c.cleanup_at, index_items.c.id)
                .limit(500)
            ).all()
        persistent_tombstone = self.index is not None and not isinstance(
            self.index, PostgresIndex
        )
        # 外部索引可能在首次清理之后收到迟到写入，保留标记供后续再次删除。
        for generation in generations:
            if self.index is not None:
                try:
                    self.index.delete_generation(generation)
                except Exception:
                    _LOGGER.exception(
                        "Index cleanup failed for unpublished generation %s", generation
                    )
                    continue
            with self.store.transaction() as conn:
                conn.execute(
                    index_items.delete().where(index_items.c.generation == generation)
                )
                conn.execute(
                    chunk_table.delete().where(chunk_table.c.generation == generation)
                )
                conn.execute(
                    asset_table.delete().where(asset_table.c.generation == generation)
                )
                if persistent_tombstone:
                    conn.execute(
                        generation_table.update()
                        .where(generation_table.c.id == generation)
                        .values(markdown="", metadata="{}", cleanup_at=now + 300)
                    )
                else:
                    conn.execute(
                        generation_table.delete().where(
                            generation_table.c.id == generation
                        )
                    )
        if entries:
            if self.index is not None:
                self.index.delete(entries)
            with self.store.transaction() as conn:
                if persistent_tombstone:
                    conn.execute(
                        index_items.update()
                        .where(index_items.c.id.in_(entries))
                        .values(cleanup_at=now + 300)
                    )
                else:
                    conn.execute(
                        index_items.delete().where(index_items.c.id.in_(entries))
                    )
        with self.store.transaction() as conn:
            invalid_task = (
                select(task_table.c.key)
                .select_from(
                    generation_table.join(
                        task_table,
                        task_table.c.attempt_id == generation_table.c.attempt_id,
                    )
                )
                .where(
                    generation_table.c.id == chunk_table.c.generation,
                    task_table.c.key == chunk_table.c.task_key,
                    or_(
                        task_table.c.state != "running",
                        task_table.c.lease_epoch != chunk_table.c.lease_epoch,
                    ),
                )
                .exists()
            )
            conn.execute(
                chunk_table.delete().where(
                    chunk_table.c.committed_at.is_(None),
                    chunk_table.c.task_key.is_not(None),
                    invalid_task,
                )
            )


def _image_text(value) -> str:
    if not isinstance(value, str):
        raise PipelineError(
            "invalid_model_output", "Image recognition must return text"
        )
    return normalize_document_text(value.strip())


def _image_ocr_lines(lines) -> list[dict]:
    payload = []
    for line in lines:
        if (
            not isinstance(line, OcrLine)
            or len(line.region) != 4
            or not all(type(v) in {float, int} and 0 <= v <= 1 for v in line.region)
            or line.region[0] >= line.region[2]
            or line.region[1] >= line.region[3]
            or line.confidence is not None
            and (
                type(line.confidence) not in {float, int}
                or not 0 <= line.confidence <= 1
            )
        ):
            raise PipelineError("invalid_model_output", "Invalid image OCR line")
        if text := _image_text(line.text):
            payload.append(asdict(line) | {"text": text})
    return payload


def _read_image_ocr(actions, key: str, locations) -> tuple[str, list[tuple[str, dict]]]:
    """从动作结果恢复 OCR 文本，并为每处图片位置构造引用证据。"""
    value = actions.get("ocr", {}).get("value", "")
    if isinstance(value, str):
        return value, [(value, loc) for loc in locations]
    evidence = []
    for line in value:
        x0, y0, x1, y1 = line["region"]
        for location in locations or [{"type": "image"}]:
            locator = {**location, "asset": key, "asset_region": line["region"]}
            if transform := locator.pop("asset_transform", None):
                # 变换四个角后再求外接矩形，以兼容旋转和翻转的图片。
                a, b, c, d, e, f = transform
                corners = [
                    (a * x + c * y + e, b * x + d * y + f)
                    for x in (x0, x1)
                    for y in (y0, y1)
                ]
                xs, ys = zip(*corners, strict=True)
                locator["region"] = [
                    min(1.0, max(0.0, v)) for v in (min(xs), min(ys), max(xs), max(ys))
                ]
                locator["region_kind"] = "ocr_line"
            elif "region" in locator:
                locator["region_kind"] = "asset"
            evidence.append((line["text"], locator))
    return "\n".join(line["text"] for line in value), evidence


def _observation(value) -> dict:
    if (
        not isinstance(value, Observation)
        or not isinstance(value.caption, str)
        or (
            value.text_kind not in {None, "none", "short", "block"}
            or value.data_visual is not None
            and type(value.data_visual) is not bool
        )
    ):
        raise PipelineError("invalid_model_output", "Invalid visual observation")
    return asdict(value) | {"caption": normalize_document_text(value.caption)}
