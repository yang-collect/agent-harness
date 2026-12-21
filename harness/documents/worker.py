"""持久化任务的认领、租约续期、发布及衍生任务。"""

import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict
from hashlib import sha256
from threading import Event, Thread

from sqlalchemy import Text, and_, any_, func, literal, or_, select
from sqlalchemy.dialects.postgresql import ARRAY, insert
from sqlalchemy.exc import DataError, DBAPIError, NoResultFound
from sqlalchemy.exc import TimeoutError as PoolTimeout

from .adapters import (
    adapter_error,
    image_ocr_lines,
    image_text,
    observation_payload,
    read_image_ocr,
)
from .chunking import fit_chunk, make_chunks
from .fetch import Download
from .index import delete_index_generations
from .markdown_links import code_spans, link_ranges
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
    chunks as chunk_table,
)
from .schema import (
    generations as generation_table,
)
from .schema import (
    image_actions,
    index_items,
    retired_index_generations,
    task_outputs,
)
from .schema import (
    tasks as task_table,
)
from .store import Store
from .types import (
    Adapters,
    Asset,
    Chunk,
    Index,
    IndexItem,
    Parser,
    PipelineError,
    Snapshot,
    dump,
)
from .workflow import UNSETTLED_TASKS, DocumentWorkflow, Lease, LeaseLost

_LOGGER = logging.getLogger(__name__)
_ASSET_REF = re.compile(r"\(asset://([\w.~\-]+)\)")
_URL = re.compile(r"<https?://[^<>\n]++>|(?:https?://|asset://)\S++")
_WORD = re.compile(r"\w")
# 外部索引退役记录的保留期:保留期内按清理间隔重复删除迟到写入,到期移除记录。
_RETIRED_INDEX_RETENTION_SECONDS = 24 * 60 * 60
# 外部索引清理墓碑(未发布版本与失效索引项)的保留期:与退役记录同标准,
# 保留期内按清理间隔重复外部删除迟到写入,到期移除墓碑行,终止无界的外部调用。
_TOMBSTONE_RETENTION_SECONDS = 24 * 60 * 60
# 增值任务为每个块生成的问题数上限:规划与去重两处必须使用同一上限。
_QUESTIONS_PER_CHUNK = 3
# 增值任务按固定条数分批请求模型。
_ENRICHMENT_BATCH_SIZE = 20
# 心跳间隔上限(秒):取租约时长的三分之一与该上限的较小值。
_HEARTBEAT_MAX_INTERVAL_SECONDS = 20
# 回收器单轮处理的墓碑版本与索引项批量。
_CLEANUP_GENERATION_LIMIT = 100
_CLEANUP_INDEX_ITEM_LIMIT = 500
# 回收器的推进间隔与失败退避间隔(秒)。
_CLEANUP_RETRY_SECONDS = 300
_CLEANUP_FAILURE_RETRY_SECONDS = 10
# 渲染扫描页封顶 2400px,PNG 上界远低于此值;单独放宽限额,
# 避免调小的原件限额把高分辨率扫描页整篇判为 source_too_large。
_GENERATED_ASSET_BYTES = 64 * 1024 * 1024


def _chunk_id(generation: str, kind: str, seq: int) -> str:
    """以版本 ID、块类型与类型内序号拼接块 ID，序号补零保持排序稳定。"""
    return f"{generation}/{kind}/{seq:010}"


def _as_chunk(row) -> dict:
    """把块的数据库行转为对外字典，合并 span 并反序列化 JSON 列。"""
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
    """判断剔除链接、裸 URL 与码段后的正文是否还含有文字。

    先汇总链接与码段的位置区间，再逐段检查区间之外的剩余文字是否
    出现单词字符；纯代码块或纯链接返回 False，避免被送入增值任务
    浪费模型调用。
    """
    # 与 schema.has_text 列注释一致:剔除链接、裸 URL 与码段后再判断是否有正文,
    # 避免纯代码块被送入增值任务浪费模型调用。
    excluded = sorted([*link_ranges(body), *code_spans(body)])
    start = 0
    for lo, hi in excluded:
        if lo > start and _WORD.search(_URL.sub("", body[start:lo])):
            return True
        start = max(start, hi)
    return bool(_WORD.search(_URL.sub("", body[start:])))


class Worker:
    def __init__(
        self,
        *,
        workflow: DocumentWorkflow,
        store: Store,
        index: Index | None,
        adapters: Adapters,
        parsers: Mapping[tuple[str, str], Parser],
        select_parser: Callable[[str, dict], dict],
        fetch: Callable[[str], Download],
        max_source_bytes: int,
    ) -> None:
        """保存流水线注入的协作组件与运行参数。"""
        self.workflow = workflow
        self.store = store
        self.index = index
        self.adapters = adapters
        self.parsers = parsers
        self.select_parser = select_parser
        self.fetch = fetch
        self.max_source_bytes = max_source_bytes
        self._next_cleanup = 0.0

    def _reap_expired(self) -> None:
        """收割租约到期的任务，把过期按可重试错误重排或结算失败。

        在文档行锁保护下先列出过期任务，再逐一以锁定后的新快照复核：
        轮次配置无法解析时直接结算失败，否则把 lease_expired 错误交给
        _retry_or_fail 决定重排或终止。
        """
        with self.store.transaction() as conn:
            now = self.workflow.now(conn)
            expired = self.workflow.expired_tasks(conn, now)
            for candidate in expired:
                row = self.workflow.expired_task(conn, candidate, now)
                if row is None:
                    continue
                try:
                    config = json.loads(row["effective_config"])
                except ValueError:
                    # 认领路径已拒绝无法解析的任务;此处兜底直接结算,避免收割崩溃。
                    problem = PipelineError(
                        "invalid_payload", "Task state could not be parsed"
                    ).as_dict(row["attempt_stage"])
                    self.workflow.settle_task(
                        conn, row["attempt_id"], row["key"], "failed", problem
                    )
                    if row["stage"] == "main":
                        self.workflow.set_attempt_state(
                            conn,
                            row["attempt_id"],
                            "failed",
                            problem["stage"],
                            problem,
                        )
                    continue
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
        """先收割过期租约，再认领一个到期任务，无可认领时返回 None。"""
        self._reap_expired()
        with self.store.transaction() as conn:
            return self.workflow.claim_task(conn, stage)

    def _heartbeat(self, lease: Lease, stopped: Event) -> None:
        """在后台线程按固定间隔续租，任务结束或租约丢失时退出。

        续租间隔取租约时长的三分之一与心跳上限的较小值；数据库瞬时
        故障记录后继续重试，租约被他人接走则立即返回。
        """
        interval = min(
            _HEARTBEAT_MAX_INTERVAL_SECONDS, lease.config["tasks"]["lease_seconds"] / 3
        )
        while not stopped.wait(interval):
            try:
                with self.store.transaction() as conn:
                    self.workflow.renew_lease(conn, lease)
            except LeaseLost:
                _LOGGER.debug(
                    "Document task %s lease lost during heartbeat", lease.key
                )
                return
            except (DBAPIError, PoolTimeout):
                _LOGGER.exception("Failed to renew document task lease")

    def run_once(self, stage: str | None = None) -> bool:
        """认领并处理一个到期任务，返回是否实际处理了任务。

        stage 可限定只处理某个阶段；认领成功后启动心跳线程，按阶段
        分派到 _main、_image 或 _enrich，租约丢失只记日志，其余异常
        经 _fail 结算。无论是否认领到任务都会尝试触发回收。
        """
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
            _LOGGER.debug(
                "Document task %s lease lost while executing %s",
                lease.key,
                lease.stage,
            )
        except Exception as error:  # noqa: BLE001 - persist adapter failures at the worker boundary
            self._fail(lease, error)
        finally:
            stopped.set()
            heartbeat.join()
        self._maybe_cleanup()
        return True

    def _phase(self, lease: Lease, stage: str) -> None:
        """在校验租约后更新轮次的当前处理阶段。"""
        with self.store.transaction() as conn:
            self.workflow.set_phase(conn, lease, stage)

    def _snapshot(self, lease: Lease) -> tuple[Snapshot, dict]:
        """复用已保存的原件与解析器版本，首次下载后先持久化再解析。"""
        with self.store.transaction(write=False) as conn:
            snapshot, resolved_or_remote = self.workflow.snapshot_input(conn, lease)
        if snapshot is not None:
            return snapshot, resolved_or_remote
        remote = resolved_or_remote
        download = self.fetch(remote["url"])
        raw = download.data
        if len(raw) > self.max_source_bytes:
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
        resolved = self.select_parser(fmt, lease.config)
        digest = sha256(raw).hexdigest()
        with self.store.transaction() as conn:
            snapshot = self.workflow.bind_snapshot(
                conn, lease, remote, fmt, raw, digest, resolved
            )
        lease.revision = snapshot.revision
        return snapshot, resolved

    def _fits(self, text: str) -> bool:
        """判断文本的 token 数是否不超过索引适配器的输入上限。"""
        return self.index.count_tokens(text) <= self.index.max_tokens

    def _index_enabled(self, lease: Lease) -> bool:
        """读取索引开关，启用时校验适配器能力完整，否则拒绝该配置。

        要求适配器实现全部索引方法且 max_tokens 为正整数；校验通过
        返回 enabled，否则抛 invalid_config。
        """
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
        """主阶段流水线：解析原件、切块、写库并发布，最后安排后续任务。

        流程为复用或下载原件并绑定快照；用钉住的解析器解析并规范化；
        按配置切块，为启用索引的文本块拆出索引正文；在一个事务内写入
        版本、块与资产并暂存索引条目，事务外逐批写外部索引；最后在
        发布事务内切换活动版本，再按有无图片资产登记 images 任务或
        直接规划增值任务。
        """
        snapshot, resolved = self._snapshot(lease)
        if not snapshot.data:
            raise PipelineError("empty_document", "Source is empty")
        if "error" in resolved:
            problem = resolved["error"]
            raise PipelineError(problem["code"], problem["message"])
        parser = self.parsers.get((resolved["name"], resolved["version"]))
        if parser is None:
            raise PipelineError(
                "invalid_config", "The pinned parser version is unavailable"
            )
        parsed = normalize(
            parser.read(snapshot),
            snapshot,
            self.fetch,
            self.max_source_bytes,
            generated_max_bytes=max(self.max_source_bytes, _GENERATED_ASSET_BYTES),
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
                # parent 以 chunks 列表下标回指(即 piece.parent),而非 kind 内
                # 的 seq:文本块被 fit_chunk 拆成多行后,seq 与列表下标已分离。
                if piece.kind == "parent":
                    parents[offset] = chunk_id
                body = parsed.markdown[slice(*piece.span)]
                row = {
                    "id": chunk_id,
                    "generation": generation,
                    "kind": piece.kind,
                    "seq": seq,
                    "body": body,
                    "has_text": _has_text(body),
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
            self.workflow.assert_lease(conn, lease)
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
            now = self.workflow.publish(conn, lease, index_ready=bool(items))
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
                self.workflow.set_attempt_state(
                    conn, lease.attempt, "processing", "images"
                )
            else:
                self._plan_enrichment(conn, lease.attempt, generation, lease.config)

    @staticmethod
    def _insert_chunks(conn, rows: list[dict]) -> None:
        """批量插入块行，行数据未携带任务归属时以 None 补齐归属字段。"""
        if rows:
            conn.execute(
                chunk_table.insert(),
                [{"task_key": None, "lease_epoch": None, **row} for row in rows],
            )

    @staticmethod
    def _stage_items(conn, lease: Lease, items: list[IndexItem]) -> None:
        """把待写外部索引的条目标识连同当前任务归属暂存入库。"""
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
            # 外部索引写入在事务外且较慢,每批之前确认租约仍有效:
            # 失去租约就停止后续批次,避免已让位的投递继续写索引。
            with self.store.transaction(write=False) as conn:
                self.workflow.assert_lease(conn, lease, lock=False)
            batch = items[i : i + size]
            self.index.upsert(batch)
            if not self.index.verify([item.id for item in batch]):
                raise PipelineError(
                    "index_not_ready", "Index batch is not readable", retryable=True
                )

    def _retry_or_fail(
        self, conn, attempt, key, stage, deliveries, config, generation, error
    ) -> None:
        """按错误可重试性与投递次数决定重排任务或结算失败。

        可重试且未超出投递上限时按退避间隔重排，主任务同时把轮次置回
        processing 并记录出错阶段；否则结算为 failed，图片任务先尝试
        把已保存的产物恢复为可读块，恢复失败才把错误改记为
        image_recovery_failed。
        """
        task = config["tasks"]
        if error["retryable"] and deliveries < task["max_deliveries"]:
            delays = task["retry_delay_seconds"]
            delay = delays[min(deliveries - 1, len(delays) - 1)] if delays else 0
            self.workflow.requeue_task(conn, attempt, key, delay, error)
            if stage == "main":
                self.workflow.set_attempt_state(
                    conn, attempt, "processing", error["stage"], error
                )
        else:
            result = None
            if stage == "images":
                try:
                    # 用 savepoint 包住恢复:恢复失败只回滚恢复写入,外层事务
                    # 仍能把任务结算为 failed;但 DataError 已使连接失效时无法
                    # 回滚续跑,只能整体重抛。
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
            self.workflow.settle_task(conn, attempt, key, "failed", error, result)
            if stage == "main":
                self.workflow.set_attempt_state(
                    conn, attempt, "failed", error["stage"], error
                )
            else:
                self._advance(conn, attempt, stage, generation, config)

    def _fail(self, lease: Lease, error: Exception) -> None:
        """把任务执行中的异常结算入库，租约已丢失则放弃结算。

        校验租约并读取任务行，把异常转换为阶段错误后交给
        _retry_or_fail；非 PipelineError 的异常额外记录警告，便于
        排查编程缺陷。
        """
        try:
            with self.store.transaction() as conn:
                row = self.workflow.assert_lease(conn, lease)
                stage = row["stage"] if lease.stage == "main" else lease.stage
                problem = adapter_error(error, stage).as_dict(stage)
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
            _LOGGER.debug(
                "Document task %s lease lost before failure settlement", lease.key
            )
            return
        if not isinstance(error, PipelineError):
            _LOGGER.warning(
                "Document task %s failed during %s: %s",
                lease.key,
                stage,
                problem["message"],
                exc_info=error,
            )

    def _advance(self, conn, attempt, stage, generation, config) -> None:
        """阶段内任务全部结算（失败也计入）后推进轮次状态。

        仍有未结算任务时直接返回；images 阶段转入增值任务规划，
        enrichment 阶段把轮次置为 completed。
        """
        # 当前阶段所有任务都结算后推进，任务失败也计入结算。
        pending = conn.scalar(
            select(
                select(task_table.c.key)
                .where(
                    task_table.c.attempt_id == attempt,
                    task_table.c.stage == stage,
                    task_table.c.state.in_(UNSETTLED_TASKS),
                )
                .exists()
            )
        )
        if pending:
            return
        if stage == "images":
            self._plan_enrichment(conn, attempt, generation, config)
        elif stage == "enrichment":
            self.workflow.set_attempt_state(conn, attempt, "completed", "done")

    def _plan_enrichment(
        self, conn, attempt: str, generation: str, config: dict
    ) -> None:
        """按增值配置为已提交块登记 summary、wiki、questions、graph 任务。

        候选只取已提交且有正文的 text 与 image_ocr 块；questions 依赖
        外部索引，未启用时跳过，并按固定批量分组；适配器缺失的能力
        登记空 payload 的占位任务，运行期快速失败留痕。登记完成后按
        有无任务把轮次置为 finalizing 或 completed。
        """
        settings = config["enrichment"]
        tasks = []
        if any(settings.values()):
            rows = conn.execute(
                select(
                    chunk_table.c.id,
                    chunk_table.c.kind,
                    chunk_table.c.index_ready,
                )
                .select_from(chunks_with_assets)
                .where(
                    chunk_table.c.generation == generation,
                    chunk_table.c.committed_at.is_not(None),
                    chunk_table.c.kind.in_(("text", "image_ocr")),
                    # has_text 在块写入时预计算,锁内只做列过滤。
                    chunk_table.c.has_text,
                )
                .order_by(*reading_order())
            ).mappings()
            eligible = [
                (row["id"], row["kind"], row["index_ready"]) for row in rows
            ]
            ids = [item[0] for item in eligible]
            wanted: list[tuple[str, list[str]]] = []
            if ids and settings["summary"]:
                wanted.append(("summary", ids))
            if ids and settings["wiki"]:
                wanted.append(("wiki", ids))
            # 问题以派生索引条目入库,依赖索引适配器;未启用索引时在规划期跳过,
            # 避免登记运行期必败的任务。
            if settings["questions"] and config["index"]["enabled"]:
                targets = [
                    chunk_id
                    for chunk_id, kind, ready in eligible
                    if kind == "text" and ready
                ]
                wanted.extend(
                    (
                        f"questions/{i // _ENRICHMENT_BATCH_SIZE}",
                        targets[i : i + _ENRICHMENT_BATCH_SIZE],
                    )
                    for i in range(0, len(targets), _ENRICHMENT_BATCH_SIZE)
                )
            if settings["graph"]:
                wanted.extend((f"graph/{chunk_id}", [chunk_id]) for chunk_id in ids)
            # 适配器缺失(如未配置 --document-model)的能力不逐块生成必败任务,
            # 只登记一个空 payload 的占位任务(每 kind 去重):认领后在 _enrich
            # 处以 adapter_unavailable(不可重试)快速结算为 failed,在任务统计
            # 中显式留痕而非静默缺失;配置缺口另由启动期警告暴露。
            for key, payload in wanted:
                kind = key.split("/", 1)[0]
                if getattr(self.adapters, kind, None) is None:
                    if all(existing.split("/", 1)[0] != kind for existing, _ in tasks):
                        tasks.append((kind, []))
                else:
                    tasks.append((key, payload))
        if tasks:
            now = self.workflow.now(conn)
            conn.execute(
                insert(task_table)
                .values(attempt_id=attempt, stage="enrichment", next_run_at=now)
                .on_conflict_do_nothing(
                    index_elements=[task_table.c.attempt_id, task_table.c.key]
                ),
                [{"key": key, "payload": dump(payload)} for key, payload in tasks],
            )
        self.workflow.set_attempt_state(
            conn,
            attempt,
            "finalizing" if tasks else "completed",
            "enrichment" if tasks else "done",
        )

    def _finish(
        self, conn, lease, generation, state, output, error=None, *, publish_items=True
    ):
        """记录任务产物、提交暂存索引条目并结算任务，随后推进轮次。

        output 非空时写入 task_outputs；publish_items 为真时把本次
        租约暂存的索引条目标记为已提交，有提交则同步置版本的
        index_ready；最后结算任务并检查阶段是否全部完成。
        """
        self.workflow.published_input(conn, lease)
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
        self.workflow.settle_task(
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
        """把衍生文本按索引上限切块，生成指回源块的派生索引条目。"""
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
        except Exception as error:
            problem = adapter_error(error, "images").as_dict("images")
            if not isinstance(error, PipelineError):
                # 编程错误类异常与适配器故障分开留痕，便于定位代码缺陷。
                _LOGGER.warning(
                    "Image action %s failed: %s",
                    action,
                    problem["message"],
                    exc_info=error,
                )
            value = {
                "state": "failed",
                "error": problem,
            }
        results[action] = value
        # 只持久化终态结果:可重试的失败不落库,留给下一次投递重试;
        # 成功与不可重试失败落库,后续投递直接复用,不会重跑该动作。
        if value["state"] == "succeeded" or not value["error"]["retryable"]:
            with self.store.transaction() as conn:
                self.workflow.published_input(conn, lease)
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
        """加载图片任务的资产与已保存动作，交由 _process_image 处理。"""
        with self.store.transaction(write=False) as conn:
            generation = self.workflow.published_input(conn, lease, lock=False)["id"]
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
        """读取该图片任务已持久化的动作结果，按动作名返回反序列化字典。"""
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
        ocr, ocr_evidence = read_image_ocr(actions, asset["key"], locations)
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
        """构造图片衍生块的入库行，evidence 由引文与位置配对组成。"""
        return {
            "id": chunk_id,
            "generation": generation,
            "kind": kind,
            "seq": 0,
            "body": body,
            "has_text": _has_text(body),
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
        """提交暂存的图片块行，分配各类型连续递增的顺序号并写入提交时间。

        先一次性读取各类型已提交的基数再顺序分配，避免逐行计数；
        index_ready 与传入的 indexed 取交集，索引写入失败时保留块但
        不标记为可检索。
        """
        # 并行图片任务可先暂存，再在文档行锁内分配已提交的顺序号。
        # 顺序号按 (generation, kind) 连续递增:先一次性读取各 kind 已提交的
        # 基数,再顺序分配,避免每行各做一次 COUNT 扫描。
        kinds = {row["kind"] for row in rows}
        counters = (
            dict(
                conn.execute(
                    select(chunk_table.c.kind, func.count())
                    .where(
                        chunk_table.c.generation == generation,
                        chunk_table.c.kind.in_(kinds),
                        chunk_table.c.committed_at.is_not(None),
                    )
                    .group_by(chunk_table.c.kind)
                ).all()
            )
            if kinds
            else {}
        )
        now = self.workflow.now(conn)
        for row in rows:
            counters[row["kind"]] = counters.get(row["kind"], 0) + 1
            conn.execute(
                chunk_table.update()
                .where(chunk_table.c.id == row["id"])
                .values(
                    seq=counters[row["kind"]],
                    committed_at=now,
                    index_ready=and_(chunk_table.c.index_ready, indexed),
                )
            )

    def _process_image(self, lease, generation, asset, saved) -> None:
        """执行图片的观察、描述与 OCR 动作，产出可读块并结算任务。

        smartocr 策略先做一次视觉观察再决定是否 OCR，扫描页直接 OCR；
        动作结果优先复用已保存的终态，可重试失败且未超投递上限时抛出
        留待下次投递。产出写为暂存块并视配置生成派生索引条目，索引
        写入成功才在结算事务内提交块并发布产物。
        """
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
                    observation_payload,
                )
                observed = actions["observe"].get("value", {})
            if options["caption"] and observed.get("caption", "").strip():
                outputs["image_caption"] = observed["caption"].strip()
            if asset.kind != "scanned_page":
                text_kind, data_visual = (
                    observed.get("text_kind"),
                    observed.get("data_visual"),
                )
                # 仅观察判定为整段文字(block)或数据图(data_visual)才 OCR,
                # 「short」标签类不 OCR;观察缺失或无法判读(unknown)时按
                # ocr_on_unobserved 兜底,避免对普通配图浪费 OCR。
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
                image_text,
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
                image_ocr_lines if recognize_lines else image_text,
            )
        else:
            actions["ocr"] = {"state": "skipped"}
        ocr, ocr_evidence = read_image_ocr(actions, asset.key, asset.location)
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
                    problem = adapter_error(error, "images")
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
            self.workflow.published_input(conn, lease)
            self._insert_chunks(conn, chunks)
            self._stage_items(conn, lease, items)
        indexed = True
        try:
            if items:
                self._write_index(lease, items)
        except LeaseLost:
            raise
        except Exception as error:
            problem = adapter_error(error, "images")
            if (
                problem.retryable
                and lease.deliveries < lease.config["tasks"]["max_deliveries"]
            ):
                raise problem from error
            indexed = False
            errors.append(problem.as_dict("images"))
        with self.store.transaction() as conn:
            self.workflow.published_input(conn, lease)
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
        """按任务类型执行增值适配器，保存产物并结算任务成功。

        payload 引用的块缺失时按失去租约处理，留给收割重排；questions
        校验模型输出为每块的字符串列表，去重限量后生成派生索引条目；
        summary、wiki 与 graph 的结果写入 task_outputs。
        """
        kind = lease.key.split("/", 1)[0]
        fn = getattr(self.adapters, kind)
        if fn is None:
            raise PipelineError(
                "adapter_unavailable", f"Enrichment adapter is unavailable: {kind}"
            )
        with self.store.transaction(write=False) as conn:
            generation = self.workflow.published_input(conn, lease, lock=False)["id"]
            rows = conn.execute(
                select(chunk_table).where(
                    chunk_table.c.id == any_(literal(lease.payload, ARRAY(Text))),
                    chunk_table.c.generation == generation,
                    chunk_table.c.committed_at.is_not(None),
                )
            ).mappings()
            by_id = {row["id"]: row for row in rows}
            # payload 引用的块必须全部属于当前发布版本;缺失说明暂存数据与租约
            # 已不一致(如暂存被回收)。按失去租约处理,留给过期收割重排,
            # 不在此结算。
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
            questions = fn(chunks, _QUESTIONS_PER_CHUNK)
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
                unique = list(
                    dict.fromkeys(q.strip() for q in values if q.strip())
                )[:_QUESTIONS_PER_CHUNK]
                for i, question in enumerate(unique):
                    items.extend(
                        self._derived_items(
                            lease, generation, chunk_id, question, f"{pos}/{i}"
                        )
                    )
                value[chunk_id] = unique
        if items:
            with self.store.transaction() as conn:
                self.workflow.published_input(conn, lease)
                self._stage_items(conn, lease, items)
            self._write_index(lease, items)
        with self.store.transaction() as conn:
            self._finish(conn, lease, generation, "succeeded", value)

    def _maybe_cleanup(self) -> None:
        """按最小间隔触发回收，失败只记录异常，不影响任务处理。"""
        now = time.monotonic()
        if now < self._next_cleanup:
            return
        self._next_cleanup = now + _CLEANUP_FAILURE_RETRY_SECONDS
        try:
            self.cleanup()
        except Exception:
            _LOGGER.exception("Failed to clean staged document results")

    def cleanup(self) -> None:
        """执行一轮回收，清理退役索引、未发布版本与失效的暂存产物。"""
        self._cleanup_retired_index()
        now, generations, entries = self._stale_candidates()
        persistent_tombstone = (
            self.index is not None and self.index.external_state
        )
        for generation, tombstoned_at in generations:
            self._cleanup_generation(
                now, generation, tombstoned_at, persistent_tombstone
            )
        self._cleanup_index_entries(now, entries, persistent_tombstone)
        self._cleanup_staged_chunks()

    def _stale_candidates(self) -> tuple[float, list, list]:
        """收集待回收的未发布代与失效索引项;裸只读连接,不含写事务。"""
        with self.store.connection() as conn:
            now = self.workflow.now(conn)
            # 租约过期先由认领流程在文档行锁内结算。回收器只处理已失效的认领，
            # 避免把正在提交事务的发布产物判为过期暂存。
            generations = conn.execute(
                select(
                    generation_table.c.id, generation_table.c.tombstoned_at
                )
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
                .limit(_CLEANUP_GENERATION_LIMIT)
            ).all()
            entries = conn.execute(
                select(index_items.c.id, index_items.c.tombstoned_at)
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
                    ~select(retired_index_generations.c.generation)
                    .where(
                        retired_index_generations.c.generation
                        == index_items.c.generation
                    )
                    .exists(),
                    index_items.c.committed.is_(False),
                    index_items.c.cleanup_at <= now,
                    or_(
                        task_table.c.state != "running",
                        task_table.c.lease_epoch != index_items.c.lease_epoch,
                    ),
                )
                .order_by(index_items.c.cleanup_at, index_items.c.id)
                .limit(_CLEANUP_INDEX_ITEM_LIMIT)
            ).all()
        return now, generations, entries

    def _cleanup_generation(
        self, now: float, generation: str, tombstoned_at, persistent_tombstone: bool
    ) -> None:
        """回收未发布版本：先删外部索引，再清理库内块、资产与版本行。

        外部删除失败时本轮跳过，留下次重试；无持久墓碑或保留期已过时
        直接删除版本行，否则清空大字段并保留墓碑行，供后续重复删除
        迟到的外部写入。
        """
        # 外部索引可能在首次清理之后收到迟到写入，保留标记供后续再次删除。
        if self.index is not None:
            try:
                self.index.delete_generation(generation)
            except Exception:
                _LOGGER.exception(
                    "Index cleanup failed for unpublished generation %s", generation
                )
                return
        with self.store.transaction() as conn:
            delete_index_generations(conn, [generation])
            conn.execute(
                chunk_table.delete().where(chunk_table.c.generation == generation)
            )
            conn.execute(
                asset_table.delete().where(asset_table.c.generation == generation)
            )
            if not persistent_tombstone:
                conn.execute(
                    generation_table.delete().where(
                        generation_table.c.id == generation
                    )
                )
            elif (
                tombstoned_at is not None
                and now >= tombstoned_at + _TOMBSTONE_RETENTION_SECONDS
            ):
                # 保留期已过:迟到写入窗口早已结束,移除墓碑行终止外部删除循环。
                conn.execute(
                    generation_table.delete().where(
                        generation_table.c.id == generation
                    )
                )
            else:
                conn.execute(
                    generation_table.update()
                    .where(generation_table.c.id == generation)
                    .values(
                        markdown="",
                        metadata="{}",
                        cleanup_at=now + _CLEANUP_RETRY_SECONDS,
                        # 首次落墓碑时登记时刻;之后保持原值,保留期从首次起算。
                        tombstoned_at=(
                            tombstoned_at if tombstoned_at is not None else now
                        ),
                    )
                )

    def _cleanup_index_entries(
        self, now: float, entries: list, persistent_tombstone: bool
    ) -> None:
        """回收失效索引项：先外部删除，再按墓碑策略清理库内记录。

        保留期已过的条目直接删除；其余条目在无持久墓碑时删除，否则
        保留并顺延下次清理时间，重复删除迟到的外部写入。
        """
        if not entries:
            return
        if self.index is not None:
            self.index.delete([entry for entry, _ in entries])
        with self.store.transaction() as conn:
            expired = {
                entry
                for entry, tombstoned_at in entries
                if tombstoned_at is not None
                and now >= tombstoned_at + _TOMBSTONE_RETENTION_SECONDS
            }
            surviving = [entry for entry, _ in entries if entry not in expired]
            if expired:
                conn.execute(
                    index_items.delete().where(index_items.c.id.in_(expired))
                )
            if not persistent_tombstone:
                conn.execute(
                    index_items.delete().where(index_items.c.id.in_(surviving))
                )
            elif surviving:
                conn.execute(
                    index_items.update()
                    .where(index_items.c.id.in_(surviving))
                    .values(
                        cleanup_at=now + _CLEANUP_RETRY_SECONDS,
                        # 首次落墓碑时登记时刻;之后保持原值,保留期从首次起算。
                        tombstoned_at=func.coalesce(
                            index_items.c.tombstoned_at, now
                        ),
                    )
                )

    def _cleanup_staged_chunks(self) -> None:
        """删除归属任务已不在运行或租约轮次不符的未提交暂存块。"""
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

    def _cleanup_retired_index(self) -> None:
        """按保留期重复删除退役版本的外部索引写入，到期移除登记。

        内部索引在锁定登记行后于同一事务内清理；外部索引在事务外
        逐个删除，成功则顺延下次清理并在保留期后移除登记，失败则按
        失败退避间隔重排。
        """
        if self.index is None:
            return
        external = self.index.external_state
        retired = retired_index_generations
        with self.store.transaction(write=not external) as conn:
            due = (
                select(retired)
                .where(retired.c.next_cleanup_at <= self.workflow.now(conn))
                .order_by(retired.c.next_cleanup_at, retired.c.generation)
                .limit(_CLEANUP_GENERATION_LIMIT)
            )
            if not external:
                generations = conn.scalars(
                    due.with_only_columns(retired.c.generation).with_for_update(
                        skip_locked=True
                    )
                ).all()
                if generations:
                    delete_index_generations(conn, generations)
                    conn.execute(
                        retired.delete().where(retired.c.generation.in_(generations))
                    )
                return
            candidates = conn.execute(due).all()

        for generation, scheduled, retired_at in candidates:
            deleted = False
            try:
                self.index.delete_generation(generation)
                deleted = True
            except Exception:
                _LOGGER.exception(
                    "Index cleanup failed for retired generation %s", generation
                )
            with self.store.transaction() as conn:
                now = self.workflow.now(conn)
                record = retired.update().where(retired.c.generation == generation)
                if deleted:
                    # 重复删除成功时延长清理间隔，包括另一 worker 已安排重试的情况。
                    conn.execute(
                        record.values(
                            next_cleanup_at=func.greatest(
                                retired.c.next_cleanup_at,
                                now + _CLEANUP_RETRY_SECONDS,
                            )
                        )
                    )
                    delete_index_generations(conn, [generation])
                    # 保留期到期后移除登记,不再为该版本持续产生外部删除调用。
                    if now >= retired_at + _RETIRED_INDEX_RETENTION_SECONDS:
                        conn.execute(
                            retired.delete().where(
                                retired.c.generation == generation
                            )
                        )
                else:
                    conn.execute(
                        record.where(retired.c.next_cleanup_at == scheduled).values(
                            next_cleanup_at=now + _CLEANUP_FAILURE_RETRY_SECONDS
                        )
                    )
