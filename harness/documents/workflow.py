"""文档轮次、原件快照和任务租约的事务操作。"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from sqlalchemy import Connection, Double, cast, extract, func, literal, select
from sqlalchemy.dialects.postgresql import insert

from .schema import (
    attempts,
    chunks,
    documents,
    index_items,
    retired_index_generations,
    sources,
)
from .schema import generations as generation_table
from .schema import tasks as task_table
from .store import Store
from .types import PipelineError, Scope, Snapshot, dump, scope_key

IN_FLIGHT = ("pending", "processing", "finalizing")
UNSETTLED_TASKS = ("queued", "running")
# 暂存状态无法解析的任务(毒丸数据):重试上限内按固定间隔重排,超过即结算失败,
# 避免单行坏数据让 worker 无限崩溃循环、卡死队列。
_UNREADABLE_ATTEMPTS = 3
_UNREADABLE_RETRY_SECONDS = 1.0
_CURRENT_TASKS = task_table.join(attempts).join(
    documents, documents.c.current_attempt == attempts.c.id
)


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


class DocumentWorkflow:
    """调用者提供现有事务，适配器调用留在事务之外。"""

    def __init__(
        self, store: Store, *, clock: Callable[[], float] | None = None
    ) -> None:
        """保存存储连接与可选的测试时钟。"""
        self.store = store
        self.clock = clock

    def now(self, conn: Connection) -> float:
        """返回当前时间，注入时钟优先，否则读取数据库的秒级时刻。"""
        if self.clock is not None:
            return self.clock()
        return conn.scalar(
            select(cast(extract("epoch", func.clock_timestamp()), Double))
        )

    def new_attempt(
        self,
        conn: Connection,
        document_id,
        previous,
        revision,
        config,
        resolved,
        remote=None,
    ) -> dict:
        """在同一事务内替换当前轮次并排入主任务，发布由 worker 完成。

        锁契约:调用方必须先在同一事务连接上以 ``FOR UPDATE`` 持有文档行锁
        (见 ``pipeline._document(lock=True)``),否则并发轮次替换会互相覆盖。
        """
        now = self.now(conn)
        attempt_id = uuid4().hex
        if previous:
            changed = conn.execute(
                attempts.update()
                .where(attempts.c.id == previous, attempts.c.status.in_(IN_FLIGHT))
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
            task_table.insert().values(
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
        """把轮次下所有未结算任务置为 skipped，并清空租约期限。"""
        conn.execute(
            task_table.update()
            .where(
                task_table.c.attempt_id == attempt_id,
                task_table.c.state.in_(UNSETTLED_TASKS),
            )
            .values(state="skipped", lease_until=None)
        )

    def cancel_attempt(self, conn: Connection, document, attempt_id: str) -> dict:
        """取消指定轮次的在途任务。

        锁契约:与 ``new_attempt`` 相同,调用方须先以 ``FOR UPDATE`` 持有
        ``document`` 对应的文档行锁,再传入同一事务的连接。
        """
        document_id = document["id"]
        status = conn.scalar(
            select(attempts.c.status).where(
                attempts.c.id == attempt_id, attempts.c.document_id == document_id
            )
        )
        if status is None:
            raise PipelineError("not_found", "Attempt not found")
        if document["current_attempt"] == attempt_id and status in IN_FLIGHT:
            conn.execute(
                attempts.update()
                .where(attempts.c.id == attempt_id)
                .values(status="cancelled", updated_at=self.now(conn))
            )
            self._stop_tasks(conn, attempt_id)
            status = "cancelled"
        return {
            "document_id": document_id,
            "attempt_id": attempt_id,
            "status": status,
        }

    def assert_lease(
        self,
        conn: Connection,
        lease: Lease,
        *,
        lock: bool = True,
        heartbeat: bool = False,
    ):
        """发布前校验轮次、原件与租约。续租允许内存中的快照版本稍后更新。"""
        if lock:
            self.store.lock_document(conn, lease.scope, lease.document)
        now = self.now(conn)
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

    def expired_tasks(self, conn: Connection, now: float):
        """列出租约已过期的运行中任务，锁定对应文档并跳过已被占用的行。"""
        return (
            conn.execute(
                select(
                    task_table.c.attempt_id,
                    task_table.c.key,
                    documents.c.id.label("document_id"),
                )
                .select_from(_CURRENT_TASKS)
                .where(task_table.c.state == "running", task_table.c.lease_until <= now)
                .order_by(task_table.c.lease_until)
                .limit(100)
                .with_for_update(of=documents, skip_locked=True)
            )
            .mappings()
            .all()
        )

    def expired_task(self, conn: Connection, candidate, now: float):
        """在文档行锁内重读候选任务，返回带配置与阶段的完整行。

        若任务已被续租或结算，不再处于过期运行态，则返回 None 交由
        调用方跳过。
        """
        # 用锁定文档后的新快照读取任务，包含刚提交的续租与结算。
        return (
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

    def claim_task(self, conn: Connection, stage: str | None) -> Lease | None:
        """认领一个到期任务并返回租约对象，无可认领时返回 None。

        先按 next_run_at 锁定候选文档行，跳过被写事务占用的文档，随后
        读取任务详情；暂存状态无法解析的毒丸任务交由
        _abandon_unreadable 有限次重排。认领成功后递增投递与租约
        轮次并设置租约期限，主任务同时把轮次置为 processing。
        """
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
                attempts.c.status.in_(IN_FLIGHT),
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
            .where(task_table.c.next_run_at <= self.now(conn))
            .with_for_update(of=documents, skip_locked=True)
        )
        if candidate is None:
            return None
        now = self.now(conn)
        task = (
            conn.execute(
                due.where(documents.c.id == candidate, task_table.c.next_run_at <= now)
            )
            .mappings()
            .one_or_none()
        )
        if task is None:
            return None
        try:
            config = json.loads(task["effective_config"])
            scope = Scope(*json.loads(task["scope"]))
            payload = json.loads(task["payload"] or "null")
        except (ValueError, TypeError, PipelineError) as error:
            self._abandon_unreadable(conn, task, now, error)
            return None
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
            scope,
            task["title"],
            task["source_revision"],
            config,
            payload,
        )

    def _abandon_unreadable(
        self, conn: Connection, task, now: float, error: Exception
    ) -> None:
        """暂存状态无法解析的任务:有限次重排后结算失败,不让坏数据卡死队列。"""
        problem = PipelineError(
            "invalid_payload",
            f"Task state could not be parsed ({type(error).__name__})",
        ).as_dict(task["stage"])
        expired = task["deliveries"] + 1 >= _UNREADABLE_ATTEMPTS
        conn.execute(
            task_table.update()
            .where(
                task_table.c.attempt_id == task["attempt_id"],
                task_table.c.key == task["key"],
            )
            .values(
                deliveries=task_table.c.deliveries + 1,
                lease_until=None,
                next_run_at=now + _UNREADABLE_RETRY_SECONDS,
                error=dump(problem),
                state="failed" if expired else "queued",
            )
        )
        if expired and task["stage"] == "main":
            self.set_attempt_state(
                conn, task["attempt_id"], "failed", problem["stage"], problem
            )

    def renew_lease(self, conn: Connection, lease: Lease) -> None:
        """校验租约有效后把租约期限延长一个完整租约时长。"""
        row = self.assert_lease(conn, lease, heartbeat=True)
        deadline = self.now(conn) + lease.config["tasks"]["lease_seconds"]
        if row["lease_until"] < deadline:
            conn.execute(
                task_table.update()
                .where(
                    task_table.c.attempt_id == lease.attempt,
                    task_table.c.key == lease.key,
                )
                .values(lease_until=deadline)
            )

    def set_phase(self, conn: Connection, lease: Lease, stage: str) -> None:
        """校验租约后更新轮次的当前处理阶段。"""
        self.assert_lease(conn, lease)
        conn.execute(
            attempts.update()
            .where(attempts.c.id == lease.attempt)
            .values(stage=stage, updated_at=self.now(conn))
        )

    def snapshot_input(
        self, conn: Connection, lease: Lease
    ) -> tuple[Snapshot | None, dict]:
        """读取任务输入：已落库的原件快照，或待下载的远程来源描述。

        轮次已有 source_revision 时返回对应快照；远程来源轮次返回
        None 与 remote 描述，由调用方下载后经 bind_snapshot 落库。
        remote 缺失说明轮次数据损坏，抛 invalid_source。
        """
        active = self.assert_lease(conn, lease, lock=False)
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
        remote = json.loads(active["remote_source"] or "null")
        if remote is None:
            # 外部来源轮次必须携带 remote_source;缺失说明轮次数据损坏,显式拒绝而非 TypeError。
            raise PipelineError(
                "invalid_source", "Attempt references a missing remote source"
            )
        return None, remote

    def bind_snapshot(
        self,
        conn: Connection,
        lease: Lease,
        remote: dict,
        fmt: str,
        raw: bytes,
        digest: str,
        resolved: dict,
    ) -> Snapshot:
        """把远程来源首次下载的内容落库为新 revision，并回写轮次与文档。

        校验租约后分配下一个 revision，插入 sources 行，更新轮次的
        source_revision 与解析器结论、文档的 latest_source_revision，
        返回新快照。
        """
        self.assert_lease(conn, lease)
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
                updated_at=self.now(conn),
            )
        )
        conn.execute(
            documents.update()
            .where(documents.c.id == lease.document)
            .values(latest_source_revision=revision)
        )
        return Snapshot(revision, remote["kind"], fmt, raw, remote["url"])

    def set_attempt_state(self, conn: Connection, attempt, status, stage, error=None):
        """更新轮次的状态、阶段与错误信息。"""
        conn.execute(
            attempts.update()
            .where(attempts.c.id == attempt)
            .values(
                status=status,
                stage=stage,
                error=dump(error) if error is not None else None,
                updated_at=self.now(conn),
            )
        )

    @staticmethod
    def settle_task(
        conn: Connection, attempt, key, state, error=None, result_ref=None
    ) -> None:
        """把任务结算为最终状态，清空租约期限并记录错误与产物引用。"""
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

    def requeue_task(
        self, conn: Connection, attempt: str, key: str, delay: float, error: dict
    ) -> None:
        """把任务重排回队列，按退避延迟安排下次运行并记录错误。"""
        conn.execute(
            task_table.update()
            .where(task_table.c.attempt_id == attempt, task_table.c.key == key)
            .values(
                state="queued",
                lease_until=None,
                next_run_at=self.now(conn) + delay,
                error=dump(error),
            )
        )

    def published_input(self, conn: Connection, lease: Lease, *, lock: bool = True):
        """将后续任务绑定到其轮次发布的活动版本及原件快照。"""
        active = self.assert_lease(conn, lease, lock=lock)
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

    def publish(self, conn: Connection, lease: Lease, *, index_ready: bool) -> float:
        """发布本次认领的版本：切换活动版本、提交块与索引条目并结算主任务。

        被替换的旧版本若仍有未提交的索引条目，先登记退役记录供回收器
        重复清理外部写入。返回发布时刻。
        """
        active = self.assert_lease(conn, lease)["active_generation"]
        generation = lease.generation
        now = self.now(conn)
        if active is not None and active != generation:
            # 也登记仍有未提交索引映射的版本，外部请求可能已发出。
            entries = select(index_items.c.id).where(index_items.c.generation == active)
            conn.execute(
                insert(retired_index_generations)
                .from_select(
                    ["generation", "next_cleanup_at", "retired_at"],
                    select(literal(active), literal(now), literal(now)).where(
                        entries.exists()
                    ),
                )
                .on_conflict_do_nothing(
                    index_elements=[retired_index_generations.c.generation]
                )
            )
        conn.execute(
            generation_table.update()
            .where(generation_table.c.id == generation)
            .values(published_at=now, index_ready=index_ready)
        )
        conn.execute(
            documents.update()
            .where(documents.c.id == lease.document)
            .values(active_generation=generation)
        )
        conn.execute(
            chunks.update()
            .where(chunks.c.generation == generation)
            .values(committed_at=now)
        )
        conn.execute(
            index_items.update()
            .where(index_items.c.generation == generation)
            .values(committed=True)
        )
        self.settle_task(
            conn, lease.attempt, lease.key, "succeeded", result_ref=generation
        )
        return now
