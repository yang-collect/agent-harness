"""将云端 Skill 的变更同步到每个用户本地的 Skill 目录。"""

import json
import re
import shutil
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

from sqlalchemy import (
    URL,
    CheckConstraint,
    Column,
    Connection,
    Engine,
    Integer,
    MetaData,
    Table,
    Text,
    create_engine,
    select,
)
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateTable

from harness._internal.http import NoRedirects

from .registry import SkillError, SkillRegistry

_SKILL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
# 响应、批次条目与单条 Skill 文本的大小上限,与 Nacos 客户端防护标准一致,
# 防范异常或恶意的超大资源。
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_MARKDOWN_BYTES = 2 * 1024 * 1024
_MAX_CHANGE_ENTRIES = 500
# 保留最近几版快照目录:当前版本之外的历史版本给仍打开旧版注册表的调用方
# 留出宽限窗口,更早的目录在发布成功后惰性回收,避免磁盘占用随同步次数无界增长。
_SNAPSHOT_KEEP = 3
_STATE = Table(
    "current_snapshot",
    MetaData(),
    Column("id", Integer, primary_key=True),
    Column("revision", Integer, nullable=False),
    Column("directory", Text, nullable=False),
    CheckConstraint("id = 1"),
)


class SkillSyncError(SkillError):
    """无法获取或应用云端变更批次。"""


class _RevisionMismatch(SkillSyncError):
    """批次的基准版本与本地当前版本不一致。"""


@dataclass(frozen=True, slots=True)
class SkillChange:
    """对某个稳定云端 ID 的 SKILL.md 做全量替换；markdown 为 None 时表示删除。"""

    skill_id: str
    markdown: str | None


@dataclass(frozen=True, slots=True)
class SkillChanges:
    """单个用户的增量变更批次。"""

    base_revision: int
    revision: int
    changes: tuple[SkillChange, ...] = ()


class CloudSkillsClient:
    """拉取或接收变更，并在每次 Agent 运行时加载不可变的注册表。"""

    def __init__(
        self,
        base_url: str,
        cache_dir: str | Path,
        *,
        token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        """校验并保存服务端地址、缓存目录、鉴权 Token 与请求超时。

        base_url 必须是不含凭据、查询串和片段的 HTTP(S) URL。
        """
        url = urlsplit(base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Cloud Skills base_url must be an HTTP(S) URL without credentials, query, or fragment"
            )
        self._base_url = base_url.rstrip("/")
        self._cache_dir = Path(cache_dir).expanduser().resolve()
        self._token = token
        self._timeout = timeout

    def sync(self, user_id: str) -> int:
        """获取缓存版本之后的增量变更，并返回当前生效的版本号。"""
        root = self._user_directory(user_id)
        revision, _ = self._cached_snapshot(root)
        try:
            return self.apply_changes(user_id, self._fetch(user_id, revision))
        except _RevisionMismatch:
            # 拉取期间，并发更新可能已经推进了本地版本。
            current, _ = self._cached_snapshot(root)
            if current == revision:
                raise
            return self.apply_changes(user_id, self._fetch(user_id, current))

    def apply_changes(self, user_id: str, batch: SkillChanges) -> int:
        """将推送来的批次作为一个整体应用；此前打开的注册表仍然有效。"""
        root = self._user_directory(user_id)
        _validate_changes(batch)
        snapshot = None
        published = False
        try:
            root.mkdir(parents=True, exist_ok=True)
            # 先在短读事务中取得基准版本:快照构建的文件 IO 不占用写锁。
            with _state_engine(root / "state.sqlite3").begin() as connection:
                connection.execute(CreateTable(_STATE, if_not_exists=True))
                revision, previous = _snapshot(connection, root)
            if batch.revision <= revision:
                return revision
            if batch.base_revision != revision:
                raise _RevisionMismatch(
                    f"Skill changes require base revision {batch.base_revision}, but local revision is {revision}"
                )

            # 在新目录里应用变更，让已创建的注册表继续读取原快照。
            snapshot = Path(mkdtemp(prefix="snapshot-", dir=root))
            if previous is not None:
                shutil.copytree(previous, snapshot, dirs_exist_ok=True)
            _write_changes(snapshot, batch.changes)
            registry = SkillRegistry(snapshot)
            # 数量不一致说明 YAML 元数据中存在重名 Skill，按名称加载会产生歧义。
            if len(registry.list_skills()) != len(list(snapshot.iterdir())):
                raise SkillSyncError(
                    "Multiple cloud Skills have the same name in their YAML metadata"
                )

            # 写锁内只校验基准版本未变并提交指针;构建期间被并发推进的批次
            # 按版本冲突处理,交由调用方按新基准重试。
            with _state_engine(root / "state.sqlite3").begin() as connection:
                connection.execute(CreateTable(_STATE, if_not_exists=True))
                # SQLAlchemy 默认开启 deferred 事务,首条写语句才取写锁,会让
                # 「校验基准版本→提交指针」失去原子性;显式 BEGIN IMMEDIATE
                # 立即取写锁,并发发布方才不会同时通过校验。
                connection.exec_driver_sql("BEGIN IMMEDIATE")
                current, _ = _snapshot(connection, root)
                if current != revision:
                    raise _RevisionMismatch(
                        f"Skill changes require base revision {revision}, but local revision is {current}"
                    )
                # 文件校验通过后，事务提交时才对其他读取者公开新版本。
                connection.execute(
                    _STATE.insert()
                    .prefix_with("OR REPLACE")
                    .values(id=1, revision=batch.revision, directory=snapshot.name)
                )
            published = True
            _cleanup_snapshots(root, snapshot.name)
            return batch.revision
        except SkillSyncError:
            raise
        except (OSError, SQLAlchemyError, SkillError, UnicodeError) as error:
            raise SkillSyncError(
                f"Could not apply cloud Skill revision {batch.revision}: {error}"
            ) from error
        finally:
            if snapshot is not None and not published:
                shutil.rmtree(snapshot, ignore_errors=True)

    def registry(self, user_id: str) -> SkillRegistry:
        """打开用户当前的本地快照，离线时同样可用。"""
        _, directory = self._cached_snapshot(self._user_directory(user_id))
        return SkillRegistry(directory if directory is not None else ())

    def _user_directory(self, user_id: str) -> Path:
        """校验 user_id 后返回其在本端点下按哈希隔离的缓存目录。"""
        if not isinstance(user_id, str) or not user_id.strip():
            raise SkillSyncError("Cloud Skill sync requires a nonempty user_id")
        # 按端点和用户划分缓存，隔离同一用户在不同服务端的数据。
        scope = sha256(f"{self._base_url}\0{user_id}".encode()).hexdigest()
        return self._cache_dir / scope

    def _cached_snapshot(self, root: Path) -> tuple[int, Path | None]:
        """读取本地缓存的当前快照，返回 (版本号, 快照目录) 元组。

        状态库文件尚不存在时返回 (0, None)；读取失败包装为
        SkillSyncError。
        """
        database = root / "state.sqlite3"
        if not database.is_file():
            return 0, None
        try:
            with _state_engine(database).begin() as connection:
                connection.execute(CreateTable(_STATE, if_not_exists=True))
                return _snapshot(connection, root)
        except SQLAlchemyError as error:
            raise SkillSyncError(
                f"Could not read cached Skill revision: {error}"
            ) from error

    def _fetch(self, user_id: str, revision: int) -> SkillChanges:
        """从云端拉取指定版本之后的增量变更批次。

        请求可带 Bearer Token 鉴权，禁用重定向并限制响应大小；网络、
        HTTP、JSON 解析与格式错误统一包装为 SkillSyncError。
        """
        query = urlencode({"user_id": user_id, "after_revision": revision})
        headers = {"Accept": "application/json"}
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        request = Request(
            f"{self._base_url}/v1/skills/changes?{query}", headers=headers
        )
        try:
            # 禁止跟随重定向，避免变更请求被悄悄转发到别处。
            with build_opener(NoRedirects).open(
                request, timeout=self._timeout
            ) as response:
                # 多读一个字节,用于判断响应是否超出大小上限。
                payload = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(payload) > _MAX_RESPONSE_BYTES:
                raise SkillSyncError("Cloud Skill changes exceed the size limit")
            data = json.loads(payload)
            if not isinstance(data["changes"], list):
                raise TypeError("changes must be an array")
            return SkillChanges(
                data["base_revision"],
                data["revision"],
                tuple(
                    SkillChange(change["skill_id"], change["markdown"])
                    for change in data["changes"]
                ),
            )
        except (OSError, HTTPException, ValueError, TypeError, KeyError) as error:
            raise SkillSyncError(
                f"Could not fetch cloud Skill changes: {error}"
            ) from error


def _cleanup_snapshots(root: Path, current: str) -> None:
    """发布成功后回收超出保留窗口的旧快照目录;回收失败不影响发布结果。

    按目录 mtime 新者优先保留;并发构建中的新快照目录必然最新,不会被选中。
    """
    try:
        candidates = [
            path
            for path in root.glob("snapshot-*")
            if path.is_dir() and path.name != current
        ]
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        for path in candidates[_SNAPSHOT_KEEP - 1 :]:
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _state_engine(database: Path) -> Engine:
    """为快照状态库创建禁用连接池的 SQLite 引擎，随上下文即开即关。"""
    return create_engine(
        URL.create("sqlite+pysqlite", database=str(database)),
        poolclass=NullPool,
        hide_parameters=True,
    )


def _snapshot(connection: Connection, root: Path) -> tuple[int, Path | None]:
    """读取当前快照的版本号和目录；尚无快照时返回 (0, None)。"""
    row = connection.execute(
        select(_STATE.c.revision, _STATE.c.directory).where(_STATE.c.id == 1)
    ).one_or_none()
    if row is None:
        return 0, None
    revision, directory = row
    return revision, root / directory


def _validate_changes(batch: SkillChanges) -> None:
    """校验变更批次的版本号以及每条变更的合法性。"""
    if (
        type(batch.base_revision) is not int
        or type(batch.revision) is not int
        # 版本号必须落在 SQLite 有符号整数范围内；同版本批次不允许携带变更。
        or not 0 <= batch.base_revision <= batch.revision <= 2**63 - 1
        or (batch.base_revision == batch.revision and batch.changes)
    ):
        raise SkillSyncError("Invalid cloud Skill revisions")

    if len(batch.changes) > _MAX_CHANGE_ENTRIES:
        raise SkillSyncError("Too many cloud Skill changes in one batch")

    seen = set()
    for change in batch.changes:
        skill_id = change.skill_id
        if not isinstance(skill_id, str) or _SKILL_ID.fullmatch(skill_id) is None:
            raise SkillSyncError(f"Invalid cloud Skill ID: {skill_id!r}")
        if skill_id in seen:
            raise SkillSyncError(f"Duplicate cloud Skill ID: {skill_id!r}")
        if change.markdown is not None and not isinstance(change.markdown, str):
            raise SkillSyncError(
                f"Cloud Skill {skill_id!r} requires Markdown text or null"
            )
        if change.markdown is not None and len(
            change.markdown.encode("utf-8", errors="replace")
        ) > _MAX_MARKDOWN_BYTES:
            raise SkillSyncError(
                f"Cloud Skill {skill_id!r} markdown exceeds the size limit"
            )
        seen.add(skill_id)


def _write_changes(snapshot: Path, changes: tuple[SkillChange, ...]) -> None:
    """把变更写入快照目录；markdown 为 None 时删除对应的 Skill 目录。"""
    for change in changes:
        directory = snapshot / f"skill-{change.skill_id}"
        if change.markdown is not None:
            directory.mkdir(exist_ok=True)
            (directory / "SKILL.md").write_text(change.markdown, encoding="utf-8")
        elif directory.exists():
            shutil.rmtree(directory)
