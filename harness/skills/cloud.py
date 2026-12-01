"""Synchronize cloud Skill changes into per-user local Skill directories."""

import json
import re
import shutil
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

from harness._internal.http import NoRedirects

from .registry import SkillError, SkillRegistry

_SKILL_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
_CREATE_STATE = """
CREATE TABLE IF NOT EXISTS current_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    revision INTEGER NOT NULL,
    directory TEXT NOT NULL
)
"""


class SkillSyncError(SkillError):
    """The cloud change batch could not be fetched or applied."""


class _RevisionMismatch(SkillSyncError):
    pass


@dataclass(frozen=True, slots=True)
class SkillChange:
    """A complete SKILL.md replacement or a deletion for a stable cloud ID."""

    skill_id: str
    markdown: str | None


@dataclass(frozen=True, slots=True)
class SkillChanges:
    """An incremental change batch for one user."""

    base_revision: int
    revision: int
    changes: tuple[SkillChange, ...] = ()


class CloudSkillsClient:
    """Pull or accept changes and load an immutable registry for each Agent run."""

    def __init__(
        self,
        base_url: str,
        cache_dir: str | Path,
        *,
        token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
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
        """Fetch changes since the cached revision and return the active revision."""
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
        """Apply a pushed batch as a unit. Previously opened registries remain valid."""
        root = self._user_directory(user_id)
        _validate_changes(batch)
        snapshot = None
        published = False
        try:
            root.mkdir(parents=True, exist_ok=True)
            with (
                closing(sqlite3.connect(root / "state.sqlite3")) as connection,
                connection,
            ):
                connection.execute(_CREATE_STATE)
                # 先取得写锁，再读取本地版本，避免并发写入使用同一基准版本。
                connection.execute("BEGIN IMMEDIATE")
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
                if len(registry.list_skills()) != len(list(snapshot.iterdir())):
                    raise SkillSyncError(
                        "Multiple cloud Skills have the same name in their YAML metadata"
                    )

                # 文件校验通过后，事务提交时才对其他读取者公开新版本。
                connection.execute(
                    "INSERT OR REPLACE INTO current_snapshot VALUES (1, ?, ?)",
                    (batch.revision, snapshot.name),
                )
            published = True
            return batch.revision
        except SkillSyncError:
            raise
        except (OSError, sqlite3.Error, SkillError, UnicodeError) as error:
            raise SkillSyncError(
                f"Could not apply cloud Skill revision {batch.revision}: {error}"
            ) from error
        finally:
            if snapshot is not None and not published:
                shutil.rmtree(snapshot, ignore_errors=True)

    def registry(self, user_id: str) -> SkillRegistry:
        """Open the user's current local snapshot, including when offline."""
        _, directory = self._cached_snapshot(self._user_directory(user_id))
        return SkillRegistry(directory if directory is not None else ())

    def _user_directory(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise SkillSyncError("Cloud Skill sync requires a nonempty user_id")
        # 按端点和用户划分缓存，隔离同一用户在不同服务端的数据。
        scope = sha256(f"{self._base_url}\0{user_id}".encode()).hexdigest()
        return self._cache_dir / scope

    def _cached_snapshot(self, root: Path) -> tuple[int, Path | None]:
        database = root / "state.sqlite3"
        if not database.is_file():
            return 0, None
        try:
            with closing(sqlite3.connect(database)) as connection:
                connection.execute(_CREATE_STATE)
                return _snapshot(connection, root)
        except sqlite3.Error as error:
            raise SkillSyncError(
                f"Could not read cached Skill revision: {error}"
            ) from error

    def _fetch(self, user_id: str, revision: int) -> SkillChanges:
        query = urlencode({"user_id": user_id, "after_revision": revision})
        headers = {"Accept": "application/json"}
        if self._token is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        request = Request(
            f"{self._base_url}/v1/skills/changes?{query}", headers=headers
        )
        try:
            with build_opener(NoRedirects).open(
                request, timeout=self._timeout
            ) as response:
                data = json.load(response)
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


def _snapshot(connection: sqlite3.Connection, root: Path) -> tuple[int, Path | None]:
    row = connection.execute(
        "SELECT revision, directory FROM current_snapshot WHERE id = 1"
    ).fetchone()
    if row is None:
        return 0, None
    revision, directory = row
    return revision, root / directory


def _validate_changes(batch: SkillChanges) -> None:
    if (
        type(batch.base_revision) is not int
        or type(batch.revision) is not int
        or not 0 <= batch.base_revision <= batch.revision <= 2**63 - 1
        or (batch.base_revision == batch.revision and batch.changes)
    ):
        raise SkillSyncError("Invalid cloud Skill revisions")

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
        seen.add(skill_id)


def _write_changes(snapshot: Path, changes: tuple[SkillChange, ...]) -> None:
    for change in changes:
        directory = snapshot / f"skill-{change.skill_id}"
        if change.markdown is not None:
            directory.mkdir(exist_ok=True)
            (directory / "SKILL.md").write_text(change.markdown, encoding="utf-8")
        elif directory.exists():
            shutil.rmtree(directory)
