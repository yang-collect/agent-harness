"""Discover local Skills and load their instructions and resources on demand."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import yaml


class SkillError(ValueError):
    """A Skill could not be discovered or read."""


@dataclass(frozen=True, slots=True)
class SkillMetadata:
    name: str
    description: str


@dataclass(frozen=True, slots=True)
class _Skill:
    metadata: SkillMetadata
    directory: Path


class SkillRegistry:
    """A snapshot of Skill metadata from an ordered sequence of directories."""

    def __init__(self, directories: str | Path | Iterable[str | Path]) -> None:
        if isinstance(directories, (str, Path)):
            directories = (directories,)
        self._skills: dict[str, _Skill] = {}
        for directory in directories:
            for skill in _discover(Path(directory).expanduser()):
                # 遇到同名 Skill 时，以配置顺序中最先找到的为准。
                self._skills.setdefault(skill.metadata.name, skill)

    def list_skills(self) -> tuple[SkillMetadata, ...]:
        """Return the names and descriptions in discovery order."""
        return tuple(skill.metadata for skill in self._skills.values())

    @classmethod
    def merge(cls, *registries: "SkillRegistry") -> "SkillRegistry":
        """Combine catalogs, keeping the first registration for each name."""
        registry = cls(())
        for source in registries:
            for name, skill in source._skills.items():
                registry._skills.setdefault(name, skill)
        return registry

    def load_skill(self, name: str) -> str:
        """Read the Markdown instructions for a registered Skill."""
        path = _resolve_file(self._get(name).directory, "SKILL.md")
        try:
            with path.open("rb") as stream:
                _read_front_matter(stream, path)
                return stream.read().decode("utf-8")
        except (OSError, UnicodeError) as error:
            raise SkillError(
                f"{path}: cannot read Skill instructions: {error}"
            ) from error

    def read_resource(self, name: str, relative_path: str) -> str:
        """Read a UTF-8 file inside the registered Skill's directory."""
        path = _resolve_file(self._get(name).directory, relative_path)
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise SkillError(f"{path}: cannot read Skill resource: {error}") from error

    def _get(self, name: str) -> _Skill:
        try:
            return self._skills[name]
        except KeyError as error:
            raise SkillError(f"Unknown Skill: {name!r}") from error


def _discover(root: Path) -> Iterable[_Skill]:
    try:
        root = root.resolve(strict=True)
        if not root.is_dir():
            raise SkillError(f"{root}: expected a Skill directory")

        if _has_skill_file(root):
            yield _index_skill(root)
            return

        for directory in sorted(root.iterdir()):
            if directory.is_dir() and _has_skill_file(directory):
                yield _index_skill(directory.resolve(strict=True))
    except OSError as error:
        raise SkillError(f"{root}: cannot discover Skills: {error}") from error


def _has_skill_file(directory: Path) -> bool:
    path = directory / "SKILL.md"
    return path.exists() or path.is_symlink()


def _index_skill(directory: Path) -> _Skill:
    path = _resolve_file(directory, "SKILL.md")
    try:
        # 建立索引时只解码 YAML 头部，正文等到加载 Skill 时再读取。
        with path.open("rb") as stream:
            header = _read_front_matter(stream, path)
        metadata = yaml.safe_load(header.decode("utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise SkillError(f"{path}: cannot parse Skill metadata: {error}") from error

    if not isinstance(metadata, dict):
        raise SkillError(f"{path}: Skill metadata must be a YAML mapping")
    name = metadata.get("name")
    description = metadata.get("description")
    if not isinstance(name, str) or not name.strip():
        raise SkillError(f"{path}: Skill name must be a nonempty string")
    if not isinstance(description, str) or not description.strip():
        raise SkillError(f"{path}: Skill description must be a nonempty string")
    return _Skill(SkillMetadata(name.strip(), description.strip()), directory)


def _read_front_matter(stream: BinaryIO, path: Path) -> bytes:
    first_line = stream.readline().removeprefix(b"\xef\xbb\xbf")
    if first_line.rstrip(b" \t\r\n") != b"---":
        raise SkillError(f"{path}: missing opening YAML front matter delimiter")

    lines: list[bytes] = []
    for line in stream:
        if line.rstrip(b" \t\r\n") == b"---":
            return b"".join(lines)
        lines.append(line)
    raise SkillError(f"{path}: missing closing YAML front matter delimiter")


def _resolve_file(directory: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise SkillError(
            f"{relative_path!r}: expected a path relative to the Skill directory"
        )

    path = directory / relative
    try:
        # 符号链接可能指向目录外，因此解析后再确认文件位于 Skill 目录内。
        resolved = path.resolve(strict=True)
        is_skill_file = resolved.is_relative_to(directory) and resolved.is_file()
    except (OSError, ValueError) as error:
        raise SkillError(f"{path}: cannot resolve Skill file: {error}") from error
    if not is_skill_file:
        raise SkillError(f"{path}: expected a file inside the Skill directory")
    return resolved
