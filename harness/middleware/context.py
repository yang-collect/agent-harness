"""中间件组合共享的运行时上下文基类。

Skills 与 Memory 等中间件可以同图组合,运行时上下文必须同时携带各中间件
读取的字段;把公共字段放在这里,让各中间件只依赖本模块而非彼此。
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.skills.registry import SkillRegistry


@dataclass(frozen=True, slots=True)
class MiddlewareContext:
    """工具层上下文的公共字段;子类按需扩展,字段全部可选。"""

    active_skills: tuple[str, ...] = ()
    skill_registry: "SkillRegistry | None" = field(default=None, kw_only=True, repr=False)
