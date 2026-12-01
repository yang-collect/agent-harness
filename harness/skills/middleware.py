"""Expose a Skill registry to a LangChain agent."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
)
from langchain.tools import ToolException, ToolRuntime, tool

from harness._internal.prompts import append_system_prompt

from .registry import SkillError, SkillRegistry


@dataclass(frozen=True, slots=True)
class SkillsContext:
    """Skill selection and an optional registry for the current invocation."""

    active_skills: tuple[str, ...] = ()
    skill_registry: SkillRegistry | None = field(default=None, kw_only=True, repr=False)


class SkillsMiddleware(AgentMiddleware[AgentState[Any], SkillsContext, Any]):
    """Let the model select Skills by description and fetch them through tools."""

    def __init__(self, registry: SkillRegistry | None = None) -> None:
        self._registry = registry if registry is not None else SkillRegistry(())

        @tool
        def load_skill(name: str, runtime: ToolRuntime[Any, Any]) -> str:
            """Load the Markdown instructions of a Skill by its catalog name."""
            try:
                return self._registry_for(runtime.context).load_skill(name)
            except SkillError as error:
                raise ToolException(str(error)) from error

        @tool
        def read_skill_resource(
            name: str, relative_path: str, runtime: ToolRuntime[Any, Any]
        ) -> str:
            """Read a UTF-8 resource using its path relative to the named Skill directory."""
            try:
                return self._registry_for(runtime.context).read_resource(
                    name, relative_path
                )
            except SkillError as error:
                raise ToolException(str(error)) from error

        load_skill.handle_tool_error = True
        read_skill_resource.handle_tool_error = True
        self.tools = (load_skill, read_skill_resource)

    def wrap_model_call(
        self,
        request: ModelRequest[SkillsContext],
        handler: Callable[[ModelRequest[SkillsContext]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        return handler(self._with_skills(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[SkillsContext],
        handler: Callable[[ModelRequest[SkillsContext]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        if getattr(request.runtime.context, "active_skills", ()):
            # 显式选择 Skill 会读取文件，交给工作线程以免阻塞事件循环。
            request = await asyncio.to_thread(self._with_skills, request)
        else:
            request = self._with_skills(request)
        return await handler(request)

    def _with_skills(
        self, request: ModelRequest[SkillsContext]
    ) -> ModelRequest[SkillsContext]:
        context = request.runtime.context
        active_skills = tuple(dict.fromkeys(getattr(context, "active_skills", ())))
        registry = self._registry_for(context)
        skills = registry.list_skills()
        has_invocation_registry = getattr(context, "skill_registry", None) is not None
        if not skills and not active_skills:
            request = request.override(
                tools=[tool for tool in request.tools if tool not in self.tools]
            )
            if not has_invocation_registry:
                return request
            # 会话历史里可能仍有旧注册表提供的指令，需要提示模型忽略它们。
            return request.override(
                system_message=append_system_prompt(
                    request.system_message,
                    "No Skills are available for this invocation. Disregard Skill instructions from previous turns.",
                )
            )

        catalog = json.dumps([asdict(skill) for skill in skills], ensure_ascii=False)
        sections = [
            "Available Skills (name and description):\n" + catalog,
            (
                "Decide which Skills apply to the current task using their descriptions. "
                "Before using a relevant Skill, call load_skill with its exact name unless "
                "its instructions are already available for this task. If none apply, continue "
                "without a Skill. Use read_skill_resource when you need a file referenced by a Skill."
            ),
        ]
        if has_invocation_registry:
            sections.append(
                "Use only Skills in the current catalog. Reload any relevant Skill from an earlier "
                "user turn before applying it to the current task."
            )
        for name in active_skills:
            sections.append(
                f"Instructions for selected Skill {name!r}:\n{registry.load_skill(name)}"
            )

        skill_prompt = "\n\n".join(sections)
        return request.override(
            system_message=append_system_prompt(request.system_message, skill_prompt)
        )

    def _registry_for(self, context: SkillsContext | None) -> SkillRegistry:
        # 显式传入的注册表优先，空注册表也会覆盖默认注册表。
        registry = getattr(context, "skill_registry", None)
        return registry if registry is not None else self._registry
