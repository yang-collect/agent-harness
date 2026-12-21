"""把 LangChain Agent 中范围受限的任务委派给专家 Agent。"""

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.tools import BaseTool, ToolException
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from harness._internal import (
    SUBAGENT_RUN_METADATA_KEY,
    SUBAGENT_TOOL_METADATA_KEY,
    TOOL_SOURCE_METADATA_KEY,
    TOOL_SOURCE_SUBAGENT,
)
from harness._internal.prompts import append_system_prompt
from harness.limits import CallLimitExceededError
from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsMiddleware


@dataclass(frozen=True, slots=True)
class SubagentSpec:
    """描述向父 Agent 展示的一个 Subagent 角色。"""

    name: str
    description: str
    system_prompt: str
    model: str | BaseChatModel | None = None
    tools: Sequence[BaseTool | Callable[..., Any] | dict[str, Any]] = ()
    skills: SkillRegistry | None = None
    middleware: Sequence[AgentMiddleware] = ()


class SubagentsMiddleware(AgentMiddleware):
    """让父 Agent 选择并调用已配置的 Subagent。"""

    tool_name = "delegate"

    def __init__(
        self,
        subagents: Sequence[SubagentSpec],
        *,
        default_model: str | BaseChatModel | None = None,
    ) -> None:
        """预构建各 Subagent 的 Agent 实例,并生成 delegate 工具。"""
        agents = {}
        catalog = []
        for spec in subagents:
            if not spec.name.strip() or spec.name != spec.name.strip():
                raise ValueError(f"Invalid Subagent name: {spec.name!r}")
            if spec.name in agents:
                raise ValueError(f"Duplicate Subagent name: {spec.name!r}")
            if not spec.description.strip() or not spec.system_prompt.strip():
                raise ValueError(
                    f"Subagent {spec.name!r} requires a description and system prompt"
                )
            model = spec.model if spec.model is not None else default_model
            if model is None:
                raise ValueError(
                    f"Subagent {spec.name!r} requires a model or a default model"
                )

            middleware = list(spec.middleware)
            if spec.skills is not None:
                middleware.append(
                    SkillsMiddleware(spec.skills, use_invocation_skills=False)
                )
            agents[spec.name] = create_agent(
                model,
                tools=spec.tools,
                system_prompt=spec.system_prompt,
                middleware=middleware,
                # 禁用检查点，让每次委派都从独立的会话状态开始。
                checkpointer=False,
                name=spec.name,
            )
            catalog.append({"name": spec.name, "description": spec.description})

        self.tools = ()
        self._prompt = ""
        # 没有任何 Subagent 时不注册 delegate 工具,提示词保持为空,wrap_model_call 直接透传。
        if not agents:
            return

        self._prompt = (
            "Available Subagents (name and description):\n"
            + json.dumps(catalog, ensure_ascii=False)
            + "\nUse delegate when a Subagent is suited to a focused task. "
            "Pass a self-contained task with the context the Subagent needs. "
            "The Subagent receives the task and returns its final text. "
            "Use the result to answer the user. If no Subagent applies, handle the task directly."
        )

        def prepare_task(name: str, task: str) -> tuple[dict[str, Any], RunnableConfig]:
            """校验委派参数，组装子 Agent 的输入消息与运行配置。

            名字未知或任务为空白时抛出 ToolException；返回的 payload 把 task
            包装成一条 user 消息，config 携带标记本次委派 run 的 metadata。
            """
            if name not in agents:
                raise ToolException(f"Unknown Subagent: {name!r}")
            if not task.strip():
                raise ToolException("The delegated task must contain instructions")
            # 委派任务需要带上子 Agent 所需的对话上下文。
            return {"messages": [{"role": "user", "content": task}]}, {
                "metadata": {SUBAGENT_RUN_METADATA_KEY: str(uuid4())}
            }

        def delegate(name: str, task: str) -> str:
            """同步执行一次委派：调用子 Agent 并返回其最终文本。

            CallLimitExceededError 原样上抛交由外层统一处理，其余异常包装成
            ToolException 并附上底层错误类型名。
            """
            payload, config = prepare_task(name, task)
            try:
                result = agents[name].invoke(payload, config)
            except CallLimitExceededError:
                # 预算超限需由外层统一处理,不包装成 ToolException。
                raise
            except Exception as error:
                raise ToolException(
                    f"Subagent {name!r} failed ({type(error).__name__})"
                ) from error
            return result["messages"][-1].text

        async def adelegate(name: str, task: str) -> str:
            """delegate 的异步版本：await 子 Agent 的执行结果，异常语义相同。"""
            payload, config = prepare_task(name, task)
            try:
                result = await agents[name].ainvoke(payload, config)
            except CallLimitExceededError:
                # 预算超限需由外层统一处理,不包装成 ToolException。
                raise
            except Exception as error:
                raise ToolException(
                    f"Subagent {name!r} failed ({type(error).__name__})"
                ) from error
            return result["messages"][-1].text

        self.tools = (
            StructuredTool.from_function(
                func=delegate,
                coroutine=adelegate,
                name=self.tool_name,
                description="Delegate a self-contained task to a named Subagent and get its final text.",
                handle_tool_error=True,
                metadata={
                    TOOL_SOURCE_METADATA_KEY: TOOL_SOURCE_SUBAGENT,
                    SUBAGENT_TOOL_METADATA_KEY: tuple(agents),
                },
            ),
        )

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        """在发起模型请求前把 Subagent 目录追加到系统提示词。"""
        return handler(self._with_subagents(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """wrap_model_call 的异步版本。"""
        return await handler(self._with_subagents(request))

    def _with_subagents(self, request: ModelRequest) -> ModelRequest:
        """把 Subagent 目录追加到系统提示词之后;无 Subagent 时原样返回。"""
        if not self._prompt:
            return request
        return request.override(
            system_message=append_system_prompt(request.system_message, self._prompt)
        )
