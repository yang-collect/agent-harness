"""根据 Harness 的 YAML 配置组装 LangChain Agent。"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from opentelemetry._logs import Logger
from opentelemetry.trace import Tracer

from harness.config import ConfigError, GlobalConfig
from harness.limits import ToolCallBudgetMiddleware
from harness.llm import ChatModelAdapter, create_chat_model
from harness.mcp import MCPToolReference
from harness.middleware import (
    ClarificationMiddleware,
    TaskNotesMiddleware,
    TokenEstimationMiddleware,
    ToolApprovalMiddleware,
    ToolErrorMiddleware,
    ToolHistoryMiddleware,
    ToolHistoryPolicy,
    ToolOutputMiddleware,
)
from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsContext, SkillsMiddleware

from .definition import Definition, load_definition
from .execution import AgentGraph, open_execution
from .resources import prepare_resources
from .subagents import SubagentsMiddleware, SubagentSpec
from .tool_registry import RegisteredTool, bind_tools

__all__ = ["aopen_agent", "open_agent"]


@contextmanager
def open_agent(
    global_path: str | Path,
    agent_path: str | Path,
    *,
    tools: Mapping[str, RegisteredTool] | None = None,
    adapters: Mapping[str, ChatModelAdapter] | None = None,
    checkpointer: Checkpointer = None,
    store: BaseStore | None = None,
    tracer: Tracer | None = None,
    telemetry_logger: Logger | None = None,
) -> Iterator[AgentGraph]:
    """构建 Agent,并在上下文退出前保持已下载的 Skill 资源可用。"""
    settings, definition = load_definition(
        global_path, agent_path, tools, checkpointer
    )
    for item in definition.walk():
        if item.native_mcp_tools:
            raise ConfigError(f"{item.path}: native MCP requires aopen_agent()")
    with ExitStack() as resources:
        prepared = prepare_resources(definition, settings, resources)
        with _open_graph(
            definition,
            prepared,
            {},
            adapters,
            checkpointer,
            store,
            tracer,
            telemetry_logger,
        ) as graph:
            yield graph


@asynccontextmanager
async def aopen_agent(
    global_path: str | Path,
    agent_path: str | Path,
    *,
    tools: Mapping[str, RegisteredTool] | None = None,
    adapters: Mapping[str, ChatModelAdapter] | None = None,
    checkpointer: Checkpointer = None,
    store: BaseStore | None = None,
    tracer: Tracer | None = None,
    telemetry_logger: Logger | None = None,
    global_settings: GlobalConfig | None = None,
) -> AsyncIterator[AgentGraph]:
    """构建可异步执行的 Agent，并管理 MCP 连接和 Skill 资源。

    global_settings 可复用调用方已从 global_path 加载的配置。
    """
    settings, definition = await asyncio.to_thread(
        load_definition,
        global_path,
        agent_path,
        tools,
        checkpointer,
        global_settings=global_settings,
    )
    references = [
        (item.path, reference)
        for item in definition.walk()
        for reference in item.native_mcp_tools
    ]
    async with AsyncExitStack() as resources:
        mcp_tools = {}
        if references:
            try:
                from harness.mcp.client import load_mcp_tools
            except ImportError as error:
                raise ConfigError(
                    f"{references[0][0]}: native MCP requires the 'mcp' extra"
                ) from error
            mcp_tools = await load_mcp_tools(
                references, settings.mcp_servers, Path(global_path).resolve(), resources
            )
        # 同步资源的关闭同样经由 _finish_sync_io 排入异步栈：栈回滚可能伴随取消，
        # 在线程中完成 close 并等待其结束，避免清理被取消信号打断。
        sync_resources = ExitStack()
        resources.push_async_callback(_finish_sync_io, sync_resources.close)
        prepared = await _finish_sync_io(
            prepare_resources, definition, settings, sync_resources
        )
        with _open_graph(
            definition,
            prepared,
            mcp_tools,
            adapters,
            checkpointer,
            store,
            tracer,
            telemetry_logger,
        ) as graph:
            yield graph


async def _finish_sync_io[Result](
    operation: Callable[..., Result], *args: Any
) -> Result:
    """在线程中执行同步操作，并保证取消只在线程结束后才传播。

    操作经 asyncio.to_thread 运行；await 期间收到取消时先记下取消请求，
    继续等线程跑完（线程本身不可取消），随后重抛取消而非返回结果。
    操作失败与挂起的取消并存时以取消为准，此时操作的异常会被丢弃。
    """
    # 线程不能被取消。等待它停止访问资源栈之后，再传播调用方的取消。
    job = asyncio.create_task(asyncio.to_thread(operation, *args))
    cancellation = None
    while True:
        try:
            result = await asyncio.shield(job)
        except asyncio.CancelledError as error:
            if job.cancelled():
                raise
            cancellation = error
        except Exception:
            if cancellation is not None:
                # 操作失败与挂起的取消并存时以取消为准：外层已在放弃本次调用，
                # 操作异常此时只会掩盖取消原因（排查时需知悉该异常会被丢弃）。
                raise cancellation from None
            raise
        else:
            if cancellation is not None:
                raise cancellation
            return result


@contextmanager
def _open_graph(
    definition: Definition,
    prepared: Mapping[Path, tuple[str | None, SkillRegistry | None]],
    mcp_tools: Mapping[MCPToolReference, BaseTool],
    adapters: Mapping[str, ChatModelAdapter] | None,
    checkpointer: Checkpointer,
    store: BaseStore | None,
    tracer: Tracer | None,
    telemetry_logger: Logger | None,
) -> Iterator[AgentGraph]:
    """把解析完成的定义组装成编译图，并在上下文内交付 AgentGraph。

    先把 call_limits 转成普通 dict 并剔除未配置的字段，经 _build_parts 构建
    模型、系统提示词与中间件，再由 create_agent 编译图；最后通过
    open_execution 按需附加调用预算与遥测。
    """
    limits = definition.config.call_limits
    # 转成普通 dict 并剔除未配置的字段,供执行层构造调用预算。
    configured_limits = (
        limits.model_dump(exclude_none=True) if limits is not None else {}
    )
    model, prompt, middleware = _build_parts(
        definition,
        prepared,
        adapters,
        bool(configured_limits),
        mcp_tools,
        telemetry_logger=telemetry_logger,
    )
    agent = create_agent(
        model,
        tools=bind_tools(definition.tools, mcp_tools, definition.path),
        system_prompt=prompt,
        middleware=middleware,
        context_schema=SkillsContext,
        checkpointer=checkpointer,
        store=store,
        name=definition.config.name,
    )
    with open_execution(
        agent, limits=configured_limits, tracer=tracer, logger=telemetry_logger
    ) as graph:
        yield graph




def _build_parts(
    definition: Definition,
    prepared: Mapping[Path, tuple[str | None, SkillRegistry | None]],
    adapters: Mapping[str, ChatModelAdapter] | None,
    enable_call_limits: bool,
    mcp_tools: Mapping[MCPToolReference, BaseTool],
    *,
    is_subagent: bool = False,
    telemetry_logger: Logger | None = None,
) -> tuple[BaseChatModel, str | None, list[AgentMiddleware]]:
    """构建 Agent 的三要素:聊天模型、系统提示词与中间件列表。"""
    config = definition.config
    try:
        model = create_chat_model(definition.model.to_llm_config(), adapters=adapters)
        summary_model = model
        if definition.summary_model is not None:
            summary_model = create_chat_model(
                definition.summary_model.to_llm_config(), adapters=adapters
            )
    except (TypeError, ValueError, ImportError) as error:
        # 模型创建期的底层异常统一包装为配置错误,便于定位到具体 YAML 文件。
        raise ConfigError(f"{definition.path}: {error}") from error

    prompt, registry = prepared[definition.path]

    middleware: list[AgentMiddleware] = []
    if definition.approval_tool_names:
        middleware.append(ToolApprovalMiddleware(definition.approval_tool_names))
    if enable_call_limits:
        # MCP 判定由中间件按装配期 metadata 现场读取,无需预传名字集合。
        middleware.append(ToolCallBudgetMiddleware())
    native = definition.native_mcp_tools
    if config.tool_errors is not None or native:
        middleware.append(
            ToolErrorMiddleware(
                only_tools=None
                if config.tool_errors is not None
                else (ref.alias for ref in native),
            )
        )
    if config.tool_output is not None:
        middleware.append(
            ToolOutputMiddleware(
                max_tokens_per_result=config.tool_output.max_tokens_per_result,
                max_total_tokens=config.tool_output.max_total_tokens,
                telemetry_logger=telemetry_logger,
            )
        )
    if config.summary is not None:
        summary = config.summary
        middleware.append(
            SummarizationMiddleware(
                summary_model,
                trigger=summary.trigger.as_tuple(),
                keep=summary.keep.as_tuple(),
                **(
                    {"summary_prompt": summary.prompt}
                    if summary.prompt is not None
                    else {}
                ),
            )
        )
    if config.task_notes:
        middleware.append(TaskNotesMiddleware())
    if registry:
        middleware.append(
            SkillsMiddleware(registry, use_invocation_skills=not is_subagent)
        )
    if definition.subagents:
        specs = []
        for name, description, child in definition.subagents:
            # 子 Agent 复用同一份 prepared 缓存与 mcp_tools，不重复装配资源。
            child_model, child_prompt, child_middleware = _build_parts(
                child,
                prepared,
                adapters,
                enable_call_limits,
                mcp_tools,
                is_subagent=True,
            )
            if child_prompt is None:
                raise ConfigError(
                    f"{child.path}: Subagent {name!r} requires a system prompt"
                )
            specs.append(
                SubagentSpec(
                    name=name,
                    description=description,
                    system_prompt=child_prompt,
                    model=child_model,
                    tools=bind_tools(child.tools, mcp_tools, child.path),
                    middleware=child_middleware,
                )
            )
        middleware.append(SubagentsMiddleware(specs))
    if config.tool_history is not None:
        history = config.tool_history
        middleware.append(
            ToolHistoryMiddleware(
                trigger_tokens=history.trigger_tokens,
                keep_recent_batches=history.keep_recent_batches,
                policies={
                    name: ToolHistoryPolicy(group.action, group.max_excerpt_bytes)
                    for group in history.groups.values()
                    for name in group.tools
                },
            )
        )
    if config.token_estimation:
        middleware.append(TokenEstimationMiddleware())
    if config.clarification and not is_subagent:
        # 追加条件与 _read_agent 的预留集合同源;纳入统一装配自检点,
        # 避免某个中间件逃过"实际注入 ⊆ 预留集合"的校验。
        middleware.append(ClarificationMiddleware())
    _assert_reserved_tool_names(definition, middleware)
    return model, prompt, middleware


def _assert_reserved_tool_names(
    definition: Definition, middleware: list[AgentMiddleware]
) -> None:
    """装配自检:中间件实际注入的工具名必须都在预留集合内。

    预留集合(`_read_agent` 的 injected)与装配条件各自维护,漂移会让
    tool_registry 的同名冲突检测静默失效;这里在装配期显式失败。
    """
    reserved = set(definition.injected_names)
    for item in middleware:
        for attr in ("tool_names", "tool_name", "tools"):
            declared = getattr(type(item), attr, None)
            if declared is None:
                continue
            entries = (declared,) if isinstance(declared, str) else tuple(declared)
            unexpected = {
                entry if isinstance(entry, str) else entry.name for entry in entries
            } - reserved
            if unexpected:
                raise ConfigError(
                    f"{definition.path}: middleware {type(item).__name__} injects "
                    f"tools {sorted(unexpected)!r} outside the reserved names"
                )
