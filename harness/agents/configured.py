"""根据 Harness 的 YAML 配置组装 LangChain Agent。"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from os import getenv
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from opentelemetry._logs import Logger
from opentelemetry.trace import Tracer

from harness.community.nacosclient import NacosClient
from harness.config import (
    AgentConfig,
    ConfigError,
    GlobalConfig,
    ModelConfig,
    NacosEndpointConfig,
    load_agent_config,
    load_global_config,
)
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
from harness.skills import SkillError, SkillRegistry
from harness.skills.middleware import SkillsContext, SkillsMiddleware
from harness.tools import calculate, create_docker_run_tool, current_time, string_length

from .execution import AgentGraph, open_execution
from .subagents import SubagentsMiddleware, SubagentSpec
from .tool_registry import RegisteredTool, ToolRegistration, bind_tools, resolve_tools

__all__ = ["aopen_agent", "open_agent"]

# 内置工具与调用方注册的工具合并,后者可覆盖同名内置工具。
_BUILTIN_TOOLS = {tool.name: tool for tool in (calculate, current_time, string_length)}
_LOGGER = logging.getLogger(__name__)


@dataclass
class _Definition:
    """读取并解析 YAML 配置后得到的单个 Agent 定义(含其 Subagent)。"""

    path: Path
    config: AgentConfig
    model: ModelConfig
    summary_model: ModelConfig | None
    tools: dict[str, ToolRegistration]
    approval_tool_names: list[str]
    subagents: list[tuple[str, str, "_Definition"]]

    @property
    def native_mcp_tools(self) -> tuple[MCPToolReference, ...]:
        return tuple(
            registration.binding
            for registration in self.tools.values()
            if isinstance(registration.binding, MCPToolReference)
        )

    def walk(self) -> Iterator["_Definition"]:
        yield self
        for _, _, child in self.subagents:
            yield from child.walk()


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
    settings, definition = _load_definition(
        global_path, agent_path, tools, checkpointer
    )
    for item in definition.walk():
        if item.native_mcp_tools:
            raise ConfigError(f"{item.path}: native MCP requires aopen_agent()")
    with ExitStack() as resources:
        prepared = _prepare_resources(definition, settings, resources)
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
        _load_definition,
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
        sync_resources = ExitStack()
        resources.push_async_callback(_finish_sync_io, sync_resources.close)
        prepared = await _finish_sync_io(
            _prepare_resources, definition, settings, sync_resources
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
                raise cancellation from None
            raise
        else:
            if cancellation is not None:
                raise cancellation
            return result


def _load_definition(
    global_path: str | Path,
    agent_path: str | Path,
    tools: Mapping[str, RegisteredTool] | None,
    checkpointer: Checkpointer,
    *,
    global_settings: GlobalConfig | None = None,
) -> tuple[GlobalConfig, _Definition]:
    global_file = Path(global_path).resolve()
    settings = global_settings
    if settings is None:
        settings = load_global_config(global_file)
    definition = _read_agent(
        Path(agent_path).resolve(),
        settings,
        global_file.parent,
        {**_BUILTIN_TOOLS, **(tools or {})},
    )
    _validate_execution_scope(definition, is_subagent=False, checkpointer=checkpointer)
    approved_routes = {
        reference.route
        for reference in definition.native_mcp_tools
        if reference.alias in definition.approval_tool_names
    }
    for _, _, child in definition.subagents:
        for item in child.walk():
            for reference in item.native_mcp_tools:
                if reference.route in approved_routes:
                    raise ConfigError(
                        f"{item.path}: mcp.{reference.server}: tool {reference.name!r} "
                        "requires approval in the top-level Agent and cannot be granted to a Subagent"
                    )
    return settings, definition


@contextmanager
def _open_graph(
    definition: _Definition,
    prepared: Mapping[Path, tuple[str | None, SkillRegistry | None]],
    mcp_tools: Mapping[MCPToolReference, BaseTool],
    adapters: Mapping[str, ChatModelAdapter] | None,
    checkpointer: Checkpointer,
    store: BaseStore | None,
    tracer: Tracer | None,
    telemetry_logger: Logger | None,
) -> Iterator[AgentGraph]:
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
    if definition.config.clarification:
        middleware.append(ClarificationMiddleware())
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


def _read_agent(
    path: Path,
    settings: GlobalConfig,
    global_dir: Path,
    tools: Mapping[str, RegisteredTool],
    ancestors: tuple[Path, ...] = (),
) -> _Definition:
    """递归读取 Agent 及其 Subagent 的配置,解析出构建所需的模型、工具与元数据。"""
    if path in ancestors:
        # 祖先链里再次出现当前文件,说明 Subagent 配置存在循环引用。
        chain = " -> ".join(file.name for file in (*ancestors, path))
        raise ConfigError(f"{path}: Subagent configuration cycle: {chain}")
    config = load_agent_config(path)
    model = _resolve_model(config.model, settings, path, "model")
    summary_ref = config.summary.model if config.summary else None
    summary_model = (
        _resolve_model(summary_ref, settings, path, "summary.model")
        if summary_ref is not None
        else None
    )
    agent_tools = tools
    # docker_run 依赖各 Agent 自己的沙箱参数,需读取配置后再按需创建。
    if "docker_run" in config.tools and "docker_run" not in tools:
        sandbox = config.docker_sandbox
        agent_tools = {
            **tools,
            "docker_run": create_docker_run_tool(
                image=sandbox.image,
                timeout_seconds=sandbox.timeout_seconds,
                max_output_bytes=sandbox.max_output_bytes,
            ),
        }
    injected = set()
    if config.subagents:
        injected.add(SubagentsMiddleware.tool_name)
    if config.clarification and not ancestors:
        injected.update(tool.name for tool in ClarificationMiddleware.tools)
    if config.task_notes:
        injected.update(tool.name for tool in TaskNotesMiddleware.tools)
    if config.skills.paths or (
        settings.cloud.skills.enabled and config.skills.cloud_names
    ):
        injected.update(SkillsMiddleware.tool_names)
    registered = resolve_tools(config, settings, agent_tools, path, injected)
    approval_tool_names = []
    if config.tool_approval is not None:
        approval = config.tool_approval
        if unknown := sorted(set(approval.tools) - registered.keys()):
            raise ConfigError(
                f"{path}: tool_approval.tools: inactive tool aliases {unknown!r}"
            )
        approval_tool_names = [registered[alias].name for alias in approval.tools]
        if approval.mcp:
            mcp_names = [
                entry.name for entry in registered.values() if entry.source == "mcp"
            ]
            if not mcp_names:
                raise ConfigError(
                    f"{path}: tool_approval.mcp requires at least one tool in mcp or mcp_tools"
                )
            approval_tool_names.extend(mcp_names)
    subagents = []
    # 去重的同时保持配置中的声明顺序。
    for name in dict.fromkeys(config.subagents):
        if name not in settings.subagents:
            raise ConfigError(f"{path}: subagents: unknown Subagent {name!r}")
        role = settings.subagents[name]
        child = _read_agent(
            (global_dir / Path(role.config).expanduser()).resolve(),
            settings,
            global_dir,
            tools,
            (*ancestors, path),
        )
        subagents.append((name, role.description, child))
    definition = _Definition(
        path,
        config,
        model,
        summary_model,
        registered,
        approval_tool_names,
        subagents,
    )
    if ancestors:
        # 处于 Subagent 递归中时,按 Subagent 的更严格约束再校验一次。
        _validate_execution_scope(definition, is_subagent=True)
    return definition


def _validate_execution_scope(
    definition: _Definition, *, is_subagent: bool, checkpointer: Checkpointer = None
) -> None:
    """校验澄清与工具审批的启用条件:二者均依赖 checkpointer,且仅顶层 Agent 完整可用。"""
    path, config = definition.path, definition.config
    if is_subagent:
        if definition.approval_tool_names:
            raise ConfigError(f"{path}: tool_approval requires a top-level Agent")
        inactive = []
        if config.clarification:
            inactive.append("clarification")
        if config.call_limits is not None:
            inactive.append("call_limits")
        if inactive:
            _LOGGER.warning(
                "%s: settings apply only to a top-level Agent and are ignored here: %s",
                path,
                ", ".join(inactive),
            )
        return
    # 澄清与审批都通过 GraphInterrupt 暂停等待人工输入,恢复执行离不开 checkpointer。
    if not isinstance(checkpointer, BaseCheckpointSaver):
        if config.clarification:
            raise ConfigError(f"{path}: clarification requires a checkpointer")
        if definition.approval_tool_names:
            raise ConfigError(f"{path}: tool_approval requires a checkpointer")


def _resolve_model(
    reference: str | ModelConfig, settings: GlobalConfig, path: Path, field: str
) -> ModelConfig:
    """把模型引用(名称或内联配置)解析为具体的 ModelConfig。"""
    if isinstance(reference, ModelConfig):
        return reference
    if reference not in settings.models:
        raise ConfigError(f"{path}: {field}: unknown model {reference!r}")
    return settings.models[reference]


def _build_parts(
    definition: _Definition,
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
        middleware.append(
            ToolCallBudgetMiddleware(
                mcp_tools=(
                    entry.name
                    for entry in definition.tools.values()
                    if entry.source == "mcp"
                )
            )
        )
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
            # 递归构建各 Subagent 的模型、提示词与中间件。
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
    return model, prompt, middleware


def _prepare_resources(
    definition: _Definition, settings: GlobalConfig, resources: ExitStack
) -> dict[Path, tuple[str | None, SkillRegistry | None]]:
    prepared = {}
    for item in definition.walk():
        if item.path not in prepared:
            prepared[item.path] = (
                _resolve_prompt(item, settings),
                _skill_registry(item, settings, resources),
            )
    return prepared


def _resolve_prompt(definition: _Definition, settings: GlobalConfig) -> str | None:
    config = definition.config
    prompt = config.system_prompt
    # 配置了云端提示词时从 Nacos 拉取;云端能力关闭则要求必须提供本地提示词。
    if config.cloud_prompt is not None:
        if settings.cloud.prompt.enabled:
            source = config.cloud_prompt
            client = _nacos_client(settings.cloud.prompt)
            prompt = client.load_prompt(
                source.key, version=source.version, label=source.label
            )
            if not prompt.strip():
                raise ConfigError(
                    f"{definition.path}: cloud_prompt: empty remote template"
                )
        elif prompt is None:
            raise ConfigError(
                f"{definition.path}: cloud_prompt: set system_prompt when cloud prompts are disabled"
            )
    return prompt


def _skill_registry(
    definition: _Definition, settings: GlobalConfig, resources: ExitStack
) -> SkillRegistry | None:
    """合并本地与云端(Nacos)的 Skill 注册表;两者都未配置时返回 None。"""
    config = definition.config.skills
    remote = settings.cloud.skills
    registries = []
    if config.paths:
        try:
            local = SkillRegistry(
                definition.path.parent / Path(path).expanduser()
                for path in config.paths
            )
        except SkillError as error:
            raise ConfigError(f"{definition.path}: skills.paths: {error}") from error
        registries.append(local)
    if remote.enabled and config.cloud_names:
        client = _nacos_client(remote)
        cloud = resources.enter_context(
            client.open_skill_registry(
                *config.cloud_names, version=config.version, label=config.label
            )
        )
        # 云端注册表置于最前,同名 Skill 优先采用云端版本。
        registries.insert(0, cloud)
    return SkillRegistry.merge(*registries) if registries else None


def _nacos_client(endpoint: NacosEndpointConfig) -> NacosClient:
    """按云端配置创建 NacosClient,密码从指定环境变量读取。"""
    # 配置模型已保证这些字段非空,这里仅作防御性断言。
    assert endpoint.base_url and endpoint.username and endpoint.password_env
    password = getenv(endpoint.password_env)
    if not password or not password.strip():
        raise ConfigError(
            f"Nacos credential environment variable {endpoint.password_env!r} is unset or empty"
        )
    return NacosClient(
        endpoint.base_url,
        username=endpoint.username,
        password=password,
        namespace_id=endpoint.namespace_id,
        timeout=endpoint.timeout,
    )
