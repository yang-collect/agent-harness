"""Assemble LangChain Agents from Harness YAML settings."""

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from os import getenv
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, SummarizationMiddleware
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph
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
from harness.middleware import (
    ClarificationMiddleware,
    TokenEstimationMiddleware,
    ToolApprovalMiddleware,
    ToolErrorMiddleware,
    ToolOutputMiddleware,
)
from harness.skills import SkillError, SkillRegistry
from harness.skills.middleware import SkillsContext, SkillsMiddleware
from harness.tools import calculate, create_docker_run_tool, current_time, string_length

from .execution import open_execution
from .subagents import SubagentsMiddleware, SubagentSpec

__all__ = ["open_agent"]

type RegisteredTool = BaseTool | Callable[..., Any]
_BUILTIN_TOOLS = {tool.name: tool for tool in (calculate, current_time, string_length)}
_LOGGER = logging.getLogger(__name__)


@dataclass
class _Definition:
    path: Path
    config: AgentConfig
    model: ModelConfig
    summary_model: ModelConfig | None
    tools: list[RegisteredTool]
    mcp_tool_names: list[str]
    approval_tool_names: list[str]
    subagents: list[tuple[str, str, "_Definition"]]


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
) -> Iterator[CompiledStateGraph]:
    """Build an Agent and keep any downloaded Skill assets open until context exit."""
    global_file = Path(global_path).resolve()
    settings = load_global_config(global_file)
    definition = _read_agent(
        Path(agent_path).resolve(),
        settings,
        global_file.parent,
        {**_BUILTIN_TOOLS, **(tools or {})},
    )
    _validate_execution_scope(definition, is_subagent=False, checkpointer=checkpointer)
    limits = definition.config.call_limits
    configured_limits = (
        limits.model_dump(exclude_none=True) if limits is not None else {}
    )
    with ExitStack() as resources:
        model, prompt, middleware = _build_parts(
            definition, settings, resources, adapters, bool(configured_limits)
        )
        if definition.config.clarification:
            middleware.append(ClarificationMiddleware())
        agent = create_agent(
            model,
            tools=definition.tools,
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
    if path in ancestors:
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
    registered = _resolve_tools(
        config,
        settings,
        agent_tools,
        path,
        enable_clarification=config.clarification and not ancestors,
    )
    mcp_aliases = config.mcp_tools
    mcp_field = "mcp_tools"
    if mcp_aliases is None and config.tool_errors is not None:
        mcp_aliases = config.tool_errors.mcp_tools
        mcp_field = "tool_errors.mcp_tools"
    mcp_tool_names = _resolve_tool_names(
        mcp_aliases or (), mcp_field, config, agent_tools, path
    )
    approval_tool_names = []
    if config.tool_approval is not None:
        approval = config.tool_approval
        approval_tool_names = _resolve_tool_names(
            approval.tools, "tool_approval.tools", config, agent_tools, path
        )
        if approval.mcp:
            if not mcp_tool_names:
                raise ConfigError(
                    f"{path}: tool_approval.mcp requires at least one MCP alias in mcp_tools"
                )
            approval_tool_names.extend(mcp_tool_names)
    subagents = []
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
        mcp_tool_names,
        approval_tool_names,
        subagents,
    )
    if ancestors:
        _validate_execution_scope(definition, is_subagent=True)
    return definition


def _validate_execution_scope(
    definition: _Definition, *, is_subagent: bool, checkpointer: Checkpointer = None
) -> None:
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
    if config.clarification and (checkpointer is None or checkpointer is False):
        raise ConfigError(f"{path}: clarification requires a checkpointer")
    if definition.approval_tool_names and (
        checkpointer is None or isinstance(checkpointer, bool)
    ):
        raise ConfigError(f"{path}: tool_approval requires a checkpointer")


def _resolve_model(
    reference: str | ModelConfig, settings: GlobalConfig, path: Path, field: str
) -> ModelConfig:
    if isinstance(reference, ModelConfig):
        return reference
    if reference not in settings.models:
        raise ConfigError(f"{path}: {field}: unknown model {reference!r}")
    return settings.models[reference]


def _resolve_tools(
    config: AgentConfig,
    settings: GlobalConfig,
    tools: Mapping[str, RegisteredTool],
    path: Path,
    *,
    enable_clarification: bool,
) -> list[RegisteredTool]:
    reserved = set()
    if config.subagents:
        reserved.add("delegate")
    if enable_clarification:
        reserved.update(tool.name for tool in ClarificationMiddleware.tools)
    if config.skills.paths or (
        settings.cloud.skills.enabled and config.skills.cloud_names
    ):
        reserved.update(("load_skill", "read_skill_resource"))
    resolved = []
    for alias in config.tools:
        if alias not in tools:
            raise ConfigError(f"{path}: tools: unknown tool {alias!r}")
        tool = tools[alias]
        name = (
            tool.name if isinstance(tool, BaseTool) else getattr(tool, "__name__", None)
        )
        if not name or not (callable(tool) or isinstance(tool, BaseTool)):
            raise ConfigError(f"{path}: tools: invalid registered tool {alias!r}")
        if name in reserved:
            raise ConfigError(f"{path}: tools: duplicate tool name {name!r}")
        reserved.add(name)
        resolved.append(tool)
    return resolved


def _resolve_tool_names(
    aliases: Sequence[str],
    field: str,
    config: AgentConfig,
    tools: Mapping[str, RegisteredTool],
    path: Path,
) -> list[str]:
    if unknown := set(aliases).difference(config.tools):
        raise ConfigError(f"{path}: {field}: inactive tool aliases {sorted(unknown)!r}")
    return [
        tool.name if isinstance(tool := tools[alias], BaseTool) else tool.__name__
        for alias in aliases
    ]


def _build_parts(
    definition: _Definition,
    settings: GlobalConfig,
    resources: ExitStack,
    adapters: Mapping[str, ChatModelAdapter] | None,
    enable_call_limits: bool,
) -> tuple[BaseChatModel, str | None, list[AgentMiddleware]]:
    config = definition.config
    try:
        model = create_chat_model(definition.model.to_llm_config(), adapters=adapters)
        summary_model = model
        if definition.summary_model is not None:
            summary_model = create_chat_model(
                definition.summary_model.to_llm_config(), adapters=adapters
            )
    except (TypeError, ValueError, ImportError) as error:
        raise ConfigError(f"{definition.path}: {error}") from error

    prompt = config.system_prompt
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

    middleware: list[AgentMiddleware] = []
    if definition.approval_tool_names:
        middleware.append(ToolApprovalMiddleware(definition.approval_tool_names))
    if enable_call_limits:
        middleware.append(ToolCallBudgetMiddleware(mcp_tools=definition.mcp_tool_names))
    if config.tool_errors is not None:
        middleware.append(ToolErrorMiddleware(mcp_tools=definition.mcp_tool_names))
    if config.tool_output is not None:
        middleware.append(
            ToolOutputMiddleware(
                max_tokens_per_result=config.tool_output.max_tokens_per_result,
                max_total_tokens=config.tool_output.max_total_tokens,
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
    if registry := _skill_registry(definition, settings, resources):
        middleware.append(SkillsMiddleware(registry))
    if definition.subagents:
        specs = []
        for name, description, child in definition.subagents:
            child_model, child_prompt, child_middleware = _build_parts(
                child, settings, resources, adapters, enable_call_limits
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
                    tools=child.tools,
                    middleware=child_middleware,
                )
            )
        middleware.append(SubagentsMiddleware(specs))
    if config.token_estimation:
        middleware.append(TokenEstimationMiddleware())
    return model, prompt, middleware


def _skill_registry(
    definition: _Definition, settings: GlobalConfig, resources: ExitStack
) -> SkillRegistry | None:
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
        registries.insert(0, cloud)
    return SkillRegistry.merge(*registries) if registries else None


def _nacos_client(endpoint: NacosEndpointConfig) -> NacosClient:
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
