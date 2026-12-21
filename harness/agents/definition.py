"""从 YAML 配置读取、解析并校验 Agent 定义树。

configured.py 专注生命周期编排与图装配;本模块承载全局配置加载、
Agent 及其 Subagent 的递归读取、模型/工具解析与执行范围校验。
"""

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Checkpointer

from harness._internal import TOOL_SOURCE_MCP
from harness.config import (
    AgentConfig,
    ConfigError,
    GlobalConfig,
    ModelConfig,
    load_agent_config,
    load_global_config,
)
from harness.mcp import MCPToolReference
from harness.middleware import ClarificationMiddleware, TaskNotesMiddleware
from harness.skills.middleware import SkillsMiddleware
from harness.tools import (
    calculate,
    create_docker_run_tool,
    current_time,
    string_length,
)

from .subagents import SubagentsMiddleware
from .tool_registry import RegisteredTool, ToolRegistration, resolve_tools

# 内置工具与调用方注册的工具合并,后者可覆盖同名内置工具。
_BUILTIN_TOOLS = {tool.name: tool for tool in (calculate, current_time, string_length)}
_LOGGER = logging.getLogger(__name__)


@dataclass
class Definition:
    """读取并解析 YAML 配置后得到的单个 Agent 定义(含其 Subagent)。"""

    path: Path
    config: AgentConfig
    model: ModelConfig
    summary_model: ModelConfig | None
    tools: dict[str, ToolRegistration]
    approval_tool_names: list[str]
    subagents: list[tuple[str, str, "Definition"]]
    # 中间件注入的预留工具名;装配自检用它核对实际注入的中间件集合。
    injected_names: tuple[str, ...] = ()

    @property
    def native_mcp_tools(self) -> tuple[MCPToolReference, ...]:
        """收集工具注册表中绑定到 MCPToolReference 的原生 MCP 工具引用。"""
        return tuple(
            registration.binding
            for registration in self.tools.values()
            if isinstance(registration.binding, MCPToolReference)
        )

    def walk(self) -> Iterator["Definition"]:
        """深度优先遍历定义树，先产出自身，再依次产出各 Subagent。"""
        yield self
        for _, _, child in self.subagents:
            yield from child.walk()


def load_definition(
    global_path: str | Path,
    agent_path: str | Path,
    tools: Mapping[str, RegisteredTool] | None,
    checkpointer: Checkpointer,
    *,
    global_settings: GlobalConfig | None = None,
) -> tuple[GlobalConfig, Definition]:
    """加载全局配置并递归读取 Agent 定义，返回全局配置与定义树。

    全局配置缺省时从 global_path 读取，也可经 global_settings 复用调用方已
    加载的配置；随后校验执行范围，并阻断顶层要求审批的 MCP 工具路由下放给
    任何 Subagent——Subagent 不装配审批中间件，下放会形成提权漏洞。
    """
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
    # 顶层已要求审批的 MCP 工具不得下放给任何 Subagent:Subagent 不装配
    # ToolApprovalMiddleware(_validate_execution_scope 强制),若把同一路由的
    # 工具交给它,即可绕过人工审批直接执行,形成提权漏洞。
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


def _approval_tool_names(
    config: AgentConfig,
    registered: Mapping[str, ToolRegistration],
    path: Path,
) -> list[str]:
    """从注册表派生审批路由所需的工具可见名;别名必须已注册。"""
    approval = config.tool_approval
    if approval is None:
        return []
    if unknown := sorted(set(approval.tools) - registered.keys()):
        raise ConfigError(
            f"{path}: tool_approval.tools: inactive tool aliases {unknown!r}"
        )
    names = [registered[alias].name for alias in approval.tools]
    if approval.mcp:
        mcp_names = [
            entry.name
            for entry in registered.values()
            if entry.source == TOOL_SOURCE_MCP
        ]
        if not mcp_names:
            raise ConfigError(
                f"{path}: tool_approval.mcp requires at least one tool in mcp or mcp_tools"
            )
        names.extend(mcp_names)
    return names


def _read_agent(
    path: Path,
    settings: GlobalConfig,
    global_dir: Path,
    tools: Mapping[str, RegisteredTool],
    ancestors: tuple[Path, ...] = (),
) -> Definition:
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
    # 每个注入条件须与 configured._build_parts 的中间件追加条件一一对应
    # (clarification 仅顶层生效:此处 not ancestors 对应彼处 not is_subagent);
    # 两侧各自维护,不同步会让装配自检的预留名核对静默失效。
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
    approval_tool_names = _approval_tool_names(config, registered, path)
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
    definition = Definition(
        path,
        config,
        model,
        summary_model,
        registered,
        approval_tool_names,
        subagents,
        tuple(sorted(injected)),
    )
    if ancestors:
        # 处于 Subagent 递归中时,按 Subagent 的更严格约束再校验一次。
        _validate_execution_scope(definition, is_subagent=True)
    return definition


def _validate_execution_scope(
    definition: Definition, *, is_subagent: bool, checkpointer: Checkpointer = None
) -> None:
    """校验澄清与工具审批的启用条件:二者均依赖 checkpointer,且仅顶层 Agent 完整可用。"""
    path, config = definition.path, definition.config
    if is_subagent:
        if definition.approval_tool_names:
            raise ConfigError(f"{path}: tool_approval requires a top-level Agent")
        inactive = []
        if config.clarification:
            inactive.append("clarification")
        # call_limits 仅在顶层图的 open_execution 接线;预算回调随回调继承传播进
        # Subagent,子图中间件共享同一预算,故 Subagent 自身的 call_limits 无从生效。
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
