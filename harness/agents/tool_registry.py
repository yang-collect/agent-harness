"""解析角色内的工具别名，并绑定工具执行与遥测身份。"""

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.tools import BaseTool, tool

from harness._internal import (
    MCP_SERVER_METADATA_KEY,
    MCP_TOOL_METADATA_KEY,
    TOOL_SOURCE_MCP,
    TOOL_SOURCE_METADATA_KEY,
    TOOL_SOURCE_TOOL,
    ToolSource,
)
from harness.config import AgentConfig, ConfigError, GlobalConfig
from harness.mcp import MCPToolReference

type RegisteredTool = BaseTool | Callable[..., Any]


@dataclass(frozen=True, slots=True)
class ToolRegistration:
    alias: str
    name: str
    source: ToolSource
    binding: RegisteredTool | MCPToolReference


def resolve_tools(
    config: AgentConfig,
    settings: GlobalConfig,
    tools: Mapping[str, RegisteredTool],
    path: Path,
    injected_names: Collection[str],
) -> dict[str, ToolRegistration]:
    """把 Agent 配置中的工具别名解析为注册表，并做冲突与引用校验。

    按配置顺序登记普通工具与原生 MCP 工具引用：工具实际名冲突（含与中间件
    预留名冲突）与 MCP 别名重复都会抛出 ConfigError；最后校验 tool_history
    各分组引用的工具名均已注册。返回别名到 ToolRegistration 的映射。
    """
    if unknown := sorted(set(config.mcp_tools) - set(config.tools)):
        raise ConfigError(f"{path}: mcp_tools: inactive tool aliases {unknown!r}")
    mcp_aliases = set(config.mcp_tools)
    names = set(injected_names)
    # 记录每个工具名首次被哪个别名占用,冲突报错直接指出两处来源。
    name_owners: dict[str, str] = {}
    registrations = {}
    for alias in config.tools:
        if alias not in tools:
            raise ConfigError(f"{path}: tools: unknown tool {alias!r}")
        binding = tools[alias]
        name = (
            binding.name
            if isinstance(binding, BaseTool)
            else getattr(binding, "__name__", None)
        )
        if (
            not isinstance(name, str)
            or not name
            or not callable(binding)
            and not isinstance(binding, BaseTool)
        ):
            raise ConfigError(f"{path}: tools: invalid registered tool {alias!r}")
        if name in names:
            owner = name_owners.get(name)
            origin = (
                f"alias {owner!r}"
                if owner is not None
                else "a middleware-reserved tool name"
            )
            raise ConfigError(
                f"{path}: tools: tool name {name!r} is already used by {origin}; "
                f"current alias is {alias!r}"
            )
        name_owners[name] = alias
        names.add(name)
        source = TOOL_SOURCE_MCP if alias in mcp_aliases else TOOL_SOURCE_TOOL
        registrations[alias] = ToolRegistration(alias, name, source, binding)
    for reference in _resolve_mcp_references(config, settings, path):
        alias = reference.alias
        if alias in registrations or alias in names:
            raise ConfigError(
                f"{path}: mcp.{reference.server}: duplicate tool alias {alias!r}"
            )
        names.add(alias)
        registrations[alias] = ToolRegistration(alias, alias, TOOL_SOURCE_MCP, reference)
    if config.tool_history is not None:
        for group_name, group in config.tool_history.groups.items():
            if unknown := sorted(set(group.tools) - names):
                raise ConfigError(
                    f"{path}: tool_history.groups.{group_name}.tools: unregistered tool names {unknown!r}"
                )
    return registrations


def _resolve_mcp_references(
    config: AgentConfig, settings: GlobalConfig, path: Path
) -> list[MCPToolReference]:
    """把 mcp 配置解析为 MCPToolReference 列表，并校验引用合法性。

    服务器必须已注册在全局配置中；字符串形式的选择自动生成 server__tool
    形式的别名，超出合法字符集时要求显式指定别名；同一服务器下重复引用
    同一远程工具也会报错。
    """
    references = []
    for server, selections in config.mcp.items():
        if server not in settings.mcp_servers:
            raise ConfigError(f"{path}: mcp.{server}: unknown MCP server")
        seen = set()
        for selection in selections:
            if isinstance(selection, str):
                name, alias = selection, f"{server}__{selection}"
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", alias):
                    raise ConfigError(
                        f"{path}: mcp.{server}: tool {name!r} requires an explicit alias"
                    )
            else:
                name, alias = selection.name, selection.alias
            if name in seen:
                raise ConfigError(
                    f"{path}: mcp.{server}: duplicate remote tool {name!r}"
                )
            seen.add(name)
            references.append(MCPToolReference(server, name, alias))
    return references


def bind_tools(
    registrations: Mapping[str, ToolRegistration],
    native_tools: Mapping[MCPToolReference, BaseTool],
    path: Path,
) -> list[BaseTool]:
    """把注册表绑定成可执行的工具列表，并写入来源与 MCP 遥测元数据。

    MCP 引用取自连接成功后的 native_tools，普通函数经 tool 装饰器转换；每个
    工具副本的 metadata 标记来源，MCP 工具额外带上服务器与工具名，非 MCP
    工具则移除这两项，避免复用底层对象时残留旧标记。
    """
    tools = []
    for registration in registrations.values():
        binding = registration.binding
        if isinstance(binding, MCPToolReference):
            original = native_tools[binding]
        elif isinstance(binding, BaseTool):
            original = binding
        else:
            try:
                original = tool(binding)
            except (TypeError, ValueError) as error:
                raise ConfigError(
                    f"{path}: tools: {registration.alias!r}: {error}"
                ) from error
        metadata = dict(original.metadata or {})
        metadata[TOOL_SOURCE_METADATA_KEY] = registration.source
        if isinstance(binding, MCPToolReference):
            metadata[MCP_SERVER_METADATA_KEY], metadata[MCP_TOOL_METADATA_KEY] = (
                binding.route
            )
        else:
            metadata.pop(MCP_SERVER_METADATA_KEY, None)
            metadata.pop(MCP_TOOL_METADATA_KEY, None)
        tools.append(original.model_copy(update={"metadata": metadata}))
    return tools
