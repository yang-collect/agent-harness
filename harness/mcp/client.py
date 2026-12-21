"""发现已授权的 MCP 工具并将其接入 Harness 的工具执行链。"""

import json
from asyncio import timeout
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from os import getenv
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from httpx2 import TimeoutException, TransportError
from jsonschema import SchemaError, ValidationError
from jsonschema.validators import validator_for
from langchain.mcp import as_langchain_tool
from langchain_core.tools import BaseTool
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CONNECTION_CLOSED,
    REQUEST_TIMEOUT,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    Tool,
)
from referencing import Registry
from referencing.exceptions import Unresolvable

from harness.config import ConfigError, MCPHTTPConfig, MCPServerConfig, MCPStdioConfig
from harness.mcp import MCPToolError, MCPToolReference

_MAX_CONTENT_BYTES = 64 * 1024
_TRUNCATED = "\n[truncated]"


async def load_mcp_tools(
    references: Sequence[tuple[Path, MCPToolReference]],
    servers: Mapping[str, MCPServerConfig],
    global_path: Path,
    resources: AsyncExitStack,
) -> dict[MCPToolReference, BaseTool]:
    """每个被引用的服务只读取一次目录，并保留 stdio 进程至图关闭。"""
    by_server: dict[str, dict[MCPToolReference, Path]] = {}
    for path, reference in references:
        by_server.setdefault(reference.server, {}).setdefault(reference, path)

    tools = {}
    for server, selections in by_server.items():
        config = servers[server]
        persistent = isinstance(config, MCPStdioConfig)
        try:
            client = _create_client(config, global_path.parent)
            async with AsyncExitStack() as discovery:
                stack = resources if persistent else discovery
                if persistent:
                    stack.push_async_callback(client.close)
                async with timeout(config.discovery_timeout_seconds):
                    await stack.enter_async_context(client)
                    names = {reference.name for reference in selections}
                    catalog = {}
                    for tool in await client.list_tools():
                        if tool.name not in names:
                            continue
                        if tool.name in catalog:
                            raise ConfigError(
                                f"{global_path}: mcp_servers.{server}: "
                                f"remote catalog contains duplicate tool {tool.name!r}"
                            )
                        catalog[tool.name] = tool
                    for reference, path in selections.items():
                        if reference.name not in catalog:
                            raise ConfigError(
                                f"{path}: mcp.{server}: unknown remote tool {reference.name!r}"
                            )
                        tools[reference] = await _adapt_tool(
                            catalog[reference.name], reference, client, config, path
                        )
        except ConfigError:
            raise
        except Exception as error:  # noqa: BLE001
            # 底层连接异常可能带请求 URL、认证信息或服务端响应体。
            path = next(iter(selections.values()))
            detail = (
                str(error)
                if isinstance(error, _MissingCredential)
                else _failure_kind(error)
            )
            raise ConfigError(
                f"{path}: mcp.{server}: discovery failed ({detail})"
            ) from None
    return tools


class _MissingCredential(ValueError):
    pass


def _credential(name: str) -> str:
    """读取环境变量作为凭据；未设置或为空白时抛出 _MissingCredential。"""
    value = getenv(name)
    if value is None or not value.strip():
        raise _MissingCredential(f"environment variable {name!r} is unset or empty")
    return value


def _create_client(config: MCPServerConfig, global_dir: Path) -> Client:
    """按服务端配置创建 fastmcp Client 及其传输层。

    HTTP 配置按需从环境变量读取 Bearer Token；stdio 配置解析工作目录
    并展开 env 映射中的凭据。客户端超时取发现与调用超时中的较大者，
    初始化超时用发现超时。
    """
    if isinstance(config, MCPHTTPConfig):
        headers = (
            {"Authorization": f"Bearer {_credential(config.token_env)}"}
            if config.token_env is not None
            else None
        )
        transport = StreamableHttpTransport(config.url, headers=headers)
    else:
        cwd = global_dir / Path(config.cwd).expanduser() if config.cwd else global_dir
        transport = StdioTransport(
            command=config.command,
            args=config.args,
            cwd=str(cwd.resolve()),
            env={key: _credential(value) for key, value in config.env.items()},
            keep_alive=False,
        )
    return Client(
        transport,
        timeout=max(config.discovery_timeout_seconds, config.call_timeout_seconds),
        init_timeout=config.discovery_timeout_seconds,
    )


async def _adapt_tool(
    remote: Tool,
    reference: MCPToolReference,
    client: Client,
    config: MCPServerConfig,
    path: Path,
) -> BaseTool:
    """把远端 MCP 工具适配成以别名著称暴露的 LangChain 工具。

    先为输入与输出 schema 建立校验器，再把 coroutine 替换为 call_tool：
    先校验参数，HTTP 调用独立建连、stdio 并行调用复用已打开的会话；
    超时、传输失败、服务端报错与输出不符合 schema 都转成已分类的
    MCPToolError，成功时返回 _tool_result 的结果。
    """
    arguments_validator = _schema_validator(
        remote.input_schema, "input", reference, path
    )
    result_validator = (
        _schema_validator(remote.output_schema, "output", reference, path)
        if remote.output_schema is not None
        else None
    )
    adapted = await as_langchain_tool(remote, client)

    async def call_tool(**arguments: Any) -> tuple[str, dict | None]:
        """执行一次远端 MCP 工具调用，返回 (文本, structured_content) 元组。"""
        try:
            arguments_validator.validate(arguments)
        except ValidationError:
            raise MCPToolError(
                "invalid_arguments", "Arguments do not match the MCP tool schema"
            ) from None
        except Unresolvable:
            raise MCPToolError(
                "execution_error", "MCP tool schema reference could not be resolved"
            ) from None

        # HTTP 调用独立建连，stdio 并行调用复用已打开的协议会话。
        connection = (
            client.new() if isinstance(config, MCPHTTPConfig) else nullcontext(client)
        )
        try:
            async with timeout(config.call_timeout_seconds):
                async with connection as connected:
                    # 沿用装配时取得的 schema。SDK 的 call_tool 会为新会话再请求目录。
                    result = await connected.session.send_request(
                        CallToolRequest(
                            params=CallToolRequestParams(
                                name=reference.name,
                                arguments=arguments,
                            )
                        ),
                        CallToolResult,
                    )
        except Exception as error:  # noqa: BLE001
            kind = _failure_kind(error)
            raise MCPToolError(kind, f"MCP request failed ({kind})") from None
        if result.is_error:
            raise MCPToolError("reported_failure", "MCP server reported a tool failure")
        if result_validator is not None:
            try:
                result_validator.validate(result.structured_content)
            except (ValidationError, Unresolvable):
                raise MCPToolError(
                    "reported_failure",
                    "MCP tool result does not match its output schema",
                ) from None
        return _tool_result(result)

    return adapted.model_copy(
        update={
            "name": reference.alias,
            "coroutine": call_tool,
            "handle_tool_error": False,
        }
    )


def _schema_validator(
    schema: dict, field: str, reference: MCPToolReference, path: Path
):
    """为工具 schema 构建可复用的 jsonschema 校验器。

    schema 必须描述 JSON object 且自身合法，否则抛出标注非法 field
    字段的 ConfigError；JSON Schema 引用只从空 Registry 解析，避免
    执行时下载外部文档。
    """
    validator_class = validator_for(schema)
    try:
        if schema.get("type") != "object":
            raise SchemaError("MCP tool schemas must describe JSON objects")
        validator_class.check_schema(schema)
    except SchemaError:
        raise ConfigError(
            f"{path}: mcp.{reference.server}: tool {reference.name!r} has an invalid {field} schema"
        ) from None
    # JSON Schema 引用只从已发现的 schema 解析，避免执行时下载外部文档。
    return validator_class(schema, registry=Registry())


def _failure_kind(error: Exception) -> str:
    """把底层异常归类为四种错误 kind，供 MCPToolError 使用。

    先识别超时与连接错误（含 MCP 协议码）；异常带根因时递归下钻，
    异常组则逐成员归类并取首个非 execution_error 的结果。
    """
    # 传输失败可能被客户端放进异常组，或作为会话异常的直接根因。
    if (
        isinstance(error, (TimeoutError, TimeoutException))
        or isinstance(error, MCPError)
        and error.code == REQUEST_TIMEOUT
    ):
        return "timeout"
    if isinstance(error, (OSError, EOFError, TransportError)) or (
        isinstance(error, MCPError) and error.code == CONNECTION_CLOSED
    ):
        return "connection_error"
    if isinstance(error.__cause__, Exception):
        return _failure_kind(error.__cause__)
    if isinstance(error, ExceptionGroup):
        for member in error.exceptions:
            if (kind := _failure_kind(member)) != "execution_error":
                return kind
    return "execution_error"


def _tool_result(result: CallToolResult) -> tuple[str, dict | None]:
    """把 CallToolResult 转成 (文本, structured_content) 元组。

    拼接全部文本块，非文本块以占位标记省略；structured_content 压缩
    成 JSON 后，体积不超限时作为 artifact 返回，无文本块时充当正文；
    拼接结果超过 64 KiB 时截断并标注，空结果返回占位文本。
    """
    parts = [block.text for block in result.content if block.type == "text"]
    structured = result.structured_content
    artifact = None
    if structured is not None:
        encoded = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
        if len(encoded.encode("utf-8", errors="replace")) <= _MAX_CONTENT_BYTES:
            artifact = {"structured_content": structured}
        if not parts:
            parts.append(encoded)
    if any(block.type != "text" for block in result.content):
        parts.append("[non-text MCP tool content omitted]")
    text = "\n".join(parts) or "[empty MCP tool result]"
    content = text.encode("utf-8", errors="replace")
    if len(content) <= _MAX_CONTENT_BYTES:
        return content.decode("utf-8"), artifact
    text = content[: _MAX_CONTENT_BYTES - len(_TRUNCATED)].decode("utf-8", "ignore")
    return text + _TRUNCATED, artifact
