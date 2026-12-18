"""为工具失败标注归因,并给 Agent 一条简洁的恢复提示。"""

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp, is_invalid_resume
from langgraph.prebuilt.tool_node import (
    TOOL_INVOCATION_ERROR_TEMPLATE,
    ToolCallRequest,
    ToolInvocationError,
)
from langgraph.types import Command

from harness._internal import SUBAGENT_TOOL_METADATA_KEY
from harness.limits import CallLimitExceededError
from harness.mcp import MCPToolError

type ToolResult = ToolMessage | Command[Any] | list[ToolMessage | Command[Any]]

# 取 LangGraph 参数校验错误模板中 {tool_kwargs} 之前的固定前缀,用于把这类错误
# 识别为 invalid_arguments。
_VALIDATION_PREFIX = TOOL_INVOCATION_ERROR_TEMPLATE.partition("{tool_kwargs}")[0]
# 下列提示会拼进 ToolMessage 内容返回给模型,属于运行时文案,保持英文原文。
_HINTS = {
    "unknown_tool": "Choose a tool from the available tool list.",
    "invalid_arguments": "Check the tool schema and correct the arguments before trying again.",
    "timeout": "Check whether the operation completed before attempting it again.",
    "connection_error": "Check service availability before attempting the operation again.",
    "execution_error": "Check whether the operation completed before retrying or use an alternative.",
    "reported_failure": "Review the request or use an alternative tool.",
}


class ToolErrorMiddleware(AgentMiddleware):
    """把错误归因写入 ToolMessage 的 content 与 response_metadata。"""

    def __init__(
        self, *, mcp_tools: Iterable[str] = (), only_tools: Iterable[str] | None = None
    ) -> None:
        self._mcp_tools = frozenset(mcp_tools)
        self._only_tools = None if only_tools is None else frozenset(only_tools)

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]
    ) -> ToolResult:
        if (
            self._only_tools is not None
            and request.tool_call["name"] not in self._only_tools
        ):
            return handler(request)
        try:
            result = handler(request)
        except Exception as error:
            # 调用限额与 interrupt/resume 属于控制流异常,不是工具失败,必须原样上抛。
            if isinstance(
                error, (CallLimitExceededError, GraphBubbleUp)
            ) or is_invalid_resume(error):
                raise
            return self._from_exception(request, error)
        return self._attribute_result(request, result)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    ) -> ToolResult:
        if (
            self._only_tools is not None
            and request.tool_call["name"] not in self._only_tools
        ):
            return await handler(request)
        try:
            result = await handler(request)
        except Exception as error:
            # 调用限额与 interrupt/resume 属于控制流异常,不是工具失败,必须原样上抛。
            if isinstance(
                error, (CallLimitExceededError, GraphBubbleUp)
            ) or is_invalid_resume(error):
                raise
            return self._from_exception(request, error)
        return self._attribute_result(request, result)

    def _from_exception(
        self, request: ToolCallRequest, error: Exception
    ) -> ToolMessage:
        if isinstance(error, MCPToolError):
            kind = error.kind
        elif isinstance(error, ToolInvocationError):
            kind = "invalid_arguments"
        elif isinstance(error, TimeoutError):
            kind = "timeout"
        elif isinstance(error, ConnectionError):
            kind = "connection_error"
        else:
            kind = "execution_error"
        message = ToolMessage(
            "",
            name=request.tool_call["name"],
            tool_call_id=request.tool_call["id"],
            status="error",
        )
        return self._format_error(request, message, kind, type(error).__name__)

    def _attribute_result(
        self, request: ToolCallRequest, result: ToolResult
    ) -> ToolResult:
        if isinstance(result, list):
            return [
                self._attribute_message(request, item)
                if isinstance(item, ToolMessage)
                else self._attribute_command(request, item)
                for item in result
            ]
        if isinstance(result, Command):
            return self._attribute_command(request, result)
        return self._attribute_message(request, result)

    def _attribute_command(
        self, request: ToolCallRequest, command: Command[Any]
    ) -> Command[Any]:
        if not isinstance(command.update, dict):
            return command
        messages = command.update.get("messages")
        if not isinstance(messages, list):
            return command
        updates = [
            self._attribute_message(request, message)
            if isinstance(message, ToolMessage)
            else message
            for message in messages
        ]
        # 没有任何消息被改写时保持原 Command 不变,避免不必要的复制。
        if all(
            original is updated
            for original, updated in zip(messages, updates, strict=True)
        ):
            return command
        return replace(command, update={**command.update, "messages": updates})

    def _attribute_message(
        self, request: ToolCallRequest, message: ToolMessage
    ) -> ToolMessage:
        # 只归因当前 tool_call 产生的错误消息,不碰其他调用的结果。
        if message.status != "error" or message.tool_call_id != request.tool_call["id"]:
            return message
        attribution = message.response_metadata.get("tool_error")
        reported_kind = (
            attribution.get("kind") if isinstance(attribution, dict) else None
        )
        if request.tool is None:
            kind = "unknown_tool"
        elif isinstance(reported_kind, str) and reported_kind in _HINTS:
            exception_type = attribution.get("exception_type")
            return self._format_error(
                request,
                message,
                reported_kind,
                exception_type
                if isinstance(exception_type, str) and exception_type.isidentifier()
                else None,
            )
        elif message.text.startswith(
            _VALIDATION_PREFIX.format(tool_name=request.tool_call["name"])
        ):
            # LangGraph 在包装器介入之前,就已把参数校验失败转换成错误 ToolMessage。
            kind = "invalid_arguments"
        else:
            kind = "reported_failure"
        return self._format_error(request, message, kind)

    def _format_error(
        self,
        request: ToolCallRequest,
        message: ToolMessage,
        kind: str,
        exception_type: str | None = None,
    ) -> ToolMessage:
        name = request.tool_call["name"]
        tool_metadata = (
            (request.tool.metadata or {}) if request.tool is not None else {}
        )
        subagents = tool_metadata.get(SUBAGENT_TOOL_METADATA_KEY)
        # 归因优先级:子代理派发工具 > MCP 工具 > 普通工具。
        source = (
            "subagent" if subagents else "mcp" if name in self._mcp_tools else "tool"
        )
        attribution = {"tool": name, "source": source, "kind": kind}
        # 派发类工具通过 name 参数指定目标子代理,能匹配上才单独记录。
        target = request.tool_call["args"].get("name")
        if subagents and isinstance(target, str) and target in subagents:
            attribution["subagent"] = target
        if exception_type is not None:
            attribution["exception_type"] = exception_type
        label = f"{source}/{kind}"
        if "subagent" in attribution:
            label += f" ({attribution['subagent']})"
        return message.model_copy(
            update={
                "name": name,
                "content": f"{label}: {_HINTS[kind]}",
                "response_metadata": {
                    **message.response_metadata,
                    "tool_error": attribution,
                },
            }
        )
