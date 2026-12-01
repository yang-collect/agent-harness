"""Attribute tool failures and give the Agent a compact recovery hint."""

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

type ToolResult = ToolMessage | Command[Any] | list[ToolMessage | Command[Any]]

_VALIDATION_PREFIX = TOOL_INVOCATION_ERROR_TEMPLATE.partition("{tool_kwargs}")[0]
_HINTS = {
    "unknown_tool": "Choose a tool from the available tool list.",
    "invalid_arguments": "Check the tool schema and correct the arguments before trying again.",
    "timeout": "Check whether the operation completed before attempting it again.",
    "connection_error": "Check service availability before attempting the operation again.",
    "execution_error": "Check whether the operation completed before retrying or use an alternative.",
    "reported_failure": "Review the request or use an alternative tool.",
}


class ToolErrorMiddleware(AgentMiddleware):
    """Emit error attribution in ToolMessage content and response metadata."""

    def __init__(self, *, mcp_tools: Iterable[str] = ()) -> None:
        self._mcp_tools = frozenset(mcp_tools)

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]
    ) -> ToolResult:
        try:
            result = handler(request)
        except Exception as error:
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
        try:
            result = await handler(request)
        except Exception as error:
            if isinstance(
                error, (CallLimitExceededError, GraphBubbleUp)
            ) or is_invalid_resume(error):
                raise
            return self._from_exception(request, error)
        return self._attribute_result(request, result)

    def _from_exception(
        self, request: ToolCallRequest, error: Exception
    ) -> ToolMessage:
        if isinstance(error, ToolInvocationError):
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
        if all(
            original is updated
            for original, updated in zip(messages, updates, strict=True)
        ):
            return command
        return replace(command, update={**command.update, "messages": updates})

    def _attribute_message(
        self, request: ToolCallRequest, message: ToolMessage
    ) -> ToolMessage:
        if message.status != "error" or message.tool_call_id != request.tool_call["id"]:
            return message
        if request.tool is None:
            kind = "unknown_tool"
        elif message.text.startswith(
            _VALIDATION_PREFIX.format(tool_name=request.tool_call["name"])
        ):
            # LangGraph converts input validation to an error ToolMessage before the wrapper sees it.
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
        source = (
            "subagent" if subagents else "mcp" if name in self._mcp_tools else "tool"
        )
        attribution = {"tool": name, "source": source, "kind": kind}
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
