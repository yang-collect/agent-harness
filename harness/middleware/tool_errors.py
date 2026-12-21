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

from harness._internal import (
    SUBAGENT_TOOL_METADATA_KEY,
    TOOL_SOURCE_METADATA_KEY,
    TOOL_SOURCE_TOOL,
)
from harness.limits import CallLimitExceededError
from harness.mcp import MCPToolError

type ToolResult = ToolMessage | Command[Any] | list[ToolMessage | Command[Any]]

# 取 LangGraph 参数校验错误模板中 {tool_kwargs} 之前的固定前缀,用于把这类错误
# 识别为 invalid_arguments。前缀必须恰好只含 {tool_name} 占位符:后续按
# tool_name 格式化时若遇到其他占位符,会在错误归因路径上抛 KeyError——
# 把该假设失败移到导入期,上游模板形状变化时启动即报错而非运行期放大。
_VALIDATION_PREFIX = TOOL_INVOCATION_ERROR_TEMPLATE.partition("{tool_kwargs}")[0]
if (
    "{tool_name}" not in _VALIDATION_PREFIX
    or "{" in _VALIDATION_PREFIX.replace("{tool_name}", "")
    or "}" in _VALIDATION_PREFIX.replace("{tool_name}", "")
):  # pragma: no cover - 仅在上游模板形状变化时触发
    raise RuntimeError(
        "TOOL_INVOCATION_ERROR_TEMPLATE prefix has unexpected placeholders; "
        "update the invalid_arguments matching in tool_errors"
    )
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

    def __init__(self, *, only_tools: Iterable[str] | None = None) -> None:
        """保存需要归因的工具名集合；缺省时覆盖全部工具。"""
        self._only_tools = None if only_tools is None else frozenset(only_tools)

    @staticmethod
    def _is_control_flow(error: Exception) -> bool:
        """限额拦截与 interrupt/resume 属于控制流异常,必须原样上抛而非归因。"""
        return isinstance(
            error, (CallLimitExceededError, GraphBubbleUp)
        ) or is_invalid_resume(error)

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolResult]
    ) -> ToolResult:
        """同步包装工具调用，把异常与错误结果归因后返回。

        only_tools 未命中的工具直接放行；控制流异常（限额拦截、
        interrupt/resume）原样上抛，其余异常转成归因后的错误
        ToolMessage，正常结果经 _attribute_result 标注后返回。
        """
        if (
            self._only_tools is not None
            and request.tool_call["name"] not in self._only_tools
        ):
            return handler(request)
        try:
            result = handler(request)
        except Exception as error:
            if self._is_control_flow(error):
                raise
            return self._from_exception(request, error)
        return self._attribute_result(request, result)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolResult]],
    ) -> ToolResult:
        """异步包装工具调用，行为与同步版本 wrap_tool_call 一致。"""
        if (
            self._only_tools is not None
            and request.tool_call["name"] not in self._only_tools
        ):
            return await handler(request)
        try:
            result = await handler(request)
        except Exception as error:
            if self._is_control_flow(error):
                raise
            return self._from_exception(request, error)
        return self._attribute_result(request, result)

    def _from_exception(
        self, request: ToolCallRequest, error: Exception
    ) -> ToolMessage:
        """把工具抛出的异常分类，并构造待归因的错误 ToolMessage。

        依次匹配 MCP 工具错误、LangGraph 参数校验失败、超时与连接
        错误，其余归为执行错误；返回 status 为 error 的空消息，由
        _format_error 填充归因与恢复提示。
        """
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
        """给工具结果中的错误消息补上归因，结果结构保持不变。

        结果可能是单个 ToolMessage、Command 或两者的列表，逐一分派
        给对应的归因方法处理。
        """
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
        """归因 Command 更新携带的消息列表，其余情况原样返回。

        update 不是字典或不含消息列表时跳过；所有消息都未被改写时
        保持原 Command，避免不必要的复制。
        """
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
        """给本次调用产生的错误 ToolMessage 写入归因。

        状态非 error 或 tool_call_id 不匹配的消息原样返回；已带有效
        tool_error 元数据的沿用其 kind 与异常类型，工具不存在归为
        unknown_tool，命中 LangGraph 参数校验模板前缀归为
        invalid_arguments，其余归为 reported_failure。
        """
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
        """把归因信息写入消息的 content 与 response_metadata。

        content 改写为 source/kind 标签加恢复提示，派发类工具能匹配到
        目标子代理时标签附带子代理名；response_metadata 的 tool_error
        记录工具名、来源、kind 与异常类型等字段。
        """
        name = request.tool_call["name"]
        tool_metadata = (
            (request.tool.metadata or {}) if request.tool is not None else {}
        )
        subagents = tool_metadata.get(SUBAGENT_TOOL_METADATA_KEY)
        # 工具来源一律读取装配期写入的 metadata,不再保留按名字集合推断的回退。
        source = tool_metadata.get(TOOL_SOURCE_METADATA_KEY, TOOL_SOURCE_TOOL)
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
