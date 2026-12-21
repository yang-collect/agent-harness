"""估算 Agent 聊天模型请求的输入规模。"""

from collections.abc import Sequence
from math import ceil
from typing import Any
from unicodedata import east_asian_width

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import BaseTool

from .hooks import ModelCallHooksMixin

# 回答余量:估算只覆盖请求输入,补上模型即将生成的回答开销。
_RESPONSE_TOKEN_HEADROOM = 3000


class TokenEstimationMiddleware(ModelCallHooksMixin, AgentMiddleware):
    """把估算出的输入 Token 数发布到 LangGraph 自定义流。"""

    def _observe(self, request: ModelRequest[Any]) -> None:
        """把估算出的输入 Token 数加上回答余量后写入 LangGraph 自定义流。"""
        request.runtime.stream_writer(
            {
                "type": "token_estimate",
                "estimated_input_tokens": (
                    estimate_request_input(request) + _RESPONSE_TOKEN_HEADROOM
                ),
            }
        )


def estimate_request_input(request: ModelRequest[Any]) -> int:
    """估算一次模型请求的输入 Token 数，含系统提示、全部消息与工具定义。"""
    messages = request.messages
    if request.system_message is not None:
        messages = [request.system_message, *messages]
    return estimate_message_tokens(messages, tools=request.tools)


def estimate_message_tokens(
    messages: Sequence[BaseMessage],
    *,
    tools: list[BaseTool | dict[str, Any]] | None = None,
) -> int:
    """估算一组消息的 Token 数，可选计入工具定义。

    以 LangChain 的近似计数为基线，再按 0.75 系数补偿宽字符与全角
    字符的成本。
    """
    baseline = count_tokens_approximately(messages, tools=tools)
    # 补偿近似计数中宽字符和全角字符的成本。
    wide_chars = sum(_wide_message_characters(message) for message in messages)
    return baseline + ceil(wide_chars * 0.75)


def _wide_characters(text: str) -> int:
    """统计文本中东亚宽度为 W 或 F 的宽字符数量，纯 ASCII 直接返回 0。"""
    if text.isascii():
        # 纯 ASCII 文本必然不含宽字符,直接走快速路径。
        return 0
    return sum(east_asian_width(char) in {"W", "F"} for char in text)


def _wide_message_characters(message: BaseMessage) -> int:
    """统计单条消息中宽字符的数量，覆盖消息各处的文本来源。

    依次计入 name、ToolMessage 的 tool_call_id、文本内容，AI 消息的
    tool_calls 按其 repr 计入；内容为块列表时逐块处理，图片块（通常
    含 base64 数据）被排除以免夸大估算，其余非文本块按 repr 计入。
    """
    count = _wide_characters(message.name or "")
    if isinstance(message, ToolMessage):
        count += _wide_characters(message.tool_call_id)

    if isinstance(message.content, str):
        count += _wide_characters(message.content)
        if isinstance(message, AIMessage) and message.tool_calls:
            # tool_calls 会随请求一起发送,其 repr 也要计入估算。
            count += _wide_characters(repr(message.tool_calls))
        return count

    for block in message.content:
        if isinstance(block, str):
            count += _wide_characters(block)
        elif block.get("type") == "text":
            count += _wide_characters(block.get("text", ""))
        elif block.get("type") not in {"image", "image_url"}:
            # 图片块(通常含 base64 数据)会被排除,避免严重夸大 Token 估算。
            count += _wide_characters(repr(block))
    return count
