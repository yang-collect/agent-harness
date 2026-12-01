"""估算 Agent 聊天模型请求的输入规模。"""

from collections.abc import Awaitable, Callable
from math import ceil
from typing import Any
from unicodedata import east_asian_width

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately


class TokenEstimationMiddleware(AgentMiddleware):
    """把估算出的输入 Token 数发布到 LangGraph 自定义流。"""

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        self._emit_estimate(request)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        self._emit_estimate(request)
        return await handler(request)

    @staticmethod
    def _emit_estimate(request: ModelRequest[Any]) -> None:
        # system_message 与 messages 分开存放,估算前要先拼出完整的请求消息列表。
        messages = request.messages
        if request.system_message is not None:
            messages = [request.system_message, *messages]
        baseline = count_tokens_approximately(messages, tools=request.tools)
        # LangChain 的近似计数把每个字符按 1/4 个 Token 计,因此要把消息文本中的
        # 宽字符与全角字符补偿到约 1 个 Token。
        wide_chars = sum(_wide_message_characters(message) for message in messages)
        request.runtime.stream_writer(
            {
                "type": "token_estimate",
                "estimated_input_tokens": baseline + ceil(wide_chars * 0.75)+3000, # 加上 3k 的输出预估
            }
        )


def _wide_characters(text: str) -> int:
    if text.isascii():
        # 纯 ASCII 文本必然不含宽字符,直接走快速路径。
        return 0
    return sum(east_asian_width(char) in {"W", "F"} for char in text)


def _wide_message_characters(message: BaseMessage) -> int:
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
