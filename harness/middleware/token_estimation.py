"""Estimate the input size of an Agent chat model request."""

from collections.abc import Awaitable, Callable
from math import ceil
from typing import Any
from unicodedata import east_asian_width

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately


class TokenEstimationMiddleware(AgentMiddleware):
    """Publish estimated input tokens to the LangGraph custom stream."""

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
        messages = request.messages
        if request.system_message is not None:
            messages = [request.system_message, *messages]
        baseline = count_tokens_approximately(messages, tools=request.tools)
        # LangChain already counts each character as a quarter token. Bring
        # wide and fullwidth characters in message text up to about one token.
        wide_chars = sum(_wide_message_characters(message) for message in messages)
        request.runtime.stream_writer(
            {
                "type": "token_estimate",
                "estimated_input_tokens": baseline + ceil(wide_chars * 0.75)+3000, # 加上3k的输出预估
            }
        )


def _wide_characters(text: str) -> int:
    if text.isascii():
        return 0
    return sum(east_asian_width(char) in {"W", "F"} for char in text)


def _wide_message_characters(message: BaseMessage) -> int:
    count = _wide_characters(message.name or "")
    if isinstance(message, ToolMessage):
        count += _wide_characters(message.tool_call_id)

    if isinstance(message.content, str):
        count += _wide_characters(message.content)
        if isinstance(message, AIMessage) and message.tool_calls:
            count += _wide_characters(repr(message.tool_calls))
        return count

    for block in message.content:
        if isinstance(block, str):
            count += _wide_characters(block)
        elif block.get("type") == "text":
            count += _wide_characters(block.get("text", ""))
        elif block.get("type") not in {"image", "image_url"}:
            count += _wide_characters(repr(block))
    return count
