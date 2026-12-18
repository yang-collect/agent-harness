"""按工具策略裁剪发送给模型的历史结果。"""

from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .token_estimation import estimate_message_tokens, estimate_request_input
from .tool_output import _text_content, _truncate

_OMITTED = "[Earlier tool output omitted]"
_DEFAULT_EXCERPT_BYTES = 512


@dataclass(frozen=True)
class ToolHistoryPolicy:
    action: Literal["keep", "excerpt", "omit"]
    max_excerpt_bytes: int | None = None


class ToolHistoryMiddleware(AgentMiddleware):
    """只替换请求里的历史成功结果，保留原有调用与结果消息的配对。"""

    def __init__(
        self,
        *,
        trigger_tokens: int,
        keep_recent_batches: int,
        policies: Mapping[str, ToolHistoryPolicy],
    ) -> None:
        self.trigger_tokens = trigger_tokens
        self.keep_recent_batches = keep_recent_batches
        self.policies = dict(policies)

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        return handler(self._prune(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._prune(request))

    def _prune(self, request: ModelRequest) -> ModelRequest:
        messages = request.messages
        batches = list(_completed_batches(messages))
        eligible_count = len(batches) - self.keep_recent_batches
        if eligible_count <= 0:
            return request

        remaining = estimate_request_input(request) - self.trigger_tokens
        if remaining <= 0:
            return request

        latest_ai = next(
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], AIMessage)
        )
        candidates = []
        for batch in batches[:eligible_count]:
            if batch[-1][0] >= latest_ai:
                continue
            updates = {}
            savings = 0
            for index, name, result in batch:
                replacement = self._replacement(name, result)
                if replacement is None:
                    continue
                saved = estimate_message_tokens([result]) - estimate_message_tokens(
                    [replacement]
                )
                if saved > 0:
                    updates[index] = replacement
                    savings += saved
            if updates:
                candidates.append((savings, updates))

        if not candidates:
            return request

        pruned = list(messages)
        # 优先选节省量最大的批次，节省量相同则先裁剪较早的批次。
        for savings, updates in sorted(candidates, key=lambda item: -item[0]):
            for index, replacement in updates.items():
                pruned[index] = replacement
            remaining -= savings
            if remaining <= 0:
                break
        return request.override(messages=pruned)

    def _replacement(self, name: str, result: ToolMessage) -> ToolMessage | None:
        policy = self.policies.get(name)
        if policy is None or policy.action == "keep" or result.status != "success":
            return None
        if policy.action == "omit":
            content = _OMITTED
        else:
            text = _text_content(result)
            limit = policy.max_excerpt_bytes or _DEFAULT_EXCERPT_BYTES
            # 短结果保留原样，包括其中的结构化文本块。
            if len(text.encode("utf-8", errors="replace")) <= limit:
                return None
            content = _truncate(text, limit)
        return result.model_copy(update={"content": content})


def _completed_batches(
    messages: Sequence[BaseMessage],
) -> Iterator[list[tuple[int, str, ToolMessage]]]:
    for index, message in enumerate(messages):
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        calls = {call["id"]: call["name"] for call in message.tool_calls if call["id"]}
        if len(calls) != len(message.tool_calls):
            continue
        batch = []
        for result_index in range(
            index + 1, min(index + 1 + len(calls), len(messages))
        ):
            result = messages[result_index]
            if not isinstance(result, ToolMessage) or result.tool_call_id not in calls:
                break
            batch.append((result_index, calls.pop(result.tool_call_id), result))
        if not calls:
            yield batch
