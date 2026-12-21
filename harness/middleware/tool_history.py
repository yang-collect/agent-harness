"""按工具策略裁剪发送给模型的历史结果。"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .hooks import ModelCallHooksMixin
from .token_estimation import estimate_message_tokens, estimate_request_input
from .tool_output import text_content, truncate

_OMITTED = "[Earlier tool output omitted]"
# 策略未指定 max_excerpt_bytes 时的默认摘录长度：保留开头约几百字节，足以辨认结果内容。
_DEFAULT_EXCERPT_BYTES = 512


@dataclass(frozen=True)
class ToolHistoryPolicy:
    action: Literal["keep", "excerpt", "omit"]
    max_excerpt_bytes: int | None = None


class ToolHistoryMiddleware(ModelCallHooksMixin, AgentMiddleware):
    """只替换请求里的历史成功结果，保留原有调用与结果消息的配对。"""

    def __init__(
        self,
        *,
        trigger_tokens: int,
        keep_recent_batches: int,
        policies: Mapping[str, ToolHistoryPolicy],
    ) -> None:
        """保存触发阈值、保留的最近批次数与各工具的裁剪策略。"""
        self.trigger_tokens = trigger_tokens
        self.keep_recent_batches = keep_recent_batches
        self.policies = dict(policies)

    def _transform(self, request: ModelRequest) -> ModelRequest:
        """裁剪请求中的历史成功结果，直到估算输入降到触发阈值以内。

        只考虑 keep_recent_batches 之外的已完成批次，最新 AI 消息发起
        的调用即使配额允许也不裁剪；按批次统计可节省的 Token 数，优先
        应用节省量最大的批次，相同则先裁剪较早的批次，目标量扣完即
        停止。无候选批次或请求本就不超阈值时原样返回。
        """
        messages = request.messages
        batches = list(_completed_batches(messages))
        eligible_count = len(batches) - self.keep_recent_batches
        if eligible_count <= 0:
            return request

        # remaining 是需要节省的目标量：请求估算 token 超出触发阈值多少，
        # 后续按批次节省量扣减，扣完即停止裁剪。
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
                # 最后一条 AI 消息发起的工具调用属于当前轮次，模型尚未消费其
                # 结果，即使批次配额允许也不裁剪，避免破坏本轮上下文。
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
        """按工具策略返回历史结果的替换内容；无需替换时返回 None。

        仅作用于策略命中且状态为 success 的结果；omit 用占位文本整体
        替换，excerpt 在结果超过 max_excerpt_bytes（缺省 512 字节）时
        截断，错误结果无论多长都完整保留。
        """
        policy = self.policies.get(name)
        # excerpt/omit 只作用于成功结果：错误结果无论多长都完整保留，
        # 模型需要完整错误信息才能判断如何恢复。
        if policy is None or policy.action == "keep" or result.status != "success":
            return None
        if policy.action == "omit":
            content = _OMITTED
        else:
            text = text_content(result)
            limit = policy.max_excerpt_bytes or _DEFAULT_EXCERPT_BYTES
            # 短结果保留原样，包括其中的结构化文本块。
            if len(text.encode("utf-8", errors="replace")) <= limit:
                return None
            content = truncate(text, limit)
        return result.model_copy(update={"content": content})


def _completed_batches(
    messages: Sequence[BaseMessage],
) -> Iterator[list[tuple[int, str, ToolMessage]]]:
    """按消息顺序找出全部已完成的工具调用批次并逐批产出。

    批次是 (消息下标, 工具名, ToolMessage) 的列表：要求 AI 消息的
    tool_calls 均带有效 ID，且每条 call 都能在其后按 tool_call_id
    依序找到对应的 ToolMessage，中途断开或 ID 缺失的批次被跳过。
    """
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
