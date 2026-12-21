"""限制发送给 Agent 模型的工具结果内容大小。"""

import logging
from time import time_ns

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime
from opentelemetry._logs import Logger, SeverityNumber

from harness._internal.defaults import (
    DEFAULT_MAX_TOKENS_PER_RESULT,
    DEFAULT_MAX_TOTAL_TOKENS,
)

_TRUNCATED = b"\n[truncated]\n"
_NON_TEXT_OMITTED = "[non-text tool content omitted]"
# 运行时事件文案,保持英文原文。
_EVENT_BODY = "Tool output was adjusted by the truncation policy"

_LOGGER = logging.getLogger(__name__)


class ToolOutputMiddleware(AgentMiddleware):
    """以 UTF-8 字节长度作为保守的 Token 估算,限制工具结果负载的大小。"""

    def __init__(
        self,
        *,
        max_tokens_per_result: int = DEFAULT_MAX_TOKENS_PER_RESULT,
        max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
        telemetry_logger: Logger | None = None,
    ) -> None:
        """校验并保存单条与总量的 Token 预算及可选的遥测 Logger。

        两个预算参数必须严格是正整数；bool 是 int 的子类，也被拒绝。
        """
        # 用 type() 严格判断类型:bool 是 int 的子类,必须一并拒绝。
        if type(max_tokens_per_result) is not int or max_tokens_per_result < 1:
            raise ValueError("max_tokens_per_result must be a positive integer")
        if type(max_total_tokens) is not int or max_total_tokens < 1:
            raise ValueError("max_total_tokens must be a positive integer")
        self.max_tokens_per_result = max_tokens_per_result
        self.max_total_tokens = max_total_tokens
        self._telemetry_logger = telemetry_logger

    def before_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """按预算截断状态中的工具结果，返回待更新的消息。

        从最新消息向前分配总预算，每条结果按剩余预算与单条上限的
        较小值截断；与拍平后的原文比较，内容未变化时不产生更新与
        遥测事件，预算耗尽后更旧的结果被整体清空。
        """
        remaining = self.max_total_tokens
        updates = []
        # 从最新的消息向前分配总预算;预算耗尽后,更旧的工具结果会被清空。
        for message in reversed(state["messages"]):
            if not isinstance(message, ToolMessage):
                continue
            limit = min(remaining, self.max_tokens_per_result)
            original = text_content(message)
            budgeted = truncate(original, limit) if limit else ""
            remaining -= len(budgeted.encode("utf-8"))
            # 与拍平后的文本比较:块列表内容在未实际截断时保持原样,
            # 既不丢块结构,也不产生 before==after 的虚假遥测事件。
            if budgeted != original:
                self._record_change(message.tool_call_id, original, budgeted, limit)
                updates.append(message.model_copy(update={"content": budgeted}))
        # messages reducer 会按消息 ID 原地替换对应的工具结果。
        return {"messages": updates} if updates else None

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        """异步入口，直接复用同步实现 before_model。"""
        return self.before_model(state, runtime)

    def _record_change(
        self, tool_call_id: str, original: str, budgeted: str, limit: int
    ) -> None:
        """按 tracing-schema 记录被改写的工具结果;遥测失败只降级为日志。"""
        if self._telemetry_logger is None:
            return
        try:
            self._telemetry_logger.emit(
                timestamp=time_ns(),
                event_name="harness.tool.output_changed",
                body=_EVENT_BODY,
                severity_number=SeverityNumber.INFO,
                severity_text="INFO",
                attributes={
                    "gen_ai.tool.call.id": tool_call_id,
                    # budgeted 为空当且仅当 limit 为 0(总预算耗尽,结果被整体清空),
                    # 借此区分限流原因;单条结果超限则记为 per_result_limit。
                    "harness.reason": (
                        "total_token_budget" if not budgeted else "per_result_limit"
                    ),
                    "harness.tool.output_bytes.before": len(original.encode("utf-8")),
                    "harness.tool.output_bytes.after": len(budgeted.encode("utf-8")),
                    "harness.limit.value": limit,
                },
            )
        except Exception as error:  # noqa: BLE001 - 遥测失败只降级为日志
            _LOGGER.warning("Telemetry log capture failed (%s)", type(error).__name__)


def text_content(message: ToolMessage) -> str:
    """取工具结果的可读文本，供按字节截断使用。

    字符串内容原样返回；块列表内容只保留文本块，非文本块以占位
    标记告知模型此处内容被省略。
    """
    if isinstance(message.content, str):
        return message.content

    sections = []
    omitted = False
    for block in message.content:
        if isinstance(block, str):
            sections.append(block)
        elif block.get("type") == "text" and isinstance(block.get("text"), str):
            sections.append(block["text"])
        else:
            # 非文本块无法按字节截断,用占位标记告知模型此处内容被省略。
            omitted = True
    if omitted:
        sections.append(_NON_TEXT_OMITTED)
    return "\n".join(sections)


def truncate(text: str, limit: int) -> str:
    """把文本截断到 UTF-8 字节上限，超长时保留结尾四分之一。

    无法编码的码点用 replace 兜底，按字节切割可能切断多字节字符，
    解码时忽略残缺序列；上限放不下截断标记时直接硬截。
    """
    # replace 兜底无法编码的码点(如孤立代理项),保证编码不抛异常。
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return encoded.decode("utf-8")
    if limit <= len(_TRUNCATED):
        return encoded[:limit].decode("utf-8", errors="ignore")

    available = limit - len(_TRUNCATED)
    # 保留结尾的四分之一,截断后仍能看到结果末尾的上下文。
    tail_size = available // 4
    # 按字节切割可能切断多字节字符,解码时忽略残缺序列。
    head = encoded[: available - tail_size].decode("utf-8", errors="ignore")
    tail = encoded[-tail_size:].decode("utf-8", errors="ignore") if tail_size else ""
    return head + _TRUNCATED.decode("ascii") + tail
