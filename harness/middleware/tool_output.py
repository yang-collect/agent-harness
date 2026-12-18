"""限制发送给 Agent 模型的工具结果内容大小。"""

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime

from harness._internal.defaults import (
    DEFAULT_MAX_TOKENS_PER_RESULT,
    DEFAULT_MAX_TOTAL_TOKENS,
)

_TRUNCATED = b"\n[truncated]\n"
_NON_TEXT_OMITTED = "[non-text tool content omitted]"


class ToolOutputMiddleware(AgentMiddleware):
    """以 UTF-8 字节长度作为保守的 Token 估算,限制工具结果负载的大小。"""

    def __init__(
        self,
        *,
        max_tokens_per_result: int = DEFAULT_MAX_TOKENS_PER_RESULT,
        max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    ) -> None:
        # 用 type() 严格判断类型:bool 是 int 的子类,必须一并拒绝。
        if type(max_tokens_per_result) is not int or max_tokens_per_result < 1:
            raise ValueError("max_tokens_per_result must be a positive integer")
        if type(max_total_tokens) is not int or max_total_tokens < 1:
            raise ValueError("max_total_tokens must be a positive integer")
        self.max_tokens_per_result = max_tokens_per_result
        self.max_total_tokens = max_total_tokens

    def before_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        remaining = self.max_total_tokens
        updates = []
        # 从最新的消息向前分配总预算;预算耗尽后,更旧的工具结果会被清空。
        for message in reversed(state["messages"]):
            if not isinstance(message, ToolMessage):
                continue
            limit = min(remaining, self.max_tokens_per_result)
            budgeted = _truncate(_text_content(message), limit) if limit else ""
            remaining -= len(budgeted.encode("utf-8"))
            if budgeted != message.content:
                updates.append(message.model_copy(update={"content": budgeted}))
        # messages reducer 会按消息 ID 原地替换对应的工具结果。
        return {"messages": updates} if updates else None

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        return self.before_model(state, runtime)


def _text_content(message: ToolMessage) -> str:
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


def _truncate(text: str, limit: int) -> str:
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
