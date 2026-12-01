"""Limit the tool result content sent to an Agent's models."""

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.messages import ToolMessage
from langgraph.runtime import Runtime

DEFAULT_MAX_TOKENS_PER_RESULT = 2_000
DEFAULT_MAX_TOTAL_TOKENS = 8_000
_TRUNCATED = b"\n[truncated]\n"
_NON_TEXT_OMITTED = "[non-text tool content omitted]"


class ToolOutputMiddleware(AgentMiddleware):
    """Cap result payloads using UTF-8 byte length as a conservative token estimate."""

    def __init__(
        self,
        *,
        max_tokens_per_result: int = DEFAULT_MAX_TOKENS_PER_RESULT,
        max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    ) -> None:
        if type(max_tokens_per_result) is not int or max_tokens_per_result < 1:
            raise ValueError("max_tokens_per_result must be a positive integer")
        if type(max_total_tokens) is not int or max_total_tokens < 1:
            raise ValueError("max_total_tokens must be a positive integer")
        self.max_tokens_per_result = max_tokens_per_result
        self.max_total_tokens = max_total_tokens

    def before_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        remaining = self.max_total_tokens
        updates = []
        for message in reversed(state["messages"]):
            if not isinstance(message, ToolMessage):
                continue
            limit = min(remaining, self.max_tokens_per_result)
            budgeted = _truncate(_text_content(message), limit) if limit else ""
            remaining -= len(budgeted.encode("utf-8"))
            if budgeted != message.content:
                updates.append(message.model_copy(update={"content": budgeted}))
        # The message reducer replaces each tool result in place by message ID.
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
            omitted = True
    if omitted:
        sections.append(_NON_TEXT_OMITTED)
    return "\n".join(sections)


def _truncate(text: str, limit: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return encoded.decode("utf-8")
    if limit <= len(_TRUNCATED):
        return encoded[:limit].decode("utf-8", errors="ignore")

    available = limit - len(_TRUNCATED)
    tail_size = available // 4
    head = encoded[: available - tail_size].decode("utf-8", errors="ignore")
    tail = encoded[-tail_size:].decode("utf-8", errors="ignore") if tail_size else ""
    return head + _TRUNCATED.decode("ascii") + tail
