"""Require a human decision before selected Agent tools run."""

from collections.abc import Iterable

from langchain.agents.middleware import HumanInTheLoopMiddleware


class ToolApprovalMiddleware(HumanInTheLoopMiddleware):
    """Pause per tool call and accept only approve or reject decisions."""

    def __init__(self, tool_names: Iterable[str]) -> None:
        super().__init__(
            interrupt_on={
                name: {"allowed_decisions": ["approve", "reject"]}
                for name in tool_names
            },
            interrupt_mode="per_call",
        )
