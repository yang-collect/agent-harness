"""在指定的 Agent 工具执行之前,要求人工做出决策。"""

from collections.abc import Iterable

from langchain.agents.middleware import HumanInTheLoopMiddleware


class ToolApprovalMiddleware(HumanInTheLoopMiddleware):
    """对每次工具调用单独暂停,只接受 approve 或 reject 两种决定。"""

    def __init__(self, tool_names: Iterable[str]) -> None:
        """为指定工具逐一配置人工确认，仅允许 approve 或 reject 两种决定。"""
        super().__init__(
            interrupt_on={
                name: {"allowed_decisions": ["approve", "reject"]}
                for name in tool_names
            },
            # per_call:每个工具调用单独触发一次人工确认,而不是整批一起确认。
            interrupt_mode="per_call",
        )
