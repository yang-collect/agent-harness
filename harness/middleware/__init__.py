"""面向对话与执行的 Agent 中间件集合。

布局约定:与某个配置域强绑定且需要独立状态(如调用预算的 ``CallBudget``
回调与 ``ToolCallBudgetMiddleware``)留在 ``harness/limits.py`` 等所属域模块
内;通用对话/工具链中间件集中在本包。新增中间件先判断是否属于某个配置域。
"""

from langchain.agents.middleware import SummarizationMiddleware, TodoListMiddleware

from .clarification import ClarificationMiddleware
from .memory import MemoryContext, MemoryMiddleware
from .task_notes import TaskNotesMiddleware
from .token_estimation import TokenEstimationMiddleware
from .tool_approval import ToolApprovalMiddleware
from .tool_errors import ToolErrorMiddleware
from .tool_history import ToolHistoryMiddleware, ToolHistoryPolicy
from .tool_output import ToolOutputMiddleware

__all__ = [
    "ClarificationMiddleware",
    "MemoryContext",
    "MemoryMiddleware",
    "SummarizationMiddleware",
    "TaskNotesMiddleware",
    "TodoListMiddleware",
    "TokenEstimationMiddleware",
    "ToolApprovalMiddleware",
    "ToolErrorMiddleware",
    "ToolHistoryMiddleware",
    "ToolHistoryPolicy",
    "ToolOutputMiddleware",
]
