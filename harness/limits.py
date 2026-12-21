"""对已配置 Agent 的整个运行树强制执行单次调用的次数上限。"""

from collections.abc import Awaitable, Callable
from threading import Lock
from typing import TYPE_CHECKING, Any
from uuid import UUID

from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import BaseCallbackManager
from langchain_core.exceptions import ModelError
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from harness._internal import TOOL_SOURCE_MCP, TOOL_SOURCE_METADATA_KEY, TOOL_SOURCE_TOOL

if TYPE_CHECKING:
    from harness.middleware.tool_errors import ToolResult

__all__ = ["CallLimitExceededError"]


class CallLimitExceededError(ModelError):
    """模型调用被 Agent 的调用预算拦截时抛出。"""

    def __init__(self, dimension: str, limit: int) -> None:
        self.dimension = dimension
        self.limit = limit
        super().__init__(f"Call limit reached: {dimension} ({limit}).")


class CallBudget(BaseCallbackHandler):
    """单次调用的预算,由该调用的 LangChain 回调共享。"""

    # 让异步回调管理器在限额拒绝抛出时整体 await 所有模型启动处理器;
    # 若内联执行,某个协程失败会导致后续协程被跳过。
    run_inline = False
    raise_error = True
    ignore_chain = True
    ignore_agent = True
    ignore_retriever = True

    def __init__(self, limits: dict[str, int]) -> None:
        self._limits = limits
        self._remaining = limits.copy()
        self._blocked_models: dict[UUID, CallLimitExceededError] = {}
        self._admitted_models: set[UUID] = set()
        self._lock = Lock()

    def _start_model(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        self._spend(("total_calls", "llm_calls"), model_run_id=run_id)

    on_chat_model_start = on_llm_start = _start_model

    def blocked_model_calls(self) -> dict[UUID, CallLimitExceededError]:
        with self._lock:
            return self._blocked_models.copy()

    def admitted_model_calls(self) -> set[UUID]:
        with self._lock:
            return self._admitted_models.copy()

    def spend_tool(self, *, mcp: bool) -> None:
        dimensions = ("total_calls", "tool_calls")
        if mcp:
            dimensions += ("mcp_calls",)
        self._spend(dimensions)

    def _spend(
        self, dimensions: tuple[str, ...], *, model_run_id: UUID | None = None
    ) -> None:
        with self._lock:
            # 先整体检查再统一扣减:若边扣减边检查,前一个维度已扣减而
            # 后一个维度超限时,会留下部分扣减的不一致状态。
            for dimension in dimensions:
                if self._remaining.get(dimension) == 0:
                    error = CallLimitExceededError(dimension, self._limits[dimension])
                    if model_run_id is not None:
                        self._blocked_models[model_run_id] = error
                    raise error
            for dimension in dimensions:
                if dimension in self._remaining:
                    self._remaining[dimension] -= 1
            if model_run_id is not None:
                self._admitted_models.add(model_run_id)


class ToolCallBudgetMiddleware(AgentMiddleware):
    """在调用已注册的 Tool 之前检查共享预算。"""

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], "ToolResult"],
    ) -> "ToolResult":
        blocked = self._check(request)
        return handler(request) if blocked is None else blocked

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable["ToolResult"]],
    ) -> "ToolResult":
        blocked = self._check(request)
        return await handler(request) if blocked is None else blocked

    def _check(self, request: ToolCallRequest) -> ToolMessage | None:
        if request.tool is None:
            return None
        name = request.tool_call["name"]
        # 工具来源一律读取装配期写入的 metadata,与 tool_errors/telemetry 同一事实来源。
        is_mcp = (request.tool.metadata or {}).get(
            TOOL_SOURCE_METADATA_KEY, TOOL_SOURCE_TOOL
        ) == TOOL_SOURCE_MCP
        callbacks = request.runtime.config.get("callbacks")
        # callbacks 可能是回调管理器,也可能是处理器列表,两种形态都要兼容。
        handlers = (
            callbacks.handlers
            if isinstance(callbacks, BaseCallbackManager)
            else callbacks
        )
        try:
            for handler in handlers or ():
                if isinstance(handler, CallBudget):
                    handler.spend_tool(mcp=is_mcp)
        except CallLimitExceededError as error:
            # 超限时不抛异常,而是返回 error ToolMessage,让模型看到原因,
            # 改用现有结果或剩余预算内的其他工具继续执行。
            return ToolMessage(
                f"{error} Use available results or a tool with remaining budget.",
                name=name,
                tool_call_id=request.tool_call["id"],
                status="error",
                response_metadata={
                    "call_limit": {"dimension": error.dimension, "limit": error.limit}
                },
            )
        return None
