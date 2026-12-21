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

from harness._internal import (
    TOOL_SOURCE_MCP,
    TOOL_SOURCE_METADATA_KEY,
    TOOL_SOURCE_TOOL,
)

if TYPE_CHECKING:
    from harness.middleware.tool_errors import ToolResult

__all__ = ["CallLimitExceededError"]


class CallLimitExceededError(ModelError):
    """模型调用被 Agent 的调用预算拦截时抛出。"""

    def __init__(self, dimension: str, limit: int) -> None:
        """记录被拦截的预算维度与上限值，并生成对应错误消息。"""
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
        """按配置初始化剩余额度，并建立拦截与准入的记录容器。"""
        self._limits = limits
        self._remaining = limits.copy()
        self._blocked_models: dict[UUID, CallLimitExceededError] = {}
        self._admitted_models: set[UUID] = set()
        self._lock = Lock()

    def _start_model(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        """模型调用启动时扣减 total_calls 与 llm_calls 两个维度的预算。"""
        self._spend(("total_calls", "llm_calls"), model_run_id=run_id)

    on_chat_model_start = on_llm_start = _start_model

    def blocked_model_calls(self) -> dict[UUID, CallLimitExceededError]:
        """返回被拦截模型 run 的快照：run_id 到拒绝原因的映射。"""
        with self._lock:
            return self._blocked_models.copy()

    def admitted_model_calls(self) -> set[UUID]:
        """返回已获准入的模型 run_id 集合快照。"""
        with self._lock:
            return self._admitted_models.copy()

    def spend_tool(self, *, mcp: bool) -> None:
        """工具调用时扣减 total_calls 与 tool_calls；MCP 工具另扣 mcp_calls。"""
        dimensions = ("total_calls", "tool_calls")
        if mcp:
            dimensions += ("mcp_calls",)
        self._spend(dimensions)

    def _spend(
        self, dimensions: tuple[str, ...], *, model_run_id: UUID | None = None
    ) -> None:
        """按给定维度统一扣减预算，任一维度超限抛出 CallLimitExceededError。

        先整体检查再统一扣减，避免留下部分扣减的不一致状态；model_run_id
        非空时把该模型 run 记入准入集合，被拦截时则记入拦截映射。
        """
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
        """工具执行前检查预算：超限返回 error ToolMessage，否则放行。"""
        blocked = self._check(request)
        return handler(request) if blocked is None else blocked

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable["ToolResult"]],
    ) -> "ToolResult":
        """wrap_tool_call 的异步版本，语义与同步版一致。"""
        blocked = self._check(request)
        return await handler(request) if blocked is None else blocked

    def _check(self, request: ToolCallRequest) -> ToolMessage | None:
        """从请求中找出共享的 CallBudget 并扣减本次工具调用预算。

        工具来源读装配期 metadata 判定是否 MCP；callbacks 兼容回调管理器与
        处理器列表两种形态。超限时不抛异常，而是返回带 call_limit 元数据的
        error ToolMessage，让模型看到原因后继续执行；无预算或未超限时返回
        None。
        """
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
