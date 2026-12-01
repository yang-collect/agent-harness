"""Enforce per-invocation call limits across a configured Agent's run tree."""

from collections.abc import Awaitable, Callable, Iterable
from threading import Lock
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import BaseCallbackManager
from langchain_core.exceptions import ModelError
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

if TYPE_CHECKING:
    from harness.middleware.tool_errors import ToolResult

__all__ = ["CallLimitExceededError"]


class CallLimitExceededError(ModelError):
    """A model call was blocked by the Agent's call budget."""

    def __init__(self, dimension: str, limit: int) -> None:
        self.dimension = dimension
        self.limit = limit
        super().__init__(f"Call limit reached: {dimension} ({limit}).")


class CallBudget(BaseCallbackHandler):
    """One invocation's budget, inherited by its LangChain callbacks."""

    # Let the async manager await all model-start handlers as a group when
    # a limit rejection raises. An inline failure skips later coroutines.
    run_inline = False
    raise_error = True
    ignore_chain = True
    ignore_agent = True
    ignore_retriever = True

    def __init__(self, limits: dict[str, int]) -> None:
        self._limits = limits
        self._remaining = limits.copy()
        self._lock = Lock()

    def _start_model(self, *args: Any, **kwargs: Any) -> None:
        self._spend(("total_calls", "llm_calls"))

    on_chat_model_start = on_llm_start = _start_model

    def spend_tool(self, *, mcp: bool) -> None:
        dimensions = ("total_calls", "tool_calls")
        if mcp:
            dimensions += ("mcp_calls",)
        self._spend(dimensions)

    def _spend(self, dimensions: tuple[str, ...]) -> None:
        with self._lock:
            for dimension in dimensions:
                if self._remaining.get(dimension) == 0:
                    raise CallLimitExceededError(dimension, self._limits[dimension])
            for dimension in dimensions:
                if dimension in self._remaining:
                    self._remaining[dimension] -= 1


class ToolCallBudgetMiddleware(AgentMiddleware):
    """Check the shared budget before invoking a registered tool."""

    def __init__(self, *, mcp_tools: Iterable[str]) -> None:
        self._mcp_tools = frozenset(mcp_tools)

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
        callbacks = request.runtime.config.get("callbacks")
        handlers = (
            callbacks.handlers
            if isinstance(callbacks, BaseCallbackManager)
            else callbacks
        )
        try:
            for handler in handlers or ():
                if isinstance(handler, CallBudget):
                    handler.spend_tool(mcp=name in self._mcp_tools)
        except CallLimitExceededError as error:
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
