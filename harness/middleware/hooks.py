"""Agent 中间件模型调用 hook 的统一委托样板。"""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import ModelRequest, ModelResponse

__all__ = ["ModelCallHooksMixin"]


class ModelCallHooksMixin:
    """把 wrap_model_call/awrap_model_call 的双份样板收口到少数变换点。

    必须放在 ``AgentMiddleware`` 之前继承,以覆盖基类的默认 hook。子类按需
    覆盖(均可用同步实现,异步 hook 自动委托):
    - ``_observe(request)``:模型调用前做只读观察(如上报估算);
    - ``_transform(request)``:返回变换后的 ModelRequest(默认原样);
    - ``_atransform(request)``:异步专属变换,默认复用 ``_transform``;
      需要把阻塞操作移出事件循环的中间件覆盖它。
    """

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """同步模型调用的 hook：先做只读观察，再把变换后的请求交给 handler。"""
        self._observe(request)
        return handler(self._transform(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """异步模型调用的 hook：先做只读观察，再把异步变换后的请求交给 handler。"""
        self._observe(request)
        return await handler(await self._atransform(request))

    def _observe(self, request: ModelRequest[Any]) -> None:
        """模型调用前的只读观察;默认无操作。"""

    def _transform(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """变换进入模型调用的请求;默认原样返回。"""
        return request

    async def _atransform(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """异步变换请求，默认复用同步实现 _transform。"""
        return self._transform(request)
