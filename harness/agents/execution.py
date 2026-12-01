"""为 LangGraph 的执行过程附加按次调用的预算控制与遥测。"""

from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, aclosing, closing, contextmanager
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import BaseCallbackManager
from langchain_core.runnables import RunnableConfig
from langgraph._internal._config import ensure_config
from langgraph._internal._constants import CONFIG_KEY_TASK_ID
from langgraph.graph.state import CompiledStateGraph
from opentelemetry._logs import Logger
from opentelemetry.trace import Tracer

from harness.community.telemetry import ExecutionTelemetry
from harness.limits import CallBudget


@contextmanager
def open_execution(
    agent: CompiledStateGraph,
    *,
    limits: dict[str, int],
    tracer: Tracer | None,
    logger: Logger | None,
) -> Iterator[CompiledStateGraph]:
    """应用执行期选项;仅在日志上报场景下负责创建并持有 Tracer。"""
    with ExitStack() as resources:
        if tracer is None and logger is not None:
            # 只上报日志时,日志记录仍需挂在 Span 上,因此延迟导入 SDK 并临时创建 Tracer。
            from opentelemetry.sdk.trace import TracerProvider

            provider = TracerProvider(shutdown_on_exit=False)
            resources.callback(provider.shutdown)
            tracer = provider.get_tracer("agent-harness")
        # 既无预算也无遥测时直接返回原对象,避免无谓的包装。
        yield (
            _AgentGraph.from_agent(agent, limits, tracer, logger)
            if limits or tracer is not None
            else agent
        )


class _AgentGraph(CompiledStateGraph):
    """把预算与遥测限定为一次调用,供所有图入口共享。"""

    def __init__(
        self,
        *,
        _call_limits: dict[str, int],
        _tracer: Tracer | None,
        _logger: Logger | None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._call_limits = _call_limits
        self._tracer = _tracer
        self._logger = _logger

    @classmethod
    def from_agent(
        cls,
        agent: CompiledStateGraph,
        limits: dict[str, int],
        tracer: Tracer | None,
        logger: Logger | None,
    ) -> CompiledStateGraph:
        # 保留编译之后才安装的映射器与序列化设置。
        # 绕过 __init__,直接复制原编译图的内部状态,避免重复编译。
        configured = cls.__new__(cls)
        vars(configured).update(vars(agent))
        configured._call_limits = limits
        configured._tracer = tracer
        configured._logger = logger
        return configured

    def stream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        with self._execution(input, config) as (run_config, execution):
            if execution is None:
                yield from super().stream(input, run_config, **kwargs)
                return
            modes, options = self._instrumented_modes(kwargs, run_config)
            with closing(super().stream(input, run_config, **options)) as stream:
                for chunk in stream:
                    yield from self._observe(execution, modes, kwargs, chunk)

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        with self._execution(input, config) as (run_config, execution):
            modes, options = (
                self._instrumented_modes(kwargs, run_config)
                if execution
                else (None, kwargs)
            )
            async with aclosing(
                super().astream(input, run_config, **options)
            ) as stream:
                async for chunk in stream:
                    if execution is None:
                        yield chunk
                    else:
                        for public_chunk in self._observe(
                            execution, modes, kwargs, chunk
                        ):
                            yield public_chunk

    @contextmanager
    def _execution(
        self, inputs: Any, config: RunnableConfig | None
    ) -> Iterator[tuple[RunnableConfig, ExecutionTelemetry | None]]:
        """为本次调用装配回调(预算与遥测),并在结束时统一收尾。"""
        config = ensure_config(self.config, config)
        handlers: list[BaseCallbackHandler] = (
            [CallBudget(self._call_limits)] if self._call_limits else []
        )
        execution = None
        if self._tracer is not None:
            execution = ExecutionTelemetry(
                self._tracer, self._logger, self.get_name(), inputs, config
            )
            # 固定本次运行的 run_id,让回调层能把它识别为根节点。
            config["run_id"] = execution.callback_id
            handlers.insert(0, execution)
        callbacks = config.get("callbacks")
        if isinstance(callbacks, BaseCallbackManager):
            # 复制一份再追加,避免污染调用方传入的回调管理器。
            manager = callbacks.copy()
            for handler in handlers:
                manager.add_handler(handler, inherit=True)
            config["callbacks"] = manager
        else:
            config["callbacks"] = [*(callbacks or []), *handlers]
        error = None
        try:
            yield config, execution
        except BaseException as caught:
            # 捕获异常仅供收尾时标记结果,仍原样上抛。
            error = caught
            raise
        finally:
            if execution is not None:
                execution.finish(error)

    def _instrumented_modes(self, options, config: RunnableConfig):
        """在用户请求的流模式上追加 updates,供遥测观测中断与工具错误结果。"""
        modes = options.get("stream_mode")
        if modes is None:
            # 从其他图的节点内部调用时,LangGraph 默认输出完整状态。
            modes = (
                "values"
                if CONFIG_KEY_TASK_ID in config.get("configurable", {})
                else self.stream_mode
            )
        requested = [modes] if isinstance(modes, str) else list(modes)
        return modes, {
            **options,
            # 追加 updates 模式;去重防止用户已配置时重复请求。
            "stream_mode": list(dict.fromkeys([*requested, "updates"])),
        }

    @staticmethod
    def _observe(execution, modes, options, chunk):
        """处理单个流块:先让遥测观测 updates,再按原始请求格式透传。"""
        v2 = options.get("version") == "v2"
        subgraphs = options.get("subgraphs")
        if v2:
            namespace, mode, data = chunk["ns"], chunk["type"], chunk["data"]
        elif subgraphs:
            namespace, mode, data = chunk
        else:
            mode, data = chunk
            namespace = ()
        if mode == "updates" and not namespace:
            # 只观测根图层的 updates,Subgraph 内部的更新不在此处理。
            execution.observe_update(data)
        requested = mode == modes if isinstance(modes, str) else mode in modes
        if not requested:
            # 该模式是本次为遥测额外追加的,不对调用方可见。
            return
        if v2 or isinstance(modes, list):
            yield chunk
        elif subgraphs:
            yield namespace, data
        else:
            yield data
