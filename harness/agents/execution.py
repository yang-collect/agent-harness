"""为 LangGraph 的执行过程附加按次调用的预算控制与遥测。"""

from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, aclosing, closing, contextmanager
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import BaseCallbackManager
from langchain_core.runnables import RunnableConfig
from langgraph._internal._config import ensure_config
from langgraph._internal._constants import (
    CONFIG_KEY_CHECKPOINT_NS,
    CONFIG_KEY_TASK_ID,
    NS_SEP,
)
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
            modes = self._requested_modes(kwargs, config)
            if execution is None:
                yield from super().stream(
                    input, run_config, **{**kwargs, "stream_mode": modes}
                )
                return
            namespace = self._run_namespace(run_config)
            options = self._instrumented_options(kwargs, modes)
            with closing(super().stream(input, run_config, **options)) as stream:
                for chunk in stream:
                    yield from self._observe(execution, modes, kwargs, chunk, namespace)

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        with self._execution(input, config) as (run_config, execution):
            modes = self._requested_modes(kwargs, config)
            namespace = self._run_namespace(run_config)
            options = (
                self._instrumented_options(kwargs, modes)
                if execution is not None
                else {**kwargs, "stream_mode": modes}
            )
            async with aclosing(
                super().astream(input, run_config, **options)
            ) as stream:
                async for chunk in stream:
                    if execution is None:
                        yield chunk
                    else:
                        for public_chunk in self._observe(
                            execution, modes, kwargs, chunk, namespace
                        ):
                            yield public_chunk

    @contextmanager
    def _execution(
        self, inputs: Any, config: RunnableConfig | None
    ) -> Iterator[tuple[RunnableConfig, ExecutionTelemetry | None]]:
        """为本次调用装配回调(预算与遥测),并在结束时统一收尾。"""
        config = ensure_config(self.config, config)
        budget = CallBudget(self._call_limits) if self._call_limits else None
        handlers: list[BaseCallbackHandler] = [budget] if budget is not None else []
        execution = None
        if self._tracer is not None:
            execution = ExecutionTelemetry(
                self._tracer,
                self._logger,
                self.get_name(),
                inputs,
                config,
                budget=budget,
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

    def _requested_modes(self, options, config: RunnableConfig | None):
        """沿用 LangGraph 依据调用方配置选取的默认流模式。"""
        modes = options.get("stream_mode")
        if modes is None:
            modes = (
                "values"
                if CONFIG_KEY_TASK_ID in (config or {}).get("configurable", {})
                else self.stream_mode
            )
        return modes

    @staticmethod
    def _run_namespace(config: RunnableConfig) -> tuple[str, ...]:
        configurable = config.get("configurable", {})
        if CONFIG_KEY_TASK_ID not in configurable:
            return ()
        namespace = configurable.get(CONFIG_KEY_CHECKPOINT_NS)
        return tuple(namespace.split(NS_SEP)) if namespace else ()

    @staticmethod
    def _instrumented_options(options, modes):
        """追加 updates，供遥测观测中断与工具错误。"""
        requested = [modes] if isinstance(modes, str) else list(modes)
        return {
            **options,
            # 追加 updates 模式;去重防止用户已配置时重复请求。
            "stream_mode": list(dict.fromkeys([*requested, "updates"])),
        }

    @staticmethod
    def _observe(execution, modes, options, chunk, run_namespace):
        """处理单个流块:先让遥测观测 updates,再按原始请求格式透传。"""
        v2 = options.get("version") == "v2"
        subgraphs = options.get("subgraphs")
        if v2:
            namespace, mode, data = chunk["ns"], chunk["type"], chunk["data"]
        elif subgraphs:
            namespace, mode, data = chunk
        else:
            mode, data = chunk
            namespace = run_namespace
        # 同一节点多次调用子图时，LangGraph 在本层命名空间末尾追加纯数字计数。
        same_namespace = namespace == run_namespace or (
            bool(run_namespace)
            and namespace[:-1] == run_namespace
            and namespace[-1].isdecimal()
        )
        if mode == "updates" and same_namespace:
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
