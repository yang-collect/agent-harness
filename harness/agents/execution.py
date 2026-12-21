"""为 LangGraph 的执行过程附加按次调用的预算控制与遥测。"""

from collections.abc import AsyncIterator, Iterator
from contextlib import ExitStack, aclosing, closing, contextmanager
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.manager import BaseCallbackManager
from langchain_core.runnables import Runnable, RunnableConfig

# ---- langgraph 内部符号兼容垫片区 ----------------------------------------
# 以下为 langgraph 的私有符号(钉在 langgraph>=1.2.24):上游改名时 import 期
# 即失败,不会静默带病运行。astream_events 的实现额外假设 langchain-core 的
# Runnable._astream_events_v1_v2 只经 self.astream 消费事件——该假设由
# tests/test_call_limits.py 的预算拦截用例与本模块的根 Span 用例共同钉住,
# 上游改变事件消费路径时测试先失败,预算与遥测不会静默被绕过。
from langgraph._internal._config import ensure_config
from langgraph._internal._constants import (
    CONFIG_KEY_CHECKPOINT_NS,
    CONFIG_KEY_TASK_ID,
    NS_SEP,
)
from langgraph.constants import INTERRUPT
from langgraph.graph.state import CompiledStateGraph
from opentelemetry._logs import Logger
from opentelemetry.trace import Tracer

from harness.community.telemetry import ExecutionTelemetry
from harness.limits import CallBudget

# 装配层返回、会话层消费的图入口:原生编译图,或带预算与遥测的委托包装。
type AgentGraph = CompiledStateGraph | _AgentGraph


@contextmanager
def open_execution(
    agent: CompiledStateGraph,
    *,
    limits: dict[str, int],
    tracer: Tracer | None,
    logger: Logger | None,
) -> Iterator[AgentGraph]:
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
            _AgentGraph(agent, limits=limits, tracer=tracer, logger=logger)
            if limits or tracer is not None
            else agent
        )


class _AgentGraph:
    """把预算与遥测限定为一次调用,显式委托编译图的所有入口。

    刻意不继承 CompiledStateGraph、也不复制其内部状态:SDK 升级调整内部
    结构时,委托仍转发到真实对象,而不是带着过期的复制状态静默出错。
    """

    def __init__(
        self,
        compiled: CompiledStateGraph,
        *,
        limits: dict[str, int],
        tracer: Tracer | None,
        logger: Logger | None,
    ) -> None:
        """保存底层编译图与本次调用的预算、遥测配置。"""
        self._compiled = compiled
        self._call_limits = limits
        self._tracer = tracer
        self._logger = logger

    @property
    def config(self) -> RunnableConfig:
        """返回底层编译图的默认 RunnableConfig。"""
        return self._compiled.config

    @property
    def stream_mode(self) -> Any:
        """返回底层编译图的默认流模式。"""
        return self._compiled.stream_mode

    def get_name(self, *args: Any, **kwargs: Any) -> str:
        """转发 get_name，返回底层编译图的名字。"""
        return self._compiled.get_name(*args, **kwargs)

    def stream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        """经插桩的同步流式执行：预算与遥测随本次调用装配，逐块透传给调用方。

        未启用任何插桩时直接转发原生 stream；否则追加 updates 流模式，对每个
        流块先让遥测观测，再按调用方请求的模式与格式透传。
        """
        with self._execution(input, config) as (run_config, execution):
            modes = self._requested_modes(kwargs, config)
            if execution is None:
                yield from self._compiled.stream(
                    input, run_config, **{**kwargs, "stream_mode": modes}
                )
                return
            namespace = self._run_namespace(run_config)
            options = self._instrumented_options(kwargs, modes)
            with closing(
                self._compiled.stream(input, run_config, **options)
            ) as stream:
                for chunk in stream:
                    yield from self._observe(execution, modes, kwargs, chunk, namespace)

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """stream 的异步版本：装配插桩后逐块消费并透传异步流。

        未启用插桩时直接转发原生 astream；否则同样追加 updates 流模式并让
        遥测观测每个流块，再按调用方请求的模式与格式透传。
        """
        with self._execution(input, config) as (run_config, execution):
            modes = self._requested_modes(kwargs, config)
            namespace = self._run_namespace(run_config)
            options = (
                self._instrumented_options(kwargs, modes)
                if execution is not None
                else {**kwargs, "stream_mode": modes}
            )
            async with aclosing(
                self._compiled.astream(input, run_config, **options)
            ) as stream:
                async for chunk in stream:
                    if execution is None:
                        yield chunk
                    else:
                        for public_chunk in self._observe(
                            execution, modes, kwargs, chunk, namespace
                        ):
                            yield public_chunk

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> Any:
        """镜像 Pregel.invoke 的默认 values 收集路径,但经插桩 stream 转发。

        预算与遥测依赖被重写的 stream/astream;包装后若直接转发原生 invoke,
        其内部的 self.stream 不会经过插桩,预算拦截与遥测观察会被整体绕过。
        显式 None 视同缺省仍走插桩;非默认流模式或 v2 格式退回原生实现(不经插桩)。
        """
        stream_mode = kwargs.pop("stream_mode", None)
        version = kwargs.pop("version", None)
        if (stream_mode or "values") != "values" or (version or "v1") != "v1":
            # 原生实现接收调用方显式给出的原始值;仅还原非 None 项。
            if stream_mode is not None:
                kwargs["stream_mode"] = stream_mode
            if version is not None:
                kwargs["version"] = version
            return self._compiled.invoke(input, config, **kwargs)
        latest: Any = None
        interrupts: list[Any] = []
        for chunk in self.stream(input, config, stream_mode=["updates", "values"], **kwargs):
            if len(chunk) == 2:
                mode, payload = chunk
            else:
                # 调用方传 subgraphs=True 时块为 (ns, mode, payload) 三元组;
                # 本层只需 mode 与 payload,命名空间在此丢弃。
                _, mode, payload = chunk
            if (
                mode == "updates"
                and isinstance(payload, dict)
                and (ints := payload.get(INTERRUPT)) is not None
            ):
                interrupts.extend(ints)
            elif mode == "values":
                latest = payload
        if interrupts:
            return (
                {**latest, INTERRUPT: interrupts}
                if isinstance(latest, dict)
                else {INTERRUPT: interrupts}
            )
        return latest

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        """ainvoke 的镜像版本,语义与 invoke 相同。"""
        stream_mode = kwargs.pop("stream_mode", None)
        version = kwargs.pop("version", None)
        if (stream_mode or "values") != "values" or (version or "v1") != "v1":
            if stream_mode is not None:
                kwargs["stream_mode"] = stream_mode
            if version is not None:
                kwargs["version"] = version
            return await self._compiled.ainvoke(input, config, **kwargs)
        latest: Any = None
        interrupts: list[Any] = []
        async for chunk in self.astream(
            input, config, stream_mode=["updates", "values"], **kwargs
        ):
            if len(chunk) == 2:
                mode, payload = chunk
            else:
                # 调用方传 subgraphs=True 时块为 (ns, mode, payload) 三元组;
                # 本层只需 mode 与 payload,命名空间在此丢弃。
                _, mode, payload = chunk
            if (
                mode == "updates"
                and isinstance(payload, dict)
                and (ints := payload.get(INTERRUPT)) is not None
            ):
                interrupts.extend(ints)
            elif mode == "values":
                latest = payload
        if interrupts:
            return (
                {**latest, INTERRUPT: interrupts}
                if isinstance(latest, dict)
                else {INTERRUPT: interrupts}
            )
        return latest

    def astream_events(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        version: str = "v2",
        **kwargs: Any,
    ) -> Any:
        """经插桩 astream 消费事件流;Pregel 原生实现会绕过预算与遥测。"""
        if version != "v2":
            # v1 已废弃、v3 实验性:非默认版本退回原生实现。
            return self._compiled.astream_events(input, config, version=version, **kwargs)
        # 该实现仅通过 self.astream 消费事件,以未绑定方式复用公共逻辑。
        return Runnable._astream_events_v1_v2(
            self, input, config, version="v2", **kwargs
        )

    def __getattr__(self, name: str) -> Any:
        """把其余入口统一转发到编译图；下划线开头的属性按缺失处理。"""
        # 其余入口(aget_state、aupdate_state 等)统一转发;
        # 以下划线开头的未定义属性按缺失处理,避免内部查找走委托。
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._compiled, name)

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
        """解析本次执行所在的命名空间；非嵌套任务返回空元组。"""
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
        """处理单个流块:先让遥测观测 updates,再按原始请求格式透传。

        v2 字典块并非死分支:调用方可对 astream 显式传 version="v2"
        (test_nested_stream_observes_its_own_namespace 钉住该形态),
        astream_events 的具名参数路径则不会把 version 带进流选项。
        """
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
