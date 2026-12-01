"""Adapt LangGraph execution to per-run budgets and telemetry."""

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
    """Apply execution options and own the tracer used for log-only setups."""
    with ExitStack() as resources:
        if tracer is None and logger is not None:
            from opentelemetry.sdk.trace import TracerProvider

            provider = TracerProvider(shutdown_on_exit=False)
            resources.callback(provider.shutdown)
            tracer = provider.get_tracer("agent-harness")
        yield (
            _AgentGraph.from_agent(agent, limits, tracer, logger)
            if limits or tracer is not None
            else agent
        )


class _AgentGraph(CompiledStateGraph):
    """Scope budgets and telemetry to the invocation shared by all graph entry points."""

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
        # Preserve mappers and serialization settings installed after compilation.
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
        config = ensure_config(self.config, config)
        handlers: list[BaseCallbackHandler] = (
            [CallBudget(self._call_limits)] if self._call_limits else []
        )
        execution = None
        if self._tracer is not None:
            execution = ExecutionTelemetry(
                self._tracer, self._logger, self.get_name(), inputs, config
            )
            config["run_id"] = execution.callback_id
            handlers.insert(0, execution)
        callbacks = config.get("callbacks")
        if isinstance(callbacks, BaseCallbackManager):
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
            error = caught
            raise
        finally:
            if execution is not None:
                execution.finish(error)

    def _instrumented_modes(self, options, config: RunnableConfig):
        modes = options.get("stream_mode")
        if modes is None:
            # LangGraph defaults to full state when called from another graph node.
            modes = (
                "values"
                if CONFIG_KEY_TASK_ID in config.get("configurable", {})
                else self.stream_mode
            )
        requested = [modes] if isinstance(modes, str) else list(modes)
        return modes, {
            **options,
            "stream_mode": list(dict.fromkeys([*requested, "updates"])),
        }

    @staticmethod
    def _observe(execution, modes, options, chunk):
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
            execution.observe_update(data)
        requested = mode == modes if isinstance(modes, str) else mode in modes
        if not requested:
            return
        if v2 or isinstance(modes, list):
            yield chunk
        elif subgraphs:
            yield namespace, data
        else:
            yield data
