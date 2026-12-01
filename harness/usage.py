"""Record reported token usage for a LangChain Agent invocation."""

from asyncio import CancelledError
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from types import TracebackType
from typing import Any, Literal, Self, cast
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    GenerationChunk,
    LLMResult,
)
from langchain_core.utils.utils import LC_ID_PREFIX

from ._internal import SUBAGENT_RUN_METADATA_KEY

__all__ = ["ModelTokenUsage", "TokenUsageCallbackHandler", "TokenUsageReport"]

_Outcome = Literal["ok", "error", "cancelled", "incomplete"]


@dataclass(frozen=True, slots=True)
class _ModelCall:
    run_id: UUID
    parent_run_id: UUID | None
    agent_name: str | None
    caller: Literal["agent", "tool"]
    purpose: Literal["chat", "summarization"]
    provider: str | None
    request_model: str | None


@dataclass(frozen=True, slots=True)
class ModelTokenUsage(_ModelCall):
    """Token usage and attribution for one observed model run."""

    response_model: str | None
    outcome: _Outcome
    usage: UsageMetadata | None
    cache_hit: bool


@dataclass(frozen=True, slots=True)
class TokenUsageReport:
    """A snapshot of finalized model calls and their reported token totals."""

    calls: tuple[ModelTokenUsage, ...]

    @property
    def total(self) -> UsageMetadata:
        total = UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)
        for call in self.calls:
            total = add_usage(total, call.usage)
        return total

    @property
    def reported_calls(self) -> int:
        return sum(call.usage is not None for call in self.calls)

    @property
    def missing_usage_calls(self) -> int:
        return sum(call.usage is None and not call.cache_hit for call in self.calls)


class TokenUsageCallbackHandler(BaseCallbackHandler):
    """Pass a fresh instance as a callback and use it to scope an invocation."""

    # These handlers only manipulate local counters. Run inline in both sync
    # and async callback managers so a completed call is recorded before return.
    run_inline = True

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[UUID, _ModelCall] = {}
        self._stream_usage: dict[UUID, UsageMetadata] = {}
        self._tool_scopes: dict[UUID, str | None] = {}
        self._calls: dict[UUID, ModelTokenUsage] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Some cancellation paths omit a terminal LangChain model callback.
        outcome = (
            "cancelled"
            if isinstance(error, (CancelledError, GeneratorExit))
            else "incomplete"
        )
        with self._lock:
            pending = tuple(self._pending)
            self._tool_scopes.clear()
        for run_id in pending:
            self._finish(run_id, outcome, None)

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._tool_scopes[run_id] = _name(
                (metadata or {}).get(SUBAGENT_RUN_METADATA_KEY)
            )

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        scope = _name((metadata or {}).get(SUBAGENT_RUN_METADATA_KEY))
        with self._lock:
            # A delegated Agent starts its own scope under the delegate tool.
            if (
                parent_run_id in self._tool_scopes
                and self._tool_scopes[parent_run_id] == scope
            ):
                self._tool_scopes[run_id] = scope

    def _end_tool_scope(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            self._tool_scopes.pop(run_id, None)

    on_chain_end = on_chain_error = on_tool_end = on_tool_error = _end_tool_scope

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        metadata = metadata or {}
        with self._lock:
            if run_id not in self._calls:
                self._pending[run_id] = _ModelCall(
                    run_id=run_id,
                    parent_run_id=parent_run_id,
                    agent_name=_name(metadata.get("lc_agent_name")),
                    caller="tool" if parent_run_id in self._tool_scopes else "agent",
                    purpose=(
                        "summarization"
                        if metadata.get("lc_source") == "summarization"
                        else "chat"
                    ),
                    provider=_name(metadata.get("ls_provider")),
                    request_model=_name(metadata.get("ls_model_name")),
                )

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if not isinstance(chunk, ChatGenerationChunk) or not isinstance(
            chunk.message, AIMessage
        ):
            return
        usage = chunk.message.usage_metadata
        if usage:
            with self._lock:
                if run_id in self._pending:
                    self._stream_usage[run_id] = add_usage(
                        self._stream_usage.get(run_id), deepcopy(usage)
                    )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        self._finish(run_id, "ok", response)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        response: LLMResult | None = None,
        **kwargs: Any,
    ) -> None:
        outcome = (
            "cancelled"
            if isinstance(error, (CancelledError, GeneratorExit))
            else "error"
        )
        self._finish(run_id, outcome, response)

    def report(self) -> TokenUsageReport:
        """Return the usage observed so far, including after an invocation fails."""
        with self._lock:
            return TokenUsageReport(deepcopy(tuple(self._calls.values())))

    def get_call(self, run_id: UUID) -> ModelTokenUsage | None:
        """Return a finalized call by its LangChain callback ID."""
        with self._lock:
            return deepcopy(self._calls.get(run_id))

    def _finish(
        self,
        run_id: UUID,
        outcome: _Outcome,
        response: LLMResult | None,
    ) -> None:
        with self._lock:
            call = self._pending.pop(run_id, None)
            if call is None:
                return
            usage, response_model, cache_hit = _response_usage(response, run_id)
            stream_usage = self._stream_usage.pop(run_id, None)
            if usage is None and not cache_hit:
                usage = stream_usage
            self._calls[run_id] = ModelTokenUsage(
                run_id=call.run_id,
                parent_run_id=call.parent_run_id,
                agent_name=call.agent_name,
                caller=call.caller,
                purpose=call.purpose,
                provider=call.provider,
                request_model=call.request_model,
                response_model=response_model,
                outcome=outcome,
                usage=usage,
                cache_hit=cache_hit,
            )


def _name(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _response_usage(
    response: LLMResult | None,
    run_id: UUID,
) -> tuple[UsageMetadata | None, str | None, bool]:
    if response is None:
        return None, None, False

    response_model = None
    for generations in response.generations:
        for generation in generations:
            if not isinstance(generation, ChatGeneration) or not isinstance(
                generation.message, AIMessage
            ):
                continue
            message = generation.message
            metadata = message.response_metadata
            response_model = (
                response_model
                or _name(metadata.get("model_name"))
                or _name(metadata.get("model"))
                or _name(metadata.get("model_id"))
            )
            usage = message.usage_metadata
            if usage:
                tokens = dict(usage)
                # LangChain tags replayed messages with total_cost=0 and drops
                # llm_output. An in-memory replay can tag the original object
                # before its callback, so check the ID assigned to the cold run.
                cache_marker = tokens.pop("total_cost", None) == 0
                is_current_message = (message.id or "").startswith(
                    f"{LC_ID_PREFIX}-{run_id}"
                )
                if (
                    cache_marker
                    and response.llm_output is None
                    and not is_current_message
                ):
                    return None, response_model, True
                # Provider totals may appear on more than one candidate.
                if {"input_tokens", "output_tokens", "total_tokens"} <= tokens.keys():
                    return (
                        cast("UsageMetadata", deepcopy(tokens)),
                        response_model,
                        False,
                    )

    return None, response_model, False
