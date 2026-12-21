"""记录一次 LangChain Agent 调用上报的 token 用量。"""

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

# langchain_core 的实现细节路径:缓存命中判定依赖其消息 ID 前缀约定,
# 升级 langchain 时需确认该符号仍在此位置。
from langchain_core.utils.utils import LC_ID_PREFIX

from ._internal import (
    LC_AGENT_NAME_METADATA_KEY,
    LC_SOURCE_METADATA_KEY,
    LC_SOURCE_SUMMARIZATION,
    MODEL_NAME_METADATA_KEY,
    MODEL_PROVIDER_METADATA_KEY,
)
from ._internal.lineage import DelegationLineage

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
    """单次模型运行的 token 用量及其归属信息。"""

    response_model: str | None
    outcome: _Outcome
    usage: UsageMetadata | None
    cache_hit: bool


@dataclass(frozen=True, slots=True)
class TokenUsageReport:
    """已完结模型调用及其上报 token 总量的快照。"""

    calls: tuple[ModelTokenUsage, ...]

    @property
    def total(self) -> UsageMetadata:
        """累加各次调用的用量，返回本次上报的 token 总量。"""
        total = UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)
        for call in self.calls:
            total = add_usage(total, call.usage)
        return total

    @property
    def reported_calls(self) -> int:
        """返回成功上报用量元数据的调用次数。"""
        return sum(call.usage is not None for call in self.calls)

    @property
    def missing_usage_calls(self) -> int:
        """返回缺失用量元数据的调用次数；缓存命中的重放不计入。"""
        # 缓存命中的重放调用本就不上报用量,不计入缺失。
        return sum(call.usage is None and not call.cache_hit for call in self.calls)


class TokenUsageCallbackHandler(BaseCallbackHandler):
    """把新实例作为回调传入,并用它界定一次调用的范围。"""

    # 这些处理器只操作本地计数器;在同步与异步回调管理器中都内联执行,
    # 确保调用完成时记录先于返回生效。
    run_inline = True

    def __init__(self) -> None:
        """初始化锁与各记录容器：待完结调用、流式用量、委派谱系与已完结记录。"""
        self._lock = Lock()
        self._pending: dict[UUID, _ModelCall] = {}
        self._stream_usage: dict[UUID, UsageMetadata] = {}
        # 委派谱系判定与遥测共享同一实现,避免两处条件各自漂移。
        self._lineage = DelegationLineage()
        self._calls: dict[UUID, ModelTokenUsage] = {}

    def __enter__(self) -> Self:
        """返回自身，支持用 with 语句界定一次调用的记录范围。"""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """退出范围时兜底把未完结的调用标记为 cancelled 或 incomplete，并清空委派谱系。"""
        # 某些取消路径不会触发 LangChain 的收尾模型回调,
        # 这里兜底把未完结的调用标记为 cancelled 或 incomplete。
        outcome = (
            "cancelled"
            if isinstance(error, (CancelledError, GeneratorExit))
            else "incomplete"
        )
        with self._lock:
            pending = tuple(self._pending)
        self._lineage.discard_all()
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
        """登记工具运行开始，供委派谱系判定模型调用的归属。"""
        self._lineage.tool_started(run_id, metadata)

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> bool:
        """登记 chain 开始，返回是否为委派链（供遥测复用同一判定）。"""
        # 被委托的 Agent 会在委托 Tool 的作用域下开启自己的作用域;
        # 返回值供遥测判定是否为委派链(调用方也可忽略)。
        return self._lineage.chain_started(run_id, parent_run_id, metadata)

    def _end_lineage_scope(self, *args: Any, run_id: UUID, **kwargs: Any) -> None:
        """chain 或工具结束时结束对应的谱系作用域。"""
        self._lineage.finished(run_id)

    on_chain_end = on_chain_error = on_tool_end = on_tool_error = _end_lineage_scope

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
        """登记一次模型调用的元数据，进入待完结集合。

        从 metadata 解析 agent 名、provider 与请求模型名；caller 依据委派
        谱系判定为 tool 或 agent，purpose 依据来源标记判定为 chat 或
        summarization。重复的 run_id 不覆盖已有记录。
        """
        metadata = metadata or {}
        with self._lock:
            if run_id not in self._calls:
                self._pending[run_id] = _ModelCall(
                    run_id=run_id,
                    parent_run_id=parent_run_id,
                    agent_name=_name(metadata.get(LC_AGENT_NAME_METADATA_KEY)),
                    caller="tool" if self._lineage.owns(parent_run_id) else "agent",
                    purpose=(
                        "summarization"
                        if metadata.get(LC_SOURCE_METADATA_KEY)
                        == LC_SOURCE_SUMMARIZATION
                        else "chat"
                    ),
                    provider=_name(metadata.get(MODEL_PROVIDER_METADATA_KEY))
                    or _name(metadata.get("ls_provider")),
                    request_model=_name(metadata.get("ls_model_name"))
                    or _name(metadata.get(MODEL_NAME_METADATA_KEY)),
                )

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        """逐块累加流式调用的 token 用量，供聚合响应缺失用量时兜底。"""
        if not isinstance(chunk, ChatGenerationChunk) or not isinstance(
            chunk.message, AIMessage
        ):
            return
        # 流式调用的用量随 chunk 到达(通常在最后一块),而 on_llm_end 的聚合响应
        # 可能不带 usage_metadata;这里逐块累加,供 _finish 在响应缺失时兜底。
        # deepcopy 防止上游复用/修改 chunk 上的 metadata 污染已累计的值。
        usage = chunk.message.usage_metadata
        if usage:
            with self._lock:
                if run_id in self._pending:
                    self._stream_usage[run_id] = add_usage(
                        self._stream_usage.get(run_id), deepcopy(usage)
                    )

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """模型调用正常结束，以 ok 结果落盘调用记录。"""
        self._finish(run_id, "ok", response)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        response: LLMResult | None = None,
        **kwargs: Any,
    ) -> None:
        """模型调用失败，按取消或 error 结果落盘调用记录。"""
        outcome = (
            "cancelled"
            if isinstance(error, (CancelledError, GeneratorExit))
            else "error"
        )
        self._finish(run_id, outcome, response)

    def report(self) -> TokenUsageReport:
        """返回目前观测到的用量,调用失败之后同样可用。"""
        with self._lock:
            return TokenUsageReport(deepcopy(tuple(self._calls.values())))

    def get_call(self, run_id: UUID) -> ModelTokenUsage | None:
        """按 LangChain 回调 ID 返回已完结的调用记录。"""
        with self._lock:
            return deepcopy(self._calls.get(run_id))

    def _finish(
        self,
        run_id: UUID,
        outcome: _Outcome,
        response: LLMResult | None,
    ) -> None:
        """把待完结的模型调用落盘为最终记录。

        从聚合响应解析用量、响应模型名与缓存命中标记；响应缺失用量且非缓存
        命中时，回退使用流式回调累加出的用量。run_id 不在待完结集合时忽略。
        """
        with self._lock:
            call = self._pending.pop(run_id, None)
            if call is None:
                return
            usage, response_model, cache_hit = _response_usage(response, run_id)
            stream_usage = self._stream_usage.pop(run_id, None)
            # 响应缺失用量元数据时,回退到流式回调累加出的用量。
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
    """值是非空字符串时原样返回，否则返回 None。"""
    return value if isinstance(value, str) and value else None


def _response_usage(
    response: LLMResult | None,
    run_id: UUID,
) -> tuple[UsageMetadata | None, str | None, bool]:
    """从聚合响应解析用量元数据、响应模型名与缓存命中标记。

    响应模型名取自首个候选消息的 model_name/model/model_id；消息带用量时，
    按 total_cost=0、llm_output 缺失与消息 ID 前缀三重条件判定为缓存命中
    的重放（返回无用量），否则返回首个含完整三元组计数的用量。响应为 None
    时返回 (None, None, False)。
    """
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
            # LangChain 会给重放消息打上 total_cost=0 标记并丢弃 llm_output;
            # 内存重放可能先于回调给原始对象打标,因此要核对冷启动运行
            # 分配的消息 ID,以区分缓存命中与本次真实调用。
            usage = message.usage_metadata
            if usage:
                tokens = dict(usage)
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
                # 用量统计可能出现在多个候选消息上。
                if {"input_tokens", "output_tokens", "total_tokens"} <= tokens.keys():
                    return (
                        cast("UsageMetadata", deepcopy(tokens)),
                        response_model,
                        False,
                    )

    return None, response_model, False
