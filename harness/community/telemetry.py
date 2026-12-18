"""把一次 Agent 执行及其 LangChain 各步骤记录为 OpenTelemetry Span。"""

import json
import logging
from asyncio import CancelledError
from base64 import b64encode
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from os import getenv
from threading import RLock
from time import monotonic, time_ns
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command, Interrupt
from opentelemetry import trace
from opentelemetry._logs import Logger, SeverityNumber
from opentelemetry.context import Context
from pydantic import BaseModel

from harness._internal import (
    LC_AGENT_NAME_METADATA_KEY,
    LC_SOURCE_METADATA_KEY,
    LC_SOURCE_SUMMARIZATION,
    MCP_SERVER_METADATA_KEY,
    MCP_TOOL_METADATA_KEY,
    REQUEST_ID_CONFIG_KEY,
    SUBAGENT_RUN_METADATA_KEY,
    TOOL_SOURCE_MCP,
    TOOL_SOURCE_METADATA_KEY,
    TOOL_SOURCE_TOOL,
    TURN_ID_CONFIG_KEY,
)
from harness.limits import CallBudget, CallLimitExceededError
from harness.mcp import MCPToolError
from harness.usage import TokenUsageCallbackHandler

_LOGGER = logging.getLogger(__name__)
_SCOPE = "agent-harness"
# 键名比较时会去掉分隔符并转小写,因此这里统一使用无分隔符的小写形式。
_SENSITIVE_KEYS = {
    "apikey",
    "authorization",
    "proxyauthorization",
    "cookie",
    "setcookie",
    "password",
    "secret",
    "secretkey",
    "clientsecret",
    "accesstoken",
    "refreshtoken",
    "privatekey",
    "credentials",
    "subscriptionkey",
    "xapikey",
    "token",
}


def _langfuse_trace_options():
    """从环境变量读取 Langfuse 直连导出配置;配置不全时返回空选项并告警。"""
    base_url = getenv("LANGFUSE_BASE_URL") or getenv("LANGFUSE_HOST")
    public_key = getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = getenv("LANGFUSE_SECRET_KEY")
    if not (base_url or public_key or secret_key):
        return {}
    if not (base_url and public_key and secret_key):
        _LOGGER.warning(
            "Langfuse trace export requires LANGFUSE_BASE_URL (or LANGFUSE_HOST), "
            "LANGFUSE_PUBLIC_KEY, and LANGFUSE_SECRET_KEY"
        )
        return {}
    credentials = b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    return {
        "endpoint": f"{base_url.rstrip('/')}/api/public/otel/v1/traces",
        "headers": {
            "Authorization": f"Basic {credentials}",
            "x-langfuse-ingestion-version": "4",
        },
    }


@contextmanager
def open_otlp_telemetry(
    *,
    endpoint: str | None = None,
    protocol: str = "http/protobuf",
    export_traces: bool = True,
    export_logs: bool = True,
):
    """配置 OTLP/HTTP 导出器,追踪可选择直连 Langfuse 导出。"""
    if getenv("OTEL_SDK_DISABLED", "").lower() == "true":
        yield None
        return

    env_endpoint = getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    traces_endpoint = getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT") or env_endpoint
    logs_endpoint = getenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT") or env_endpoint
    # 兼容标准 OTEL 环境变量:显式设为 none 时关闭对应信号。
    export_traces = export_traces and getenv("OTEL_TRACES_EXPORTER") != "none"
    export_logs = export_logs and getenv("OTEL_LOGS_EXPORTER") != "none"
    # 显式配置 Langfuse 直连时,覆盖 YAML 中的默认追踪地址。
    langfuse = (
        _langfuse_trace_options() if export_traces and not traces_endpoint else {}
    )
    export_traces = export_traces and bool(traces_endpoint or langfuse or endpoint)
    export_logs = export_logs and bool(logs_endpoint or endpoint)
    if not (export_traces or export_logs):
        yield None
        return

    from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create()
    # 未显式设置服务名时,替换掉 SDK 自动生成的 unknown_service 默认值。
    if resource.attributes["service.name"].startswith("unknown_service"):
        resource = resource.merge(Resource({"service.name": _SCOPE}))

    with ExitStack() as stack:
        tp = TracerProvider(resource=resource, shutdown_on_exit=False)
        stack.callback(tp.shutdown)
        lp = LoggerProvider(resource=resource, shutdown_on_exit=False)
        stack.callback(lp.shutdown)
        # 追踪与日志两条信号链分别装配导出器;Langfuse 选项只作用于追踪。
        for enabled, signal, signal_endpoint, options, exporter, processor, add in (
            (
                export_traces,
                "TRACES",
                traces_endpoint,
                langfuse,
                OTLPSpanExporter,
                BatchSpanProcessor,
                tp.add_span_processor,
            ),
            (
                export_logs,
                "LOGS",
                logs_endpoint,
                {},
                OTLPLogExporter,
                BatchLogRecordProcessor,
                lp.add_log_record_processor,
            ),
        ):
            if not enabled:
                continue
            signal_protocol = getenv(f"OTEL_EXPORTER_OTLP_{signal}_PROTOCOL") or getenv(
                "OTEL_EXPORTER_OTLP_PROTOCOL", protocol
            )
            # 本模块只装配 HTTP/protobuf 形式的导出器,其他协议一律告警后跳过。
            if not options and signal_protocol != "http/protobuf":
                _LOGGER.warning(
                    "Harness OTLP %s exporter requires http/protobuf", signal.lower()
                )
                continue
            if not options and not signal_endpoint and endpoint is not None:
                options = {"endpoint": f"{endpoint.rstrip('/')}/v1/{signal.lower()}"}
            try:
                add(processor(exporter(**options)))
            except Exception as error:  # noqa: BLE001
                _LOGGER.warning(
                    "Harness OTLP %s exporter setup failed (%s)",
                    signal.lower(),
                    type(error).__name__,
                )
        yield tp.get_tracer(_SCOPE), lp.get_logger(_SCOPE) if export_logs else None


def _payload(value):
    """把任意运行时对象递归转换为可安全写入 Span 的 JSON 兼容结构。"""
    if isinstance(value, Interrupt):
        return {"id": value.id, "value": _payload(value.value)}
    if isinstance(value, Command):
        return {
            "resume": _payload(value.resume),
            "update": _payload(value.update),
            "goto": _payload(value.goto),
        }
    if isinstance(value, BaseMessage):
        message = {
            "role": value.type,
            "content": value.content,
            "id": value.id,
            "name": value.name,
        }
        if isinstance(value, AIMessage):
            # 无效工具调用的参数同样需要脱敏。
            message.update(
                tool_calls=value.tool_calls,
                invalid_tool_calls=[
                    {**call, "args": _redact_json(call.get("args"))}
                    for call in value.invalid_tool_calls
                ],
            )
        if isinstance(value, ToolMessage):
            # 工具结果内容来自外部,需递归脱敏。
            message.update(
                content=_redact_json(value.content),
                tool_call_id=value.tool_call_id,
                status=value.status,
                artifact=value.artifact,
            )
        return _payload(message)
    if isinstance(value, Mapping):
        # 丢弃非字符串键与疑似敏感的键,防止密钥类内容进入遥测。
        return {
            key: _payload(item)
            for key, item in value.items()
            if isinstance(key, str) and not _sensitive_key(key)
        }
    if isinstance(value, (list, tuple)):
        return [_payload(item) for item in value]
    if isinstance(value, BaseModel):
        return _payload(value.model_dump())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # 其余类型只记录类型名,避免不可序列化对象破坏 Span 属性。
    return {"omitted_type": type(value).__name__}


def _sensitive_key(key: str) -> bool:
    """判断键名是否疑似敏感;比较时忽略大小写与分隔符。"""
    normalized = key.lower().replace("_", "").replace("-", "")
    return normalized in _SENSITIVE_KEYS or normalized.endswith(
        ("apikey", "password", "secretkey")
    )


def _redact_json(value):
    """若字符串本身是序列化后的 JSON,则递归脱敏后重新序列化。"""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        redacted = _payload(parsed)
        if redacted != parsed:
            return json.dumps(redacted, ensure_ascii=False)
    return value


# 单字段内联上限(docs/tracing-schema.md):按 UTF-8 序列化后的字节数计算,
# 超限时保留有界预览并标记 truncated;完整外存属于部署侧配置,当前版本不实现。
_INLINE_LIMIT_BYTES = 16 * 1024
# 流式增量的累积条数上限,约束长流式响应在内存中的暂存量。
_PARTIAL_CHUNK_LIMIT = 512
# chat 输入按条截断:保留首条(最终系统指令)与最近若干条消息,控制序列化成本。
_CHAT_INPUT_HEAD = 1
_CHAT_INPUT_TAIL = 20
# capture_failed 事件的限频间隔,避免遥测自身故障刷屏。
_CAPTURE_FAILED_INTERVAL_SECONDS = 60.0


def _inline_preview(encoded: str, limit: int = _INLINE_LIMIT_BYTES) -> str:
    """按 UTF-8 字节数截断出有界预览,不切断多字节字符。"""
    data = encoded.encode("utf-8")
    if len(data) <= limit:
        return encoded
    return data[:limit].decode("utf-8", errors="ignore")


def _content(span, part, value) -> Exception | None:
    """把载荷序列化后写入 Span 属性;失败只降级记录,不影响主流程。"""
    if not span.is_recording():
        return None
    try:
        encoded = json.dumps(_payload(value), ensure_ascii=False)
    except Exception as error:  # noqa: BLE001
        span.set_attribute(f"harness.payload.{part}.status", "error")
        span.set_attribute(f"harness.payload.{part}.reason", type(error).__name__)
        _LOGGER.warning("Telemetry payload capture failed (%s)", type(error).__name__)
        return error
    size = len(encoded.encode("utf-8"))
    span.set_attribute(f"harness.payload.{part}.size_bytes", size)
    if size > _INLINE_LIMIT_BYTES:
        span.set_attribute(f"harness.payload.{part}.status", "truncated")
        span.set_attribute(f"harness.payload.{part}.reason", "inline_limit_exceeded")
        span.set_attribute(f"langfuse.observation.{part}", _inline_preview(encoded))
        return None
    span.set_attribute(f"harness.payload.{part}.status", "inline")
    span.set_attribute(f"langfuse.observation.{part}", encoded)
    return None


def _bounded_messages(messages):
    """超长对话历史只保留首条与最近若干条消息,控制逐次调用的序列化成本。"""
    if len(messages) != 1:
        # 多提示词批量为罕见路径,原样保留,交由 _content 的字节上限兜底。
        return messages
    history = messages[0]
    if len(history) <= _CHAT_INPUT_HEAD + _CHAT_INPUT_TAIL:
        return messages[0] if len(messages) == 1 else messages
    dropped = len(history) - _CHAT_INPUT_HEAD - _CHAT_INPUT_TAIL
    return [
        [
            {"dropped_history_messages": dropped},
            *history[:_CHAT_INPUT_HEAD],
            *history[-_CHAT_INPUT_TAIL:],
        ]
    ]


def _outcome(error):
    """根据异常类型推断本次运行结果的分类。"""
    if error is None:
        return "ok"
    if isinstance(error, (CancelledError, GeneratorExit)):
        return "cancelled"
    if isinstance(error, GraphInterrupt):
        return "interrupted"
    if isinstance(error, CallLimitExceededError):
        return "blocked"
    return "error"


def _stamp(span, outcome, error=None):
    """在 Span 上写入结果标记;出错时额外标注错误类型与状态。"""
    span.set_attribute("harness.outcome", outcome)
    span.set_attribute("langfuse.observation.metadata.outcome", outcome)
    if outcome == "error":
        if error is not None:
            span.set_attribute("error.type", type(error).__name__)
        span.set_attribute("langfuse.observation.level", "ERROR")
        span.set_status(trace.StatusCode.ERROR)


class ExecutionTelemetry(BaseCallbackHandler):
    """自行还原 LangChain 回调的父子谱系,避免在 yield 挂起点留下仍活跃的 Span。"""

    # 让 LangChain 在调用线程内同步执行本回调,保证 Span 谱系与加锁的正确性。
    run_inline = True

    def __init__(
        self,
        tracer: trace.Tracer,
        logger: Logger | None,
        name,
        inputs,
        config,
        *,
        budget: CallBudget | None = None,
    ):
        self._tracer = tracer
        self._logger = logger
        self._name = name
        self._started = monotonic()
        self._lock = RLock()
        self._steps = {}
        self._parents = {}
        self._tool_runs = set()
        self._partial = {}
        self._partial_overflow = set()
        self._last_capture_failed = 0.0
        self._budget = budget
        self._model_runs = set()
        self._reported_model_blocks = set()
        self._tool_calls = 0
        self._interrupts = {}
        self._tool_errors = {}
        self._output = None
        self._usage = TokenUsageCallbackHandler()
        # 若调用方已在 config 中指定 run_id 则复用,否则生成新的根回调 ID。
        self.callback_id = config.get("run_id") or uuid4()
        ids = {"run_id": str(uuid4())}
        configurable = config.get("configurable", {})
        thread = configurable.get("thread_id")
        if thread is not None:
            ids["thread_id"] = str(thread)
        ids["turn_id"] = str(configurable.get(TURN_ID_CONFIG_KEY) or uuid4())
        # 同一组标识同时写入 harness.* 与 langfuse.* 属性,便于在不同后端检索。
        self._attributes = {
            **{f"harness.{key.replace('_', '.')}": value for key, value in ids.items()},
            **{f"langfuse.trace.metadata.{key}": value for key, value in ids.items()},
        }
        if thread is not None:
            # thread_id 在 Langfuse 中对应会话 ID。
            self._attributes["langfuse.session.id"] = str(thread)
        if request_id := configurable.get(REQUEST_ID_CONFIG_KEY):
            self._attributes["harness.request.id"] = str(request_id)
        upstream = trace.get_current_span().get_span_context()
        # 用全新 Context 启动根 Span,不挂到调用方的活跃 Span 上;外部上下文仅以 Link 关联。
        self._root = tracer.start_span(
            "harness.agent.run",
            context=Context(),
            attributes=self._span_attributes("agent", name),
            links=[trace.Link(upstream)] if upstream.is_valid else None,
        )
        # LangGraph 从中断恢复时输入为 None,此时以占位内容记录。
        if failure := _content(
            self._root, "input", {"action": "retry"} if inputs is None else inputs
        ):
            self._capture_failed("payload.input", failure)
        self._event(self._root, "harness.run.started")
        # 记录被恢复的中断 ID,便于在追踪中把中断与恢复串联起来。
        if isinstance(inputs, Command) and inputs.resume is not None:
            for interrupt_id in (
                inputs.resume if isinstance(inputs.resume, dict) else [None]
            ):
                attrs = {"harness.interrupt.id": interrupt_id} if interrupt_id else {}
                self._event(self._root, "harness.interrupt.resumed", **attrs)

    def _span_attributes(self, kind, agent_name):
        """生成包含公共标识、Agent 名与 Span 类型的属性集。"""
        return {
            **self._attributes,
            "harness.agent.name": agent_name,
            "langfuse.observation.metadata.agent_name": agent_name,
            "langfuse.observation.type": kind,
        }

    def _event(self, span, event, *, severity=SeverityNumber.INFO, **attrs):
        """把事件写入 OTel Logger;未配置 Logger 时静默跳过。"""
        if self._logger is None:
            return
        try:
            self._logger.emit(
                timestamp=time_ns(),
                context=trace.set_span_in_context(span),
                event_name=event,
                body=event,
                severity_number=severity,
                severity_text=severity.name,
                attributes={
                    **self._attributes,
                    "harness.agent.name": self._name,
                    **attrs,
                },
            )
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("Telemetry log capture failed (%s)", type(error).__name__)

    def _capture_failed(self, stage: str, error: Exception, run_id=None) -> None:
        """按限频上报采集失败事件,对齐 tracing-schema 的 capture_failed 约定。"""
        now = monotonic()
        with self._lock:
            if now - self._last_capture_failed < _CAPTURE_FAILED_INTERVAL_SECONDS:
                return
            self._last_capture_failed = now
        attrs = {
            "harness.capture.stage": stage,
            "harness.capture.error": type(error).__name__,
            **({"langchain.run_id": str(run_id)} if run_id else {}),
        }
        self._event(
            self._root,
            "harness.telemetry.capture_failed",
            severity=SeverityNumber.WARN,
            **attrs,
        )

    def _start(self, name, kind, run_id, parent_id, metadata, inputs, **attrs):
        """开启步骤 Span,并挂到回调谱系中最近的已知父 Span 上。"""
        agent = (metadata or {}).get(LC_AGENT_NAME_METADATA_KEY) or self._name
        cursor = parent_id
        # 父 Span 可能尚未记录(回调乱序到达),沿 parent 链向上找最近的已知祖先。
        while cursor is not None and cursor not in self._steps:
            cursor = self._parents.get(cursor)
        parent = self._steps[cursor] if cursor is not None else self._root
        span = self._tracer.start_span(
            name,
            # 传入全新 Context,避免把新 Span 挂到当前线程的活跃 Span 上。
            context=trace.set_span_in_context(parent, Context()),
            attributes={
                **self._span_attributes(kind, agent),
                "langchain.run_id": str(run_id),
                **({"langchain.parent_run_id": str(parent_id)} if parent_id else {}),
                **attrs,
            },
        )
        self._steps[run_id] = span
        self._parents[run_id] = parent_id
        if failure := _content(span, "input", inputs):
            self._capture_failed("payload.input", failure, run_id)
        return span

    def _end(self, run_id, output=None, error=None, outcome=None):
        """结束步骤 Span,写入输出与结果标记。"""
        span = self._steps.pop(run_id, None)
        if span is None:
            return
        outcome = outcome or _outcome(error)
        _stamp(span, outcome, error)
        if output is not None and (failure := _content(span, "output", output)):
            self._capture_failed("payload.output", failure, run_id)
        if outcome == "error":
            self._event(
                span,
                "harness.step.failed",
                severity=SeverityNumber.WARN,
                **{
                    "harness.outcome": outcome,
                    "harness.agent.name": span.attributes.get(
                        "harness.agent.name", self._name
                    )
                    if hasattr(span, "attributes")
                    else self._name,
                    **({"error.type": type(error).__name__} if error else {}),
                },
            )
        span.end()

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        self._usage.on_chain_start(
            serialized,
            inputs,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=metadata,
        )
        with self._lock:
            self._parents[run_id] = parent_run_id
            # 工具运行之下又带 Subagent 标记的 chain,即一次委派,单独开 Span。
            if parent_run_id in self._tool_runs and (metadata or {}).get(
                SUBAGENT_RUN_METADATA_KEY
            ):
                self._start(
                    "harness.agent.delegate",
                    "agent",
                    run_id,
                    parent_run_id,
                    metadata,
                    inputs,
                )

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._usage.on_chain_end(run_id=run_id)
        with self._lock:
            if run_id == self.callback_id:
                # 根链结束时先暂存输出,根 Span 留到 finish 统一收尾。
                self._output = outputs
            else:
                self._end(run_id, self._result(outputs))

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._usage.on_chain_error(run_id=run_id)
        with self._lock:
            self._end(run_id, error=error)

    def on_tool_start(
        self,
        serialized,
        input_str,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        inputs=None,
        tool_call_id=None,
        **kwargs,
    ):
        self._usage.on_tool_start(
            serialized, input_str, run_id=run_id, metadata=metadata
        )
        # serialized 的类型契约为 dict | None,取名失败不得拖垮整个 Span 创建。
        name = (serialized or {}).get("name")
        metadata = metadata or {}
        source = metadata.get(TOOL_SOURCE_METADATA_KEY, TOOL_SOURCE_TOOL)
        mcp_attributes = (
            {
                key: metadata[key]
                for key in (MCP_SERVER_METADATA_KEY, MCP_TOOL_METADATA_KEY)
                if isinstance(metadata.get(key), str)
            }
            if source == TOOL_SOURCE_MCP
            else {}
        )
        with self._lock:
            # 记录工具运行 ID,供后续判断 chain 是否发生在工具之下(委派场景)。
            self._tool_runs.add(run_id)
            self._tool_calls += 1
            self._start(
                "harness.tool.call",
                "tool",
                run_id,
                parent_run_id,
                metadata,
                input_str if inputs is None else inputs,
                **{
                    **(
                        {
                            "gen_ai.tool.name": name,
                            "langfuse.observation.metadata.tool_name": name,
                        }
                        if name
                        else {}
                    ),
                    TOOL_SOURCE_METADATA_KEY: source,
                    **({"gen_ai.tool.call.id": tool_call_id} if tool_call_id else {}),
                    **mcp_attributes,
                },
            )

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._usage.on_tool_end(run_id=run_id)
        with self._lock:
            # 工具以错误结果正常返回时,Span 同样标记为 error。
            self._end(
                run_id,
                output,
                outcome="error"
                if isinstance(output, ToolMessage) and output.status == "error"
                else "ok",
            )

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._usage.on_tool_error(run_id=run_id)
        with self._lock:
            if (
                isinstance(error, MCPToolError)
                and (span := self._steps.get(run_id)) is not None
            ):
                span.set_attribute("harness.mcp.error.kind", error.kind)
            self._end(run_id, error=error)

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        **kwargs,
    ):
        self._usage.on_chat_model_start(
            serialized,
            messages,
            run_id=run_id,
            parent_run_id=parent_run_id,
            metadata=metadata,
        )
        metadata = metadata or {}
        attrs = {"gen_ai.operation.name": "chat"}
        if metadata.get(LC_SOURCE_METADATA_KEY) == LC_SOURCE_SUMMARIZATION:
            # 标记由摘要 Middleware 发起的调用,便于区分模型用途。
            attrs["harness.llm.purpose"] = "summarization"
        with self._lock:
            self._model_runs.add(run_id)
            self._start(
                "gen_ai.chat",
                "generation",
                run_id,
                parent_run_id,
                metadata,
                _bounded_messages(messages),
                **attrs,
            )

    def on_llm_new_token(self, token, *, run_id, chunk=None, **kwargs):
        self._usage.on_llm_new_token(token, run_id=run_id, chunk=chunk)
        with self._lock:
            if run_id in self._steps:
                # 流式调用先累积增量,最终响应缺席时可退回用作 Span 输出。
                value = getattr(chunk, "message", token)
                self._append_partial(run_id, value)

    def on_stream_event(self, event, *, run_id, **kwargs):
        if event.get("event") not in {"content-block-start", "content-block-delta"}:
            return
        with self._lock:
            if run_id in self._steps:
                self._append_partial(run_id, event)

    def _append_partial(self, run_id, value) -> None:
        """累积流式增量;超过条数上限后丢弃后续,只记录溢出标记。"""
        chunks = self._partial.setdefault(run_id, [])
        if len(chunks) >= _PARTIAL_CHUNK_LIMIT:
            self._partial_overflow.add(run_id)
        else:
            chunks.append(value)

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._usage.on_llm_end(response, run_id=run_id)
        self._finish_model(run_id, response)

    def on_llm_error(self, error, *, run_id, response=None, **kwargs):
        self._usage.on_llm_error(error, run_id=run_id, response=response)
        self._finish_model(run_id, response, error)

    def _record_blocked_model(self, run_id, error, span=None):
        if run_id in self._reported_model_blocks:
            return
        self._reported_model_blocks.add(run_id)
        attrs = {
            "langchain.run_id": str(run_id),
            "harness.limit.dimension": error.dimension,
            "harness.limit.value": error.limit,
            "harness.executed": False,
        }
        if span is not None:
            span.set_attributes(
                {
                    **attrs,
                    "langfuse.observation.type": "span",
                }
            )
        target = self._root if span is None else span
        target.add_event("harness.limit.blocked", attributes=attrs)
        self._event(
            target, "harness.limit.blocked", severity=SeverityNumber.WARN, **attrs
        )

    def _finish_model(self, run_id, response, error=None, outcome=None):
        """结束一次模型调用的 Span,补齐缓存命中、模型名与 Token 用量等属性。"""
        with self._lock:
            span = self._steps.get(run_id)
            if (
                self._budget is not None
                and run_id in self._model_runs
                and response is None
            ):
                blocked = self._budget.blocked_model_calls().get(run_id)
                if blocked is not None:
                    self._record_blocked_model(run_id, blocked, span)
                    self._end(run_id, outcome="blocked")
                    return
            if span is not None and (call := self._usage.get_call(run_id)) is not None:
                span.set_attributes(
                    {
                        "harness.llm.cache_hit": call.cache_hit,
                        "harness.llm.caller": call.caller,
                    }
                )
                if call.provider:
                    span.set_attributes(
                        {
                            "gen_ai.provider.name": call.provider,
                            "langfuse.observation.metadata.provider": call.provider,
                        }
                    )
                if call.request_model:
                    span.set_attribute("gen_ai.request.model", call.request_model)
                if call.response_model:
                    span.set_attribute("gen_ai.response.model", call.response_model)
                if model := call.request_model or call.response_model:
                    span.set_attribute("langfuse.observation.model.name", model)
                if call.usage:
                    counts = {
                        key: call.usage[f"{key}_tokens"]
                        for key in ("input", "output", "total")
                    }
                    span.set_attributes(
                        {
                            f"gen_ai.usage.{key}_tokens": count
                            for key, count in counts.items()
                        }
                    )
                    span.set_attribute(
                        "langfuse.observation.usage_details", json.dumps(counts)
                    )
            partial = self._partial.pop(run_id, [])
            overflow = run_id in self._partial_overflow
            self._partial_overflow.discard(run_id)
            outputs = (
                [
                    getattr(item, "message", item.text)
                    for group in response.generations
                    for item in group
                ]
                if response
                else []
            )
            # 没有最终响应时,退回使用累积的流式增量作为输出。
            output = outputs or (
                {"partial": True, "chunks_omitted": overflow, "chunks": partial}
                if partial
                else None
            )
            self._end(run_id, output, error, outcome)

    def observe_update(self, data):
        """从图状态更新中观测中断与工具错误,并上报为根 Span 事件。"""
        if not isinstance(data, Mapping):
            return
        # 方法在流消费线程调用:状态读写统一入锁,避免与回调线程和 finish 竞争;
        # 整体隔离后观测失败只降级为日志,不影响用户可见的执行流。
        try:
            with self._lock:
                self._observe(data)
        except Exception as error:
            _LOGGER.exception("Telemetry failed to observe graph update")
            self._capture_failed("observe_update", error)

    def _observe(self, data):
        for item in data.get("__interrupt__", ()):
            # 同一中断只上报一次。
            if item.id not in self._interrupts:
                self._interrupts[item.id] = item
                self._event(
                    self._root,
                    "harness.interrupt.raised",
                    **{"harness.interrupt.id": item.id},
                )
        for update in data.values():
            # Command 包装的更新取其内部 update 字段。
            if isinstance(update, Command):
                update = update.update
            if not isinstance(update, Mapping):
                continue
            messages = update.get("messages", ())
            if isinstance(messages, BaseMessage):
                messages = (messages,)
            if not isinstance(messages, (list, tuple)):
                continue
            for message in messages:
                if not isinstance(message, ToolMessage) or message.status != "error":
                    continue
                # 同一工具错误结果只上报一次。
                if message.tool_call_id in self._tool_errors:
                    continue
                self._tool_errors[message.tool_call_id] = message
                attrs = {"gen_ai.tool.call.id": message.tool_call_id}
                if message.name:
                    attrs["gen_ai.tool.name"] = message.name
                # 带 call_limit 元数据的错误说明是调用预算拦截,单独发事件。
                limit = message.response_metadata.get("call_limit")
                if isinstance(limit, dict) and {"dimension", "limit"} <= limit.keys():
                    attrs.update(
                        {
                            "harness.limit.dimension": limit["dimension"],
                            "harness.limit.value": limit["limit"],
                        }
                    )
                    self._event(
                        self._root,
                        "harness.limit.blocked",
                        severity=SeverityNumber.WARN,
                        **attrs,
                    )
                else:
                    self._event(
                        self._root,
                        "harness.tool.error_result",
                        severity=SeverityNumber.WARN,
                        **attrs,
                    )

    @staticmethod
    def _result(outputs):
        """只提取最终消息与结构化结果,避免把整个图状态写进 Span。"""
        if not isinstance(outputs, Mapping):
            return outputs
        messages = outputs.get("messages", ())
        return {
            **({"message": messages[-1]} if messages else {}),
            **(
                {"structured_response": outputs["structured_response"]}
                if "structured_response" in outputs
                else {}
            ),
        }

    def finish(self, error=None):
        """结束根 Span:收尾所有未完成步骤、汇总用量并写入最终输出。"""
        with self._lock:
            self._usage.__exit__(type(error) if error else None, error, None)
            outcome = _outcome(error)
            # 正常结束但仍有未恢复的中断时,结果视为 interrupted。
            if outcome == "ok" and self._interrupts:
                outcome = "interrupted"
            usage = self._usage.report()
            # 逆序收尾尚未结束的步骤 Span,通常意味着执行被取消或中断。
            for run_id in tuple(self._steps)[::-1]:
                self._finish_model(
                    run_id,
                    None,
                    error,
                    "cancelled" if outcome == "cancelled" else "incomplete",
                )
            blocked = (
                self._budget.blocked_model_calls() if self._budget is not None else {}
            )
            for run_id, rejection in blocked.items():
                self._record_blocked_model(run_id, rejection)
            model_runs = self._model_runs - blocked.keys()
            if self._budget is not None:
                model_runs &= self._budget.admitted_model_calls()
            result = self._result(self._output)
            if self._interrupts:
                result = {
                    "result": result,
                    "interrupts": list(self._interrupts.values()),
                }
            if error is not None:
                result = {"result": result, "error_type": type(error).__name__}
            if self._tool_errors:
                if not isinstance(result, dict):
                    result = {"result": result}
                result["tool_errors"] = list(self._tool_errors.values())
            if failure := _content(self._root, "output", result):
                self._capture_failed("payload.output", failure)
            _stamp(self._root, outcome, error)
            attrs = {
                "harness.outcome": outcome,
                "harness.duration_ms": (monotonic() - self._started) * 1000,
                "harness.model_calls": len(model_runs),
                "harness.tool_calls": self._tool_calls,
            }
            if usage.reported_calls:
                attrs.update(
                    {
                        f"gen_ai.usage.{key}": usage.total[key]
                        for key in ("input_tokens", "output_tokens")
                    }
                )
            self._root.set_attributes(attrs)
            self._event(
                self._root,
                "harness.run.finished",
                severity=SeverityNumber.ERROR
                if outcome == "error"
                else SeverityNumber.INFO,
                **attrs,
            )
            self._root.end()
