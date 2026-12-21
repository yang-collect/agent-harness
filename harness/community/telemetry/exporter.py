"""OTLP/Langfuse 遥测导出器的装配与关闭。"""

import logging
from base64 import b64encode
from contextlib import ExitStack, contextmanager
from os import getenv

_LOGGER = logging.getLogger(__name__)
_SCOPE = "agent-harness"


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
            # Langfuse 直连要求的接入协议版本头,与服务端解析格式对应;升级端点时需同步更新。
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
        # shutdown_on_exit=False 关闭 SDK 的全局 atexit 注册,改由 ExitStack
        # 在上下文退出时确定性 shutdown,避免进程退出时重复关闭。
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
            # 带 Langfuse 直连选项(options 非空)时,跳过协议检查与通用端点推导:
            # 其选项自带完整 endpoint,且端点固定为 OTLP/HTTP。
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
