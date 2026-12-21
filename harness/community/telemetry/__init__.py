"""Agent 执行遥测:OTLP 导出装配、载荷脱敏与 LangChain 回调 Span。

拆分为三个子模块:exporter(导出器装配)、redaction(载荷脱敏)、
callback(执行回调)。对外仅导出 open_otlp_telemetry 与 ExecutionTelemetry;
脱敏函数供测试直接验证,亦作为模块公开面。
"""

from .callback import ExecutionTelemetry
from .exporter import open_otlp_telemetry
from .redaction import payload, redact_json, sensitive_key

__all__ = [
    "ExecutionTelemetry",
    "open_otlp_telemetry",
    "payload",
    "redact_json",
    "sensitive_key",
]
