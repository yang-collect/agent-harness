"""读取 IANA 时区的当前时间。"""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain.tools import ToolException, tool


@tool
def current_time(timezone: str = "UTC") -> str:
    """以 ISO 8601 格式返回 IANA 时区的当前时间（默认 UTC）。"""
    try:
        # 直接复用内置的 UTC 常量，不依赖系统 tzdata 里是否存在 UTC 条目。
        zone = UTC if timezone == "UTC" else ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ToolException(
            "Use an IANA time zone such as Asia/Shanghai or UTC."
        ) from error
    return datetime.now(zone).isoformat()


# 把 ToolException 的消息作为工具结果返回给模型，而不是向调用方抛出异常。
current_time.handle_tool_error = True
