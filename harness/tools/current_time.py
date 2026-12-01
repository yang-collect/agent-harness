"""Read the current time in an IANA time zone."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain.tools import ToolException, tool


@tool
def current_time(timezone: str = "UTC") -> str:
    """Return the current time as an ISO 8601 timestamp in an IANA time zone (default UTC)."""
    try:
        zone = UTC if timezone == "UTC" else ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ToolException(
            "Use an IANA time zone such as Asia/Shanghai or UTC."
        ) from error
    return datetime.now(zone).isoformat()


current_time.handle_tool_error = True
