"""统计提供给 Agent 的文本长度。"""

from langchain.tools import tool


@tool
def string_length(text: str) -> int:
    """统计文本中的 Unicode 码点数量，包括空白字符和换行符。"""
    return len(text)
