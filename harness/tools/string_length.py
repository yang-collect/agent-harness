"""Count the length of text supplied to an Agent."""

from langchain.tools import tool


@tool
def string_length(text: str) -> int:
    """Count Unicode code points in text, including whitespace and line breaks."""
    return len(text)
