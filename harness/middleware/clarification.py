"""Pause an Agent to ask the user for missing information."""

from typing import Annotated, TypedDict

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt
from pydantic import StringConstraints

_NonBlankText = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class _ClarificationAnswer(TypedDict):
    answer: _NonBlankText


def _ask_clarification(question: _NonBlankText) -> str:
    """Ask a focused question in the user's language when essential information is missing.

    Wait for the user's answer before taking actions that depend on it.
    """
    response = interrupt(
        {"type": "clarification", "question": question},
        response_schema=_ClarificationAnswer,
    )
    return response["answer"]


async def _aask_clarification(question: _NonBlankText) -> str:
    return _ask_clarification(question)


class ClarificationMiddleware(AgentMiddleware):
    """Expose a clarification tool that resumes through a LangGraph checkpointer."""

    tools = (
        StructuredTool.from_function(
            _ask_clarification, _aask_clarification, name="ask_clarification"
        ),
    )
