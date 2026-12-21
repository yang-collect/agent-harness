"""暂停 Agent 执行,向用户询问缺失的信息。"""

from typing import Annotated, TypedDict

from langchain.agents.middleware import AgentMiddleware
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt
from pydantic import StringConstraints

# 要求至少含一个非空白字符,防止空字符串或纯空白答案通过校验。
_NonBlankText = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class _ClarificationAnswer(TypedDict):
    answer: _NonBlankText


def _ask_clarification(question: _NonBlankText) -> str:
    """当缺失关键信息时,用用户的语言提出一个聚焦的问题。

    在执行依赖该答案的操作之前,先等待用户回答。
    """
    # interrupt 会暂停整个图并经 checkpointer 持久化,拿到用户答案后从断点恢复执行。
    response = interrupt(
        {"type": "clarification", "question": question},
        response_schema=_ClarificationAnswer,
    )
    return response["answer"]


async def _aask_clarification(question: _NonBlankText) -> str:
    """异步提出澄清问题并返回用户答案，直接复用同步实现。"""
    # interrupt 在同步与异步节点中都能工作,异步入口直接复用同步实现。
    return _ask_clarification(question)


class ClarificationMiddleware(AgentMiddleware):
    """暴露一个澄清工具,经 LangGraph checkpointer 暂停并恢复执行。"""

    tools = (
        StructuredTool.from_function(
            _ask_clarification, _aask_clarification, name="ask_clarification"
        ),
    )
