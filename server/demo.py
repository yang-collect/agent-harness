"""A deterministic model adapter for trying the workspace offline."""

import json
import re
from collections.abc import Iterator, Sequence
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class DemoModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "harness-demo"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        reply = self._reply(messages)
        if reply.tool_calls:
            for index, call in enumerate(reply.tool_calls):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        tool_call_chunks=[
                            {
                                "name": call["name"],
                                "id": call["id"],
                                "args": json.dumps(call["args"], ensure_ascii=False),
                                "index": index,
                            }
                        ],
                        content="",
                    )
                )
            return
        for start in range(0, len(reply.text), 8):
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=reply.text[start : start + 8])
            )

    @staticmethod
    def _reply(messages: Sequence[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            if last.status == "error":
                return AIMessage(content="这次工具调用未完成。你可以调整输入后再试。")
            match last.name:
                case "calculate":
                    return AIMessage(content=f"计算结果是 {last.text}。")
                case "current_time":
                    return AIMessage(content=f"查询到的当地时间为 {last.text}。")
                case "string_length":
                    return AIMessage(content=f"这段文字共有 {last.text} 个字符。")
                case "ask_clarification":
                    return AIMessage(
                        content=f"我会以「{last.text}」为学习主题。\n\n1. 先明确目标，列出三个基础概念。\n2. 每天安排 30 分钟学习和一个小练习。\n3. 周末独立完成一个小项目，记录遇到的问题。"
                    )

        message = last.text.strip()
        expression = re.fullmatch(r"(?:请)?计算\s*([\d.()+*/%\s-]+)[。？?]?", message)
        if expression:
            name, args = "calculate", {"expression": expression[1].strip()}
        elif "几点" in message or ("时间" in message and "现在" in message):
            zone = re.search(r"[A-Za-z_]+(?:/[A-Za-z_+-]+)+", message)
            name, args = (
                "current_time",
                {"timezone": zone[0] if zone else "Asia/Shanghai"},
            )
        elif quote := re.search(r"[「“\"](.+?)[」”\"].*字符", message):
            name, args = "string_length", {"text": quote[1]}
        elif "学习计划" in message:
            name, args = "ask_clarification", {"question": "你想学习哪个主题？"}
        elif "上一条" in message:
            previous = next(
                (
                    item.text
                    for item in reversed(messages[:-1])
                    if isinstance(item, HumanMessage)
                ),
                None,
            )
            return AIMessage(
                content=f"你上一条消息是「{previous}」。"
                if previous
                else "这是当前会话的第一条消息。"
            )
        else:
            return AIMessage(
                content=f"已收到「{message}」。\n\n演示模式支持计算、查询时间、统计字符和制定学习计划。"
            )

        return AIMessage(
            content="", tool_calls=[{"name": name, "args": args, "id": uuid4().hex}]
        )
