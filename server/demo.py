"""离线体验工作台时使用的确定性模型适配器。"""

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

from harness._internal import LC_SOURCE_METADATA_KEY, LC_SOURCE_SUMMARIZATION

from .chat_messages import read_user_message, user_message_title


class DemoModel(BaseChatModel):
    """以固定规则应答的演示模型，不依赖任何外部服务。"""

    @property
    def _llm_type(self) -> str:
        """返回演示模型的类型标识字符串。"""
        return "harness-demo"

    def bind_tools(self, tools, **kwargs):
        """兼容图的 bind_tools 调用，不解析工具定义，仅透传绑定参数。"""
        # 兼容图的 bind_tools 调用：演示模型不真正解析工具定义，仅透传绑定参数。
        return self.bind(tools=tools, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        """一次性生成完整回复，供非流式调用路径使用。"""
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        """按块流式输出回复内容。

        工具调用一次性整块下发且不带文本；纯文本回复按 8 字符切片产出，模拟逐段输出。
        """
        reply = self._reply(messages)
        if reply.tool_calls:
            # 工具调用一次性整块下发（不含文本）；纯文本按 8 字符切片，模拟逐段流式输出。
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
        """依据最后一条消息的固定模式生成演示回复。

        工具结果按工具名套用固定总结话术，失败结果返回统一提示；用户消息按计算、
        查时间、数字符、学习计划四类模式解析出工具调用，「上一条」回溯上一条用户
        消息作答，无法识别或带附件时返回兜底说明文本。
        """
        last = messages[-1]
        # 工具结果返回后，用固定话术把结果总结给用户。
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

        if isinstance(last, HumanMessage) and read_user_message(last)[1]:
            return AIMessage(
                content="附件问答需要配置聊天模型。请用 sh start.sh 启动 Agent 工作台。"
            )

        message = last.text.strip()
        # 依据用户文本的固定模式，解析出四类工具调用之一；
        # 无法识别任何模式时直接返回兜底说明文本。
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
                    user_message_title(item)
                    for item in reversed(messages[:-1])
                    if isinstance(item, HumanMessage)
                    and item.additional_kwargs.get(LC_SOURCE_METADATA_KEY)
                    != LC_SOURCE_SUMMARIZATION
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
