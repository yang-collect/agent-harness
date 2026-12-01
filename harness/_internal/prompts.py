"""供 Agent 中间件拼装系统提示词的工具。"""

from langchain.messages import SystemMessage


def append_system_prompt(message: SystemMessage | None, addition: str) -> SystemMessage:
    """把追加内容并入系统提示词并返回新消息;message 为 None 时新建。"""
    if message is None:
        return SystemMessage(content=addition)

    content = message.content
    if isinstance(content, str):
        content = f"{content}\n\n{addition}"
    else:
        # 将中间件指令追加为文本块，保留已有的结构化内容。
        content = [*content, {"type": "text", "text": addition}]
    return message.model_copy(update={"content": content})
