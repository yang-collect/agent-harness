"""System prompt composition for Agent middleware."""

from langchain.messages import SystemMessage


def append_system_prompt(message: SystemMessage | None, addition: str) -> SystemMessage:
    if message is None:
        return SystemMessage(content=addition)

    content = message.content
    if isinstance(content, str):
        content = f"{content}\n\n{addition}"
    else:
        # 将中间件指令追加为文本块，保留已有的结构化内容。
        content = [*content, {"type": "text", "text": addition}]
    return message.model_copy(update={"content": content})
