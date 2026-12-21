"""遥测载荷的脱敏与 JSON 化:凭据防泄露的最后防线。"""

import json
from collections.abc import Mapping

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.types import Command, Interrupt
from pydantic import BaseModel

_SENSITIVE_KEYS = {
    "apikey",
    "authorization",
    "proxyauthorization",
    "cookie",
    "setcookie",
    "password",
    "secret",
    "secretkey",
    "clientsecret",
    "accesstoken",
    "refreshtoken",
    "privatekey",
    "credentials",
    "subscriptionkey",
    "xapikey",
    "token",
}


def payload(value):
    """把任意运行时对象递归转换为可安全写入 Span 的 JSON 兼容结构。"""
    if isinstance(value, Interrupt):
        return {"id": value.id, "value": payload(value.value)}
    if isinstance(value, Command):
        return {
            "resume": payload(value.resume),
            "update": payload(value.update),
            "goto": payload(value.goto),
        }
    if isinstance(value, BaseMessage):
        message = {
            "role": value.type,
            "content": value.content,
            "id": value.id,
            "name": value.name,
        }
        if isinstance(value, AIMessage):
            # 无效工具调用的参数同样需要脱敏。
            message.update(
                tool_calls=value.tool_calls,
                invalid_tool_calls=[
                    {**call, "args": redact_json(call.get("args"))}
                    for call in value.invalid_tool_calls
                ],
            )
        if isinstance(value, ToolMessage):
            # 工具结果内容来自外部,需递归脱敏。
            message.update(
                content=redact_json(value.content),
                tool_call_id=value.tool_call_id,
                status=value.status,
                artifact=value.artifact,
            )
        return payload(message)
    if isinstance(value, Mapping):
        # 丢弃非字符串键与疑似敏感的键,防止密钥类内容进入遥测。
        return {
            key: payload(item)
            for key, item in value.items()
            if isinstance(key, str) and not sensitive_key(key)
        }
    if isinstance(value, (list, tuple)):
        return [payload(item) for item in value]
    if isinstance(value, BaseModel):
        return payload(value.model_dump())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # 其余类型只记录类型名,避免不可序列化对象破坏 Span 属性。
    return {"omitted_type": type(value).__name__}


def sensitive_key(key: str) -> bool:
    """判断键名是否疑似敏感;比较时忽略大小写与分隔符。

    防泄露取保守策略:后缀匹配覆盖复数与复合词(如 secrets/passwd/
    session_token),宁可多丢一个无害键也不放过疑似凭据。
    """
    normalized = key.lower().replace("_", "").replace("-", "")
    return normalized in _SENSITIVE_KEYS or normalized.endswith(
        (
            "apikey",
            "password",
            "passwd",
            "secret",
            "secrets",
            "secretkey",
            "secrettoken",
            "passphrase",
            "token",
            "tokens",
            "credentials",
        )
    )


def redact_json(value):
    """若字符串本身是序列化后的 JSON,则递归脱敏后重新序列化。"""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        redacted = payload(parsed)
        # 只有确实脱敏了内容才重新序列化,未命中的 JSON 字符串保持原样,
        # 避免键序/空白被规范化造成无意义的输出差异。
        if redacted != parsed:
            return json.dumps(redacted, ensure_ascii=False)
    return value
