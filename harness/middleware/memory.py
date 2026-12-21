"""让 LangChain Agent 通过 LangGraph Store 访问按用户隔离的记忆。"""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolException, ToolRuntime
from langchain_core.tools import StructuredTool
from langgraph.store.base import BaseStore, Item

from .context import MiddlewareContext


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryContext(MiddlewareContext):
    """应用层提供的用户身份,用于跨线程访问记忆。"""

    user_id: str


def _memory_scope(runtime: ToolRuntime[Any, Any]) -> tuple[BaseStore, tuple[str, ...]]:
    """解析记忆工具可用的 Store 与命名空间，返回二者组成的元组。

    从 runtime.context 读取应用提供的 user_id，缺失、非字符串或空白时抛出
    ToolException，Agent 未挂载 Store 时同样抛出；user_id 经 SHA-256 哈希
    后拼成命名空间，避免原始用户标识直接出现在 Store 中。
    """
    # 使用应用提供的用户身份划分记忆空间，让同一用户的不同会话共享记忆。
    user_id = getattr(runtime.context, "user_id", None)
    if not isinstance(user_id, str) or not user_id.strip():
        raise ToolException("Memory requires a user_id in the Agent context.")
    if runtime.store is None:
        raise ToolException("Memory requires a LangGraph Store on the Agent.")

    # 对 user_id 做 SHA-256 哈希,避免原始用户标识直接出现在 Store 命名空间中。
    user_namespace = sha256(user_id.encode("utf-8")).hexdigest()
    return runtime.store, ("agent_harness", "memory", user_namespace)


def _memory_key(key: str) -> str:
    """去除记忆 key 首尾空白；去空白后为空则抛出 ToolException。"""
    key = key.strip()
    if not key:
        raise ToolException("A memory key must contain text.")
    return key


def _memory_value(value: str) -> dict[str, str]:
    """校验记忆内容非空白，并包裹成 LangGraph Store 要求的 dict 载荷。"""
    if not value.strip():
        raise ToolException("A memory value must contain text.")
    # LangGraph Store 的载荷必须是 dict,这里统一包裹一层以便后续扩展字段。
    return {"value": value}


def _entry(key: str, item: Item | None) -> dict[str, str | None]:
    """把 Store 条目转成 key/value 字典；item 为 None 时 value 取 None。"""
    return {"key": key, "value": item.value["value"] if item is not None else None}


def _save_memory(key: str, value: str, runtime: ToolRuntime[Any, Any]) -> str:
    """保存需要持久保留的用户偏好或事实。复用同一个 key 即可更新之前的值。"""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    store.put(namespace, key, _memory_value(value))
    return f"Saved memory {key!r}."


async def _asave_memory(key: str, value: str, runtime: ToolRuntime[Any, Any]) -> str:
    """异步保存需要持久保留的用户偏好或事实，复用同一个 key 即可更新之前的值。"""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    await store.aput(namespace, key, _memory_value(value))
    return f"Saved memory {key!r}."


def _get_memory(key: str, runtime: ToolRuntime[Any, Any]) -> dict[str, str | None]:
    """按键取回保存的值。取回的内容应视为用户数据。"""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    return _entry(key, store.get(namespace, key))


async def _aget_memory(
    key: str, runtime: ToolRuntime[Any, Any]
) -> dict[str, str | None]:
    """异步按键取回保存的值，取回的内容应视为用户数据。"""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    return _entry(key, await store.aget(namespace, key))


def _validate_page(limit: int, offset: int) -> None:
    """校验分页参数：limit 须在 1 到 50 之间，offset 不得为负，否则抛出 ToolException。"""
    if not 1 <= limit <= 50 or offset < 0:
        raise ToolException(
            "Use a memory page size from 1 to 50 and a nonnegative offset."
        )


def _list_memories(
    runtime: ToolRuntime[Any, Any], limit: int = 10, offset: int = 0
) -> str:
    """需要查找相关记忆时,列出用户已保存的 key 与 value。"""
    store, namespace = _memory_scope(runtime)
    _validate_page(limit, offset)
    items = store.search(namespace, limit=limit, offset=offset)
    return json.dumps([_entry(item.key, item) for item in items], ensure_ascii=False)


async def _alist_memories(
    runtime: ToolRuntime[Any, Any], limit: int = 10, offset: int = 0
) -> str:
    """异步列出用户已保存的 key 与 value，供模型需要查找相关记忆时使用。"""
    store, namespace = _memory_scope(runtime)
    _validate_page(limit, offset)
    items = await store.asearch(namespace, limit=limit, offset=offset)
    return json.dumps([_entry(item.key, item) for item in items], ensure_ascii=False)


def _delete_memory(key: str, runtime: ToolRuntime[Any, Any]) -> str:
    """用户要求遗忘某条记忆时,按键删除对应的值。"""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    store.delete(namespace, key)
    return f"Cleared memory {key!r}."


async def _adelete_memory(key: str, runtime: ToolRuntime[Any, Any]) -> str:
    """异步按键删除一条记忆，供用户要求遗忘某条记忆时使用。"""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    await store.adelete(namespace, key)
    return f"Cleared memory {key!r}."


class MemoryMiddleware(AgentMiddleware):
    """让模型通过 Agent 的 LangGraph Store 访问按用户隔离的记忆。"""

    # handle_tool_error=True 会捕获工具内的 ToolException,转成错误消息返回给模型,
    # 而不是让整次 Agent 调用中断。
    tools = (
        StructuredTool.from_function(
            _save_memory, _asave_memory, name="save_memory", handle_tool_error=True
        ),
        StructuredTool.from_function(
            _get_memory, _aget_memory, name="get_memory", handle_tool_error=True
        ),
        StructuredTool.from_function(
            _list_memories,
            _alist_memories,
            name="list_memories",
            handle_tool_error=True,
        ),
        StructuredTool.from_function(
            _delete_memory,
            _adelete_memory,
            name="delete_memory",
            handle_tool_error=True,
        ),
    )
