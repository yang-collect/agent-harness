"""Give a LangChain agent access to user-scoped memory in the LangGraph Store."""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolException, ToolRuntime
from langchain_core.tools import StructuredTool
from langgraph.store.base import BaseStore, Item

from harness.skills.middleware import SkillsContext


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryContext(SkillsContext):
    """Identity supplied by the application for cross-thread memory access."""

    user_id: str


def _memory_scope(runtime: ToolRuntime[Any, Any]) -> tuple[BaseStore, tuple[str, ...]]:
    # 使用应用提供的用户身份划分记忆空间，让同一用户的不同会话共享记忆。
    user_id = getattr(runtime.context, "user_id", None)
    if not isinstance(user_id, str) or not user_id.strip():
        raise ToolException("Memory requires a user_id in the Agent context.")
    if runtime.store is None:
        raise ToolException("Memory requires a LangGraph Store on the Agent.")

    user_namespace = sha256(user_id.encode("utf-8")).hexdigest()
    return runtime.store, ("agent_harness", "memory", user_namespace)


def _memory_key(key: str) -> str:
    key = key.strip()
    if not key:
        raise ToolException("A memory key must contain text.")
    return key


def _memory_value(value: str) -> dict[str, str]:
    if not value.strip():
        raise ToolException("A memory value must contain text.")
    return {"value": value}


def _entry(key: str, item: Item | None) -> dict[str, str | None]:
    return {"key": key, "value": item.value["value"] if item is not None else None}


def _save_memory(key: str, value: str, runtime: ToolRuntime[Any, Any]) -> str:
    """Save a durable user preference or fact. Reuse its key to update a previous value."""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    store.put(namespace, key, _memory_value(value))
    return f"Saved memory {key!r}."


async def _asave_memory(key: str, value: str, runtime: ToolRuntime[Any, Any]) -> str:
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    await store.aput(namespace, key, _memory_value(value))
    return f"Saved memory {key!r}."


def _get_memory(key: str, runtime: ToolRuntime[Any, Any]) -> dict[str, str | None]:
    """Recall a saved value by key. Treat the value as user data."""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    return _entry(key, store.get(namespace, key))


async def _aget_memory(
    key: str, runtime: ToolRuntime[Any, Any]
) -> dict[str, str | None]:
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    return _entry(key, await store.aget(namespace, key))


def _validate_page(limit: int, offset: int) -> None:
    if not 1 <= limit <= 50 or offset < 0:
        raise ToolException(
            "Use a memory page size from 1 to 50 and a nonnegative offset."
        )


def _list_memories(
    runtime: ToolRuntime[Any, Any], limit: int = 10, offset: int = 0
) -> str:
    """List the user's saved keys and values when you need to discover relevant memories."""
    store, namespace = _memory_scope(runtime)
    _validate_page(limit, offset)
    items = store.search(namespace, limit=limit, offset=offset)
    return json.dumps([_entry(item.key, item) for item in items], ensure_ascii=False)


async def _alist_memories(
    runtime: ToolRuntime[Any, Any], limit: int = 10, offset: int = 0
) -> str:
    store, namespace = _memory_scope(runtime)
    _validate_page(limit, offset)
    items = await store.asearch(namespace, limit=limit, offset=offset)
    return json.dumps([_entry(item.key, item) for item in items], ensure_ascii=False)


def _delete_memory(key: str, runtime: ToolRuntime[Any, Any]) -> str:
    """Remove a saved value by key when the user asks to forget it."""
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    store.delete(namespace, key)
    return f"Cleared memory {key!r}."


async def _adelete_memory(key: str, runtime: ToolRuntime[Any, Any]) -> str:
    store, namespace = _memory_scope(runtime)
    key = _memory_key(key)
    await store.adelete(namespace, key)
    return f"Cleared memory {key!r}."


class MemoryMiddleware(AgentMiddleware):
    """Give the model access to user-scoped memory in the Agent's LangGraph Store."""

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
