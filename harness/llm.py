"""根据协议与连接配置构建 LangChain 聊天模型。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from os import getenv
from typing import Any, Protocol
from urllib.parse import urlsplit

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

__all__ = ["ChatModelAdapter", "LLMConfig", "create_chat_model"]

_BUILTIN_PROTOCOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "openai-chat-completions": ("openai", {"use_responses_api": False}),
    "openai-responses": ("openai", {"use_responses_api": True}),
    "anthropic-messages": ("anthropic", {}),
}
# 由 LLMConfig 统一注入的连接字段,禁止通过 options 重复设置,避免两处来源冲突。
_CONNECTION_FIELDS = {
    "model",
    "model_name",
    "api_key",
    "api_key_env",
    "base_url",
    "timeout",
    "max_retries",
}
_BUILTIN_RESERVED_OPTIONS = {
    "model_provider",
    "configurable_fields",
    "config_prefix",
    "client",
    "async_client",
    "root_client",
    "root_async_client",
}
# 各提供商的旧式参数别名同样按连接字段保护,防止借别名绕过上面的限制。
_PROVIDER_CONNECTION_ALIASES = {
    "openai": {"openai_api_key", "openai_api_base", "request_timeout"},
    "anthropic": {"anthropic_api_key", "anthropic_api_url", "default_request_timeout"},
}


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """选择聊天 API 协议,并携带其连接与模型设置。"""

    protocol: str
    model: str
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str | None = None
    timeout: float | None = None
    max_retries: int | None = None
    options: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not self.protocol.strip() or not self.model.strip():
            raise ValueError("protocol and model must be non-empty")
        if self.api_key is not None and self.api_key_env is not None:
            raise ValueError("Use only one of api_key and api_key_env")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("api_key must be non-empty")
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise ValueError("api_key_env must be non-empty")
        if self.timeout is not None and (
            not isfinite(self.timeout) or self.timeout <= 0
        ):
            raise ValueError("timeout must be a finite positive number")
        if self.max_retries is not None and self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.base_url is not None:
            url = urlsplit(self.base_url)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "base_url must be an HTTP(S) URL without credentials, query, or fragment"
                )


class ChatModelAdapter(Protocol):
    """根据给定的模型 ID 与已解析的选项构建聊天模型。"""

    def __call__(self, *, model: str, **options: Any) -> BaseChatModel: ...


def create_chat_model(
    config: LLMConfig,
    *,
    adapters: Mapping[str, ChatModelAdapter] | None = None,
) -> BaseChatModel:
    """按显式指定的协议构建聊天模型,不会实际请求其 API。"""
    adapters = adapters or {}
    builtin = _BUILTIN_PROTOCOLS.get(config.protocol)
    adapter = adapters.get(config.protocol)
    if builtin is None and adapter is None:
        supported = ", ".join(sorted(_BUILTIN_PROTOCOLS.keys() | adapters.keys()))
        raise ValueError(
            f"Unknown LLM protocol {config.protocol!r}. Supported: {supported}"
        )

    options = dict(config.options)
    reserved = _CONNECTION_FIELDS
    if builtin is not None:
        provider, protocol_options = builtin
        # 内置协议还要保护 init_chat_model 的控制参数与协议开关,
        # 防止 options 覆盖连接配置或改变协议行为。
        reserved = (
            reserved
            | _BUILTIN_RESERVED_OPTIONS
            | _PROVIDER_CONNECTION_ALIASES[provider]
            | protocol_options.keys()
        )
    if conflicts := options.keys() & reserved:
        raise ValueError(f"LLM options cannot set: {', '.join(sorted(conflicts))}")

    api_key = config.api_key
    if config.api_key_env is not None:
        api_key = getenv(config.api_key_env)
        # 环境变量缺失或值为空白都视为未提供凭据。
        if not api_key or not api_key.strip():
            raise ValueError(
                f"LLM credential environment variable {config.api_key_env!r} is unset or empty"
            )

    options.update(
        (name, value)
        for name, value in (
            ("base_url", config.base_url),
            ("api_key", api_key),
            ("timeout", config.timeout),
            ("max_retries", config.max_retries),
        )
        if value is not None
    )
    if builtin is not None:
        return init_chat_model(
            config.model, model_provider=provider, **protocol_options, **options
        )

    assert adapter is not None
    model = adapter(model=config.model, **options)
    if not isinstance(model, BaseChatModel):
        raise TypeError(
            f"LLM adapter for {config.protocol!r} must return a BaseChatModel"
        )
    return model
