"""聊天模型连接设置及纯配置校验。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any
from urllib.parse import urlsplit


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
    provider: str | None = None

    def __post_init__(self) -> None:
        """校验配置字段的取值与相互约束，非法组合抛出 ValueError。

        protocol 与 model 必须非空；api_key 与 api_key_env 互斥且各自
        非空；timeout 必须为有限正数，max_retries 不得为负；base_url
        必须是不含凭据、查询串和片段的 HTTP(S) URL。
        """
        if not self.protocol.strip() or not self.model.strip():
            raise ValueError("protocol and model must be non-empty")
        if self.provider is not None and not self.provider.strip():
            raise ValueError("provider must be non-empty")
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
