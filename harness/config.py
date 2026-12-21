"""加载并校验 Harness 及其 Agent 的 YAML 配置。"""

from pathlib import Path
from string import Formatter
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from yaml.nodes import MappingNode, ScalarNode

from harness._internal.defaults import (
    DEFAULT_DOCKER_IMAGE,
    DEFAULT_DOCKER_MAX_OUTPUT_BYTES,
    DEFAULT_DOCKER_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOKENS_PER_RESULT,
    DEFAULT_MAX_TOTAL_TOKENS,
)
from harness._internal.llm_config import LLMConfig

__all__ = [
    "AgentConfig",
    "ConfigError",
    "GlobalConfig",
    "load_agent_config",
    "load_global_config",
]

type NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]
type Name = Annotated[str, StringConstraints(pattern=r"^\S+$")]
type PositiveInt = Annotated[int, Field(gt=0)]
type PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
type MCPToolAlias = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class ConfigError(ValueError):
    """YAML 配置项或引用无法解析时抛出。"""


class _Settings(BaseModel):
    # 禁止未知字段并开启严格类型,让拼写错误和类型不符在加载期就暴露。
    model_config = ConfigDict(extra="forbid", strict=True)


class ModelConfig(_Settings):
    protocol: Name
    model: NonBlank
    provider: Name | None = None
    base_url: NonBlank | None = None
    api_key_env: Name | None = None
    timeout: PositiveFloat | None = None
    max_retries: Annotated[int, Field(ge=0)] | None = None
    options: dict[str, JsonValue] = Field(default_factory=dict, repr=False)

    def to_llm_config(self) -> LLMConfig:
        """把模型配置转换为构建聊天模型所需的 LLMConfig。"""
        return LLMConfig(
            protocol=self.protocol,
            model=self.model,
            provider=self.provider,
            base_url=self.base_url,
            api_key_env=self.api_key_env,
            timeout=self.timeout,
            max_retries=self.max_retries,
            options=self.options,
        )

    @model_validator(mode="after")
    def validate_connection(self) -> Self:
        """校验模型连接字段的组合是否合法，复用 LLMConfig 的构造校验。"""
        # 借用 LLMConfig 的构造校验,让非法的连接组合在配置加载期就失败。
        self.to_llm_config()
        return self


class NacosEndpointConfig(_Settings):
    enabled: bool = False
    base_url: NonBlank | None = None
    username: NonBlank | None = None
    password_env: Name | None = None
    namespace_id: NonBlank = "public"
    timeout: PositiveFloat = 10.0

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        """校验启用的 Nacos 端点与 base_url 的合法性。

        enabled 时要求 base_url、username 与 password_env 齐备；base_url
        必须是不含凭据、查询串与片段的 HTTP(S) URL，凭据由 username 与
        password_env 单独提供。
        """
        if self.enabled and not (self.base_url and self.username and self.password_env):
            raise ValueError(
                "enabled endpoints require base_url, username and password_env"
            )
        if self.base_url is not None:
            # 凭据通过 username 与 password_env 单独提供,拒绝嵌在 URL 里的形式。
            url = urlsplit(self.base_url)
            if (
                url.scheme not in {"http", "https"}
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
            ):
                raise ValueError(
                    "base_url must be an HTTP(S) URL without credentials, query or fragment"
                )
        return self


class _CloudConfig(_Settings):
    prompt: NacosEndpointConfig = Field(default_factory=NacosEndpointConfig)
    skills: NacosEndpointConfig = Field(default_factory=NacosEndpointConfig)


class _SubagentConfig(_Settings):
    description: NonBlank
    config: NonBlank


class _MCPServerConfig(_Settings):
    discovery_timeout_seconds: PositiveFloat = 10.0
    call_timeout_seconds: PositiveFloat = 30.0


class MCPHTTPConfig(_MCPServerConfig):
    transport: Literal["streamable_http"]
    url: NonBlank
    token_env: Name | None = None

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        """校验 MCP HTTP 服务地址为合法且不含敏感信息的 HTTP(S) URL。

        拒绝嵌凭据、查询串、片段与空白字符的 URL，端口 0 视为无效。
        """
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or any(character.isspace() for character in value)
        ):
            raise ValueError(
                "url must be an HTTP(S) URL without credentials, query or fragment"
            )
        if url.port == 0:
            raise ValueError("url must specify a valid port")
        return value


class MCPStdioConfig(_MCPServerConfig):
    transport: Literal["stdio"]
    command: NonBlank
    args: list[str] = Field(default_factory=list)
    cwd: NonBlank | None = None
    env: dict[Name, Name] = Field(default_factory=dict)


type MCPServerConfig = Annotated[
    MCPHTTPConfig | MCPStdioConfig, Field(discriminator="transport")
]


class MCPToolConfig(_Settings):
    name: Name
    alias: MCPToolAlias


class TelemetryConfig(_Settings):
    endpoint: NonBlank | None = None
    protocol: Literal["http/protobuf"] = "http/protobuf"

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, value: str | None) -> str | None:
        """校验遥测上报 endpoint 为合法的 HTTP(S) URL。

        None 表示未配置，直接放行；其余拒绝嵌凭据、查询串、片段与空白字符，
        端口 0 视为无效。
        """
        if value is None:
            return None
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
            or any(character.isspace() for character in value)
        ):
            raise ValueError(
                "endpoint must be an HTTP(S) URL without credentials, query or fragment"
            )
        if url.port == 0:
            raise ValueError("endpoint must specify a valid port")
        return value


class GlobalConfig(_Settings):
    """定义模型、Nacos 端点、MCP 服务、子 Agent 和观测配置。"""

    models: dict[Name, ModelConfig] = Field(default_factory=dict)
    cloud: _CloudConfig = Field(default_factory=_CloudConfig)
    subagents: dict[Name, _SubagentConfig] = Field(default_factory=dict)
    mcp_servers: dict[MCPToolAlias, MCPServerConfig] = Field(default_factory=dict)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)


class _ResourceVersion(_Settings):
    version: NonBlank | None = None
    label: NonBlank | None = None

    @model_validator(mode="after")
    def validate_selector(self) -> Self:
        """校验资源版本选择：version 与 label 互斥，不可同时指定。"""
        if self.version is not None and self.label is not None:
            raise ValueError("set either version or label")
        return self


class _CloudPrompt(_ResourceVersion):
    key: NonBlank


class _SkillsConfig(_ResourceVersion):
    paths: list[NonBlank] = Field(default_factory=list)
    cloud_names: list[Name] = Field(default_factory=list)


class _SummaryThreshold(_Settings):
    unit: Literal["tokens", "messages"]
    value: PositiveInt

    def as_tuple(self) -> tuple[Literal["tokens", "messages"], int]:
        """返回 (unit, value) 二元组，供 SummarizationMiddleware 直接消费。"""
        return self.unit, self.value


class _SummaryConfig(_Settings):
    model: Name | ModelConfig | None = None
    trigger: _SummaryThreshold
    keep: _SummaryThreshold = Field(
        default_factory=lambda: _SummaryThreshold(unit="messages", value=6)
    )
    prompt: NonBlank | None = None

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, prompt: str | None) -> str | None:
        """校验摘要提示词的占位符：必须包含且仅包含 {messages}。"""
        if prompt is not None:
            # 摘要提示词渲染时只会注入 messages 一个变量,
            # 因此占位符必须存在且恰好只有 {messages}。
            fields = [
                (name, spec, conversion)
                for _, name, spec, conversion in Formatter().parse(prompt)
                if name is not None
            ]
            if not fields or any(field != ("messages", "", None) for field in fields):
                raise ValueError(
                    "summary prompt must include {messages} as its only placeholder"
                )
        return prompt

    @model_validator(mode="after")
    def validate_thresholds(self) -> Self:
        """校验摘要阈值：同一单位下 keep 必须小于 trigger。"""
        if (
            self.trigger.unit == self.keep.unit
            and self.keep.value >= self.trigger.value
        ):
            # keep >= trigger 会导致摘要刚完成就再次触发,陷入循环。
            raise ValueError(
                "keep must be smaller than trigger when both use the same unit"
            )
        return self


class _ToolOutputConfig(_Settings):
    max_tokens_per_result: PositiveInt = DEFAULT_MAX_TOKENS_PER_RESULT
    max_total_tokens: PositiveInt = DEFAULT_MAX_TOTAL_TOKENS


class _ToolHistoryGroup(_Settings):
    tools: Annotated[list[Name], Field(min_length=1)]
    action: Literal["keep", "excerpt", "omit"]
    max_excerpt_bytes: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_excerpt(self) -> Self:
        """校验 max_excerpt_bytes 只能配置在 action 为 excerpt 的分组上。"""
        if self.max_excerpt_bytes is not None and self.action != "excerpt":
            raise ValueError("max_excerpt_bytes requires action: excerpt")
        return self


class _ToolHistoryConfig(_Settings):
    trigger_tokens: PositiveInt
    keep_recent_batches: Annotated[int, Field(ge=0)] = 2
    groups: Annotated[dict[Name, _ToolHistoryGroup], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_unique_tools(self) -> Self:
        """校验各分组引用的工具名互不重复，避免同一工具被多种策略处理。"""
        seen = set()
        for group in self.groups.values():
            for tool in group.tools:
                if tool in seen:
                    raise ValueError(f"tool {tool!r} appears more than once in groups")
                seen.add(tool)
        return self


class _ToolErrorConfig(_Settings):
    """启用工具错误归因。"""


class _ToolApprovalConfig(_Settings):
    tools: list[Name] = Field(default_factory=list)
    mcp: bool = False


class _DockerSandboxConfig(_Settings):
    image: Name = DEFAULT_DOCKER_IMAGE
    timeout_seconds: PositiveInt = DEFAULT_DOCKER_TIMEOUT_SECONDS
    max_output_bytes: PositiveInt = DEFAULT_DOCKER_MAX_OUTPUT_BYTES


type CallCount = Annotated[int, Field(ge=0)]


class CallLimitsConfig(_Settings):
    total_calls: CallCount | None = None
    tool_calls: CallCount | None = None
    mcp_calls: CallCount | None = None
    llm_calls: CallCount | None = None


class AgentConfig(_Settings):
    """Settings for a single Agent, including one referenced as a Subagent."""

    name: Name | None = None
    model: Name | ModelConfig
    system_prompt: NonBlank | None = None
    cloud_prompt: _CloudPrompt | None = None
    summary: _SummaryConfig | None = None
    task_notes: bool = False
    token_estimation: bool = False
    clarification: bool = False
    tool_approval: _ToolApprovalConfig | None = None
    tool_output: _ToolOutputConfig | None = None
    tool_history: _ToolHistoryConfig | None = None
    tool_errors: _ToolErrorConfig | None = None
    call_limits: CallLimitsConfig | None = None
    tools: list[Name] = Field(default_factory=list)
    mcp_tools: list[Name] = Field(default_factory=list)
    mcp: dict[
        MCPToolAlias, Annotated[list[Name | MCPToolConfig], Field(min_length=1)]
    ] = Field(default_factory=dict)
    docker_sandbox: _DockerSandboxConfig = Field(default_factory=_DockerSandboxConfig)
    skills: _SkillsConfig = Field(default_factory=_SkillsConfig)
    subagents: list[Name] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_tools(self) -> Self:
        """校验 tools 与 mcp_tools 各自没有重复别名，重复项显式报错。"""
        # 两个列表与 tools/mcp_tools 的既有语义保持一致:重复项显式报错,
        # 不静默去重,避免配置笔误被悄悄吞掉。
        for field_name in ("tools", "mcp_tools"):
            seen = set()
            for name in getattr(self, field_name):
                if name in seen:
                    raise ValueError(
                        f"{field_name}: tool {name!r} appears more than once"
                    )
                seen.add(name)
        return self


class _ConfigLoader(yaml.SafeLoader):
    # YAML 默认允许非字符串键,且会静默用后值覆盖重复键;
    # 这里改为显式报错,避免配置项被悄悄吞掉。
    def construct_mapping(self, node: MappingNode, deep: bool = False) -> dict:
        """构造映射节点：键必须为字符串，且不允许重复键。

        覆盖 YAML 的默认行为（允许非字符串键、重复键静默用后值覆盖），让
        配置笔误在加载期显式报错。
        """
        keys = set()
        for key_node, _ in node.value:
            if (
                not isinstance(key_node, ScalarNode)
                or key_node.tag != "tag:yaml.org,2002:str"
            ):
                raise ConfigError(
                    f"line {key_node.start_mark.line + 1}: mapping keys must be strings"
                )
            if key_node.value in keys:
                raise ConfigError(
                    f"line {key_node.start_mark.line + 1}: duplicate key {key_node.value!r}"
                )
            keys.add(key_node.value)
        return super().construct_mapping(node, deep=deep)


def _load_config[Settings: _Settings](path: Path, schema: type[Settings]) -> Settings:
    """读取 YAML 文件并按给定 schema 校验，各类错误统一收敛为 ConfigError。

    读取与解析阶段的异常（YAML 语法错误、无法读取、递归过深等）保留行号
    定位后包装；pydantic 校验错误压缩成「字段: 原因」的形式，一次呈现全部
    问题。
    """
    # 读取与解析阶段的各类错误统一收敛为 ConfigError,并尽量保留行号定位。
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_ConfigLoader)
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from None
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark
        location = f" line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"{path}:{location} invalid YAML") from None
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError) as error:
        raise ConfigError(
            f"{path}: unable to read YAML ({type(error).__name__})"
        ) from None
    try:
        return schema.model_validate(data)
    except ValidationError as error:
        # 把 pydantic 的错误列表压缩成"字段:原因"的形式,一次呈现全部问题。
        problems = []
        for issue in error.errors(
            include_input=False, include_url=False, include_context=False
        ):
            field = ".".join(map(str, issue["loc"]))
            problems.append(f"{field}: {issue['msg']}" if field else issue["msg"])
        raise ConfigError(f"{path}: {', '.join(problems)}") from None


def load_global_config(path: str | Path) -> GlobalConfig:
    """读取单个全局 YAML 文件,不会连接任何外部服务。"""
    return _load_config(Path(path), GlobalConfig)


def load_agent_config(path: str | Path) -> AgentConfig:
    """读取单个 Agent 的 YAML 文件,但不会构建对应的 Agent。"""
    return _load_config(Path(path), AgentConfig)
