"""tool_registry 纯函数的冲突矩阵与身份绑定单元测试。

此前的冲突行为散落在三个集成测试文件里,这里按模块直接钉住:
别名/可见名/来源三元组、各类冲突报错,以及 bind_tools 的 metadata 副本语义。
"""

import json
from pathlib import Path
from unittest import TestCase

from langchain.tools import tool

from harness._internal import (
    MCP_SERVER_METADATA_KEY,
    MCP_TOOL_METADATA_KEY,
    TOOL_SOURCE_MCP,
    TOOL_SOURCE_METADATA_KEY,
    TOOL_SOURCE_TOOL,
)
from harness.agents.tool_registry import ToolRegistration, bind_tools, resolve_tools
from harness.config import AgentConfig, ConfigError, GlobalConfig, MCPToolConfig
from harness.mcp import MCPToolReference

PATH = Path("roles/writer.yaml")


def _settings() -> GlobalConfig:
    # resolve_tools 只在解析 MCP 引用时间接触 settings;非 MCP 用例用空壳即可。
    return GlobalConfig.model_construct()


def _config(**overrides) -> AgentConfig:
    fields = {"model": "main", "tools": ["demo"], "mcp": {}}
    fields.update(overrides)
    return AgentConfig.model_construct(**fields)


@tool
def heading(markdown: str) -> str:
    """Return the first heading."""
    return markdown.splitlines()[0]


@tool
def remote(query: str) -> str:
    """Search a remote corpus."""
    return query


class ResolveToolsTests(TestCase):
    def test_local_tools_get_name_and_tool_source(self):
        registrations = resolve_tools(_config(tools=["demo"]), _settings(), {"demo": heading}, PATH, ())
        self.assertEqual(
            registrations["demo"],
            ToolRegistration("demo", "heading", TOOL_SOURCE_TOOL, heading),
        )

    def test_mcp_tools_alias_marks_source_and_requires_membership(self):
        # mcp_tools 标记的是本地工具映射里已存在的别名,把它归为 MCP 来源。
        registrations = resolve_tools(
            _config(tools=["demo", "docs"], mcp_tools=["docs"]),
            _settings(),
            {"demo": heading, "docs": remote},
            PATH,
            (),
        )
        self.assertEqual(registrations["docs"].source, TOOL_SOURCE_MCP)

        with self.assertRaisesRegex(ConfigError, "inactive tool aliases"):
            resolve_tools(
                _config(tools=["demo"], mcp_tools=["missing"]),
                _settings(),
                {"demo": heading},
                PATH,
                (),
            )

    def test_unknown_alias_is_rejected(self):
        with self.assertRaisesRegex(ConfigError, "unknown tool 'missing'"):
            resolve_tools(
                _config(tools=["missing"]), _settings(), {"demo": heading}, PATH, ()
            )

    def test_invalid_registered_tool_is_rejected_at_resolve_time(self):
        # 不可调用对象在解析期报错,而不是等到 MCP 连接后的绑定期。
        with self.assertRaisesRegex(ConfigError, "invalid registered tool"):
            resolve_tools(
                _config(), _settings(), {"demo": 42}, PATH, ()
            )
        # 名字为空的可调用同样拒绝。
        def _empty() -> str:
            return ""

        _empty.__name__ = ""
        with self.assertRaisesRegex(ConfigError, "invalid registered tool"):
            resolve_tools(_config(), _settings(), {"demo": _empty}, PATH, ())

    def test_duplicate_visible_names_report_the_first_alias(self):
        @tool
        def other() -> str:
            """Other tool."""

        # 两个别名指向同一底层工具,可见名必然冲突。
        tools = {"first": heading, "second": heading}
        with self.assertRaisesRegex(
            ConfigError,
            "tool name 'heading' is already used by alias 'first'",
        ):
            resolve_tools(
                _config(tools=["first", "second"]), _settings(), tools, PATH, ()
            )

    def test_reserved_injected_names_conflict_with_clear_origin(self):
        with self.assertRaisesRegex(
            ConfigError,
            "already used by a middleware-reserved tool name",
        ):
            resolve_tools(
                _config(tools=["demo"]),
                _settings(),
                {"demo": heading},
                PATH,
                {"heading"},
            )

    def test_mcp_alias_conflicts_carry_the_server_name(self):
        # config.mcp 里显式别名与本地工具的可见名冲突时,报错须带服务器上下文。
        settings = GlobalConfig.model_construct(mcp_servers={"docs": object()})
        config = _config(
            tools=["demo"],
            mcp={"docs": [MCPToolConfig(name="search", alias="heading")]},
        )
        with self.assertRaisesRegex(ConfigError, "mcp.docs: duplicate tool alias"):
            resolve_tools(config, settings, {"demo": heading}, PATH, ())


class BindToolsTests(TestCase):
    def test_callable_binding_is_converted_and_stamped(self):
        registrations = {
            "demo": ToolRegistration("demo", "heading", TOOL_SOURCE_TOOL, heading)
        }
        (bound,) = bind_tools(registrations, {}, PATH)
        self.assertEqual(bound.name, "heading")
        self.assertEqual(bound.metadata[TOOL_SOURCE_METADATA_KEY], TOOL_SOURCE_TOOL)

    def test_metadata_is_copied_and_original_tool_is_not_mutated(self):
        original = heading.model_copy(update={"metadata": {"existing": 1}})
        registrations = {
            "demo": ToolRegistration("demo", "heading", TOOL_SOURCE_TOOL, original)
        }
        (bound,) = bind_tools(registrations, {}, PATH)
        self.assertEqual(bound.metadata["existing"], 1)
        self.assertEqual(bound.metadata[TOOL_SOURCE_METADATA_KEY], TOOL_SOURCE_TOOL)
        # 原工具的 metadata 不被原地修改。
        self.assertEqual(original.metadata, {"existing": 1})

    def test_mcp_reference_gets_route_metadata_and_local_tools_strip_stale_keys(self):
        reference = MCPToolReference(server="docs", name="search", alias="docs__search")
        native = {reference: remote.model_copy(update={"metadata": None})}
        registrations = {
            "demo": ToolRegistration("demo", "heading", TOOL_SOURCE_TOOL, heading),
            "docs__search": ToolRegistration(
                "docs__search", "remote", TOOL_SOURCE_MCP, reference
            ),
        }
        bound = {item.name: item for item in bind_tools(registrations, native, PATH)}
        self.assertEqual(
            bound["remote"].metadata,
            {
                TOOL_SOURCE_METADATA_KEY: TOOL_SOURCE_MCP,
                MCP_SERVER_METADATA_KEY: "docs",
                MCP_TOOL_METADATA_KEY: "search",
            },
        )
        # 本地工具不残留 MCP 元数据键。
        self.assertNotIn(MCP_SERVER_METADATA_KEY, bound["heading"].metadata)

    def test_unconvertible_callable_is_rejected_with_alias_context(self):
        # 既非 BaseTool 也无法被 @tool 转换的绑定,报错须带别名定位。
        registrations = {
            "demo": ToolRegistration("demo", "broken", TOOL_SOURCE_TOOL, object())
        }
        with self.assertRaisesRegex(ConfigError, "'demo'"):
            bind_tools(registrations, {}, PATH)

    def test_bound_tools_serialize_for_model_binding(self):
        registrations = {
            "demo": ToolRegistration("demo", "heading", TOOL_SOURCE_TOOL, heading)
        }
        (bound,) = bind_tools(registrations, {}, PATH)
        # metadata 必须可 JSON 序列化,模型绑定期会原样透传。
        json.dumps(bound.metadata)
