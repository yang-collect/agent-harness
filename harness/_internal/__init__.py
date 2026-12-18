"""Agent harness 各组件共享的内部工具。"""

from typing import Literal

# 经 LangChain metadata 传递的键:前者在运行配置中标记一次子 Agent 运行,
# 后者在委托 Tool 上声明其可用的 Subagent 角色,供回调层归因用量与作用域。
SUBAGENT_RUN_METADATA_KEY = "agent_harness.subagent_run"
SUBAGENT_TOOL_METADATA_KEY = "agent_harness.subagent_roles"

# 工具对象在回调与错误归因之间共享的身份字段。
TOOL_SOURCE_METADATA_KEY = "harness.tool.source"
MCP_SERVER_METADATA_KEY = "harness.mcp.server"
MCP_TOOL_METADATA_KEY = "harness.mcp.tool"

# 工具来源的值域:写入方(tool_registry/subagents)与读取方(telemetry)共用,
# 拼写漂移只会表现为运行期归因错误,因此常量与 Literal 类型一并收敛在此。
TOOL_SOURCE_TOOL = "tool"
TOOL_SOURCE_MCP = "mcp"
TOOL_SOURCE_SUBAGENT = "subagent"
ToolSource = Literal["tool", "mcp", "subagent"]

# LangChain 回调元数据中的执行者名称与触发来源(值域见 LC_SOURCE_*)。
LC_AGENT_NAME_METADATA_KEY = "lc_agent_name"
LC_SOURCE_METADATA_KEY = "lc_source"
LC_SOURCE_SUMMARIZATION = "summarization"

# 可运行配置(configurable)中标记当前轮次与请求 ID,遥测与会话层共用。
TURN_ID_CONFIG_KEY = "harness_turn_id"
REQUEST_ID_CONFIG_KEY = "harness_request_id"

# 模型工厂通过模型自身的 LangChain metadata 提供配置身份。
MODEL_NAME_METADATA_KEY = "agent_harness.model_name"
MODEL_PROVIDER_METADATA_KEY = "agent_harness.model_provider"
