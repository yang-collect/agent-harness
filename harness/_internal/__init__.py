"""Agent harness 各组件共享的内部工具。"""

# 经 LangChain metadata 传递的键:前者在运行配置中标记一次子 Agent 运行,
# 后者在委托 Tool 上声明其可用的 Subagent 角色,供回调层归因用量与作用域。
SUBAGENT_RUN_METADATA_KEY = "agent_harness.subagent_run"
SUBAGENT_TOOL_METADATA_KEY = "agent_harness.subagent_roles"

# 模型工厂通过模型自身的 LangChain metadata 提供配置身份。
MODEL_NAME_METADATA_KEY = "agent_harness.model_name"
MODEL_PROVIDER_METADATA_KEY = "agent_harness.model_provider"
