# 渐进式工具发现设计

## 目标

让 Agent 在工具数量较多时按需取得工具定义，降低首轮模型请求携带的工具 schema 数量，同时保留现有宿主注册、工具执行、审批、限额和错误归因行为。

## 范围

本功能只延迟暴露已经注册到 Agent 的工具。工具实现、依赖和执行器仍由宿主提供。目录发现和工具加载是 Agent 中间件能力，适用于直接创建的 LangChain Agent，也适用于 YAML 配置构建的 Agent。

未开启渐进式发现时，Agent 继续把配置中声明的工具全部暴露给模型，现有配置和调用行为保持兼容。

## 设计

### 注册与工具目录

新增 `ToolDiscoveryMiddleware`，构造参数为已注册工具序列。中间件把普通 callable 转换成与 LangGraph `ToolNode` 相同的 `BaseTool` 表示，使用工具实际名称、docstring 描述和参数 schema 构造目录。目录保持注册顺序，名称唯一性沿用现有 Agent 工具解析规则。

中间件固定提供两个模型可调用工具。

- `discover_tools(query)` 按名称和描述的大小写不敏感文本匹配返回工具名称、描述和输入 schema。空白 query 返回全部目录。没有匹配项返回空列表。
- `load_tool(name)` 校验工具存在后返回其名称、描述和输入 schema，并把名称追加到 Agent 状态的 `discovered_tools` 字段。重复加载保持幂等。未知名称返回工具错误消息，不修改状态。

目录摘要写入模型系统提示词，只包含名称和描述，不包含完整参数 schema。模型需要调用 `discover_tools` 或 `load_tool` 后才能获得完整定义。

### 模型请求与执行

中间件的 `wrap_model_call` 和 `awrap_model_call` 从当前状态读取 `discovered_tools`，只保留发现工具、加载工具和已加载真实工具的 schema。已注册真实工具仍在 Agent 的 ToolNode 中，因此它们加载后的执行继续经过现有工具中间件链。

`load_tool` 以 LangGraph `Command` 返回状态更新和对应的 `ToolMessage`。状态字段使用追加 reducer，以支持同一轮多个并行加载调用。每次模型请求重新根据状态计算可见工具，后续轮次和检查点恢复都能继续使用已经加载的工具。

### 配置

`AgentConfig` 新增 `tool_discovery: bool = False`。开启后，装配层把 `ToolDiscoveryMiddleware(definition.tools)` 加入当前 Agent。`discover_tools` 和 `load_tool` 被视为中间件保留名称，配置中的真实工具如果与它们重名则在加载期报 `ConfigError`。顶层 Agent 与 Subagent 各自按自己的配置决定是否启用。

直接使用 `create_agent` 时，调用方可以把 `ToolDiscoveryMiddleware(tools)` 放入 middleware，并继续把同一批工具传给 `create_agent(tools=...)`。

### 交互与错误

发现工具的调用计入现有 `tool_calls` 和 `total_calls` 预算。加载后的真实工具名称继续用于工具审批、MCP 识别、工具错误归因和工具结果裁剪。发现工具自身不属于 MCP。工具目录构建或 schema 读取失败时，在 Agent 构建期抛出带工具名称的 `ValueError` 或 `ConfigError`。

## 测试策略

新增中间件单元与集成测试，验证首轮只暴露发现工具、查询返回匹配 schema、加载后真实工具出现在下一轮、重复和未知加载行为、同步与异步入口、并行加载状态合并，以及 YAML 开关和保留名称校验。现有工具、技能、审批、限额测试套件必须继续通过。

## 验收标准

1. 开启开关后，首个模型请求不包含任何未加载真实工具的 schema。
2. 模型调用发现工具后能获得稳定的名称、描述和输入 schema。
3. 模型调用加载工具后，下一次模型请求可直接调用该真实工具。
4. 已加载工具的调用仍经过现有预算、审批、MCP 和错误处理链路。
5. 关闭开关时现有行为和现有配置文件无需修改即可保持不变。
