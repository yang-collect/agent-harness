# Harness 可观测性与日志设计 v1

本文描述目标字段和后续扩展。当前工作台的接入、会话验证和已落地的采集范围见 [本地观测说明](../deploy/observability/README.md)。

## 目标与数据流

给定 `thread_id` 能找到会话的历次执行，给定 `run_id` 能打开一次执行并逐步核对用户请求、模型实际输入输出、工具实际执行结果和最终回复。审批或澄清后，可以找到挂起前与恢复后的数据。工具结果发生改写时，可以定位是工具本身、Harness 中间件还是下一次模型调用引入了问题。

应用启动时由宿主配置 OpenTelemetry SDK。直连模式下，工作台使用 Langfuse 项目密钥，通过 OTLP/HTTP 向 Langfuse 发送 trace。Collector 模式下，工作台使用全局 YAML 的 `telemetry` 配置发送 trace 和结构化日志，部署时可用 `OTEL_EXPORTER_OTLP_*` 覆盖。Collector 将 trace 转发到 Langfuse，日志可接入宿主的日志后端。当前本地 Collector 的日志和指标管道使用 `debug` exporter。本地端到端验收可用合成数据临时检查详细记录，或接入测试日志后端。[Collector 配置](../deploy/observability/otel-collector.yaml) · [Langfuse 支持的信号](https://langfuse.com/faq/all/opentelemetry-logs-metrics-span-links)

```mermaid
flowchart LR
    A[Harness 插桩] -->|直连模式的 OTLP traces| L[Langfuse]
    A -->|Collector 模式的 OTLP traces 和 logs| C[OTel Collector]
    C -->|traces| L[Langfuse]
    C -->|logs| O[应用日志后端]
    A -->|大载荷| P[受控对象存储]
    L -. payload ref .-> P
    O -. payload ref .-> P
```

Langfuse 的 observation 保存各步骤的结构化输入、输出、耗时和用量。OTel LogRecord 保存可搜索的操作事件、关联 ID、结果和可选载荷引用。两边复用同一套执行上下文。宿主已有 HTTP trace 时，本方案仍为每次顶层执行建立独立 Agent trace，有上游上下文时记录 OTel Span Link，并保留 `harness.request.id` 便于检索。Langfuse 的恢复关联通过会话和业务 ID 查询。[Langfuse Span Links 支持](https://langfuse.com/faq/all/opentelemetry-logs-metrics-span-links)

## 关联字段

| 字段 | 类型 | 来源与适用范围 |
| --- | --- | --- |
| `harness.thread.id` | string | 取 `RunnableConfig.configurable.thread_id`。有会话时，全程继承同一值，覆盖模型、工具、子 Agent 和恢复。无会话的独立调用省略。 |
| `harness.run.id` | string | 每次顶层 `invoke`、`ainvoke`、`stream` 或 `astream` 执行分配一个 UUID。一次恢复或重新提交产生一个新值。子 Agent 继承该值。 |
| `harness.turn.id` | string | 一轮逻辑请求的 ID，首段执行分配。宿主将它与待恢复的中断一起持久化，恢复时传回。下一轮用户请求分配新值。 |
| `harness.interrupt.id` | string | LangGraph 的中断 ID，出现在中断、审批决定及恢复事件中。多中断时逐项记录。 |
| `harness.request.id` | string | 可选。宿主的 HTTP 请求或任务 ID，同一段执行内继承。 |
| `harness.agent.name` | string | 当前 Agent 的配置名。子 Agent 使用自己的名称，同时继承顶层关联字段。 |
| `langchain.run_id`、`langchain.parent_run_id` | string | 框架回调提供时记录。用于建立模型、工具、子图与框架节点的关系，并关联现有用量记录。 |
| `gen_ai.tool.call.id` | string | 模型返回的工具调用 ID。关联调用意图、工具执行、变换事件以及后续模型输入中的 `ToolMessage`。工具重复执行时各有独立 span。 |
| `trace_id`、`span_id`、`trace_flags` | OTel 原生字段 | 由 SDK 从当前 span 上下文填入 LogRecord。闭包或回调跨执行线程时显式传递正确的 span 上下文。 |

每个 Harness span 写入 `harness.run.id`、`harness.turn.id`、有值时的 `harness.thread.id` 及当前 Agent 名称。属于该执行的 LogRecord 使用同样的属性。构建 Agent、加载 Nacos 资源等发生在执行外的事件使用构建上下文，宿主在请求内触发构建且已有执行上下文时可继承关联字段。[Agent 构建位置](../harness/agents/configured.py#L62)

Langfuse 侧用 `langfuse.session.id` 映射线程，在每个相关 span 同时写入 `langfuse.trace.metadata.thread_id`、`langfuse.trace.metadata.run_id` 和 `langfuse.trace.metadata.turn_id`。有身份维度时，在受控项目写入宿主提供的内部用户 ID `langfuse.user.id`。逐步骤查询字段用 `langfuse.observation.metadata.*`，首批映射 `agent_name`、`outcome`、`purpose`、`tool_call_id`、`interrupt_id`。这些属性从本地执行上下文复制，跨服务调用仍按现有传播配置处理。`run_id`、`thread_id`、`tool_call_id` 等高基数字段用于 trace 和日志检索。[Langfuse v4 属性传播与筛选](https://langfuse.com/integrations/native/opentelemetry#propagating-attributes)

## Span 树与插桩位置

```text
harness.agent.run                         agent
├── gen_ai.chat                           generation
├── harness.tool.call                     tool            load_skill
├── harness.tool.call                     tool            delegate
│   └── harness.agent.delegate            agent
│       ├── gen_ai.chat                   generation
│       └── harness.tool.call             tool
└── gen_ai.chat                           generation      下一次模型调用
```

Span 名固定，模型名、工具名、子 Agent 名放属性。设置 `langfuse.observation.type`，控制 Langfuse 如何展示每一步。摘要模型与工具内通过 LangChain 调用的模型同样生成 `generation`。初版为有排查价值的执行边界建 span，框架内部节点可仅用于解析父子关系。[Langfuse Observation 映射](https://langfuse.com/integrations/native/opentelemetry#observation-level-attributes)

### Agent 执行与恢复

- 在 `open_agent` 返回的图执行入口建立执行上下文，沿用现有 `_LimitedAgentGraph` 的 `stream` 和 `astream` 汇合方式。没有配置调用限额时也接入同一个执行入口。保留原图、传入的回调和 checkpointer 行为，防止 `invoke` 底层进入 `stream` 时重复建立根 span。[Agent 入口](../harness/agents/configured.py#L62) · [限额入口](../harness/limits.py#L69)
- 根 observation 的 `input` 采集本次提交的消息增量。恢复时采集被提交的 `Command.resume` 内容和中断 ID。`output` 记录本段最终返回的助手消息、结构化响应、实际暴露的中断或终止错误。完整上下文可以在各次模型调用查看。
- 以 LangGraph 的实际中断信号判定 `interrupted`。顶层正常返回也可能带中断，需同时覆盖调用返回值和流式生命周期。为 stream 建适配测试，确保只订阅消息或自定义事件的调用也能观测中断，且保留对外的 stream mode、输出形状与顺序。流上下文只在推进迭代器时激活，迭代完成、关闭或取消时归档，避免调用方处理 chunk 时继承内部 span。
- 挂起时结束当前 trace。恢复沿用 `thread_id`、`turn_id`，创建新的 `run_id` 和 trace。承接记录包含本次处理的 `interrupt.id`。审批决定在决策被校验并接受之后记录，恢复请求和实际决定分别记录。拒绝发生在审批中间件，覆盖没有工具执行 span 的路径。[工具审批](../harness/middleware/tool_approval.py) · [澄清工具](../harness/middleware/clarification.py)
- 每次执行使用独立的回调状态。并行分支按 `langchain.run_id` 和 `langchain.parent_run_id` 寻找最近的已插桩祖先，工具调度与子 Agent 委派可显式交接上下文。回调结束和执行出口按相同 ID 幂等收尾，遗漏结束回调的步骤归档为 `cancelled` 或 `incomplete`。[现有回调结束逻辑](../harness/usage.py#L89) · [子 Agent 委派](../harness/agents/subagents.py#L90)

### LLM 调用

在 `on_chat_model_start` 采集实际传给 LangChain 模型的角色化消息。保留最终系统指令、聊天历史、摘要、Skill 注入后的文本、工具结果及其 ID。采集回调暴露的绑定工具 schema、`tool_choice`、响应 schema 和允许记录的模型参数，适配器没有在回调中提供的字段标明来源或缺失。供应商 SDK 的实际 HTTP 请求与内部重试属于适配器边界，有网关排查需求时通过供应商请求 ID 或独立 HTTP 客户端 span 关联。[现有模型回调](../harness/usage.py#L146) · [Skill 注入位置](../harness/skills/middleware.py#L116)

在 `on_llm_end` 记录响应文本、结构化内容、模型发出的工具名称、参数、ID、结束原因和供应商请求 ID（适配器提供时）。Agent 层对响应做结构化解析、校验或修正时额外记处理结果及关联的模型 `run_id`，使模型原始输出与 Agent 接受的值都可检查。流式响应聚合后保存一次，错误或取消时保留已收到的片段并标记 `partial=true`。有流式片段时，可记录首个生成片段的时间。[用量与流式回调](../harness/usage.py#L173)

| 字段 | 来源与约束 |
| --- | --- |
| `gen_ai.operation.name`、`gen_ai.provider.name` | 普通聊天操作使用 `chat`。供应商优先取模型 YAML 的 `provider`，未配置时使用 LangChain 回调中的标识。Langfuse 也会在模型调用的 metadata 中保存 `provider`。 |
| `gen_ai.request.model`、`gen_ai.response.model` | 请求模型优先取 LangChain 回调中的实际请求模型名，缺失时取模型 YAML 的 `model`。响应模型记录供应商返回的值。Langfuse 使用请求模型名匹配价格，请求模型缺失时使用响应模型名。 |
| `gen_ai.response.finish_reasons` | 已知时记录供应商结束原因。 |
| `gen_ai.usage.input_tokens`、`gen_ai.usage.output_tokens` | 复用 `TokenUsageCallbackHandler` 已归档的实际用量。流式合并一次，缺失时省略。 |
| `harness.llm.purpose`、`harness.llm.caller` | 沿用 `chat`、`summarization` 和 `agent`、`tool` 的分类。 |
| `harness.llm.cache_hit`、`harness.llm.estimated_input_tokens` | 区分 LangChain 本地响应缓存与供应商 prompt cache。估算单列，不参与实际用量汇总。 |
| `langfuse.observation.usage_details` | 需要缓存、推理 token 明细时，由同一条用量记录映射成 JSON。映射时核对包含关系，避免将输入输出中已有的明细重复计费。 |
| `langfuse.observation.model.parameters`、`langfuse.observation.completion_start_time` | 前者为允许记录的参数 JSON，后者为实际观察到首个生成片段时的 ISO 8601 时间。 |

模型启动被预算拒绝时，按 `langchain.run_id` 记录一次 `harness.limit.blocked`，包含限额维度和配置值。若回调已建立步骤 span，该 span 标记为 `blocked` 和 `harness.executed=false`，以普通 observation 上报。其余拦截事件写入根 span。根 span 和结束日志的 `harness.model_calls` 只统计已获准执行的模型调用。实际调用的 token 用量仍按 `langchain.run_id` 归档一次。 [模型预算](../harness/limits.py) · [Langfuse 用量映射](https://langfuse.com/integrations/native/opentelemetry#observation-level-attributes)

### 工具调用与数据变换

| 阶段 | 证据与采集位置 |
| --- | --- |
| 模型提出调用 | 模型 output 保留 `tool_calls`。工具调度外层记录 `tool_call_id`、工具名、来源和模型提出的参数。 |
| 实际执行 | 在已放行的工具执行边界记录经校验和转换后交给工具函数的参数。只记录业务参数，框架注入的 runtime、store、认证上下文保持在进程内。工具回调拿到的输入若仍处于校验前，保留为调度参数。工具内部转换参数或构造 MCP 请求时，在本地工具函数入口或 MCP 适配器出口采集实际参数，并标记采集阶段。无法观察实际参数时省略 `executed_arguments` 并记缺失原因。 |
| 执行返回 | 在错误归因改写前保存工具返回值或脱敏异常详情。LangGraph 已包装成 `ToolMessage` 或 `Command` 时标记 `tool_node` 来源。若要观察包装前的 SDK 响应、函数返回值或异常，由本地工具或 MCP 适配器提供执行边界。保留错误类型、异常因果链和可用的上游请求 ID。 |
| 调度返回 | 在外层读取最终 `ToolMessage` 或 `Command.update.messages`、工具错误分类及限额元数据。`ToolMessage.artifact` 按载荷规则处理。预算拦截、未知工具、参数校验失败和审批拒绝标记 `executed=false`。工具报告失败但本身已执行时，标记 `executed=true` 并保留结果。 |
| 模型读到结果 | 在 `ToolOutputMiddleware.before_model` 和 `abefore_model` 的共同实现中记录被改变的结果，用 `tool_call_id` 标识。事件带裁剪原因、前后内容或引用、字节数和配置限额。下一次 LLM input 里能看到最终内容，包括空字符串和摘要替换后的上下文。 |

工具 span 的 `input` 和 `output` 保持结构化。参数值改变时保留 `requested_arguments` 和 `executed_arguments`。返回值改变时保留 `execution_result` 或 `execution_error`，以及 `agent_result`。值相同可复用记录。可用 `gen_ai.tool.name`、`gen_ai.tool.call.id`、`harness.tool.source`（`tool`、`mcp`、`subagent`）、`harness.executed` 检索。遥测从角色绑定的工具元数据读取来源，直接在 Python 中构造的普通工具默认使用 `tool`。原生 MCP 调用另外记录 `harness.mcp.server` 和 `harness.mcp.tool`，对应服务别名和远端工具名。 [工具错误归因](../harness/middleware/tool_errors.py#L33) · [工具限额](../harness/limits.py#L113) · [工具结果裁剪](../harness/middleware/tool_output.py#L43)

## OTel 日志字段

Resource 使用 `service.name`（默认 `agent-harness`）、`service.version` 和 `deployment.environment.name`。LogRecord 的时间、严重级别、事件名、trace ID 和 span ID 使用 OTel 原生字段。`body` 是固定短句。属性复用关联字段，并按事件增加 `harness.outcome`、`harness.reason`、`harness.duration_ms`、`error.type`、工具调用 ID、审批决定、限额或载荷引用。需要时用幂等事件 ID 处理 exporter 重试或运行期重放。Span 和日志的严重级别可以独立查询。[OTel Logs Data Model](https://opentelemetry.io/docs/specs/otel/logs/data-model/)

| `event_name` | 默认级别 | 专用字段与触发条件 |
| --- | --- | --- |
| `harness.run.finished` | INFO，执行失败为 ERROR | `harness.outcome`、`harness.duration_ms`，可用时加模型调用次数、工具调用次数和用量总计。每段执行发一次。 |
| `harness.interrupt.raised` | INFO | 中断 ID、类型与可用的工具调用 ID。由实际图中断触发。 |
| `harness.interrupt.resumed` | INFO | 本次恢复处理的中断 ID 与类型。与同轮挂起事件匹配。 |
| `harness.approval.decided` | INFO | 中断 ID、工具调用 ID、`harness.approval.decision`（`approve`、`reject`）。决定被接受后发出。**规划中：当前版本尚未实现。** |
| `harness.limit.blocked` | WARN | `harness.limit.dimension`、`harness.limit.value`、模型的 `langchain.run_id` 或工具调用 ID 与工具名。按实际拦截记录。 |
| `harness.tool.output_changed` | INFO | 工具调用 ID、裁剪原因、裁剪前后大小和可用的载荷引用。改写内容也随当前 Agent span 的事件保存。 |
| `harness.step.failed` | WARN，终止级错误为 ERROR | `harness.step.kind`、`error.type`、`harness.reason`、相关载荷引用。日常成功步骤的详细记录在各自 span。 |
| `harness.telemetry.capture_failed` | WARN | 采集阶段、失败类型、受影响的 `run_id` 或 span ID。内部错误限频记录。 |

`harness.outcome` 使用 `ok`、`error`、`cancelled`、`interrupted`、`blocked`、`rejected`、`incomplete`。实际执行故障设置 OTel Span `ERROR`，正常挂起、审批拒绝、策略限额和主动取消通过 outcome 表达。工具执行失败后 Agent 可以继续，根 span 由整段执行的终止状态决定。耗时优先读 span 起止时间，结束日志的耗时用毫秒。中断等待时间按挂起及恢复事件时间计算。**注意：`rejected` 规划中，当前版本无写入方。**

```json
{
  "event_name": "harness.tool.output_changed",
  "severity_text": "INFO",
  "body": "Tool result trimmed before model call",
  "trace_id": "13c6e1b949364a32970b3c18d30fa205",
  "span_id": "4f449df60e73cc21",
  "attributes": {
    "harness.thread.id": "thread-42",
    "harness.run.id": "0bf9a039-dc94-4801-9efc-6b2e6163a17a",
    "harness.turn.id": "turn-17",
    "harness.agent.name": "writer",
    "gen_ai.tool.call.id": "call_739",
    "harness.reason": "total_tool_output_budget",
    "harness.payload.before.size_bytes": 48000,
    "harness.payload.before.ref": "payload_8a24c4",
    "harness.payload.after.size_bytes": 0
  }
}
```

## 载荷与留存

- 开启 Harness 插桩后，Agent、LLM 和工具的结构化输入输出默认采集。内容先按宿主项目策略脱敏，再写 `langfuse.observation.input` 和 `langfuse.observation.output`。保留消息角色、内容块结构和工具关联 ID。已知凭据字段、认证头等在序列化出口移除，敏感业务字段由工具和部署配置提供脱敏规则。需要限制整个项目内容时由宿主配置仅留元数据，记录 `omitted` 和原因。
- v1 默认单字段内联上限为 16 KiB，按 UTF-8 序列化后的大小计算。超限时保存有界预览并把脱敏后的完整载荷写入宿主管理的受控对象存储。二进制和附件保存为受控引用及内容类型，Langfuse observation 和日志使用不带凭据的 `ref`。存储身份、访问控制、加密、保留期由部署配置。生产启用默认内容采集时，为超限载荷配置对象存储，并校验 Langfuse 与载荷保留期满足同一排障窗口。**注意：外存（受控对象存储与 `ref` 引用）为规划项，当前版本超限载荷以 `truncated` 状态内联有界预览。**
- 载荷按 `input`、`output`、`before`、`after` 记录 `harness.payload.<part>.status`、可用时的 `size_bytes`、`ref` 和 `reason`。`size_bytes` 是脱敏后、预览截断前的大小，纯文本按 UTF-8 字节数计，结构化内容按序列化字节数计。状态为 `inline`、`externalized`、`truncated`、`omitted` 或 `error`。`externalized` 表示完整脱敏载荷已写入且可通过引用读取。`partial` 单独表示原调用只产出了部分内容。**注意：`externalized`/`omitted` 状态与载荷 `ref` 为规划项，当前版本未实现。**
- 在执行边界记录真实结束时间，后台处理外存、批量导出和有限重试，存储耗时不计入业务 span。采集队列需限制项数和总字节量。外存写入确认后再发出 `externalized` 和 `ref`，超时或队列满时尽可能随 span 发短预览与 `truncated` 或 `error` 状态。采集失败时保留业务结果，宿主退出时统一 flush。初版发送全部 Harness traces，确保失败和取消执行能看到之前成功的步骤。将来缩减采样时按完整执行决策，并验证失败 trace 和载荷引用仍能配套查询。

## 落地顺序

1. 增加宿主可选的 OTel 接入和执行上下文，复用现有 Collector。先贯通四种调用方式、结构化结束日志和实际中断的捕获。与现有用量回调及调用预算并存。
2. 接入模型回调、工具调度和委派。统一载荷序列化、脱敏与超限外存。同步交付工具结果裁剪事件及关联字段，覆盖至少一种能提供真实执行参数的本地工具。
3. 接入审批和澄清的跨执行关联，验证并行和异步取消。用现有 Compose 和测试日志后端核对 Langfuse 展示与 LogRecord 实际字段，再确定部署侧的采样和留存配置。

## 验收场景

| 场景 | 应能观察到 |
| --- | --- |
| 两轮会话加一次跨进程恢复 | 同一个 `thread_id` 查到全部 trace。恢复前后共享 `turn_id` 和 `interrupt.id`，各自有 `run_id`，等待时间独立。 |
| 工具返回正确数据，累计预算把结果清空 | 通过一个 `tool_call_id` 查到模型提出的参数、实际执行参数、原始输出、裁剪前后的正文或有效引用，以及下一次模型确切收到的空工具消息。 |
| MCP 工具超时，错误提示被归因中间件改写 | 同一工具 span 能查看脱敏后的上游错误与返回给模型的提示，日志能定位对应的 span。 |
| 并行工具与子 Agent，含工具内模型和摘要模型 | 父子关系与工具 ID 指向正确分支。全程继承顶层 `run_id` 和 `thread_id`，模型调用各归档一次。 |
| 一次工具审批被拒，一次额度用尽 | 审批决定和限额原因可见，`executed=false`，工具实现的调用计数为零。中断与业务拒绝体现在 outcome。 |
| 流式取消和提前关闭 | 根 span 和所有已启动子 span 都关闭，部分模型输出仍可查，实际用量合并一次，调用者未进入内部 span 上下文。 |
| 大载荷、脱敏与 exporter 故障 | 大载荷的引用可取回完整脱敏内容。采集失败时标明状态，日志和 observation 均未出现测试凭据，业务返回及异常保持一致。 |

端到端验收以 Langfuse 中能按 `session_id` 和 `run_id` 查到 observation、OTel 日志中能用同一 `trace_id` 和 `span_id` 去定位，以及上述数据在重启、重试、取消场景中的关联正确为准。
