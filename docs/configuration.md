# YAML 配置

全局 YAML 注册模型、子 Agent 和 MCP 服务，并分别配置 Prompt 与 Skill 的 Nacos 地址和开关。单 Agent YAML 声明系统提示词、摘要策略、工具、Skill 和可委派的子 Agent。单 Agent 和摘要模型都支持引用全局模型别名，也支持内联填写模型配置。运行时行为与设计决策见 [运行时设计](runtime-design.md)。

- [全局配置示例](../examples/config/global.yaml)中的 `subagents.<name>.config` 相对于全局 YAML。子 Agent 使用与主 Agent 相同的配置格式，可继续引用其他子 Agent。加载时会检查循环引用。
- `skills.paths` 相对于当前 Agent 的 YAML。`tools` 可填写内置工具名或宿主传给 `open_agent` 的注册表键，同名时优先使用宿主注册的工具。顶层字段 `mcp_tools` 从当前角色的 `tools` 中标记宿主 MCP 工具别名，供限额、审批、错误归因和遥测共用。原生 MCP 工具在 `mcp` 中声明。 [单 Agent 配置示例](../examples/config/writer.yaml)
- `summary.trigger` 和 `summary.keep` 支持 `messages` 和 `tokens`。省略 `keep` 时保留 6 条消息，省略摘要模型时沿用当前 Agent 的模型。
- 在当前 Agent 的 YAML 中用 `summary.prompt` 自定义会话摘要提示词。触发摘要时，`{messages}` 会替换成待压缩的历史消息。省略 `prompt` 时使用 LangChain 默认提示词。子 Agent 可在自己的 YAML 中单独配置。 [多行写法示例](../examples/config/writer.yaml)
- 在 Agent YAML 中设置 `task_notes: true`，让 Agent 在会话内记录进度、决策、发现和下一步。 [结构化任务笔记](python-api.md#结构化任务笔记)
- 在当前 Agent 的 YAML 中配置 `tool_output`，限制本地工具、注册为 LangChain 工具的 MCP 工具和子 Agent 委派的返回内容。 [限额配置](#工具结果限额)
- 在顶层 Agent 的 YAML 中配置 `call_limits`，限制单次请求内的调用次数。 [调用次数限额](#调用次数限额)
- 在当前 Agent 的 YAML 中配置 `tool_errors`，为失败的工具调用提供原因和处理提示。 [归因配置](#工具错误归因)
- 在顶层 Agent 的 YAML 中配置 `tool_approval`，让指定工具和 MCP 工具在执行前等待批准。 [审批配置](#工具审批)
- 在顶层 Agent 的 YAML 中配置 `clarification: true`，允许 Agent 暂停并等待用户澄清。 [澄清与回答](python-api.md#澄清与回答)
- 云端 Prompt 与 Skill 为预留接口，尚未接入调通。预留行为是：配置了 `cloud_prompt` 且全局启用云端 Prompt 时，直接使用 Nacos 返回的模板文本作为系统提示词。模板变量保持原样，请发布包含完整指令的模板。关闭时使用本地 `system_prompt`。启用云端 Skill 时加载 `cloud_names` 中的已发布包，并与本地 Skill 合并，同名时优先使用云端版本。两个资源类型都可指定 `version` 或 `label`。Nacos 拉取失败会直接报告错误。

运行示例需要执行 `uv sync --extra openai` 并设置 `OPENAI_API_KEY`。在仓库根目录用下面的方式加载和调用 Agent。

```python
from langchain.tools import tool

from harness.agents.configured import open_agent


@tool
def release_format() -> str:
    """Return the section headings for release notes."""
    return "Breaking changes, new features, fixes"


with open_agent(
    "examples/config/global.yaml",
    "examples/config/writer.yaml",
    tools={"release_format": release_format},
) as agent:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "新增 CSV 导出，修复分页错误。请写发布说明。"}]}
    )
    print(result["messages"][-1].text)
```

`open_agent` 在 `with` 块内保留云端 Skill 文件。应用也可用 `harness.config.load_global_config` 和 `load_agent_config` 单独校验 YAML，无需连接外部服务。

## 原生 MCP 工具

使用预设的 LangChain 文档搜索 Agent 体验 Streamable HTTP。准备[本地启动](../README.md#本地启动)中配置的智谱模型凭据，在仓库根目录启动工作台，然后询问一个 LangChain 问题。 [全局配置](../config/global.yaml) · [文档搜索 Agent](../config/mcp_docs.yaml)

```bash
uv run --locked --extra openai --extra mcp --env-file .env python main.py \
  --global-config config/global.yaml --agent-config config/mcp_docs.yaml
```

全局 YAML 的 `mcp_servers` 定义连接。HTTP 服务可用 `token_env` 指定 Bearer token 的环境变量名。`stdio` 服务填写 `command`、`args`，可选的 `cwd` 相对于全局 YAML 所在目录。`env` 将子进程变量名映射到宿主环境变量名。两种传输的 `discovery_timeout_seconds` 和 `call_timeout_seconds` 默认分别为 10 秒和 30 秒。

```yaml
mcp_servers:
  docs:
    transport: streamable_http
    url: https://docs.example.com/mcp
    token_env: DOCS_MCP_TOKEN
  local_docs:
    transport: stdio
    command: python
    args: [docs_server.py]
    cwd: ./mcp
    env: {DOCS_TOKEN: LOCAL_DOCS_TOKEN}
```

Agent YAML 的 `mcp` 逐个声明可用的远端工具。简写生成 `服务名__远端工具名`。如果远端名称含有点号，或生成的名称超过 64 个字符，请指定 `alias`。

```yaml
mcp:
  docs:
    - search
    - name: docs.read_page
      alias: docs_read_page
tool_approval:
  tools: [docs_read_page]
call_limits:
  mcp_calls: 5
```

- 原生 MCP 工具自动纳入 MCP 归因和 `mcp_calls` 限额。`tool_approval.mcp: true` 为顶层 Agent 的全部 MCP 工具启用审批。子 Agent 独立声明授权，顶层 Agent 要审批的同一远端工具只可授予顶层 Agent。
- 脚本和其他应用用 `async with aopen_agent(global_path, agent_path)` 构建，再用 `ainvoke()` 或 `astream()` 执行。Harness 构建时读取被引用服务的目录，重建后取到更新的 schema。上下文退出时回收 `stdio` 子进程。
- 当前支持 MCP Tools 的文本和结构化 JSON 结果。凭据只在传输层使用。远端超时可能发生在操作已提交之后，有副作用的调用应先核实结果再重试。

## 内置工具与 Docker 沙箱

在 Agent 的 YAML 中列出需要的工具。`docker_sandbox` 是可选配置，下方列出了默认值。

```yaml
tools: [current_time, string_length, calculate, docker_run]
docker_sandbox:
  image: alpine:3.22
  timeout_seconds: 30
  max_output_bytes: 16384
```

- `current_time(timezone="UTC")` 返回带时区偏移的 ISO 8601 时间。`timezone` 接受 `Asia/Shanghai` 等 IANA 时区名。
- `string_length(text)` 按 Unicode 码点计数，包含空白和换行。
- `calculate(expression)` 支持数字、括号和 `+`、`-`、`*`、`/`、`//`、`%`、`**`，例如 `(2 + 3) ** 2 / 4`。
- `docker_run(command)` 用 `/bin/sh` 执行命令，返回 `status`、`exit_code` 和合并的 `output`。超时或达到输出上限时，终止执行并返回已捕获的输出。每次调用使用独立的非 root 容器，关闭网络，采用只读根文件系统和临时 `/tmp`，限制 CPU、内存和进程数。

Docker 工具需要宿主可访问的 Docker CLI 和守护进程。默认镜像用 `docker pull alpine:3.22` 提前准备。若配置其他镜像，使用有 `/bin/sh` 且不声明数据卷的受信任镜像，并提前加载到当前 Docker 环境。

## 工具结果限额

```yaml
tool_output:
  max_tokens_per_result: 2000
  max_total_tokens: 8000
```

在 Agent YAML 中添加 `tool_output` 即启用，使用空映射 `tool_output: {}` 可采用示例中的默认值。直接用 Python 构建 Agent 时，将 `harness.middleware.ToolOutputMiddleware` 放在 `SummarizationMiddleware` 前。

中间件在模型与会话摘要读取历史前裁剪工具结果，优先保留最近的结果，长文本保留首尾，裁剪后的消息写回会话状态，无需额外的模型调用。保留策略与预算估算见 [运行时设计](runtime-design.md#工具结果的会话内裁剪)。

## 按工具组裁剪历史结果

在 Agent YAML 中配置 `tool_history`。下例假设 Agent 注册了这些工具。填写当前角色中模型看到的工具名，原生 MCP 工具使用配置的模型可见别名。启动时会在配置路径中标出未注册的名称。

```yaml
tool_history:
  trigger_tokens: 60000
  keep_recent_batches: 2
  groups:
    lookups:
      tools: [read_file, search_files]
      action: omit
    diagnostics:
      tools: [run_tests, build_project]
      action: excerpt
      max_excerpt_bytes: 1024
    writes:
      tools: [apply_patch, create_commit]
      action: keep
```

- 超过 `trigger_tokens` 时按组裁剪较早的批次，同一次模型回复发起的并行调用算一批，默认保护最近 `keep_recent_batches` 批完整结果。 [裁剪算法](runtime-design.md#请求级按工具组裁剪)
- 标记为错误的结果和未列入分组的工具保留原样。每个工具只能出现在一个分组中。
- `omit` 用占位文本替换结果正文，`excerpt` 按 UTF-8 字节上限保留长文本的首尾，默认 512 字节，`keep` 保留结果。三种设置都保留工具调用和结果的配对。摘录是机械截取，重要发现可用 `task_notes` 记录。
- 裁剪只作用于主模型请求，与 `tool_output` 的会话内裁剪和 `summary` 压缩相互独立。 [作用范围](runtime-design.md#请求级按工具组裁剪)

## 调用次数限额

```yaml
call_limits:
  total_calls: 40
  tool_calls: 24
  mcp_calls: 8
  llm_calls: 12
```

在传给 `open_agent` 的顶层 Agent YAML 中设置限额。每个值可单独配置，省略或设为 `null` 表示不限，`0` 禁止该类调用。子 Agent 作为委派运行时使用顶层配置。被引用的子 Agent YAML 含有 `call_limits` 时，装配日志会标出文件和字段。预算的扣减与重置规则见 [运行时设计](runtime-design.md#调用预算扣减)。

- `total_calls` 限制工具与 LLM 的合计次数。一次 MCP 工具执行在总数中记一次，同时占用 `tool_calls` 和 `mcp_calls`。
- `tool_calls` 覆盖 Agent 调度的已注册工具，包括 MCP、Skill 工具和 `delegate`。委派后子 Agent 调度的工具继续消耗同一份预算。`mcp_calls` 按工具所属角色的 `mcp` 和 `mcp_tools` 注册信息计数。
- `llm_calls` 覆盖 LangChain 模型调用，包括主 Agent、子 Agent、摘要和继承当前 LangChain 回调的工具内模型调用。一次流式响应或本地模型缓存命中各记一次。供应商 SDK 内部的 HTTP 重试、工具直连 SDK、MCP 服务端内部调用需要在各自的客户端或网关层计数。

工具被拦截时返回带有原 `tool_call_id` 和 `response_metadata.call_limit` 的错误结果。模型被拦截时，本轮以 `harness.limits.CallLimitExceededError` 结束，调用方可读取异常的 `dimension` 和 `limit`。

## 工具错误归因

在 Agent YAML 中添加 `tool_errors: {}` 即启用。直接用 Python 构建 Agent 时，可注册 `harness.middleware.ToolErrorMiddleware`，其 `mcp_tools` 参数接收 LangChain 工具的实际名称。

失败结果保留原工具调用 ID，在正文给出原因和处理提示。同步与异步调用都支持，重试由调用方决定。`response_metadata` 中的归因字段和覆盖的失败类型见 [运行时设计](runtime-design.md#工具错误归因)。

## 工具审批

```yaml
tools: [save_draft, publish_release]
mcp_tools: [publish_release]
tool_approval:
  tools: [save_draft]
  mcp: true
```

`tool_approval.tools` 填写当前 Agent 的工具注册别名。`mcp: true` 要求 `mcp_tools` 和 `mcp` 中声明的 MCP 工具逐次审批。也可以在 `tool_approval.tools` 中直接列出需要审批的 MCP 工具别名。审批作用于顶层 Agent 调度的工具调用，批准后才扣减调用预算。

向 `open_agent` 传入 checkpointer，并用固定的 `thread_id` 启动和恢复会话。应用从 `result["__interrupt__"]` 读取 `value["type"] == "tool_approval"` 的中断，把 `name` 和 `args` 展示给审批人。收到决定后，用中断 ID 恢复执行。

```python
from langgraph.types import Command

# request 是待审批的中断，config 包含此次会话的 thread_id。
result = agent.invoke(Command(resume={request.id: {"type": "approve"}}), config)
```

拒绝时提交 `{"type": "reject", "message": "拒绝原因"}`，`message` 可省略。拒绝会向 Agent 返回工具错误消息，且不会调用工具。建议逐条提交决定，或在批量提交前用各中断的 `response_schema` 校验对应决定。

直接用 Python 创建 Agent 时，将 `harness.middleware.ToolApprovalMiddleware(["tool_name"])` 放在工具限额和错误归因中间件前。这里填写工具的 LangChain 实际名称。异步应用使用 `ainvoke`。

## 云端 Prompt 与 Skill 管理

`deploy/` 提供 Nacos 3.3 的 Docker Compose 部署，可在 Nacos AI Registry 中管理 Prompt 模板和 Skill 包的版本及发布状态。应用侧读取已发布 Prompt 和 Skill 的接口已预留（`harness.community.nacosclient.NacosClient`），但尚未接入调通，当前请使用本地 `system_prompt` 和 Skill 目录。部署步骤和应用示例见 [Nacos 部署指南](../deploy/README.md)。
