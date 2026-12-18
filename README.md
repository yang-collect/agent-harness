# Agent Harness

在工作台启用文档提交、后台处理和证据检索，见 [文档处理流水线](docs/document-processing-pipeline.md)。

## Agent Web 工作台

工作台由一个 FastAPI 进程提供。浏览器从 `/` 加载页面、从 `/static/` 加载原生 JavaScript 和 CSS，再通过同源的 `/api/` 访问后端。部署时保留仓库中的 `server/static/`，启动 Python 服务即可同时提供前端和后端。

### 本地启动

准备 Python 3.13、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Docker Compose。在仓库根目录的 `.env` 中填写智谱的 `API_KEY`，再启动 Agent 工作台和文档服务。

```bash
sh start.sh
```

在工作台输入问题、添加附件，等服务端解析完成后一起发送。Agent 将问题和附件正文交给配置的模型，并流式返回回答。 [工作台](http://127.0.0.1:8000)

若切换供应商，修改全局配置中的 `api_key_env`、`base_url` 和模型参数，并安装对应协议的 extra。系统提示词和工具由 Agent YAML 定义。 [全局配置](config/global.yaml) · [Agent 配置](config/assistant.yaml) · [协议与依赖](#llm-api-适配)

只体验会话、工具调用和审批时，可以显式启动离线演示。

```bash
uv run --locked python main.py --global-config config/demo.yaml
```

用 `--agent-config` 指定其他 Agent YAML，用 `--port` 修改监听端口。服务固定监听 `127.0.0.1`。Nacos 用于可选的云端 Prompt 和 Skill，Langfuse 和 OpenTelemetry Collector 用于可选的观测。两套 Compose 可按需启动。 [Nacos 部署](deploy/README.md) · [观测部署](deploy/observability/README.md)

### 在服务器上部署

在服务器上将完整仓库放到部署目录，按本地启动的步骤配置模型。长期运行可交给 Linux systemd。以下示例使用 `/opt/agent-harness` 和已有的 `agentharness` 服务账号。将示例中的路径和账号换成实际值，并确保该账号可读取仓库和 `.env`。先在部署目录以该账号执行 `uv sync --locked --extra openai`，创建该服务使用的虚拟环境。

将下面的内容保存为 `/etc/systemd/system/agent-harness.service`。

```ini
[Unit]
Description=Agent Harness Workspace
After=network.target

[Service]
User=agentharness
WorkingDirectory=/opt/agent-harness
EnvironmentFile=/opt/agent-harness/.env
ExecStart=/opt/agent-harness/.venv/bin/python main.py --global-config config/global.yaml
Restart=on-failure
KillMode=mixed

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now agent-harness.service
sudo systemctl status agent-harness.service
```

工作台面向单用户，所有能访问工作台的客户端共享同一个会话列表。保持单个 Web 进程。CLI 启用文档库时启动一个独立的文档 worker。重启会清除会话、待审批事项和待回答的澄清问题。

远程访问时，从自己的电脑建立 SSH 转发，再打开本地的 `http://127.0.0.1:8000`。

```bash
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 user@host
```

如果已有带认证的 HTTPS 网关，可以通过同一域名的根路径转发页面、静态文件和 API。以同一主机的 Nginx 为例，在受认证保护的 `server` 块中加入以下配置。上游 Host 使用 `127.0.0.1`，以通过应用的 Host 校验。关闭响应缓冲，并将读超时设为足以覆盖 SSE 事件间的等待时间。

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Host 127.0.0.1;
    proxy_buffering off;
    proxy_read_timeout 300s;
}
```

### 验证部署

在应用所在主机运行以下命令。首条请求应返回 `{"mode":"demo"}` 或 `{"mode":"model"}`，其余两条应能读取页面和静态脚本。使用远程入口时，再通过该入口打开工作台并发送一条消息，确认回复能逐段显示。

```bash
curl -fsS http://127.0.0.1:8000/api/info
curl -fsS -o /dev/null http://127.0.0.1:8000/
curl -fsS -o /dev/null http://127.0.0.1:8000/static/app.js
```

API 通过 `POST /api/sessions` 创建会话，通过 `GET /api/sessions/{id}` 读取状态。`POST /api/sessions/{id}/run` 接收 `message`、`resume` 或 `retry` 三种操作中的一种，通过 SSE 返回 `delta`、`error` 和最终的 `state` 事件。恢复时在 `resume` 中按待处理事项的 ID 提交批准、拒绝或澄清答案。

发送消息时可同时提交 `attachments`，每项包含 `document_id` 和已发布的 `generation`。只提交附件也可以发起对话，服务端会请求概述文档。会话状态中的对应用户消息包含附件名称和版本引用。 [文档处理流水线](docs/document-processing-pipeline.md)

SSE 立即写出首个 `delta`。后续每批从第一条待写增量起最多等待 50 毫秒，待写文本的 UTF-8 大小累计达到 4 KiB 时提前写出。同一消息 ID 的相邻增量合并为一帧，其他增量按原顺序写出。收到 `error` 或最终 `state` 时，先写出待发送文本，再立即发送该事件。连接空闲时每 15 秒发送一条 SSE 注释作为心跳，代理读超时应长于心跳间隔。

用 `--sse-flush-interval-ms 100` 调整窗口，设为 `0` 时逐帧写出。嵌入应用时可以传 `create_app(sse_flush_interval_ms=100)`。

SSE 断开后，本次执行会在服务进程内继续。慢连接耗尽事件缓冲时，服务也会结束订阅。通过 `GET /api/sessions/{id}` 查询，`busy: true` 表示仍在执行，此时向同一会话再次提交会收到 409。工作台会自动读取会话状态，恢复已提交的消息和待办事项。

CLI（`python main.py` 或 `start.sh`）启用文档库时，最多等待 worker 就绪 10 秒。停机按以下时限执行。

- Uvicorn 先给 HTTP 响应 5 秒完成发送，再取消仍活跃的请求。
- 应用开始关停后，后台 Agent 执行有 30 秒收尾。到期后应用取消剩余运行并等待资源清理。这也适用于直接嵌入 `create_app()` 的宿主。
- 同时，CLI 停止文档接单和任务认领，给 worker 5 秒正常退出。超时后发出终止信号，再等 2 秒后强制终止。在 Unix 上信号覆盖 worker 进程组。遗留任务由 PostgreSQL 租约到期接管。父进程在已开始的文档操作和会话释放资源后关闭数据库连接池。宿主嵌入 `create_app()` 时可以传入 `document_worker` 管理器启用文档接单，并自行控制 worker 的退出时限。

### 日志与排查

前台启动时，在运行 `uv run` 的终端查看 Uvicorn 请求日志、应用启动错误和 Python 异常堆栈。使用 systemd 时，在服务器上查看同一进程的日志。

```bash
sudo journalctl -u agent-harness.service --since "30 minutes ago" --no-pager
sudo journalctl -u agent-harness.service -f
```

| 现象 | 先查哪里 |
| --- | --- |
| 服务启动失败，或本机 `/api/info` 无响应 | 查看启动堆栈，检查端口占用、YAML 路径、模型协议依赖和 `api_key_env` 对应的环境变量。启用了云端 Prompt 或 Skill 时，再检查 Nacos 地址、权限和资源发布状态。 |
| 页面打不开、样式丢失，或点击发送后无响应 | 在浏览器开发者工具的 **Network** 中检查 `/`、`/static/` 和 `/api/` 的请求，将结果与服务器上的 `curl` 对照。`400 Invalid host header` 时检查代理传给上游的 Host。 |
| SSE 回复攒在一起返回，或在固定时间断开 | 在 **Network** 中检查 `POST /api/sessions/{id}/run`。若直连工作台可以逐段显示而经代理失败，检查代理缓冲和读超时。 |
| 请求返回 HTTP 200，但页面提示 Agent 执行失败 | 检查 SSE 中的 `event: error`。从请求路径取会话 ID，在应用日志中搜索 `Agent execution failed for session` 和该 ID，查看紧随其后的异常堆栈。模型调用报 401 或 403 时，检查密钥、模型权限和基础 URL。 |
| API 返回 404、409 或 422 | 查看响应 JSON 的 `detail`。旧会话在服务重启后会返回 404。409 常见于会话正在执行、待处理事项变更或已有中断。422 时检查请求体以及提交内容是否与当前审批或澄清事项匹配。 |

需要查看单轮的模型、工具和审批过程时，向 Langfuse 导出 trace。工作台通过全局 YAML 的 `telemetry` 配置向 Collector 发送 trace 和结构化日志，默认地址为 `http://127.0.0.1:4318`。Collector 把 trace 转发到 Langfuse，把结构化日志写到 Collector 容器日志。直连 Langfuse 使用 `LANGFUSE_BASE_URL`、`LANGFUSE_PUBLIC_KEY` 和 `LANGFUSE_SECRET_KEY`。Uvicorn 访问日志和 Python 异常堆栈仍在应用进程的日志中。 [观测部署与验证](deploy/observability/README.md)

从浏览器 **Network** 的会话请求路径或创建会话返回的 `id` 取得会话 ID。用它在 Langfuse 的 **Sessions** 中定位会话，打开对应执行，检查模型、工具步骤与耗时。每次恢复或重试都有自己的 `harness.run.id`，用相同的 `harness.turn.id` 串起同一轮。排查 Collector 时，在仓库根目录运行以下命令。

```bash
docker compose --project-directory deploy/observability ps
curl -fsS http://127.0.0.1:13133/
docker compose --project-directory deploy/observability logs --since=30m otel-collector
```

在 Collector 日志中按 `harness.thread.id` 查会话，或按 `Trace ID` 对照 Langfuse 的单次执行。优先查看 `harness.run.finished` 的结果和耗时，以及 `harness.step.failed` 的失败原因。若刚发送的消息在两处都找不到，先检查应用是否已带 OTLP 配置重启，以及 Collector 是否健康。若 Collector 有日志但 Langfuse 缺 trace，再检查 Collector 的导出错误、项目密钥和 Langfuse 服务状态。 [追踪与日志字段](docs/tracing-schema.md)

## YAML 配置

全局 YAML 注册模型、子 Agent 和 MCP 服务，并分别配置 Prompt 与 Skill 的 Nacos 地址和开关。单 Agent YAML 声明系统提示词、摘要策略、工具、Skill 和可委派的子 Agent。单 Agent 和摘要模型都支持引用全局模型别名，也支持内联填写模型配置。

- [全局配置示例](examples/config/global.yaml)中的 `subagents.<name>.config` 相对于全局 YAML。子 Agent 使用与主 Agent 相同的配置格式，可继续引用其他子 Agent。加载时会检查循环引用。
- `skills.paths` 相对于当前 Agent 的 YAML。`tools` 可填写内置工具名或宿主传给 `open_agent` 的注册表键，同名时优先使用宿主注册的工具。顶层字段 `mcp_tools` 从当前角色的 `tools` 中标记宿主 MCP 工具别名，供限额、审批、错误归因和遥测共用。原生 MCP 工具在 `mcp` 中声明。 [单 Agent 配置示例](examples/config/writer.yaml)
- `summary.trigger` 和 `summary.keep` 支持 `messages` 和 `tokens`。省略 `keep` 时保留 6 条消息，省略摘要模型时沿用当前 Agent 的模型。
- 在当前 Agent 的 YAML 中用 `summary.prompt` 自定义会话摘要提示词。触发摘要时，`{messages}` 会替换成待压缩的历史消息。省略 `prompt` 时使用 LangChain 默认提示词。子 Agent 可在自己的 YAML 中单独配置。 [多行写法示例](examples/config/writer.yaml)
- 在 Agent YAML 中设置 `task_notes: true`，让 Agent 在会话内记录进度、决策、发现和下一步。 [结构化任务笔记](#结构化任务笔记)
- 在当前 Agent 的 YAML 中配置 `tool_output`，限制本地工具、注册为 LangChain 工具的 MCP 工具和子 Agent 委派的返回内容。 [限额配置](#工具结果限额)
- 在顶层 Agent 的 YAML 中配置 `call_limits`，限制单次请求内的调用次数。 [调用次数限额](#调用次数限额)
- 在当前 Agent 的 YAML 中配置 `tool_errors`，为失败的工具调用提供原因和处理提示。 [归因配置](#工具错误归因)
- 在顶层 Agent 的 YAML 中配置 `tool_approval`，让指定工具和 MCP 工具在执行前等待批准。 [审批配置](#工具审批)
- 在顶层 Agent 的 YAML 中配置 `clarification: true`，允许 Agent 暂停并等待用户澄清。 [澄清与回答](#澄清与回答)
- 配置了 `cloud_prompt` 且全局启用云端 Prompt 时，直接使用 Nacos 返回的模板文本作为系统提示词。模板变量保持原样，请发布包含完整指令的模板。关闭时使用本地 `system_prompt`。启用云端 Skill 时加载 `cloud_names` 中的已发布包，并与本地 Skill 合并，同名时优先使用云端版本。两个资源类型都可指定 `version` 或 `label`。Nacos 拉取失败会直接报告错误。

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

### 原生 MCP 工具

使用预设的 LangChain 文档搜索 Agent 体验 Streamable HTTP。准备上文的智谱模型凭据，在仓库根目录启动工作台，然后询问一个 LangChain 问题。 [全局配置](config/global.yaml) · [文档搜索 Agent](config/mcp_docs.yaml)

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

### 内置工具与 Docker 沙箱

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

### 工具结果限额

```yaml
tool_output:
  max_tokens_per_result: 2000
  max_total_tokens: 8000
```

在 Agent YAML 中添加 `tool_output` 即启用，使用空映射 `tool_output: {}` 可采用示例中的默认值。直接用 Python 构建 Agent 时，将 `harness.middleware.ToolOutputMiddleware` 放在 `SummarizationMiddleware` 前。

中间件在模型与会话摘要读取历史前裁剪工具结果。它优先保留最近的结果，长文本保留首尾，非文本块会移除。累计预算用完后，较早的结果保留工具调用 ID、状态和已有的 `artifact`，内容置空。裁剪后的消息写回会话状态。

预算以 UTF-8 字节数保守估算文本 token，覆盖工具结果内容，包括并行调用和历史结果。模型的消息封装、工具定义及其他上下文另占预算。裁剪无需额外的模型调用。

### 按工具组裁剪历史结果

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

- 输入估算包含系统提示、消息和工具定义。超过 `trigger_tokens` 时，优先裁剪预计节省 token 最多的旧批次，只应用能缩短请求的替换。同一次模型回复发起的并行调用算一批。
- 默认保护最近两批完整结果。即使设置为 `0`，也会等该批结果全部返回且模型已做出下一条回复，才允许裁剪。标记为错误的结果和未列入分组的工具保留原样。每个工具只能出现在一个分组中。
- `omit` 用占位文本替换结果正文，`excerpt` 按 UTF-8 字节上限保留长文本的首尾，默认 512 字节，`keep` 保留结果。三种设置都保留工具调用和结果的配对。摘录是机械截取，重要发现可用 `task_notes` 记录。
- 裁剪只作用于主模型请求。现有 `tool_output` 仍会独立裁剪会话状态，`summary` 仍会在主模型请求组装前按自己的阈值压缩会话。只需要请求级裁剪时，可以单独配置 `tool_history`。

### 调用次数限额

```yaml
call_limits:
  total_calls: 40
  tool_calls: 24
  mcp_calls: 8
  llm_calls: 12
```

在传给 `open_agent` 的顶层 Agent YAML 中设置限额。每个值可单独配置，省略或设为 `null` 表示不限，`0` 禁止该类调用。每次顶层执行都有独立的预算，同一 `thread_id` 的下一轮或从检查点发起的恢复执行也会重新计数。子 Agent 作为委派运行时使用顶层配置。被引用的子 Agent YAML 含有 `call_limits` 时，装配日志会标出文件和字段。

- `total_calls` 限制工具与 LLM 的合计次数。一次 MCP 工具执行在总数中记一次，同时占用 `tool_calls` 和 `mcp_calls`。
- `tool_calls` 覆盖 Agent 调度的已注册工具，包括 MCP、Skill 工具和 `delegate`。委派后子 Agent 调度的工具继续消耗同一份预算。`mcp_calls` 按工具所属角色的 `mcp` 和 `mcp_tools` 注册信息计数。
- `llm_calls` 覆盖 LangChain 模型调用，包括主 Agent、子 Agent、摘要和继承当前 LangChain 回调的工具内模型调用。一次流式响应或本地模型缓存命中各记一次。供应商 SDK 内部的 HTTP 重试、工具直连 SDK、MCP 服务端内部调用需要在各自的客户端或网关层计数。

预算在调用前扣减，已放行的尝试即使失败也占用名额。未注册的工具和被限额拦截的调用不占用名额。工具被拦截时返回带有原 `tool_call_id` 和 `response_metadata.call_limit` 的错误结果。模型被拦截时，本轮以 `harness.limits.CallLimitExceededError` 结束，调用方可读取异常的 `dimension` 和 `limit`。

### 工具错误归因

在 Agent YAML 中添加 `tool_errors: {}` 即启用。中间件使用工具注册时写入的来源元数据，委派工具在创建时标记为 `subagent`。直接用 Python 构建 Agent 时，可注册 `harness.middleware.ToolErrorMiddleware`，其 `mcp_tools` 参数接收 LangChain 工具的实际名称。

失败结果保留原工具调用 ID，在正文给出原因和处理提示，在 `response_metadata["tool_error"]` 记录工具、来源、原因和可用的异常类型或子 Agent 名称。原因涵盖未注册工具、参数错误、超时、连接错误、执行异常，以及工具已报告但缺少结构化原因的失败。提示正文只包含归因和处理建议。同步与异步调用都支持，重试由调用方决定。

### 工具审批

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

## LLM API 适配

通过 `LLMConfig` 指定协议和连接参数，再用 `create_chat_model` 构建模型。返回的 LangChain 聊天模型可传给 `create_agent`、`SubagentSpec.model` 和 `SummarizationMiddleware`。

| `protocol` | API | 安装 |
| --- | --- | --- |
| `openai-chat-completions` | OpenAI Chat Completions 及兼容网关 | `uv sync --extra openai` |
| `openai-responses` | OpenAI Responses 及实现该协议的网关 | `uv sync --extra openai` |
| `anthropic-messages` | Anthropic Messages 及实现该协议的网关 | `uv sync --extra anthropic` |

例如，接入 OpenAI Chat Completions 兼容网关。

```python
from langchain.agents import create_agent

from agent_harness.llm import LLMConfig, create_chat_model

model = create_chat_model(
    LLMConfig(
        protocol="openai-chat-completions",
        model="gateway-model",
        base_url="https://gateway.example/v1",
        api_key_env="GATEWAY_API_KEY",
        timeout=30,
        max_retries=2,
    )
)
agent = create_agent(model)
```

- `base_url` 填 SDK 的 API 基础地址。OpenAI 兼容网关常用 `…/v1`，Anthropic 网关的基础地址由 SDK 追加 `/v1/messages`。省略时使用对应 SDK 的默认配置。
- 可以用 `api_key` 直接提供凭据，或用 `api_key_env` 指定凭据变量。省略两者时，内置适配器分别从 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY` 读取 API key。
- `options` 用于传递适配器专属参数，例如 `max_tokens`、`temperature` 或网关请求头 `default_headers`。OpenAI Chat Completions 兼容网关若支持 `stream_options.include_usage`，可传 `options={"stream_usage": True}` 获取流式用量。网关需要旧版的 `max_tokens` 请求字段时，可用 `options={"extra_body": {"max_tokens": 512}}`。
- 新协议通过 `create_chat_model(config, adapters={"协议名": factory})` 接入。工厂接收关键字参数 `model`、已配置的连接参数和 `options` 中的内容，并返回一个 LangChain `BaseChatModel`。

运行所有协议集成测试可用 `uv sync --all-extras`，再执行 `uv run --all-extras python -m unittest discover`。测试使用本地 HTTP 响应夹具。

## 云端 Prompt 与 Skill 管理

`deploy/` 提供 Nacos 3.3 的 Docker Compose 部署。可以在 Nacos AI Registry 中管理 Prompt 模板和 Skill 包的版本及发布状态。应用通过 `harness.community.nacosclient.NacosClient` 读取已发布的 Prompt 和 Skill，并将它们用于 LangChain Agent。部署步骤和应用示例见 [Nacos 部署指南](deploy/README.md)。

## Skill 目录

将 Skill 放在配置目录下，每个 Skill 使用一个独立目录。`SkillRegistry` 也接受单个包含 `SKILL.md` 的目录。

```text
skills/
└── summarize/
    ├── SKILL.md
    └── references/
        └── style.md
```

`skills/summarize/SKILL.md` 内容示例

```markdown
---
name: summarize
description: 在用户需要总结长文、报告或会议记录时使用。
---

用三条要点总结原文，保留关键数据和结论。需要统一措辞时，读取 `references/style.md`。
```

注册时读取每个 `SKILL.md` 的 YAML 元数据，需要两个非空字段 `name` 和 `description`。配置多个目录时，同名 Skill 以第一个目录为准。增删 Skill 或修改元数据后，重新创建注册表。正文和资源在每次加载时读取。

## 接入 LangChain Agent

将已经配置好的、支持工具调用的 LangChain 聊天模型传给 `build_agent`。

```python
from langchain.agents import create_agent

from agent_harness.skills import SkillRegistry
from agent_harness.skills.middleware import SkillsContext, SkillsMiddleware


def build_agent(model):
    return create_agent(
        model,
        middleware=[SkillsMiddleware(SkillRegistry("./skills"))],
        context_schema=SkillsContext,
    )


def summarize(agent, article: str, *, use_skill: bool = False):
    messages = [{"role": "user", "content": f"请总结这段文字：\n{article}"}]
    if use_skill:
        return agent.invoke(
            {"messages": messages},
            context=SkillsContext(active_skills=("summarize",)),
        )
    return agent.invoke({"messages": messages})
```

默认情况下，模型根据目录中的名称和描述自主判断是否需要 Skill，随后调用 `load_skill` 获取正文。正文引用的 UTF-8 文件可用 `read_skill_resource` 按需读取，路径相对于该 Skill 目录。应用也可以通过 `SkillsContext.active_skills` 显式选用 Skill，首轮模型请求就会收到正文。同步 `invoke` 和异步 `ainvoke` 都支持这两种方式。

注册表可以独立使用。`list_skills()` 返回元数据，`load_skill(name)` 返回 Markdown 正文，`read_resource(name, relative_path)` 返回资源文本。

## 同步云端 Skill

`CloudSkillsClient.sync(user_id)` 按用户拉取增量，并将新增、修改或删除的 `SKILL.md` 变更应用到本地。应用收到推送时，也可以将变更转成 `SkillChanges`，调用 `apply_changes(user_id, batch)`。两个方法都返回本地生效的版本。读取 `registry(user_id)` 只访问本地缓存。

```python
from langchain.agents import create_agent

from agent_harness.skills.cloud import CloudSkillsClient
from agent_harness.middleware import MemoryContext
from agent_harness.skills.middleware import SkillsMiddleware


def build_skill_agent(model):
    return create_agent(
        model,
        middleware=[SkillsMiddleware()],
        context_schema=MemoryContext,
    )


def invoke_with_synced_skills(agent, client: CloudSkillsClient, user_id: str, text: str):
    return agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        context=MemoryContext(user_id=user_id, skill_registry=client.registry(user_id)),
    )
```

应用可用 `CloudSkillsClient(base_url, cache_dir, token=token)` 创建客户端，并在收到变更通知或定时任务中调用 `client.sync(user_id)`。`user_id` 来自应用的身份验证结果。每次 Agent 调用从最新本地版本创建自己的注册表，目录、正文和资源读取使用同一个注册表。旧快照保留在缓存中，供已绑定该版本的调用继续读取。

客户端通过 `GET /v1/skills/changes?user_id=…&after_revision=…` 拉取增量，配置 `token` 后使用 Bearer 认证。云端返回以下结构。

```json
{
  "base_revision": 4,
  "revision": 5,
  "changes": [
    {
      "skill_id": "summarize",
      "markdown": "---\nname: summarize\ndescription: 总结长文\n---\n输出三条要点。\n"
    },
    {"skill_id": "legacy-summarize", "markdown": null}
  ]
}
```

- 客户端首次拉取从版本 `0` 开始。`base_revision` 对应请求中的 `after_revision`，没有变动时两个版本相等且 `changes` 为空数组。
- 每个批次中 `skill_id` 唯一。ID 使用小写字母、数字、下划线或连字符，首字符为字母或数字，最多 80 个字符。`markdown` 是完整文件内容，`null` 表示删除。
- 本地校验通过后整批生效。版本缺口可通过 `sync(user_id)` 拉取缺失增量。网络或校验失败时，应用仍可用 `registry(user_id)` 读取上一次成功同步的版本。

## 委派给子 Agent

将 `SubagentsMiddleware` 注册到主 Agent 后，模型会根据子 Agent 的名称和描述判断是否委派，并通过 `delegate(name, task)` 提交任务。`task` 应包含子 Agent 所需的背景和交付要求。每次委派从一条新的任务消息开始，最终文本作为工具结果返回给主 Agent。

```python
from langchain.agents import create_agent

from agent_harness.agents.subagents import SubagentSpec, SubagentsMiddleware


def build_coordinator(model):
    return create_agent(
        model,
        system_prompt="你负责协调文档任务，并向用户汇总结果。",
        middleware=[
            SubagentsMiddleware(
                [
                    SubagentSpec(
                        name="editor",
                        description="检查文档的结构、措辞和易读性。",
                        system_prompt="你是文档编辑。给出具体修改建议。",
                    ),
                ],
                default_model=model,
            ),
        ],
    )
```

在 `SubagentSpec` 中可为每个角色指定 `model`、`tools` 和 `skills`。`skills` 接受 `SkillRegistry`，子 Agent 根据任务按需加载自己的 Skill。主 Agent 可以同时使用 `SkillsMiddleware`。委派支持 `invoke` 和 `ainvoke`，同一轮也可以发出多个工具调用。

`SubagentSpec.skills` 和 YAML 角色配置使用各自的 Skill 注册表。Python 调用方直接组装角色中间件时，可以传入 `SkillsMiddleware(registry, use_invocation_skills=False)` 固定作用域，使目录、正文和资源都使用角色自己的注册表，显式选择从空列表开始。

## 澄清与回答

`ClarificationMiddleware` 注册 `ask_clarification`。模型缺少继续任务所需的信息时可以调用该工具，应用从 `result["__interrupt__"]` 读取中断 ID 和 `item.value["question"]`。收到用户回答后，应用使用同一 `thread_id`，按中断 ID 提交 `{"answer": "用户回答"}`。中间件将回答作为工具结果交给模型，继续当前任务。回答必须是非空白字符串，校验失败后可以为同一个中断重新提交。

用 Python 创建 Agent 时，注册中间件并传入 LangGraph checkpointer。用 YAML 创建时，在顶层 Agent 的配置中设置 `clarification: true`，并向 `open_agent` 传入 `checkpointer`。被引用的子 Agent YAML 启用澄清时，装配日志会标出文件和字段。异步应用可用 `ainvoke` 完成同样的流程。

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from harness.middleware import ClarificationMiddleware


def build_agent(model):
    return create_agent(
        model,
        middleware=[ClarificationMiddleware()],
        checkpointer=InMemorySaver(),
    )


def run_conversation(agent, thread_id: str, text: str):
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    while pending := result.get("__interrupt__"):
        answers = {}
        for item in pending:
            answer = ""
            while not answer.strip():
                answer = input(item.value["question"] + " ")
            answers[item.id] = {"answer": answer}
        result = agent.invoke(Command(resume=answers), config)
    return result["messages"][-1].text
```

## 结构化任务笔记

在 Agent YAML 中添加 `task_notes: true`，或在 Python 的 `create_agent(...)` 中注册 `harness.middleware.TaskNotesMiddleware()`。发布说明示例同时启用了 `summary` 和任务笔记。 [示例配置](examples/config/writer.yaml)

Agent 在任务推进时调用 `update_task_notes`，用 `upsert` 写入或更新笔记、用 `remove` 删除过时的键。每条笔记包含稳定的 `key`、`kind` 和 `text`，可以用 `source` 记录文件路径、PDF 页码或 `chunk_id`。`kind` 可取 `progress`、`decision`、`finding` 和 `next_step`。例如，一条决策笔记可以这样写入。

```json
{
  "upsert": [{
    "key": "csv-api",
    "kind": "decision",
    "text": "保留已有 CSV 导出接口，以兼容现有调用方。",
    "source": "migration.md#csv"
  }]
}
```

笔记保存在独立的 `task_notes` 图状态字段，消息摘要之后仍可读取。每轮请求优先带入最近写入的笔记，正文最多 2,000 字符。Agent 可以通过 `read_task_notes` 按类型分页读取更早的笔记，Python 调用方可以从结果或检查点读取 `task_notes`。

跨请求续做时，构建 Agent 要传入 checkpointer，后续调用使用同一个 `thread_id`。工作台默认用进程内检查点，笔记随当前会话保留到进程退出。嵌入应用可以向 `open_agent` 或 `aopen_agent` 传入持久化 checkpointer，并在重启后用原 `thread_id` 继续。每次子 Agent 委派都从独立状态启动，子 Agent 可以把重要结论返回给主 Agent 记录。

## 摘要、Todo 和长期记忆

- `SummarizationMiddleware` 在达到 `trigger` 阈值时压缩较早的对话，并按 `keep` 保留近期消息。阈值可以按 token 数或消息数配置。
- `TodoListMiddleware` 提供 `write_todos` 工具。Agent 可以把任务标记为 `pending`、`in_progress` 或 `completed`，应用通过 `result.get("todos", [])` 获取当前清单。
- `MemoryMiddleware` 提供 `save_memory`、`get_memory`、`list_memories` 和 `delete_memory`。模型按需保存和读取用户偏好等长期信息。同一用户的不同会话共享记忆，写入同一个键会更新原值。

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agent_harness.middleware import (
    MemoryContext,
    MemoryMiddleware,
    SummarizationMiddleware,
    TodoListMiddleware,
)


def build_assistant(model, summary_model):
    return create_agent(
        model,
        middleware=[
            SummarizationMiddleware(
                summary_model, trigger=("tokens", 8000), keep=("messages", 12)
            ),
            TodoListMiddleware(),
            MemoryMiddleware(),
        ],
        context_schema=MemoryContext,
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )


def send_message(agent, user_id: str, thread_id: str, text: str):
    return agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        {"configurable": {"thread_id": thread_id}},
        context=MemoryContext(user_id=user_id),
    )
```

应用从身份验证结果取得 `user_id`，并为每个会话分配独立的 `thread_id`。`checkpointer` 保存会话内的消息和 Todo，`store` 保存跨会话的用户记忆。示例使用进程内存储。需要在进程重启后恢复数据时，可在创建 Agent 时传入持久化的 LangGraph checkpointer 和 Store。

这三个中间件可以按需选用，也可以与 `SkillsMiddleware`、`SubagentsMiddleware` 一起注册。`MemoryContext` 支持 `active_skills`，因此应用仍然可以为当前请求显式选用 Skill。异步调用用 `ainvoke` 并传入相同的配置与上下文。

## Token 预估

在 Agent YAML 中设置 `token_estimation: true` 即可开启。用 Python 创建 Agent 时，导入 `harness.middleware.TokenEstimationMiddleware`，把 `TokenEstimationMiddleware()` 放在修改模型请求的中间件之后。

每轮 Agent 聊天模型调用前，中间件在本地估算系统提示、消息历史和可用工具定义的输入 token 数。消息文本以 LangChain 的每 4 个字符约 1 个 token 为基准，汉字和全角字符按每字符约 1 个 token 估算。图片使用固定估值，实际 token 数取决于模型的分词器。

```python
for event in agent.stream(
    {"messages": [{"role": "user", "content": "起草发布说明。"}]},
    stream_mode="custom",
):
    if event.get("type") == "token_estimate":
        print(event["estimated_input_tokens"])
```

异步应用可用 `astream` 读取同样的事件。

## Token 用量

每次调用 Agent 时，把一个新的 `TokenUsageCallbackHandler` 加入 LangChain 的 `callbacks`。它记录主 Agent、子 Agent、摘要模型和工具内通过 LangChain 调用的聊天模型。同步、异步和流式入口都使用同一配置。用 `with` 包住调用或整段流式迭代，退出时会归档仍缺少结束回调的模型调用。

下面以已配置 checkpointer 的 Agent 为例。

```python
from agent_harness.usage import TokenUsageCallbackHandler

with TokenUsageCallbackHandler() as usage:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={
            "configurable": {"thread_id": thread_id},
            "callbacks": [usage],
        },
    )
report = usage.report()
print(report.total, report.reported_calls, report.missing_usage_calls)
```

- `report.total` 汇总模型已报告的输入、输出和总 token 数，并保留可用的缓存读取、缓存写入、推理 token 等明细。明细包含在输入或输出 token 数中，汇总时无需再次相加。
- `report.calls` 按记录归档的顺序提供模型调用明细，可按 Agent 名称、供应商、模型、调用来源或用途分析消耗。流式调用合并片段后记一次。识别出的 LangChain 本地响应缓存命中标记为 `cache_hit`，实际发往供应商的 prompt cache token 仍计入用量。
- `missing_usage_calls` 统计用量缺失且未识别为本地缓存命中的调用。使用流式模式时，应按模型适配器的配置开启用量上报。要在报错或取消后保存报告，可在包住 `with` 的 `try/finally` 中读取 `usage.report()`。
- 应用可以将用量记录连同自己的请求 ID 和 `thread_id` 写入持久化存储，按 `call.run_id` 幂等写入，再按会话汇总。同一个会话开启下一轮时创建新的回调。历史消息随新请求发送给模型所产生的输入 token 已计入该次模型调用。

采集依赖 LangChain 聊天模型回调和适配器上报的 `AIMessage.usage_metadata`。工具直接调用供应商 SDK 时，需要由应用在 SDK 调用处采集。本地缓存识别依赖 LangChain 的回放标记。同一缓存项在原调用返回前被重放，且适配器使用供应商消息 ID 并省略 `llm_output` 时，回调可能把原调用也判为缓存命中。用量可映射到现有的 LLM span 字段。 [Tracing Schema](docs/tracing-schema.md#llm-调用)
