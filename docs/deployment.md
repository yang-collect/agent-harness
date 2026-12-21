# 部署与运维

本文覆盖 Agent Web 工作台在服务器上的部署、部署验证和日志排查。本地启动见 [README](../README.md)，YAML 配置见 [YAML 配置](configuration.md)，运行时行为与设计决策见 [运行时设计](runtime-design.md)。

## 在服务器上部署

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

## 验证部署

在应用所在主机运行以下命令。首条请求应返回 `{"mode":"demo"}` 或 `{"mode":"model"}`，其余两条应能读取页面和静态脚本。使用远程入口时，再通过该入口打开工作台并发送一条消息，确认回复能逐段显示。

```bash
curl -fsS http://127.0.0.1:8000/api/info
curl -fsS -o /dev/null http://127.0.0.1:8000/
curl -fsS -o /dev/null http://127.0.0.1:8000/static/app.js
```

API 通过 `POST /api/sessions` 创建会话，通过 `GET /api/sessions/{id}` 读取状态。`POST /api/sessions/{id}/run` 接收 `message`、`resume` 或 `retry` 三种操作中的一种，通过 SSE 返回 `delta`、`error` 和最终的 `state` 事件。恢复时在 `resume` 中按待处理事项的 ID 提交批准、拒绝或澄清答案。

发送消息时可同时提交 `attachments`，每项包含 `document_id` 和已发布的 `generation`。只提交附件也可以发起对话，服务端会请求概述文档。会话状态中的对应用户消息包含附件名称和版本引用。 [文档处理流水线](document-processing-pipeline.md)

SSE 连接空闲时每 15 秒发送一条注释心跳，代理读超时应长于心跳间隔。断开后，本次执行会在服务进程内继续：`GET /api/sessions/{id}` 的 `busy: true` 表示仍在执行，此时向同一会话再次提交会收到 409，工作台会自动读取会话状态，恢复已提交的消息和待办事项。输出窗口与帧合并策略用 `--sse-flush-interval-ms` 调整，设计见 [运行时设计](runtime-design.md#sse-输出与断连)。

CLI（`python main.py` 或 `start.sh`）启用文档库时，最多等待 worker 就绪 10 秒。停机时 HTTP 响应、后台 Agent 执行和文档 worker 按分级时限收尾，遗留任务由 PostgreSQL 租约到期接管。各时限和嵌入宿主的退出控制见 [运行时设计](runtime-design.md#停机时限)。

## 日志与排查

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

需要查看单轮的模型、工具和审批过程时，向 Langfuse 导出 trace。工作台通过全局 YAML 的 `telemetry` 配置向 Collector 发送 trace 和结构化日志，默认地址为 `http://127.0.0.1:4318`。Collector 把 trace 转发到 Langfuse，把结构化日志写到 Collector 容器日志。直连 Langfuse 使用 `LANGFUSE_BASE_URL`、`LANGFUSE_PUBLIC_KEY` 和 `LANGFUSE_SECRET_KEY`。Uvicorn 访问日志和 Python 异常堆栈仍在应用进程的日志中。 [观测部署与验证](../deploy/observability/README.md)

从浏览器 **Network** 的会话请求路径或创建会话返回的 `id` 取得会话 ID。用它在 Langfuse 的 **Sessions** 中定位会话，打开对应执行，检查模型、工具步骤与耗时。每次恢复或重试都有自己的 `harness.run.id`，用相同的 `harness.turn.id` 串起同一轮。排查 Collector 时，在仓库根目录运行以下命令。

```bash
docker compose --project-directory deploy/observability ps
curl -fsS http://127.0.0.1:13133/
docker compose --project-directory deploy/observability logs --since=30m otel-collector
```

在 Collector 日志中按 `harness.thread.id` 查会话，或按 `Trace ID` 对照 Langfuse 的单次执行。优先查看 `harness.run.finished` 的结果和耗时，以及 `harness.step.failed` 的失败原因。若刚发送的消息在两处都找不到，先检查应用是否已带 OTLP 配置重启，以及 Collector 是否健康。若 Collector 有日志但 Langfuse 缺 trace，再检查 Collector 的导出错误、项目密钥和 Langfuse 服务状态。 [追踪与日志字段](tracing-schema.md)
