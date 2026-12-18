# Langfuse 观测部署

工作台通过 `harness.community.telemetry.open_otlp_telemetry` 配置导出，可直接向 Langfuse 上报 trace，也可经 OpenTelemetry Collector 上报 trace 和结构化日志。已有 Langfuse 实例时，可直接配置工作台。

## 直连 Langfuse

本地部署在仓库根目录运行以下命令。Compose 会启动 Langfuse web、worker 及其 PostgreSQL、ClickHouse、Redis 和 MinIO 依赖。

```sh
cd deploy/observability
sh init-env.sh
docker compose up -d --wait --wait-timeout 240 langfuse-web langfuse-worker
cd ../..
LANGFUSE_BASE_URL=http://127.0.0.1:13000 uv run --env-file deploy/observability/.env python main.py
```

已有实例时，从 Langfuse 项目设置获取 API keys，将下列变量配置到工作台进程的环境，然后运行 `uv run python main.py`。

```sh
export LANGFUSE_BASE_URL=https://cloud.langfuse.com
export LANGFUSE_PUBLIC_KEY='<项目公钥>'
export LANGFUSE_SECRET_KEY='<项目密钥>'
```

`LANGFUSE_BASE_URL` 填写实例基础地址，兼容 `LANGFUSE_HOST`。工作台向 `/api/public/otel/v1/traces` 上报追踪。需要单独上报结构化日志时，设置 `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`。

设置了 `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` 或 `OTEL_EXPORTER_OTLP_ENDPOINT` 时，追踪优先使用该 OTLP 地址。清除这两个变量后，完整的 Langfuse 直连配置会覆盖 YAML 中的追踪地址。若也要停止向本地 Collector 发送日志，移除全局 YAML 中的 `telemetry.endpoint` 并重启工作台。

## 通过 Collector 上报

在仓库根目录运行下面的命令。首次运行会生成只允许当前用户访问的 `.env`。后续启动复用该文件及 Docker 数据卷。

```sh
cd deploy/observability
sh init-env.sh
docker compose up -d --wait --wait-timeout 240
```

默认地址仅监听本机。

| 服务 | 地址 | 修改端口的环境变量 |
| --- | --- | --- |
| Langfuse UI | [http://127.0.0.1:13000](http://127.0.0.1:13000) | `LANGFUSE_PORT` |
| MinIO 对象入口 | `http://127.0.0.1:19090` | `LANGFUSE_MINIO_PORT` |
| Collector OTLP/HTTP | `http://127.0.0.1:4318` | `OTEL_HTTP_PORT` |
| Collector OTLP/gRPC | `127.0.0.1:4317` | `OTEL_GRPC_PORT` |
| Collector 健康检查 | [http://127.0.0.1:13133](http://127.0.0.1:13133) | `OTEL_HEALTH_PORT` |

工作台默认从 `config/global.yaml` 读取本地 Collector 地址和协议。回到仓库根目录运行 `sh start.sh`。更换端口时修改 `telemetry.endpoint`，容器内可使用 `http://otel-collector:4318`。工作台会追加 `/v1/traces` 和 `/v1/logs`。Collector 使用部署 `.env` 中的项目 API keys 将 trace 转发到 Langfuse，并在容器日志中输出结构化 OTLP 日志。指标管道保留接收计数。 [工作台全局配置](../../config/global.yaml)

```yaml
telemetry:
  endpoint: http://127.0.0.1:4318
  protocol: http/protobuf
```

部署时可用 `OTEL_EXPORTER_OTLP_ENDPOINT` 覆盖 YAML 地址，也可用 `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` 或 `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` 配置单个信号的完整地址。将 `OTEL_TRACES_EXPORTER` 或 `OTEL_LOGS_EXPORTER` 设为 `none` 可关闭相应信号。`OTEL_SERVICE_NAME` 可覆盖默认服务名 `agent-harness`。

## 验证

本地 Langfuse 首次启动会创建 `Agent Harness Local` 项目和管理员。使用 `admin@harness.local` 登录，密码取自 `deploy/observability/.env` 中的 `LANGFUSE_ADMIN_PASSWORD`。

在工作台新建会话，发送多轮消息，再用「计算」或「学习计划」触发审批或澄清。在 Langfuse 项目的 **Sessions** 中按会话 ID 查找。工作台 API 的 `id` 即 Langfuse 的 `sessionId`。每段执行对应一个 trace，审批、澄清和重试沿用原会话和 `harness.turn.id`。Trace 展开后可查看模型收到的消息、生成结果、工具调用和委派。

在模型 YAML 中设置 `provider`，可以按实际供应商筛选模型调用。通过 OpenAI 兼容协议接入智谱时，当前全局配置使用 `provider: zhipu`。需要在 Langfuse 中计算费用时，在 **Project Settings → Models** 为上报的模型名配置匹配规则，并用供应商实际费率设置 `input` 和 `output` 单价。Langfuse 在写入新记录时匹配价格。 [模型与费用配置](https://langfuse.com/docs/observability/features/token-and-cost-tracking)

使用 Collector 时，可在 `deploy/observability` 运行以下命令检查服务。Collector 日志中的 `Trace ID` 对应同一段执行。

```sh
docker compose ps
curl -fsS http://127.0.0.1:13000/api/public/ready
curl -fsS http://127.0.0.1:13133/
docker compose logs --tail=200 otel-collector
```

当前插桩会把消息、提示词和工具输入输出发送到配置的追踪端点。载荷内的常见凭据字段会被移除，自由文本和项目专用字段仍按原文采集。工作台会话与中断状态驻留在进程内，已导出的历史记录按 Langfuse 的留存配置保存。宿主使用持久化 checkpointer 时，可在 `open_agent(..., tracer=..., telemetry_logger=...)` 的运行配置 `configurable` 中传入稳定的 `thread_id` 和 `harness_turn_id`，恢复时复用该轮 ID。

在 `deploy/observability` 运行 `docker compose down` 停止服务。数据卷在下次启动时继续使用。

[追踪字段设计](../../docs/tracing-schema.md) · [Langfuse Docker Compose 部署](https://langfuse.com/self-hosting/deployment/docker-compose) · [Langfuse OTLP 接入](https://langfuse.com/integrations/native/opentelemetry)
