# Agent Harness

在工作台启用文档提交、后台处理和证据检索，见 [文档处理流水线](docs/document-processing-pipeline.md)。工作台与中间件的运行时行为和设计决策见 [运行时设计](docs/runtime-design.md)。

## 文档

- [部署与运维](docs/deployment.md)：服务器部署与 systemd、验证部署、日志与排查。
- [YAML 配置](docs/configuration.md)：全局与单 Agent YAML、原生 MCP 工具、内置工具与 Docker 沙箱、工具限额与审批、云端 Prompt 与 Skill。
- [Python 接入](docs/python-api.md)：LLM API 适配、Skill 目录、子 Agent、澄清、任务笔记、摘要与记忆、Token 预估和用量。

## langfuse 对话示例

![Langfuse 对话示例](pics/langfuse.png)

## Agent Web 工作台

工作台由一个 FastAPI 进程提供。浏览器从 `/` 加载页面、从 `/static/` 加载原生 JavaScript 和 CSS，再通过同源的 `/api/` 访问后端。部署时保留仓库中的 `server/static/`，启动 Python 服务即可同时提供前端和后端。

### 本地启动

准备 Python 3.13、[uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Docker Compose。在仓库根目录的 `.env` 中填写智谱的 `API_KEY`，再启动 Agent 工作台和文档服务。

```bash
sh start.sh
```

在工作台输入问题、添加附件，等服务端解析完成后一起发送。Agent 将问题和附件正文交给配置的模型，并流式返回回答。 [工作台](http://127.0.0.1:8000)

若切换供应商，修改全局配置中的 `api_key_env`、`base_url` 和模型参数，并安装对应协议的 extra。系统提示词和工具由 Agent YAML 定义。 [全局配置](config/global.yaml) · [Agent 配置](config/assistant.yaml) · [协议与依赖](docs/python-api.md#llm-api-适配)

只体验会话、工具调用和审批时，可以显式启动离线演示。

```bash
uv run --locked python main.py --global-config config/demo.yaml
```

用 `--agent-config` 指定其他 Agent YAML，用 `--port` 修改监听端口。服务固定监听 `127.0.0.1`。Langfuse 和 OpenTelemetry Collector 用于可选的观测，两套 Compose 可按需启动。Nacos 云端 Prompt 和 Skill 为预留接口，尚未接入调通。 [Nacos 部署](deploy/README.md) · [观测部署](deploy/observability/README.md)

在服务器上部署、验证部署和日志排查见 [部署与运维](docs/deployment.md)。
