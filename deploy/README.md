# Nacos 3.3 部署

Docker Compose 使用官方 `nacos/nacos-server:v3.3.0` 镜像，以单节点和内置 Derby 运行 Nacos。Prompt、Skill、用户及权限保存在 `nacos-data` 卷中。`docker compose down` 会保留该卷。

## 启动

首次部署时，从仓库根目录运行以下命令。后续启动沿用同一个 `.env`。

```sh
cd deploy
(
  set -e
  set -C
  umask 077
  token=$(openssl rand -base64 32)
  identity_key=$(openssl rand -hex 16)
  identity_value=$(openssl rand -hex 32)
  printf 'NACOS_AUTH_TOKEN=%s\nNACOS_AUTH_IDENTITY_KEY=%s\nNACOS_AUTH_IDENTITY_VALUE=%s\n' \
    "$token" "$identity_key" "$identity_value" > .env
)
docker compose up -d --wait
```

打开 [Nacos 控制台](http://127.0.0.1:8080)，按首次启动页面的提示为 `nacos` 管理员设置密码，再登录。Compose 开启了控制台、管理 API 和客户端 API 鉴权。

默认只监听本机。将 Compose 运行在云主机上时，可通过 SSH 端口转发访问控制台，例如 `ssh -L 8080:127.0.0.1:8080 user@host`。需要共享访问时，可在私网或 HTTPS 反向代理后提供控制台和 HTTP API。`.env` 中的 `NACOS_BIND_ADDRESS`、`NACOS_CONSOLE_PORT`、`NACOS_HTTP_PORT` 可调整宿主机监听地址和端口。

## 管理 Prompt 和 Skill

在控制台创建或选择项目使用的命名空间，然后进入 **AI 注册中心**。

- **Prompt** 在 **Prompt 管理**中创建模板，填写 Prompt Key、内容和模板变量。在版本详情中提交草稿，审核通过后点击**发布**，确认版本已上线。
- **Skill** 在 **Skill 管理**中创建或上传 ZIP。包中保留 `SKILL.md` 及其引用的资源文件，`SKILL.md` 的 YAML 元数据包含 `name` 和 `description`。如果上传后显示草稿，在版本详情中提交，审核通过后点击**发布**。

客户端 HTTP API 默认位于 `http://127.0.0.1:8848/nacos`。使用有资源读取权限的账号向 `POST /v3/auth/user/login` 提交表单字段 `username` 和 `password`，取得 `accessToken`。读取请求使用 `Authorization: Bearer <accessToken>`，并传入 `namespaceId`。

| 资源 | HTTP 接口 | 查询参数 |
| --- | --- | --- |
| Prompt 模板 | `GET /v3/client/ai/prompt` | `promptKey` |
| Skill ZIP | `GET /v3/client/ai/skills` | `name` |

两个接口都支持通过 `version` 或 `label` 选择已上线版本。

## 接入 Agent Harness

将已发布的 `editor-summary` Prompt 和 `summarize` Skill 作为示例。用 Nacos 账号凭据配置 `NACOS_USERNAME` 和 `NACOS_PASSWORD`，把已有的 LangChain 聊天模型传给 `summarize`。

```python
import os

from langchain.agents import create_agent

from harness.community.nacosclient import NacosClient
from harness.skills.middleware import SkillsContext, SkillsMiddleware

nacos = NacosClient(
    "http://127.0.0.1:8848/nacos",
    namespace_id="public",
    username=os.environ["NACOS_USERNAME"],
    password=os.environ["NACOS_PASSWORD"],
)


def summarize(model, text):
    agent = create_agent(
        model,
        system_prompt=nacos.load_prompt("editor-summary"),
        middleware=[SkillsMiddleware()],
        context_schema=SkillsContext,
    )
    with nacos.open_skill_registry("summarize") as registry:
        return agent.invoke(
            {"messages": [{"role": "user", "content": text}]},
            context=SkillsContext(skill_registry=registry),
        )
```

`load_prompt` 返回原始模板，模板变量可由应用在传给 Agent 之前渲染。`open_skill_registry` 接受一个或多个 Skill 名称，注册表在 `with` 块内可读取正文和引用文件。每次调用这两个方法都会从 Nacos 重新读取，默认使用 `latest`，也可传入 `version` 或 `label`。使用 `ainvoke` 时，将 `await` 放在注册表的 `with` 块内。

[Nacos 3.3.0 发布说明](https://github.com/alibaba/nacos/releases/tag/3.3.0) · [Prompt 规范](https://github.com/alibaba/nacos/blob/3.3.0/specs/zh-cn/ai/prompt-spec.md) · [Skill 规范](https://github.com/alibaba/nacos/blob/3.3.0/specs/zh-cn/ai/skill-spec.md)
