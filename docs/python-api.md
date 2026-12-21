# Python 接入

本文介绍在应用代码中直接使用 harness 各组件的方式：模型适配、Skill、子 Agent、澄清、任务笔记、摘要与记忆，以及 Token 预估和用量采集。通过 YAML 装配 Agent 见 [YAML 配置](configuration.md)，运行时行为与设计决策见 [运行时设计](runtime-design.md)。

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

from harness.llm import LLMConfig, create_chat_model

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

from harness.skills import SkillRegistry
from harness.skills.middleware import SkillsContext, SkillsMiddleware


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

from harness.skills.cloud import CloudSkillsClient
from harness.middleware import MemoryContext
from harness.skills.middleware import SkillsMiddleware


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

from harness.agents.subagents import SubagentSpec, SubagentsMiddleware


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

在 Agent YAML 中添加 `task_notes: true`，或在 Python 的 `create_agent(...)` 中注册 `harness.middleware.TaskNotesMiddleware()`。发布说明示例同时启用了 `summary` 和任务笔记。 [示例配置](../examples/config/writer.yaml)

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

from harness.middleware import (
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

在 Agent YAML 中设置 `token_estimation: true` 即可开启。用 Python 创建 Agent 时，导入 `harness.middleware.TokenEstimationMiddleware`，把 `TokenEstimationMiddleware()` 放在修改模型请求的中间件之后。中间件在每轮模型调用前于本地估算输入 token 数，估算规则见 [运行时设计](runtime-design.md#token-预估)。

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
from harness.usage import TokenUsageCallbackHandler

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

采集依赖 LangChain 聊天模型回调和适配器上报的 `AIMessage.usage_metadata`；工具直接调用供应商 SDK 时需要由应用自行采集。缓存识别的边界和 LLM span 字段映射见 [运行时设计](runtime-design.md#token-用量采集)。 [Tracing Schema](tracing-schema.md#llm-调用)
