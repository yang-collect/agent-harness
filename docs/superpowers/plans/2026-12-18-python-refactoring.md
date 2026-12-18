# Python 端重构计划

> 每个任务从现有入口验证行为，再调整规则或状态的所有者。新增对象只承载已有职责或明确的输入输出约定。

**目标**　集中维护文档状态、搜索索引生命周期和工具身份，给聊天附件一个稳定且有读取上限的接口。

**架构**　`DocumentPipeline` 继续提供提交、处理和查询入口。文档工作流集中管理轮次和租约的数据库变更，Worker 负责安排执行并调用适配器。Agent 装配按角色解析工具身份，限额、审批、错误归因与遥测使用同一份信息。 [文档设计](../../document-processing-design.md) · [工作台配置](../../../README.md#yaml-配置) · [Bug 修复计划](2026-12-18-python-bug-fixes.md)

## 实施顺序和交付范围

| 任务 | 前置条件 | 交付边界 |
|---|---|---|
| R1 文档状态与 Worker 依赖 | Bug B1 和 B5 | 生命周期 SQL 的归属和依赖方向 |
| R2 退役被替换版本的检索索引 | R1 | 发布事务和可重试清理 |
| R3 聊天附件 | Bug B5 | 限量查询、原文顺序和聊天消息契约 |
| R4 工具注册和来源 | Bug B2 和 B3 | 工具身份、别名、策略与遥测 |

- R3 与 R4 可独立验收。涉及同一文件的文档任务按 R1、R2、R3 顺序合并。
- 项目尚未正式发布。接口、配置和 schema 可以直接调整，同一任务内更新仓库里的调用方、客户端、示例、文档和测试。数据库验收从新 schema 开始，使用本轮实现创建的数据覆盖历史发布版本、检查点和队列恢复。

## R1 · 集中文档轮次、快照和租约操作

**文件**　新增 `harness/documents/workflow.py`，持有状态变更及租约约定。修改 `harness/documents/pipeline.py`、`harness/documents/worker.py`、`tests/test_documents.py`。

- [x] 先固定状态转换行为。扩充 `PipelineTests.test_supersession_cancellation_and_lease_takeover`，断言新轮次与主任务同事务可见，旧任务在被替换或取消后无法续租、结算或发布。新增 `PipelineTests.test_remote_snapshot_binding_keeps_revision_and_parser_on_retry`。用下载与解析替身断言绑定后的重试复用原件版本与已固定的解析器，失败期间仍可读取活动版本。
- [x] 运行上述用例和现有并发认领用例，记录重构前基线。逐段移动 `_new_attempt()`、`_stop_tasks()` 和取消逻辑，以及 Worker 的 `_assert_lease()`、`_attempt_state()`、`_settle()` 与远程快照绑定所用 SQL。`workflow.py` 只依赖 schema、Store 和领域数据。将供双方使用的进行中状态、任务结算状态、数据库时钟集中在这里。
- [x] 在 `workflow.py` 定义内部 `DocumentWorkflow(store: Store, *, clock: Callable[[], float] | None = None)`，并维护 `Lease`、`LeaseLost`。`new_attempt()`、`cancel_attempt()`、`assert_lease()`、`bind_snapshot()`、`settle_task()` 和 `now()` 接收现有事务的 `Connection`，由提交、认领或执行步骤决定事务边界。保留先拿文档锁、再读当前轮次、版本和租约序号的顺序。远程下载和模型、索引 I/O 继续放在数据库锁的作用域外。
- [x] 将 Worker 构造改成显式依赖 `workflow`、`store`、现有 `Index`、`Adapters`、已注册解析器映射、解析器选择函数、下载函数和原件大小上限。把 `Worker` 对 `DocumentPipeline` 的回指移除。复用当前解析器映射和选择逻辑，保留 B1 的失败恢复 savepoint。Worker 继续选择阶段和推进后续任务，事务层处理状态校验与更新。
- [x] 运行 `uv run --locked python -m unittest tests.test_documents -v`。核对幂等请求、旧租约结果拒绝、撤销、远程原件固定和历史证据用例。复查下载与索引替身执行时无文档行锁。

## R2 · 给被替换版本的检索条目增加退役流程

**文件**　修改 `harness/documents/schema.py`、`harness/documents/workflow.py`、`harness/documents/worker.py`、`harness/documents/index.py`、`tests/test_documents.py` 和 `docs/document-processing-design.md`。

- [x] 新增 `PipelineTests.test_replacing_generation_retires_search_entries_but_preserves_evidence` 和 `PipelineTests.test_external_index_retirement_retries_delete_and_covers_late_write`。分别用 PostgreSQL 全文索引和现有 `ExactIndex` 替身验证。覆盖新版本发布失败时仍可搜索当前版本、切换后仍可读取上一版本的证据、删除失败后重试及迟到写入。加一条 PostgreSQL 并发读用例，确认一轮默认全文查询读取同一活动版本。
- [x] 先运行新增用例，记录被替换版本的索引条目留存的失败断言。新增表 `retired_index_generations`，以 `generation` 为主键，保存 `next_cleanup_at`。切换活动版本的同一事务按 `generation` 幂等登记被替换且有索引的发布版本。
- [x] 保持搜索的活动版本过滤。默认 PostgreSQL 索引按退役版本删除 `index_items`，复用 `lexical_items` 的级联删除，然后在同事务移除退役记录。外部索引在事务外调用 `Index.delete_generation()`，成功后删除本地映射并每 300 秒再次清理该版本，覆盖已发出的迟到写入。失败时保留登记并重试。有界批次按 `next_cleanup_at` 和版本 ID 排序。发布版本、块、原件、附件引用、`task_outputs` 和证据继续保留。
- [x] 运行 `uv run --locked python -m unittest tests.test_documents -v`。逐项核对当前版本查询、历史证据及原件、多个 worker 重复清理和索引删除异常。

## R3 · 用限量查询提供聊天附件正文

**文件**　修改 `harness/documents/pipeline.py`、`harness/documents/types.py`、`server/chat_messages.py`、`server/documents.py`、`server/static/documents.js`、`docs/document-processing-pipeline.md`、`tests/test_documents.py` 和 `tests/test_server.py`。

- [x] 新增 `PipelineTests.test_read_attachment_text_limits_database_projection`。用大 Markdown、多个 OCR 块和历史发布版本固定截断结果。通过 SQLAlchemy 事件检查读取语句只选标题、文本片段和所需排序键，返回的字符数不超过参数。验证零预算仍检查范围和版本并返回标题。沿用 B5 的两页反序提交用例。
- [x] 先运行新增及现有附件用例。定义 `AttachmentText`，字段为 `title: str`、`text: str`、`truncated: bool`。新增 `DocumentPipeline.read_attachment_text(scope: Scope, document_id: str, generation: str, *, max_chars: int) -> AttachmentText`。使用同一只读事务检查范围及发布版本。标题取该版本保存值，缺省为现有的“未命名文档”。
- [x] 复用 B5 的排序表达式。数据库端按 Python `str.strip()` 的空白字符集合裁掉每段首尾空白，忽略空段，以两个换行符连接。用 PostgreSQL 的字符长度、按顺序累加长度和截取函数，只返回组成上限内正文所需的片段及一个额外字符。覆盖裁剪正好落在分隔符和 Unicode 字符之间的情况。预算耗尽后仍返回标题并检查版本。
- [x] 移除 `read_generation()` 和 `/generation` 的 `include_details` 参数，`/generation` 提供版本详情。为工作台详情页添加 `read_preview(scope: Scope, document_id: str, generation: str | None = None) -> dict` 和 `GET /{document_id}/preview?generation=…`，返回标题元数据、Markdown、资源链接及按原文位置排列的 OCR。预览与附件复用版本校验和读取顺序。同步修改 `documents.js` 的查询地址、HTTP 用例和 API 文档。验证扫描件和历史版本在工作台页面上仍能预览。
- [x] 在 `chat_attachment_message()` 把每个附件分到的剩余字符数交给新接口。继续按现有公式分配总正文预算 48,000 字符，使用已有截断提示和附件引用格式。
- [x] 运行 `uv run --locked python -m unittest tests.test_documents tests.test_server -v`。核对 404、附件不可用 503、仅附件、固定版本、会话历史与多附件预算。

## R4 · 每个角色只解析一次工具身份

**文件**　新增 `harness/agents/tool_registry.py`，解析配置别名与模型可见名称。修改 `harness/config.py`、`harness/agents/configured.py`、`harness/agents/subagents.py`、`harness/skills/middleware.py`、`harness/mcp/client.py`、`harness/community/telemetry.py` 和 `README.md`。测试使用 `tests/test_config.py`、`tests/test_call_limits.py`、`tests/test_tool_errors.py`、`tests/test_mcp.py` 与 `tests/test_telemetry.py`。

- [x] 新增 `ConfigTests.test_tool_alias_policy_uses_resolved_model_name` 和 `SessionTelemetryTests.test_host_mcp_tool_has_mcp_source_in_telemetry`。用宿主注册别名与 `BaseTool.name` 不同的工具，确认顶层 `mcp_tools` 标记、审批名称、错误归因和 trace 来源。再覆盖父子图使用相同可见名但来源不同、原生 MCP 的远端身份、注入工具冲突和未注册的历史裁剪工具名。以审批后再扣预算的用例固定执行顺序。
- [x] 先确认遥测来源用例失败。定义内部 `ToolRegistration`，字段为 `alias: str`、`name: str`、`source: Literal["tool", "mcp", "subagent"]`、`binding: BaseTool | Callable[..., Any] | MCPToolReference`。装配按角色生成注册项，限额、归因和审批从同一组注册项派生名称。用共用绑定逻辑为顶层和子图生成工具列表。保留 `MCPToolReference.route` 的既有校验与配置文件定位。
- [x] 保留单一的宿主 MCP 标记字段 `mcp_tools`，删除 `tool_errors.mcp_tools` 及其回退，将配置、文档和测试更新到该字段。由注入工具的所有者声明名称，澄清和任务笔记使用自己的 `tools`，委派和 Skill 由对应中间件提供名称。历史裁剪引用未注册名称时，在启动校验中指出 YAML 路径和具体名称。
- [x] 图装配时在工具元数据中写入 `harness.tool.source` 和原生 MCP 的服务别名、远端工具名。`BaseTool` 使用副本，宿主 callable 走 LangChain 的标准工具转换。遥测从同一个元数据字段读取来源，直接由 Python 构造的普通工具默认归类为 `tool`。
- [x] 运行 `uv run --locked python -m unittest tests.test_config tests.test_call_limits tests.test_tool_errors tests.test_mcp tests.test_telemetry -v`。核对 `tool`、`mcp`、`subagent` 分类、同名角色隔离和启动时配置校验。验证工具对象的元数据没有被原地修改。

## 合并验收

- [x] 对照四个任务的依赖，逐项记录通过的回归用例和对外契约。各任务以可单独审查的变更交付。
- [x] 在临时 PostgreSQL 的新 schema 中建立多版本文档和在途任务，验证历史证据与租约接管。运行 `uv run --locked --all-extras python -m unittest discover -v`，核对 Bug 计划中的回归项。
- [x] 运行 `ruff check --no-cache harness server deploy/documents tests main.py examples` 和 `git diff --check`。
- [ ] 使用文档中的单独命令完成真实 PaddleOCR 验收。 [验收命令](../../document-processing-pipeline.md#验收)

## 实施与回归记录

| 任务 | 基线与回归 |
| --- | --- |
| R1 | 移动状态操作前，4 项状态转换、快照和并发认领基线通过。重构后，远程下载与索引写入替身可以在执行期间锁住文档行，失效任务无法续租、结算或发布。文档套件 59 项，58 项通过。 |
| R2 | 两项新增用例复现旧索引留存和外部删除缺失。退役后，默认全文查询在并发切换和清理期间仍读取同一版本，历史版本、证据和原件继续可读。外部删除失败后在 10 秒后重新到期，成功后每 300 秒清理一次。独立审查补验了自定义 PostgreSQL 适配器和两个 worker 分别删除成功、失败的情况。 |
| R3 | 附件上下文按固定版本和剩余预算读取。SQL 投影用例验证正文字符上限和额外的截断探测字符。历史扫描件可通过 `/preview` 读取；会话测试覆盖仅附件、服务不可用和多附件预算。文档与服务端套件 86 项，85 项通过。 |
| R4 | 遥测用例先复现宿主 MCP 工具、子图普通工具与委派工具都缺少来源。注册表、审批与预算、错误归因、元数据隔离及原生 MCP 远端身份共 65 项专项测试通过。 |

Python 3.13.12 与临时 PostgreSQL 18.4 的独立 schema 中，全量测试运行 223 项，222 项通过，1 项真实 PaddleOCR 用例走单独验收。Ruff、`git diff --check` 和 `node --check server/static/documents.js` 通过。

已按部署文档启动本地 PaddleOCR 3.4.0 并执行专用用例。容器在 PP-StructureV3 加载权重和首次处理扫描件期间被 OOM 终止（退出码 137），测试停在扫描件可检索断言。
