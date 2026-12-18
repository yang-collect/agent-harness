# Python 端架构审查修正计划

**目标**　逐项修复 Python 端审查确认的问题。每项先固定可观察行为，再调整持有该状态或规则的模块。

**架构**　FastAPI lifespan 持有 worker 和会话运行的生命周期。会话层维护展示历史，LangGraph 检查点维护模型上下文和恢复状态。文档模块集中解析器选择、索引可见性和模型批次预算，Agent 装配集中配置解析与资源持有。

**技术栈**　Python 3.13、FastAPI、Uvicorn、LangChain、LangGraph、SQLAlchemy、PostgreSQL 和 `unittest`。

**依据**　2026 年 12 月 18 日 Python 架构审查，以及仓库中已有的接口、部署和验收约定。 [工作台接口](../../../README.md) · [文档流水线](../../document-processing-pipeline.md) · [遥测约定](../../tracing-schema.md) · [既有 SSE 计划](2026-12-17-agent-server-streaming-workers.md) · [既有文档修复计划](2026-12-18-document-review-fixes.md)

## 实施记录

| 任务 | 已落地 |
| --- | --- |
| A1–A2 | 停止后拒绝接单，在线程实际写入前检查。HTTP 排空 5 秒，后台 Agent 收尾 30 秒。 |
| B1–B2 | 按消息 ID 维护展示历史，集中编码附件引用、展示原文和回退标题。 |
| C1–C3 | 统一解析器注册，默认检索一次查询，外接索引批量验证，富化批取并分批调用模型。 |
| D1–D3 | 兼容重复嵌套流命名空间，在线程中准备同步资源并在取消时收尾，统一检查点校验。 |
| D4–D6 | 保留工具失败归因，历史工具名称失配时告警，配置加载使用轻量类型和默认值。 |

轮询上下文持有后台任务，向提交接口提供线程安全的停止事件。显式注入的索引都按 `Index.candidates()` 协议调用。内置 Wiki 使用 `[chunk:ID]` 并校验引用。

临时 PostgreSQL 下执行 201 项测试，200 项通过。真实 PaddleOCR 验收因缺少服务跳过。六个 LangGraph 示例均运行成功，Ruff 检查通过。

## 实施顺序与约束

1. 先落地 A1，再处理 A2 和 B1。三项直接影响任务接单、服务停机和会话历史。
2. B2 接在 B1 之后，复用 B1 的展示投影。C1 至 C3 各自交付，C2 与 C3 都用本地 PostgreSQL 验收。
3. D1 至 D6 逐项做合约测试。D2、D3、D5 和 D6 都会触及 Agent 装配或配置，按编号整合，合并后验收原生 MCP、云端 Skill 和无遥测运行。

- 延续单进程会话生命周期、`message`、`resume`、`retry` 请求模型和 `delta`、`error`、`state` SSE 事件。
- 延续文档幂等键、固定版本、历史原件、租约和外接 `Index` 协议。以当前 PostgreSQL schema 验收。
- 测试先证明旧代码出现预期差异，再验证最小改动。使用本地模型替身、临时 PostgreSQL 和回环端口。真实 PaddleOCR 沿用单独的验收入口。

## A. 服务生命周期

### A1 · P1 让文档接单反映 worker 的存活状态

**文件**　`server/documents.py` 负责轮询与文档路由，`server/app.py` 负责启动绑定，`tests/test_documents.py` 负责故障和恢复用例。

- [x] 用可控的 `run_once()` 替身分别模拟一次 `OperationalError`、一次连接池超时和立即抛出的非数据库异常。断言前两种情况能继续认领任务，后一种情况即时记录异常且进程内提交、上传和重解析均返回 `503`。同时断言已发布文档的读取仍可用、接单被拒绝时未写入任务。
- [x] 让 `poll_documents()` 持有后台任务，由 `create_app()` 将线程安全的停止事件和文档路由接入同一个 lifespan。轮询保留可恢复数据库错误的退避，遇到其他 `Exception` 时记录堆栈并结束轮询。提交类路由共用一个可用性检查，在进入写入前检查任务是否结束，错误码用 `worker_unavailable`。关闭时唤醒轮询并等待当前 `run_once()` 收尾。
- [x] 运行 `.venv/bin/python -m unittest tests.test_documents -v`。用临时 PostgreSQL 加跑接受任务、进程内轮询和既有发布用例，确认正常请求仍返回 `202`，现有租约重试流程照常工作。

### A2 · P2 给 HTTP 排空设置有限时间

**文件**　`main.py` 负责 Uvicorn 启动参数，`tests/test_server.py` 覆盖真实 ASGI 停机顺序，`README.md` 记录两个阶段的时限。

- [x] 用本地 Uvicorn、活跃 SSE 客户端和可取消的阻塞测试图，验证发起停机后即使客户端保持连接，服务也进入 lifespan shutdown。缩短测试中的两个宽限并使用事件同步，断言先解除订阅，再按应用宽限取消尚未完成的执行。继续覆盖用户主动断开时后台执行只发生一次。
- [x] 在 CLI 传入 `timeout_graceful_shutdown=5`，保留 `WorkspaceSessions.shutdown()` 现有 30 秒后台执行宽限。文档说明两段时间先后生效，并区分运行收尾与取消后的资源清理。
- [x] 运行 `.venv/bin/python -m unittest tests.test_server -v`，验证活跃 SSE 场景和现有断线、心跳、终态测试。

## B. 会话展示

### B1 · P2 让展示历史独立于摘要后的模型上下文

**文件**　`server/sessions.py` 持有会话展示记录与状态投影，`tests/test_server.py` 覆盖摘要、重试和恢复。

- [x] 用摘要阈值很低的真实图和固定模型跑三轮，首轮带已发布版本的附件。断言最终 SSE `state` 和 GET 均保留首轮问题及附件版本，摘要文本未被作为用户发言展示。覆盖审批恢复、执行失败后的重试、摘要后同一条工具消息更新以及两个会话之间的隔离。
- [x] 在 `Session` 按消息 ID 保存已进入图状态的展示投影，复用 `_public_state` 原有角色与字段转换。运行侧同时消费 `messages` 和 `values` 流，前者用于当前 SSE 增量，后者用于从已应用的状态增量合并可见消息。合并时排除摘要生成的合成消息，以消息 ID 覆盖已有记录，稳定保留位置及已从上下文裁掉的历史。新用户消息在传给图前分配稳定 ID。最终用同一投影合并一次检查点中的可见消息，`pending` 和 `can_retry` 仍直接读检查点。
- [x] 运行 `.venv/bin/python -m unittest tests.test_server tests.test_telemetry -v`，再用本地 PostgreSQL 运行 `tests.test_documents.FormatAndHTTPTests.test_chat_passes_pinned_attachment_text_and_keeps_message_history`。检查工具结果裁剪仍反映到同 ID 的展示记录，失败的入参校验未产生消息，重试与恢复未重复插入用户消息。

### B2 · P2 统一附件消息的构建和读取

**文件**　新增 `server/chat_messages.py` 持有附件消息约定，`server/documents.py` 保留文档 HTTP 路由，`server/sessions.py` 和 `server/demo.py` 共用消息读取与标题回退。

- [x] 用真实路由发送仅附件消息，再询问“上一条”。断言 Demo 回答包含附件标题，API 中的用户 `text` 仍为空字符串，`attachments` 仍返回固定的 `document_id`、`generation` 和 `title`。验证带问题的附件消息优先展示原问题，普通文本直接展示，附件未发布或不可用分别沿用现有的 404 和 503。
- [x] 将 `ChatAttachment`、附件消息的发布版本读取、`HumanMessage` 编码和 `read_user_message(message: HumanMessage)` 移到 `server/chat_messages.py`。读取函数返回用户原文和附件引用，供 B1 投影、标题和 Demo 共用。仅附件时标题取首个附件名，Demo 使用同一规则。附件读取抛出领域错误，由 `server/app.py` 的会话路由将其转为 HTTP 响应。
- [x] 运行 `.venv/bin/python -m unittest tests.test_server -v`，并在 PostgreSQL 下复跑文档附件集成用例。核对正文仍只进入模型消息，展示记录只保存文字和引用。

## C. 文档选择与批处理

### C1 · P2 先确定解析器身份，再生成默认格式

**文件**　`harness/documents/pipeline.py` 负责注册和选择，`server/documents.py` 负责能力展示，`tests/test_documents.py` 覆盖选择与实际执行。

- [x] 注册同名同版本、声明 `txt` 和 `custom` 的两项解析器，断言能力接口、提交和 worker 对该身份得出一致结论。另用自定义解析器覆盖同身份内置解析器，验证自定义优先以及非默认解析器可显式选择。
- [x] 保留现有顺序中第一个 `(name, version)` 作为规范实例，从规范集合生成 `default_parsers` 和能力列表。第二个同身份实例声明的额外格式不进入默认集合。worker 继续按持久化的 `(name, version)` 读取该实例。
- [x] 使用临时 PostgreSQL 运行 `.venv/bin/python -m unittest tests.test_documents -v`，核对新轮次固定所选版本，旧轮次仍能通过原身份解析。

### C2 · P2 集中检索可见性和批校验

**文件**　`harness/documents/index.py` 定义搜索可见的候选查询，`harness/documents/pipeline.py` 负责搜索编排，`tests/test_documents.py` 覆盖结果及查询次数。

- [x] 用 PostgreSQL 和测试外接索引分别构造多个候选指向同一块、候选分数并列、旧版本、停用文档和未提交索引条目。断言两条路径都按块去重并按分数降序、块 ID 升序返回。用 SQLAlchemy 查询事件验证默认路径按一次查询返回，外接路径的可见性查询次数按批增长。额外覆盖一整批无有效候选后仍能继续取得 `k` 个结果。
- [x] 共享活动版本、范围、启用状态和提交标记的查询条件。默认 PostgreSQL 在原读事务内按 `chunk_id`、`parent_id` 聚合最高分，再排序并取前 `k`。外接 `Index.candidates(scope, query)` 保持现有协议，按顺序每批至多 100 个 ID 批量回表，按原候选顺序组装、去重，直到够 `k` 个或迭代结束，并在结束时关闭迭代器。
- [x] 使用临时 PostgreSQL 运行 `.venv/bin/python -m unittest tests.test_documents -v`，核对历史证据回读、外接索引和搜索 API 响应形状。

### C3 · P2 批量读取富化输入，限制摘要和 Wiki 请求大小

**文件**　`harness/documents/worker.py` 负责按租约读取块，`harness/documents/adapters.py` 负责模型输入预算和多批生成，`tests/test_documents.py` 覆盖租约、顺序和模型请求。

- [x] 用固定输入预算的模型替身提交超过两个批次的中英文文档，覆盖有序块 ID、OCR 块、单块超预算和中间结果超预算。断言每次模型请求都受限，Wiki 合并后出现的引用 ID 都来自原输入。模拟一个块在当前版本不可读，断言仍按 `LeaseLost` 退出。通过 SQLAlchemy 事件确认每个任务批量查询块。
- [x] 按当前发布版本、块 ID 和提交标记一次取回 `_enrich()` 所需的行，按 `lease.payload` 恢复顺序并严格校验缺失。内置 `chat_adapters()` 增加可选的 `max_input_tokens`，优先使用显式值，其次 `model.profile["max_input_tokens"]`，缺失时用保守默认值 `4096`。计入系统提示和序列化后的用户消息，为中间归并保留余量，并使用本地估算。按阅读顺序分片并归并，每个分片沿用原块 ID。合并层同样检查预算并逐层缩减分组，无法在预算内安全缩小时返回可定位的任务错误。保留小文档单次调用以及外部 `Adapters` 回调签名。
- [x] 使用临时 PostgreSQL 运行 `.venv/bin/python -m unittest tests.test_documents -v`。小文档、分批大文档、旧任务载荷及现有派生索引验收分别通过。

## D. Agent 装配与遥测

### D1 · P2 让遥测保留 LangGraph 流协议

**文件**　`harness/agents/execution.py` 负责追加内部观测，`tests/test_telemetry.py` 覆盖流形状和观测事件。

- [x] 在外层图节点内比较启用和关闭遥测的结果。分别覆盖省略 `config`、显式透传 `config`、`version="v2"` 和 `subgraphs=True`，断言公开流模式与帧形状一致。让嵌套图产生一个工具错误，断言其本层恰好记录一次 `harness.tool.error_result`。
- [x] 用原始调用参数解析上游默认 `stream_mode`，用合并后的运行配置安装回调并识别当前运行的 `checkpoint_ns`。无命名空间帧按本层处理，携带命名空间的帧只在其等于本次运行命名空间时触发本层观测。调用方未订阅 `updates` 时仍过滤该内部观测模式。
- [x] 运行 `.venv/bin/python -m unittest tests.test_telemetry tests.test_call_limits tests.test_mcp -v`，覆盖同步与异步入口、预算和工具结果归因。

### D2 · P2 把异步装配中的同步资源 I/O 移出事件循环

**文件**　`harness/agents/configured.py` 分开执行同步资源准备与图装配，`server/app.py` 加载全局 YAML，`tests/test_config.py` 覆盖工作线程和资源退出。

- [x] 用线程事件阻塞一个模拟 Nacos 客户端并同时运行事件循环中的另一任务，断言后者能在 Nacos 解除阻塞前推进。覆盖取消构建期间的资源释放、第二个子 Agent 准备失败时回收先前资源、成功构图后云端 Skill 文件直到退出仍可读。
- [x] 同步和异步入口共享按定义准备 Prompt 与 `SkillRegistry` 的逻辑。异步入口使用工作线程读取 YAML、下载 Prompt、打开和关闭 Skill 资源，使用一个资源栈持有这些同步资源，等待正在进行的同步操作结束后再清理。模型工厂、图编译、原生 MCP 会话继续在调用循环装配。FastAPI 将 lifespan 里的全局 YAML 读取一起移到工作线程，沿用 `global_settings` 避免二次解析。
- [x] 运行 `.venv/bin/python -m unittest tests.test_config tests.test_nacos tests.test_mcp tests.test_server -v`，验证本地回退、云端优先、失败清理与异步 MCP 生命周期。

### D3 · P2 统一澄清和工具审批的检查点校验

**文件**　`harness/agents/configured.py` 管理执行范围前置条件，`tests/test_config.py` 覆盖同步和异步入口。

- [x] 对启用澄清和启用审批的配置分别传入 `None`、`False`、`True` 和 `InMemorySaver()`。断言前三项在构建阶段报带有对应字段名的 `ConfigError`，最后一项能触发中断并恢复。覆盖未启用这两项功能的既有配置。
- [x] 在 `_validate_execution_scope()` 统一判断实际 `BaseCheckpointSaver`，将同一判断用于启用澄清和审批的顶层配置，保留各自错误字段以及子 Agent 的现有限制。
- [x] 运行 `.venv/bin/python -m unittest tests.test_config tests.test_clarification tests.test_tool_approval -v`。

### D4 · P2 保留工具已分类的错误原因

**文件**　`harness/middleware/tool_errors.py` 与 `tests/test_tool_errors.py`。

- [x] 测试工具直接返回已分类的 `timeout`，断言结果保留 `kind` 和 `exception_type`，正文仍用固定的超时提示。分别覆盖缺少元数据、未知分类和错误调用 ID，确保使用现有回退路径。
- [x] 在 `_attribute_message()` 从同一调用的结果读取有效的已有分类，用已知分类集合校验 `kind`。工具、来源和子 Agent 归属继续由当前调用解析，避免透传原始错误正文。运行 `.venv/bin/python -m unittest tests.test_tool_errors tests.test_mcp -v`。

### D5 · P2 对工具历史策略的未知名称发出告警

**文件**　`harness/agents/configured.py` 与 `tests/test_config.py`。

- [x] 覆盖本地注册名称、MCP 别名、中间件工具和过期名称。断言前三种识别成功，过期名称出现一次包含 Agent 路径和配置字段的告警。若检查点仍有该历史名称，裁剪规则仍能命中。
- [x] 复用装配时已解析的模型可见名称集合检查 `tool_history.groups`。未知名称告警后仍保留原策略，以兼容历史工具名。运行 `.venv/bin/python -m unittest tests.test_config tests.test_middleware -v`。

### D6 · P3 缩小 YAML 配置的运行时依赖

**文件**　`harness/config.py` 只消费轻量规则和默认值，`harness/llm.py` 继续提供公开模型入口，`harness/middleware/tool_output.py` 和 `harness/tools/docker_sandbox.py` 复用同一默认值。`tests/test_config.py` 和 `tests/test_llm.py` 验证兼容性。

- [x] 在新 Python 进程导入 `harness.config`，断言它能加载正常 YAML，且 `harness.middleware`、`harness.tools`、`langchain` 和 `langgraph` 未被带入。核对模型连接校验与现有 Docker、工具输出默认值，验证 `from harness.llm import LLMConfig` 仍可用。
- [x] 把这两类默认值定义到 `harness/_internal/defaults.py`，纯 `LLMConfig` 放到 `harness/_internal/llm_config.py`，由 `harness.llm` 继续导出。配置模块直接使用轻量定义，工具实现复用默认值。保持现有数值和 YAML 字段。
- [x] 运行 `.venv/bin/python -m unittest tests.test_config tests.test_llm tests.test_tools tests.test_tool_output tests.test_mcp -v`。

## 合并验收

- [x] 在临时 PostgreSQL 环境执行 `TEST_DOCUMENTS_DSN=<临时实例连接串> .venv/bin/python -m unittest discover -v`。上一轮基线为 180 通过，1 项真实 PaddleOCR 验收因缺服务跳过。核对所有新增用例通过，确认其余跳过均有明确原因。
- [x] 复跑 `examples/langgraph_agent_patterns.py all`，检查六个示例正常结束。复核文档工作台的提交和附件、会话摘要与恢复、LLM/MCP 工具错误、可选遥测前后等价。
- [ ] 如有真实 PaddleOCR 服务，按现有文档步骤执行 `tests.test_documents.FormatAndHTTPTests.test_live_hybrid_pdf_preserves_scan_table_and_indexes_figure_labels` 并单独记录结果。 [真实服务验收](../../document-processing-pipeline.md#验收)
