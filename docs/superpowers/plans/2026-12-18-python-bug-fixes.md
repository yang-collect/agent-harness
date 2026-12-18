# Python 端 Bug 修复计划

> 本计划按任务独立验收。每项先记录修复前的失败表现，再验证修复后的输出和受影响的既有路径。

**目标**　修复审查确认的队列、Skill 作用域、限额遥测、文档输入预算、附件顺序和关停问题。

**依据**　上一轮已完成的 HTTP 排空、附件消息编码和摘要分批作为回归基线。项目尚未正式发布，改动可以直接更新仓库内的 Python 调用方、YAML、Web 接口及客户端。 [上一轮计划](2026-12-18-python-architecture-review-fixes.md) · [文档设计](../../document-processing-design.md) · [遥测约定](../../tracing-schema.md) · [工作台说明](../../../README.md)

**实施顺序**　B1 和 B2 优先，可独立实现。B3 至 B5 各自交付。B6 涉及 CLI 和部署生命周期，单独验收。文件级并行可安排 B1、B2、B3、B4 四项。B5、B6 与后续文档重构按 [重构计划](2026-12-18-python-refactoring.md) 的依赖顺序合并。

## 约束与验证环境

- Python 3.13，沿用 `unittest`、FastAPI、LangChain、LangGraph 和 PostgreSQL。使用仓库锁定的依赖版本。
- 文档测试使用独立临时 PostgreSQL。模型、OCR 和索引行为用现有测试替身，涉及进程退出的用例使用本地子进程。用事件和可控时钟推进测试，运行前后比较真实状态。
- 从新 schema 启动验收，使用本轮实现写入的文档和任务数据。继续验证幂等提交、固定文档版本、历史证据、任务租约和 SSE 断开后执行继续等产品行为。
- 本轮基线为 201 项测试，200 项通过，真实 PaddleOCR 验收因缺少服务跳过。交付时记录新增用例数量和剩余跳过项。

## B1 · P1 隔离图片动作结果和终态恢复失败

**文件**　新增 `harness/documents/text.py` 持有纯文本规范化。修改 `harness/documents/parsing.py`、`harness/documents/worker.py` 和 `tests/test_documents.py`。

- [x] 添加文本边界用例 `test_document_text_normalization_preserves_offsets`。断言 NUL 统一替换成 U+FFFD，码点长度和其他字符保持原值。用正常的 OCR 行、图片描述和视觉观察夹具确认正文、引用文本和动作记录一致。
- [x] 添加 PostgreSQL 用例 `PipelineTests.test_failed_image_recovery_does_not_block_other_tasks`。用测试替身让终态图片产物校验返回确定性数据错误，再处理同一库里的第二篇文档。断言第一条任务持久化为 `failed`，后续认领成功，关闭后重新打开流水线仍能处理待办。另测连接异常传播到现有重试路径，任务状态留给租约机制接管。
- [x] 先运行新增用例，记录失败断言。实现 `normalize_document_text(value: str) -> str` 并在主 Markdown、`_image_text()` 和 `_observation()` 共用。OCR 纯文本、逐行文字和描述在首次写入 `image_actions` 前完成规范化，恢复直接使用这些已校验的结果。
- [x] 在 `_retry_or_fail()` 用 SQLAlchemy savepoint 包住终态产物恢复。已识别的不可恢复数据错误回滚产物写入，随后在外层事务结算该任务、记录 `image_recovery_failed` 并检查阶段推进。连接异常、租约失效和未识别异常按现有路径处理。保留成功恢复的结果引用及已发布正文。
- [x] 运行 `uv run --locked python -m unittest tests.test_documents -v`。验收恢复、租约接管、失败后继续认领及证据坐标用例全部通过。

## B2 · P1 固定子 Agent 的 Skill 作用域

**文件**　修改 `harness/skills/middleware.py`、`harness/agents/subagents.py`、`harness/agents/configured.py`、`tests/test_subagents.py`、`tests/test_config.py` 和 `README.md`。

- [x] 新增 `SubagentsTests.test_role_skills_use_own_catalog_with_parent_invocation_context`。分别用 `invoke()` 和 `ainvoke()` 触发委派。父调用设运行级注册表和父级 `active_skills`，断言子模型看到角色目录，能加载角色 Skill，且角色提示词没有父级选择。覆盖同名 Skill 在两个注册表有不同正文、角色注册表为空、YAML 构建和并行兄弟角色。
- [x] 先运行测试，记录父目录覆盖角色目录的失败断言。在 `SkillsMiddleware` 添加仅关键字参数 `use_invocation_skills: bool = True`。设为 `False` 时，模型提示词、`load_skill` 和 `read_skill_resource` 都从该中间件绑定的角色注册表读取，显式选中的 Skill 视为空。
- [x] `SubagentsMiddleware` 为 `SubagentSpec.skills` 创建中间件时设 `use_invocation_skills=False`。YAML 装配给 `_build_parts()` 增加仅关键字参数 `is_subagent: bool = False`，递归构建子角色时设为 `True`。在原中间件位置传 `use_invocation_skills=not is_subagent`，保留 Skill、历史裁剪和估算的执行顺序。现有模型回调、预算和其他宿主上下文继续按 LangGraph 的方式传递。记录 Python 调用方直接装配 `SkillsMiddleware` 时可显式选择作用域。
- [x] 运行 `uv run --locked python -m unittest tests.test_subagents tests.test_skills_middleware tests.test_config tests.test_call_limits tests.test_telemetry -v`。核对委派提示词、资源读取、并行调用、全树预算和 trace 父子关系。

## B3 · P2 让遥测按实际预算结果计数

**文件**　修改 `harness/limits.py`、`harness/agents/execution.py`、`harness/community/telemetry.py`、`tests/test_telemetry.py` 和 `docs/tracing-schema.md`。

- [x] 新增 `SessionTelemetryTests.test_blocked_model_calls_are_excluded_from_executed_count`。用内存 Span 和日志导出器覆盖零预算、预算用尽前已有一次成功调用、并行子调用部分获准三种情况。断言拒绝的运行没有模型请求，`harness.model_calls` 只统计获准进入模型执行的调用，拒绝事件对应唯一回调 ID 且带限额维度和值。已有步骤 span 记录 `blocked` 和 `harness.executed=false`。
- [x] 先运行新增用例，记录零预算时计数为 1 的失败断言。让 `CallBudget` 在拒绝模型启动时按 `run_id` 记录 `CallLimitExceededError`，提供内部快照方法 `blocked_model_calls() -> dict[UUID, CallLimitExceededError]`。由 `_execution()` 将同一次运行的预算实例交给遥测。并发访问沿用预算锁，异步回调执行顺序沿用现状。
- [x] 在模型步骤结束和根运行收尾按 ID 处理拒绝，记录一次 `harness.limit.blocked`。有步骤 span 时在该步骤落标记，否则在根 span 记录事件。用已观测启动的模型 ID 与预算拒绝 ID 的差集计算模型计数。根运行因限额终止时记录 `blocked`，继续按各模型运行汇总用量和取消状态。调用者仍收到原有 `CallLimitExceededError`。
- [x] 运行 `uv run --locked python -m unittest tests.test_call_limits tests.test_telemetry tests.test_usage tests.test_mcp -v`。核对模型名、缓存用量、普通模型异常和工具预算均通过。

## B4 · P2 将输入预算应用到问题生成和图谱抽取

**文件**　修改 `harness/documents/adapters.py`、`tests/test_documents.py` 和 `docs/document-processing-pipeline.md`。

- [x] 添加 `PipelineTests.test_question_batches_preserve_chunk_ids_and_per_chunk_limit` 和 `PipelineTests.test_oversize_graph_input_is_rejected_before_model_call`。用测试模型检查最终序列化请求。覆盖多块、单块超长、中英文和 JSON 转义，断言问题归属原始块 ID、每块稳定去重并遵守原 `count`。图谱输入超出预算时返回 `enrichment_input_limit`，普通块正常生成。
- [x] 先运行两个用例并记录越界请求。复用 `chat_adapters()` 现有模型资料、默认 4096 和输出预留策略。给纯文本请求增加统一的 UTF-8 大小校验，包含提示词、JSON 和现有消息封装余量。此校验使用本地估算，文档继续按估算描述。
- [x] 问题生成以批次局部编号映射原始 `chunk_id`。需要切分时按 Unicode 码点切，按原顺序合并问题并限制每块 `count`。图谱抽取按单块处理，对本地预算容纳不了的输入返回 `enrichment_input_limit`。
- [x] 运行 `uv run --locked python -m unittest tests.test_documents -v`。摘要和 Wiki 的分批、原始引用以及已有索引问题去重用例同时通过。

## B5 · P2 按原文位置组织聊天附件的 OCR

**文件**　修改 `harness/documents/pipeline.py`、`harness/documents/worker.py` 和 `tests/test_documents.py`，新增文档包内部的 `reading_order.py` 持有查询排序规则。公共查询由 R3 接续使用。 [重构计划](2026-12-18-python-refactoring.md)

- [x] 添加 `PipelineTests.test_attachment_ocr_is_ordered_by_document_position`。准备两页已发布 OCR，测试夹具让后页先提交。断言附件按原文页序，文本上限较小时保留前页。覆盖资源位置缺失时的稳定顺序和历史版本读取。
- [x] 先运行用例确认提交顺序影响展示。在文档层以 `generation` 与 `image/<asset key>` 关联来源资源。定义 `reading_order()` 返回 SQLAlchemy 排序表达式，依次使用 `coalesce(chunks.span_start, assets.position) NULLS LAST`、`assets.seq NULLS LAST`、`chunks.kind`、`chunks.seq`、`chunks.id`。摘要和附件使用该排序，附件只选 OCR 块。保留存储中的 `chunks.seq` 作为提交顺序。
- [x] 运行 `uv run --locked python -m unittest tests.test_documents tests.test_server -v`。检查并发图片提交、证据回读、仅附件消息和会话历史。

## B6 · P2 让 CLI 内置文档 worker 在有限时间内退出

**文件**　修改 `main.py`、`server/app.py`、`server/documents.py`。新增 `server/document_worker.py` 持有 CLI worker 进程及其资源生命周期。修改 `tests/test_server.py`、`tests/test_documents.py` 和工作台部署说明。

- [x] 新增 `ServerTests.test_cli_shutdown_reaps_pending_document_worker` 和 `FormatAndHTTPTests.test_lease_can_be_reclaimed_after_worker_shutdown`。前者用受控子进程验证正常结束、卡住后结束、启动失败回收，以及停止期间已发布内容可读、提交返回 `503 worker_unavailable`。后者用现有假时钟确认遗留租约到期后可安全接管，先前发布版本仍可读取。保留真实 Uvicorn 的 SSE 关停用例。
- [x] 先运行新增用例记录内置线程无法按截止时间退出的表现。将 CLI 的文档轮询移入使用 `spawn` 启动的子进程。由 `main.py` 构造可序列化的启动配置，父进程持有查询及接单所用的流水线，子进程从同一配置构建自己的连接池、模型与适配器。通过进程间通道传配置和就绪状态。等待就绪最多 10 秒，超时与启动失败都回收子进程并报告启动异常。进程命令行和日志只记录公开字段。
- [x] 给 `create_app()` 增加仅关键字参数 `document_worker: Callable[[], AbstractAsyncContextManager[Event]] | None = None`。启用文档路由时由宿主显式传入 worker 管理器，CLI 传入进程管理器。替换 `tests/test_documents.py` 和 `tests/test_server.py` 中对 `poll_documents()` 的 patch，向 `create_app()` 注入受控的 worker 管理器。把轮询循环移到子进程入口，删除 Web 层的线程轮询。管理器提供接单路由共用的停写事件，子进程提前退出时立即置位。关停开始时置位并通知子进程停止认领，同时推进会话排空和 worker 退出。
- [x] 给文档子进程 5 秒正常收尾，之后发出终止信号，2 秒后仍未退出则强制终止并回收。Unix 平台的 worker 在报就绪前建立独立进程组，使适配器子进程也受该组管理。遗留运行交由 PostgreSQL 租约到期接管。等父侧 Web 请求和会话释放资源后再关闭其连接池。
- [x] 运行 `uv run --locked python -m unittest tests.test_server tests.test_documents -v`。验收 CLI 在测试设定的短期限内退出、worker 及启动的子进程已回收、HTTP 排空和后台 Agent 收尾均符合现行约定。README 分别列出三个阶段的时限和适用入口。

## 合并验收

- [x] 在独立临时 PostgreSQL 下设置 `TEST_DOCUMENTS_DSN`，运行 `uv run --locked --all-extras python -m unittest discover -v`。确认数据库集成覆盖图片恢复、附件以及重新认领。
- [x] 运行 `ruff check --no-cache harness server deploy/documents tests main.py examples` 和 `git diff --check`。
- [ ] 有真实 PaddleOCR 测试服务时，运行部署文档中的专用验收。记录版本、结果与仍需外部环境核对的项目。 [验收命令](../../document-processing-pipeline.md#验收)

## 实施与回归记录

| 任务 | 修复前观察 | 修复后验证 |
| --- | --- | --- |
| B1 | OCR、描述和视觉观察中的 NUL 触发 PostgreSQL `DataError`，终态产物写入错误也会阻塞下一次认领 | 正文、动作和引用使用相同的替换字符。损坏产物写入回滚，错误任务结算，连接错误保留待接管的租约。 |
| B2 | 同名 Skill 在同步、异步和 YAML 委派中都使用了父调用目录 | 各角色使用自己的正文和资源。空目录隐藏 Skill 工具。 |
| B3 | 零预算的模型调用被计为 1。启动回调在预算判断前取消也被计为 1 | 获准调用才计数。三种限额场景的拒绝事件按回调 ID 归档，取消保留原状态。 |
| B4 | 问题生成只发出一个超限请求，图谱直接调用模型处理超长块 | 问题按预算分批并回填原始块 ID。超长图谱输入在本地返回 `enrichment_input_limit`。 |
| B5 | 后页先提交时，附件先读取后页 | 附件和摘要按原文位置读取。截断保留前页，历史版本仍可生成对应附件。 |
| B6 | 卡住的线程拖住 lifespan。SIGTERM 后 Uvicorn 可在 CLI 外层清理前退出，取消 HTTP 的同步数据库操作仍可能在执行 | CLI 独立进程可正常退出、终止或强制终止，遗留租约到期可接管。应用在实际文档 I/O 和会话释放资源后关闭父连接池，已用真实 SIGTERM 核对。 |

Python 3.13.12、PostgreSQL 18.4 的临时实例中新增 11 项测试。全量运行 212 项，211 项通过，真实 PaddleOCR 用例走单独验收。Ruff 与 `git diff --check` 均通过。

真实服务使用 PaddleOCR 3.4.0、PaddlePaddle 3.3.1 和 PaddleX 3.4.2。PP-OCRv5 在扫描件中识别出 Copper，返回 21 行有效坐标。混合 PDF 专用用例在 PP-StructureV3 首次推理阶段遇到容器 OOM 退出，扫描件表格检索和示例 PDF 图中文字检索仍待完整验收。

B3 汇总时同时核对预算准入记录，覆盖遥测已观察到启动而预算回调尚未执行的取消。B6 追踪取消后的文档 I/O，涵盖普通文档请求和会话附件读取。宿主提供文档库但未配置 worker 管理器时，已发布内容可读，接单接口返回 503。
