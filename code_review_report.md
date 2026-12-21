# 仓库 Python 代码审查汇总报告

- **分支**：`fix/python-review-boundaries`（R1–R4 边界重构完成后）
- **审查日期**：2026-12-18（修复进展见文末第八节，更新于 2026-12-19）
- **审查范围**：`harness/`、`server/`、`main.py`、`deploy/documents/ocr/` 全部生产代码约 13.5k 行 + 对应测试抽查；跨包 import 结构核查
- **方法**：5 个并行子代理按模块深读全部文件，行号均来自实际读取内容；以 `docs/superpowers/plans/2026-12-18-python-refactoring.md`（R1–R4）与 `docs/document-processing-design.md` 为基准，计划明确要求的设计不计为问题；6 条最高优先级结论已逐条人工验证
- **审查原则**：高聚合、低耦合、适度抽象为主轴，兼顾真实 Bug / 异常 / 性能风险，不做风格吹毛求疵

## 一、总体结论

本轮 R1–R4 边界重构**质量高、目标如实达成**：文档状态机与租约 SQL 确实集中到 `workflow.py` 且依赖单向无环；Worker 显式依赖注入后无任何回指，"先锁文档、锁外 IO、写回前复核租约"的事务纪律在三条路径上贯彻一致；`tool_registry.py` 已成为工具身份唯一事实来源，限额/审批/错误归因/遥测全部从注册项或其写入的 metadata 派生；R3 限量查询、预算公式、preview 端点与计划完全一致。

**未发现 🔴 严重问题**。风险集中在**可观测性自身的可靠性**（遥测异常被静默吞没、无锁竞争、载荷无上限）与**异常语义流失**（失败路径丢堆栈、损坏文件错误码泛化），而非数据正确性。两条主线改进方向：① 先做半天量的 P0 小修（6 处，几行改动）；② 中期做 `telemetry.py` 拆包与 `parsing.py` 拆分两个结构性重构。

## 二、模块评级与问题统计

| 模块 | 评级 | 🔴 | 🟡 | 🟢 | ⚠️ | 核心风险 |
|---|---|---|---|---|---|---|
| documents 状态机与执行（workflow/worker/pipeline/store/schema/index） | 🟢 良好 | 0 | 2 | 6 | 3 | 失败路径丢堆栈；外部索引退役无终止 |
| documents 内容处理（parsing/chunking/adapters/ocr/types 等） | 🟡 一般 | 0 | 4 | 8 | 4 | parsing.py God module；损坏文件异常语义流失 |
| 工具身份与 Agent 装配（tool_registry/configured/config/中间件） | 🟢 良好 | 0 | 3 | 7 | 1 | 计划遗留死参数；预留名双条件漂移 |
| 横切基础设施（telemetry/limits/usage/middleware/skills/tools） | 🟡 一般 | 0 | 9 | 9 | 1 | telemetry.py 816 行 7 职责；遥测异常静默+无锁 |
| server API 与外部边界（server/main/deploy） | 🟢 良好 | 0 | 3 | 5 | 1 | 客户端断连未处理；worker 日志风暴 |
| **合计** | | **0** | **21** | **35** | **10** | |

## 三、跨模块共性问题（建议从规范层面统一解决）

1. **异常语义与堆栈全程流失**（4 个层级同病）：
   `worker._fail` 只记异常类型名（D1-001）、LangChain 回调静默吞掉遥测异常（D4-004）、解析层下层异常不转换（D2-004）、客户端断连未处理（D5-001/002）、`LeaseLost` 全静默（D1-006）。
   → 建议立仓库纪律：跨边界异常必须转换为领域错误码（`PipelineError` 等），日志必须带 `exc_info`，遥测回调整体 try/except 隔离。
2. **私有符号与内部布局跨模块依赖**（3 处）：
   `ocr.py:12` 抓取 parsing 私有名（D2-002）、`tool_history` 导入 `tool_output` 私有名（D4-013）、server 深入 harness.documents 内部模块而 `__init__.py` 门面名存实亡（D5-006 / D2-010）。
   → 收敛包门面 + 提升必要的公开名。
3. **R4 常量中心化只做了一半**：metadata **键**已进 `harness/_internal`，但 telemetry/usage/sessions 仍裸写 `"lc_agent_name"` 等键（D4-002）；来源**值域** `"tool"/"mcp"/"subagent"` 字面量散落 4 处（D3-007）。→ 补齐常量与 Literal 类型。
4. **遥测文档承诺未落地**：16KiB 载荷内联上限（D4-003）、`harness.tool.output_changed` 事件（D4-010）、`harness.telemetry.capture_failed` 事件（D4-004）均未实现（见 `docs/tracing-schema.md`）。
5. **大小上限防护标准不一**：nacosclient 有 64MiB 读取上限而 `skills/cloud.py` 无（D4-009）；submit 请求体约 150MiB 全量驻留内存（D5-007）；扫描页资产复用原件限额（D2-006）。
6. **"锁外 IO" 纪律未全覆盖**：R1 对 documents 明确锁外 IO，但 `skills/cloud.py` 在 `BEGIN IMMEDIATE` 写锁内做文件复制（D4-016）、worker 持文档行锁做逐块正则与逐行 COUNT（D1-007）。

## 四、改进路线图

### P0 — 立即修复（合计约半天，均为几行改动）

| 编号 | 位置 | 修复 |
|---|---|---|
| D1-001 | `harness/documents/worker.py:531-537` | `_fail` 的 warning 加 `exc_info=error`；`_action` 对编程错误类异常补记堆栈 |
| D4-005 | `harness/community/telemetry.py:683-716` | `observe_update` 两处共享状态读写纳入 `with self._lock` |
| D4-004 | `harness/community/telemetry.py` 全文件 + `harness/agents/execution.py:209-210` | 回调高危段 try/except 隔离并限频发 `capture_failed`；`observe_update` 降级为日志 |
| D5-001 | `server/documents.py:100-112` | `_read_body` 捕获 `ClientDisconnect` 静默中止 |
| D5-002 | `deploy/documents/ocr/paddle_service.py:139-147` | 同上 |
| D3-001 | `harness/middleware/tool_errors.py:41-44,186-188` | 按 R4 计划删除 `mcp_tools` 死参数与回退，改读 `TOOL_SOURCE_METADATA_KEY` |
| D2-003 | `harness/documents/adapters.py:15` | 将 `dump` 移到 `types.py` 或独立 `serialization.py` |

### P1 — 本周修复

| 编号 | 位置 | 修复 |
|---|---|---|
| D4-001 | `harness/community/telemetry.py` | 拆为 `community/telemetry/` 包：exporter / redaction / callback |
| D4-003 | `telemetry.py:244-254,573-586` | span 载荷按字节截断并标 `truncated`；`_partial` 设条数/字节上限 |
| D4-007 | `telemetry.py:569,402,285` | chat span input 按条截断（首尾 N 条 + 条数标注），消除 O(N²) 序列化 |
| D3-002 | `harness/agents/configured.py:312-322,434-523` | 中间件提供 `enabled(config, settings)` 供两处共用，或装配后断言工具名⊆预留集合 |
| D2-004 | `parsing.py:182,186,789,934` 等 | 各解析器入口异常收口为 `PipelineError("source_invalid")`；调整 csv field_size_limit |
| D5-003 | `server/document_worker.py:82-87` | DB 轮询失败指数退避（封顶 10s），成功重置 |
| D2-002 | `harness/documents/ocr.py:12` | `_pdf`/`_add_retained_table` 提升为公开名 |
| D4-019 | `tests/test_telemetry.py` | 补脱敏逻辑单元测试（嵌套结构/敏感键变体/字符串化 JSON/不可序列化） |
| D4-009 | `harness/skills/cloud.py:194-213` | 仿 nacosclient 加读取上限（16MiB）与 markdown 长度上限 |

### P2 — 本月改进

| 编号 | 位置 | 修复 |
|---|---|---|
| D2-001 | `harness/documents/parsing.py` | 按 Parser 契约拆 `pdf.py`/`html.py`/`office.py`，parsing.py 保留公共契约与注册（纯移动零测试改动） |
| D1-011 | `harness/documents/worker.py:70-102,1295-1365` | 适配器契约校验约 180 行迁至 `adapters.py`，worker 收窄为调度编排 |
| D2-010 / D5-006 | `harness/documents/__init__.py`、`server/documents.py:18`、`server/document_worker.py:19-25` | 门面导出 `canonical_format` 等稳定入口，收敛深导入 |
| D4-002 / D3-007 | `telemetry.py`、`usage.py`、`server/sessions.py`、`tool_registry.py` 等 | metadata 键与来源值域常量集中到 `harness/_internal` |
| D4-008 | `harness/usage.py:127-150`、`telemetry.py:431-455` | 提取共享的委派谱系判定模块，两个处理器复用 |
| D1-002 | `harness/documents/pipeline.py:595`、`index.py:157-165` | 外部索引候选消费移出只读事务，或协议声明连接语义允许复用传入连接 |
| D3-003 | `harness/agents/configured.py:527-605` | 资源准备拆到 `harness/agents/resources.py`；审批名派生提为独立函数 |
| D3-009 | `harness/agents/tool_registry.py` | 补冲突矩阵与 metadata 副本行为的模块级单测 |
| D4-011 | `harness/limits.py:86-135` | `ToolCallBudgetMiddleware` 迁至 `middleware/` 并在 `__init__` 注明布局约定 |
| D1-003/004 确认后实施 | `worker.py:1242,1277-1287` | 退役索引终止策略落地 + `Index` 协议显式声明子类语义 |

### P3 — 长期优化

- D4-012：中间件双 hook 委托样板提为 mixin（子类只实现 `_transform`）
- D1-009：`workflow.py` 的 `new_attempt`/`cancel_attempt` 锁前置契约写入 docstring 或提供 lock 参数
- D4-017：nacosclient 登录令牌缓存
- D2-014：fetch.py 的 http.client 私有属性补丁加生效自检
- 各 ⚠️ 项确认后归位（见第六节）

## 五、🟡 中等问题清单（21 项）

### documents 状态机与执行

- **[D1-001]** `worker.py:531-537`（连带 214-215、682-687）— 失败结算只记 `type(error).__name__`，堆栈/消息/`exc_info` 全丢；编程错误与适配器故障同等归档。影响：生产排障只有一行 "adapter failed during parsing (KeyError)"。修复：`exc_info=error` + `_LOGGER.exception`。
- **[D1-002]** `pipeline.py:595`（配合 `index.py:157-165`）— 外部索引 `search()` 持只读事务期间迭代自开连接的候选生成器，单次搜索占 2 个池连接（pool_size=10、max_overflow=0）。影响：并发搜索 5 秒 PoolTimeout、快照长期持有阻碍 vacuum。修复：候选收集移出事务或协议声明连接语义。

### documents 内容处理

- **[D2-001]** `parsing.py:1-1390` — God module：PDF/HTML/Office 解析 + 规范化 + 证据映射 5 类职责，已是全包依赖汇聚点。修复：按 Parser 契约物理拆分（纯移动）。
- **[D2-002]** `ocr.py:12` — 导入 parsing 私有名 `_pdf`、`_add_retained_table`，内部重构会运行期才 ImportError。修复：提升为公开名。
- **[D2-003]** `adapters.py:15` — `from .store import dump`：内容适配器反向依赖数据库状态层，纯内容场景被迫加载 SQLAlchemy。修复：`dump` 移至 types/serialization。
- **[D2-004]** `parsing.py:182,186,789,934` 等 — 损坏文件下层异常（csv.Error/BadZipFile/FileDataError/UnidentifiedImageError）不转换，全靠 worker 兜底为泛化 `{stage}_failed`，错误码语义流失。修复：解析器入口收口为 `source_invalid`。

### 工具身份与 Agent 装配

- **[D3-001]** `tool_errors.py:41-44,186-188` — R4 计划要求删除的 `mcp_tools` 参数与回退残留为死代码，会诱导复活绕过注册表的平行身份路径。修复：删除，改读 metadata 常量。
- **[D3-002]** `configured.py:312-322` 与 `434-523` — 中间件"预留名条件"与"实际装配条件"两处独立维护共 5 组 if，漂移后同名冲突检测静默失效。修复：条件单一化或装配后自检断言。
- **[D3-003]** `configured.py:1-605` — 模块聚合入口/加载校验/图装配/资源准备四类职责，`_read_agent` 单函数混 YAML 解析、工具注册、审批名派生、子代理递归。修复：拆 `resources.py`，审批名派生提为独立函数。

### 横切基础设施

- **[D4-001]** `telemetry.py:56-168,171-279,281-817` — 816 行文件三类职责；`ExecutionTelemetry` 单类 7 种角色。修复：拆 `community/telemetry/` 包。
- **[D4-002]** `telemetry.py:383,558,321,330` + `usage.py:168,172` — `"lc_agent_name"` 等元数据键三处裸写，未纳入 `_internal` 常量模式。修复：常量化。
- **[D4-003]** `telemetry.py:244-254,573-586` — 遥测载荷无大小上限（文档承诺 16KiB 未实现），流式增量无限累积。修复：截断 + 上限。
- **[D4-004]** `telemetry.py` 全文件未设异常隔离 + `execution.py:209-210` — 遥测异常被 langchain `handle_event` 静默吞没（仅内部 warning，违反文档 `capture_failed` 设计）；`observe_update` 在用户可见流路径上无 try/except，意外异常中断整次执行输出。修复：隔离 + 补事件。
- **[D4-005]** `telemetry.py:683-738` — `observe_update` 绕过 `self._lock` 修改 `_interrupts`/`_tool_errors`（check-then-act），与回调线程、`finish()` 竞争，可能重复上报。修复：纳入锁内。
- **[D4-006]** `telemetry.py:485` — `serialized["name"]` 对类型契约为 `dict | None` 的参数直接下标；异常被回调管理器吞掉后工具 span 缺失且零日志。修复：`(serialized or {}).get("name")` + 回退。
- **[D4-007]** `telemetry.py:569,402` + `285 run_inline=True` — 每次模型调用同步全量序列化消息历史（O(N²)），且在事件循环线程内执行。修复：按条截断/摘要降级。
- **[D4-008]** `usage.py:127-150` 与 `telemetry.py:431-455,497-499` — 两套并行手写回调谱系重建，判定条件不同（scope 字符串相等 vs metadata 存在性），已具漂移风险。修复：提取共享委派谱系判定模块。
- **[D4-009]** `skills/cloud.py:194-213` — 响应体无大小上限（`json.load` 直读），markdown 未限大小写盘；同仓 nacosclient 有 64MiB 防护，标准不一。修复：加读取上限。

### server API 与外部边界

- **[D5-001]** `server/documents.py:100-112` — `_read_body` 未捕获 `ClientDisconnect`（已核实 Starlette 1.10 行为），上传中断连冒泡为 500 + 完整 traceback。修复：捕获后静默中止。
- **[D5-002]** `deploy/documents/ocr/paddle_service.py:139-147` — 同模式 `read_body` 未捕获断连，OCR 容器日志噪音。修复：同上。
- **[D5-003]** `server/document_worker.py:82-87` — DB 不可用时每 0.25s 一条 WARNING（约 35 万行/天），淹没真实错误。修复：指数退避或窗口去重。

## 六、⚠️ 待确认事项（10 项，需设计拍板）

| 编号 | 位置 | 疑问 |
|---|---|---|
| D1-003 | `worker.py:1277-1287` | 退役索引记录永不删除，每版本终身每 300s 触发外部删除调用，长期成本无界——终止策略是什么？ |
| D1-004 | `worker.py:1242,1165-1167` | 以 `type(self.index) is not PostgresIndex` 判定"外部索引"，一切子类（哪怕只为打点）都自动获得永久重扫语义——契约应显式声明 |
| D1-005 | `workflow.py:282,312-316` | 单行坏 JSON（毒丸任务）可让 worker 进入无限崩溃循环、队列永久卡死——是否接受？建议认领处捕获解析错误并结算为 failed |
| D2-005 | `parsing.py:118` | 非 UTF-8 无 BOM 纯文本一律 cp1252 兜底，中文 GBK/GB18030 静默乱码入库可检索且无 warning（中文语境项目，建议至少加 warning 或尝试 gb18030） |
| D2-006 | `parsing.py:1263-1266` | 扫描页 PNG 资产复用原件 `max_source_bytes`，小限额配置下高分辨率扫描件整篇失败而非降级——是否故意共用限额？ |
| D2-007 | `ocr.py:275` | `api_key` 缺省哑值 `"dummy"`，配置缺失伪装成服务失败（ocr_failed 不可重试）——建议改为必填或显式 invalid_config |
| D2-008 | `parsing.py:962` | docx 标题只匹配英文样式名 `Heading [1-6]`，中文模板"标题 1"静默降级为普通文本，影响标题切块质量——是否接受？ |
| D3-011 | `execution.py:73-80` | `cls.__new__` + `vars().update()` 复制 langgraph 编译图内部状态——刻意规避重复编译，但依赖 langgraph 实现细节，升级会静默丢状态——接受的升级风险？ |
| D4-010 | `middleware/tool_output.py:33-49` | 文档定义的 `harness.tool.output_changed` 裁剪事件未实现——后续扩展还是缺口？ |
| D5-009 | `server/document_worker.py:95-114` + `server/app.py:223-249` | worker 子进程崩溃后不自动重启，只能重启整个工作台恢复写能力——fail-fast 还是自动重启（有限次）？ |

## 七、🟢 轻微问题清单（35 项）

**documents 状态机与执行**
- D1-006 `worker.py:212,529,190` — `LeaseLost` 全路径零日志，多 worker 下结果被拒无从诊断 → 三处加 debug 日志
- D1-007 `worker.py:580-584,846-856` — 持文档行锁事务内逐块正则与逐行 COUNT → SQL 表达式或预计算
- D1-008 `workflow.py:363` — `remote_source` NULL 无防御（当前不可达）→ `or "null"` + invalid_source
- D1-009 `workflow.py:72-82,133-134` — `new_attempt`/`cancel_attempt` 依赖调用方先持锁，契约未表达 → docstring 或 lock 参数
- D1-010 `pipeline.py:565-574` — `get_status` 拉全部任务行 Python 侧计数 → SQL 聚合
- D1-011 `worker.py:70-102,1295-1365` — 适配器契约校验约 180 行混在 worker → 迁 adapters.py

**documents 内容处理**
- D2-009 `parsing.py:24` — 解析层反向依赖切块层取 `code_spans` → 挪到 markdown_links/text
- D2-010 `__init__.py` — 公共门面与真实使用面脱节（server/tests 六处深导入）→ 提升稳定入口
- D2-011 `ocr.py:107,229,257,324` — OCR 异常收口四处重复且捕获元组已漂移 → 抽公共归一化
- D2-012 `parsing.py:836-842` — 任一页有表格即整本 PDF 建词频表 → 局部窗口统计
- D2-013 `fetch.py:47-59` — DNS 多地址按字典序只连一个、getaddrinfo 无超时 → 按序尝试
- D2-014 `fetch.py:67` — 补丁 http.client 私有属性无生效自检 → 启动断言
- D2-015 `parsing.py:271,366` — ignored 元素集合两份 → 提为常量
- D2-016 `chunking.py:150-159` — 公开 `split()` 对空 separator 无防御会死循环 → 入口断言

**工具身份与 Agent 装配**
- D3-004 `configured.py:223-227` — 审批路由依赖"name==alias"隐式不变量 → 从注册项直接表达或注释固化
- D3-005 `tool_registry.py:118-124` — callable 转换延迟到绑定期（MCP 已连接后才报错）、每角色重复转换 → resolve 阶段完成
- D3-006 `tool_registry.py:59,66` — 同名冲突报错缺别名上下文；重复别名误报为重名 → 报错带来源
- D3-007 `tool_registry.py` 等 4 处 — 来源字面量散落 → `_internal` 常量/Literal
- D3-008 `limits.py:89-90,122` — 预算 MCP 判定走名字集合，与 tool_errors/telemetry 三种方式并存 → 统一读 metadata
- D3-009 `tool_registry.py` — 纯函数无直接单测，冲突矩阵散落三个集成测试文件 → 补模块级单测
- D3-010 `config.py:347-348` — `tools` 重复显式报错而 `mcp_tools` 重复静默去重 → 策略统一

**横切基础设施**
- D4-011 `limits.py:86-135` — 预算中间件不在 middleware/ 集合内 → 迁移或注明约定
- D4-012 `task_notes/tool_history/token_estimation/skills.middleware` — 双 hook 委托样板×4 → mixin
- D4-013 `tool_history.py:11` — 导入 `tool_output` 私有名 `_text_content`/`_truncate` → 提为公开
- D4-014 `memory.py:17` — `MemoryContext(SkillsContext)` 使 memory 绑死 skills → 共享基类上移
- D4-015 `token_estimation.py:38` — `+3000` 魔法数无解释 → 命名常量
- D4-016 `skills/cloud.py:132-148` — `BEGIN IMMEDIATE` 写锁内做 copytree/校验 → 锁外构建快照
- D4-017 `nacosclient.py:71,126-143` — `load_prompt` 每次重新登录不缓存 → 令牌缓存
- D4-018 `docker_sandbox.py:78-82` — EOF 分支 `wait(timeout=0)` 竞态可把已成功命令标为 timeout → 独立宽限
- D4-019 `tests/test_telemetry.py` — 脱敏逻辑（凭据防泄露最后防线）零测试 → 补单测

**server API 与外部边界**
- D5-004 `server/documents.py:88-89` — 503 detail 形状不一（str vs dict）→ 统一 `as_dict()`
- D5-005 `server/app.py:255-259` — 异常映射精确类型查找无兜底 → MRO 匹配或 `.get(type, 503)`
- D5-006 `server/documents.py:18`、`document_worker.py:19-25` — 绕过包门面深导入 → 收敛门面
- D5-007 `server/documents.py:184,100-112` — submit 请求体上限约 150MiB 全量驻留内存 → 单独更小上限
- D5-008 `server/sessions.py:103-105` — SSE 缓冲溢出直接 close，客户端无法区分溢出与正常结束 → close 前补终止帧

## 附：已验证为健康、无需改动的设计

避免后续误改，以下经核实为正确/有意设计：

- R1/R2：`workflow.py` 持有状态变更与租约 SQL、Worker 显式依赖注入无回指、事务边界由步骤决定、锁外 IO + 写回前 `assert_lease` 复核——并发认领/租约接管/退役清理竞态窗口均已正确闭合，未发现双结算、毒发布或误删活跃数据。
- R4：`tool_registry` 别名/可见名/来源/绑定四元组为唯一事实来源；`bind_tools` 用 metadata 副本 + `model_copy`，原工具不被原地修改（有测试钉死）；宿主/子图同名工具来源隔离；`harness/config.py` 不反向依赖 agents 层（有测试固化）；`_internal` 常量在生产代码无一例硬编码绕过。
- 内容层：SSRF 防护（域名白名单 + 公网单播校验 + 固定 IP 连接）、`fit_chunk`/`write_document` 字节预算恒等式、坐标映射、pymupdf/openpyxl/PIL 句柄清理——均验证正确。
- server：同步 DB 调用全部经 threadpool 无阻塞混入；下载响应 `nosniff` + CSP sandbox；`document_id` 十六进制白名单；URL 先 `quote` 再 `url_for`。
- 依赖方向：harness ↔ server 单向无环；limits（扣减）/usage（统计）/telemetry（上报）互不写对方状态；全局可变状态仅两处只读。

## 八、修复记录（2026-12-19，2026-12-21 补充）

第六节之后逐项核对代码并修复。**第三至七节的全部问题（共 66 项）均已解决**；全量回归 241 项测试通过（含 PostgreSQL 集成用例，1 项真实 PaddleOCR 验收按既有约定跳过），`examples/langgraph_agent_patterns.py all` 六个示例正常结束。

### D2-007（2026-12-21 收口）

采用报告的"必填 + 显式 invalid_config"组合：

- `ocr.py` `oxr_parser(..., api_key)` 改为必填关键字参数，库层不再提供哑值默认；
- `server/document_worker.py` `DocumentWorkerConfig.oxr_api_key` 允许缺省构造，但 `build_pipeline()` 在配置了 `oxr_url` 而密钥缺失/空白时抛 `invalid_config`；
- `main.py` 配置了 `--document-oxr-url` 而未设 `HARNESS_DOCUMENT_OXR_API_KEY` 时启动即报错，不再带着哑值伪装成运行期 `ocr_failed`。

### 顺带加固：脱敏键匹配补缺（2026-12-21）

补充脱敏单测时发现 `_sensitive_key` 的后缀匹配会漏掉 `secrets`（复数）、`passwd`、`secret_token`、`session_token` 等常见变体。已扩充后缀元组（`secrets`/`passwd`/`secret`/`secrettoken`/`passphrase`/`token(s)`/`credentials`），并在单测中钉住"tokenizer 等形近词不误伤"的边界。

### 实施方式与报告建议的差异（等效或更优）

- **D5-001/D5-002**：未在各 `_read_body` 内逐点捕获，而是在 `server/app.py` 与 OCR 服务注册全局 `ClientDisconnect` 异常处理器统一返回 499，覆盖面更广。
- **D5-009**：按"自动重启（有限次）"方案落地——连续重启上限 3 次、间隔 5 秒、稳定运行 60 秒重置计数，预算耗尽维持 503 语义。
- **D1-003/D1-004**：退役记录引入 24 小时保留期（到期移除）；外部索引判定由类型检查改为 `_DEFAULT_INDEX` 哨兵同一性判断，子类不再自动获得外部索引语义。
- **D2-005**：做成 gb18030 严格解码优先（要求结果确有汉字）再回退 cp1252，比"加 warning"更彻底。
- **D2-012**：未采用"局部窗口统计"——实测窗口会破坏跨页断词恢复质量（有集成用例钉住）；改为惰性整本统计：仅在表格单元格真实出现折断词需要判定时才建一次词频，中文表格等常见场景零成本。
- **D2-001**：拆分模块命名为 `pdf_parser.py`/`html_parser.py`/`office_parser.py`（而非 `pdf.py`/`html.py`），避免与标准库 `html` 模块混淆；`parsing.py` 保留契约、共享助手、文本/图像解析与编辑规范化，通过模块 `__getattr__` 维持既有导入路径（纯移动，调用方零改动）。
- **D4-001**：`telemetry.py` 拆为 `community/telemetry/` 包——`exporter.py`（OTLP/Langfuse 装配）、`redaction.py`（载荷脱敏，私有名提升为公开 `payload`/`sensitive_key`/`redact_json`）、`callback.py`（执行回调）。
- **D4-011**：采用报告给出的替代方案——在 `middleware/__init__.py` 注明布局约定（预算中间件与 `CallBudget` 回调内聚于 `limits.py`），未做迁移。
- **D2-014**：生效自检改为导入期探测实例属性（`_create_connection` 由 `__init__` 写入，类级 `hasattr` 检测不到），失败即抛 `RuntimeError`。
- **D2-013**：除按解析器顺序逐地址尝试外，getaddrinfo 以独立线程限时 10 秒等待，DNS 卡死时按 `remote_unavailable`（可重试）失败。
- **D3-002**：采用"装配后自检断言"方案——`_build_parts` 末尾校验中间件实际注入的工具名 ⊆ 预留集合，漂移在装配期显式失败。

### 新增的配套产物

- `harness/_internal/lineage.py`：共享委派谱系判定（D4-008），用量归属与遥测同一实现。
- `harness/middleware/hooks.py`：`ModelCallHooksMixin`（D4-012），四个中间件的双 hook 样板收口为 `_observe`/`_transform`/`_atransform`。
- `harness/middleware/context.py`：`MiddlewareContext` 共享上下文基类（D4-014），memory 不再依赖 skills。
- `harness/agents/resources.py`：资源准备拆分（D3-003），审批名派生提为独立函数。
- `tests/test_tool_registry.py`：冲突矩阵与 metadata 副本行为的模块级单测（D3-009，12 项）。
- `tests/test_telemetry.py::RedactionUnitTests`：脱敏单测（D4-019，6 项），钉住"按键名脱敏、值不扫描"的契约。
