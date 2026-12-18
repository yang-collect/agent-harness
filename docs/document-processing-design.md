# 文档处理代码设计

`harness/documents` 将提交、后台处理和检索串联起来。一次提交先登记原件或待下载 URL，再由 worker 解析、切块和写索引。正文发布后，图片和衍生任务继续向同一版本追加产物。启动方式、HTTP 接口与部署参数见 [文档处理流水线](./document-processing-pipeline.md)。

## 模块职责

| 模块 | 职责 |
| --- | --- |
| [pipeline.py](../harness/documents/pipeline.py) 和 [config.py](../harness/documents/config.py) | 提交、查重、重解析、取消、查询，以及有效配置和解析器选择。 |
| [worker.py](../harness/documents/worker.py) 和 [store.py](../harness/documents/store.py) | 任务认领、续租、阶段推进、发布与回收，以及 PostgreSQL 表和事务。 |
| [parsing.py](../harness/documents/parsing.py) 和 [markdown_links.py](../harness/documents/markdown_links.py) | 原件解析、Markdown 规范化、引用识别和证据区间映射。 |
| [chunking.py](../harness/documents/chunking.py) 和 [index.py](../harness/documents/index.py) | 切块策略、索引长度收敛和默认的 PostgreSQL 全文索引。 |
| [fetch.py](../harness/documents/fetch.py)、[ocr.py](../harness/documents/ocr.py) 和 [adapters.py](../harness/documents/adapters.py) | 远程下载、OCR 服务、音频转录和聊天模型适配。 |
| [types.py](../harness/documents/types.py) 和 [__init__.py](../harness/documents/__init__.py) | 数据契约与公开的 Python 入口。 |

`main.py` 为 Web 进程和独立文档 worker 提供同一份配置，各进程创建自己的流水线。FastAPI 负责查询和接单，worker 轮询 `DocumentPipeline.run_once()`。Python 调用方也可独立驱动 `main`、`images` 或 `enrichment` 阶段。每次调用最多认领一个任务。 [main.py](../main.py) · [server/document_worker.py](../server/document_worker.py)

```mermaid
flowchart LR
    submit[提交或重解析] --> main[主任务]
    main --> parse[读取快照与解析]
    parse --> chunk[规范化与切块]
    chunk --> index[暂存产物与可选索引写入]
    index --> publish[发布并切换活动版本]
    publish --> images[结算图片任务]
    images --> enrich[结算衍生任务]
    publish -. 无图片任务 .-> enrich
```

## 原件、轮次与发布版本

| 记录 | 身份和用途 |
| --- | --- |
| `documents` | `document_id` 表示一篇逻辑文档。`current_attempt` 指向当前处理轮次，`active_generation` 指向当前供检索的发布版本。 |
| `sources` | `(document_id, revision)` 标识原件快照，保存来源类型、格式、字节、内容摘要和可选 URL。 |
| `attempts`、`requests` | `attempt_id` 标识一次处理轮次，保存有效配置、原件版本和解析器选择。`requests` 按范围与幂等键保存请求摘要和首次响应。 |
| `tasks` | `(attempt_id, key)` 标识阶段内的工作，例如 `main`、`image/<asset_key>`、`summary`。投递计数、执行时间和租约都随任务保存。 |
| `generations`、`chunks`、`assets` | `generation` 由主任务的轮次 ID 与租约序号生成，绑定原件版本、Markdown、块和图片。每次主任务重投递有独立的暂存空间。 |
| `index_items`、`lexical_items` | 前者保存索引条目与块的关系和提交标记。默认索引在后者保存 `TSVECTOR`，通过 GIN 查找词项。 |
| `retired_index_generations` | 记录已被替换且仍有索引映射的发布版本、下次清理时间和登记时间（`retired_at`）。 |
| `image_actions`、`task_outputs` | 前者保存可跨投递复用的图片动作结果，后者保存已结算的图片与衍生任务产物。 |

### 提交与幂等

- `Scope(tenant, knowledge_base)` 划定文档、幂等键和检索的范围。提交和重解析先取范围级事务锁，再检查幂等键，涉及已有文档时再锁住文档行。同一键与相同请求摘要重放首次保存的响应，与不同摘要组合时产生 `request_conflict`。
- 普通上传在范围内按格式与最新上传快照的 SHA-256 查重，外部同步按 `(connector_id, external_id)` 查找逻辑文档。内容相同时可复用原件版本。已有轮次在配置与解析器选择一致且状态允许时也可复用。
- 配置依次应用模块默认值、知识库默认值和本次覆盖。嵌套字典逐键合并，列表整项替换。解析器选择按顺序取首条匹配格式的规则，否则使用格式默认项。轮次保存合并结果与解析器名称、版本，重试使用已保存的选择。
- 本地提交在事务内保存原件。远程提交先记录 URL，首次成功下载后由 worker 连同解析器选择一起保存，后续重试读取快照。重解析重新计算配置和解析器选择，并复用当前轮次的原件。当前轮次尚未取得快照时，重解析沿用其待下载 URL。

## 任务租约与发布

### 认领与重试

`DocumentWorkflow.claim_task()` 使用 `FOR UPDATE … SKIP LOCKED` 跳过正在写入的文档。锁住文档后重新读取任务，再更新投递次数、`lease_epoch` 和截止时间。Worker 调度任务，并在长操作期间通过后台线程续租。下载、解析、模型调用和索引写入在持有文档行锁的事务之外执行，写回时重新校验当前轮次、原件版本和租约。

| 事件 | 结果 |
| --- | --- |
| 创建轮次 | `pending`，登记主任务。若前一轮仍在处理，标为 `superseded` 并跳过尚未结束的任务。 |
| 认领主任务 | `processing`，依次进入 `parsing`、`chunking`、`indexing`。 |
| 发布正文 | 有图片任务时进入 `processing / images`，否则直接安排衍生任务。 |
| 图片任务全部结算 | 有衍生任务时进入 `finalizing / enrichment`，否则进入 `completed / done`。 |
| 衍生任务全部结算 | 进入 `completed / done`。图片和衍生任务的失败通过 `task_errors` 单独查看。 |
| 主任务最终失败或主动取消 | 当前轮次进入 `failed` 或 `cancelled`。搜索仍依据当时已发布的活动版本。 |

租约过期由认领流程在文档行锁内结算。可重试错误在投递次数耗尽前按配置延迟重新排队，接管时递增租约序号。外部调用可能随任务重投递而重复执行。图谱和 Wiki 回调收到按发布版本与任务键生成的 `idempotency_key`，供有外部副作用的实现去重。

### 暂存、提交与回收

1. 主任务先提交暂存版本、块、资源和索引条目元数据。
2. 索引启用时先检查配额，再分批执行 `Index.upsert()` 和 `Index.verify()`。每批开始前检查租约。
3. 再次确认租约后，在一个事务中设置 `published_at`、提交块和索引项、切换 `active_generation`、登记被替换版本的索引退役、结算主任务并安排后续任务。禁用索引时仍可发布正文。只有扫描页占位符的版本可先发布，后续图片 OCR 索引可使其变为可搜索。
4. 图片块和问题索引也经过暂存、写索引、结算三个步骤。查询只接受关系库中已提交且属于活动版本的候选，失效租约写入的条目即使被索引返回也会被过滤。

索引适配器通过 `Index` 协议的 `external_state` 显式声明是否在数据库之外维护可检索副本，回收器据此选择清理路径。回收器清理失效租约留下的未发布版本、未提交索引条目与图片块。退役记录按下次清理时间和版本 ID 分批处理。默认 PostgreSQL 索引在同一事务中删除本地索引映射和退役记录，全文词项随映射级联删除。自定义索引适配器在事务外按版本删除，删除失败后在 10 秒后重新到期。任一 worker 删除成功后即可删除本地映射，并在 300 秒后再次清理，以覆盖已发出的迟到写入；保留期 24 小时，到期后移除退役记录，不再为该版本产生外部删除调用。适配器的按版本删除可以重复执行。历史版本及其块、原件、附件引用、任务产物和证据继续可读。

## Markdown、切块与证据

### 解析与坐标变换

`Parser.read(Snapshot)` 返回 `Parsed(markdown, assets, source_blocks, warnings)`。`SourceBlock.span` 使用 Python 字符串中的半开码点区间 `[start, end)`。`locator` 描述原件的位置，可携带 PDF 页码和区域、文本行号、表格行号或音频时间范围。

`normalize()` 统一换行与表格，将可用图片替换为 `asset://<key>`。表格重写时优先按行迁移定位，图片引用重写时可把原定位迁移到整个替换区间。`apply_edits()` 按原坐标应用有序且互不重叠的编辑，将后续位置映射到输出 Markdown。同一图片资源可保留多个原件位置。 [parsing.py](../harness/documents/parsing.py)

原生 PDF 解析器提取文字、边框表格和图片。`pdf-hybrid@1` 会检查页面去除空白后的文字。文字为空且最大单张图片覆盖率至少为 10%，或替换字符占文字至少一半时，调用 PaddleOCR 版面识别。服务收到单页栅格图，解析器负责保留原 PDF 页码。续表依赖相邻页、表头及边界。OCR 表格只有整表边界时，`region_kind=table` 表示区域精度，行号仍可用于定位行。

PDF `region` 对应旋转后的显示页，`asset_region` 对应图片。二者均为 `[left, top, right, bottom]`，坐标归一化到 `[0, 1]`。有 `asset_transform` 时，图片任务将 OCR 行的 4 个角投影到原页，取外接矩形作为 `region`，并标记 `region_kind=ocr_line`。只有原图区域可用时，`region_kind=asset` 表示该区域覆盖整张图片。 [ocr.py](../harness/documents/ocr.py) · [worker.py](../harness/documents/worker.py)

### 切块与索引文本

1. `make_chunks()` 按字符数尝试标题、结构标记或递归切块。`auto` 根据文档结构选择候选，候选质量与回退原因记录在版本的 `metadata.split`。切块尽量保留代码、链接和表格行。表格中间开始的块可携带表头作为 `context_prefix`。
2. 父子模式先划分父区间，再把子块区间换算回整篇 Markdown。父块负责提供上下文，正文子块参与检索。前后块链接按块类型串起主流程的块。
3. 索引使用等长掩码屏蔽图片引用，保留全部码点下标。`fit_chunk()` 按索引适配器的长度预算尝试正文及标题、标题路径、表头的组合。超限时依次裁掉表头前缀、标题路径和文档标题，最后按正文区间再拆分。最终区间确定后，worker 才生成块 ID 与证据。
4. `EvidenceResolver` 将块区间与来源区间求交，记录引用文本与原件版本。存在未映射的非空白正文时，已有证据标记 `partial`。图片衍生块的证据来自资源位置和 OCR 结果，`span` 为 `null`。

### 图片任务与衍生产物

开启图片处理时，每个资源最多安排一个图片任务。`smartocr` 结合文字密度和数据图形标记判断普通图片是否需要 OCR，扫描页在开启 OCR 时直接进入识别。视觉观察、图片描述和 OCR 各自保存成功或不可重试的结果，后续投递可复用。图片任务最终因租约耗尽等原因失败时，已有文字和描述可作为可读块保留。

摘要、图谱和 Wiki 使用已提交且含正文的 `text` 与 `image_ocr` 块。问题生成按最多 20 个可索引正文块分组，每块最多保留 3 个去重问题。问题的索引条目指向原正文块，命中后可直接沿原块回查证据。

## 查询与扩展

- **检索与回跳**。`search()` 按范围、文档启用状态及活动版本过滤索引候选，再按块 ID 去重取 Top K。默认全文索引与可见性校验共享只读快照。`read_context()` 按同版本的父块和前后块补充上下文。`read_evidence()` 允许读取范围内已发布的历史块，HTTP 层据此生成原件链接与 PDF 页码锚点。 [pipeline.py](../harness/documents/pipeline.py) · [server/documents.py](../server/documents.py)
- **新增格式**。注册带 `name`、`version` 和 `formats` 的 `Parser`。`read()` 返回合法的 Markdown 区间，图片键需可用于 URL。修改解析输出时可注册新版本，给已固定旧版本的轮次保留对应实现。音频解析器可通过 `audio_parser()` 将毫秒时间戳转换成定位。 [types.py](../harness/documents/types.py) · [adapters.py](../harness/documents/adapters.py)
- **替换索引**。实现 `Index` 的长度计数、配额、写入、可读确认、删除和候选迭代。`upsert()` 按条目 ID 更新，删除支持回收器反复调用。候选按分数降序、同分按对应块 ID 升序逐条输出，供流水线跳过不可见条目和重复块。 [types.py](../harness/documents/types.py) · [index.py](../harness/documents/index.py)
- **接入 OCR 和生成模型**。文档级 OCR 走 `Parser`，处理后进入正文切块。图片级 OCR 走 `Adapters.ocr_lines` 或 `Adapters.ocr`，结果发布为 `image_ocr`。其余生成回调由 `Adapters` 提供。暂时性服务错误可通过 `PipelineError(retryable=True)` 交给任务调度重试。 [ocr.py](../harness/documents/ocr.py) · [adapters.py](../harness/documents/adapters.py)

覆盖并发认领、发布失败、租约接管、历史引用与 OCR 区间的回归用例见 [tests/test_documents.py](../tests/test_documents.py)。运行方式见 [文档处理流水线的验收说明](./document-processing-pipeline.md#验收)。
