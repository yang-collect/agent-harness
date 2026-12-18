# 文档处理流水线

文档库以 PostgreSQL 保存原件快照、处理轮次、任务和发布版本。提交后由 worker 依次解析、切块和写索引。正文批次确认可读后，工作台切换活动版本。图片任务接着提交 OCR 和描述块，全部结算后才安排摘要、问题、图谱和 Wiki。重解析失败或取消时，已发布内容仍可使用，历史块仍能回查对应的原件版本。

模块职责、发布事务、证据映射和适配器契约见 [文档处理代码设计](./document-processing-design.md)。

## 启动并提交

在仓库根目录的 `.env` 设置聊天模型的 `API_KEY`，再启动 PostgreSQL 容器和 Agent 工作台。数据库监听本机 `127.0.0.1:15432`，数据保存在 Compose 数据卷中，工作台启动时会初始化 `harness_documents` schema。

```bash
sh start.sh
```

如需连接其他 PostgreSQL 实例，可设置 `HARNESS_DOCUMENTS_DSN` 或传入 `--documents-dsn`。连接角色需要能创建 `harness_documents` schema，或拥有已建好的 schema。

`documents` extra 提供 PDF、DOCX、XLSX 和 PPTX 解析。TXT、Markdown、CSV、JSON、HTML 和常见图片格式可使用基础安装。上面的命令启动独立的文档 worker 进程。工作台进程负责查询和接单。

在工作台的对话输入框点击回形针，可一次选择多个文件。选择后立即上传，上传完成后由后台按默认配置解析。解析期间可以输入问题，解析完成后点击发送，附件会与问题一起交给 Agent。只发送附件时，工作台会请求概述文档。点击已发送的文件可查看当时使用的解析版本。对话入口上传的文件保存在 `local/default`。

每条消息最多包含 8 个附件。服务端按固定发布版本读取 Markdown 和按原文位置排序的图片 OCR 文字。每条消息最多加入 48,000 个正文字符，每个附件平分尚未分配的字符预算，较短附件省下的预算留给后续附件。PostgreSQL 只返回预算内的正文片段及用于判断截断的一个额外字符。Agent 将问题和正文发送给聊天模型，并流式返回模型的回答。

可直接访问 `/documents` 管理文档并切换租户和知识库。需要指定解析器时，在这里选择文件和解析器后点击「开始解析」。正文发布后可以查看 Markdown、图片识别结果和提取资源，也可以打开该版本的原件。

```bash
base=http://127.0.0.1:8000/api/documents/local/handbook

curl -fsS "$base" -H 'Content-Type: application/json' -d '{
  "kind": "manual",
  "title": "售后手册",
  "body": "## 退款\n退款期限为七天。",
  "request_key": "handbook-v1",
  "overrides": {"enrichment": {"summary": false}}
}'

curl -fsS -G "$base/search" --data-urlencode 'query=退款'
```

提交返回 `document_id`、`attempt_id` 和初始状态。同一范围内，用同一个 `request_key` 重放相同输入会得到原响应，改动输入会收到 409。搜索在正文发布后返回命中和父块、相邻块上下文。同一父块只出现在 `context` 中一次，每个命中保留自己的 `chunk_id`。

## HTTP 接口

以下路径相对于 `/api/documents/{tenant}/{knowledge_base}`。工作台运行在本机，路径中的两个字段划定数据范围。将接口接入多人服务时，由宿主应用把已认证身份映射到可访问的范围。

| 方法与路径 | 请求和返回 |
| --- | --- |
| `GET` 到范围路径 | 文档列表，按当前轮次更新时间倒序。支持 `limit` 和 `offset`，返回 `items` 与 `has_more` |
| `POST` 到范围路径 | JSON 支持 `manual`、`file_url` 和 `web_url`，分别提供 `body` 或 `url`。可传 `format`、`overrides` |
| `POST /upload` | 原件作为请求体。查询参数传 `title`、`format`，用 `Idempotency-Key` 请求头传幂等键。同步来源另传 `connector_id` 和 `external_id`。可用 `overrides` 查询参数传 JSON 对象 |
| `GET /{document_id}` | 轮次状态、阶段、主流程错误、任务计数、活动版本和 `searchable` |
| `POST /{document_id}/reprocess` | JSON 传 `request_key` 和可选的 `overrides`。使用之前保存的原件 |
| `POST /{document_id}/attempts/{attempt_id}/cancel` | 取消尚未结束的当前轮次 |
| `GET /search?query=…&k=10` | 活动版本的 Top K 命中、原块及去重后的上下文 |
| `GET /evidence?chunk_id=…` | 块证据、原件 URL、定位和回跳链接。PDF 链接打开对应页，`locator.region` 可供阅读器高亮 |
| `GET /{document_id}/generation` | 发布版本的 Markdown、资源、块、切块策略记录和衍生产物。可传 `generation` 查看历史版本 |
| `GET /{document_id}/preview` | 工作台预览所需的版本标题元数据、Markdown、资源链接和按原文位置排列的图片 OCR。可传 `generation` 预览历史版本 |
| `GET /{document_id}/originals/{revision}` | 下载对应版本的原件 |
| `GET /{document_id}/assets/{asset_key}?generation=…` | 读取指定发布版本的图片资源 |

文件和网页 URL 由 worker 下载并保存为快照。启动时为每个允许下载的域名重复传入 `--document-allowed-host example.org`。内置客户端使用经校验的公网地址，限制响应体积，拒绝重定向。文件默认上限 25 MiB。

`GET /api/documents` 返回文档服务开关、已注册的格式与解析器、可按默认配置上传的格式，以及单个原件的字节上限。

工作台的后台 worker 意外退出后自动重启，连续快速退出超过 3 次（间隔 5 秒）则放弃；放弃后提交、上传和重解析返回 `503` 与 `worker_unavailable`，重启工作台可恢复。已发布内容仍可读取。异常堆栈可在服务日志中查看。

## 模型与适配器

默认索引使用 PostgreSQL 全文搜索，通过 GIN 索引检索关键词，并对中文按单字和相邻双字建立词项。应用可注入实现 `Index` 的向量索引，由该实现提供 tokenizer、配额检查、批量写入、确认读取和候选排序。流水线在索引文本超限时裁掉重复上下文，再按正文区间细分并重新计算证据。

- 用 `--document-model <模型名>` 读取全局 YAML 中的模型，连接摘要、视觉观察、图片描述、问题生成、图谱抽取和 Wiki。视觉观察需要模型支持图像输入和结构化输出。
- 纯文本衍生请求按模型资料中的输入上限预留输出空间，缺省上限为 4096。输入使用提示词、JSON 序列化结果的 UTF-8 字节数和消息封装余量估算。问题生成按预算分批，长块按 Unicode 码点切分，合并结果时保留原始块 ID，并按每块数量上限去重。图谱每次处理一个块，超出本地估算预算时以 `enrichment_input_limit` 结算。
- 内置摘要和 Wiki 适配器按模型输入预算分批处理长文档。Python 调用方可以向 `chat_adapters()` 传入 `max_input_tokens`。默认读取模型资料中的输入上限，缺失时使用 4096。Wiki 用 `[chunk:ID]` 引用原文块，引用了未知块时记录任务错误。
- 安装 Tesseract 及所需语言包后，使用 `--document-ocr-language chi_sim+eng` 开启本地 OCR。仅启用 OCR 时，可在覆盖配置中设置 `image.caption=false`。
- 使用 `--document-paddleocr-text-url http://127.0.0.1:18080/recognize` 或 `HARNESS_DOCUMENT_PADDLEOCR_TEXT_URL` 接入 PP-OCRv5。配置后，图片任务采用 PaddleOCR 的逐行文字和坐标。使用 `image.policy=default`、`image.caption=false` 可以在没有视觉模型的环境中识别每张图片。通过检索命中的证据可查看原图、PDF 页码和图片内区域。
- 用 `audio_parser(...)` 注册转录服务，并从服务结果传入带毫秒时间戳的 `AudioSegment`。自定义格式可注册实现 `Parser` 的适配器。
- 开关默认遵循 WeKnora 规格。开启的图片或生成任务缺少对应适配器时，任务会记录 `adapter_unavailable`，状态接口可查看详情。

嵌入 Python 应用时实例化 `DocumentPipeline(dsn, adapters=..., index=..., parsers=...)`，用完后调用 `close()` 关闭连接池。按 `Scope(tenant, knowledge_base)` 传入 `knowledge_config` 可设置知识库默认值，提交覆盖优先。`run_once()` 处理一条到期任务，`run_once("main")`、`run_once("images")` 和 `run_once("enrichment")` 可分别驱动各阶段。多个 worker 可共用同一数据库和索引配置，任务的认领与结算由持久化租约控制。

## 复杂图文和表格

带原生文字层的 PDF 默认使用 `pdf` 解析器的第 2 版，提取文字和内嵌图片，按页面顺序保留带编号的图注。有明确边框的常规表格以 Markdown 输出。相邻页的表头和位置满足续表条件时，接续行号并保留每行的原始页码和区域。

PDF、PNG、JPEG、WebP 和 BMP 可以按文档选择 `paddleocr` 或 `oxr` 解析器。`paddleocr` 也支持多页 TIFF。

| 解析器 | 处理流程 |
| --- | --- |
| `paddleocr` | PP-StructureV3 做版面分析和阅读顺序识别，识别表格结构，将 PP-OCRv5 文字填入单元格，再进行文档库后处理。Compose 使用 CPU 和轻量版 OCR 权重，首次推理下载模型并缓存到 Docker 卷。 |
| `oxr` | SoMark OXR-1.0 服务返回带阅读顺序和坐标的 JSON 块，其中表格用 HTML 表达。上游使用独立的 D-FINE 版面模型，OXR 模型负责内容识别与阅读顺序，然后进入文档库后处理。 |

两条 OCR 路线都将页码和区域转换成原文定位，把独立图片区域存成图片资源，将普通表格规范为 Markdown 并保留合并单元格表格的 HTML。表格行进入现有切块和检索流程。OCR 表格按页输出，单位与合计校验需要额外规则。

在仓库根目录启动 PaddleOCR。

```bash
docker compose -f deploy/documents/ocr/compose.yaml up -d --build paddleocr
```

OXR 使用官方 Dockerfile，需要支持 BF16 和 CUDA 13.0 的 NVIDIA Linux 主机。官方给出的低并发起点是单卡 24 GB。先在该主机下载权重，将 `OXR_MODEL_DIR` 指向权重目录。 [OXR 官方部署文档](https://github.com/SoMarkAI/OXR#1-run-locally)

```bash
export OXR_MODEL_DIR="$HOME/.local/share/harness/OXR-1.0"
hf download SoMarkAI/OXR-1.0 \
  --revision 5dee44e7086f92eb48b21889cd2fb8c4b663b94e \
  --local-dir "$OXR_MODEL_DIR"
docker compose -f deploy/documents/ocr/compose.yaml --profile oxr up -d --build oxr
```

启动文档工作台时，按已部署的服务传入对应参数。工作台和模型在不同主机时，端点使用工作台能访问的地址。以下命令假设 PostgreSQL 已按本文开头的命令启动，且两个服务都监听本机。

```bash
sh start.sh \
  --document-paddleocr-url http://127.0.0.1:18080/parse \
  --document-paddleocr-text-url http://127.0.0.1:18080/recognize \
  --document-oxr-url http://127.0.0.1:18081/v1/parse/sync
```

上传时在 `overrides` 里传入与格式匹配的 `parser_rules`。例如 `{"parser_rules":[{"format":"pdf","parser":"paddleocr"}]}`。启用服务后，同一工作台可在上传和重解析时选用任一路线。未指定规则的文件由原有默认解析器处理。

混合 PDF 可通过 `--document-paddleocr-url` 注册 `pdf-hybrid@1`，上传或重解析时选择以下覆盖配置。

```json
{
  "parser_rules": [{"format": "pdf", "parser": "pdf-hybrid", "version": "1"}],
  "image": {"policy": "default", "caption": false, "ocr": true},
  "enrichment": {"summary": false}
}
```

有可用原生文字的页面使用 PDF 原生布局。缺字扫描页单独送入 PaddleOCR，空白页直接跳过。OCR 表格会保留已识别的行列和原页码。Paddle 版面服务只提供表格边界时，证据的 `region_kind=table` 表示该区域覆盖整张表，`row` 仍指向对应行。PDF 图内 OCR 证据以 `asset_region` 提供图片内坐标，并在可换算时以 `region_kind=ocr_line` 提供原页区域。

使用合成扫描 PDF 验证正文和表格入库、同一行单元格的识别、关键词检索以及回跳到原页区域。脚本会在名为 `ocr-smoke-*` 的知识库中保留本次验收记录。

```bash
uv run --locked --extra documents python deploy/documents/ocr/smoke.py --engine paddleocr
uv run --locked --extra documents python deploy/documents/ocr/smoke.py --engine oxr
```

## 验收

```bash
TEST_DOCUMENTS_DSN=postgresql:///harness uv run --locked --extra documents python -m unittest tests.test_documents -v
```

连接本地 PaddleOCR 容器可运行真实混合解析验收。它会检查合成扫描件的表格及定位，并在示例 PDF 中检索三处图内标签。

```bash
TEST_DOCUMENTS_DSN=postgresql:///harness TEST_PADDLEOCR_URL=http://127.0.0.1:18080 \
  uv run --locked --extra documents python -m unittest \
  tests.test_documents.FormatAndHTTPTests.test_live_hybrid_pdf_preserves_scan_table_and_indexes_figure_labels -v
```

集成测试为每个用例创建独立 schema，结束后删除测试 schema。
