# PDF 图文与表格混合解析修复计划

> 按任务顺序执行，每项先增加回归测试，再修改实现并验收。

**目标**　保住原生 PDF 的正文、代码、表格和定位，用 PaddleOCR 补充图内文字及缺失文字层的页面。

**运行方式**　优先交付独立的图片 OCR，再增加显式可选的 `pdf-hybrid@1`。解析器将原生文字可用的页交给现有 `pdf@2` 布局逻辑，将需要补识别的页单独送入 PaddleOCR。图片 OCR 沿用文档发布后的图片任务。

**实现依据**　示例 PDF 包含 29 页、24 张逻辑表、5 处跨页续表、8 个图像资源和 4 个编号图注。全页 PaddleOCR 对照定位到 29 个真实表格片段，第 10 页续表多拆一行，第 22 页代码被误报为表格。 [文档流水线说明](../../document-processing-pipeline.md) · [验收 PDF](<../../../examples/别再只卷Prompt 了，真正拉开Agent差距的是Context Engineering.pdf>)

## 1. 为图片增加按区域识别的入口

**涉及文件**　`deploy/documents/ocr/paddle_service.py`、`harness/documents/ocr.py`、`harness/documents/types.py`、`main.py`。

- [x] 增加 HTTP 夹具覆盖多行文字、空图片结果、非法坐标、服务超时。验证适配器保留行顺序、文字和归一化坐标，超时进入现有重试流程。
- [x] 在 Paddle 服务增加 `POST /recognize`，接收单张图片字节，复用现有体积限制、图像预处理和推理锁。用 PP-OCR 输出按阅读顺序排列的 `lines`，每行包含 `text`、`region` 和可用的 `confidence`。坐标以图片左上角为原点，四边归一化到 `[0, 1]`。
- [x] 在 `types.py` 增加 `OcrLine` 和可选的 `Adapters.ocr_lines`，在 `ocr.py` 实现 `paddleocr_image_ocr(url, *, timeout=90)`。`main.py` 通过 `--document-paddleocr-text-url` 或 `HARNESS_DOCUMENT_PADDLEOCR_TEXT_URL` 显式接入。配置该端点时，图片任务优先读取结构化识别结果。字符串形式的 OCR 适配器继续支持。
- [x] 分别验证现有 `/parse` 接口和新 `/recognize` 接口。使用第 4、6、7、11 页的原图检查原始 OCR 响应和耗时。

## 2. 将图内文字入库并关联原图

**涉及文件**　`harness/documents/worker.py`、`tests/test_documents.py`。

- [x] 增加 PostgreSQL 回归测试，覆盖带坐标的图片 OCR、同一图片在不同页复用、空结果、索引配额拒绝和租约到期恢复。补测结构化 OCR 启用时，`image.policy=default` 且 `image.caption=false` 仍会执行识别。
- [x] 在现有 `image_actions` 中持久化 OCR 行和坐标，用现有 `image_ocr` 块入库。每条证据包含对应行的引文、`asset`、`asset_region`，以及可可靠换算时的原页 `region`。重复出现的资源逐位置生成证据。缺少足够几何信息时使用原图级页定位和图片内坐标。
- [x] 普通结算和租约恢复共用结果读取逻辑，支持已有字符串动作记录。空白 OCR 不生成可检索块。图片识别和索引的失败沿用现有状态、重试及配额机制，已发布正文仍可检索。
- [x] 验证 `/search` 可命中图内独有的文字，`/evidence` 可回到正确 PDF 页，证据的 `asset` 能从发布版本取到原图。

## 3. 对文字层缺失的页面启用结构化 OCR

**涉及文件**　`harness/documents/parsing.py`、`harness/documents/ocr.py`、`main.py`、`tests/test_documents.py`。

- [x] 构造混合 PDF 夹具，包含带整页背景图的原生页、可选中的代码页、纯扫描页、空白页及旋转扫描页。固定 PaddleOCR 响应并验证请求页、输出顺序及原页坐标。补测 OCR 超时重试和旧发布版本的可读性。
- [x] 在已配置 Paddle 版面端点时注册 `pdf-hybrid@1`，由 `parser_rules` 显式选择。复用 `pdf@2` 的原生页处理逻辑。初始路由条件为页面无可用文字且单张栅格图覆盖至少 10% 的可见页，或替换字符 `U+FFFD` 占非空白字符半数以上。满足任一条件的页送入单页 PaddleOCR。用边界夹具固定这些初始取值。正常文字叠在大图上的页继续走原生路径，空白页跳过 OCR。
- [x] 将单页 OCR 返回的页号、文字和表格定位映射回原 PDF，保留原件版本、旋转后的显示坐标和页面顺序。采用已有的续表判定，仅在表头与位置均符合时接续。为 OCR 表格记录结构警告，覆盖空表、异常网格和无法确认的跨页续表。对验收行逐项核对原有数字、百分号、单位与所在列，保留原始识别值供核对。
- [x] 验证识别为空时可保留原页图及缺字提示。版面服务超时使用现有轮次重试，历史活动版本在新轮次失败时保持可读。默认 `pdf@2`、显式全页 `paddleocr` 和 `oxr` 继续提供各自入口。

## 4. 用真实 PDF 和扫描页做验收

**涉及文件**　`tests/test_documents.py`、`deploy/documents/ocr/`、`docs/document-processing-pipeline.md`。

- [x] 将验收样本的基准写入可重复执行的检查。混合模式处理这份原生 PDF 时，检查 29 页均有定位、24 张逻辑表、5 处跨页续表、8 个原始图像资源和 4 个已关联图注。用现有 `pdf@2` 回归断言验证第 10 页的 `Structured Output` 和 `JSON` 同行，第 22 页代码可检索，表格定位仍指向正确页和行。
- [x] 另用合成扫描页验证真实 Paddle 服务，检查表头、行列数和已知数值。例如 `Copper`、`350` 和 `410` 必须出现在同一行，并可从搜索结果回跳原页。对真实样本记录原生正文字符差异、表格行列一致率和关键单元格逐项结果。
- [x] 对四张编号原图记录关键标签召回和错读。交付门槛为图 1 的 `Curation`、图 2 的 `20 Total Retrieved Documents` 和图 4 的 `Just right` 可检索且定位正确。逐项报告图 2、图 3 的轴标签、图例和刻度；有漏读的保留在验收结果中。曲线数值留待原始数据或人工核对。
- [x] 更新启动参数、示例覆盖配置和验收命令。执行 `TEST_DOCUMENTS_DSN=postgresql:///postgres .venv/bin/python -m unittest discover` 和 Ruff 检查，记录本地 Paddle 服务版本及实测结果。

## 验收结果

- 本地容器使用 PaddleOCR 3.4.0、PaddlePaddle 3.3.1 和 PaddleX 3.4.2。原有 PDF 版面入口和新增图片 OCR 入口均通过实测。四张原图各次请求约 4–12 秒，该次请求包含本地服务排队时间。
- 示例 PDF 的混合解析未触发整页 OCR，正文 Markdown 与默认原生解析一致。保留 29 页定位、24 张表、5 处跨页续表、8 张原始图片及 4 个编号图注。
- 合成扫描件的 `Copper | 350 | 410` 行及表头通过检索和原页定位校验。合成旋转页验证了裁图像素、表格页码和归一化坐标。缺少表格区域时证据仍提供原页和行号，该表独立输出。
- 图 1、2、3、4 的选定标签逐项精确匹配分别为 3/3、9/10、13/15、4/4。三个交付标签均可检索，并具有同一条文字证据的原页位置。图 2、图 3 的纵轴 `Accuracy` 仍有错读，图 3 的 `25th` 与相邻刻度粘连。
- 使用本地 PostgreSQL 和真实 PaddleOCR 服务运行全量测试，172 项通过。Ruff 检查通过。
