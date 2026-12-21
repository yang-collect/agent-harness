import {
  documentApi as api, documentFormat, documentStatusLabels,
  isDocumentActive as isActive, uploadDocument,
} from './document-api.js?v=2';

const byId = (id) => document.getElementById(id);
const notice = byId('documents-notice');
const fileInput = byId('document-file');
const formatInput = byId('document-format');
const parserInput = byId('document-parser');
const uploadForm = byId('document-upload');
const list = byId('document-list');
const statusText = byId('document-status');
const cancelButton = byId('document-cancel');
const reprocessButton = byId('document-reprocess');
const originalLink = byId('document-original');
const preview = byId('document-preview');
const warnings = byId('document-warnings');

const labels = {
  ...documentStatusLabels, processing: '处理中', completed: '已完成',
  submission: '等待调度', parsing: '解析原件', chunking: '切分正文',
  indexing: '写入索引', images: '处理图片', enrichment: '生成衍生产物',
};
const pageSize = 25;
let capabilities;
let base;
let page = 0;
let listRequest = 0;
let selected;
let detailRequest;
let pollTimer;
let uploading = false;

/** 创建 DOM 元素，可附带文本内容。 */
function element(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}

/** 更新页面顶部提示条文本；传空串时隐藏。 */
function showNotice(text = '') {
  notice.textContent = text;
  notice.hidden = !text;
}

/** 按当前选择的格式重建解析器下拉选项，首项为「默认解析器」。 */
function renderParsers() {
  parserInput.replaceChildren(new Option('默认解析器', ''));
  for (const [index, parser] of (capabilities.formats[formatInput.value] || []).entries()) {
    parserInput.add(new Option(parser.name + ' @ ' + parser.version, index));
  }
}

/** 同步文档列表按钮的选中高亮（aria-current）。 */
function markSelection() {
  for (const button of list.querySelectorAll('button')) {
    button.setAttribute('aria-current', String(button.dataset.id === selected?.id));
  }
}

/** 分页拉取文档列表并重建列表按钮。
 *
 * 用递增的请求序号丢弃过期响应；重建后恢复焦点与选中态，并同步上一页/下一页按钮的可用性。
 */
async function loadList(targetPage = page) {
  const request = ++listRequest;
  try {
    const query = new URLSearchParams({ limit: pageSize, offset: targetPage * pageSize });
    const result = await api(base + '?' + query);
    if (request !== listRequest) return;
    page = targetPage;
    const focusedId = list.contains(document.activeElement) ? document.activeElement.dataset.id : null;
    const rows = result.items.map((item) => {
      const title = item.title || '未命名文档';
      const button = element('button');
      button.type = 'button';
      button.className = 'session-button';
      button.dataset.id = item.document_id;
      button.append(element('span', title), element('small', labels[item.status] || item.status));
      button.addEventListener('click', () => selectDocument(item.document_id, title));
      return button;
    });
    list.replaceChildren(...(rows.length ? rows : [element('p', '当前范围内没有文档。')]));
    markSelection();
    rows.find((row) => row.dataset.id === focusedId)?.focus();
    const file = result.items.find((item) => item.document_id === selected?.id);
    if (file && !selected.generation) byId('document-title').textContent = file.title || '未命名文档';
    byId('document-pages').hidden = !page && !result.has_more;
    byId('documents-prev').disabled = !page;
    byId('documents-next').disabled = !result.has_more;
  } catch (error) {
    if (request === listRequest) showNotice('读取文档列表失败。 ' + error.message);
  }
}

/** 渲染解析状态行（状态 · 阶段 · 错误），并按活跃状态切换取消/重新处理按钮与警告列表的显隐。 */
function renderStatus(status) {
  const active = isActive(status.status);
  const label = labels[status.status] || status.status;
  const stage = labels[status.stage];
  statusText.textContent = [
    label, active && stage !== label ? stage : '', status.error?.message,
  ].filter(Boolean).join(' · ');
  cancelButton.hidden = !active;
  reprocessButton.hidden = active;
  warnings.hidden = !status.task_errors.length;
  byId('document-warning-list').replaceChildren(...status.task_errors.map(
    (error) => element('li', error.task + ' · ' + (error.message || error.code)),
  ));
}

/** 渲染指定代次的预览：原件链接、Markdown 正文、图片 OCR 文本与提取的资源列表。 */
function renderPreview(path, generation) {
  originalLink.href = path + '/originals/' + generation.source_revision;
  originalLink.hidden = false;
  byId('document-markdown').textContent = generation.markdown || '该版本没有 Markdown 正文。';
  byId('document-ocr').hidden = !generation.image_ocr.length;
  byId('document-ocr-text').textContent = generation.image_ocr.join('\n\n');
  const assets = byId('document-assets');
  assets.replaceChildren();
  if (generation.assets.length) {
    const entries = element('ul');
    for (const [index, asset] of generation.assets.entries()) {
      const link = element('a', '资源 ' + (index + 1) + ' · ' + asset.media_type);
      link.href = asset.url;
      link.target = '_blank';
      link.rel = 'noopener';
      const item = element('li');
      item.append(link);
      entries.append(item);
    }
    assets.append(element('h3', '提取的资源'), entries);
  }
  preview.hidden = false;
}

/** 拉取所选文档的最新状态与预览。
 *
 * 状态有变化时顺带刷新列表；预览按「代次/阶段」缓存避免重复请求；
 * 仍在解析中时 1.2 s 后自动续轮，重复调用会取消上一轮未完成的请求。
 */
async function refreshDetail(detail = selected) {
  if (!detail || detail !== selected) return;
  clearTimeout(pollTimer);
  detailRequest?.abort();
  const request = new AbortController();
  detailRequest = request;
  try {
    const status = detail.generation ? null : await api(detail.path, { signal: request.signal });
    if (request.signal.aborted) return;
    if (status) {
      const changed = detail.status?.status !== status.status;
      detail.status = status;
      byId('document-title').textContent = status.title || '未命名文档';
      renderStatus(status);
      if (changed) void loadList();
    }
    const generationId = detail.generation || status?.active_generation;
    const previewKey = generationId + '/' + status?.stage;
    if (generationId && detail.previewKey !== previewKey) {
      const query = new URLSearchParams({ generation: generationId });
      const generation = await api(detail.path + '/preview?' + query, { signal: request.signal });
      if (request.signal.aborted) return;
      byId('document-title').textContent = generation.metadata.title || status?.title || '未命名文档';
      renderPreview(detail.path, generation);
      detail.previewKey = previewKey;
    }
    if (detail.generation) statusText.textContent = '已发布版本';
  } catch (error) {
    if (!request.signal.aborted) statusText.textContent = '读取解析结果失败。 ' + error.message;
  } finally {
    if (!request.signal.aborted && isActive(detail.status?.status)) {
      pollTimer = setTimeout(() => refreshDetail(detail), 1200);
    }
  }
}

/** 选中一个文档：切换或首次选中时重置详情区并触发 refreshDetail。 */
function selectDocument(id, title, generation) {
  byId('document-title').textContent = title;
  if (selected?.id !== id || selected.generation !== generation) {
    selected = { id, path: base + '/' + encodeURIComponent(id), generation };
    statusText.textContent = '正在读取解析状态…';
    for (const node of [preview, warnings, originalLink, cancelButton, reprocessButton]) {
      node.hidden = true;
    }
    markSelection();
  }
  void refreshDetail();
}

/** 执行取消/重新处理等操作按钮：执行期间禁用按钮，成功后刷新详情，失败显示提示。 */
async function runAction(button, action) {
  const detail = selected;
  if (!detail?.status || cancelButton.disabled || reprocessButton.disabled) return;
  showNotice();
  button.disabled = true;
  try {
    await action(detail);
    await refreshDetail(detail);
  } catch (error) {
    if (detail === selected) showNotice(error.message);
  } finally {
    button.disabled = false;
  }
}

formatInput.addEventListener('change', renderParsers);
fileInput.addEventListener('change', () => {
  const name = fileInput.files[0]?.name || '';
  const format = documentFormat(name);
  formatInput.value = Object.hasOwn(capabilities.formats, format) ? format : '';
  renderParsers();
});

uploadForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file || uploading) return;
  if (file.size > capabilities.max_source_bytes) {
    showNotice('文件超过服务端允许的大小。');
    return;
  }
  showNotice();
  const format = formatInput.value;
  let overrides;
  if (parserInput.value !== '') {
    const parser = capabilities.formats[format][Number(parserInput.value)];
    overrides = {
      parser_rules: [{ format, parser: parser.name, version: parser.version }],
    };
  }
  const inputs = [fileInput, formatInput, parserInput, byId('document-submit')];
  uploading = true;
  for (const input of inputs) input.disabled = true;
  try {
    const result = await uploadDocument(base, file, format, overrides);
    uploadForm.reset();
    renderParsers();
    await loadList(0);
    selectDocument(result.document_id, file.name);
  } catch (error) {
    showNotice('上传失败。 ' + error.message);
  } finally {
    uploading = false;
    for (const input of inputs) input.disabled = false;
  }
});

byId('documents-refresh').addEventListener('click', () => {
  showNotice();
  void loadList();
  void refreshDetail();
});
byId('documents-prev').addEventListener('click', () => loadList(page - 1));
byId('documents-next').addEventListener('click', () => loadList(page + 1));
cancelButton.addEventListener('click', () => runAction(cancelButton, (detail) => api(
  detail.path + '/attempts/' + encodeURIComponent(detail.status.attempt_id) + '/cancel',
  { method: 'POST' },
)));
reprocessButton.addEventListener('click', () => runAction(reprocessButton, (detail) => api(
  detail.path + '/reprocess', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ request_key: crypto.randomUUID() }),
  },
)));

/** 校验租户/知识库名称：非空、不含斜杠、且不是「.」或「..」。 */
function validScopePart(name) {
  return name && !name.includes('/') && name !== '.' && name !== '..';
}

const scopeForm = byId('documents-scope');
scopeForm.addEventListener('submit', (event) => {
  const names = [scopeForm.elements.tenant, scopeForm.elements.knowledge_base];
  if (names.some((input) => !validScopePart(input.value.trim()))) {
    event.preventDefault();
    showNotice('请输入有效的租户和知识库名称，名称不能包含斜杠。');
  }
});

try {
  capabilities = await api('/api/documents');
  if (!capabilities.enabled) {
    showNotice('文档服务尚未启用。启动工作台时请配置 HARNESS_DOCUMENTS_DSN。');
  } else {
    const params = new URLSearchParams(location.search);
    const tenant = params.get('tenant')?.trim() ?? 'local';
    const knowledgeBase = params.get('knowledge_base')?.trim() ?? 'default';
    scopeForm.elements.tenant.value = tenant;
    scopeForm.elements.knowledge_base.value = knowledgeBase;
    base = '/api/documents/' + encodeURIComponent(tenant) + '/' + encodeURIComponent(knowledgeBase);
    formatInput.add(new Option('选择格式', '', true, true));
    for (const format of Object.keys(capabilities.formats).sort()) {
      formatInput.add(new Option(format.toUpperCase(), format));
    }
    renderParsers();
    const limit = capabilities.max_source_bytes / (1024 * 1024);
    byId('document-upload-limit').textContent = '单个文件上限 ' + limit + ' MiB';
    byId('documents-workspace').hidden = false;
    if (validScopePart(tenant) && validScopePart(knowledgeBase)) {
      showNotice();
      const documentId = params.get('document_id');
      if (documentId) selectDocument(documentId, '解析结果', params.get('generation') || undefined);
      await loadList();
    } else {
      byId('document-submit').disabled = true;
      byId('documents-refresh').disabled = true;
      showNotice('请输入有效的租户和知识库名称。');
    }
  }
} catch (error) {
  showNotice('读取文档服务配置失败。 ' + error.message);
}
