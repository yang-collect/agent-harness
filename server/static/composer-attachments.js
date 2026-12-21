import {
  defaultDocumentScope, documentApi, documentFormat, documentPreviewUrl,
  documentStatusLabels, isDocumentActive, uploadDocument,
} from './document-api.js?v=2';

const composer = document.getElementById('composer');
const input = document.getElementById('attach-files');
const list = document.getElementById('composer-attachments');
const notice = document.getElementById('attachment-notice');
let capabilitiesRequest;
const drafts = new Map([[null, createDraft()]]);
let draft = drafts.get(null);

/** 创建一份空的附件草稿：附件行映射、检查中标记与错误信息。 */
function createDraft() {
  return { rows: new Map(), checking: false, error: '' };
}

/** 依据草稿状态刷新附件列表显隐与提示条，并派发 attachmentschange 事件通知输入区联动。 */
function updateDraft(owner) {
  if (owner !== draft) return;
  list.hidden = !draft.rows.size;
  notice.textContent = draft.checking ? '正在检查附件服务…' : draft.error;
  notice.dataset.error = String(Boolean(draft.error));
  notice.hidden = !notice.textContent;
  list.dispatchEvent(new Event('attachmentschange'));
}

/** 切换到指定会话的附件草稿；adoptNewDraft 为真时把当前未归属会话的草稿登记给该会话。 */
export function switchAttachmentDraft(sessionId, adoptNewDraft = false) {
  if (adoptNewDraft) {
    drafts.set(sessionId, draft);
    drafts.delete(null);
  }
  if (!drafts.has(sessionId)) drafts.set(sessionId, createDraft());
  draft = drafts.get(sessionId);
  list.replaceChildren(...draft.rows.keys());
  updateDraft(draft);
}

/** 汇总当前草稿为可发送的附件列表；检查未完成或仍有失败占位时标记 blocked。 */
export function attachmentDraft() {
  const attachments = [...draft.rows.values()];
  return { attachments: attachments.filter(Boolean), blocked: draft.checking || attachments.includes(null) };
}

/** 消息发送成功后清空当前草稿：移除全部附件行并复位错误信息。 */
export function clearSentAttachments() {
  for (const row of draft.rows.keys()) row.remove();
  draft.rows.clear();
  draft.error = '';
  updateDraft(draft);
}

/** 按执行状态禁用或恢复附件选择与各行的移除按钮。 */
export function setAttachmentControlsDisabled(disabled) {
  input.disabled = disabled || draft.checking;
  for (const dismiss of list.querySelectorAll('.attachment-dismiss')) dismiss.disabled = disabled;
}

/** 构造单个附件行并上传：先按能力配置校验格式与大小上限，上传后轮询解析状态，
 * 完成前草稿中以 null 占位（阻塞发送）；移除按钮会同时中断上传与轮询。
 */
function addAttachment(file, owner, capabilities) {
  const row = document.createElement('li');
  row.className = 'composer-attachment';
  const mark = document.createElement('span');
  mark.className = 'attachment-mark';
  mark.setAttribute('aria-hidden', 'true');
  mark.innerHTML = '<svg class="icon"><use href="#i-file"></use></svg>';
  const info = document.createElement('div');
  info.className = 'attachment-info';
  const name = document.createElement('a');
  name.className = 'attachment-name';
  name.textContent = file.name;
  name.title = file.name;
  name.target = '_blank';
  name.rel = 'noopener';
  const status = document.createElement('span');
  status.className = 'attachment-status';
  status.setAttribute('role', 'status');
  const dismiss = document.createElement('button');
  dismiss.className = 'icon-button attachment-dismiss';
  dismiss.type = 'button';
  dismiss.textContent = '×';
  dismiss.title = '移除附件';
  dismiss.setAttribute('aria-label', '移除附件 ' + file.name);

  const controller = new AbortController();
  const { signal } = controller;
  let timer;
  dismiss.addEventListener('click', () => {
    controller.abort();
    clearTimeout(timer);
    const nextFocus = row.nextElementSibling || row.previousElementSibling;
    row.remove();
    owner.rows.delete(row);
    owner.error = '';
    updateDraft(owner);
    (nextFocus?.querySelector('button') || input).focus();
  });

  info.append(name, status);
  row.append(mark, info, dismiss);
  if (owner === draft) list.append(row);
  owner.rows.set(row, null);

  /** 更新该附件行的状态文案与错误样式。 */
  function setStatus(text, error = false) {
    if (status.textContent !== text) status.textContent = text;
    status.dataset.error = String(error);
  }

  /** 轮询文档解析状态并刷新行内展示，完成后把附件写入草稿；仍在活跃状态则 1.2 s 后续轮。 */
  async function poll(documentId) {
    try {
      const result = await documentApi(defaultDocumentScope + '/' + encodeURIComponent(documentId), { signal });
      if (signal.aborted) return;
      const label = documentStatusLabels[result.status] || result.status;
      setStatus(result.error ? label + ' · ' + result.error.message : label, ['failed', 'cancelled'].includes(result.status));
      if (result.status === 'completed' && result.active_generation) {
        const attachment = { document_id: documentId, generation: result.active_generation, title: file.name };
        name.href = documentPreviewUrl(attachment);
        owner.rows.set(row, attachment);
        updateDraft(owner);
      }
      if (isDocumentActive(result.status)) timer = setTimeout(() => poll(documentId), 1200);
    } catch (error) {
      if (!signal.aborted) setStatus('读取状态失败 · ' + error.message, true);
    }
  }

  const format = documentFormat(file.name);
  if (!capabilities.default_formats.includes(format)) {
    setStatus('不支持此文件格式', true);
    return;
  }
  if (file.size > capabilities.max_source_bytes) {
    setStatus('文件超过大小上限', true);
    return;
  }
  setStatus('上传中');
  uploadDocument(defaultDocumentScope, file, format).then((result) => {
    if (signal.aborted) return;
    name.href = documentPreviewUrl(result);
    setStatus(documentStatusLabels[result.status] || result.status);
    void poll(result.document_id);
  }).catch((error) => {
    if (!signal.aborted) setStatus('上传失败 · ' + error.message, true);
  });
}

/** 惰性请求文档服务能力并复用同一请求（并发去重）；服务未启用或超时则抛错，失败后允许重试。 */
function getCapabilities() {
  capabilitiesRequest ??= documentApi('/api/documents', { signal: AbortSignal.timeout(8000) })
    .then((capabilities) => {
      if (!capabilities.enabled) throw new Error('附件服务尚未启用。请用 sh start.sh 启动工作台。');
      return capabilities;
    })
    .catch((error) => {
      capabilitiesRequest = undefined;
      throw error;
    });
  return capabilitiesRequest;
}

/** 批量添加文件：先取能力配置，按每条消息的剩余配额截断，超额或请求失败写入草稿错误提示。 */
async function addFiles(files) {
  if (!files.length || input.disabled) return;
  const owner = draft;
  owner.checking = true;
  owner.error = '';
  updateDraft(owner);
  try {
    const capabilities = await getCapabilities();
    const available = Math.max(0, capabilities.max_chat_attachments - owner.rows.size);
    if (files.length > available) owner.error = '每条消息最多添加 ' + capabilities.max_chat_attachments + ' 个附件。';
    for (const file of files.slice(0, available)) addAttachment(file, owner, capabilities);
  } catch (error) {
    owner.error = '无法添加附件 · ' + error.message;
  } finally {
    owner.checking = false;
    updateDraft(owner);
  }
}

input.addEventListener('change', () => {
  const files = [...input.files];
  input.value = '';
  void addFiles(files);
});

composer.addEventListener('dragover', (event) => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = input.disabled ? 'none' : 'copy';
  composer.classList.toggle('is-dragging', !input.disabled);
});

composer.addEventListener('dragleave', (event) => {
  if (!composer.contains(event.relatedTarget)) composer.classList.remove('is-dragging');
});

composer.addEventListener('drop', (event) => {
  composer.classList.remove('is-dragging');
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  void addFiles([...event.dataTransfer.files]);
});
