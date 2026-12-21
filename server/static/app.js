// Harness 工作台前端逻辑：会话管理、SSE 流式渲染与待办事项（审批/澄清）交互。
import {
  attachmentDraft, clearSentAttachments, setAttachmentControlsDisabled, switchAttachmentDraft,
} from './composer-attachments.js?v=2';
import { documentPreviewUrl } from './document-api.js?v=2';
import MarkdownIt from './vendor/markdown-it-15.1.0.min.js';

// 渲染结果经 innerHTML 写入，html:false 禁止内联 HTML，是防止模型输出注入脚本的安全边界，勿开启。
const markdown = new MarkdownIt({ html: false, breaks: true });
// 按 id 查找元素的快捷方式。
const byId = (id) => document.getElementById(id);
const conversation = byId('conversation');
const composer = byId('composer');
const message = byId('message');
const scrollArea = byId('scroll-area');
const mobile = matchMedia('(max-width: 720px)');
const sidebar = byId('sidebar');
const openSidebar = byId('open-sidebar');
const closeSidebar = byId('close-sidebar');
const inspector = byId('inspector');
const toggleInspector = byId('toggle-inspector');
const scrim = document.querySelector('.scrim');
let sessions = [];
let current = null;
let busy = false;
let refreshTimer;
let desktopSidebarOpen = true;
let mobileSidebarOpen = false;
let inspectorOpen = false;
const messageDrafts = new Map();

/** 创建 DOM 元素，可同时指定类名与文本内容。 */
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

/** 构造引用 SVG symbol 的图标节点（<use href="#i-名称">）。 */
function icon(name) {
  const namespace = 'http://www.w3.org/2000/svg';
  const node = document.createElementNS(namespace, 'svg');
  const use = document.createElementNS(namespace, 'use');
  node.classList.add('icon');
  node.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', `#i-${name}`);
  node.append(use);
  return node;
}

/** 统一的 API 请求封装：POST JSON 到 /api 前缀路径，返回原始响应。 */
async function request(path, body) {
  // 统一的 fetch 封装：非 2xx 响应优先取后端返回的 detail 作为错误信息。
  const response = await fetch(`/api${path}`, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const detail = payload?.detail;
    const problem = typeof detail === 'string' ? detail : detail?.message ?? detail?.[0]?.msg;
    throw new Error(problem || `请求失败（${response.status}）。`);
  }
  return response;
}

/** 在 request 的基础上把响应体解析为 JSON 返回。 */
async function api(path, body) {
  return (await request(path, body)).json();
}

/** 更新顶部提示条文本；传空串时隐藏提示条。 */
function notice(text = '') {
  byId('notice').textContent = text;
  byId('notice').hidden = !text;
}

/** 按在线状态切换连接指示灯的样式与文案。 */
function setConnection(online) {
  byId('connection').dataset.state = online ? 'online' : 'offline';
  byId('connection-label').textContent = online ? '服务已连接' : '服务未连接';
}

/** 把会话滚动区滚到底部，供新消息后保持跟随阅读。 */
function scrollToEnd() {
  scrollArea.scrollTop = scrollArea.scrollHeight;
}

/** 按会话是否为空切换欢迎页与对话区的显示。 */
function renderWorkspace(empty) {
  byId('workspace').classList.toggle('is-empty', empty);
  byId('welcome').hidden = !empty;
  scrollArea.hidden = empty;
}

/** 重建侧栏会话列表按钮，并同步标题栏的当前会话标题。 */
function renderSessions() {
  byId('session-title').textContent = current?.title || '新对话';
  byId('sessions').replaceChildren(...sessions.map((session) => {
    const button = element('button', 'session-button');
    button.type = 'button';
    button.title = session.title;
    button.setAttribute('aria-current', String(session.id === current?.id));
    button.append(element('span', '', session.title));
    button.addEventListener('click', () => changeSession(session.id));
    return button;
  }));
}

/** 同步刷新输入框、各按钮与状态提示的可用性。 */
function renderControls() {
  // 依据「本地正在执行」「会话执行中」「有待办」「可重试」四种状态，
  // 同步刷新输入框、按钮与状态提示的可用性。
  const running = busy || current?.busy;
  const waiting = Boolean(current?.pending.length);
  const retry = Boolean(current?.can_retry);
  const draft = attachmentDraft();
  message.disabled = Boolean(running || waiting || retry);
  message.placeholder = waiting ? '请处理上方的待办事项' : '发消息给 Harness';
  byId('send').disabled = message.disabled || draft.blocked || (!message.value.trim() && !draft.attachments.length);
  byId('send').title = draft.blocked ? '等待附件解析完成或移除失败的附件' : '发送消息';
  setAttachmentControlsDisabled(message.disabled);
  byId('new-session').disabled = busy;
  byId('retry').hidden = !retry;
  byId('retry').disabled = Boolean(running);
  byId('run-status').textContent = running ? '执行中' : waiting ? '等待输入' : retry ? '等待重试' : '就绪';
  for (const button of byId('sessions').querySelectorAll('button')) button.disabled = busy;
  const pendingForm = conversation.querySelector('.pending-form');
  if (pendingForm) {
    for (const input of pendingForm.elements) input.disabled = Boolean(running);
  }
}

/** 向会话追加一条消息气泡，返回内容节点供流式更新。
 *
 * 助手消息经 Markdown 渲染（禁用内联 HTML），其余角色为纯文本；附件渲染为指向文档预览的链接列表。
 */
function appendMessage(role, text, attachments = []) {
  const article = element('article', 'message');
  article.dataset.role = role;
  const label = element('div', 'message-meta', { user: '你', answer: '你的补充', assistant: 'Harness' }[role]);
  const content = element('div', 'message-text');
  if (role === 'assistant') {
    label.prepend(icon('brand'));
    content.classList.add('message-markdown');
    content.innerHTML = markdown.render(text ?? '');
  } else {
    content.textContent = text ?? '';
  }
  article.append(label);
  if (attachments.length) {
    const files = element('ul', 'message-attachments');
    files.setAttribute('aria-label', '文档附件');
    for (const attachment of attachments) {
      const item = element('li');
      const link = element('a', '', attachment.title);
      link.prepend(icon('file'));
      link.href = documentPreviewUrl(attachment);
      link.target = '_blank';
      link.rel = 'noopener';
      item.append(link);
      files.append(item);
    }
    article.append(files);
  }
  if (text || !attachments.length) article.append(content);
  conversation.append(article);
  return content;
}

/** 构造审批按钮：点击即以批准或拒绝的决定恢复对应的中断。 */
function approvalButton(text, className, decision, id) {
  const button = element('button', className, text);
  button.type = 'button';
  button.addEventListener('click', () => run({ resume: { [id]: { type: decision } } }));
  return button;
}

/** 渲染待办事项表单。
 *
 * 澄清类渲染为文本输入框，工具审批渲染为按钮（单项）或单选组（多项）；
 * 单条审批点击按钮直接恢复执行，多项待办通过表单一次性提交全部回答。
 */
function renderPending(items) {
  if (items.some((item) => item.type === 'unsupported')) {
    // 未知的中断类型无法构造回答，直接提示不可处理。
    conversation.append(element('p', 'pending-item', '当前中断类型无法在工作台处理。'));
    return;
  }
  const form = element('form', 'pending-form');
  form.setAttribute('aria-label', '待处理事项');
  const singleApproval = items.length === 1 && items[0].type === 'tool_approval';
  for (const item of items) {
    const field = element('div', 'pending-item');
    if (item.type === 'clarification') {
      // 澄清类待办渲染为文本输入框；工具审批渲染为按钮或单选组。
      const question = element('label', '', item.question);
      const answer = element('input');
      answer.type = 'text';
      answer.name = item.id;
      answer.placeholder = '输入你的回答';
      answer.required = true;
      answer.maxLength = 12000;
      answer.addEventListener('input', () => answer.setCustomValidity(''));
      question.append(answer);
      field.append(question);
    } else {
      field.append(element('strong', '', `工具审批 · ${item.name}`), element('pre', '', JSON.stringify(item.args, null, 2)));
      const choices = element('div', 'choices');
      if (singleApproval) {
        choices.append(approvalButton('批准', 'primary-button', 'approve', item.id), approvalButton('拒绝', 'secondary-button', 'reject', item.id));
      } else {
        for (const [decision, label] of [['approve', '批准'], ['reject', '拒绝']]) {
          const choice = element('label', '', label);
          const input = element('input');
          input.type = 'radio';
          input.name = item.id;
          input.value = decision;
          input.required = true;
          choice.prepend(input);
          choices.append(choice);
        }
      }
      field.append(choices);
    }
    form.append(field);
  }
  if (!singleApproval) {
    // 多项待办（澄清或多项审批）通过表单一次性提交全部回答；
    // 单条工具审批则由 approvalButton 直接发起 run，无需表单。
    const button = element('button', 'primary-button', items.length === 1 ? '提交回答' : '提交并继续');
    button.type = 'submit';
    form.append(button);
    form.addEventListener('submit', (event) => {
      event.preventDefault();
      const data = new FormData(form);
      const responses = {};
      for (const item of items) {
        const value = data.get(item.id).trim();
        if (!value) {
          const input = form.elements.namedItem(item.id);
          input.setCustomValidity('请输入非空白回答。');
          input.reportValidity();
          return;
        }
        responses[item.id] = item.type === 'clarification' ? { answer: value } : { type: value };
      }
      run({ resume: responses });
    });
  }
  conversation.append(form);
}

/** 重建右侧工具调用列表（新的在前），未审批的调用以「待审批」占位展示。 */
function renderTools(state) {
  const tools = state.messages.filter((item) => item.role === 'tool');
  // 尚未审批的工具调用没有对应消息，用假想的 pending 条目占位展示。
  for (const item of state.pending.filter((item) => item.type === 'tool_approval')) {
    tools.push({ name: item.name, status: 'pending', text: JSON.stringify(item.args, null, 2) });
  }
  byId('tool-list').replaceChildren(...(tools.length ? tools.map((tool) => {
    const entry = element('details', 'tool-entry');
    entry.dataset.status = tool.status;
    const summary = element('summary');
    const status = { success: '完成', error: '未完成', pending: '待审批' }[tool.status];
    summary.append(element('code', '', tool.name || 'tool'), ` · ${status}`);
    entry.append(summary, element('pre', '', tool.text));
    return entry;
  }).reverse() : [element('p', 'tools-empty', '当前没有工具调用')]));
}

/** 用服务端快照整体重建会话视图，并同步会话列表与 localStorage 记录。
 *
 * 会话仍在执行时安排 800ms 轮询，直到拿到 busy=false 的最终快照。
 */
function applyState(state) {
  clearTimeout(refreshTimer);
  current = state;
  const summary = { id: state.id, title: state.title };
  const index = sessions.findIndex((item) => item.id === state.id);
  if (index === -1) sessions.unshift(summary);
  else sessions[index] = summary;
  // 记住当前会话 ID 以便下次打开页面时恢复；localStorage 可能被禁用，失败可忽略。
  try { localStorage.setItem('harness-session', state.id); } catch {}

  conversation.replaceChildren();
  for (const item of state.messages) {
    if (item.role !== 'tool') appendMessage(item.role, item.text, item.attachments);
  }
  if (state.pending.length) renderPending(state.pending);
  renderWorkspace(!conversation.childElementCount);
  renderSessions();
  renderTools(state);
  renderControls();
  scrollToEnd();
  if (state.busy) {
    // 会话仍在执行时每 800ms 轮询一次，直到拿到 busy=false 的最终快照。
    refreshTimer = setTimeout(async () => {
      try {
        const updated = await api(`/sessions/${state.id}`);
        // 用户已切走会话或本地正在执行时，丢弃过期的轮询结果。
        if (!busy && current?.id === state.id) applyState(updated);
      } catch (error) {
        if (!busy && current?.id === state.id) notice(error.message);
      }
    }, 800);
  }
}

/** 切换到指定会话；id 为空则先创建新会话，切换时保存并恢复输入框草稿与附件草稿。 */
async function changeSession(id) {
  if (busy) return;
  closeOverlay();
  busy = true;
  renderControls();
  notice();
  try {
    // id 为空时创建新会话，否则加载已有会话的完整状态。
    const session = id ? { id } : await api('/sessions', {});
    const state = await api(`/sessions/${session.id}`);
    if (current?.id !== state.id) {
      messageDrafts.set(current?.id, message.value);
      message.value = messageDrafts.get(state.id) || '';
      switchAttachmentDraft(state.id);
    }
    applyState(state);
    setConnection(true);
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    renderControls();
  }
}

/** 解析 SSE 响应流：按空行分帧，逐帧解析 event 与 data 后回调 onEvent。 */
async function readEvents(response, onEvent) {
  // 解析 SSE 流：按空行分帧，event 行去掉「event: 」前缀、
  // data 行去掉「data: 」前缀后按 JSON 解析，逐帧回调 onEvent。
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      buffer += value;
      let boundary;
      while ((boundary = buffer.indexOf('\n\n')) !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (frame.startsWith(':')) continue;
        const [event, data] = frame.split('\n');
        onEvent(event.slice(7), JSON.parse(data.slice(6)));
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

/** 发送一轮对话并消费 SSE 事件流。
 *
 * 无会话时先创建；delta 事件按 rAF 合帧增量渲染助手气泡，state 事件用快照重建视图；
 * 流意外中断且未收到最终快照时回拉会话状态恢复展示。
 */
async function run(body, attachments = []) {
  if (busy || current?.busy) return;
  busy = true;
  notice();
  renderControls();
  let id = current?.id;
  let gotState = false;
  let streamError;
  try {
    if (!id) {
      // 首次发送时先创建会话并加载其初始状态。
      ({ id } = await api('/sessions', {}));
      const state = await api(`/sessions/${id}`);
      switchAttachmentDraft(id, true);
      applyState(state);
    }
    const response = await request(`/sessions/${id}/run`, body);
    conversation.querySelector('.pending-form')?.remove();
    if (body.message || body.attachments?.length) {
      appendMessage('user', body.message || '', attachments);
      message.value = '';
      clearSentAttachments();
    }
    renderWorkspace(false);
    scrollToEnd();
    const drafts = new Map();
    await readEvents(response, (event, data) => {
      if (event === 'delta') {
        if (!drafts.has(data.id)) {
          drafts.set(data.id, { content: null, text: '', scheduled: false });
        }
        const draft = drafts.get(data.id);
        draft.text += data.text;
        // scheduled+rAF 把连续 SSE 帧合并为每帧最多渲染一次，避免高频 innerHTML 重排。
        if (draft.scheduled) return;
        // 距底部 64px 内视为用户正跟随阅读；必须在追加气泡改变 scrollHeight 前采样。
        const following = scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 64;
        draft.content ??= appendMessage('assistant', '');
        draft.scheduled = true;
        // SSE 可能在 Markdown 标记中间分片，每帧用累计的原文更新一次。
        requestAnimationFrame(() => {
          draft.scheduled = false;
          // state 事件会重建会话 DOM；此回调排队期间气泡可能已被替换，
          // 节点脱离文档就不再渲染，避免旧节点覆盖新快照。
          if (!draft.content.isConnected) return;
          draft.content.innerHTML = markdown.render(draft.text);
          if (following) scrollToEnd();
        });
      } else if (event === 'state') {
        gotState = true;
        applyState(data);
      } else if (event === 'error') {
        streamError = data.message;
        notice(data.message);
      }
    });
    // 流意外断开且未收到 state 事件时抛错，由下面的 catch 分支重新拉取会话状态。
    if (!gotState) throw new Error(streamError || '事件流已断开，正在读取会话状态。');
    setConnection(true);
  } catch (error) {
    notice(error.message);
    if (id) {
      try {
        const state = await api(`/sessions/${id}`);
        if (!current) switchAttachmentDraft(id, true);
        applyState(state);
      } catch {
        setConnection(false);
      }
    }
  } finally {
    busy = false;
    renderControls();
  }
}

/** 按屏幕宽度与开关状态同步侧栏、检查器与遮罩的可见性及焦点管理。 */
function renderPanels() {
  const sidebarOpen = mobile.matches ? mobileSidebarOpen : desktopSidebarOpen;
  const overlayOpen = inspectorOpen || (mobile.matches && sidebarOpen);
  sidebar.hidden = !sidebarOpen;
  sidebar.inert = inspectorOpen;
  openSidebar.hidden = sidebarOpen;
  openSidebar.setAttribute('aria-expanded', String(sidebarOpen));
  inspector.hidden = !inspectorOpen;
  toggleInspector.setAttribute('aria-expanded', String(inspectorOpen));
  byId('workspace').inert = overlayOpen;
  toggleInspector.closest('header').inert = overlayOpen;
  scrim.hidden = !overlayOpen;
}

/** 关闭检查器与移动端侧栏等浮层，并把焦点还给触发按钮。 */
function closeOverlay() {
  const trigger = inspectorOpen ? toggleInspector : mobileSidebarOpen ? openSidebar : null;
  inspectorOpen = false;
  mobileSidebarOpen = false;
  renderPanels();
  trigger?.focus();
}

openSidebar.addEventListener('click', () => {
  if (mobile.matches) mobileSidebarOpen = true;
  else desktopSidebarOpen = true;
  inspectorOpen = false;
  renderPanels();
  closeSidebar.focus();
});
closeSidebar.addEventListener('click', () => {
  if (mobile.matches) mobileSidebarOpen = false;
  else desktopSidebarOpen = false;
  renderPanels();
  openSidebar.focus();
});
toggleInspector.addEventListener('click', () => {
  inspectorOpen = true;
  mobileSidebarOpen = false;
  renderPanels();
  byId('close-inspector').focus();
});
byId('close-inspector').addEventListener('click', closeOverlay);
scrim.addEventListener('click', closeOverlay);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !event.isComposing) closeOverlay();
});
mobile.addEventListener('change', closeOverlay);
renderPanels();

byId('new-session').addEventListener('click', () => changeSession());
byId('retry').addEventListener('click', () => run({ retry: true }));
/** 组装消息文本与附件草稿并触发 run；输入被禁用、附件未就绪或内容为空时忽略。 */
function sendMessage(text) {
  const draft = attachmentDraft();
  if (message.disabled || draft.blocked || (!text && !draft.attachments.length)) return;
  const body = text ? { message: text } : {};
  if (draft.attachments.length) {
    body.attachments = draft.attachments.map(({ document_id, generation }) => ({ document_id, generation }));
  }
  void run(body, draft.attachments);
}

byId('composer-attachments').addEventListener('attachmentschange', renderControls);
message.addEventListener('input', renderControls);
message.addEventListener('keydown', (event) => {
  // Enter 直接发送、Shift+Enter 换行；isComposing 与 keyCode 229 排除输入法组合中的回车。
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    if (!byId('send').disabled) composer.requestSubmit();
  }
});
composer.addEventListener('submit', (event) => {
  event.preventDefault();
  sendMessage(message.value.trim());
});

// 页面初始化：并行拉取运行模式与会话列表，恢复上次使用的会话。
try {
  const [info, history] = await Promise.all([api('/info'), api('/sessions')]);
  const demo = info.mode === 'demo';
  byId('demo-mode').hidden = !demo;
  byId('mode').textContent = demo ? '离线演示' : '已配置模型';
  sessions = history;
  let saved;
  // 读取上次记录的会话 ID，localStorage 不可用时忽略。
  try { saved = localStorage.getItem('harness-session'); } catch {}
  const initial = sessions.find((item) => item.id === saved) || sessions[0];
  if (initial) await changeSession(initial.id);
  else renderSessions();
  setConnection(true);
} catch {
  setConnection(false);
  notice('无法连接服务，请启动 Harness 后刷新页面。');
}
