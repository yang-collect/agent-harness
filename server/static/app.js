// Harness 工作台前端逻辑：会话管理、SSE 流式渲染与待办事项（审批/澄清）交互。
const byId = (id) => document.getElementById(id);
const conversation = byId('conversation');
const composer = byId('composer');
const message = byId('message');
const scrollArea = byId('scroll-area');
const panels = [...document.querySelectorAll('[data-panel]')];
const scrim = document.querySelector('.scrim');
const prompts = [...document.querySelectorAll('[data-message]')];
let sessions = [];
let current = null;
let busy = false;
let refreshTimer;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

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

async function request(path, body) {
  // 统一的 fetch 封装：非 2xx 响应优先取后端返回的 detail 作为错误信息。
  const response = await fetch(`/api${path}`, body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const detail = payload?.detail;
    throw new Error(typeof detail === 'string' ? detail : `请求失败（${response.status}）。`);
  }
  return response;
}

async function api(path, body) {
  return (await request(path, body)).json();
}

function notice(text = '') {
  byId('notice').textContent = text;
  byId('notice').hidden = !text;
}

function setConnection(online) {
  byId('connection').dataset.state = online ? 'online' : 'offline';
  byId('connection-label').textContent = online ? '服务已连接' : '服务未连接';
}

function scrollToEnd() {
  scrollArea.scrollTop = scrollArea.scrollHeight;
}

function renderSessions() {
  byId('session-title').textContent = current?.title || '新会话';
  byId('sessions').replaceChildren(...sessions.map((session) => {
    const button = element('button', 'session-button');
    button.type = 'button';
    button.title = session.title;
    button.setAttribute('aria-current', String(session.id === current?.id));
    button.append(icon('chat'), element('span', '', session.title));
    button.addEventListener('click', () => changeSession(session.id));
    return button;
  }));
}

function renderControls() {
  // 依据「本地正在执行」「会话执行中」「有待办」「可重试」四种状态，
  // 同步刷新输入框、按钮与状态提示的可用性。
  const running = busy || current?.busy;
  const waiting = Boolean(current?.pending.length);
  const retry = Boolean(current?.can_retry);
  message.disabled = Boolean(running || waiting || retry);
  message.placeholder = waiting ? '请处理上方的待办事项' : '发送消息给 Agent…';
  byId('send').disabled = message.disabled || !message.value.trim();
  byId('new-session').disabled = busy;
  byId('retry').hidden = !retry;
  byId('retry').disabled = Boolean(running);
  byId('run-status').textContent = running ? '执行中' : waiting ? '等待输入' : retry ? '等待重试' : '就绪';
  for (const prompt of prompts) prompt.disabled = Boolean(running);
  for (const button of byId('sessions').querySelectorAll('button')) button.disabled = busy;
  const pendingForm = conversation.querySelector('.pending-form');
  if (pendingForm) {
    for (const input of pendingForm.elements) input.disabled = Boolean(running);
  }
}

function appendMessage(role, text) {
  const article = element('article', 'message');
  article.dataset.role = role;
  const label = element('div', 'message-meta', { user: '你', answer: '你的补充', assistant: 'Harness' }[role]);
  if (role === 'assistant') label.prepend(icon('brand'));
  const content = element('div', 'message-text', text);
  article.append(label, content);
  conversation.append(article);
  return content;
}

function approvalButton(text, className, decision, id) {
  const button = element('button', className, text);
  button.type = 'button';
  button.addEventListener('click', () => run({ resume: { [id]: { type: decision } } }));
  return button;
}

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
    if (item.role !== 'tool') appendMessage(item.role, item.text);
  }
  if (state.pending.length) renderPending(state.pending);
  conversation.hidden = !conversation.childElementCount;
  byId('welcome').hidden = !conversation.hidden;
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

async function changeSession(id) {
  if (busy) return;
  setPanel();
  busy = true;
  renderControls();
  notice();
  try {
    // id 为空时创建新会话，否则加载已有会话的完整状态。
    const session = id ? { id } : await api('/sessions', {});
    applyState(await api(`/sessions/${session.id}`));
    setConnection(true);
  } catch (error) {
    notice(error.message);
  } finally {
    busy = false;
    renderControls();
  }
}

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
        const [event, data] = buffer.slice(0, boundary).split('\n');
        buffer = buffer.slice(boundary + 2);
        onEvent(event.slice(7), JSON.parse(data.slice(6)));
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function run(body) {
  if (busy || current?.busy) return;
  busy = true;
  notice();
  renderControls();
  let id = current?.id;
  let gotState = false;
  try {
    if (!id) {
      // 首次发送时先创建会话并加载其初始状态。
      ({ id } = await api('/sessions', {}));
      applyState(await api(`/sessions/${id}`));
    }
    const response = await request(`/sessions/${id}/run`, body);
    conversation.querySelector('.pending-form')?.remove();
    if (body.message) {
      appendMessage('user', body.message);
      message.value = '';
    }
    conversation.hidden = false;
    byId('welcome').hidden = true;
    scrollToEnd();
    const drafts = new Map();
    await readEvents(response, (event, data) => {
      if (event === 'delta') {
        // 仅当用户停留在接近底部（64px 内）时才自动滚动，避免打断手动翻阅历史。
        const following = scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 64;
        // 同一条 AI 消息的增量按 id 聚合到同一个 DOM 节点，避免产生碎片元素。
        if (!drafts.has(data.id)) drafts.set(data.id, appendMessage('assistant', ''));
        drafts.get(data.id).append(data.text);
        if (following) scrollToEnd();
      } else if (event === 'state') {
        gotState = true;
        applyState(data);
      } else if (event === 'error') notice(data.message);
    });
    // 流意外断开且未收到 state 事件时抛错，由下面的 catch 分支重新拉取会话状态。
    if (!gotState) throw new Error('事件流已断开，正在读取会话状态。');
    setConnection(true);
  } catch (error) {
    notice(error.message);
    if (id) {
      try {
        applyState(await api(`/sessions/${id}`));
      } catch {
        setConnection(false);
      }
    }
  } finally {
    busy = false;
    renderControls();
  }
}

function setPanel(name) {
  // 同一时间只打开一个面板；name 与当前已打开面板相同则视为关闭操作。
  let opened = false;
  for (const button of panels) {
    const panel = byId(button.dataset.panel);
    const open = button.dataset.panel === name && !panel.classList.contains('is-open');
    panel.classList.toggle('is-open', open);
    button.setAttribute('aria-expanded', String(open));
    if (open) opened = true;
  }
  scrim.hidden = !opened;
}

for (const button of panels) button.addEventListener('click', () => setPanel(button.dataset.panel));
scrim.addEventListener('click', () => setPanel());
document.addEventListener('keydown', (event) => { if (event.key === 'Escape') setPanel(); });
window.addEventListener('resize', () => {
  // 窗口在桌面/移动布局间切换时，触发按钮已不可见的面板会失去出入口，直接关闭。
  if (panels.some((button) => button.getAttribute('aria-expanded') === 'true' && !button.getClientRects().length)) setPanel();
});

byId('new-session').addEventListener('click', () => {
  message.value = '';
  changeSession();
});
byId('retry').addEventListener('click', () => run({ retry: true }));
for (const prompt of prompts) prompt.addEventListener('click', () => run({ message: prompt.dataset.message }));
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
  if (message.value.trim()) run({ message: message.value.trim() });
});

// 页面初始化：并行拉取运行模式与会话列表，恢复上次使用的会话。
try {
  const [info, history] = await Promise.all([api('/info'), api('/sessions')]);
  byId('mode').textContent = info.mode === 'demo' ? '离线演示' : '已配置模型';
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
