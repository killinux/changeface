// 抖音视频下载 · 后台 Service Worker
//
// 下载流程：离屏文档用 fetch 取文件（这里的 declarativeNetRequest 规则给它补上 Referer）
// → 做成 blob: 地址 → chrome.downloads 存到下载文件夹。
// 为什么绕一圈：抖音一部分 CDN 节点不带 douyin 的 Referer 就返回 403，而 chrome.downloads 发出的
// 请求既不能设置 Referer，也不受 declarativeNetRequest 影响（实测过）。
// 离屏文档取不到时（比如新的 CDN 域名不在权限列表里），退回浏览器原生下载，按顺序试每个备用地址。
// 同时最多下 3 个文件；状态放在 storage.session，Service Worker 被回收后还能接着处理。
importScripts('shared.js');

const D = self.DYDL;
const RULE_ID = 1;
const MAX_ACTIVE = 3;
const STATE_KEY = 'dlState';
const OFFSCREEN_PATH = 'offscreen/offscreen.html';
const OFFSCREEN_URL = chrome.runtime.getURL(OFFSCREEN_PATH);
const BLOB_PREFIX = 'blob:' + self.location.origin + '/';

// ---------------------------------------------------------------- Referer 规则
// 只作用于“不属于任何标签页”的请求（tabId = -1：离屏文档、弹窗），抖音页面自己的请求不受影响。

async function ensureRules() {
  await chrome.declarativeNetRequest.updateSessionRules({
    removeRuleIds: [RULE_ID],
    addRules: [
      {
        id: RULE_ID,
        priority: 1,
        action: {
          type: 'modifyHeaders',
          requestHeaders: [{ header: 'referer', operation: 'set', value: 'https://www.douyin.com/' }],
        },
        condition: { requestDomains: D.CDN_DOMAINS, tabIds: [chrome.tabs.TAB_ID_NONE] },
      },
    ],
  });
}

const warn = (what) => (e) => console.warn('[抖音下载] ' + what, e);
let rulesReady = ensureRules().catch(warn('设置 Referer 规则失败'));
chrome.runtime.onInstalled.addListener(() => {
  rulesReady = ensureRules().catch(warn('设置 Referer 规则失败'));
});
chrome.runtime.onStartup.addListener(() => {
  rulesReady = ensureRules().catch(warn('设置 Referer 规则失败'));
});

// ---------------------------------------------------------------- 离屏文档

let creating = null;

async function hasOffscreen() {
  const ctx = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [OFFSCREEN_URL],
  });
  return ctx.length > 0;
}

async function ensureOffscreen() {
  if (await hasOffscreen()) return;
  if (!creating) {
    creating = chrome.offscreen
      .createDocument({
        url: OFFSCREEN_PATH,
        reasons: ['BLOBS'],
        justification: '抖音的 CDN 要求带 Referer，先在扩展里取到文件再保存',
      })
      .catch((e) => {
        if (!/single offscreen/i.test(String(e && e.message))) throw e;
      })
      .finally(() => {
        creating = null;
      });
  }
  await creating;
}

async function sendToOffscreen(msg) {
  await rulesReady;
  await ensureOffscreen();
  let err = null;
  for (let i = 0; i < 5; i++) {
    try {
      const r = await chrome.runtime.sendMessage({ target: 'offscreen', ...msg });
      if (r && r.ok) return r;
    } catch (e) {
      err = e;
    }
    await new Promise((res) => setTimeout(res, 200));
  }
  throw err || new Error('离屏文档没有响应');
}

// 不需要结果，也不值得为它新建离屏文档的消息（撤销 blob 地址等）
function postToOffscreen(msg) {
  chrome.runtime.sendMessage({ target: 'offscreen', ...msg }).catch(() => {});
}

async function closeOffscreenIfIdle(st) {
  if (st.queue.length || Object.keys(st.active).length) return;
  try {
    if (await hasOffscreen()) await chrome.offscreen.closeDocument();
  } catch {}
}

// ---------------------------------------------------------------- 状态

// 所有读写状态的操作串行执行，避免几个下载同时结束时互相覆盖
let lock = Promise.resolve();
function locked(fn) {
  const run = lock.then(fn, fn);
  lock = run.catch(() => {});
  return run;
}

let memState = null; // 最近一次读写的状态，转发进度时用，不用每次读 storage
const progress = new Map(); // jobId -> { received, total }

const emptyState = () => ({ queue: [], active: {}, byDownload: {}, tabs: {} });

async function loadState() {
  const got = await chrome.storage.session.get(STATE_KEY);
  const st = got[STATE_KEY];
  memState = st && typeof st === 'object' ? { ...emptyState(), ...st } : emptyState();
  return memState;
}

async function saveState(st) {
  memState = st;
  await chrome.storage.session.set({ [STATE_KEY]: st });
  const n = st.queue.length + Object.keys(st.active).length;
  chrome.action.setBadgeBackgroundColor({ color: '#fe2c55' }).catch(() => {});
  chrome.action.setBadgeText({ text: n ? String(n) : '' }).catch(() => {});
}

const REASONS = {
  SERVER_FORBIDDEN: '服务器拒绝，链接可能过期了，重新打开这个视频再下',
  SERVER_UNAUTHORIZED: '服务器拒绝，链接可能过期了，重新打开这个视频再下',
  SERVER_BAD_CONTENT: '服务器没有返回文件，链接可能过期了',
  SERVER_FAILED: '服务器出错',
  SERVER_NO_RANGE: '服务器出错',
  NETWORK_FAILED: '网络错误',
  NETWORK_TIMEOUT: '网络超时',
  NETWORK_DISCONNECTED: '网络断开',
  NETWORK_SERVER_DOWN: '服务器连不上',
  FILE_ACCESS_DENIED: '没有权限写入下载文件夹',
  FILE_NO_SPACE: '磁盘空间不足',
  FILE_NAME_TOO_LONG: '文件名太长',
  FILE_TOO_LARGE: '文件太大',
  FILE_BLOCKED: '被浏览器拦截',
  FILE_SECURITY_CHECK_FAILED: '被浏览器拦截',
  FILE_VIRUS_INFECTED: '被浏览器拦截',
  FILE_FAILED: '写入文件失败',
};

function notifyTab(tabId, msg) {
  if (typeof tabId === 'number' && tabId >= 0) chrome.tabs.sendMessage(tabId, msg).catch(() => {});
}

function pendingFor(st, tabId) {
  return (
    st.queue.filter((j) => j.tabId === tabId).length +
    Object.values(st.active).filter((j) => j.tabId === tabId).length
  );
}

// 一个文件结束（完成 / 失败 / 取消）：清理、通知页面
function finish(st, job, state, error) {
  delete st.active[job.id];
  if (job.downloadId != null) delete st.byDownload[job.downloadId];
  progress.delete(job.id);
  if (job.blobUrl) postToOffscreen({ type: 'revoke', jobId: job.id });
  const t = st.tabs[job.tabId] || (st.tabs[job.tabId] = { total: 0, done: 0, failed: 0 });
  if (state === 'complete') t.done++;
  else if (state === 'failed') t.failed++;
  const pending = pendingFor(st, job.tabId);
  notifyTab(job.tabId, {
    type: 'download-status',
    state,
    filename: job.filename,
    error,
    pending,
    total: t.total,
    done: t.done,
    failed: t.failed,
  });
  if (!pending) delete st.tabs[job.tabId];
}

// ---------------------------------------------------------------- 下载

// 原生下载：按顺序试每个地址，直到 Chrome 接受；下载中途失败由 onChanged 换下一个地址
async function startNative(st, job) {
  job.stage = 'native';
  while (job.i < job.urls.length) {
    try {
      const id = await chrome.downloads.download({
        url: job.urls[job.i],
        filename: job.filename,
        conflictAction: 'uniquify',
      });
      job.downloadId = id;
      st.byDownload[id] = job.id;
      return;
    } catch (e) {
      const m = String((e && e.message) || e);
      if (/filename/i.test(m) && job.filename !== job.fallback) {
        job.filename = job.fallback; // Chrome 不接受这个文件名，换成只用作品 id 的名字
        continue;
      }
      job.lastError = m;
      job.i++;
    }
  }
  finish(st, job, 'failed', job.lastError || '没有可用的下载地址');
}

// 离屏文档取到文件之后：把 blob: 地址存成文件
async function saveBlob(st, job, blobUrl) {
  job.stage = 'save';
  job.blobUrl = blobUrl;
  for (;;) {
    try {
      const id = await chrome.downloads.download({ url: blobUrl, filename: job.filename, conflictAction: 'uniquify' });
      job.downloadId = id;
      st.byDownload[id] = job.id;
      return;
    } catch (e) {
      const m = String((e && e.message) || e);
      if (/filename/i.test(m) && job.filename !== job.fallback) {
        job.filename = job.fallback;
        continue;
      }
      finish(st, job, 'failed', m);
      return;
    }
  }
}

async function startJob(st, job) {
  st.active[job.id] = job;
  if (job.mode === 'native') {
    await startNative(st, job);
    return;
  }
  job.stage = 'fetch';
  try {
    await sendToOffscreen({ type: 'fetch', job: { id: job.id, urls: job.urls, mime: job.mime } });
  } catch (e) {
    job.mode = 'native'; // 离屏文档用不了，直接用浏览器下载
    job.i = 0;
    job.lastError = String((e && e.message) || e);
    await startNative(st, job);
  }
}

async function pump(st) {
  while (Object.keys(st.active).length < MAX_ACTIVE && st.queue.length) {
    await startJob(st, st.queue.shift());
  }
}

// 离屏文档发来的消息
const lastForward = new Map(); // tabId -> 上次转发进度的时间

function forwardProgress(jobId) {
  const st = memState;
  if (!st) {
    loadState().catch(() => {});
    return;
  }
  const job = st.active[jobId];
  if (!job || job.tabId < 0) return;
  const now = Date.now();
  if (now - (lastForward.get(job.tabId) || 0) < 500) return;
  lastForward.set(job.tabId, now);
  const t = st.tabs[job.tabId] || { total: 1, done: 0 };
  const p = progress.get(jobId) || {};
  notifyTab(job.tabId, {
    type: 'download-progress',
    filename: job.filename,
    received: p.received || 0,
    total: p.total || 0,
    done: t.done || 0,
    count: t.total || 1,
  });
}

function onOffscreenMessage(msg) {
  if (msg.type === 'fetch-progress') {
    progress.set(msg.jobId, { received: Number(msg.received) || 0, total: Number(msg.total) || 0 });
    forwardProgress(msg.jobId);
    return;
  }
  if (msg.type !== 'fetch-done' && msg.type !== 'fetch-failed') return;
  locked(async () => {
    const st = await loadState();
    const job = st.active[msg.jobId];
    if (!job || job.stage !== 'fetch') {
      if (msg.type === 'fetch-done') postToOffscreen({ type: 'revoke', jobId: msg.jobId });
      return;
    }
    if (msg.type === 'fetch-done' && String(msg.blobUrl).startsWith(BLOB_PREFIX)) {
      job.filename = D.fixExtension(job.filename, msg.contentType, job.kind);
      job.fallback = D.fixExtension(job.fallback, msg.contentType, job.kind);
      await saveBlob(st, job, String(msg.blobUrl));
    } else if (msg.aborted) {
      finish(st, job, 'canceled');
    } else {
      // 离屏文档取不到，退回浏览器原生下载再试一遍
      progress.delete(job.id);
      job.mode = 'native';
      job.i = 0;
      job.lastError = String(msg.error || '');
      await startNative(st, job);
    }
    await pump(st);
    await saveState(st);
    await closeOffscreenIfIdle(st);
  });
}

chrome.downloads.onChanged.addListener((delta) => {
  if (!delta.state || delta.state.current === 'in_progress') return;
  locked(async () => {
    const st = await loadState();
    const jobId = st.byDownload[delta.id];
    const job = jobId && st.active[jobId];
    if (!job) return;
    delete st.byDownload[delta.id];
    job.downloadId = null;
    const reason = (delta.error && delta.error.current) || '';
    if (delta.state.current === 'complete') {
      finish(st, job, 'complete');
    } else if (reason === 'USER_CANCELED') {
      finish(st, job, 'canceled');
    } else if (job.stage === 'native' && job.i + 1 < job.urls.length) {
      // 换下一个地址重试，失败的那条从下载列表里删掉
      job.i++;
      chrome.downloads.erase({ id: delta.id }).catch(() => {});
      await startNative(st, job);
    } else {
      finish(st, job, 'failed', REASONS[reason] || reason || '未知原因');
    }
    await pump(st);
    await saveState(st);
    await closeOffscreenIfIdle(st);
  });
});

async function handleDownload(msg, sender) {
  const settings = await D.getSettings();
  const list = (Array.isArray(msg.items) ? msg.items : []).map(D.cleanItem).filter(Boolean);
  if (!list.length) return { ok: false, error: '没有作品数据' };
  const tabId = sender.tab && typeof sender.tab.id === 'number' ? sender.tab.id : -1;
  const opts = { kind: msg.kind || 'auto', variantKey: list.length === 1 ? msg.variantKey : undefined };
  const jobs = [];
  for (const item of list) {
    for (const j of D.buildJobs(item, opts, settings)) {
      jobs.push({ ...j, id: crypto.randomUUID(), i: 0, tabId, mode: 'blob', stage: 'queued', downloadId: null, blobUrl: '' });
    }
  }
  if (!jobs.length) {
    const why = { music: '这个作品没有可下载的音乐', cover: '没有封面地址', images: '这个作品没有图片' }[opts.kind];
    return { ok: false, error: why || '没有找到带声音的完整视频文件' };
  }
  await locked(async () => {
    const st = await loadState();
    st.queue.push(...jobs);
    const t = st.tabs[tabId] || (st.tabs[tabId] = { total: 0, done: 0, failed: 0 });
    t.total += jobs.length;
    await pump(st);
    await saveState(st);
  });
  return { ok: true, count: jobs.length, filename: jobs[0].filename };
}

async function jobsSummary() {
  const st = await loadState();
  return {
    ok: true,
    queued: st.queue.length,
    active: Object.values(st.active).map((j) => ({
      id: j.id,
      itemId: j.itemId,
      filename: j.filename,
      stage: j.stage,
      ...(progress.get(j.id) || {}),
    })),
  };
}

function cancelAll() {
  return locked(async () => {
    const st = await loadState();
    const all = [...st.queue, ...Object.values(st.active)];
    for (const job of Object.values(st.active)) {
      if (job.downloadId != null) chrome.downloads.cancel(job.downloadId).catch(() => {});
    }
    progress.clear();
    await saveState(emptyState());
    // 关掉离屏文档：正在取的文件全部中断，blob 地址全部释放
    try {
      if (await hasOffscreen()) await chrome.offscreen.closeDocument();
    } catch {}
    for (const tabId of new Set(all.map((j) => j.tabId))) {
      notifyTab(tabId, { type: 'download-status', state: 'canceled-all', pending: 0 });
    }
    return { ok: true, canceled: all.length };
  });
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg !== 'object' || sender.id !== chrome.runtime.id) return;
  if (msg.target === 'background') {
    if (sender.url === OFFSCREEN_URL) onOffscreenMessage(msg);
    return;
  }
  if (msg.target) return; // 发给离屏文档的
  const reply = (p) => {
    p.then(sendResponse, (e) => sendResponse({ ok: false, error: String((e && e.message) || e) }));
    return true;
  };
  if (msg.type === 'download') return reply(handleDownload(msg, sender));
  if (msg.type === 'get-jobs') return reply(jobsSummary());
  if (msg.type === 'cancel-all') return reply(cancelAll());
});

// Service Worker 重新启动时：离屏文档如果已经不在了，还在“取文件”的任务重新排队
locked(async () => {
  const st = await loadState();
  const stuck = Object.values(st.active).filter((j) => j.stage === 'fetch');
  if (!stuck.length || (await hasOffscreen())) return;
  for (const j of stuck) {
    delete st.active[j.id];
    st.queue.unshift(j);
  }
  await pump(st);
  await saveState(st);
}).catch(warn('恢复下载队列失败'));

// ---------------------------------------------------------------- 快捷键

chrome.commands.onCommand.addListener(async (command, tab) => {
  if (command !== 'download-current') return;
  let target = tab;
  if (!target || target.id == null) [target] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  if (target && target.id != null) chrome.tabs.sendMessage(target.id, { type: 'download-current' }).catch(() => {});
});
