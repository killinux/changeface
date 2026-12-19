// 抖音视频下载 · 内容脚本（隔离环境）
// 缓存 hook.js 送来的作品数据；在页面右侧放一个下载按钮；响应弹窗、快捷键和后台的下载进度。
(() => {
  'use strict';

  const D = self.DYDL;
  const TO_MAIN = '__dydl_from_isolated';
  const FROM_MAIN = '__dydl_from_main';
  const ID_RE = /^\d{8,25}$/;
  const MAX_ITEMS = 300;

  const items = new Map(); // id -> 作品（按最近更新排序）
  const waiters = new Map();
  let seq = 0;

  // ---------------------------------------------------------------- 和页面主世界通信

  document.addEventListener(FROM_MAIN, (e) => {
    let msg;
    try {
      msg = JSON.parse(e.detail);
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;
    if (msg.type === 'items' && Array.isArray(msg.items)) {
      msg.items.forEach(addItem);
    } else if (msg.type === 'located') {
      const done = waiters.get(msg.reqId);
      if (done) {
        waiters.delete(msg.reqId);
        done(msg.result);
      }
    }
  });

  function toMain(msg) {
    document.dispatchEvent(new CustomEvent(TO_MAIN, { detail: JSON.stringify(msg) }));
  }

  function askMain(msg, timeout = 1000) {
    const reqId = `${++seq}-${Math.random().toString(36).slice(2)}`;
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        waiters.delete(reqId);
        resolve(null);
      }, timeout);
      waiters.set(reqId, (r) => {
        clearTimeout(timer);
        resolve(r || null);
      });
      toMain({ ...msg, reqId });
    });
  }

  function addItem(raw) {
    const it = D.cleanItem(raw);
    if (!it) return;
    const merged = D.mergeItem(items.get(it.id), it);
    items.delete(it.id);
    items.set(it.id, merged);
    if (items.size > MAX_ITEMS) items.delete(items.keys().next().value);
  }

  // 主世界脚本可能比我们先跑，把它已经拿到的数据要过来
  toMain({ type: 'sync' });

  // ---------------------------------------------------------------- 当前作品

  function idFromUrl() {
    try {
      const u = new URL(location.href);
      const modal = u.searchParams.get('modal_id');
      if (modal && ID_RE.test(modal)) return modal;
      const m = u.pathname.match(/\/(?:video|note|slides)\/(\d{8,25})/);
      return m ? m[1] : '';
    } catch {
      return '';
    }
  }

  // 优先看屏幕上正在播放的视频属于哪个作品，找不到再看地址栏
  async function findCurrent() {
    const loc = await askMain({ type: 'locate' });
    if (loc && loc.item) addItem(loc.item);
    const locId = loc && ID_RE.test(String(loc.id)) ? String(loc.id) : '';
    const id = locId || idFromUrl();
    if (!id) return null;
    return { id, how: locId ? loc.how : 'url', item: items.get(id) || null };
  }

  function summary(it) {
    return {
      id: it.id,
      type: it.type,
      desc: it.desc,
      author: it.author,
      thumb: it.thumb,
      duration: it.duration,
      imageCount: it.images.length,
      noDownload: it.noDownload,
    };
  }

  function recentItems(limit = 100) {
    return [...items.values()]
      .filter((it) => it.type !== 'none')
      .reverse()
      .slice(0, limit)
      .map(summary);
  }

  // ---------------------------------------------------------------- 下载

  async function requestDownload(list, kind, variantKey) {
    try {
      const r = await chrome.runtime.sendMessage({ type: 'download', items: list, kind, variantKey });
      return r || { ok: false, error: '后台没有响应' };
    } catch (e) {
      const m = String((e && e.message) || e);
      return { ok: false, error: /context invalidated/i.test(m) ? '扩展刚更新过，请刷新页面后再试' : m };
    }
  }

  const baseName = (p) => String(p || '').split('/').pop();

  async function downloadCurrent() {
    const cur = await findCurrent();
    if (!cur) {
      toast('没找到正在看的视频，打开一个视频再试。', 'error');
      return;
    }
    if (!cur.item || cur.item.type === 'none') {
      toast('还没拿到这个作品的下载地址：等它开始播放后再试，不行就刷新页面。', 'error');
      return;
    }
    const r = await requestDownload([cur.item], 'auto');
    if (r.ok) toast(r.count > 1 ? `开始下载 ${r.count} 个文件` : `开始下载：${baseName(r.filename)}`, 'ok');
    else toast('下载失败：' + (r.error || '未知错误'), 'error');
  }

  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (!msg || typeof msg !== 'object') return;
    switch (msg.type) {
      case 'get-state':
        findCurrent().then((current) =>
          sendResponse({ ok: true, url: location.href, current, items: recentItems() })
        );
        return true;
      case 'download-items': {
        const list = (Array.isArray(msg.ids) ? msg.ids : []).map((id) => items.get(String(id))).filter(Boolean);
        if (!list.length) {
          sendResponse({ ok: false, error: '页面里已经没有这个作品的数据了，请重新打开它' });
          return;
        }
        requestDownload(list, msg.kind || 'auto', msg.variantKey).then(sendResponse);
        return true;
      }
      case 'download-current':
        downloadCurrent();
        sendResponse({ ok: true });
        return;
      case 'download-progress':
        toast(progressText(msg), 'ok', true);
        return;
      case 'download-status':
        onStatus(msg);
        return;
    }
  });

  function progressText(m) {
    const pct = m.total ? Math.min(99, Math.floor((m.received / m.total) * 100)) + '%' : D.formatSize(m.received);
    if (m.count > 1) return `正在下载：已完成 ${m.done}/${m.count}，当前 ${pct}`;
    const size = m.total ? `（${D.formatSize(m.received)} / ${D.formatSize(m.total)}）` : '';
    return `正在下载 ${pct}${size}：${baseName(m.filename)}`;
  }

  function onStatus(m) {
    if (m.state === 'canceled-all') return toast('已取消全部下载', 'ok');
    if (!m.pending && m.total > 1) {
      return toast(`下载完成：成功 ${m.done} 个${m.failed ? `，失败 ${m.failed} 个` : ''}`, m.failed ? 'error' : 'ok');
    }
    if (m.state === 'failed') return toast(`下载失败：${baseName(m.filename)}（${m.error || '未知原因'}）`, 'error');
    if (m.pending) return;
    if (m.state === 'complete') toast(`下载完成：${baseName(m.filename)}`, 'ok');
    else if (m.state === 'canceled') toast('已取消下载', 'ok');
  }

  // ---------------------------------------------------------------- 页面上的按钮和提示

  const ICON =
    '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M12 3.5v11m0 0-4.5-4.5m4.5 4.5 4.5-4.5M4.5 17.5v1.5a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-1.5" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  const CSS = `
    :host { all: initial; }
    .wrap { display: flex; align-items: center; gap: 10px; font: 13px/1.5 system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }
    .btn { all: unset; box-sizing: border-box; width: 44px; height: 44px; border-radius: 50%; display: grid; place-items: center;
      color: #fff; background: rgba(22, 24, 35, .74); border: 1px solid rgba(255, 255, 255, .2); cursor: pointer;
      box-shadow: 0 4px 14px rgba(0, 0, 0, .35); backdrop-filter: blur(8px); touch-action: none; transition: transform .15s, background-color .15s; }
    .btn:hover { background: #fe2c55; transform: scale(1.06); }
    .btn:active { transform: scale(.95); }
    .btn:focus-visible { outline: 2px solid #25f4ee; outline-offset: 2px; }
    .btn.busy svg { animation: pulse 1s ease-in-out infinite; }
    .btn[hidden] { display: none; }
    .toast { max-width: 320px; padding: 8px 12px; border-radius: 10px; color: #fff; background: rgba(22, 24, 35, .94);
      box-shadow: 0 6px 20px rgba(0, 0, 0, .35); border-left: 3px solid #25f4ee; word-break: break-all;
      opacity: 0; transform: translateX(8px); transition: opacity .2s, transform .2s; pointer-events: none; }
    .toast.error { border-left-color: #fe2c55; }
    .toast.show { opacity: 1; transform: none; }
    .toast:empty { display: none; }
    @keyframes pulse { 50% { opacity: .35; } }
    @media (prefers-reduced-motion: reduce) { .btn, .toast { transition: none; } .btn.busy svg { animation: none; } }
  `;

  const ui = { host: null, btn: null, toast: null, timer: 0, bottom: 168 };

  function buildUi() {
    if (ui.host) return;
    const host = document.createElement('dydl-root');
    host.style.cssText = 'all:initial;position:fixed;right:16px;z-index:2147483646;display:block;';
    const root = host.attachShadow({ mode: 'open' });
    root.innerHTML =
      `<style>${CSS}</style><div class="wrap">` +
      '<div class="toast" role="status" aria-live="polite"></div>' +
      `<button class="btn" type="button" title="下载当前视频（可上下拖动）" aria-label="下载当前视频">${ICON}</button></div>`;
    ui.host = host;
    ui.btn = root.querySelector('.btn');
    ui.toast = root.querySelector('.toast');
    setBottom(ui.bottom);

    // 点击下载；按住上下拖动可以挪位置
    let drag = null;
    let dragged = false;
    ui.btn.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      drag = { y: e.clientY, bottom: ui.bottom, moved: false };
      ui.btn.setPointerCapture(e.pointerId);
    });
    ui.btn.addEventListener('pointermove', (e) => {
      if (!drag) return;
      const dy = e.clientY - drag.y;
      if (Math.abs(dy) > 4) drag.moved = true;
      if (drag.moved) setBottom(drag.bottom - dy);
    });
    const endDrag = () => {
      if (!drag) return;
      dragged = drag.moved;
      drag = null;
      if (dragged) chrome.storage.local.set({ btnBottom: ui.bottom }).catch(() => {});
    };
    ui.btn.addEventListener('pointerup', endDrag);
    ui.btn.addEventListener('pointercancel', endDrag);
    ui.btn.addEventListener('click', async () => {
      if (dragged) {
        dragged = false;
        return;
      }
      if (ui.btn.classList.contains('busy')) return;
      ui.btn.classList.add('busy');
      try {
        await downloadCurrent();
      } finally {
        ui.btn.classList.remove('busy');
      }
    });

    placeHost();
  }

  function setBottom(b) {
    ui.bottom = Math.max(12, Math.min(b, window.innerHeight - 60));
    if (ui.host) ui.host.style.bottom = ui.bottom + 'px';
  }

  // 网页全屏时只有全屏元素里的内容可见，把按钮挪进去
  function placeHost() {
    if (!ui.host || !document.documentElement) return;
    const fs = document.fullscreenElement;
    const parent = fs && fs.tagName !== 'VIDEO' ? fs : document.documentElement;
    if (ui.host.parentNode !== parent) parent.appendChild(ui.host);
  }

  // sticky：下载进度，持续刷新期间不消失（停止刷新 8 秒后自动隐藏）
  function toast(text, kind = 'ok', sticky = false) {
    buildUi();
    placeHost();
    const el = ui.toast;
    const wasShown = el.classList.contains('show');
    el.textContent = text;
    el.className = 'toast ' + kind;
    if (!wasShown) void el.offsetWidth; // 重新触发过渡动画
    el.classList.add('show');
    clearTimeout(ui.timer);
    ui.timer = setTimeout(
      () => {
        el.classList.remove('show');
        ui.timer = setTimeout(() => {
          el.textContent = '';
        }, 250);
      },
      sticky ? 8000 : kind === 'error' ? 6000 : 3500
    );
  }

  async function initUi() {
    const [settings, local] = await Promise.all([
      D.getSettings(),
      chrome.storage.local.get({ btnBottom: ui.bottom }).catch(() => ({ btnBottom: ui.bottom })),
    ]);
    ui.bottom = Number(local.btnBottom) || ui.bottom;
    buildUi();
    ui.btn.hidden = !settings.showButton;
  }

  document.addEventListener('fullscreenchange', placeHost);
  window.addEventListener('resize', () => setBottom(ui.bottom));
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === 'sync' && changes.showButton && ui.btn) ui.btn.hidden = !changes.showButton.newValue;
  });

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initUi, { once: true });
  else initUi();
})();
