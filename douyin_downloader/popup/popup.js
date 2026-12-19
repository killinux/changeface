// 抖音视频下载 · 弹窗：显示当前视频、选清晰度下载、列出本页已加载的作品、设置
(() => {
  'use strict';

  const D = self.DYDL;
  const $ = (id) => document.getElementById(id);
  const DOUYIN_RE = /^https:\/\/www\.douyin\.com\//;
  const DL_ICON =
    '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><path d="M12 3.5v11m0 0-4.5-4.5m4.5 4.5 4.5-4.5M4.5 17.5v1.5a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-1.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  const SAMPLE = { id: '7300000000000000000', author: '作者昵称', desc: '视频标题 #话题', createTime: 1700000000 };

  let tabId = null;
  let settings = { ...D.DEFAULT_SETTINGS };
  let state = null;

  const baseName = (p) => String(p || '').split('/').pop();

  init();

  async function init() {
    settings = await D.getSettings();
    bindSettings();
    bindFooter();
    pollJobs();
    const tab = await getTab();
    tabId = tab ? tab.id : null;
    if (!tab || !DOUYIN_RE.test(tab.url || '')) {
      showStatus('在抖音网页版（www.douyin.com）打开视频后再点我。', '打开抖音', () =>
        chrome.tabs.create({ url: 'https://www.douyin.com/' })
      );
      return;
    }
    try {
      state = await chrome.tabs.sendMessage(tabId, { type: 'get-state' });
    } catch {
      state = null;
    }
    if (!state || !state.ok) {
      showStatus('这个页面是在安装或更新扩展之前打开的，刷新一下就能用。', '刷新页面', async () => {
        await chrome.tabs.reload(tabId);
        window.close();
      });
      return;
    }
    render();
  }

  async function getTab() {
    // 调试用：popup.html?tab=<标签页 id>
    const q = new URLSearchParams(location.search).get('tab');
    if (q) {
      try {
        return await chrome.tabs.get(Number(q));
      } catch {
        return null;
      }
    }
    const [t] = await chrome.tabs.query({ active: true, currentWindow: true });
    return t || null;
  }

  function showStatus(text, label, action) {
    $('view-status').hidden = false;
    $('view-current').hidden = true;
    $('view-list').hidden = true;
    $('status-text').textContent = text;
    const b = $('status-action');
    b.hidden = !label;
    if (label) {
      b.textContent = label;
      b.onclick = action;
    }
  }

  function render() {
    const cur = state.current;
    const list = state.items || [];
    if (!cur && !list.length) {
      showStatus('还没有检测到视频。播放一个视频后再点我。');
      return;
    }
    $('view-status').hidden = true;
    renderCurrent(cur);
    renderList(list, cur && cur.id);
  }

  // ---------------------------------------------------------------- 当前作品

  function renderCurrent(cur) {
    const sec = $('view-current');
    sec.hidden = !cur;
    if (!cur) return;
    const it = cur.item;
    const thumb = $('cur-thumb');
    const ready = it && it.type !== 'none';

    $('cur-desc').textContent = ready ? it.desc || '（无标题）' : '还没拿到这个作品的下载地址';
    thumb.hidden = !(ready && it.thumb);
    if (ready && it.thumb) {
      thumb.src = it.thumb;
      thumb.classList.toggle('wide', it.width > it.height);
      thumb.onerror = () => (thumb.hidden = true);
    }
    for (const id of ['dl-main', 'dl-music', 'dl-cover']) $(id).hidden = !ready;
    $('cur-variant-row').hidden = true;
    $('cur-note').hidden = !(ready && it.noDownload);
    if (!ready) {
      $('cur-meta').textContent = '等视频开始播放后再打开这个窗口；还不行就刷新页面。';
      return;
    }

    const meta = [];
    if (it.author) meta.push('@' + it.author);
    if (it.type === 'images') {
      meta.push(`图集 ${it.images.length} 张`);
      const live = it.images.filter((im) => im.live.length).length;
      if (live) meta.push(`含 ${live} 个实况`);
      $('dl-main').textContent = `下载全部图片（${it.images.length} 张）`;
    } else {
      if (it.duration) meta.push(D.formatDuration(it.duration));
      if (it.width && it.height) meta.push(`${it.width}×${it.height}`);
      $('dl-main').textContent = '下载视频';
      const sel = $('cur-variant');
      sel.textContent = '';
      for (const v of D.sortVariants(it.videos, settings.quality)) {
        const o = document.createElement('option');
        o.value = v.key;
        o.textContent = D.variantLabel(v);
        sel.append(o);
      }
      $('cur-variant-row').hidden = it.videos.length < 2;
    }
    if (it.createTime) meta.push(D.formatDate(it.createTime));
    $('cur-meta').textContent = meta.join(' · ');
    $('dl-music').disabled = !it.music;
    $('dl-cover').disabled = !(it.covers.length || it.thumb);

    const result = $('cur-result');
    $('dl-main').onclick = () =>
      download([it.id], 'auto', it.type === 'video' ? $('cur-variant').value : undefined, result);
    $('dl-music').onclick = () => download([it.id], 'music', undefined, result);
    $('dl-cover').onclick = () => download([it.id], 'cover', undefined, result);
  }

  async function download(ids, kind, variantKey, resultEl) {
    setResult(resultEl, '正在开始下载…');
    let r;
    try {
      r = await chrome.tabs.sendMessage(tabId, { type: 'download-items', ids, kind, variantKey });
    } catch {
      r = { ok: false, error: '页面没有响应，请刷新页面后再试' };
    }
    if (r && r.ok) {
      setResult(resultEl, r.count > 1 ? `已开始下载 ${r.count} 个文件` : `已开始下载：${baseName(r.filename)}`);
    } else {
      setResult(resultEl, '下载失败：' + ((r && r.error) || '未知错误'), true);
    }
    return r || { ok: false };
  }

  function setResult(el, text, isError = false) {
    if (!el) return;
    el.textContent = text;
    el.classList.toggle('error', isError);
  }

  // ---------------------------------------------------------------- 本页已加载的作品

  function renderList(list, currentId) {
    $('view-list').hidden = !list.length;
    $('list-count').textContent = `（${list.length}）`;
    const ul = $('list');
    ul.textContent = '';
    for (const it of list) {
      const li = document.createElement('li');
      if (it.id === currentId) li.className = 'current';

      const img = document.createElement('img');
      img.className = 'mini';
      img.alt = '';
      img.referrerPolicy = 'no-referrer';
      img.loading = 'lazy';
      if (it.thumb) img.src = it.thumb;
      img.onerror = () => img.removeAttribute('src');

      const info = document.createElement('div');
      info.className = 'li-info';
      const desc = document.createElement('p');
      desc.className = 'li-desc';
      desc.textContent = it.desc || '（无标题）';
      desc.title = it.desc || '';
      const meta = document.createElement('p');
      meta.className = 'li-meta';
      const metaText = [
        it.author && '@' + it.author,
        it.type === 'images' ? `图集 ${it.imageCount} 张` : D.formatDuration(it.duration),
      ]
        .filter(Boolean)
        .join(' · ');
      meta.textContent = metaText;
      info.append(desc, meta);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'icon-btn';
      btn.title = '下载';
      btn.setAttribute('aria-label', '下载：' + (it.desc || it.id));
      btn.innerHTML = DL_ICON;
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        const r = await download([it.id], 'auto', undefined, null);
        meta.textContent = r.ok ? '已开始下载' : '下载失败：' + (r.error || '未知错误');
        meta.classList.toggle('li-done', !!r.ok);
        btn.disabled = false;
      });

      li.append(img, info, btn);
      ul.append(li);
    }
  }

  // 全部下载：点两次确认，防止误触一下子下几十个文件
  $('dl-all').addEventListener('click', async () => {
    const btn = $('dl-all');
    const ids = ((state && state.items) || []).map((x) => x.id);
    if (!ids.length) return;
    if (!btn.dataset.armed) {
      btn.dataset.armed = '1';
      btn.textContent = `确定下载 ${ids.length} 个？`;
      setTimeout(() => {
        if (btn.dataset.armed) {
          delete btn.dataset.armed;
          btn.textContent = '全部下载';
        }
      }, 4000);
      return;
    }
    delete btn.dataset.armed;
    btn.disabled = true;
    const r = await download(ids, 'auto', undefined, null);
    btn.textContent = r.ok ? `已加入 ${r.count} 个文件` : '下载失败';
    btn.title = r.ok ? '' : r.error || '';
  });

  // ---------------------------------------------------------------- 下载队列

  async function pollJobs() {
    let r = null;
    try {
      r = await chrome.runtime.sendMessage({ type: 'get-jobs' });
    } catch {}
    renderJobs(r && r.ok ? r : { active: [], queued: 0 });
    setTimeout(pollJobs, 700);
  }

  function renderJobs(r) {
    const n = r.active.length + r.queued;
    $('view-jobs').hidden = !n;
    if (!n) return;
    $('jobs-title').textContent = r.queued
      ? `正在下载 ${r.active.length} 个，排队 ${r.queued} 个`
      : `正在下载 ${r.active.length} 个`;
    const ul = $('jobs');
    ul.textContent = '';
    for (const j of r.active) {
      const li = document.createElement('li');
      const name = document.createElement('span');
      name.className = 'job-name';
      name.textContent = baseName(j.filename);
      name.title = j.filename;
      const pct = document.createElement('span');
      pct.className = 'job-pct';
      const ratio = j.total ? Math.min(1, j.received / j.total) : 0;
      if (j.stage === 'save') pct.textContent = '保存中';
      else if (j.stage === 'native') pct.textContent = '浏览器下载中';
      else if (j.total) pct.textContent = Math.floor(ratio * 100) + '%';
      else pct.textContent = j.received ? D.formatSize(j.received) : '连接中';
      const bar = document.createElement('div');
      bar.className = 'job-bar';
      const fill = document.createElement('i');
      fill.style.width = (j.stage === 'save' ? 100 : ratio * 100) + '%';
      bar.append(fill);
      li.append(name, pct, bar);
      ul.append(li);
    }
  }

  $('jobs-cancel').addEventListener('click', async () => {
    try {
      await chrome.runtime.sendMessage({ type: 'cancel-all' });
    } catch {}
  });

  // ---------------------------------------------------------------- 设置

  function fillSettings() {
    $('set-path').value = settings.pathTemplate;
    $('set-quality').value = settings.quality;
    $('set-button').checked = settings.showButton;
    updatePreview();
  }

  function updatePreview() {
    const cur = state && state.current && state.current.item;
    const item = cur && cur.type !== 'none' ? cur : SAMPLE;
    $('set-preview').textContent = D.renderPath(settings.pathTemplate, item) + '.mp4';
  }

  async function save(patch) {
    settings = { ...settings, ...patch };
    await chrome.storage.sync.set(patch);
    updatePreview();
    if ('quality' in patch && state) renderCurrent(state.current);
  }

  function toggleSettings(show) {
    const open = show === undefined ? $('view-settings').hidden : show;
    $('view-settings').hidden = !open;
    $('main').hidden = open;
    $('btn-settings').setAttribute('aria-expanded', String(open));
    if (open) updatePreview();
  }

  function bindSettings() {
    fillSettings();
    $('btn-settings').addEventListener('click', () => toggleSettings());
    $('set-done').addEventListener('click', () => toggleSettings(false));
    let timer = 0;
    $('set-path').addEventListener('input', () => {
      clearTimeout(timer);
      timer = setTimeout(() => save({ pathTemplate: $('set-path').value.trim() || D.DEFAULT_SETTINGS.pathTemplate }), 250);
    });
    $('set-quality').addEventListener('change', () => save({ quality: $('set-quality').value }));
    $('set-button').addEventListener('change', () => save({ showButton: $('set-button').checked }));
    $('set-reset').addEventListener('click', async () => {
      settings = { ...D.DEFAULT_SETTINGS };
      await chrome.storage.sync.set(settings);
      fillSettings();
      if (state) renderCurrent(state.current);
    });
  }

  function bindFooter() {
    chrome.commands
      .getAll()
      .then((cmds) => {
        const c = cmds.find((x) => x.name === 'download-current');
        $('shortcut').textContent = (c && c.shortcut) || '未设置';
      })
      .catch(() => {});
    $('link-shortcuts').addEventListener('click', (e) => {
      e.preventDefault();
      chrome.tabs.create({ url: 'chrome://extensions/shortcuts' });
    });
  }
})();
