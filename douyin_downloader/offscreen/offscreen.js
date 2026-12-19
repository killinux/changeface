// 抖音视频下载 · 离屏文档
// chrome.downloads 发出的请求改不了 Referer，而抖音一部分 CDN 节点不带 douyin 的 Referer 就返回 403。
// 所以先在这里用 fetch 取文件（后台的 declarativeNetRequest 规则会给扩展自己的请求补上 Referer），
// 做成 blob: 地址交给后台，后台再用 chrome.downloads 存到下载文件夹。
(() => {
  'use strict';

  const jobs = new Map(); // jobId -> { ctrl: AbortController | null, blobUrl: string }

  const toBackground = (msg) => chrome.runtime.sendMessage({ target: 'background', ...msg }).catch(() => {});

  chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
    if (!msg || msg.target !== 'offscreen' || sender.id !== chrome.runtime.id) return;
    if (msg.type === 'fetch') {
      run(msg.job);
      sendResponse({ ok: true });
    } else if (msg.type === 'abort') {
      const rec = jobs.get(msg.jobId);
      if (rec && rec.ctrl) rec.ctrl.abort();
      sendResponse({ ok: true });
    } else if (msg.type === 'revoke') {
      const rec = jobs.get(msg.jobId);
      if (rec && rec.blobUrl) URL.revokeObjectURL(rec.blobUrl);
      jobs.delete(msg.jobId);
      sendResponse({ ok: true });
    }
  });

  async function run(job) {
    if (!job || jobs.has(job.id)) return;
    const ctrl = new AbortController();
    const rec = { ctrl, blobUrl: '' };
    jobs.set(job.id, rec);
    let lastError = '';
    for (let i = 0; i < job.urls.length; i++) {
      try {
        const res = await fetch(job.urls[i], { signal: ctrl.signal, credentials: 'omit', cache: 'no-store' });
        if (!res.ok || !res.body) {
          lastError = res.status === 403 ? '服务器拒绝（403），链接可能过期了' : `服务器返回 ${res.status}`;
          continue;
        }
        const total = Number(res.headers.get('content-length')) || 0;
        const encoded = !!res.headers.get('content-encoding');
        const type = (res.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
        let received = 0;
        let last = 0;
        const counter = new TransformStream({
          transform(chunk, ctl) {
            received += chunk.byteLength;
            const now = Date.now();
            if (now - last > 400) {
              last = now;
              toBackground({ type: 'fetch-progress', jobId: job.id, received, total });
            }
            ctl.enqueue(chunk);
          },
        });
        // 交给 Response 拼成 Blob：数据进浏览器的 blob 存储（大文件会落盘），不全压在这个页面的内存里
        const blobType = /^(video|audio|image)\//.test(type) ? type : job.mime || 'application/octet-stream';
        const blob = await new Response(res.body.pipeThrough(counter), { headers: { 'content-type': blobType } }).blob();
        if (!blob.size || (total && !encoded && blob.size !== total)) {
          lastError = `文件不完整（${blob.size}/${total}）`;
          continue;
        }
        rec.ctrl = null;
        rec.blobUrl = URL.createObjectURL(blob);
        toBackground({ type: 'fetch-done', jobId: job.id, blobUrl: rec.blobUrl, size: blob.size, contentType: type });
        return;
      } catch (e) {
        if (ctrl.signal.aborted) {
          jobs.delete(job.id);
          toBackground({ type: 'fetch-failed', jobId: job.id, error: '已取消', aborted: true });
          return;
        }
        lastError = String((e && e.message) || e);
      }
    }
    jobs.delete(job.id);
    toBackground({ type: 'fetch-failed', jobId: job.id, error: lastError || '没有可用的地址' });
  }
})();
