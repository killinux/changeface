// 抖音视频下载 · 共用工具：后台、内容脚本、弹窗都会加载（页面主世界的 hook.js 不用它）
(() => {
  'use strict';

  const DEFAULT_SETTINGS = {
    // 相对于浏览器“下载内容”文件夹；用 / 分子文件夹
    pathTemplate: '抖音/{author}_{desc}_{id}',
    // best：最高清晰度里码率最高的；small：最高清晰度里体积最小的（一般是 H.265）
    quality: 'best',
    showButton: true,
  };

  // 下载时需要带 Referer: https://www.douyin.com/ 的 CDN 域名（不带会 403）
  const CDN_DOMAINS = [
    'douyinvod.com',
    'douyinpic.com',
    'douyinstatic.com',
    'douyincdn.com',
    'zjcdn.com',
    'bytecdn.cn',
    'byteimg.com',
    'ixigua.com',
    'snssdk.com',
    'amemv.com',
    'pstatp.com',
  ];

  const ID_RE = /^\d{8,25}$/;

  async function getSettings() {
    try {
      const s = await chrome.storage.sync.get(DEFAULT_SETTINGS);
      return { ...DEFAULT_SETTINGS, ...s };
    } catch {
      return { ...DEFAULT_SETTINGS };
    }
  }

  // ---------------------------------------------------------------- 校验页面传来的数据

  // 作品数据来自页面（不可信）：只留 https 地址，字符串截断，数字取正数
  function cleanUrls(list, max = 8) {
    return (Array.isArray(list) ? list : [])
      .filter((u) => typeof u === 'string' && u.length < 4096 && /^https:\/\/[^\s"'<>\\]+$/.test(u))
      .slice(0, max);
  }
  const s = (x, n = 2000) => (typeof x === 'string' ? x.slice(0, n) : '');
  const n = (x) => {
    const v = Number(x);
    return Number.isFinite(v) && v > 0 ? v : 0;
  };

  function cleanItem(it) {
    if (!it || typeof it !== 'object' || !ID_RE.test(String(it.id))) return null;
    const videos = (Array.isArray(it.videos) ? it.videos : [])
      .slice(0, 40)
      .map((v) =>
        v && typeof v === 'object'
          ? {
              key: s(v.key, 400),
              urls: cleanUrls(v.urls),
              width: n(v.width),
              height: n(v.height),
              size: n(v.size),
              bitrate: n(v.bitrate),
              fps: n(v.fps),
              gear: s(v.gear, 80),
              codec: v.codec === 'h264' || v.codec === 'h265' ? v.codec : '',
            }
          : null
      )
      .filter((v) => v && v.urls.length);
    const images = (Array.isArray(it.images) ? it.images : [])
      .slice(0, 100)
      .map((im) =>
        im && typeof im === 'object'
          ? { urls: cleanUrls(im.urls), width: n(im.width), height: n(im.height), live: cleanUrls(im.live) }
          : null
      )
      .filter((im) => im && (im.urls.length || im.live.length));
    const m = it.music && typeof it.music === 'object' ? it.music : null;
    const musicUrls = m ? cleanUrls(m.urls) : [];
    return {
      id: String(it.id),
      type: images.length ? 'images' : videos.length ? 'video' : 'none',
      desc: s(it.desc),
      author: s(it.author, 200),
      createTime: n(it.createTime),
      duration: n(it.duration),
      width: n(it.width),
      height: n(it.height),
      thumb: cleanUrls([it.thumb])[0] || '',
      covers: cleanUrls(it.covers),
      videos,
      images,
      music: musicUrls.length ? { urls: musicUrls, title: s(m.title, 200), author: s(m.author, 200) } : null,
      noDownload: it.noDownload === true,
      t: n(it.t) || Date.now(),
    };
  }

  // 同一作品可能先从列表拿到（没有播放地址），再从详情拿到：非空的新值覆盖旧值
  function mergeItem(old, nu) {
    if (!old) return nu;
    const out = { ...old };
    for (const [k, v] of Object.entries(nu)) {
      if (Array.isArray(v)) {
        if (v.length) out[k] = v;
      } else if (v !== '' && v !== 0 && v != null && v !== false) {
        out[k] = v;
      }
    }
    out.noDownload = !!(old.noDownload || nu.noDownload);
    out.type = out.images.length ? 'images' : out.videos.length ? 'video' : 'none';
    return out;
  }

  // ---------------------------------------------------------------- 选清晰度

  function resOf(v) {
    const short = Math.min(v.width || 0, v.height || 0);
    if (short) return short;
    const m = String(v.gear || '').match(/(?:^|_)(\d{3,4})(?:_|p|$)/);
    return m ? Number(m[1]) : 0;
  }

  const codecRank = (v) => (v.codec === 'h265' ? 0 : v.codec === 'h264' ? 1 : 2);

  // 先比清晰度；同清晰度下 best 取码率最高，small 取 H.265 / 体积最小
  function sortVariants(list, quality) {
    return [...(list || [])].sort((a, b) => {
      const r = resOf(b) - resOf(a);
      if (r) return r;
      if (quality === 'small') {
        return codecRank(a) - codecRank(b) || (a.size || a.bitrate) - (b.size || b.bitrate);
      }
      return (b.bitrate || 0) - (a.bitrate || 0) || (b.size || 0) - (a.size || 0);
    });
  }

  function pickVariant(item, quality, key) {
    if (!item || !item.videos || !item.videos.length) return null;
    return (key && item.videos.find((v) => v.key === key)) || sortVariants(item.videos, quality)[0];
  }

  function variantLabel(v) {
    const parts = [];
    const r = resOf(v);
    if (r) parts.push(r + 'p');
    if (v.codec) parts.push(v.codec === 'h265' ? 'H.265' : 'H.264');
    if (v.size) parts.push(formatSize(v.size));
    else if (v.bitrate) parts.push(Math.round(v.bitrate / 1000) + ' kbps');
    return parts.join(' · ') || '默认';
  }

  // ---------------------------------------------------------------- 文件名

  // Chrome 下载接口不接受这些字符（还有 ~、控制字符、零宽字符），换成全角或删掉
  const FULLWIDTH = { '"': '＂', '*': '＊', '/': '／', ':': '：', '<': '＜', '>': '＞', '?': '？', '\\': '＼', '|': '｜', '~': '～' };

  function truncate(t, max) {
    const cps = Array.from(t);
    return cps.length > max ? cps.slice(0, max).join('') : t;
  }

  function sanitizeComponent(text, max = 120) {
    let t = String(text || '')
      .replace(/[\p{Cc}\p{Cf}\p{Co}\p{Cn}]/gu, '')
      .replace(/["*/:<>?\\|~]/g, (c) => FULLWIDTH[c])
      .replace(/\s+/gu, ' ')
      .trim();
    t = truncate(t, max).replace(/^[\s.]+|[\s.]+$/gu, '');
    if (/^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i.test(t)) t = '_' + t;
    return t;
  }

  // 标题去掉 #话题，太长就截断；只有话题的就保留话题文字
  function cleanDesc(desc) {
    const raw = String(desc || '').replace(/\s+/gu, ' ').trim();
    const noTags = raw.replace(/#[^\s#]+/gu, ' ').replace(/\s+/gu, ' ').trim();
    return truncate(noTags || raw.replace(/#/g, ' ').replace(/\s+/gu, ' ').trim(), 60);
  }

  function pad2(x) {
    return String(x).padStart(2, '0');
  }

  function formatDate(sec) {
    if (!sec) return '';
    const d = new Date(sec * 1000);
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
  }

  function renderPath(template, item) {
    const tokens = {
      id: item.id,
      author: truncate(item.author || '未知作者', 30),
      desc: cleanDesc(item.desc) || '无标题',
      date: formatDate(item.createTime) || '未知日期',
    };
    const parts = String(template || DEFAULT_SETTINGS.pathTemplate)
      .split(/[\\/]+/)
      .map((seg) => seg.replace(/\{(\w+)\}/g, (m, k) => (k in tokens ? tokens[k] : m)))
      .map((seg) => sanitizeComponent(seg))
      .filter(Boolean);
    if (!parts.length) parts.push(item.id);
    return parts.join('/');
  }

  function extOf(url, fallback, allowed) {
    try {
      const m = new URL(url).pathname.toLowerCase().match(/\.([a-z0-9]{2,5})$/);
      if (m && allowed.includes(m[1])) return m[1] === 'jpg' ? 'jpeg' : m[1];
    } catch {}
    return fallback;
  }
  const IMAGE_EXTS = ['jpeg', 'jpg', 'png', 'webp', 'heic', 'gif'];
  const AUDIO_EXTS = ['mp3', 'm4a', 'aac', 'wav', 'ogg'];

  // 扩展名 <-> MIME。下载 blob 时要带对 MIME，否则 Chrome 会把 .mp4 改成 .txt
  const MIME = {
    mp4: 'video/mp4',
    jpeg: 'image/jpeg',
    png: 'image/png',
    webp: 'image/webp',
    heic: 'image/heic',
    gif: 'image/gif',
    mp3: 'audio/mpeg',
    m4a: 'audio/mp4',
    aac: 'audio/aac',
    wav: 'audio/wav',
    ogg: 'audio/ogg',
  };
  const EXT_BY_MIME = {
    'image/jpeg': 'jpeg',
    'image/jpg': 'jpeg',
    'image/png': 'png',
    'image/webp': 'webp',
    'image/heic': 'heic',
    'image/gif': 'gif',
    'audio/mpeg': 'mp3',
    'audio/mp3': 'mp3',
    'audio/mp4': 'm4a',
    'audio/x-m4a': 'm4a',
    'audio/aac': 'aac',
  };

  // 服务器实际返回的格式和地址后缀不一样时（比如 webp），改成实际的扩展名；视频一律 .mp4
  function fixExtension(filename, contentType, kind) {
    if (kind === 'video' || kind === 'live') return filename;
    const ext = EXT_BY_MIME[String(contentType || '').split(';')[0].trim().toLowerCase()];
    return ext ? filename.replace(/\.[a-z0-9]+$/i, '.' + ext) : filename;
  }

  // kind: auto / video / images / music / cover
  // 返回 [{ urls: [主地址, 备用地址...], filename, fallback, kind, mime, itemId }]
  function buildJobs(item, opts, settings) {
    const kind = !opts.kind || opts.kind === 'auto' ? (item.type === 'images' ? 'images' : 'video') : opts.kind;
    const base = renderPath(settings.pathTemplate, item);
    const plain = '抖音/' + item.id; // 文件名被 Chrome 拒绝时退回到这个
    const jobs = [];
    const add = (urls, name, fallbackName, ext, jobKind) =>
      jobs.push({
        urls,
        filename: `${name}.${ext}`,
        fallback: `${fallbackName}.${ext}`,
        kind: jobKind,
        mime: MIME[ext] || 'application/octet-stream',
        itemId: item.id,
      });
    if (kind === 'video') {
      const v = pickVariant(item, settings.quality, opts.variantKey);
      if (v) add(v.urls, base, plain, 'mp4', 'video');
    } else if (kind === 'images') {
      const width = Math.max(2, String(item.images.length).length);
      item.images.forEach((im, i) => {
        const idx = String(i + 1).padStart(width, '0');
        if (im.urls.length) add(im.urls, `${base}_${idx}`, `${plain}_${idx}`, extOf(im.urls[0], 'jpeg', IMAGE_EXTS), 'image');
        if (im.live.length) add(im.live, `${base}_${idx}`, `${plain}_${idx}`, 'mp4', 'live');
      });
    } else if (kind === 'music') {
      if (item.music) add(item.music.urls, base, plain, extOf(item.music.urls[0], 'mp3', AUDIO_EXTS), 'music');
    } else if (kind === 'cover') {
      const urls = item.covers.length ? item.covers : item.thumb ? [item.thumb] : [];
      if (urls.length) add(urls, `${base}_封面`, `${plain}_cover`, extOf(urls[0], 'jpeg', IMAGE_EXTS), 'cover');
    }
    return jobs;
  }

  // ---------------------------------------------------------------- 显示用

  function formatSize(bytes) {
    if (!bytes) return '';
    if (bytes >= 1024 * 1024 * 1024) return (bytes / 1024 / 1024 / 1024).toFixed(2) + ' GB';
    if (bytes >= 1024 * 1024) return (bytes / 1024 / 1024).toFixed(1) + ' MB';
    return Math.max(1, Math.round(bytes / 1024)) + ' KB';
  }

  function formatDuration(ms) {
    if (!ms) return '';
    const total = Math.round(ms / 1000);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const sec = total % 60;
    return h ? `${h}:${pad2(m)}:${pad2(sec)}` : `${pad2(m)}:${pad2(sec)}`;
  }

  self.DYDL = {
    DEFAULT_SETTINGS,
    CDN_DOMAINS,
    getSettings,
    cleanItem,
    mergeItem,
    sortVariants,
    pickVariant,
    variantLabel,
    resOf,
    renderPath,
    cleanDesc,
    sanitizeComponent,
    buildJobs,
    fixExtension,
    formatSize,
    formatDuration,
    formatDate,
  };
})();
