// 抖音视频下载 · 页面主世界脚本（manifest 里 world: "MAIN"，document_start 注入）
//
// 1. 旁听页面自己发出的 XHR / fetch：读取抖音接口返回的 JSON，找出其中的作品（aweme），
//    整理成精简格式交给内容脚本缓存。只读页面本来就会收到的数据，不额外发任何请求。
// 2. 内容脚本问“当前在看哪个作品”时，从屏幕上正在播放的 <video> 往上找：
//    播放器容器的 class 里有 video_<作品id>，React 组件 props 里有完整的 awemeInfo（驼峰格式）。
//
// 和内容脚本之间用 document 上的自定义事件通信，detail 用 JSON 字符串（跨 world 只有字符串可靠）。
(() => {
  'use strict';

  const TO_ISOLATED = '__dydl_from_main';
  const FROM_ISOLATED = '__dydl_from_isolated';

  const ID_RE = /^\d{8,25}$/;
  const DASH_RE = /\/media-(?:video|audio)-|\/play\/dash\//;
  const isObj = (x) => x !== null && typeof x === 'object';
  const arr = (x) => (Array.isArray(x) ? x : []);
  const str = (x) => (typeof x === 'string' ? x : typeof x === 'number' ? String(x) : '');
  const num = (x) => {
    const n = Number(x);
    return Number.isFinite(n) && n > 0 ? n : 0;
  };

  // ---------------------------------------------------------------- 地址整理

  function fixUrl(u) {
    if (typeof u !== 'string') return null;
    u = u.trim();
    if (u.startsWith('//')) u = 'https:' + u;
    else if (u.startsWith('http://')) u = 'https://' + u.slice(7);
    return /^https:\/\/\S+$/.test(u) ? u : null;
  }

  function uniq(list) {
    const out = [];
    for (const u of list) if (u && !out.includes(u)) out.push(u);
    return out;
  }

  // 抖音的地址字段有好几种写法：{url_list} / {urlList} / [{src}] / [string] / string
  function urlsOf(x) {
    let list = [];
    if (typeof x === 'string') list = [x];
    else if (Array.isArray(x)) list = x.map((e) => (typeof e === 'string' ? e : isObj(e) ? e.src || e.url : null));
    else if (isObj(x)) {
      if (arr(x.url_list).length) list = x.url_list;
      else if (arr(x.urlList).length) list = x.urlList;
      else if (x.src) list = [x.src];
      else if (x.url) list = [x.url];
    }
    return uniq(list.map(fixUrl));
  }

  // 同一个视频文件在不同 CDN 节点上的地址不同，用文件名部分判断是不是同一份
  function fileKey(u) {
    try {
      const x = new URL(u);
      const fid = x.searchParams.get('file_id');
      if (fid) return 'f:' + fid;
      const segs = x.pathname.split('/').filter(Boolean);
      let last = segs.pop() || '';
      if (/^media-/.test(last)) last = segs.pop() || last;
      if (last === 'play' || last === 'playwm') return 'u:' + u;
      return 'p:' + last;
    } catch {
      return 'u:' + u;
    }
  }

  function codecOf(flag, hint) {
    if (flag === 1 || flag === true || flag === '1') return 'h265';
    const h = str(hint);
    if (/bytevc1|h265|hevc/i.test(h)) return 'h265';
    if (/h264|avc/i.test(h)) return 'h264';
    return flag === 0 || flag === false ? 'h264' : '';
  }

  // 只收“音视频合在一起”的 mp4；format=dash 的是分离的纯视频流，单独下载没有声音
  function addVariant(list, v) {
    v.urls = uniq(v.urls);
    if (!v.urls.length || v.urls.some((u) => DASH_RE.test(u))) return;
    const key = fileKey(v.urls[0]);
    const old = list.find((x) => x.key === key);
    if (!old) {
      list.push({ key, ...v });
      return;
    }
    for (const u of v.urls) if (!old.urls.includes(u)) old.urls.push(u);
    for (const k of ['width', 'height', 'size', 'bitrate', 'fps']) if (!old[k] && v[k]) old[k] = v[k];
    if (!old.codec && v.codec) old.codec = v.codec;
  }

  // 接口返回的下划线格式
  function snakeVideos(v) {
    const list = [];
    for (const b of arr(v.bit_rate)) {
      if (!isObj(b) || str(b.format) === 'dash') continue;
      const pa = isObj(b.play_addr) ? b.play_addr : {};
      addVariant(list, {
        urls: urlsOf(pa),
        width: num(pa.width),
        height: num(pa.height),
        size: num(pa.data_size),
        bitrate: num(b.bit_rate),
        fps: num(b.FPS),
        gear: str(b.gear_name),
        codec: codecOf(b.is_bytevc1 || b.is_h265, str(b.gear_name) + ' ' + str(pa.url_key)),
      });
    }
    for (const [k, codec] of [['play_addr', ''], ['play_addr_h264', 'h264'], ['play_addr_265', 'h265']]) {
      const pa = v[k];
      if (!isObj(pa)) continue;
      addVariant(list, {
        urls: urlsOf(pa),
        width: num(pa.width),
        height: num(pa.height),
        size: num(pa.data_size),
        bitrate: 0,
        fps: 0,
        gear: '',
        codec: codec || codecOf(null, pa.url_key),
      });
    }
    return list;
  }

  // React props / 服务端渲染数据里的驼峰格式
  function camelVideos(v) {
    const list = [];
    for (const b of arr(v.bitRateList)) {
      if (!isObj(b) || str(b.format) === 'dash') continue;
      addVariant(list, {
        urls: urlsOf(b.playAddr),
        width: num(b.width),
        height: num(b.height),
        size: num(b.dataSize),
        bitrate: num(b.bitRate),
        fps: num(b.fps || b.FPS),
        gear: str(b.gearName),
        codec: codecOf(b.isBytevc1 || b.isH265, b.gearName),
      });
    }
    addVariant(list, {
      urls: [...urlsOf(v.playAddr), ...urlsOf(v.playApi)],
      width: num(v.width),
      height: num(v.height),
      size: num(v.playAddrSize || v.dataSize),
      bitrate: 0,
      fps: 0,
      gear: '',
      codec: v.playAddrH265 ? 'h264' : '',
    });
    addVariant(list, {
      urls: [...urlsOf(v.playAddrH265), ...urlsOf(v.playApiH265)],
      width: 0,
      height: 0,
      size: num(v.playAddrH265Size),
      bitrate: 0,
      fps: 0,
      gear: '',
      codec: 'h265',
    });
    return list;
  }

  function bestVariant(list) {
    const res = (v) => Math.min(v.width || 0, v.height || 0);
    return [...list].sort((a, b) => res(b) - res(a) || b.bitrate - a.bitrate || b.size - a.size)[0] || null;
  }

  function imageRank(u) {
    try {
      const p = new URL(u).pathname.toLowerCase();
      if (/\.(jpe?g|png)$/.test(p)) return 0;
      if (/\.webp$/.test(p)) return 1;
    } catch {}
    return 2;
  }

  // 图文作品：每张图的无水印地址（jpeg 优先），实况照片还带一段视频
  function imagesOf(list) {
    const out = [];
    for (const im of arr(list)) {
      if (!isObj(im)) continue;
      const urls = urlsOf(im.url_list || im.urlList).sort((a, b) => imageRank(a) - imageRank(b));
      let live = [];
      if (isObj(im.video)) {
        const vs = im.video.bit_rate || im.video.play_addr ? snakeVideos(im.video) : camelVideos(im.video);
        const best = bestVariant(vs);
        if (best) live = best.urls;
      }
      if (urls.length || live.length) out.push({ urls, width: num(im.width), height: num(im.height), live });
    }
    return out;
  }

  function musicOf(m) {
    if (!isObj(m)) return null;
    const urls = urlsOf(m.play_url || m.playUrl);
    return urls.length ? { urls, title: str(m.title), author: str(m.author) } : null;
  }

  // 把一条作品数据（下划线或驼峰格式）整理成内容脚本用的精简格式
  function normalize(a) {
    if (!isObj(a)) return null;
    const camel = a.aweme_id == null && a.awemeId != null;
    const id = str(camel ? a.awemeId : a.aweme_id);
    if (!ID_RE.test(id)) return null;
    const v = isObj(a.video) ? a.video : {};
    const au = isObj(camel ? a.authorInfo : a.author) ? (camel ? a.authorInfo : a.author) : {};
    const videos = camel ? camelVideos(v) : snakeVideos(v);
    const images = imagesOf(a.images);
    const ctrl = isObj(a.video_control) ? a.video_control : null;
    const covers = uniq(
      camel
        ? [...urlsOf(v.originCoverUrlList), ...urlsOf(v.originCover), ...urlsOf(v.coverUrlList), ...urlsOf(v.cover)]
        : [...urlsOf(v.origin_cover), ...urlsOf(v.cover)]
    );
    return {
      id,
      type: images.length ? 'images' : videos.length ? 'video' : 'none',
      desc: str(a.desc) || str(camel ? a.itemTitle : a.item_title) || str(a.caption),
      author: str(au.nickname),
      createTime: num(camel ? a.createTime : a.create_time),
      duration: num(v.duration) || num(a.duration),
      width: num(v.width),
      height: num(v.height),
      thumb: urlsOf(v.cover)[0] || covers[0] || (images[0] && images[0].urls[0]) || '',
      covers,
      videos,
      images,
      music: musicOf(a.music),
      noDownload: a.prevent_download === true || (ctrl !== null && ctrl.allow_download === false),
      t: Date.now(),
    };
  }

  // 在任意接口 JSON 里找作品对象（有 aweme_id 且带 video 或 images）
  function collect(node, out, depth) {
    if (depth > 12 || out.length > 500) return;
    if (typeof node === 'string') {
      // 有的接口把作品对象再序列化一次塞在字符串里（例如精选页的 cards[].aweme）
      if (node.charCodeAt(0) === 123 && node.includes('"aweme_id"')) {
        try {
          collect(JSON.parse(node), out, depth + 1);
        } catch {}
      }
      return;
    }
    if (Array.isArray(node)) {
      for (const x of node) collect(x, out, depth + 1);
      return;
    }
    if (!isObj(node)) return;
    if (node.aweme_id != null && (isObj(node.video) || Array.isArray(node.images))) {
      out.push(node);
      return;
    }
    for (const k in node) {
      const val = node[k];
      if (isObj(val) || (typeof val === 'string' && val.length > 200)) collect(val, out, depth + 1);
    }
  }

  // ---------------------------------------------------------------- 发给内容脚本

  const cache = new Map(); // 内容脚本比我们晚启动时用来补发

  function emit(msg) {
    try {
      document.dispatchEvent(new CustomEvent(TO_ISOLATED, { detail: JSON.stringify(msg) }));
    } catch {}
  }

  function handleJson(data) {
    const raws = [];
    collect(data, raws, 0);
    const items = [];
    for (const a of raws) {
      const it = normalize(a);
      if (!it) continue;
      items.push(it);
      // 精选页的列表数据没有播放地址，别让它覆盖掉之前拿到的完整数据
      if (it.type !== 'none' || !cache.has(it.id)) {
        cache.delete(it.id);
        cache.set(it.id, it);
      }
    }
    while (cache.size > 200) cache.delete(cache.keys().next().value);
    if (items.length) emit({ type: 'items', items });
  }

  // ---------------------------------------------------------------- 旁听 XHR / fetch

  function isApi(url) {
    try {
      const u = new URL(url, location.href);
      return (
        /(^|\.)douyin\.com$/.test(u.hostname) &&
        /\/aweme\/|\/web\/api\//.test(u.pathname) &&
        !/\/aweme\/v1\/play/.test(u.pathname)
      );
    } catch {
      return false;
    }
  }

  // 用 Proxy 包装原生函数，并让 toString() 仍然返回原生函数的 "[native code]"
  const originals = new WeakMap();
  function wrap(obj, name, handler) {
    const orig = obj[name];
    if (typeof orig !== 'function') return;
    const proxy = new Proxy(orig, handler);
    originals.set(proxy, orig);
    try {
      obj[name] = proxy;
    } catch {}
  }

  wrap(Function.prototype, 'toString', {
    apply(target, self, args) {
      return Reflect.apply(target, originals.get(self) || self, args);
    },
  });

  const xhrUrl = new WeakMap();

  function onXhrLoad() {
    try {
      if (this.status < 200 || this.status >= 300) return;
      const rt = this.responseType;
      let data = null;
      if (rt === '' || rt === 'text') {
        const t = this.responseText;
        if (t && (t[0] === '{' || t[0] === '[')) data = JSON.parse(t);
      } else if (rt === 'json') {
        data = this.response;
      }
      if (data) handleJson(data);
    } catch {}
  }

  wrap(XMLHttpRequest.prototype, 'open', {
    apply(target, self, args) {
      try {
        xhrUrl.set(self, String(args[1]));
      } catch {}
      return Reflect.apply(target, self, args);
    },
  });

  wrap(XMLHttpRequest.prototype, 'send', {
    apply(target, self, args) {
      try {
        const url = xhrUrl.get(self);
        if (url && isApi(url)) self.addEventListener('load', onXhrLoad);
      } catch {}
      return Reflect.apply(target, self, args);
    },
  });

  wrap(window, 'fetch', {
    apply(target, self, args) {
      const p = Reflect.apply(target, self, args);
      try {
        const input = args[0];
        const url = typeof input === 'string' ? input : input && typeof input.url === 'string' ? input.url : String(input);
        if (isApi(url)) {
          p.then(
            (res) => {
              try {
                if (!res || !res.ok) return;
                const ct = (res.headers.get('content-type') || '').toLowerCase();
                if (ct && !ct.includes('json') && !ct.includes('text')) return;
                res
                  .clone()
                  .text()
                  .then((t) => {
                    if (t && (t[0] === '{' || t[0] === '[')) handleJson(JSON.parse(t));
                  })
                  .catch(() => {});
              } catch {}
            },
            () => {}
          );
        }
      } catch {}
      return p;
    },
  });

  // ---------------------------------------------------------------- 找“当前在看的作品”

  function visibleArea(el) {
    const r = el.getBoundingClientRect();
    const w = Math.min(r.right, innerWidth) - Math.max(r.left, 0);
    const h = Math.min(r.bottom, innerHeight) - Math.max(r.top, 0);
    return w > 0 && h > 0 ? w * h : 0;
  }

  function attrId(el) {
    if (!el.getAttribute) return '';
    for (const name of ['data-e2e-vid', 'data-e2e-aweme-id', 'data-aweme-id']) {
      const v = el.getAttribute(name);
      if (v && ID_RE.test(v)) return v;
    }
    const m = (el.getAttribute('class') || '').match(/(?:^|\s)video_(\d{8,25})(?:\s|$)/);
    return m ? m[1] : '';
  }

  function fiberOf(el) {
    for (let i = 0; el && i < 12; i++, el = el.parentElement) {
      const k = Object.keys(el).find((x) => x.startsWith('__reactFiber$'));
      if (k) return el[k];
    }
    return null;
  }

  function infoFromFiber(el) {
    let f = fiberOf(el);
    let idOnly = '';
    for (let d = 0; f && d < 60; d++, f = f.return) {
      const p = f.memoizedProps;
      if (!isObj(p)) continue;
      for (const key of ['awemeInfo', 'aweme', 'awemeDetail', 'itemInfo']) {
        const c = p[key];
        if (isObj(c) && (c.awemeId != null || c.aweme_id != null) && (isObj(c.video) || Array.isArray(c.images))) {
          return { info: c };
        }
      }
      if (!idOnly && ID_RE.test(str(p.awemeId))) idOnly = str(p.awemeId);
    }
    return idOnly ? { id: idOnly } : null;
  }

  function idAt(el) {
    let id = '';
    for (let e = el, i = 0; e && i < 30 && !id; i++, e = e.parentElement) id = attrId(e);
    const fb = infoFromFiber(el);
    const fid = fb ? str(fb.info ? fb.info.awemeId || fb.info.aweme_id : fb.id) : '';
    if (id && fid && id !== fid) return { id }; // DOM 和 React 对不上时以 DOM 为准
    if (fb && fb.info) return { id: fid, item: normalize(fb.info) };
    return id || fid ? { id: id || fid } : null;
  }

  function locate() {
    const cands = [];
    for (const v of document.querySelectorAll('video')) {
      const area = visibleArea(v);
      if (area < 4000) continue;
      const playing = !v.paused && !v.ended;
      cands.push({ el: v, score: area * (playing ? 3 : 1), how: playing ? 'playing' : 'visible' });
    }
    cands.sort((a, b) => b.score - a.score);
    for (const c of cands) {
      const r = idAt(c.el);
      if (r) return { ...r, how: c.how };
    }
    // 图文作品没有 <video>：看屏幕正中间是哪个作品
    const mid = document.elementFromPoint(innerWidth / 2, innerHeight / 2);
    const r = mid ? idAt(mid) : null;
    return r ? { ...r, how: 'center' } : null;
  }

  document.addEventListener(FROM_ISOLATED, (e) => {
    let msg;
    try {
      msg = JSON.parse(e.detail);
    } catch {
      return;
    }
    if (!isObj(msg)) return;
    if (msg.type === 'sync') {
      emit({ type: 'items', items: [...cache.values()] });
    } else if (msg.type === 'locate') {
      let result = null;
      try {
        result = locate();
      } catch {}
      emit({ type: 'located', reqId: msg.reqId, result });
    }
  });
})();
