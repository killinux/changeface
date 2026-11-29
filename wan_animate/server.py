"""Wan2.2-Animate 人物替换的网页服务。

在 GB10 上运行这个服务；在另一台电脑（比如 Mac）的浏览器里打开网页，用摄像头录一小段，
服务把画面里的人换成参考照片里的人（默认是 faces/刘德华.jpg），做完后在网页上播放。

    python wan_animate/server.py          # 局域网里的电脑直接用 https 访问（自签名证书）
    python wan_animate/server.py --mock   # 不加载模型，只测网页和任务流程
    python wan_animate/server.py --local  # 只让本机访问，配合 SSH 端口转发

默认用 https，是因为浏览器只允许 https 或 localhost 的网页打开摄像头。

这不是实时换脸：每段视频都要用一个 140 亿参数的扩散模型重新生成，几秒的视频要算好几分钟到几十分钟。
"""
from __future__ import annotations

import argparse
import json
import logging
import queue
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import media  # noqa: E402
from engine import CLIP_LEN, RESOLUTIONS, AnimateEngine, MockEngine, segment_count  # noqa: E402

log = logging.getLogger("wan_animate")

MAX_SECONDS = 15.0  # 一次最多处理多少秒视频
MAX_UPLOAD = 300 * 1024 * 1024
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
# 网页上能取到的文件：名字 → 任务目录里的路径
FILES = {
    "input": "input.mp4",
    "result": "result.mp4",
    "compare": "compare.mp4",
    "reference": "reference.png",
    "pose": "process/src_pose.mp4",
    "face": "process/src_face.mp4",
    "mask": "process/src_mask.mp4",
    "background": "process/src_bg.mp4",
}
ACTIVE = ("preprocessing", "generating", "encoding")


class JobCancelled(Exception):
    pass


@dataclass
class Job:
    id: str
    created: float
    resolution: str
    steps: int
    seed: int
    max_seconds: float
    upload: str  # 上传的原始视频在任务目录里的文件名
    reference_name: str
    mask_detail: int = 1  # 人物蒙版的精细程度，见 engine.AnimateEngine.preprocess
    status: str = "queued"  # queued / preprocessing / generating / encoding / done / failed / cancelled
    stage: str = "排队中"
    frames: int = 0
    segments: int = 0
    segment: int = 0  # 正在生成第几段
    step: int = 0  # 这一段算到第几步
    step_seconds: list[float] = field(default_factory=list)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    cancel: bool = False

    def progress(self) -> float:
        if self.status == "done":
            return 1.0
        if self.status == "preprocessing":
            return 0.05 if self.frames == 0 else 0.1
        if self.status == "generating" and self.segments:
            return 0.12 + 0.83 * self._steps_done() / (self.segments * self.steps)
        if self.status == "encoding":
            return 0.97
        return 0.0

    def eta(self) -> float | None:
        """还要多少秒。只在生成阶段、已经有了每步耗时之后才估得出来；不含每段结尾解码视频的时间。"""
        if self.status != "generating" or not self.step_seconds or not self.segments:
            return None
        recent = self.step_seconds[-5:]
        return sum(recent) / len(recent) * (self.segments * self.steps - self._steps_done())

    def _steps_done(self) -> int:
        """所有段加起来已经算完了多少步。第一段开始之前 segment 是 0。"""
        if self.segment == 0:
            return 0
        return (self.segment - 1) * self.steps + self.step

    def view(self, position: int | None) -> dict:
        data = {k: v for k, v in asdict(self).items() if k not in ("step_seconds", "cancel", "upload")}
        data["progress"] = round(self.progress(), 4)
        data["eta"] = self.eta()
        data["queue_position"] = position
        data["last_step_seconds"] = self.step_seconds[-1] if self.step_seconds else None
        data["mean_step_seconds"] = sum(self.step_seconds) / len(self.step_seconds) if self.step_seconds else None
        data["elapsed"] = (self.finished or time.time()) - self.started if self.started else None
        data["files"] = sorted(name for name, path in FILES.items() if (RUNS / self.id / path).exists())
        return data


class JobProgress:
    """交给引擎的进度回调：记下每一步的耗时；要取消时抛出 JobCancelled 中断生成。"""

    def __init__(self, manager: "Manager", job: Job):
        self.manager, self.job = manager, job
        self.last = time.perf_counter()

    def segment(self, steps: int) -> None:
        self.job.segment += 1
        self.job.step = 0
        self.job.stage = f"生成第 {self.job.segment} / {self.job.segments} 段"
        self.last = time.perf_counter()
        self.manager.save(self.job)
        if self.job.cancel:
            raise JobCancelled()

    def step(self, done: int, steps: int) -> None:
        now = time.perf_counter()
        self.job.step_seconds.append(now - self.last)
        self.last = now
        self.job.step = done
        self.manager.save(self.job)
        if self.job.cancel:
            raise JobCancelled()


class Manager:
    """任务队列。只有一个后台线程按顺序处理任务：显卡一次只够跑一个。"""

    def __init__(self, engine, default_reference: Path | None):
        self.engine = engine
        self.default_reference = default_reference
        self.jobs: dict[str, Job] = {}
        self.waiting: list[str] = []
        self.running: str | None = None
        self.lock = threading.Lock()
        self.wakeup = queue.Queue()
        self.engine_state = "loading"
        self.engine_message = "准备加载模型"
        self._restore()

    # ---- 持久化：每个任务目录里有一个 job.json，服务重启后还能看到以前的结果

    def save(self, job: Job) -> None:
        path = RUNS / job.id / "job.json"
        if path.parent.exists():
            path.write_text(json.dumps(asdict(job), ensure_ascii=False), encoding="utf-8")

    def _restore(self) -> None:
        for path in sorted(RUNS.glob("*/job.json")):
            try:
                job = Job(**json.loads(path.read_text(encoding="utf-8")))
            except Exception:  # noqa: BLE001
                continue
            if job.status in ("queued", *ACTIVE):
                job.status, job.error = "failed", "服务重启时这个任务还没做完"
                self.save(job)
            self.jobs[job.id] = job

    # ---- 队列

    def submit(self, job: Job) -> None:
        with self.lock:
            self.jobs[job.id] = job
            self.waiting.append(job.id)
        self.save(job)
        self.wakeup.put(None)

    def position(self, job_id: str) -> int | None:
        with self.lock:
            return self.waiting.index(job_id) + 1 if job_id in self.waiting else None

    def cancel(self, job: Job) -> None:
        with self.lock:
            if job.id in self.waiting:
                self.waiting.remove(job.id)
                job.status, job.stage, job.finished = "cancelled", "已取消", time.time()
            elif job.status in ACTIVE:
                job.cancel = True
                job.stage = "正在取消：等这一步算完"
        self.save(job)

    def delete(self, job: Job) -> None:
        with self.lock:
            if job.status in ACTIVE:
                raise ValueError("任务正在运行，先取消")
            if job.id in self.waiting:
                self.waiting.remove(job.id)
            self.jobs.pop(job.id, None)
        shutil.rmtree(RUNS / job.id, ignore_errors=True)

    def _next(self) -> Job:
        while True:
            with self.lock:
                if self.waiting:
                    job = self.jobs[self.waiting.pop(0)]
                    self.running = job.id
                    return job
            self.wakeup.get()

    # ---- 后台线程

    def run_forever(self) -> None:
        def say(message: str) -> None:
            self.engine_message = message
            log.info(message)

        try:
            self.engine.load(say)
            self.engine_state, self.engine_message = "ready", "模型已就绪"
            for note in self.engine.notes:
                log.info("兼容处理：%s", note)
        except Exception as e:  # noqa: BLE001
            self.engine_state, self.engine_message = "failed", f"{type(e).__name__}: {e}"
            log.error("模型加载失败：\n%s", traceback.format_exc())
        while True:
            job = self._next()
            try:
                self._run(job)
            finally:
                with self.lock:
                    self.running = None

    def _run(self, job: Job) -> None:
        folder = RUNS / job.id
        job.started = time.time()
        try:
            if self.engine_state != "ready":
                raise RuntimeError(f"模型没有加载成功：{self.engine_message}")
            job.status, job.stage = "preprocessing", "转换视频格式"
            self.save(job)
            media.normalize_video(folder / job.upload, folder / "input.mp4", job.max_seconds)
            job.frames = media.probe(folder / "input.mp4")[0]
            if job.frames < 16:
                raise ValueError("视频太短，至少要半秒")
            job.segments = segment_count(job.frames)
            self.save(job)

            def say(message: str) -> None:
                job.stage = message
                self.save(job)

            self.engine.preprocess(folder / "input.mp4", folder / "reference.png", folder / "process", job.resolution, job.mask_detail, say)
            if job.cancel:
                raise JobCancelled()

            job.status, job.stage = "generating", "开始生成"
            self.save(job)
            frames = self.engine.generate(folder / "process", folder / "input.mp4", job.steps, job.seed, JobProgress(self, job))

            job.status, job.stage = "encoding", "编码视频"
            self.save(job)
            media.write_video(frames, folder / "result.mp4")
            media.side_by_side(folder / "input.mp4", folder / "result.mp4", folder / "compare.mp4")
            job.status, job.stage = "done", "完成"
        except JobCancelled:
            job.status, job.stage = "cancelled", "已取消"
        except Exception as e:  # noqa: BLE001
            job.status, job.stage = "failed", "出错了"
            if type(e).__name__ == "OutOfMemoryError":
                job.error = "内存不够了。换低一档的分辨率，或者关掉 GB10 上其他占内存的程序再试"
            else:
                job.error = f"{type(e).__name__}: {e}"
            log.error("任务 %s 失败：\n%s", job.id, traceback.format_exc())
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            job.finished = time.time()
            self.save(job)
            spent = job.finished - job.started
            log.info("任务 %s：%s，用时 %.0f 秒，%d 帧，%d 段 x %d 步", job.id, job.status, spent, job.frames, job.segments, job.steps)


# ---------------------------------------------------------------- 网页接口


def create_app(manager: Manager) -> FastAPI:
    # 注意：FastAPI 要按名字解析参数的类型注解（这个文件开头有 from __future__ import annotations），
    # 所以 UploadFile 等类型必须在模块顶部导入，不能放在这个函数里
    app = FastAPI(title="Wan2.2-Animate 人物替换", docs_url=None, redoc_url=None)
    no_cache = {"Cache-Control": "no-store"}

    def get_job(job_id: str) -> Job:
        job = manager.jobs.get(job_id) if JOB_ID.match(job_id) else None
        if job is None:
            raise HTTPException(404, "没有这个任务")
        return job

    @app.get("/")
    def index():
        return FileResponse(HERE / "static" / "index.html", headers=no_cache)

    @app.get("/api/status")
    def status():
        engine = manager.engine
        memory = None
        if manager.engine_state == "ready" and not engine.mock:
            import torch

            free, total = torch.cuda.mem_get_info()
            memory = {"free_gb": round(free / 2**30, 1), "total_gb": round(total / 2**30, 1)}
        reference = manager.default_reference
        return JSONResponse(
            {
                "engine": {"state": manager.engine_state, "message": manager.engine_message, "mock": engine.mock,
                           "device": engine.device_name, "notes": engine.notes, "memory": memory},
                "reference": {"available": bool(reference and reference.exists()), "name": reference.name if reference else None},
                "queue": {"waiting": len(manager.waiting), "running": manager.running},
                "limits": {"max_seconds": MAX_SECONDS, "resolutions": list(RESOLUTIONS), "clip_frames": CLIP_LEN, "fps": media.FPS},
            },
            headers=no_cache,
        )

    @app.get("/api/reference")
    def reference():
        path = manager.default_reference
        if not path or not path.exists():
            raise HTTPException(404, "没有默认参考照片")
        return FileResponse(path, headers=no_cache)

    @app.post("/api/jobs")
    async def submit(
        video: UploadFile = File(...),
        reference: UploadFile | None = File(None),
        resolution: str = Form("480p"),
        steps: int = Form(20),
        seed: int = Form(-1),
        seconds: float = Form(MAX_SECONDS),
        mask_detail: int = Form(1),
    ):
        if resolution not in RESOLUTIONS:
            raise HTTPException(400, f"分辨率只能是 {', '.join(RESOLUTIONS)}")
        if not 4 <= steps <= 50:
            raise HTTPException(400, "采样步数要在 4 到 50 之间")
        if not 1 <= mask_detail <= 8:
            raise HTTPException(400, "蒙版精细程度要在 1 到 8 之间")
        data = await video.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "视频太大")
        if len(data) < 1000:
            raise HTTPException(400, "视频是空的")
        if reference is not None and reference.filename:
            image_bytes, reference_name = await reference.read(50 * 1024 * 1024), reference.filename
        elif manager.default_reference and manager.default_reference.exists():
            image_bytes, reference_name = manager.default_reference.read_bytes(), manager.default_reference.name
        else:
            raise HTTPException(400, "没有默认参考照片，请上传一张")
        try:
            image = media.load_image(image_bytes)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

        job_id = secrets.token_hex(6)
        folder = RUNS / job_id
        folder.mkdir(parents=True)
        suffix = Path(video.filename or "").suffix.lower() or (".mp4" if "mp4" in (video.content_type or "") else ".webm")
        upload = "upload" + (suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ".bin")
        (folder / upload).write_bytes(data)
        media.save_png(image, folder / "reference.png")
        job = Job(
            id=job_id, created=time.time(), resolution=resolution, steps=steps,
            seed=seed if seed >= 0 else secrets.randbelow(2**31), max_seconds=max(0.5, min(seconds, MAX_SECONDS)),
            upload=upload, reference_name=reference_name, mask_detail=mask_detail,
        )
        manager.submit(job)
        log.info("新任务 %s：%s，%d 步，蒙版精细度 %d，参考照片 %s", job.id, resolution, steps, mask_detail, reference_name)
        return {"id": job_id}

    @app.get("/api/jobs")
    def list_jobs():
        jobs = sorted(manager.jobs.values(), key=lambda j: j.created, reverse=True)[:30]
        return JSONResponse([j.view(manager.position(j.id)) for j in jobs], headers=no_cache)

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = get_job(job_id)
        return JSONResponse(job.view(manager.position(job_id)), headers=no_cache)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        manager.cancel(get_job(job_id))
        return {"ok": True}

    @app.delete("/api/jobs/{job_id}")
    def delete(job_id: str):
        try:
            manager.delete(get_job(job_id))
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/files/{name}")
    def job_file(job_id: str, name: str):
        job = get_job(job_id)
        if name not in FILES or not (RUNS / job.id / FILES[name]).exists():
            raise HTTPException(404, "没有这个文件")
        path = RUNS / job.id / FILES[name]
        return FileResponse(path, headers=no_cache, filename=f"{job.id}_{path.name}")

    return app


# ---------------------------------------------------------------- 启动


def lan_addresses() -> list[str]:
    addresses = set()
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout
        addresses.update(a for a in out.split() if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", a))
    except Exception:  # noqa: BLE001
        pass
    try:
        addresses.update(a for a in socket.gethostbyname_ex(socket.gethostname())[2] if not a.startswith("127."))
    except OSError:
        pass
    return sorted(addresses)


def self_signed_certificate(folder: Path) -> tuple[Path, Path]:
    """生成一张自签名证书，让服务能提供 https。

    浏览器只允许 https 或 localhost 的网页打开摄像头，所以 Mac 直接访问 GB10 时必须是 https。
    证书里写上本机的 IP 和主机名；IP 变了（比如路由器重新分配了地址）就重新生成。
    有效期 825 天、带 serverAuth 用途，是为了能在 Mac 的钥匙串里设成"始终信任"（苹果对证书的要求）。
    """
    hostname = socket.gethostname()
    names = list(dict.fromkeys(
        ["DNS:localhost", f"DNS:{hostname}", f"DNS:{hostname}.local", "IP:127.0.0.1", *(f"IP:{a}" for a in lan_addresses())]
    ))
    cert, key, record = folder / "cert.pem", folder / "key.pem", folder / "names.txt"
    if cert.exists() and key.exists() and record.exists() and set(record.read_text().split(",")) >= set(names):
        return cert, key
    if not shutil.which("openssl"):
        sys.exit("生成 https 证书需要 openssl：sudo apt install openssl")
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", "825", "-subj", f"/CN={hostname}",
         "-addext", f"subjectAltName={','.join(names)}",
         "-addext", "extendedKeyUsage=serverAuth",
         "-addext", "keyUsage=digitalSignature,keyEncipherment",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )
    record.write_text(",".join(names))
    log.info("生成了新的 https 证书：%s", cert)
    return cert, key


def main() -> None:
    global RUNS
    parser = argparse.ArgumentParser(description="Wan2.2-Animate 人物替换的网页服务")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--local", action="store_true", help="只让本机访问（监听 127.0.0.1），配合 SSH 端口转发使用。默认局域网里的电脑都能直接访问")
    parser.add_argument("--host", default=None, help="自己指定监听地址，一般不用设。默认 0.0.0.0（所有网卡）；加 --local 时是 127.0.0.1")
    parser.add_argument("--http", action="store_true",
                        help="用普通的 http，不用 https。浏览器只允许 https 或 localhost 的网页打开摄像头，所以 http 只适合配合 --local 和 SSH 端口转发")
    parser.add_argument("--https", action="store_true", help=argparse.SUPPRESS)  # 旧参数，现在默认就是 https
    parser.add_argument("--reference", type=Path, default=ROOT / "faces" / "刘德华.jpg", help="默认的参考照片：画面里的人会被换成照片里的人")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "models" / "Wan2.2-Animate-14B", help="模型目录")
    parser.add_argument("--wan-dir", type=Path, default=HERE / "Wan2.2", help="万相 Wan2.2 源码目录")
    parser.add_argument("--runs", type=Path, default=HERE / "runs", help="任务文件（上传的录像、结果）放在哪")
    parser.add_argument("--no-relighting", action="store_true", help="不加载重新打光的 LoRA。官方建议替换模式下加载，让换上的人和场景光照一致")
    parser.add_argument("--mock", action="store_true", help="不加载模型，只模拟生成，用来测网页和流程")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    RUNS = args.runs.resolve()
    RUNS.mkdir(parents=True, exist_ok=True)
    engine = MockEngine() if args.mock else AnimateEngine(args.wan_dir, args.ckpt_dir, relighting=not args.no_relighting)
    reference = args.reference if args.reference.exists() else None
    if reference is None:
        log.warning("找不到默认参考照片 %s：网页上提交时要自己上传一张", args.reference)
    manager = Manager(engine, reference)
    threading.Thread(target=manager.run_forever, daemon=True, name="worker").start()

    host = args.host or ("127.0.0.1" if args.local else "0.0.0.0")
    use_https = not args.http
    ssl, cert = {}, None
    if use_https:
        cert, key = self_signed_certificate(RUNS / "tls")
        ssl = {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
    scheme = "https" if use_https else "http"
    if host in ("127.0.0.1", "localhost"):
        log.info("服务地址：%s://127.0.0.1:%d（只有本机能访问）", scheme, args.port)
        log.info("在 Mac 上先运行：ssh -N -L %d:127.0.0.1:%d <用户名>@<GB10 的地址>", args.port, args.port)
        log.info("然后在 Mac 的浏览器里打开：%s://localhost:%d", scheme, args.port)
    else:
        for address in lan_addresses() or ["<GB10 的地址>"]:
            log.info("在 Mac 的浏览器里打开：%s://%s:%d", scheme, address, args.port)
        log.info("如果局域网支持 .local 名字，也可以用：%s://%s.local:%d", scheme, socket.gethostname(), args.port)
        if use_https:
            log.info("第一次打开时浏览器会提示证书不受信任（证书是这台机器自己签的），选继续访问即可："
                     "Chrome 点\"高级\"→\"继续前往\"；Safari 点\"显示详细信息\"→\"访问此网站\"")
            log.info("不想每次看到这个提示：把 %s 拷到 Mac 上，双击加进钥匙串，再把它设成\"始终信任\"", cert)
        else:
            log.warning("用的是 http：浏览器不允许这个页面打开摄像头，只能上传视频文件。去掉 --http 改用默认的 https")

    import uvicorn

    uvicorn.run(create_app(manager), host=host, port=args.port, log_level="warning", **ssl)


RUNS = HERE / "runs"

if __name__ == "__main__":
    main()
