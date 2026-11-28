"""示例二：实时换脸（摄像头）

把摄像头画面里的人脸实时换成 --source 照片里的人，并显示在窗口里。

    python realtime_swap/swap_live.py --source 照片.jpg

按键：q / ESC 退出    s 开关换脸（对比原画面）    e 开关 GFPGAN 增强    m 切换换脸模型
      c 开关并排对比（三个模型同时显示）    空格 截图

不带参数运行时使用 samples/source.jpg 作为源脸。
没有摄像头时可以用视频文件模拟：--camera samples/target.mp4
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 让 Python 能找到上一级目录里的 faceswap_core.py

from faceswap_core import SWAPPERS, FaceSwapPipeline, read_image, write_image  # noqa: E402

WINDOW = "Realtime Face Swap"
COMPARE_MODELS = ["hyperswap", "inswapper", "alphaface"]  # 并排对比时显示的模型，从左到右

UI_SCALE = 1.0  # 界面文字的放大倍数
SCREEN_WIDTH = 1920
if sys.platform == "win32":
    try:
        # 声明自己能适配高分屏。否则在开了 150% 缩放的屏幕上，Windows 会把整个窗口拉伸放大，画面发虚。
        # 适配之后窗口按真实像素显示，文字要自己跟着放大
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        UI_SCALE = ctypes.windll.user32.GetDpiForSystem() / 96
    except (AttributeError, OSError):
        pass
    SCREEN_WIDTH = ctypes.windll.user32.GetSystemMetrics(0)


class Camera:
    """后台线程不停读画面，只保留最新的一帧。

    摄像头驱动内部有缓冲队列：如果主线程直接 cap.read()，处理稍慢一点，拿到的就是排队等了
    几百毫秒的旧画面，延迟会越积越多。用独立线程读、主线程只取最新帧，延迟才能压到最低。
    """

    def __init__(self, source: str, width: int, height: int):
        self.is_file = not source.isdigit()
        if self.is_file:  # 用视频文件模拟摄像头：按视频本身的帧率播放，播完循环
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                raise RuntimeError(f"无法打开视频文件：{source}")
            self.interval = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        else:
            self.cap = self._open_camera(int(source), width, height)
            self.interval = 0.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._frame: np.ndarray | None = None
        self._seq = 0  # 已读到第几帧
        self._taken = 0  # 主线程取走了第几帧
        self._alive = True
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
        # Windows 下 DirectShow 打开摄像头比默认后端快得多；打不开再退回默认后端
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            # 要求 MJPG 压缩格式：多数摄像头的无压缩格式在 720p 只有 10 帧/秒，MJPG 才有 30 帧/秒。
            # 这一句必须放在设置宽高之后——DirectShow 后端改宽高时会把格式重置回默认值。
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
        raise RuntimeError(f"无法打开摄像头 {index}。可以用 --camera 1 换一个摄像头，或确认它没有被其他程序占用。")

    def _loop(self) -> None:
        next_time = time.perf_counter()
        while self._alive:
            ok, frame = self.cap.read()
            if not ok:
                if self.is_file:  # 视频播完，回到开头
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify()
            if self.is_file:
                next_time = max(next_time + self.interval, time.perf_counter() - self.interval)
                time.sleep(max(next_time - time.perf_counter(), 0.0))
        with self._cond:
            self._alive = False
            self._cond.notify()

    def read(self, timeout: float = 5.0) -> np.ndarray | None:
        """等到下一帧新画面再返回（同一帧不会返回两次）；摄像头断开或超时返回 None。"""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._taken or not self._alive, timeout)
            if self._seq == self._taken:
                return None
            self._taken = self._seq
            return self._frame

    def close(self) -> None:
        self._alive = False
        self._thread.join(timeout=2.0)
        self.cap.release()


def draw_text(img: np.ndarray, lines: list[str], bottom: bool = False) -> None:
    """在左上角（bottom=True 时在左下角）画几行带黑色描边的白字。OpenCV 自带字体不支持中文，所以界面文字用英文。"""
    line_height = round(26 * UI_SCALE)
    top = img.shape[0] - round(12 * UI_SCALE) - line_height * (len(lines) - 1) if bottom else round(28 * UI_SCALE)
    for i, text in enumerate(lines):
        org = (round(12 * UI_SCALE), top + line_height * i)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * UI_SCALE, (0, 0, 0), round(3 * UI_SCALE), cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * UI_SCALE, (255, 255, 255), round(UI_SCALE), cv2.LINE_AA)


def compare_view(frame: np.ndarray, results: list, faces: list, box: np.ndarray | None, panel: int) -> tuple[np.ndarray, np.ndarray]:
    """拼出并排对比的画面：原画面 + 每个模型的结果，各占一格，都裁成以人脸为中心的方块。

    box 是裁剪框 [中心 x, 中心 y, 边长]，跟着人脸走。它做了平滑，否则检测框的细微抖动会让整个画面跟着抖。
    返回 (拼好的画面, 新的裁剪框)。
    """
    h, w = frame.shape[:2]
    if faces:
        x1, y1, x2, y2 = faces[0].bbox
        target = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.6 * max(x2 - x1, y2 - y1)])
        box = target if box is None else box + 0.2 * (target - box)
    elif box is None:  # 还没见过人脸：先显示画面正中
        box = np.array([w / 2, h / 2, min(w, h)])
    # 其余情况（人脸暂时没了，或者侧得太厉害不换）保持上一次的位置
    size = int(np.clip(box[2], 32, min(w, h)))
    x0 = int(np.clip(box[0] - size / 2, 0, w - size))
    y0 = int(np.clip(box[1] - size / 2, 0, h - size))
    panels = []
    for label, image in [("original", frame)] + [(f"{name}  {ms:.0f} ms", output) for name, output, ms in results]:
        tile = cv2.resize(image[y0:y0 + size, x0:x0 + size], (panel, panel), interpolation=cv2.INTER_LINEAR)
        draw_text(tile, [label])
        panels.append(tile)
    return np.hstack(panels), box


def main() -> None:
    parser = argparse.ArgumentParser(description="实时换脸：把摄像头里的人脸换成照片里的人")
    parser.add_argument("--source", nargs="+", default=[ROOT / "samples" / "source.jpg"], help="源脸照片，可以给多张同一个人的照片")
    parser.add_argument("--camera", default="0", help="摄像头编号（默认 0），也可以填视频文件路径来模拟摄像头")
    parser.add_argument("--width", type=int, default=1280, help="摄像头分辨率：宽（默认 1280）")
    parser.add_argument("--height", type=int, default=720, help="摄像头分辨率：高（默认 720）")
    parser.add_argument("--all-faces", action="store_true", help="换掉画面里所有人脸（默认只换最大的一张）")
    parser.add_argument("--enhance", action="store_true", help="启动时就打开 GFPGAN 增强（更清晰，但每帧多花几十毫秒）")
    parser.add_argument("--no-eye-fix", action="store_true", help="关闭闭眼修正（每帧省约 10 毫秒，但闭眼时换出来的脸仍半睁着眼）")
    parser.add_argument("--no-mirror", action="store_true", help="不做左右镜像（默认像照镜子一样镜像显示）")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N", help="不开窗口，处理 N 帧后打印平均耗时")
    parser.add_argument("--swapper", default="hyperswap", choices=list(SWAPPERS), help="换脸模型：hyperswap（默认，原生 256）、inswapper（原生 128）或 alphaface（原生 256，慢）")
    parser.add_argument("--compare", action="store_true", help="并排对比：同一帧画面用三个换脸模型各换一遍，和原画面排在一起。很慢，只用来对比效果")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"], help="推理设备（默认自动选择）")
    args = parser.parse_args()

    pipeline = FaceSwapPipeline(args.device, args.swapper)
    print(f"推理后端：{pipeline.provider}")
    fix_eyes = not args.no_eye_fix
    try:
        source = pipeline.load_source(args.source)
        # 预热：每个模型第一次推理都要初始化显卡，耗时几秒。先拿源照片跑一遍，免得画面出来后卡顿
        warmup = read_image(args.source[0])
        if args.compare:
            pipeline.compare(warmup, source, COMPARE_MODELS, enhance=args.enhance, fix_eyes=fix_eyes)
        else:
            pipeline.process(warmup, source, enhance=args.enhance, fix_eyes=fix_eyes)
        camera = Camera(str(args.camera), args.width, args.height)
    except (ValueError, RuntimeError) as e:  # 照片里没有人脸、摄像头打不开等
        sys.exit(str(e))
    print(f"画面：{camera.width}x{camera.height}")  # 摄像头不一定支持请求的分辨率，这里是实际值
    mirror = not args.no_mirror and not camera.is_file
    swap_on, enhance_on, compare_on = True, args.enhance, args.compare
    compare_box = None  # 并排对比时的裁剪框
    panel = min(600, (SCREEN_WIDTH - 80) // (len(COMPARE_MODELS) + 1))  # 并排对比时每一格的边长，保证一屏放得下
    history: deque[dict[str, float]] = deque(maxlen=max(args.benchmark, 300))  # 最近若干帧的耗时统计
    fps, last_time = 0.0, time.perf_counter()
    view_size = None  # 窗口当前显示的画面尺寸

    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("读不到画面，摄像头可能已断开")
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            started = time.perf_counter()
            stats = {}
            if compare_on:
                results, faces = pipeline.compare(frame, source, COMPARE_MODELS, args.all_faces, enhance_on, fix_eyes)
            elif swap_on:
                stats = pipeline.process(frame, source, all_faces=args.all_faces, enhance=enhance_on, fix_eyes=fix_eyes)
            now = time.perf_counter()
            stats["total"] = (now - started) * 1e3
            stats["time"] = now
            history.append(stats)

            fps = 0.9 * fps + 0.1 / (now - last_time) if fps else 1.0 / (now - last_time)  # 平滑后的显示帧率
            last_time = now

            if args.benchmark:
                if len(history) >= args.benchmark:
                    break
                continue

            enhance_label = f"[e] enhance {'ON' if enhance_on else 'OFF'}"
            if compare_on:
                view, compare_box = compare_view(frame, results, faces, compare_box, panel)
                snapshot = view.copy()  # 截图保存带模型名的对比图，但不带最下面那行操作提示
                draw_text(view, [f"{fps:4.1f} FPS   [c] compare ON   {enhance_label}   [space] snapshot   [q] quit"], bottom=True)
            else:
                snapshot = frame  # 截图保存不带文字的干净画面，所以文字画在副本上
                view = frame.copy()
                draw_text(view, [
                    f"{fps:4.1f} FPS | {stats['total']:4.1f} ms/frame | {pipeline.provider.replace('ExecutionProvider', '')}",
                    f"[s] swap {'ON' if swap_on else 'OFF'}   {enhance_label}   [m] model: {pipeline.swapper_name}   [c] compare OFF",
                    "[space] snapshot   [q] quit",
                ])
            if view.shape[:2] != view_size:  # 第一帧，或者刚切换了显示模式：把窗口调成画面的实际大小
                if view_size is None:
                    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                cv2.resizeWindow(WINDOW, view.shape[1], view.shape[0])
                view_size = view.shape[:2]
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            # 下面几个开关第一次用到新模型时都要加载，画面会停顿一两秒
            if key == ord("s"):
                swap_on = not swap_on
            elif key == ord("e"):
                enhance_on = not enhance_on
            elif key == ord("c"):
                compare_on = not compare_on
            elif key == ord("m"):  # 轮流切换换脸模型
                names = list(SWAPPERS)
                pipeline.use_swapper(names[(names.index(pipeline.swapper_name) + 1) % len(names)])
            elif key == ord(" "):
                path = Path(__file__).parent / "snapshots" / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                path.parent.mkdir(exist_ok=True)
                write_image(path, snapshot)
                print(f"截图已保存：{path}")
    finally:
        camera.close()
        cv2.destroyAllWindows()

    frames = list(history)[min(10, len(history) // 2):]  # 跳过开头还没稳定的几帧
    if len(frames) < 2:
        return
    actual_fps = (len(frames) - 1) / max(frames[-1]["time"] - frames[0]["time"], 1e-6)  # 这段时间里真正出了多少帧
    detailed = [s for s in frames if "detect" in s]  # 普通模式下的帧才有分阶段耗时
    if detailed:
        mean = {k: float(np.mean([s[k] for s in detailed])) for k in ("detect", "eyes", "swap", "enhance", "total")}
        print(
            f"最近 {len(detailed)} 帧里有 {sum(s['faces'] > 0 for s in detailed)} 帧换了脸。平均每帧 {mean['total']:.1f} ms"
            f"（检测 {mean['detect']:.1f} + 眼部 {mean['eyes']:.1f} + 换脸 {mean['swap']:.1f} + 增强 {mean['enhance']:.1f}），"
            f"处理能力约 {1000 / mean['total']:.0f} 帧/秒，实际 {actual_fps:.1f} 帧/秒"
        )
    else:
        total = float(np.mean([s["total"] for s in frames]))
        print(f"最近 {len(frames)} 帧平均每帧 {total:.1f} ms，实际 {actual_fps:.1f} 帧/秒")


if __name__ == "__main__":
    main()
