"""视频的转码、读写和拼接。都通过 ffmpeg 完成：系统里有就用系统的，没有就用 imageio-ffmpeg 自带的。"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

FPS = 30  # Wan2.2-Animate 按 30 帧/秒生成，输入视频也统一转成 30 帧/秒


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("找不到 ffmpeg。装一个系统的 ffmpeg（sudo apt install ffmpeg），或者 pip install imageio-ffmpeg") from e


def _run(args: list[str]) -> None:
    result = subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 出错：{result.stderr.strip()[-800:]}")


# H.264 + yuv420p + faststart：Safari 和 Chrome 都能直接播放
H264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def normalize_video(src: Path, dst: Path, max_seconds: float, max_side: int = 1280) -> None:
    """把浏览器录的视频（webm / mp4，帧率常常不固定）转成固定 30 帧/秒、长边不超过 max_side、不带声音的 mp4。"""
    scale = f"min(1,{max_side}/max(iw,ih))"  # 只缩小不放大。表达式放在单引号里，里面的逗号不会被当成滤镜分隔符
    vf = f"fps={FPS},scale='trunc(iw*{scale}/2)*2':'trunc(ih*{scale}/2)*2'"
    _run(["-i", str(src), "-t", f"{max_seconds:.3f}", "-vf", vf, "-an", *H264, str(dst)])


def probe(path: Path) -> tuple[int, float, int, int]:
    """返回 (帧数, 帧率, 宽, 高)。帧数是真正解码数出来的，不信文件头里写的。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = 0
    while cap.grab():
        count += 1
    cap.release()
    return count, float(fps), width, height


def write_video(frames_rgb: np.ndarray, dst: Path, fps: int = FPS) -> None:
    """把 N x H x W x 3 的 RGB uint8 画面编码成 mp4。"""
    n, h, w, _ = frames_rgb.shape
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", *H264, str(dst)]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames_rgb:
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
    except BrokenPipeError:
        pass
    error = process.stderr.read().decode(errors="replace")
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg 编码出错：{error.strip()[-800:]}")


def side_by_side(left: Path, right: Path, dst: Path) -> None:
    """左右拼接两段视频（高度统一成右边那段的高度），用来对比原画面和生成结果。"""
    _, _, _, height = probe(right)
    height -= height % 2
    graph = f"[0:v]scale=-2:{height},setsar=1[a];[1:v]scale=-2:{height},setsar=1[b];[a][b]hstack=inputs=2:shortest=1[v]"
    _run(["-i", str(left), "-i", str(right), "-filter_complex", graph, "-map", "[v]", *H264, str(dst)])


def load_image(data: bytes) -> np.ndarray:
    """把上传的图片解码成 BGR。不支持的格式（比如 iPhone 的 HEIC）给出明确的提示。"""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("读不了这张图片。请用 JPG 或 PNG 格式（iPhone 的 HEIC 照片要先导出成 JPG）")
    return image


def save_png(image_bgr: np.ndarray, dst: Path) -> None:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("图片编码失败")
    dst.write_bytes(buf.tobytes())
