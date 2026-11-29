"""把处理好的画面编码成视频、并合回原声音。视频换脸和视频换衣服两个示例共用。

只依赖 ffmpeg 命令行，分两步：
    1. open_encoder：从管道接收一帧帧画面，编码成不带声音的 H.264 视频
    2. add_audio：把原视频的声音合进去
"""
from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path


def frame_rate(fps: float) -> Fraction:
    """把浮点帧率变成分数，例如 29.97 → 30000/1001，避免浮点帧率造成音画漂移。"""
    return Fraction(fps or 25.0).limit_denominator(1001)


def open_encoder(output: Path, width: int, height: int, rate: Fraction, crf: int = 18) -> subprocess.Popen:
    """启动 ffmpeg：从管道接收 BGR 画面，编码成 H.264（这一步先不带声音）。往返回值的 stdin 里写每一帧的字节。"""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{rate.numerator}/{rate.denominator}", "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 要求宽高是偶数
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        str(output),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def add_audio(silent_video: Path, audio_source: Path, output: Path, duration: float) -> bool:
    """把 audio_source 的声音合进 silent_video，写到 output。画面直接复制、不重新编码，所以很快。"""
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(silent_video), "-i", str(audio_source),
        "-map", "0:v:0", "-map", "1:a:0?",  # 末尾的 ? 表示原视频没有声音也不报错
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-t", f"{duration:.3f}",  # 以画面长度为准：声音更长就截断，更短也不影响画面
        "-movflags", "+faststart",
        str(output),
    ]
    result = subprocess.run(cmd, stderr=subprocess.PIPE)
    if result.returncode != 0:
        print(f"合成声音失败，输出将不带声音：\n{result.stderr.decode(errors='replace').strip()}")
    return result.returncode == 0


def finish(encoder: subprocess.Popen, silent_video: Path, audio_source: Path, output: Path, frames: int, rate: Fraction) -> None:
    """收尾：等编码结束，把声音合进去，删掉中间文件。编码失败时抛出 RuntimeError。"""
    error = encoder.stderr.read().decode(errors="replace").strip()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg 编码失败：\n{error}")
    if add_audio(silent_video, audio_source, output, duration=float(frames / rate)):
        silent_video.unlink()
    else:
        silent_video.replace(output)
