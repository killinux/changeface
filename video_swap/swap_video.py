"""示例一：视频换脸（离线处理）

把 --target 视频里的人脸换成 --source 照片里的人，保留原视频的声音。

    python video_swap/swap_video.py --source 照片.jpg --target 输入.mp4 --output 输出.mp4

不带参数运行时使用 samples/ 目录下的示例素材。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 让 Python 能找到上一级目录里的 faceswap_core.py 和 video_io.py

import video_io  # noqa: E402
from faceswap_core import FaceSwapPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="视频换脸：把视频里的人脸换成照片里的人")
    parser.add_argument("--source", nargs="+", default=[ROOT / "samples" / "source.jpg"], help="源脸照片，可以给多张同一个人的照片")
    parser.add_argument("--target", type=Path, default=ROOT / "samples" / "target.mp4", help="要处理的视频")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output.mp4", help="输出视频路径")
    parser.add_argument("--all-faces", action="store_true", help="换掉画面里所有人脸（默认只换最大的一张）")
    parser.add_argument("--no-enhance", action="store_true", help="关闭 GFPGAN 增强（更快，但脸会偏糊）")
    parser.add_argument("--no-eye-fix", action="store_true", help="关闭闭眼修正（更快，但闭眼、眨眼时换出来的脸仍半睁着眼）")
    parser.add_argument("--crf", type=int, default=18, help="H.264 画质，越小越清晰、文件越大（默认 18）")
    parser.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧，用来快速试效果")
    parser.add_argument("--swapper", default="inswapper", choices=["inswapper", "hyperswap", "alphaface"], help="换脸模型：inswapper（默认，最像）、hyperswap（最快，遮挡处理最好）或 alphaface（慢）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"], help="推理设备（默认自动选择）")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("找不到 ffmpeg，请先安装并加入 PATH：https://ffmpeg.org/download.html")
    if not args.target.exists():
        sys.exit(f"找不到视频：{args.target}")

    pipeline = FaceSwapPipeline(args.device, args.swapper)
    print(f"推理后端：{pipeline.provider}")
    try:
        source = pipeline.load_source(args.source)
    except ValueError as e:  # 照片读不了，或照片里没有人脸
        sys.exit(str(e))

    cap = cv2.VideoCapture(str(args.target))
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"无法读取视频：{args.target}")
    height, width = frame.shape[:2]  # 以解码出来的第一帧为准（手机竖拍视频带旋转信息，元数据里的宽高不可靠）
    rate = video_io.frame_rate(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total = min(total, args.max_frames) if total > 0 else args.max_frames

    args.output.parent.mkdir(parents=True, exist_ok=True)
    silent = args.output.with_name(f"{args.output.stem}.silent{args.output.suffix}")  # 还没加声音的中间文件
    encoder = video_io.open_encoder(silent, width, height, rate, args.crf)

    done = swapped = 0
    started = time.perf_counter()
    try:
        with tqdm(total=total if total > 0 else None, unit="帧") as progress:
            while ok and not (args.max_frames and done >= args.max_frames):
                stats = pipeline.process(
                    frame, source, all_faces=args.all_faces, enhance=not args.no_enhance, fix_eyes=not args.no_eye_fix
                )
                encoder.stdin.write(frame.tobytes())
                done += 1
                swapped += stats["faces"] > 0
                progress.update()
                ok, frame = cap.read()
        encoder.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg 中途退出了，具体原因在 video_io.finish 里读到的错误信息里
    finally:
        cap.release()
    elapsed = time.perf_counter() - started

    try:
        video_io.finish(encoder, silent, args.target, args.output, done, rate)
    except RuntimeError as e:
        sys.exit(str(e))

    print(f"完成：共 {done} 帧，其中 {swapped} 帧换了脸，平均 {done / elapsed:.1f} 帧/秒")
    print(f"输出：{args.output.resolve()}")


if __name__ == "__main__":
    main()
