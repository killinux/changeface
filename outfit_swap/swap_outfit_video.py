"""示例三（视频版）：给视频里的人换衣服

逐帧把视频里的人换成另一身衣服，默认换成深色西装，还可以顺便换发型。保留原视频的声音。

    python outfit_swap/swap_outfit_video.py --target 输入.mp4 --output 输出.mp4
    python outfit_swap/swap_outfit_video.py --target 输入.mp4 --outfit tuxedo
    python outfit_swap/swap_outfit_video.py --target 输入.mp4 --garment 衣服.jpg
    python outfit_swap/swap_outfit_video.py --target 输入.mp4 --outfit armor --hair spiky-gold

不带参数运行时使用 samples/target.mp4。

每一帧都要生成一次，约 5 秒一帧：10 秒的视频大约要处理 20 分钟。可以先用 --max-frames 试几帧。
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 让 Python 能找到上一级目录里的 video_io.py

import swap_outfit as so  # noqa: E402  同目录下的照片版脚本，模型加载和生成都用它的
import video_io  # noqa: E402


def output_size(width: int, height: int) -> tuple[int, int]:
    """输出视频的尺寸：宽高比和原视频一样。超过约 100 万像素的按比例缩小——模型最多生成这么大，再放大回去也不会更清晰。"""
    scale = min((so.MAX_PIXELS / (width * height)) ** 0.5, 1.0)
    return round(width * scale / 2) * 2, round(height * scale / 2) * 2  # H.264 要求宽高是偶数


def main() -> None:
    parser = argparse.ArgumentParser(description="视频换衣服：把视频里的人换一身衣服，默认换成深色西装")
    parser.add_argument("--target", type=Path, default=ROOT / "samples" / "target.mp4", help="要处理的视频")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output.mp4", help="输出视频路径")
    parser.add_argument("--outfit", default="suit", help=f"换成什么衣服：预设名（{' / '.join(so.OUTFITS)}），或者直接写一段描述")
    parser.add_argument("--garment", type=Path, help="衣服的参考图片。给了它就照着这件衣服换，--outfit 不再起作用")
    parser.add_argument("--hair", help=f"把发型也换掉：预设名（{' / '.join(so.HAIRS)}），或者直接写一段描述。不给就不动头发")
    parser.add_argument("--max-frames", type=int, default=0, help="只处理前 N 帧，用来快速试效果")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--crf", type=int, default=18, help="H.264 画质，越小越清晰、文件越大（默认 18）")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("找不到 ffmpeg，请先安装并加入 PATH：https://ffmpeg.org/download.html")
    for path in (args.target, args.garment):
        if path is not None and not path.exists():
            sys.exit(f"找不到文件：{path}")
    outfit, hair = so.resolve(args.outfit, args.hair, args.garment)

    print("加载模型……")
    so.download_model()
    # 文字要在加载主模型之前编码好：文本编码器和主模型不能同时放在显存里
    frame_embeds = so.encode_prompt(so.edit_prompt(outfit, hair, with_reference=True))
    garment_embeds = so.encode_prompt(so.GARMENT_IMAGE_PROMPT.format(outfit=outfit)) if args.garment is None else None
    pipe = so.load_editor()
    pipe.set_progress_bar_config(disable=True)  # 不显示每一次生成的进度条，下面有按帧计的总进度
    garment = so.load_image(args.garment) if args.garment is not None else so.make_garment_image(pipe, garment_embeds, args.seed)
    garment.thumbnail((640, 640))  # 参考图不用大，缩小后每帧能快一倍
    args.output.parent.mkdir(parents=True, exist_ok=True)
    garment_path = args.output.with_name(f"{args.output.stem}_garment.jpg")
    garment.save(garment_path, quality=95)
    print(f"衣服参考图：{garment_path.resolve()}")

    cap = cv2.VideoCapture(str(args.target))
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"无法读取视频：{args.target}")
    work_size = so.working_size(frame.shape[1], frame.shape[0])  # 模型处理的尺寸：宽高是 16 的倍数
    width, height = output_size(frame.shape[1], frame.shape[0])
    rate = video_io.frame_rate(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total = min(total, args.max_frames) if total > 0 else args.max_frames

    silent = args.output.with_name(f"{args.output.stem}.silent{args.output.suffix}")  # 还没加声音的中间文件
    encoder = video_io.open_encoder(silent, width, height, rate, args.crf)
    done = 0
    started = time.perf_counter()
    try:
        with tqdm(total=total if total > 0 else None, unit="帧") as progress:
            while ok and not (args.max_frames and done >= args.max_frames):
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(work_size, Image.LANCZOS)
                # 每一帧都用同一个随机种子和同一张参考图，相邻帧的衣服才不会变来变去
                result = so.change_outfit(pipe, frame_embeds, image, garment, seed=args.seed)
                result = result.resize((width, height), Image.LANCZOS)  # 模型尺寸和输出尺寸可能差几个像素
                encoder.stdin.write(cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR).tobytes())
                done += 1
                progress.update()
                ok, frame = cap.read()
    except KeyboardInterrupt:
        print(f"\n已中断，保存已经处理好的 {done} 帧。")
    except BrokenPipeError:
        pass  # ffmpeg 中途退出了，具体原因在 video_io.finish 里读到的错误信息里
    finally:
        cap.release()
        try:
            encoder.stdin.close()
        except OSError:
            pass
    elapsed = time.perf_counter() - started

    try:
        video_io.finish(encoder, silent, args.target, args.output, done, rate)
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"完成：共 {done} 帧，用时 {elapsed / 60:.1f} 分钟，平均每帧 {elapsed / max(done, 1):.1f} 秒")
    print(f"输出：{args.output.resolve()}")


if __name__ == "__main__":
    main()
