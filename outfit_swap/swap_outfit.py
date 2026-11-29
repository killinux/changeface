"""示例三：换衣服（照片）

把照片里的人换一身衣服，默认换成深色西装，还可以顺便换发型。脸、姿势和背景保持不变。

    python outfit_swap/swap_outfit.py --image 我.jpg                    # 换成深色西装
    python outfit_swap/swap_outfit.py --camera 0                        # 用摄像头现拍一张再换
    python outfit_swap/swap_outfit.py --image 我.jpg --outfit tuxedo    # 换成礼服
    python outfit_swap/swap_outfit.py --image 我.jpg --outfit armor --hair spiky-gold    # 装甲 + 金色冲天发

不带参数运行时使用同目录下的 sample_person.jpg。

这个示例用的是图像编辑扩散模型 FLUX.2 [klein]，依赖 PyTorch，要用单独的虚拟环境，
安装方法见 outfit_swap/README.md。生成一张图要几秒。视频版和实时版在同目录的另外两个脚本里。
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")  # 不显示 diffusers 加载模型时那些无关紧要的提示

ROOT = Path(__file__).resolve().parent.parent
MODEL_REPO = "black-forest-labs/FLUX.2-klein-4B"
MODEL_DIR = ROOT / "models" / "FLUX.2-klein-4B"
GPU = torch.device("cuda")
MAX_PIXELS = 1024 * 1024  # 模型一次处理的图片大小上限，约 100 万像素

# 预设的着装：--outfit 可以填左边的名字，右边是给模型看的英文描述
OUTFITS = {
    "suit": "a well-tailored dark navy business suit with a white dress shirt and a dark tie",
    "gray-suit": "a charcoal gray business suit with a light blue dress shirt and no tie",
    "tuxedo": "a black tuxedo with a white dress shirt and a black bow tie",
    "shirt": "a crisp white dress shirt with a dark tie and no jacket",
    "blazer": "a tailored black blazer over a white blouse",
    "armor": (
        "a realistic metallic red and gold high-tech powered armor suit covering the body up to the neck, "
        "with a glowing blue circular light in the center of the chest, no helmet"
    ),
}
# 预设的发型：--hair 可以填左边的名字。不给 --hair 就不动头发
HAIRS = {
    "spiky-gold": "tall spiky golden blond hair standing straight up in large pointed spikes",
    "silver": "short silver-white hair",
    "long-black": "long straight black hair",
    "slicked-back": "neatly combed slicked-back short hair",
}
# 视频版和实时版要先按文字描述生成一张白底的"衣服商品图"，当作每一帧共用的衣服参考
GARMENT_IMAGE_PROMPT = "A product photo of {outfit}, displayed on a headless mannequin, front view, plain white background, studio lighting"
# 这个示例只用来换成另一身衣服。描述里出现这些词（要求裸露或脱掉衣服）时直接拒绝
BLOCKED_WORDS = (
    "nude", "naked", "topless", "undress", "no clothes", "without clothes", "lingerie", "underwear", "see-through",
    "裸", "脱", "不穿", "没穿", "内衣", "透视",
)

if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # 适配高分屏，否则预览窗口会被系统拉伸放大而发虚
    except (AttributeError, OSError):
        pass


def resolve(outfit: str, hair: str | None, garment: Path | None) -> tuple[str | None, str | None]:
    """把命令行的 --outfit / --hair 换成给模型看的描述：预设名查表，其余原样使用。

    返回（衣服描述，发型描述）。给了衣服参考图时衣服描述是 None，不换发型时发型描述是 None。
    """
    outfit_text = None if garment is not None else OUTFITS.get(outfit, outfit)
    hair_text = HAIRS.get(hair, hair) if hair else None
    for text in (outfit_text, hair_text):
        if text and any(word in text.lower() for word in BLOCKED_WORDS):
            sys.exit("这个示例只用来换衣服和发型，不处理涉及裸露的描述。")
    return outfit_text, hair_text


def edit_prompt(outfit: str | None, hair: str | None, with_reference: bool) -> str:
    """拼出给模型的英文指令。

    outfit / hair 是 resolve() 返回的描述。with_reference 表示同时会给模型一张衣服参考图：
    这时人物画面是"第一张图"，衣服参考图是"第二张图"。
    """
    if outfit is None:
        change = "Dress the person in the first image in the clothes shown in the second image"
    elif with_reference:  # 文字和参考图一起给，比只给其中一样更稳
        change = f"Change the clothes of the person in the first image to {outfit}, the same outfit as shown in the second image"
    else:
        change = f"Change the person's clothes to {outfit}"
    keep = "face, hairstyle, expression, pose"
    if hair is not None:
        change += f", and change their hair to {hair}"
        keep = "face, expression, pose"
    background = "background of the first image" if with_reference else "background"
    return f"{change}. Keep the person's {keep} and the {background} exactly the same."


def free_vram_gb() -> float:
    """显卡上还空着多少显存（GB）。要问 nvidia-smi 才准：PyTorch 自己查到的数字不包含其他程序占用的部分。"""
    try:
        query = ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"]
        total, used = (float(x) for x in subprocess.run(query, capture_output=True, text=True, timeout=10).stdout.splitlines()[0].split(","))
        return (total - used) / 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0.0  # 查不到就按显存紧张处理


def download_model() -> None:
    """模型不在本地时从 hf-mirror.com 下载（约 16 GB）。"""
    if (MODEL_DIR / "transformer" / "diffusion_pytorch_model.safetensors").exists():
        return
    from huggingface_hub import snapshot_download

    print(f"下载模型 {MODEL_REPO}（约 16 GB）到 {MODEL_DIR} ……")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        os.environ.pop(name, None)  # hf-mirror.com 国内可以直连，走代理反而慢
    snapshot_download(
        MODEL_REPO,
        local_dir=MODEL_DIR,
        endpoint="https://hf-mirror.com",
        allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"],
    )


def put_on_gpu(module: torch.nn.Module, needed_gb: float) -> None:
    """把一个模型放上显卡。显存够就整个放上去，最快；不够就拆成小块，算到哪一块才搬哪一块。

    后一种方式只占 2~3 GB 显存，其他程序占着显卡时也能跑，但会慢一些。
    """
    free = free_vram_gb()
    if free >= needed_gb:
        module.to(GPU)
    else:
        from diffusers.hooks import apply_group_offloading

        print(f"可用显存只有 {free:.1f} GB，改用省显存的方式运行（会慢一些）。关掉其他占用显卡的程序可以更快。")
        apply_group_offloading(module, onload_device=GPU, offload_device=torch.device("cpu"), offload_type="leaf_level", use_stream=True)


def encode_prompt(prompt: str) -> torch.Tensor:
    """把文字提示编码成模型要的向量。

    模型分两大块：文本编码器和负责画图的主模型，各约 8 GB，16 GB 显存放不下两个。所以分两步走：
    先只加载文本编码器，算完就释放，再去加载主模型。编码结果还会存盘，同一句提示下次直接读盘。
    """
    cache = MODEL_DIR / "prompt_cache" / f"{hashlib.sha1(prompt.encode()).hexdigest()[:16]}.pt"
    if cache.exists():
        return torch.load(cache)
    from diffusers import Flux2KleinPipeline

    encoder = Flux2KleinPipeline.from_pretrained(MODEL_DIR, transformer=None, vae=None, dtype=torch.bfloat16)
    put_on_gpu(encoder.text_encoder, needed_gb=9.5)
    with torch.no_grad():  # 不记录梯度。否则结果会一直牵着整个文本编码器，后面没法把它从显存里释放
        embeds, _ = encoder.encode_prompt(prompt=prompt, device=GPU)
    embeds = embeds.cpu()
    cache.parent.mkdir(exist_ok=True)
    torch.save(embeds, cache)
    del encoder
    gc.collect()
    torch.cuda.empty_cache()  # 把文本编码器占的显存还回去
    return embeds


def load_editor():
    """加载负责画图的主模型（不含文本编码器）。"""
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(MODEL_DIR, text_encoder=None, tokenizer=None, dtype=torch.bfloat16)
    put_on_gpu(pipe.transformer, needed_gb=12)
    pipe.vae.to(GPU)
    return pipe


def working_size(width: int, height: int, max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """模型要求宽高是 16 的倍数；超过 max_pixels 的大图先缩小，否则又慢又费显存。"""
    scale = min((max_pixels / (width * height)) ** 0.5, 1.0)
    return max(round(width * scale / 16), 1) * 16, max(round(height * scale / 16), 1) * 16


def change_outfit(
    pipe, embeds: torch.Tensor, image: Image.Image, garment: Image.Image | None = None, steps: int = 4, seed: int = 0
) -> Image.Image:
    """按 embeds 里的提示给 image 里的人换衣服，返回同样大小的新图片。garment 是可选的衣服参考图。"""
    return pipe(
        prompt_embeds=embeds.to(GPU),
        image=image if garment is None else [image, garment],  # 模型按顺序把它们当作"第一张图""第二张图"
        width=image.width,
        height=image.height,
        guidance_scale=1.0,
        num_inference_steps=steps,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]


def make_garment_image(pipe, embeds: torch.Tensor, seed: int = 0) -> Image.Image:
    """生成衣服参考图。embeds 是 GARMENT_IMAGE_PROMPT 填好衣服描述后的编码结果。

    为什么不直接拿"第一帧换好的结果"当参考：参考图如果是一幅完整的场景，换到别的画面时模型会把那幅场景整个搬过来。
    """
    return pipe(
        prompt_embeds=embeds.to(GPU), width=512, height=640, guidance_scale=1.0, num_inference_steps=4,
        generator=torch.Generator("cpu").manual_seed(seed),
    ).images[0]


def load_image(path: Path) -> Image.Image:
    """读图片，按 EXIF 信息把手机照片转正，并缩放到模型能用的尺寸。"""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return image.resize(working_size(*image.size), Image.LANCZOS)


def open_camera(index: int) -> cv2.VideoCapture:
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 必须放在设置宽高之后，否则不生效
            if cap.read()[0]:
                return cap
            cap.release()
    sys.exit(f"无法打开摄像头 {index}。可以用 --camera 1 换一个摄像头，或确认它没有被其他程序占用。")


def open_window(title: str, width: int, height: int) -> None:
    """建一个可以拖动缩放的窗口，初始大小等于画面大小；画面比屏幕宽时按比例缩小到放得下。"""
    screen_width = ctypes.windll.user32.GetSystemMetrics(0) if sys.platform == "win32" else 1920
    scale = min(1.0, (screen_width - 80) / width)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(title, round(width * scale), round(height * scale))


def take_photo(cap: cv2.VideoCapture) -> Image.Image | None:
    """显示摄像头预览，按空格拍一张。按 q 或关掉窗口则返回 None。"""
    window = "Camera - SPACE: take photo, Q: quit"
    photo = None
    opened = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not opened:
            open_window(window, frame.shape[1], frame.shape[0])
            opened = True
        cv2.imshow(window, cv2.flip(frame, 1))  # 预览像照镜子一样镜像显示，拍下来的照片不镜像
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            photo = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            break
        if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    return photo


def show(image: Image.Image, title: str) -> int:
    """弹窗显示图片，等用户按键或关掉窗口。返回按下的键（关窗口返回 -1）。"""
    open_window(title, image.width, image.height)
    cv2.imshow(title, cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    key = -1
    while key < 0 and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
        key = cv2.waitKey(100)
    cv2.destroyAllWindows()
    return key & 0xFF if key >= 0 else -1


def main() -> None:
    parser = argparse.ArgumentParser(description="换衣服：把照片里的人换一身衣服，默认换成深色西装")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, default=Path(__file__).parent / "sample_person.jpg", help="要处理的照片")
    source.add_argument("--camera", type=int, metavar="N", help="不用照片，改用 N 号摄像头现拍")
    parser.add_argument("--outfit", default="suit", help=f"换成什么衣服：预设名（{' / '.join(OUTFITS)}），或者直接写一段描述，建议用英文")
    parser.add_argument("--garment", type=Path, help="衣服的参考图片。给了它就照着这件衣服换，--outfit 不再起作用")
    parser.add_argument("--hair", help=f"把发型也换掉：预设名（{' / '.join(HAIRS)}），或者直接写一段描述。不给就不动头发")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output.jpg", help="输出图片路径")
    parser.add_argument("--steps", type=int, default=4, help="生成步数（默认 4，这个模型就是按 4 步训练的）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子。对结果不满意可以换一个数再试")
    parser.add_argument("--no-preview", action="store_true", help="生成后不弹窗显示对比图")
    args = parser.parse_args()

    for path in (args.garment, args.image if args.camera is None else None):
        if path is not None and not path.exists():
            sys.exit(f"找不到图片：{path}")
    outfit, hair = resolve(args.outfit, args.hair, args.garment)
    garment = load_image(args.garment) if args.garment is not None else None
    prompt = edit_prompt(outfit, hair, with_reference=garment is not None)
    target = outfit or f"参考图 {args.garment.name} 里的衣服"
    if hair:
        target += f"；发型换成 {hair}"

    print("加载模型……")
    started = time.perf_counter()
    download_model()
    embeds = encode_prompt(prompt)
    pipe = load_editor()
    print(f"模型就绪，用时 {time.perf_counter() - started:.0f} 秒")

    cap = open_camera(args.camera) if args.camera is not None else None
    while True:
        if cap is not None:
            photo = take_photo(cap)
            if photo is None:
                break
            resized = photo.resize(working_size(*photo.size), Image.LANCZOS)
        else:
            resized = load_image(args.image)

        print(f"生成中：{resized.width}x{resized.height}，换成 {target}")
        started = time.perf_counter()
        result = change_outfit(pipe, embeds, resized, garment, args.steps, args.seed)
        print(f"生成用时 {time.perf_counter() - started:.1f} 秒")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output, quality=95)
        comparison = Image.new("RGB", (resized.width * 2, resized.height))
        comparison.paste(resized, (0, 0))
        comparison.paste(result, (resized.width, 0))
        comparison_path = args.output.with_name(f"{args.output.stem}_compare{args.output.suffix}")
        comparison.save(comparison_path, quality=95)
        print(f"输出：{args.output.resolve()}\n对比图：{comparison_path.resolve()}")

        if cap is None:  # 照片模式：处理一张就结束
            if not args.no_preview:
                show(comparison, "Before / After - any key to close")
            break
        # 摄像头模式：看完对比图可以接着再拍
        if show(comparison, "Before / After - SPACE: take another, Q: quit") != ord(" "):
            break
    if cap is not None:
        cap.release()


if __name__ == "__main__":
    main()
