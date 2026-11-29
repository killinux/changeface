"""示例三（实时版）：摄像头实时换衣服

    python outfit_swap/swap_outfit_live.py                      # 0 号摄像头，换成深色西装
    python outfit_swap/swap_outfit_live.py --outfit tuxedo
    python outfit_swap/swap_outfit_live.py --outfit armor --hair spiky-gold    # 装甲 + 金色冲天发
    python outfit_swap/swap_outfit_live.py --camera 视频.mp4     # 用视频文件模拟摄像头

按键：q / ESC 退出    s 开关换装（对比原画面）    空格 截图

生成一张换好衣服的图要几秒，所以不可能每一帧都重新生成。这里的做法是"后台生成 + 实时贴合"，分三路同时干活：
    - 生成线程：不停地拿最新画面生成一张换好衣服的图（下面叫"关键帧"），几秒一张；
    - 解析线程：每秒十次左右，分辨最新画面里哪里是脸、哪里是手、哪里是头发、哪里是衣服；
    - 主线程：每一帧找出人脸的位置，把关键帧里的新衣服、新头发各当成一整块"贴纸"，
      按人脸的位置和大小平移、缩放后贴上去。只盖住衣服和头发，脸和手始终是实时画面。
贴纸是整块移动的，不会被拉扯变形。贴纸盖不到的衣服（比如抬起来的袖子）先染成新衣服的颜色，
等下一张关键帧生成好，再换成真正画出来的样子。
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # 让 Python 能找到上一级目录里的 video_io.py

import swap_outfit as so  # noqa: E402  同目录下的照片版脚本，模型加载和生成都用它的
import video_io  # noqa: E402

WINDOW = "Realtime Outfit Swap"
SEGMENTER_REPO = "mattmdjaga/segformer_b2_clothes"
SEGMENTER_DIR = ROOT / "models" / "segformer_b2_clothes"
FACE_MODEL = ROOT / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"
FACE_MODEL_URL = "https://hf-mirror.com/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
# 人体解析模型的类别编号
BACKGROUND = 0
CLOTHES = (4, 5, 6, 7, 8, 17)  # 上衣、裙子、裤子、连衣裙、腰带、围巾
HAIR = (1, 2)  # 帽子、头发
FACE = (3, 11)  # 墨镜、脸
LIMBS = (12, 13, 14, 15)  # 腿和手臂
SMALL_WIDTH = 480  # 蒙版、光流、找人脸都在缩小到这个宽度的画面上算
KEYFRAME_PIXELS = 896 * 512  # 关键帧按这么多像素生成，约为 720p 画面的一半：比按原尺寸生成快一倍多，衣服略软一点
FADE_SECONDS = 0.4  # 新关键帧到了以后，用这么长时间从旧的淡入到新的，衣服才不会"跳"一下
CHANGE_THRESHOLD = 35.0  # 生成前后颜色差超过这个数（满分 255）的像素，算作"被模型改动过"
PARSE_INTERVAL = 0.1  # 解析线程每隔这么多秒解析一次。更勤也看不出差别，还会拖慢生成
STEADY = 12.0  # 人脸位置一帧之内的变化不到这么多像素时，当作检测的抖动抹平
# 下面两个数的单位是"眼睛到嘴的距离"
NECK = 2.2  # 脖子根在两眼中点下方多远
BROW = 0.35  # 额头从两眼中点上方多远开始算。换发型时，这条线以上的额头也跟着头发一起换，盖住原来的刘海
ZONE_REACH = 6  # 脸部分区的模板覆盖脸周围多远
ZONE_SCALE = 16  # 模板里多少个像素代表一个单位

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # 不显示 OpenCV 那些无关紧要的提示
# 几个线程轮流执行 Python 代码，默认每 5 毫秒才强制轮换一次。主线程每一帧只有三十来毫秒，等不起，调短一些
sys.setswitchinterval(0.0005)


def download(url: str, path: Path) -> None:
    """不走系统代理直接下载（hf-mirror.com 国内可以直连，走代理反而慢）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    path.write_bytes(opener.open(url, timeout=60).read())


def small_size(frame: np.ndarray) -> tuple[int, int]:
    """缩小后的尺寸（宽, 高）。"""
    return SMALL_WIDTH, round(frame.shape[0] * SMALL_WIDTH / frame.shape[1])


def pixel_grid(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """每个像素自己的横坐标和纵坐标。"""
    return tuple(np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)))


def zone_template() -> np.ndarray:
    """画在"脸的坐标"里的三张模板，见 face_zones。

    脸的坐标：以两眼中点为原点，across 是往旁边多远，below 是往下多远，单位是"眼睛到嘴的距离"。
    """
    axis = (np.arange(2 * ZONE_REACH * ZONE_SCALE, dtype=np.float32) + 0.5) / ZONE_SCALE - ZONE_REACH
    across, below = np.meshgrid(axis, axis)
    forehead = np.clip((-below - BROW) * 10.0 + 0.5, 0.0, 1.0)  # 眉毛以上是 1，往下渐变到 0
    core = np.clip((1.0 - ((below - 0.5) / 1.15) ** 2 - across ** 2) * 4.0, 0.0, 1.0) * (1.0 - forehead)  # 眉毛到下巴的椭圆
    near = (across ** 2 + (below - 0.3) ** 2 < 4.5 ** 2).astype(np.float32)  # 头周围的一个大圆
    return np.dstack([forehead, core, near])


def face_zones(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """按人脸的位置划出三个区域，返回 高x宽x3 的蒙版（0~1）：眉毛以上、脸的中间、头的附近。

    points 是人脸 5 点，size 是画面的（宽, 高），两者的单位要一致。
    区域的形状是事先画好的模板，这里只是把模板按脸的位置、大小和歪斜的角度摆到画面上。
    """
    eyes, mouth = points[:2].mean(axis=0), points[3:].mean(axis=0)
    down = mouth - eyes  # 顺着脸往下走一个单位
    aside = np.float32([down[1], -down[0]])  # 往旁边走一个单位
    origin = eyes + (0.5 / ZONE_SCALE - ZONE_REACH) * (aside + down)  # 模板左上角那个像素落在画面的哪里
    matrix = np.float32(np.column_stack([aside / ZONE_SCALE, down / ZONE_SCALE, origin]))
    return cv2.warpAffine(ZONE_TEMPLATE, matrix, size, flags=cv2.INTER_LINEAR)


ZONE_TEMPLATE = zone_template()


def parsing_process(connection) -> None:
    """在另一个进程里运行：加载人体解析模型，然后收到一张图就回一张类别图。"""
    from transformers import AutoModelForSemanticSegmentation

    model = AutoModelForSemanticSegmentation.from_pretrained(SEGMENTER_DIR).to(so.GPU).eval()
    # 这个模型要求的输入：缩放成正方形，再按 ImageNet 的均值和标准差归一化
    mean = torch.tensor([0.485, 0.456, 0.406], device=so.GPU).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=so.GPU).view(1, 3, 1, 1)
    while True:
        try:
            rgb, side = connection.recv()
        except EOFError:  # 主程序退出了
            return
        with torch.no_grad():
            pixels = torch.from_numpy(cv2.resize(rgb, (side, side), interpolation=cv2.INTER_LINEAR)).to(so.GPU)
            pixels = (pixels.permute(2, 0, 1)[None].float() / 255.0 - mean) / std
            with torch.autocast("cuda", dtype=torch.float16):  # 半精度，快三成
                scores = model(pixel_values=pixels).logits  # 输出只有输入的 1/4 大，要放大回原尺寸
            scores = torch.nn.functional.interpolate(scores.float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)
            connection.send(scores.argmax(dim=1)[0].byte().cpu().numpy())


class ClothesSegmenter:
    """人体解析模型（SegFormer）：给一张图的每个像素标上类别——背景、头发、脸、上衣、手臂……

    模型跑在另一个进程里。和生成模型放在同一个进程里的话，它得排在生成模型后面用显卡，
    解析一次要等半秒以上；分成两个进程，系统会让两边轮流用显卡，解析一次只要 50 多毫秒。
    """

    def __init__(self):
        if not (SEGMENTER_DIR / "model.safetensors").exists():
            from huggingface_hub import snapshot_download

            print(f"下载人体解析模型 {SEGMENTER_REPO}（约 110 MB）……")
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
                os.environ.pop(name, None)  # hf-mirror.com 国内可以直连，走代理反而慢
            snapshot_download(
                SEGMENTER_REPO, local_dir=SEGMENTER_DIR, endpoint="https://hf-mirror.com",
                allow_patterns=["config.json", "model.safetensors"],
            )
        self.connection, other_end = multiprocessing.Pipe()
        multiprocessing.Process(target=parsing_process, args=(other_end,), daemon=True).start()
        self.lock = threading.Lock()  # 生成线程和解析线程都会来问，一次只能问一个
        self.labels(np.zeros((64, 64, 3), np.uint8))  # 问一次，等那边把模型加载好

    def labels(self, rgb: np.ndarray, side: int = 512) -> np.ndarray:
        """返回和 rgb 一样大的类别图：每个像素是一个类别编号。side 是送进模型的边长，小一点更快、粗一点。"""
        with self.lock:
            self.connection.send((rgb, side))
            return self.connection.recv()


class FaceFinder:
    """人脸检测模型（YuNet）：找出画面里最大的那张脸，给出脸上 5 个点的位置。"""

    def __init__(self):
        if not FACE_MODEL.exists():
            print("下载人脸检测模型（约 230 KB）……")
            download(FACE_MODEL_URL, FACE_MODEL)
        model = np.frombuffer(FACE_MODEL.read_bytes(), np.uint8)  # 自己读文件再交给 OpenCV，路径里有中文也不怕
        self.detector = cv2.FaceDetectorYN.create("onnx", model, np.empty(0, np.uint8), (320, 320), 0.6, 0.3, 50)

    def find(self, image: np.ndarray) -> np.ndarray | None:
        """返回 5 个点的坐标（5x2：右眼、左眼、鼻尖、右嘴角、左嘴角），单位是 image 的像素。找不到脸返回 None。"""
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return None
        face = faces[np.argmax(faces[:, 2] * faces[:, 3])]  # 每一行：框的 x、y、宽、高，接着是 5 个点，最后是置信度
        return face[4:14].reshape(5, 2).astype(np.float32)


def replaced_region(image: np.ndarray, result: np.ndarray, before: np.ndarray, after: np.ndarray, change_hair: bool) -> np.ndarray:
    """找出生成的画面里哪些像素是"换过的"，返回 True/False 蒙版。

    image / result 是生成前后的画面（RGB），before / after 是它们各自的类别图。
    """
    swap = CLOTHES + HAIR if change_hair else CLOTHES
    keep = FACE if change_hair else FACE + HAIR
    # 一、按类别：原来的衣服 ∪ 新衣服。只取新衣服的话，原来的衣服比新衣服多出来的部分（比如卫衣的帽子）会漏掉
    by_label = np.isin(before, swap) | np.isin(after, swap)

    # 二、按改动：生成前后颜色差别大的地方。解析模型不认识的东西要靠这个找，比如盔甲的护肩、冲天的头发
    change = result.astype(np.float32) - image.astype(np.float32)
    change -= np.median(change, axis=(0, 1))  # 先去掉整张画面共有的色调偏移
    change = cv2.GaussianBlur(np.abs(change).mean(axis=2), (0, 0), 2)
    # 只看人附近：新的衣服和头发比原来的人形最多多出去画面宽度的 1/8
    person = (before != BACKGROUND) | (after != BACKGROUND)
    distance = cv2.distanceTransform((~person).astype(np.uint8), cv2.DIST_L2, 3)
    by_change = (change > CHANGE_THRESHOLD) & (distance < image.shape[1] / 8)

    # 脸始终用实时画面（不换发型时头发也是），所以前后都是脸的地方不算
    region = (by_label | by_change) & ~(np.isin(before, keep) & np.isin(after, keep))
    # 只留下和衣服连成一片的部分，背景里零星的改动不要
    _, parts = cv2.connectedComponents(region.astype(np.uint8))
    wanted = np.unique(parts[region & by_label])
    return np.isin(parts, wanted) & region


def match_colors(result: np.ndarray, image: np.ndarray, replaced: np.ndarray) -> np.ndarray:
    """模型把整张图重新画了一遍，没改动的地方色调也会和原图差一点，贴回去时边缘会有一圈色差。

    这里用没改动的区域估计出差了多少（每个颜色通道的均值和对比度），把生成的图调回去。
    """
    same = cv2.erode((~replaced).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if same.sum() < 1000:
        return result
    matched = result.astype(np.float32)
    for channel in range(3):
        ours, theirs = matched[..., channel][same], image[..., channel][same]
        gain = float(np.clip(theirs.std() / max(ours.std(), 1.0), 0.8, 1.25))
        matched[..., channel] = matched[..., channel] * gain + (theirs.mean() - ours.mean() * gain)
    return np.clip(matched, 0, 255).astype(np.uint8)


def main_color(image: np.ndarray, where: np.ndarray) -> np.ndarray:
    """where 标出的那些像素的代表色（中位数）。像素太少时返回中性灰。"""
    return np.median(image[where], axis=0).astype(np.float32) if where.sum() >= 50 else np.full(3, 128, np.float32)


@dataclass
class Keyframe:
    """生成线程的一次结果：一张换好衣服的图，以及把它贴到后续画面上要用的东西。"""

    generated: np.ndarray  # 换好衣服的画面（BGR，和摄像头画面一样大）
    replaced: np.ndarray  # 蒙版（缩小版，0~1）：哪些地方是换过的。实时画面里是衣服、头发的地方就从这里面取
    sticking_out: np.ndarray  # 蒙版（缩小版，高x宽x2）：新衣服、新头发比原来的人形多出来的部分，要画到背景上
    roots: np.ndarray  # 多出来的每个像素是从人形的哪个位置"长"出来的（缩小版，高x宽x2，存的是横、纵坐标）
    points: np.ndarray  # 生成它用的那一帧里，人脸 5 个点的位置（原画面的像素坐标）
    outfit_color: np.ndarray  # 新衣服的代表色（BGR）
    hair_color: np.ndarray  # 新头发的代表色（BGR）


class Stylist(threading.Thread):
    """生成线程：不停地拿最新画面生成关键帧。"""

    def __init__(self, pipe, embeds: torch.Tensor, garment: Image.Image, segmenter: ClothesSegmenter, change_hair: bool, steps: int, seed: int):
        super().__init__(daemon=True)
        self.pipe, self.embeds, self.garment, self.steps, self.seed = pipe, embeds, garment, steps, seed
        self.segmenter, self.change_hair = segmenter, change_hair
        self.latest: tuple[np.ndarray, np.ndarray] | None = None  # 主线程放进来的（最新画面, 人脸 5 点）
        self.keyframe: Keyframe | None = None  # 生成好的最新关键帧，主线程从这里取
        self.count = 0  # 已经生成了几张
        self.seconds = 0.0  # 最近一张用了多久
        self.alive = True

    def run(self) -> None:
        done = None
        while self.alive:
            job = self.latest
            if job is None or job is done:
                time.sleep(0.02)
                continue
            started = time.perf_counter()
            keyframe = self.make_keyframe(*job)
            if not self.alive:
                break  # 程序正在退出，这一张是被打断的半成品
            self.keyframe, done = keyframe, job
            self.seconds = time.perf_counter() - started
            self.count += 1

    def stop(self) -> None:
        """让线程停下来并等它结束。如果在它生成到一半时直接退出程序，显卡驱动可能报错。"""
        self.alive = False
        self.pipe._interrupt = True  # 让正在生成的这一张跳过剩下的步骤
        self.join(timeout=30)

    def make_keyframe(self, frame: np.ndarray, points: np.ndarray) -> Keyframe:
        height, width = frame.shape[:2]
        work = so.working_size(width, height, KEYFRAME_PIXELS)
        picture = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize(work, Image.LANCZOS)
        image = np.asarray(picture)
        result = np.asarray(so.change_outfit(self.pipe, self.embeds, picture, self.garment, self.steps, self.seed))

        before, after = self.segmenter.labels(image), self.segmenter.labels(result)
        replaced = replaced_region(image, result, before, after, self.change_hair)
        result = match_colors(result, image, replaced)
        if self.change_hair:
            # 额头也跟着头发一起换：原来有刘海的话，刘海是盖在额头上的，只换"头发"会把刘海漏掉
            forehead = face_zones(points * (work[0] / width), work)[..., 0] > 0.5
            replaced |= forehead & (np.isin(before, FACE + HAIR) | np.isin(after, FACE + HAIR))

        # 新衣服、新头发比原来的人形多出来的部分（比如护肩、冲天的发梢），贴的时候要画到背景上。
        # 先找出人形的"芯"：离人形边缘有一段距离的内部。芯以外、又换过的地方，都算多出来的部分——
        # 边缘往里这一圈也算，因为贴纸和实时画面对得不会分毫不差，不留余量的话接缝处会露出一圈背景
        inside = cv2.distanceTransform((before != BACKGROUND).astype(np.uint8), cv2.DIST_L2, 3)
        core = inside >= work[0] * 0.02
        # 每个像素离得最近的那个"芯"上的点，就是它的根。贴的时候要看根部现在还是不是衣服：
        # 关键帧是举着手生成的话，手放下以后，原来手臂周围多出来的盔甲就不该再画了
        distance, nearest = cv2.distanceTransformWithLabels((~core).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        order = np.zeros(nearest.max() + 1, np.int64)
        order[nearest[core]] = np.arange(core.sum())  # nearest 里的编号 → 这是第几个芯上的点
        core_y, core_x = np.nonzero(core)
        root_x, root_y = core_x[order[nearest]], core_y[order[nearest]]
        sticking_out = replaced & ~core & (distance < work[0] / 8)
        # 根在头发或脸上的算头发，根在衣服、手臂上的算衣服
        hair_out = sticking_out & np.isin(before[root_y, root_x], HAIR + FACE) if self.change_hair else np.zeros_like(sticking_out)
        # 贴纸顶到了画面边上的地方（比如发梢伸出了画面、衣服被画面下沿截断），在边上渐渐淡出，
        # 免得人挪动以后，贴出来的边缘是齐刷刷的一刀
        fade = np.zeros(work[::-1], np.uint8)
        fade[1:-1, 1:-1] = 1
        fade = np.minimum(cv2.distanceTransform(fade, cv2.DIST_L2, 3) / (work[0] * 0.03), 1.0)
        sticking_out = np.dstack([sticking_out & ~hair_out, hair_out]).astype(np.float32) * fade[..., None]

        small = small_size(frame)

        def shrink(mask: np.ndarray) -> np.ndarray:
            return cv2.GaussianBlur(cv2.resize(mask, small, interpolation=cv2.INTER_AREA), (0, 0), 1.0)

        # 根的坐标也换算成缩小版画面里的坐标。坐标不能像蒙版那样取平均，缩小时直接取最近的那个像素的
        roots = np.dstack([root_x, root_y]).astype(np.float32) * (small[0] / work[0])
        roots = cv2.resize(roots, small, interpolation=cv2.INTER_NEAREST)

        outfit_color = main_color(result, replaced & np.isin(after, CLOTHES))
        hair_color = main_color(result, hair_out & (before == BACKGROUND))
        generated = cv2.resize(cv2.cvtColor(result, cv2.COLOR_RGB2BGR), (width, height), interpolation=cv2.INTER_CUBIC)
        return Keyframe(generated, shrink(replaced * fade), shrink(sticking_out), roots, points, outfit_color[::-1], hair_color[::-1])


@dataclass
class Parsed:
    """解析线程的一次结果：某一帧画面里哪里是脸、手脚、头发、衣服。"""

    gray: np.ndarray  # 被解析的那一帧（灰度，比缩小版再小一半），算光流用
    masks: np.ndarray  # 高x宽x4，0~1：四个通道依次是脸、手脚、头发、衣服
    clothes_gray: float  # 衣服的平均亮度，染色时用来保留明暗
    hair_gray: float  # 头发的平均亮度
    flow: np.ndarray | None = None  # 当前画面 → 被解析的那一帧的光流，主线程逐帧更新


class Parser(threading.Thread):
    """解析线程：不停地分辨最新画面里哪里是脸、手脚、头发、衣服。"""

    def __init__(self, segmenter: ClothesSegmenter):
        super().__init__(daemon=True)
        self.segmenter = segmenter
        self.latest: np.ndarray | None = None  # 主线程放进来的最新画面（缩小版，BGR）
        self.result: Parsed | None = None  # 最新的解析结果，主线程从这里取
        self.count = 0
        self.alive = True

    def run(self) -> None:
        done = None
        while self.alive:
            small = self.latest
            if small is None or small is done:
                time.sleep(0.005)
                continue
            started = time.perf_counter()
            labels = self.segmenter.labels(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), side=384)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            face, limbs, hair, clothes = (np.isin(labels, group) for group in (FACE, LIMBS, HAIR, CLOTHES))
            if face.any():
                # 解析模型偶尔会把深色衣服的一小块错认成手臂。皮肤不会比脸暗那么多，太暗的改判成衣服
                too_dark = limbs & (gray < 0.4 * np.median(gray[face]))
                limbs, clothes = limbs & ~too_dark, clothes | too_dark
            masks = cv2.GaussianBlur(np.dstack([face, limbs, hair, clothes]).astype(np.float32), (0, 0), 1.0)
            clothes_gray = float(np.median(gray[clothes])) if clothes.any() else 128.0
            hair_gray = float(np.median(gray[hair])) if hair.any() else 128.0
            tiny = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
            self.result, done = Parsed(tiny, masks, clothes_gray, hair_gray), small
            self.count += 1
            time.sleep(max(PARSE_INTERVAL - (time.perf_counter() - started), 0.0))


class Compositor:
    """主线程用：把关键帧里的新衣服、新头发贴到当前画面上。"""

    def __init__(self, change_hair: bool):
        self.change_hair = change_hair
        self.faces = FaceFinder()
        self.flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.small: np.ndarray | None = None  # 当前画面的缩小版
        self.found: np.ndarray | None = None  # 当前画面里人脸 5 个点的位置（原画面坐标），没找到是 None
        self.points: np.ndarray | None = None  # 同上，但和前几帧平均过，不抖
        self.missing = 0  # 已经连续多少帧没找到脸
        self.parsed: Parsed | None = None  # 正在用的解析结果
        self.live: np.ndarray | None = None  # 当前画面的四张蒙版（缩小版，高x宽x4）：脸、手脚、头发、衣服
        self.grid: tuple[np.ndarray, np.ndarray] | None = None  # 每个像素自己的坐标（缩小版）

    def new_frame(self, frame: np.ndarray, parsed: Parsed | None) -> None:
        """每一帧先调用一次：找到人脸，并把解析线程的结果对到当前画面上。"""
        self.small = cv2.resize(frame, small_size(frame), interpolation=cv2.INTER_AREA)
        height, width = self.small.shape[:2]
        if self.grid is None or self.grid[0].shape != (height, width):
            self.grid = pixel_grid(width, height)

        found = self.faces.find(self.small)
        self.found = None if found is None else found * (frame.shape[1] / width)
        if self.found is None:
            self.missing += 1
        else:
            # 检测出来的位置每一帧都会抖一点点，直接用的话贴纸会跟着抖。
            # 所以和之前的位置做平均：动得越慢平均得越多，动得快就直接跟上
            moved = np.abs(self.found - self.points).max() if self.points is not None and self.missing == 0 else STEADY
            keep = float(np.clip(1.0 - moved / STEADY, 0.0, 0.8))
            self.points = self.found if keep == 0.0 else self.points * keep + self.found * (1.0 - keep)
            self.missing = 0

        # 解析结果是几帧之前的画面的。算出当前画面到那一帧的光流，把结果挪到现在的位置上
        self.parsed, self.live = parsed, None
        if parsed is not None:
            # 光流在再小一半的图上算就够了，快得多
            gray = cv2.cvtColor(cv2.resize(self.small, (width // 2, height // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            parsed.flow = self.flow_engine.calc(gray, parsed.gray, parsed.flow)  # 拿上一帧的结果当初值
            # 光流是在小一半的图上算的：放大回来，位移的数值也要乘 2
            flow_x, flow_y = cv2.split(cv2.resize(parsed.flow, (width, height), interpolation=cv2.INTER_LINEAR))
            lookup = self.grid[0] + flow_x * 2.0, self.grid[1] + flow_y * 2.0
            self.live = cv2.remap(parsed.masks, *lookup, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def transforms(self, key: Keyframe) -> tuple[np.ndarray, np.ndarray]:
        """关键帧里的位置 → 当前画面里的位置。返回两个 2x3 矩阵：头发用的和衣服用的。"""
        then, now = key.points, self.points
        # 头发跟着头走：平移、缩放、旋转都要。对 5 个点做最小二乘拟合
        a, b = then - then.mean(axis=0), now - now.mean(axis=0)
        cos = (a * b).sum() / (a * a).sum()
        sin = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / (a * a).sum()
        turn = np.float32([[cos, -sin], [sin, cos]])
        head = np.hstack([turn, (now.mean(axis=0) - turn @ then.mean(axis=0))[:, None]])

        # 衣服跟着身体走：只平移和缩放，不旋转（歪头的时候身体并没有跟着歪）。
        # 身体的位置用"脖子根"代表：从两眼中点出发，顺着脸的方向往下走一段
        def measure(points):
            eyes, mouth = points[:2].mean(axis=0), points[3:].mean(axis=0)
            return eyes, mouth - eyes, np.linalg.norm(points[0] - points[1]), np.linalg.norm(mouth - eyes)

        eyes_then, down_then, wide_then, tall_then = measure(then)
        eyes_now, down_now, wide_now, tall_now = measure(now)
        # 人离镜头的远近：转头时两眼的间距会变小，低头时眼到嘴的距离会变小，取变化小的那个才不受影响
        scale = max(wide_now / wide_then, tall_now / tall_then)
        neck_then = eyes_then + down_then * NECK
        neck_now = eyes_now + down_now / tall_now * (tall_then * scale * NECK)
        body = np.float32([[scale, 0, neck_now[0] - scale * neck_then[0]], [0, scale, neck_now[1] - scale * neck_then[1]]])
        return head.astype(np.float32), body

    def render(self, frame: np.ndarray, key: Keyframe) -> np.ndarray:
        """返回贴好衣服的画面。还没有解析结果、或者有一阵子没找到脸时，原样返回。"""
        if self.live is None or self.points is None or self.missing > 15:
            return frame
        height, width = self.small.shape[:2]
        shrink = width / frame.shape[1]
        face, limbs, hair, clothes = cv2.split(self.live)
        forehead, core, near_head = cv2.split(face_zones(self.points * shrink, (width, height)))
        # 解析模型偶尔会认错，加两道保险。
        # 一、脸中间这一块（眉毛到下巴的椭圆）一定是脸，不管它被认成了什么
        face, hair, clothes = np.maximum(face, core), hair * (1.0 - core), clothes * (1.0 - core)
        # 二、头发只可能在头附近，远处被认成头发的东西（比如深色的椅背）不算
        hair = hair * near_head
        background = np.clip(1.0 - face - limbs - clothes - hair, 0.0, 1.0)
        head, body = self.transforms(key)

        def moved(mask: np.ndarray, matrix: np.ndarray, flags: int = cv2.INTER_LINEAR) -> np.ndarray:
            """关键帧里的一张蒙版，按 matrix 挪到当前画面里的位置上。"""
            return cv2.warpAffine(mask, matrix, (width, height), flags=flags)

        output = frame.copy()
        # 先贴衣服。同一个变换，换算到缩小版的画面上
        move = body.copy()
        move[:, 2] *= shrink
        replaced = moved(key.replaced, move)
        # 多出来的部分（比如护肩），只有它的根现在还是衣服才画：关键帧是举着手生成的话，手放下以后，
        # 原来手臂周围多出来的盔甲就不该再画了。根在关键帧里的位置也要经过同一个变换，才是它现在的位置
        root_x, root_y = cv2.split(moved(key.roots, move, cv2.INTER_NEAREST))
        root_x, root_y = root_x * move[0, 0] + root_y * move[0, 1] + move[0, 2], root_x * move[1, 0] + root_y * move[1, 1] + move[1, 2]
        rooted = cv2.remap(clothes, root_x, root_y, cv2.INTER_LINEAR)
        # 用生成画面的地方：实时画面里是衣服、关键帧里也换过的地方，加上多出来、要画到背景上的部分
        paste = clothes * replaced + background * moved(key.sticking_out, move)[..., 0] * rooted
        # 实时画面里是衣服、但关键帧里对应的位置没有东西可贴（比如抬起来的袖子）：先染成新衣服的颜色
        dye = clothes * (1.0 - replaced)
        self.paste(output, frame, key.generated, body, paste, dye, key.outfit_color, self.parsed.clothes_gray)

        if self.change_hair:  # 再贴头发，头发在衣服上面
            move = head.copy()
            move[:, 2] *= shrink
            replaced = moved(key.replaced, move)
            # 眉毛以上的脸（额头）也跟着头发一起换，这样原来的刘海才盖得住
            paste = (hair + face * forehead) * replaced + background * moved(key.sticking_out, move)[..., 1]
            dye = hair * (1.0 - replaced)
            self.paste(output, frame, key.generated, head, paste, dye, key.hair_color, self.parsed.hair_gray)
        return output

    def paste(self, output: np.ndarray, frame: np.ndarray, generated: np.ndarray, matrix: np.ndarray,
              paste: np.ndarray, dye: np.ndarray, color: np.ndarray, gray: float) -> None:
        """把 generated 按 matrix 变换后贴进 output。paste / dye 是缩小版的权重图，只处理它们不为零的那个矩形。"""
        left, top, box_width, box_height = cv2.boundingRect(((paste + dye) > 0.004).astype(np.uint8))
        if box_width == 0:
            return
        scale_x, scale_y = frame.shape[1] / paste.shape[1], frame.shape[0] / paste.shape[0]
        x0, x1 = int(left * scale_x), min(int(np.ceil((left + box_width) * scale_x)), frame.shape[1])
        y0, y1 = int(top * scale_y), min(int(np.ceil((top + box_height) * scale_y)), frame.shape[0])
        size = (x1 - x0, y1 - y0)
        box = (slice(top, top + box_height), slice(left, left + box_width))

        shifted = matrix.copy()
        shifted[:, 2] -= (x0, y0)  # 只算这个矩形，坐标原点挪到矩形的左上角
        sticker = cv2.warpAffine(generated, shifted, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        def enlarge(weights: np.ndarray) -> np.ndarray:
            return cv2.resize(weights[box], size, interpolation=cv2.INTER_LINEAR)

        region = cv2.blendLinear(sticker, np.ascontiguousarray(output[y0:y1, x0:x1]), enlarge(paste), enlarge(1.0 - paste))
        if dye[box].max() > 0.02:
            # 染色：颜色换成新衣服的代表色，明暗照着实时画面来（比衣服的平均亮度亮的地方就亮一点）。
            # 先列一张表——每一级亮度染出来是什么颜色——再让每个像素按自己的亮度去查表，比逐个像素算快得多
            shades = np.clip((np.arange(256, dtype=np.float32) - gray) * (1.6 / 255.0) + 0.85, 0.35, 1.4)
            table = np.clip(shades[:, None] * color[None, :], 0, 255).astype(np.uint8).reshape(256, 1, 3)
            brightness = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            dyed = cv2.LUT(cv2.cvtColor(brightness, cv2.COLOR_GRAY2BGR), table)
            region = cv2.blendLinear(dyed, region, enlarge(dye), enlarge(1.0 - dye))
        output[y0:y1, x0:x1] = region


def draw_text(img: np.ndarray, lines: list[str]) -> None:
    """在左上角画几行带黑色描边的白字（OpenCV 自带字体不支持中文，所以界面文字用英文）。"""
    for i, text in enumerate(lines):
        org = (16, 40 + 34 * i)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="实时换衣服：摄像头画面里的人实时换成另一身衣服，默认换成深色西装")
    parser.add_argument("--camera", default="0", help="摄像头编号（默认 0），也可以填视频文件路径来模拟摄像头")
    parser.add_argument("--outfit", default="suit", help=f"换成什么衣服：预设名（{' / '.join(so.OUTFITS)}），或者直接写一段描述")
    parser.add_argument("--garment", type=Path, help="衣服的参考图片。给了它就照着这件衣服换，--outfit 不再起作用")
    parser.add_argument("--hair", help=f"把发型也换掉：预设名（{' / '.join(so.HAIRS)}），或者直接写一段描述。不给就不动头发")
    parser.add_argument("--steps", type=int, default=4, help="每张关键帧的生成步数（默认 4）。改成 2 或 3 换得更勤，衣服的细节会少一些")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--record", type=Path, help="把窗口里看到的画面录成视频存到这个路径（不带声音）")
    parser.add_argument("--benchmark", type=int, default=0, metavar="N", help="不开窗口，处理 N 帧后打印统计")
    args = parser.parse_args()

    if args.garment is not None and not args.garment.exists():
        sys.exit(f"找不到文件：{args.garment}")
    outfit, hair = so.resolve(args.outfit, args.hair, args.garment)

    print("加载模型……")
    so.download_model()
    # 文字要在加载主模型之前编码好：文本编码器和主模型不能同时放在显存里
    embeds = so.encode_prompt(so.edit_prompt(outfit, hair, with_reference=True))
    garment_embeds = so.encode_prompt(so.GARMENT_IMAGE_PROMPT.format(outfit=outfit)) if args.garment is None else None
    pipe = so.load_editor()
    pipe.set_progress_bar_config(disable=True)  # 后台会不停地生成，不显示每一次的进度条
    garment = so.load_image(args.garment) if args.garment is not None else so.make_garment_image(pipe, garment_embeds, args.seed)
    garment.thumbnail((448, 448))  # 参考图不用大，缩小后生成更快

    is_file = not args.camera.isdigit()
    cap = cv2.VideoCapture(args.camera) if is_file else so.open_camera(int(args.camera))
    source_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else 30.0
    segmenter = ClothesSegmenter()
    stylist = Stylist(pipe, embeds, garment, segmenter, hair is not None, args.steps, args.seed)
    reader = Parser(segmenter)
    compositor = Compositor(hair is not None)
    stylist.start()
    reader.start()
    print("开始。第一张关键帧生成好之前，显示的是原画面。")

    outfit_on = True
    current: Keyframe | None = None  # 正在用的关键帧
    previous: Keyframe | None = None  # 上一张。新的一张淡入期间，两张叠着用
    switched = 0.0  # 换上 current 的时刻
    recorder = None
    record_started = 0.0
    recorded = 0  # 已经写进录像的帧数
    frames = 0
    composite_ms: list[float] = []
    started = last = time.perf_counter()
    fps = 0.0
    window_opened = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not is_file:
                    print("读不到画面，摄像头可能已断开")
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 视频播完，回到开头
                continue
            if not (stylist.is_alive() and reader.is_alive()):
                print("后台线程出错停止了，错误信息见上方。最常见的原因是显存不够。")
                break

            tick = time.perf_counter()
            compositor.new_frame(frame, reader.result)
            reader.latest = compositor.small
            if compositor.found is not None:  # 画面里有脸才拿去生成：贴的时候要靠人脸定位
                stylist.latest = (frame, compositor.found)
            if stylist.keyframe is not current:  # 后台又生成好了一张
                previous, current, switched = current, stylist.keyframe, tick
            view = frame
            if current is not None and outfit_on:
                view = compositor.render(frame, current)
                fade = (tick - switched) / FADE_SECONDS
                if fade < 1.0:  # 淡入：从上一张关键帧的效果（第一张则是从原画面）过渡过来
                    before = compositor.render(frame, previous) if previous is not None else frame
                    view = cv2.addWeighted(view, fade, before, 1.0 - fade, 0.0)
                else:
                    previous = None
            composite_ms.append((time.perf_counter() - tick) * 1e3)
            frames += 1

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / (now - last) if fps else 1.0 / (now - last)
            last = now

            if args.record is not None:
                if recorder is None:
                    args.record.parent.mkdir(parents=True, exist_ok=True)
                    recorder = video_io.open_encoder(args.record, frame.shape[1], frame.shape[0], video_io.frame_rate(source_fps))
                    record_started = now
                # 按时钟决定这一帧写几次（处理得慢就重复写，快就跳过），录出来的视频才是正常速度
                due = int((now - record_started) * source_fps) + 1
                for _ in range(due - recorded):
                    recorder.stdin.write(view.tobytes())
                recorded = max(recorded, due)

            if args.benchmark:
                if frames >= args.benchmark:
                    break
            else:
                if not window_opened:
                    so.open_window(WINDOW, frame.shape[1], frame.shape[0])
                    window_opened = True
                # 文字画在副本上，截图保存的是不带文字的 view。摄像头画面像照镜子一样镜像显示
                shown = view.copy() if is_file else cv2.flip(view, 1)
                if compositor.missing > 15:
                    state = "no face found - the outfit needs a visible face"
                elif current is None:
                    state = "generating the first one..."
                else:
                    state = f"keyframe #{stylist.count}, {stylist.seconds:.1f} s each"
                draw_text(shown, [f"{fps:4.1f} FPS | {state}", f"[s] outfit {'ON' if outfit_on else 'OFF'}   [space] snapshot   [q] quit"])
                cv2.imshow(WINDOW, shown)
                pressed = cv2.waitKey(1) & 0xFF
                if pressed in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if pressed == ord("s"):
                    outfit_on = not outfit_on
                elif pressed == ord(" "):
                    path = Path(__file__).parent / "snapshots" / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    path.parent.mkdir(exist_ok=True)
                    cv2.imencode(".jpg", view)[1].tofile(str(path))
                    print(f"截图已保存：{path}")

            if is_file:  # 按视频本身的帧率播放
                time.sleep(max(1.0 / source_fps - (time.perf_counter() - tick), 0.0))
    finally:
        elapsed = time.perf_counter() - started
        cap.release()
        cv2.destroyAllWindows()
        if recorder is not None:
            recorder.stdin.close()
            recorder.wait()
        reader.alive = False
        reader.join(timeout=5)
        stylist.stop()

    print(
        f"共 {frames} 帧，用时 {elapsed:.0f} 秒，平均 {frames / elapsed:.1f} 帧/秒；每帧处理 {np.mean(composite_ms):.1f} ms；"
        f"每秒解析 {reader.count / elapsed:.1f} 次；生成了 {stylist.count} 张关键帧，最近一张用时 {stylist.seconds:.1f} 秒"
    )


if __name__ == "__main__":
    main()
