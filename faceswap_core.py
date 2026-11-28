"""换脸核心模块，video_swap 和 realtime_swap 两个示例共用。

每一帧的处理流程：
    1. SCRFD 检测人脸，得到人脸框和 5 个关键点（双眼、鼻尖、两个嘴角）
    2. 用关键点把人脸对齐并裁成 256x256，连同"源脸"的身份向量一起送进换脸模型（HyperSwap）
    3. （可选）GFPGAN 把换好的脸修复到 512x512，进一步补细节
    4. 用蒙版把结果贴回原画面
    5. 如果原画面里眼睛是闭着的，把原画面的眼部融合回来（换脸模型自己不会闭眼）

只依赖 onnxruntime / opencv / numpy / onnx，不需要安装难编译的 insightface 包。

直接运行本文件可以下载全部模型并自检：
    python faceswap_core.py
"""
from __future__ import annotations

import hashlib
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

# 模型文件：名字 -> (所在的发布批次, 字节数, SHA256)。首次使用时自动下载到 models/ 目录。
MODELS = {
    # 人脸检测（SCRFD-10GF，来自 InsightFace buffalo_l）
    "retinaface_10g.onnx": ("models-3.0.0", 16926877, "808399c3d0b40ed340634ed590ae564a7caa09e5659916923a95d4470b54ff5a"),
    # 身份向量提取（ArcFace R50）
    "arcface_w600k_r50.onnx": ("models-3.0.0", 174388474, "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1"),
    # 换脸，三选一（都不能商用，见 README）：HyperSwap 和 AlphaFace 原生 256，inswapper 原生 128
    "hyperswap_1a_256.onnx": ("models-3.3.0", 402742682, "c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add"),
    "inswapper_128.onnx": ("models-3.0.0", 555303150, "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7"),
    "alphaface_256.onnx": ("models-3.9.0", 555624110, "efcca3ffa1c28b75a007f689b39f7d4716c02810e7fa72d892e175f0b058a2e2"),
    # 人脸修复增强
    "gfpgan_1.4.onnx": ("models-3.0.0", 340299087, "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385"),
    # 人脸解析（给每个像素标注皮肤 / 眉毛 / 眼睛……），用来判断眼睛是睁是闭
    "bisenet_resnet_18.onnx": ("models-3.1.0", 53205356, "2218b6183c26ca5c83303232d682a536c670c13ea9695f716c777d1f244eefe9"),
}
# 下载地址，按顺序尝试：(地址模板, 是否走系统代理)。
# hf-mirror.com 是国内可直连的镜像，走代理反而慢，所以对它绕过代理。
MIRRORS = [
    ("https://hf-mirror.com/facefusion/{release}/resolve/main/{name}", False),
    ("https://github.com/facefusion/facefusion-assets/releases/download/{release}/{name}", True),
    ("https://huggingface.co/facefusion/{release}/resolve/main/{name}", True),
]

# 5 个关键点在对齐后图像里的标准位置（像素坐标）
ARCFACE_112 = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
SWAP_TEMPLATE_128 = ARCFACE_112 + np.float32([8.0, 0.0])  # 换脸模型用的模板：112 模板放在 128 画布上、右移 8 像素
FFHQ_512 = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043], [313.08905, 371.15118]],
    dtype=np.float32,
)

# 新版 onnxruntime-gpu 的 CUDA / cuDNN 来自 pip 安装的 nvidia-* 包，需要先把它们的 DLL 加载进来
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:
        pass


# ---------------------------------------------------------------- 模型下载与加载


def model_path(name: str) -> Path:
    """返回模型文件路径；本地没有就自动下载并校验 SHA256。"""
    release, size, sha256 = MODELS[name]
    path = MODEL_DIR / name
    if path.exists() and path.stat().st_size == size:
        return path

    MODEL_DIR.mkdir(exist_ok=True)
    tmp = path.with_name(name + ".part")
    last_error: Exception | None = None
    for template, use_proxy in MIRRORS:
        url = template.format(release=release, name=name)
        # ProxyHandler() 不带参数 = 使用系统代理设置；传空字典 = 直连
        opener = urllib.request.build_opener(urllib.request.ProxyHandler() if use_proxy else urllib.request.ProxyHandler({}))
        try:
            print(f"下载模型 {name}（{size / 1e6:.0f} MB）← {url}")
            digest = hashlib.sha256()
            done = 0
            with opener.open(url, timeout=30) as resp, open(tmp, "wb") as f:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    print(f"\r  {done / 1e6:.0f} / {size / 1e6:.0f} MB", end="", flush=True)
            print()
            if digest.hexdigest() != sha256:
                raise IOError("SHA256 校验失败，文件可能不完整")
            tmp.replace(path)
            return path
        except Exception as e:  # 换下一个镜像重试
            last_error = e
            print(f"\n  失败：{e}")
    raise RuntimeError(f"模型 {name} 下载失败，请手动下载后放到 {MODEL_DIR}（最后一次错误：{last_error}）")


def create_session(name: str, device: str = "auto") -> ort.InferenceSession:
    """加载 ONNX 模型。device: auto / cuda / dml / cpu。"""
    available = ort.get_available_providers()
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    elif device in ("auto", "dml") and "DmlExecutionProvider" in available:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    options = ort.SessionOptions()
    options.log_severity_level = 3  # 只打印错误
    return ort.InferenceSession(str(model_path(name)), sess_options=options, providers=providers)


# ---------------------------------------------------------------- 图像工具


def read_image(path: str | Path) -> np.ndarray:
    """读图片为 BGR。不用 cv2.imread 是因为它在 Windows 上读不了中文路径。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片：{path}")
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    """写图片，同样兼容中文路径。"""
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img)
    if not ok:
        raise ValueError(f"无法编码图片：{path}")
    buf.tofile(str(path))


def to_blob(img_bgr: np.ndarray, mean: float, std: float) -> np.ndarray:
    """模型输入：HWC/BGR/uint8 → NCHW/RGB/float32，并做 (x - mean) / std 归一化。"""
    return cv2.dnn.blobFromImage(img_bgr, 1.0 / std, mean=(mean, mean, mean), swapRB=True)


def from_blob(out: np.ndarray, mean: float, std: float) -> np.ndarray:
    """模型输出：CHW/RGB/float32 → HWC/BGR/uint8，即 to_blob 的逆操作。"""
    img = cv2.merge((out[2], out[1], out[0]))
    return cv2.addWeighted(img, std, img, 0.0, mean, dtype=cv2.CV_8U)  # x * std + mean，并截断到 0~255


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """最小二乘求相似变换（旋转 + 等比缩放 + 平移，Umeyama 算法），返回 2x3 矩阵。"""
    src, dst = src.astype(np.float64), dst.astype(np.float64)
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:  # 防止解出镜像翻转
        d[1] = -1
    rot = u @ np.diag(d) @ vt
    scale = (s * d).sum() / (src_c**2).sum() * len(src)
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = dst_mean - scale * rot @ src_mean
    return m.astype(np.float32)


def align_face(img: np.ndarray, kps: np.ndarray, template: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """按 5 个关键点把人脸摆正并裁成 size x size。返回 (裁出的人脸, 原图→人脸的 2x3 变换矩阵)。"""
    m = similarity_transform(kps, template)
    crop = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crop, m


def feather_mask(size: int, blur: float = 0.3) -> np.ndarray:
    """边缘渐变到 0 的方形蒙版，贴回原图时用来消除接缝。"""
    blur_px = int(size * 0.5 * blur)
    edge = max(blur_px // 2, 1)
    mask = np.ones((size, size), dtype=np.float32)
    mask[:edge, :] = mask[-edge:, :] = 0
    mask[:, :edge] = mask[:, -edge:] = 0
    return cv2.GaussianBlur(mask, (0, 0), blur_px * 0.25)


def paste_back(frame: np.ndarray, crop: np.ndarray, m: np.ndarray, mask: np.ndarray) -> None:
    """把对齐空间里的人脸 crop 按蒙版贴回 frame（原地修改）。

    只在人脸所在的小矩形里做变换和混合，而不是整张画面；混合用 OpenCV 的 blendLinear
    而不是 numpy 运算。这两点让这一步比直观写法快一个数量级，实时换脸才跑得动。
    """
    h, w = frame.shape[:2]
    size = crop.shape[0]
    inv = cv2.invertAffineTransform(m)
    corners = np.float32([[0, 0], [size, 0], [size, size], [0, size]]) @ inv[:, :2].T + inv[:, 2]
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return
    inv[:, 2] -= (x0, y0)  # 把变换的原点挪到小矩形的左上角
    roi_size = (int(x1 - x0), int(y1 - y0))
    warped = cv2.warpAffine(crop, inv, roi_size, flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(mask, inv, roi_size, flags=cv2.INTER_LINEAR)
    roi = np.ascontiguousarray(frame[y0:y1, x0:x1])
    frame[y0:y1, x0:x1] = cv2.blendLinear(warped, roi, alpha, 1.0 - alpha)  # warped * alpha + roi * (1 - alpha)


# ---------------------------------------------------------------- 四个模型


@dataclass
class Face:
    bbox: np.ndarray  # [x1, y1, x2, y2]
    kps: np.ndarray  # (5, 2)：左眼、右眼、鼻尖、左嘴角、右嘴角
    score: float

    @property
    def area(self) -> float:
        return float((self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1]))


class FaceDetector:
    """SCRFD 人脸检测：输出人脸框和 5 个关键点。"""

    def __init__(self, device: str = "auto", size: int = 640, score_threshold: float = 0.5, nms_threshold: float = 0.4):
        self.session = create_session("retinaface_10g.onnx", device)
        self.input_name = self.session.get_inputs()[0].name
        self.size = size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._centers: dict[int, np.ndarray] = {}

    def _anchor_centers(self, stride: int, rows: int) -> np.ndarray:
        """特征图上每个格子的中心坐标（每个格子有多个 anchor，坐标重复）。"""
        if stride not in self._centers:
            n = self.size // stride
            grid = np.stack(np.mgrid[:n, :n][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self._centers[stride] = np.repeat(grid, rows // (n * n), axis=0)
        return self._centers[stride]

    def detect(self, img: np.ndarray) -> list[Face]:
        """返回检测到的人脸，按面积从大到小排序。"""
        faces = self._detect(img, self.size)
        if not faces:  # 人脸占满整个画面时（大头照、怼脸特写）检测器会漏检，把画面缩小一半再试一次
            faces = self._detect(img, self.size // 2)
        return faces

    def _detect(self, img: np.ndarray, fit: int) -> list[Face]:
        """把图片等比缩放到最长边为 fit 像素，放在模型输入画布的左上角做检测。"""
        h, w = img.shape[:2]
        scale = fit / max(h, w)
        new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)
        canvas = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(img, (new_w, new_h))
        outputs = self.session.run(None, {self.input_name: to_blob(canvas, 127.5, 128.0)})

        # 9 个输出 = 3 个尺度 x（得分 / 框 / 关键点），按最后一维的宽度 1 / 4 / 10 区分
        groups: dict[int, list[np.ndarray]] = {1: [], 4: [], 10: []}
        for out in outputs:
            out = out.reshape(-1, out.shape[-1])
            groups[out.shape[1]].append(out)
        for outs in groups.values():
            outs.sort(key=len, reverse=True)  # 行数多的是小步长（8 → 16 → 32）

        boxes, scores, kpss = [], [], []
        for stride, score, box, kps in zip((8, 16, 32), groups[1], groups[4], groups[10]):
            keep = np.where(score[:, 0] >= self.score_threshold)[0]
            if keep.size == 0:
                continue
            centers = self._anchor_centers(stride, len(score))[keep]
            dist = box[keep] * stride  # 中心点到左、上、右、下四条边的距离
            boxes.append(np.concatenate([centers - dist[:, :2], centers + dist[:, 2:]], axis=1))
            kpss.append(kps[keep].reshape(-1, 5, 2) * stride + centers[:, None, :])
            scores.append(score[keep, 0])
        if not boxes:
            return []

        ratio = np.float32([new_w / w, new_h / h])  # 还原到原图坐标
        boxes = np.concatenate(boxes) / np.tile(ratio, 2)
        kpss = np.concatenate(kpss) / ratio
        scores = np.concatenate(scores)
        keep = cv2.dnn.NMSBoxes(
            [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes.tolist()],
            scores.tolist(),
            self.score_threshold,
            self.nms_threshold,
        )
        faces = [Face(boxes[i], kpss[i], float(scores[i])) for i in np.asarray(keep).reshape(-1)]
        return sorted(faces, key=lambda f: f.area, reverse=True)


class FaceEmbedder:
    """ArcFace：把一张人脸变成 512 维身份向量（"这是谁"的数学表示）。"""

    def __init__(self, device: str = "auto"):
        self.session = create_session("arcface_w600k_r50.onnx", device)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, img: np.ndarray, face: Face) -> np.ndarray:
        """返回模型的原始输出（没有归一化）：向量的方向代表"是谁"，不同换脸模型对长度的要求不一样。"""
        crop, _ = align_face(img, face.kps, ARCFACE_112, 112)
        return self.session.run(None, {self.input_name: to_blob(crop, 127.5, 127.5)})[0].ravel()


# 可选的换脸模型。用法几乎一样，差别都列在这里：
# 模型文件、输入边长、归一化用的均值和标准差、身份向量是否要保持原始长度（否则缩放成单位长度）
SWAPPERS = {
    # FaceFusion 的 HyperSwap：原生 256x256，比 inswapper 清晰得多，速度相同。
    # 它有 1a / 1b / 1c 三个版本，这里用 1a：实测 1b 在 5 个不同源脸上的口型保留都不如 1a
    "hyperswap": {"file": "hyperswap_1a_256.onnx", "size": 256, "mean": 127.5, "std": 127.5, "raw_embedding": False},
    # InsightFace 的 inswapper：原生 128x128，偏糊，但按人脸识别模型的打分，换出来的脸和源脸更接近
    "inswapper": {"file": "inswapper_128.onnx", "size": 128, "mean": 0.0, "std": 255.0, "raw_embedding": False},
    # AlphaFace（2026 年）：原生 256x256。单次推理比前两个慢 3 倍多，做不到流畅的实时，主要用来对比
    "alphaface": {"file": "alphaface_256.onnx", "size": 256, "mean": 0.0, "std": 255.0, "raw_embedding": True},
}


class FaceSwapper:
    """换脸模型：保留目标脸的表情、姿态、光照，把身份换成源脸。"""

    def __init__(self, device: str = "auto", model: str = "hyperswap"):
        config = SWAPPERS[model]
        self.size, self.mean, self.std = config["size"], config["mean"], config["std"]
        self.raw_embedding = config["raw_embedding"]
        self.session = create_session(config["file"], device)
        self.template = SWAP_TEMPLATE_128 * (self.size / 128)
        self.mask = feather_mask(self.size)
        self.emap = None
        if model == "inswapper":
            # inswapper 不直接认 ArcFace 向量，要先乘上模型文件里自带的一个 512x512 映射矩阵（最后一个常量）
            import onnx
            from onnx import numpy_helper

            initializer = onnx.load(str(model_path(config["file"]))).graph.initializer[-1]
            self.emap = numpy_helper.to_array(initializer).astype(np.float32)

    def prepare_source(self, embedding: np.ndarray) -> np.ndarray:
        """源脸的 ArcFace 身份向量 → 这个换脸模型要的"身份"输入。"""
        latent = embedding.reshape(1, -1).astype(np.float32)
        if not self.raw_embedding:
            latent = latent / np.linalg.norm(latent)
        if self.emap is not None:
            latent = latent @ self.emap
            latent /= np.linalg.norm(latent)
        return latent

    def swap(self, frame: np.ndarray, face: Face, latent: np.ndarray, strength: float = 1.0) -> None:
        """把 frame 里的 face 换成源脸（原地修改 frame）。strength 是换脸结果的混合比例。"""
        crop, m = align_face(frame, face.kps, self.template, self.size)
        outputs = self.session.run(None, {"target": to_blob(crop, self.mean, self.std), "source": latent})
        mask = self.mask * strength
        if len(outputs) > 1:
            # HyperSwap 还会输出一张人脸蒙版：脸上接近 1，背景接近 0，挡在脸前面的手、话筒也算背景。
            # 用它来融合，就不会把遮挡物和头发一起"换"掉
            mask = mask * np.clip((outputs[1][0, 0] - 0.3) / 0.5, 0.0, 1.0)
        paste_back(frame, from_blob(outputs[0][0], self.mean, self.std), m, mask)


class FaceEnhancer:
    """GFPGAN v1.4：在 512x512 上修复人脸，让放大后的 128 换脸结果重新变清晰。"""

    def __init__(self, device: str = "auto"):
        self.session = create_session("gfpgan_1.4.onnx", device)
        self.input_name = self.session.get_inputs()[0].name
        self.mask = feather_mask(512)

    def enhance(self, frame: np.ndarray, face: Face, blend: float = 0.8) -> None:
        """修复 frame 里的 face（原地修改）。blend 是修复结果的混合比例，1 最锐但也最容易"磨皮感"。"""
        crop, m = align_face(frame, face.kps, FFHQ_512, 512)
        out = self.session.run(None, {self.input_name: to_blob(crop, 127.5, 127.5)})[0][0]
        paste_back(frame, from_blob(out, 127.5, 127.5), m, self.mask * blend)


class EyeRestorer:
    """修正闭眼。

    换脸模型学不会"闭眼"：目标脸闭着眼时，它仍会画出一双半睁的眼睛。这里的做法是：
    如果原画面里眼睛是闭着的，就把原画面的眼部区域融合回换脸结果（闭上的眼皮本来也看不出是谁）。

    判断睁闭用的是人脸解析模型（BiSeNet，给每个像素标注皮肤 / 眉毛 / 眼睛……）：数一数
    "眼睛"类的像素有多少，睁眼时有几百个，闭眼时接近 0。这比用关键点算眼睛的纵横比可靠——
    后者睁眼和闭眼只差两三成，换个人、换个角度就分不开了。
    """

    L_EYE, R_EYE, GLASSES = 4, 5, 6  # 解析模型的类别编号
    BAND = slice(176, 304, 2)  # 人脸按 FFHQ 模板对齐到 512 后眼睛在 y≈240，只看这一条带；隔行隔列取样省时间

    def __init__(self, device: str = "auto"):
        self.session = create_session("bisenet_resnet_18.onnx", device)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def closure(self, frame: np.ndarray, face: Face) -> tuple[float, float]:
        """返回左、右眼各自的闭合程度：0 = 睁着，1 = 闭上。"""
        crop, _ = align_face(frame, face.kps, FFHQ_512, 512)
        blob = cv2.dnn.blobFromImage(crop, 1 / 57.5, mean=(123.7, 116.3, 103.5), swapRB=True)  # ImageNet 归一化
        logits = self.session.run([self.output_name], {self.input_name: blob})[0][0]
        label = logits[:, self.BAND, ::2].argmax(axis=0)  # (64, 256)，每个像素的类别
        if np.count_nonzero(label == self.GLASSES) > 500:
            return 0.0, 0.0  # 戴眼镜时眼睛会被标成"眼镜"，数不出眼睛像素，这种情况不处理
        eye = (label == self.L_EYE) | (label == self.R_EYE)
        # 左右眼按位置分（左半边 / 右半边），不按类别分——侧脸时模型常把两只眼标成同一类
        areas = np.count_nonzero(eye[:, :128]), np.count_nonzero(eye[:, 128:])
        # 取样后睁眼约 100 个像素以上：少于 15 个算完全闭上，多于 50 个算睁着，中间线性过渡
        return tuple(float(np.clip((50 - area) / 35, 0.0, 1.0)) for area in areas)

    def capture(self, frame: np.ndarray, face: Face) -> tuple | None:
        """换脸之前调用：如果眼睛闭着，记下原画面的眼部区域和融合蒙版；眼睛睁着则返回 None。"""
        weights = self.closure(frame, face)
        if max(weights) <= 0:
            return None
        eyes = face.kps[:2]
        eye_distance = np.linalg.norm(eyes[1] - eyes[0])
        eye_to_mouth = np.linalg.norm((face.kps[3] + face.kps[4]) / 2 - (eyes[0] + eyes[1]) / 2)
        scale = float(max(eye_distance, 0.9 * eye_to_mouth))  # 脸的尺度。侧转时两眼间距会缩短，用眼到嘴的距离兜底
        angle = float(np.degrees(np.arctan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])))

        h, w = frame.shape[:2]
        pad = 0.6 * scale
        x0, y0 = np.maximum(np.floor(eyes.min(axis=0) - pad).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(eyes.max(axis=0) + pad).astype(int), (w, h))
        if x1 <= x0 or y1 <= y0:
            return None
        # 蒙版：每只眼睛一个椭圆（盖住眼睑和睫毛，不碰眉毛），亮度是该眼的闭合程度，边缘羽化
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        axes = (int(0.36 * scale), int(0.19 * scale))
        for (eye_x, eye_y), weight in zip(eyes, weights):
            if weight > 0:
                cv2.ellipse(mask, (int(eye_x - x0), int(eye_y - y0)), axes, angle, 0, 360, weight, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.06 * scale)
        return (x0, y0, x1, y1), frame[y0:y1, x0:x1].copy(), mask

    @staticmethod
    def restore(frame: np.ndarray, patch: tuple) -> None:
        """换脸（和增强）之后调用：把记下的原始眼部融合回 frame。"""
        (x0, y0, x1, y1), original, mask = patch
        roi = np.ascontiguousarray(frame[y0:y1, x0:x1])
        frame[y0:y1, x0:x1] = cv2.blendLinear(original, roi, mask, 1.0 - mask)


# ---------------------------------------------------------------- 组装成完整流程


def swap_strength(face: Face) -> float:
    """根据侧脸程度决定换脸强度（0~1）。

    用"两眼间距 / 眼睛到嘴的距离"衡量朝向：正脸约 0.9，头越往侧面转越小，纯侧面接近 0。
    侧脸超过约 65 度后换脸模型的结果会崩（像在侧脸上贴了一张正脸），所以让强度在
    0.40 → 0.25 之间逐渐降到 0。用渐变而不是一刀切，转头时才不会出现"突然变脸"的跳变。
    """
    eye_distance = np.linalg.norm(face.kps[1] - face.kps[0])
    eye_to_mouth = np.linalg.norm((face.kps[3] + face.kps[4]) / 2 - (face.kps[0] + face.kps[1]) / 2)
    ratio = eye_distance / max(eye_to_mouth, 1e-6)
    return float(np.clip((ratio - 0.25) / 0.15, 0.0, 1.0))


class FaceSwapPipeline:
    """检测 → 换脸 → 增强 → 修正闭眼 的完整流程。"""

    def __init__(self, device: str = "auto", swapper: str = "hyperswap"):
        self.device = device
        self.detector = FaceDetector(device)
        self.embedder = FaceEmbedder(device)
        self._swappers: dict[str, FaceSwapper] = {}
        self.use_swapper(swapper)
        self._enhancer: FaceEnhancer | None = None
        self._eye_restorer: EyeRestorer | None = None

    def use_swapper(self, name: str) -> None:
        """选用换脸模型（hyperswap 或 inswapper），可以随时切换。第一次用到某个模型时才加载它。"""
        if name not in self._swappers:
            self._swappers[name] = FaceSwapper(self.device, name)
        self.swapper_name, self.swapper = name, self._swappers[name]

    @property
    def enhancer(self) -> FaceEnhancer:
        if self._enhancer is None:  # 用到时才加载，不开增强就不占显存
            self._enhancer = FaceEnhancer(self.device)
        return self._enhancer

    @property
    def eye_restorer(self) -> EyeRestorer:
        if self._eye_restorer is None:
            self._eye_restorer = EyeRestorer(self.device)
        return self._eye_restorer

    @property
    def provider(self) -> str:
        """实际在用的推理后端，例如 CUDAExecutionProvider。"""
        return self.swapper.session.get_providers()[0]

    def load_source(self, paths: list[str | Path]) -> np.ndarray:
        """从一张或多张照片提取源脸的身份向量。给多张同一个人的照片会取平均，通常更像、更稳。"""
        embeddings = []
        for path in paths:
            img = read_image(path)
            faces = self.detector.detect(img)
            if not faces:
                raise ValueError(f"照片里没有检测到人脸：{path}")
            embeddings.append(self.embedder.embed(img, faces[0]))  # 取照片里最大的那张脸
        embeddings = np.array(embeddings)
        lengths = np.linalg.norm(embeddings, axis=1)
        direction = (embeddings / lengths[:, None]).mean(axis=0)  # 各自缩放成单位长度再平均，每张照片的分量才一样
        return direction / np.linalg.norm(direction) * lengths.mean()  # 长度恢复成原始向量的平均长度，AlphaFace 需要

    def _find_targets(self, frame: np.ndarray, all_faces: bool) -> list[tuple[Face, float]]:
        """检测人脸，返回要换的脸和各自的换脸强度。"""
        faces = self.detector.detect(frame)
        if not all_faces:
            faces = faces[:1]
        return [(face, strength) for face in faces if (strength := swap_strength(face)) > 0]

    def _render(self, frame: np.ndarray, targets: list, eye_patches: list, source: np.ndarray, enhance: bool) -> tuple[float, float]:
        """用当前的换脸模型处理 frame：换脸 → 增强 → 修正闭眼。返回换脸、增强两步的耗时（秒）。"""
        started = time.perf_counter()
        latent = self.swapper.prepare_source(source)  # 身份向量 → 当前换脸模型要的格式。很快，所以每帧现算，切换模型时不用另外处理
        for face, strength in targets:
            self.swapper.swap(frame, face, latent, strength)
        swapped = time.perf_counter()
        if enhance:
            for face, strength in targets:
                self.enhancer.enhance(frame, face, blend=0.8 * strength)
        enhanced = time.perf_counter()
        for patch in eye_patches:
            if patch is not None:
                EyeRestorer.restore(frame, patch)  # 放在增强之后：GFPGAN 会把闭着的眼睛重新"画"开
        return swapped - started, enhanced - swapped

    def process(
        self, frame: np.ndarray, source: np.ndarray, all_faces: bool = False, enhance: bool = False, fix_eyes: bool = True
    ) -> dict[str, float]:
        """给一帧画面换脸（原地修改 frame）。返回各阶段耗时（毫秒）和换了几张脸。

        all_faces=False 只换画面里最大的那张脸，True 则换掉所有人脸。
        fix_eyes=True 时修正闭眼：原画面里闭着的眼睛，换脸后也保持闭着。
        """
        t0 = time.perf_counter()
        targets = self._find_targets(frame, all_faces)
        t1 = time.perf_counter()
        # 必须在换脸之前看眼睛的状态、留存原始眼部，因为后面几步会直接改写 frame
        eye_patches = [self.eye_restorer.capture(frame, face) for face, _ in targets] if fix_eyes else []
        t2 = time.perf_counter()
        swap_time, enhance_time = self._render(frame, targets, eye_patches, source, enhance)
        t3 = time.perf_counter()
        return {
            "faces": len(targets),
            "detect": (t1 - t0) * 1e3,
            "eyes": (t3 - t1 - swap_time - enhance_time) * 1e3,  # 换脸前的判断 + 换脸后的融合
            "swap": swap_time * 1e3,
            "enhance": enhance_time * 1e3,
        }

    def compare(
        self, frame: np.ndarray, source: np.ndarray, swappers: list[str], all_faces: bool = False, enhance: bool = False, fix_eyes: bool = True
    ) -> tuple[list[tuple[str, np.ndarray, float]], list[Face]]:
        """同一帧画面用多个换脸模型各换一遍，用来并排对比。frame 本身不会被修改。

        检测和眼部判断只做一次，各模型共用。返回 ([(模型名, 结果画面, 换脸耗时毫秒), ...], 被换的人脸)。
        """
        targets = self._find_targets(frame, all_faces)
        eye_patches = [self.eye_restorer.capture(frame, face) for face, _ in targets] if fix_eyes else []
        current = self.swapper_name
        results = []
        for name in swappers:
            self.use_swapper(name)
            output = frame.copy()
            swap_time, _ = self._render(output, targets, eye_patches, source, enhance)
            results.append((name, output, swap_time * 1e3))
        self.use_swapper(current)
        return results, [face for face, _ in targets]


if __name__ == "__main__":
    print(f"onnxruntime {ort.__version__}，可用后端：{ort.get_available_providers()}")
    pipeline = FaceSwapPipeline()
    _ = pipeline.enhancer, pipeline.eye_restorer
    print(f"模型全部就绪，实际使用后端：{pipeline.provider}")
    if pipeline.provider == "CPUExecutionProvider":
        print("注意：当前在用 CPU 推理，速度会很慢。请检查显卡驱动和 onnxruntime-gpu 的安装。")
