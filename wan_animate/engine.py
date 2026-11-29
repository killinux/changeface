"""Wan2.2-Animate 的人物替换：预处理（姿态、人脸、人物蒙版）和生成。

AnimateEngine 是真正的模型，启动时加载一次（要读约 50 GB 权重，几分钟），之后每个任务直接用。
MockEngine 不加载任何模型，只模拟进度、把原画面调个色当作结果，用来在没有大显卡的机器上测网页和任务流程。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

import compat
import media

# 预处理和生成用的画面面积（宽 x 高）。实际宽高按输入视频的比例算，面积和这里一样，边长取 16 的倍数
RESOLUTIONS = {"360p": (640, 360), "480p": (832, 480), "720p": (1280, 720)}
CLIP_LEN = 77  # 每段生成 77 帧（30 帧/秒下约 2.6 秒）。官方默认值，必须是 4n+1
REFERT_NUM = 1  # 相邻两段重叠的帧数，用来衔接。官方推荐 1 或 5

# 预处理要用到的模型文件，相对于模型目录
PREPROCESS_FILES = {
    "det": "process_checkpoint/det/yolov10m.onnx",
    "pose2d": "process_checkpoint/pose2d/vitpose_h_wholebody.onnx",
    "sam2": "process_checkpoint/sam2/sam2_hiera_large.pt",
}
# 生成要用到的模型文件
GENERATE_FILES = [
    "config.json",
    "diffusion_pytorch_model.safetensors.index.json",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
    "Wan2.1_VAE.pth",
    "relighting_lora.ckpt",
    "google/umt5-xxl",
    "xlm-roberta-large",
]


def segment_count(frames: int) -> int:
    """frames 帧的视频要分几段生成。和 wan/animate.py 里的分段方式一致：不满一段的也按一整段算。"""
    stride = CLIP_LEN - REFERT_NUM
    rest = (frames - REFERT_NUM) % stride
    padded = frames + (0 if rest == 0 else stride - rest)
    return max(1, (padded - REFERT_NUM) // stride)


class Progress(Protocol):
    def segment(self, steps: int) -> None: ...  # 开始生成新的一段
    def step(self, done: int, steps: int) -> None: ...  # 这一段算完了第 done 步。要取消任务时在这里抛异常


def missing_files(ckpt_dir: Path) -> list[str]:
    return [name for name in [*PREPROCESS_FILES.values(), *GENERATE_FILES] if not (ckpt_dir / name).exists()]


SAM2_DIR = Path(__file__).resolve().parent / "sam2"  # SAM-2 的源码，setup_gb10.sh 下载到这里


def use_sam2_source(sam2_dir: Path = SAM2_DIR) -> None:
    """让 `import sam2` 能找到 SAM-2 的源码目录（不安装它，免得编译 CUDA 扩展，见 compat.py）。"""
    if (sam2_dir / "sam2" / "__init__.py").exists() and str(sam2_dir) not in sys.path:
        sys.path.insert(0, str(sam2_dir))


class AnimateEngine:
    mock = False

    def __init__(self, wan_dir: Path, ckpt_dir: Path, relighting: bool = True):
        self.wan_dir, self.ckpt_dir, self.relighting = Path(wan_dir), Path(ckpt_dir), relighting
        self.notes: list[str] = []  # 加载时做了哪些兼容处理，显示在网页上
        self.device_name = ""
        self._progress: Progress | None = None

    def load(self, say: Callable[[str], None]) -> None:
        missing = missing_files(self.ckpt_dir)
        if missing:
            raise FileNotFoundError(f"模型目录 {self.ckpt_dir} 里缺少：{', '.join(missing)}。先运行 wan_animate/setup_gb10.sh 下载模型")

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch 找不到 CUDA 显卡。确认装的是带 cu130 的 PyTorch（见 README）")
        self.device_name = torch.cuda.get_device_name(0)

        if compat.install_decord_shim():
            self.notes.append("没有 decord（它没有 ARM 版），改用 OpenCV 读视频")
        use_sam2_source()
        if compat.install_sam2_extension_shim():
            self.notes.append("SAM-2 没有编译 CUDA 扩展，填补蒙版小洞改用 OpenCV")

        say("加载预处理模型：人体检测、姿态估计、人物分割")
        sys.path.insert(0, str(compat.preprocess_dir(self.wan_dir)))  # 预处理代码的文件之间是用 `from pose2d import ...` 互相导入的
        from process_pipepline import ProcessPipeline  # noqa: E402  文件名就是这么拼的

        import onnxruntime

        files = {key: str(self.ckpt_dir / name) for key, name in PREPROCESS_FILES.items()}
        build = lambda: ProcessPipeline(  # noqa: E731
            det_checkpoint_path=files["det"], pose2d_checkpoint_path=files["pose2d"], sam_checkpoint_path=files["sam2"], flux_kontext_path=None
        )
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            self.preprocessor = build()
        else:
            # GB10 上的 onnxruntime 只有 CPU 版，姿态估计每帧要好几秒。把两个 ONNX 模型转成 PyTorch 放到显卡上跑
            pose2d = sys.modules["pose2d"]
            compat.run_pose_models_on_gpu(pose2d)
            try:
                self.preprocessor = build()
                self.notes.append("onnxruntime 没有 GPU 版，人体检测和姿态估计转成 PyTorch 在显卡上运行")
            except Exception as e:  # noqa: BLE001
                pose2d.onnxruntime = onnxruntime
                self.preprocessor = build()
                self.notes.append(f"人体检测和姿态估计转成 PyTorch 失败（{type(e).__name__}），改在 CPU 上运行，预处理会很慢")

        say("导入万相代码")
        animate_module, self.config = compat.import_wan_animate(self.wan_dir)
        if compat.use_sdpa_without_flash_attn():
            self.notes.append("没装 flash-attn，注意力改用 PyTorch 自带的实现")
        compat.hook_sampling_progress(animate_module, self._on_segment, self._on_step)

        say("加载 Wan2.2-Animate-14B：约 50 GB 权重，要几分钟")
        self.model = animate_module.WanAnimate(
            config=self.config, checkpoint_dir=str(self.ckpt_dir), device_id=0, rank=0, use_relighting_lora=self.relighting
        )

    def preprocess(self, video: Path, reference: Path, out_dir: Path, resolution: str, mask_detail: int, say: Callable[[str], None]) -> None:
        """生成 src_pose / src_face / src_bg / src_mask 四段视频和 src_ref.png，放在 out_dir。

        mask_detail 是人物蒙版的精细程度（官方参数 w_len、h_len）。1 是官方默认：蒙版取人物的外接矩形，
        换上去的人不受原来轮廓的限制，但矩形里的背景都要重新画；数字越大，蒙版越贴合人物轮廓，保留的背景越多。
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        say("检测人体姿态和人脸，分割出画面里的人")
        self.preprocessor(
            video_path=str(video),
            refer_image_path=str(reference),
            output_path=str(out_dir),
            resolution_area=list(RESOLUTIONS[resolution]),
            fps=media.FPS,
            iterations=3,  # 人物蒙版向外扩张的程度，官方默认值
            k=7,
            w_len=mask_detail,
            h_len=mask_detail,
            retarget_flag=False,  # 替换模式下官方不做姿态重定向
            use_flux=False,
            replace_flag=True,
        )

    def generate(self, process_dir: Path, video: Path, steps: int, seed: int, progress: Progress) -> np.ndarray:
        """返回生成的画面：N x H x W x 3 的 RGB uint8。video 参数只有模拟模式用到。"""
        import torch

        self._progress = progress
        try:
            output = self.model.generate(
                src_root_path=str(process_dir),
                replace_flag=True,
                clip_len=CLIP_LEN,
                refert_num=REFERT_NUM,
                shift=self.config.sample_shift,
                sample_solver="dpm++",
                sampling_steps=steps,
                guide_scale=self.config.sample_guide_scale,
                seed=seed,
                offload_model=True,
            )
        finally:
            self._progress = None
            torch.cuda.empty_cache()  # GB10 的显存和内存是同一块，用完就还回去
        # 输出是 C x N x H x W、取值 -1~1 的 RGB
        return ((output.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()

    def _on_segment(self, steps: int) -> None:
        if self._progress is not None:
            self._progress.segment(steps)

    def _on_step(self, done: int, steps: int) -> None:
        import torch

        torch.cuda.synchronize()  # 等这一步真正算完，网页上显示的每步耗时才准
        if self._progress is not None:
            self._progress.step(done, steps)


class MockEngine:
    """模拟引擎：不加载模型，几秒钟就"生成"完。结果是把原画面调成暖色调并标上 MOCK。"""

    mock = True

    def __init__(self, step_seconds: float = 0.2):
        self.notes = ["模拟模式：没有加载模型，结果只是把原画面调了色"]
        self.device_name = "（模拟模式）"
        self.step_seconds = step_seconds

    def load(self, say: Callable[[str], None]) -> None:
        say("模拟模式：不加载模型")
        time.sleep(1.0)

    def preprocess(self, video: Path, reference: Path, out_dir: Path, resolution: str, mask_detail: int, say: Callable[[str], None]) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        say("模拟预处理")
        time.sleep(1.5)

    def generate(self, process_dir: Path, video: Path, steps: int, seed: int, progress: Progress) -> np.ndarray:
        reader = compat.OpenCVVideoReader(video)
        frames = reader.get_batch(range(len(reader))).asnumpy()
        for _ in range(segment_count(len(frames))):
            progress.segment(steps)
            for i in range(steps):
                time.sleep(self.step_seconds)
                progress.step(i + 1, steps)
        out = []
        for frame in frames:
            warm = cv2.addWeighted(frame, 0.75, np.full_like(frame, (255, 170, 80)), 0.25, 0)
            cv2.putText(warm, f"MOCK seed={seed}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
            out.append(warm)
        return np.stack(out)
