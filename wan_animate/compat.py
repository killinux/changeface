"""让万相 Wan2.2 的 Animate 代码在 GB10（ARM CPU + Blackwell 显卡）上跑起来的几处兼容处理。

万相官方代码是在 x86 + NVIDIA 数据中心显卡上写的，在 GB10 上有几处走不通：

1. decord（读视频的库）没有 ARM 版。这里用 OpenCV 实现一个够用的替身。
2. flash-attn 没有 GB10 能用的官方版本，而万相的模型代码直接调用它。没装 flash-attn 时，
   这里把那几处调用换成 PyTorch 自带的 scaled_dot_product_attention，输入输出完全一样。
3. 导入 wan 包时，它的 __init__.py 会连带导入语音驱动视频（s2v）等用不到的模块和一堆依赖。
   这里跳过 __init__.py，只导入 Animate 用到的部分。
4. 万相固定使用的 SAM-2 版本安装时一定要编译一个 CUDA 扩展，只用来求蒙版的连通区域（填补小洞）。
   这里不安装、直接引用 SAM-2 的源码，再用 OpenCV 实现这个扩展的替身，省掉在 GB10 上编译 CUDA 代码。

另外提供一个进度钩子：万相用 tqdm 显示采样进度，这里把它换成回调，网页上才能显示进度。
"""
from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

def _shim_module(name: str) -> types.ModuleType:
    """新建一个替身模块。要带上 __spec__：transformers 等库会用 importlib.util.find_spec 检查某个模块在不在，
    遇到 __spec__ 为 None 的模块会直接报错。"""
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, origin="wan_animate/compat.py")
    return module


# ---------------------------------------------------------------- decord 的替身


class _Frames:
    """decord 的 NDArray 的替身：只有 asnumpy()。"""

    def __init__(self, array: np.ndarray):
        self._array = array

    def asnumpy(self) -> np.ndarray:
        return self._array


class OpenCVVideoReader:
    """decord.VideoReader 的替身，只实现万相用到的几个方法。

    整段视频在构造时一次读进内存：这里处理的都是几秒的视频，720p 下几百 MB。
    帧是 RGB 顺序（和 decord 一样），时间戳按帧号和帧率算（输入视频都先转成了固定 30 帧/秒）。
    """

    def __init__(self, uri, ctx=None, width: int = -1, height: int = -1, num_threads: int = 0, fault_tol: int = -1):
        import cv2

        cap = cv2.VideoCapture(str(uri))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频：{uri}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if width > 0 and height > 0:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(frame)
        cap.release()
        if not frames:
            raise RuntimeError(f"视频里读不到画面：{uri}")
        self._frames = np.stack(frames)
        self._fps = float(fps) if fps and fps > 0 else 30.0

    def __len__(self) -> int:
        return len(self._frames)

    def get_avg_fps(self) -> float:
        return self._fps

    def get_frame_timestamp(self, idx):
        """帧的起止时间（秒）。idx 是一个整数时返回 [起, 止]，是一组整数时返回 N x 2。"""
        index = np.asarray(idx, dtype=np.int64)
        index = np.where(index < 0, index + len(self), index)
        stamps = np.stack([index / self._fps, (index + 1) / self._fps], axis=-1)
        return stamps.astype(np.float32)

    def get_batch(self, indices) -> _Frames:
        index = np.asarray(indices.cpu() if hasattr(indices, "cpu") else indices, dtype=np.int64)
        return _Frames(self._frames[index])

    def __getitem__(self, idx) -> _Frames:
        return _Frames(self._frames[idx])


def install_decord_shim() -> bool:
    """装不上 decord 时（ARM 机器上没有现成的包），注册上面的替身。返回 True 表示用的是替身。可以重复调用。"""
    try:
        import decord

        return bool(getattr(decord, "IS_SHIM", False))
    except ImportError:
        pass
    module = _shim_module("decord")
    module.VideoReader = OpenCVVideoReader
    module.cpu = lambda device_id=0: None
    module.gpu = lambda device_id=0: None
    module.bridge = types.SimpleNamespace(set_bridge=lambda name: None)
    module.IS_SHIM = True
    sys.modules["decord"] = module
    return True


# ---------------------------------------------------------------- SAM-2 的 CUDA 扩展的替身


def _connected_components(mask):
    """sam2._C.get_connected_componnets 的替身（函数名里的拼写错误照抄原名）。

    mask：N x 1 x H x W 的 uint8，非 0 是前景。返回 (labels, counts)：每个前景像素所在连通区域（8 邻接）的编号和面积，
    背景像素都是 0。SAM-2 只用它们判断"是不是前景"和"区域多大"，所以编号的具体值和原版不同也没关系。
    """
    import cv2
    import torch

    array = mask.detach().to("cpu", torch.uint8).numpy()
    labels = np.zeros(array.shape, dtype=np.int32)
    counts = np.zeros(array.shape, dtype=np.int32)
    for i in range(array.shape[0]):
        _, label, stats, _ = cv2.connectedComponentsWithStats(array[i, 0], connectivity=8)
        area = stats[:, cv2.CC_STAT_AREA].astype(np.int32)
        area[0] = 0  # 0 号是背景
        labels[i, 0] = label
        counts[i, 0] = area[label]
    return torch.from_numpy(labels).to(mask.device), torch.from_numpy(counts).to(mask.device)


def install_sam2_extension_shim() -> bool:
    """SAM-2 的 CUDA 扩展（sam2._C）不存在时，注册上面的 OpenCV 版。返回 True 表示用的是替身。可以重复调用。"""
    import sam2

    try:
        from sam2 import _C

        return bool(getattr(_C, "IS_SHIM", False))
    except ImportError:
        pass
    module = _shim_module("sam2._C")
    module.get_connected_componnets = _connected_components
    module.IS_SHIM = True
    sys.modules["sam2._C"] = module
    sam2._C = module
    return True


# ---------------------------------------------------------------- 预处理的 ONNX 模型改在显卡上跑


@dataclass
class _TensorInfo:
    name: str
    shape: list


def _fill_batchnorm_ranks(model) -> None:
    """onnx2torch 要知道 BatchNormalization 输入的维数，才能选 BatchNorm1d / 2d / 3d。

    ViTPose 里 BatchNorm 的输入来自一个 Reshape，它的目标形状是运行时才算出来的，ONNX 的形状推断给不出维数。
    这里补上：输入来自卷积（Conv / ConvTranspose）时，维数等于卷积核的维数；其余情况按图像的 4 维算。
    """
    import onnx

    rank = {v.name: len(v.type.tensor_type.shape.dim) for v in [*model.graph.value_info, *model.graph.input, *model.graph.output]}
    producers = {out: node for node in model.graph.node for out in node.output}
    weights = {t.name: len(t.dims) for t in model.graph.initializer}
    for node in model.graph.node:
        name = node.input[0] if node.op_type == "BatchNormalization" else None
        if name is None or rank.get(name, 0) >= 2:
            continue
        producer = producers.get(name)
        dims = weights.get(producer.input[1], 4) if producer is not None and producer.op_type in ("Conv", "ConvTranspose") else 4
        kept = [v for v in model.graph.value_info if v.name != name]
        model.graph.ClearField("value_info")
        model.graph.value_info.extend(kept)
        model.graph.value_info.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [None] * dims))
        rank[name] = dims


class TorchOnnxSession:
    """onnxruntime.InferenceSession 的替身：用 onnx2torch 把 ONNX 模型转成 PyTorch 模块，在显卡上运行。

    GB10 上的 onnxruntime 只有 CPU 版，万相预处理里的人体检测（YOLOv10）和姿态估计（ViTPose-H）在 CPU 上
    每帧要好几秒。转成 PyTorch 之后在显卡上跑，快几十倍。只实现万相用到的 run / get_inputs / get_outputs / set_providers。
    """

    def __init__(self, path, providers=None, device: str = "cuda", **kwargs):
        import onnx
        import torch
        from onnx2torch import converter

        path = str(path)
        model = onnx.load(path)  # 连同外部权重文件一起读进来
        graph_inputs = {i.name for i in model.graph.initializer}
        shape = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]  # noqa: E731
        self._inputs = [_TensorInfo(v.name, shape(v)) for v in model.graph.input if v.name not in graph_inputs]
        self._outputs = [_TensorInfo(v.name, shape(v)) for v in model.graph.output]
        try:
            model = onnx.shape_inference.infer_shapes(model)
        except Exception:  # noqa: BLE001
            # 超过 2 GB 的模型（ViTPose-H 有 2.5 GB）序列化不了，没法直接做形状推断。改为在一个"轻"的副本上推断：
            # 只读进整数型的小常量（Reshape 的目标形状之类，推断形状要用），大块的浮点权重不读，再把推断结果拷回完整模型
            from onnx.external_data_helper import load_external_data_for_tensor, uses_external_data

            light = onnx.load(path, load_external_data=False)
            for tensor in light.graph.initializer:
                if uses_external_data(tensor) and tensor.data_type in (onnx.TensorProto.INT64, onnx.TensorProto.INT32):
                    load_external_data_for_tensor(tensor, str(Path(path).parent))
                    tensor.data_location = onnx.TensorProto.DEFAULT
                    del tensor.external_data[:]
            light = onnx.shape_inference.infer_shapes(light)
            model.graph.ClearField("value_info")
            model.graph.value_info.extend(light.graph.value_info)
        _fill_batchnorm_ranks(model)
        original = converter.safe_shape_inference
        converter.safe_shape_inference = lambda m, **kw: m  # 上面已经推断过了，别让 onnx2torch 再做一遍（它对大模型会出错）
        try:
            self.module = converter.convert(model).to(device).eval()
        finally:
            converter.safe_shape_inference = original
        self.device = device
        self._torch = torch

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_providers(self):
        return ["TorchCUDA"]

    def set_providers(self, providers=None, provider_options=None):
        pass

    def run(self, output_names, input_feed, run_options=None):
        torch = self._torch
        with torch.inference_mode():
            args = [torch.from_numpy(np.ascontiguousarray(input_feed[i.name])).to(self.device) for i in self._inputs]
            out = self.module(*args)
        out = out if isinstance(out, (list, tuple)) else [out]
        return [o.float().cpu().numpy() for o in out]


def run_pose_models_on_gpu(pose2d_module) -> None:
    """让万相的 pose2d.py 用 TorchOnnxSession 代替 onnxruntime。要在创建 ProcessPipeline 之前调用。"""
    pose2d_module.onnxruntime = types.SimpleNamespace(InferenceSession=TorchOnnxSession)


# ---------------------------------------------------------------- 导入万相，跳过 wan/__init__.py


def import_wan_animate(wan_dir: str | Path):
    """从万相源码目录导入 Animate 部分，返回 (wan.animate 模块, animate-14B 配置)。

    wan/__init__.py 会导入所有任务（文生视频、图生视频、语音驱动视频……）。语音驱动那部分要额外装音频相关的依赖，
    这里用不上。所以先放一个空的 wan 包占位，再按需导入子模块，Python 就不会执行 wan/__init__.py。
    """
    package_dir = Path(wan_dir).resolve() / "wan"
    if not (package_dir / "animate.py").exists():
        raise FileNotFoundError(f"在 {wan_dir} 里找不到万相的源码（wan/animate.py）。先运行 wan_animate/setup_gb10.sh")
    install_decord_shim()  # wan/animate.py 一导入就要 decord
    if "wan" not in sys.modules:
        spec = importlib.machinery.ModuleSpec("wan", None, is_package=True)
        spec.submodule_search_locations = [str(package_dir)]
        sys.modules["wan"] = importlib.util.module_from_spec(spec)
    animate = importlib.import_module("wan.animate")
    config = importlib.import_module("wan.configs.wan_animate_14B").animate_14B
    return animate, config


def preprocess_dir(wan_dir: str | Path) -> Path:
    """万相预处理代码所在的目录。那里的文件互相用 `from pose2d import ...` 这种写法导入，所以要把它加进 sys.path。"""
    return Path(wan_dir).resolve() / "wan" / "modules" / "animate" / "preprocess"


# ---------------------------------------------------------------- 没有 flash-attn 时改用 PyTorch 自带的注意力


def sdpa_flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=None,
    version=None,
):
    """wan.modules.attention.flash_attention 的替身：参数、形状和输出都一样，只是改用 scaled_dot_product_attention。

    q: [B, Lq, N, C]，k/v: [B, Lk, N, C]。k_lens 比 Lk 短的部分是补齐用的，算注意力时屏蔽掉。
    """
    import torch
    import torch.nn.functional as F

    if tuple(window_size) != (-1, -1):
        raise NotImplementedError("PyTorch 自带的注意力不支持滑动窗口；Animate 模型本来也不用它")
    half_dtypes = (torch.float16, torch.bfloat16)
    dtype = dtype or torch.bfloat16
    out_dtype = q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    q, k, v = half(q), half(k), half(v)
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    b, lq, lk = q.size(0), q.size(1), k.size(1)

    mask = None
    if k_lens is not None:
        k_lens = torch.as_tensor(k_lens, device=k.device).reshape(-1)
        if bool((k_lens < lk).any()):
            mask = (torch.arange(lk, device=k.device)[None, :] < k_lens[:, None]).view(b, 1, 1, lk)

    x = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
    ).transpose(1, 2)

    if q_lens is not None:  # q_lens 之后的行是补齐用的；flash-attn 的变长版本不会算它们，这里清零
        q_lens = torch.as_tensor(q_lens, device=q.device).reshape(-1)
        if bool((q_lens < lq).any()):
            x = x * (torch.arange(lq, device=q.device)[None, :] < q_lens[:, None]).view(b, lq, 1, 1).to(x.dtype)
    return x.contiguous().type(out_dtype)


def sdpa_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kwargs):
    """flash_attn.flash_attn_func 的替身（人脸适配模块用到）：输入输出都是 [B, L, N, C]。"""
    import torch.nn.functional as F

    x = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
    )
    return x.transpose(1, 2).contiguous()


def use_sdpa_without_flash_attn() -> bool:
    """装了能用的 flash-attn 就什么都不做，返回 False；否则把万相里所有对它的调用换成上面的替身，返回 True。

    必须在 import_wan_animate 之后调用：万相的模块用 `from ..attention import flash_attention` 导入，
    名字已经绑定在各个模块里，所以要逐个模块替换。
    """
    attention = sys.modules.get("wan.modules.attention")
    if attention is None:
        raise RuntimeError("先调用 import_wan_animate()")
    if attention.FLASH_ATTN_2_AVAILABLE or attention.FLASH_ATTN_3_AVAILABLE:
        return False
    original = attention.flash_attention
    for name, module in list(sys.modules.items()):
        if (name == "wan" or name.startswith("wan.")) and getattr(module, "flash_attention", None) is original:
            module.flash_attention = sdpa_flash_attention
    face_blocks = sys.modules.get("wan.modules.animate.face_blocks")
    if face_blocks is not None and getattr(face_blocks, "flash_attn_func", None) is None:
        face_blocks.flash_attn_func = sdpa_flash_attn_func
    return True


# ---------------------------------------------------------------- 采样进度


def hook_sampling_progress(animate_module, on_segment: Callable[[int], None], on_step: Callable[[int, int], None]) -> None:
    """把 wan.animate 里的 tqdm 换成回调。

    万相每生成一段视频（77 帧）就用 tqdm 包一次采样步骤。替换之后：每段开始时调用 on_segment(总步数)，
    每一步算完调用 on_step(第几步, 总步数)。回调里抛出的异常会中断生成（用来取消任务）。
    """

    def progress(iterable, *args, **kwargs):
        items = list(iterable)
        on_segment(len(items))
        for i, item in enumerate(items):
            yield item
            on_step(i + 1, len(items))

    animate_module.tqdm = progress
