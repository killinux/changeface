"""检查 GB10 上的运行环境，不加载大模型，几十秒就能跑完。

    python wan_animate/check_env.py

逐项打印 [好] / [注意] / [缺]。有 [缺] 的项时服务启动不了，退出码为 1。
"""
from __future__ import annotations

import importlib
import importlib.util
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

WAN_COMMIT = "1ea34ff48f87168174e12956e200b1d908b1c5ff"
problems = 0


def report(level: str, text: str) -> None:
    global problems
    problems += level == "缺"
    print(f"[{level}] {text}")


def check_torch() -> None:
    try:
        import torch
    except ImportError:
        report("缺", "没装 PyTorch。运行 bash wan_animate/setup_gb10.sh")
        return
    report("好", f"PyTorch {torch.__version__}（CUDA {torch.version.cuda}）")
    if not torch.cuda.is_available():
        report("缺", "PyTorch 找不到显卡：装的可能是不带 CUDA 的版本，见 README")
        return
    name, capability = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    free, total = torch.cuda.mem_get_info()
    report("好", f"显卡 {name}，计算能力 {capability[0]}.{capability[1]}，可用内存 {free / 2**30:.0f} / {total / 2**30:.0f} GB")
    if total < 75 * 2**30:
        report("注意", "可用内存不到 75 GB：14B 模型加上运行时大约要 60~80 GB，可能放不下")

    import torch.nn.functional as F

    q = torch.randn(1, 40, 8192, 128, device="cuda", dtype=torch.bfloat16)
    F.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(5):
        F.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
    attn = 5 * 4 * 8192**2 * 5120 / (time.perf_counter() - started) / 1e12
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    a @ a
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(5):
        a @ a
    torch.cuda.synchronize()
    mm = 5 * 2 * 8192**3 / (time.perf_counter() - started) / 1e12
    report("好", f"半精度实测：矩阵乘法 {mm:.0f} TFLOPS，注意力（PyTorch 自带）{attn:.0f} TFLOPS")


def check_packages() -> None:
    from engine import use_sam2_source

    use_sam2_source()  # SAM-2 不是 pip 装的，是 setup_gb10.sh 下载到 wan_animate/sam2 的源码
    for module, why in [
        ("diffusers", "万相的模型代码"),
        ("transformers", "文本编码器的分词器"),
        ("peft", "重新打光的 LoRA"),
        ("onnxruntime", "人体检测和姿态估计"),
        ("onnx2torch", "把人体检测和姿态估计的模型转到显卡上跑"),
        ("sam2", "人物分割"),
        ("sam2_configs", "人物分割的模型配置"),
        ("moviepy", "预处理写视频"),
        ("fastapi", "网页服务"),
        ("uvicorn", "网页服务"),
        ("multipart", "网页上传（python-multipart）"),
        ("huggingface_hub", "下载模型"),
    ]:
        try:
            mod = importlib.import_module(module)
            report("好", f"{module} {getattr(mod, '__version__', '')}：{why}")
        except Exception as e:  # noqa: BLE001
            report("缺", f"{module}（{why}）：{type(e).__name__}: {e}")
    try:
        import onnxruntime

        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            report("好", "onnxruntime 能用显卡")
        else:
            report("注意", "onnxruntime 只有 CPU 版（ARM 上没有 GPU 版）：人体检测和姿态估计会转成 PyTorch 在显卡上跑")
    except ImportError:
        pass
    try:
        import flash_attn  # noqa: F401

        report("好", "装了 flash-attn")
    except ImportError:
        report("注意", "没装 flash-attn：会自动改用 PyTorch 自带的注意力（GB10 上一般不装它）")
    except Exception as e:  # noqa: BLE001
        report("缺", f"flash-attn 装了但加载失败（{type(e).__name__}: {e}）。卸载它：uv pip uninstall flash-attn")
    try:
        import decord  # noqa: F401

        report("好", "装了 decord")
    except ImportError:
        report("注意", "没装 decord（没有 ARM 版）：会用 OpenCV 读视频")
    if importlib.util.find_spec("sam2") is not None:
        try:
            from sam2 import _C  # noqa: F401

            report("好", "SAM-2 的 CUDA 扩展已编译")
        except ImportError:
            report("注意", "SAM-2 没有编译 CUDA 扩展：填补蒙版小洞会改用 OpenCV（正常情况）")


def check_tools() -> None:
    try:
        import media

        report("好", f"ffmpeg：{media.ffmpeg_exe()}")
    except Exception as e:  # noqa: BLE001
        report("缺", str(e))


def check_wan(wan_dir: Path) -> None:
    if not (wan_dir / "wan" / "animate.py").exists():
        report("缺", f"没有万相源码 {wan_dir}。运行 bash wan_animate/setup_gb10.sh")
        return
    if (wan_dir / ".git").exists() and shutil.which("git"):
        head = subprocess.run(["git", "-C", str(wan_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != WAN_COMMIT:
            report("注意", f"万相源码的版本是 {head[:10]}，不是测试过的 {WAN_COMMIT[:10]}")
    try:
        import compat

        compat.install_decord_shim()
        compat.import_wan_animate(wan_dir)
        patched = compat.use_sdpa_without_flash_attn()
        sys.path.insert(0, str(compat.preprocess_dir(wan_dir)))
        importlib.import_module("process_pipepline")
        report("好", "万相的 Animate 代码和预处理代码都能导入" + ("（注意力已换成 PyTorch 自带的实现）" if patched else ""))
    except Exception as e:  # noqa: BLE001
        report("缺", f"导入万相代码失败：{type(e).__name__}: {e}")


def check_models(ckpt_dir: Path) -> None:
    from engine import missing_files

    missing = missing_files(ckpt_dir)
    if missing:
        report("缺", f"模型目录 {ckpt_dir} 里缺少 {len(missing)} 项：{', '.join(missing[:5])}{' ……' if len(missing) > 5 else ''}")
    else:
        size = sum(f.stat().st_size for f in ckpt_dir.rglob("*") if f.is_file() and ".cache" not in f.parts)
        report("好", f"模型文件齐全：{ckpt_dir}，{size / 1e9:.0f} GB")


def main() -> None:
    print(f"Python {platform.python_version()}，{platform.machine()}，{platform.platform()}")
    check_torch()
    check_packages()
    check_tools()
    check_wan(HERE / "Wan2.2")
    check_models(ROOT / "models" / "Wan2.2-Animate-14B")
    reference = ROOT / "faces" / "刘德华.jpg"
    if reference.exists():
        report("好", f"默认参考照片：{reference}")
    else:
        report("注意", f"没有默认参考照片 {reference}。faces/ 不在 git 里，要从别的电脑拷过来，或者在网页上传")
    print("\n全部通过" if problems == 0 else f"\n有 {problems} 项缺失，先解决它们")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
