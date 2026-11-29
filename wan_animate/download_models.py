"""下载 Wan2.2-Animate-14B 的模型文件，跳过用不到的重复文件。

    python wan_animate/download_models.py                    # 全部，约 58 GB
    python wan_animate/download_models.py --only-preprocess  # 只要预处理用的三个小模型，约 3.5 GB，可以先测预处理

默认从 hf-mirror.com 下载（国内快）。要直连 Hugging Face：--endpoint https://huggingface.co
系统设置的代理很慢时加 --no-proxy。中断后重新运行会接着下载。
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "Wan-AI/Wan2.2-Animate-14B"

# 仓库里有约 14 GB 用不到的文件：xlm-roberta-large 只用它的分词器，权重是各种格式的重复副本；
# relighting_lora/ 和根目录的 relighting_lora.ckpt 是同一个 LoRA；SAM-2 只用 large 版
SKIP = [
    "xlm-roberta-large/*.bin",
    "xlm-roberta-large/*.safetensors",
    "xlm-roberta-large/*.msgpack",
    "xlm-roberta-large/*.h5",
    "xlm-roberta-large/onnx/*",
    "relighting_lora/*",
    "process_checkpoint/sam2/sam2_hiera_base_plus.pt",
    "process_checkpoint/sam2/sam2_hiera_small.pt",
    "process_checkpoint/sam2/sam2_hiera_tiny.pt",
    "assets/*",
]
PREPROCESS_ONLY = ["process_checkpoint/det/*", "process_checkpoint/pose2d/*", "process_checkpoint/sam2/sam2_hiera_large.pt"]


def main() -> None:
    parser = argparse.ArgumentParser(description="下载 Wan2.2-Animate-14B")
    parser.add_argument("--dir", type=Path, default=ROOT / "models" / "Wan2.2-Animate-14B", help="放到哪个目录")
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"), help="Hugging Face 的地址或镜像")
    parser.add_argument("--only-preprocess", action="store_true", help="只下载预处理用的模型")
    parser.add_argument("--no-proxy", action="store_true", help="不走系统代理")
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint  # 必须在导入 huggingface_hub 之前设置
    if args.no_proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            os.environ.pop(key, None)
    from huggingface_hub import snapshot_download

    print(f"从 {args.endpoint} 下载 {REPO} 到 {args.dir}{'（只下载预处理模型）' if args.only_preprocess else ''}")
    started = time.time()
    snapshot_download(
        REPO,
        local_dir=args.dir,
        allow_patterns=PREPROCESS_ONLY if args.only_preprocess else None,
        ignore_patterns=SKIP,
        max_workers=8,
    )
    size = sum(f.stat().st_size for f in args.dir.rglob("*") if f.is_file() and ".cache" not in f.parts)
    print(f"完成：{args.dir} 共 {size / 1e9:.1f} GB，用时 {(time.time() - started) / 60:.0f} 分钟")


if __name__ == "__main__":
    main()
