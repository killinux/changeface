#!/usr/bin/env bash
# 在 GB10（NVIDIA DGX Spark 一类的机器：ARM CPU + Blackwell 显卡 + CUDA 13）上准备 Wan2.2-Animate 的运行环境。
#
#   bash wan_animate/setup_gb10.sh               # 在仓库根目录运行
#   SKIP_MODELS=1 bash wan_animate/setup_gb10.sh # 先不下载约 58 GB 的模型
#
# 每一步都可以重复运行：做过的会跳过或很快完成，中断后重新运行即可。
# 可以用环境变量调整：
#   TORCH_SPEC       PyTorch 版本，默认 "torch==2.10.0 torchvision==0.25.0"
#   TORCH_INDEX_URL  PyTorch 的下载源，默认官方 cu130 源
#   PIP_INDEX_URL    其他包的下载源，默认清华镜像
#   HF_ENDPOINT      模型的下载源，默认 hf-mirror.com
#   WAN_REPO / SAM2_REPO  万相和 SAM-2 源码的 git 地址（GitHub 慢时可以换成镜像）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
VENV="${VENV:-$ROOT/.venv-animate}"
PY="$VENV/bin/python"
WAN_DIR="$ROOT/wan_animate/Wan2.2"
WAN_REPO="${WAN_REPO:-https://github.com/Wan-Video/Wan2.2.git}"
WAN_COMMIT="1ea34ff48f87168174e12956e200b1d908b1c5ff"   # 2026-09-21，和 compat.py 一起测过的版本
SAM2_DIR="$ROOT/wan_animate/sam2"
SAM2_REPO="${SAM2_REPO:-https://github.com/facebookresearch/sam2.git}"
SAM2_COMMIT="0e78a118995e66bb27d78518c4bd9a3e95b4e266"  # 万相 requirements_animate.txt 里固定的版本（2024-08-01）
TORCH_SPEC="${TORCH_SPEC:-torch==2.10.0 torchvision==0.25.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

step() { printf '\n==== %s\n' "$*"; }

step "1/7 检查机器"
echo "CPU 架构：$(uname -m)（GB10 是 aarch64）"
if ! command -v nvidia-smi >/dev/null; then
  echo "找不到 nvidia-smi：先确认 NVIDIA 驱动装好了"; exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
for tool in git curl; do
  command -v "$tool" >/dev/null || { echo "需要 $tool：sudo apt install $tool"; exit 1; }
done
if ! command -v uv >/dev/null; then
  echo "需要 uv（Python 包管理工具）。安装：curl -LsSf https://astral.sh/uv/install.sh | sh ，然后重新打开终端再运行本脚本"
  exit 1
fi
df -h "$ROOT" | awk 'NR==2 {print "仓库所在磁盘剩余 " $4 "：模型约 58 GB，Python 环境约 10 GB"}'

step "2/7 创建虚拟环境 $VENV（Python 3.12）"
[ -x "$PY" ] || uv venv --python 3.12 "$VENV"

step "3/7 安装 PyTorch（$TORCH_SPEC，cu130）和其他依赖"
# 一条命令一起装：PyTorch 从官方 cu130 源取（版本号带 +cu130，比清华镜像里的同版本优先），其余从 PIP_INDEX_URL 取
# shellcheck disable=SC2086
uv pip install --python "$PY" $TORCH_SPEC -r wan_animate/requirements.txt \
  --index-url "$PIP_INDEX_URL" --extra-index-url "$TORCH_INDEX_URL" --index-strategy unsafe-best-match
"$PY" - <<'EOF'
import torch
print(f"PyTorch {torch.__version__}，CUDA {torch.version.cuda}，显卡可用：{torch.cuda.is_available()}")
if not torch.cuda.is_available() or not torch.version.cuda:
    raise SystemExit("装上的 PyTorch 用不了显卡。检查 TORCH_INDEX_URL 是不是 cu130 的源")
EOF

step "4/7 下载 SAM-2 的源码（人物分割，固定在万相用的版本）"
# 不用 pip 安装：这个版本安装时一定要编译 CUDA 扩展，而它只用来填补蒙版里的小洞，compat.py 用 OpenCV 实现了替身。
# 直接把源码目录登记进虚拟环境（.pth 文件），import sam2 就能找到它
if [ ! -d "$SAM2_DIR/.git" ]; then
  git clone --filter=blob:none --no-checkout "$SAM2_REPO" "$SAM2_DIR"
fi
if [ "$(git -C "$SAM2_DIR" rev-parse HEAD 2>/dev/null || true)" != "$SAM2_COMMIT" ]; then
  git -C "$SAM2_DIR" fetch --quiet origin || true
  git -C "$SAM2_DIR" checkout --quiet "$SAM2_COMMIT"
fi
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$SAM2_DIR" > "$SITE/wan_animate_sam2.pth"
"$PY" -c "import sam2, sam2_configs; print('SAM-2 源码：', sam2.__file__)"

step "5/7 下载万相 Wan2.2 的源码（固定在 ${WAN_COMMIT:0:10}）"
if [ ! -d "$WAN_DIR/.git" ]; then
  git clone --filter=blob:none --no-checkout "$WAN_REPO" "$WAN_DIR"
fi
if [ "$(git -C "$WAN_DIR" rev-parse HEAD 2>/dev/null || true)" != "$WAN_COMMIT" ]; then
  git -C "$WAN_DIR" fetch --quiet origin || true
  git -C "$WAN_DIR" checkout --quiet "$WAN_COMMIT"
fi
echo "源码在 $WAN_DIR"

step "6/7 下载模型（约 58 GB，来自 $HF_ENDPOINT）"
if [ "${SKIP_MODELS:-0}" = "1" ]; then
  echo "跳过（SKIP_MODELS=1）。之后运行：$PY wan_animate/download_models.py"
else
  "$PY" wan_animate/download_models.py
fi

step "7/7 检查环境"
"$PY" wan_animate/check_env.py || true

cat <<EOF

准备好了。启动服务：
  $PY wan_animate/server.py
然后在 Mac 上：
  ssh -N -L 7860:127.0.0.1:7860 $(whoami)@<GB10 的地址>
  浏览器打开 http://localhost:7860
默认参考照片是 faces/刘德华.jpg。faces/ 不在 git 里，要从原来那台电脑拷过来，或者在网页上传。
EOF
