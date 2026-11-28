# 安装与使用

这份文档从零开始讲：装环境、下模型、跑两个示例，以及常见问题怎么处理。
项目是什么、原理是什么，见根目录的 [README](../README.md)。

只在 Windows 11 上测试过。下面的命令都是 PowerShell 写法，在项目根目录下执行。

## 一、准备环境

| 需要什么 | 要求 | 怎么确认 |
|---|---|---|
| Python | 3.11 或更高（实测 3.11） | `python --version` |
| 显卡 | NVIDIA 显卡，驱动要比较新（实测驱动 581.95） | `nvidia-smi` |
| ffmpeg | 能在命令行里直接运行。只有视频换脸用到 | `ffmpeg -version` |
| 磁盘空间 | 约 3~4 GB：虚拟环境 2.1 GB，模型 1~2.1 GB | |
| 摄像头 | 只有实时换脸用到 | |

几点说明：

- **不需要安装 CUDA**。依赖里的 `onnxruntime-gpu[cuda,cudnn]` 会把 CUDA 13 和 cuDNN 9 的运行库一起装进虚拟环境。
- **没有 NVIDIA 显卡也能跑**，但很慢，见文末"常见问题"。
- ffmpeg 没装的话，从 <https://ffmpeg.org/download.html> 下载，把它的 `bin` 目录加进系统的 PATH。

## 二、安装

### 1. 获取代码

```powershell
git clone https://github.com/killinux/changeface.git
cd changeface
```

### 2. 创建虚拟环境并安装依赖

用 [uv](https://docs.astral.sh/uv/)（推荐，快）：

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
```

或者用 Python 自带的 venv 和 pip：

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

依赖一共约 2 GB。下载慢的话换成国内镜像，在安装命令后面加上：

```
--index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

如果系统设置了代理、而代理又很慢，装之前可以先在当前窗口里临时取消代理：

```powershell
$env:HTTP_PROXY = ""; $env:HTTPS_PROXY = ""
```

### 3. 下载模型并自检

```powershell
.venv\Scripts\python faceswap_core.py
```

这一步会把默认用到的 5 个模型（约 1 GB）下载到 `models\` 目录，逐个校验 SHA256，然后加载一遍。
看到下面这行就说明装好了：

```
模型全部就绪，实际使用后端：CUDAExecutionProvider
```

如果最后显示的是 `CPUExecutionProvider`，说明没用上显卡，见文末"常见问题"。

不做这一步也可以：模型会在第一次用到时自动下载。

### 模型清单

| 文件 | 作用 | 大小 | 什么时候需要 |
|---|---|---|---|
| `retinaface_10g.onnx` | 检测人脸和关键点 | 17 MB | 总是 |
| `arcface_w600k_r50.onnx` | 从源脸照片提取身份 | 174 MB | 总是 |
| `hyperswap_1a_256.onnx` | 换脸（默认模型） | 403 MB | 默认 |
| `bisenet_resnet_18.onnx` | 判断眼睛睁闭，用于闭眼修正 | 53 MB | 默认 |
| `gfpgan_1.4.onnx` | 清晰度增强 | 340 MB | 开增强时 |
| `inswapper_128.onnx` | 换脸（可选模型） | 555 MB | 选用它或并排对比时 |
| `alphaface_256.onnx` | 换脸（可选模型） | 556 MB | 选用它或并排对比时 |

### 手动下载模型

自动下载失败时，可以用浏览器或下载工具手动下载，放进 `models\` 目录，**文件名不要改**。
地址的格式是：

```
https://hf-mirror.com/facefusion/<批次>/resolve/main/<文件名>
```

| 批次 | 文件 |
|---|---|
| `models-3.0.0` | `retinaface_10g.onnx`、`arcface_w600k_r50.onnx`、`gfpgan_1.4.onnx`、`inswapper_128.onnx` |
| `models-3.1.0` | `bisenet_resnet_18.onnx` |
| `models-3.3.0` | `hyperswap_1a_256.onnx` |
| `models-3.9.0` | `alphaface_256.onnx` |

例如默认换脸模型的地址是
`https://hf-mirror.com/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx`。

程序加载模型前会核对文件大小，大小不对会重新下载。

## 三、准备源脸照片

"源脸"是你想换上去的那张脸。照片质量直接决定换完像不像：

- 用正脸、清晰、光线均匀、五官没有遮挡的照片。又小又糊的侧脸照效果差。
- 照片里有多个人时，取最大的那张脸。
- 可以给多张同一个人的照片，程序会把它们的身份特征取平均，通常更像、更稳。

自己的照片建议放在 `faces\` 目录。这个目录已经加进 `.gitignore`，不会被提交。

## 四、视频换脸

把一个视频里的人脸换成源脸，输出新视频，保留原来的声音。

```powershell
# 用自带的示例素材跑一遍，结果在 video_swap\output.mp4
.venv\Scripts\python video_swap\swap_video.py

# 用自己的照片和视频
.venv\Scripts\python video_swap\swap_video.py --source faces\我.jpg --target 输入.mp4 --output 输出.mp4

# 先只处理前 100 帧，快速看效果
.venv\Scripts\python video_swap\swap_video.py --source faces\我.jpg --target 输入.mp4 --max-frames 100
```

常用选项：

| 选项 | 作用 |
|---|---|
| `--source A.jpg B.jpg` | 给多张源脸照片 |
| `--all-faces` | 换掉画面里所有人脸。默认只换最大的那一张 |
| `--no-enhance` | 关闭清晰度增强，快一倍左右 |
| `--swapper inswapper` | 换一个换脸模型，可选 `hyperswap`（默认）、`inswapper`、`alphaface` |

处理速度参考（RTX 4090 Laptop，1280×534 的视频，默认模型）：开增强约 14 帧/秒，不开增强约 24 帧/秒。

全部选项见 [video_swap/README.md](../video_swap/README.md)。

## 五、实时换脸

把摄像头画面里的人脸实时换成源脸，显示在窗口里。

```powershell
# 打开 0 号摄像头
.venv\Scripts\python realtime_swap\swap_live.py --source faces\我.jpg

# 没有摄像头时，用视频文件模拟
.venv\Scripts\python realtime_swap\swap_live.py --source faces\我.jpg --camera samples\target.mp4
```

窗口里的按键：

| 按键 | 作用 |
|---|---|
| `q` / `Esc` | 退出 |
| `s` | 开关换脸，方便和原画面对比 |
| `e` | 开关清晰度增强。更锐利，但帧率会掉一半左右 |
| `m` | 轮流切换三个换脸模型 |
| `c` | 开关并排对比：原画面和三个模型的结果排成一行 |
| 空格 | 截图，保存到 `realtime_swap\snapshots\` |

每个开关第一次用到新模型时要加载，画面会停顿一两秒。

帧率参考（RTX 4090 Laptop）：默认设置 20~28 帧/秒，开增强 12~15 帧/秒，并排对比 6~7 帧/秒。

全部选项见 [realtime_swap/README.md](../realtime_swap/README.md)。

## 六、三个换脸模型选哪个

默认的 HyperSwap 最清晰，也能避开挡在脸前面的手和话筒，一般用它就行。
三个模型在口型、相似度上各有胜负，而且和源脸有关，最可靠的办法是自己对比：

```powershell
.venv\Scripts\python realtime_swap\swap_live.py --source faces\我.jpg --compare
```

实测数据和详细对比见 [README 的"三个换脸模型怎么选"](../README.md#三个换脸模型怎么选)。

## 七、常见问题

**"推理后端"显示 `CPUExecutionProvider`，速度很慢**

说明没用上显卡。依次检查：

1. `nvidia-smi` 能正常显示显卡，驱动版本不要太旧。
2. 虚拟环境里没有同时装 `onnxruntime` 和 `onnxruntime-gpu`。两个都装的话只有 CPU 版生效，卸掉 `onnxruntime` 再重装 `onnxruntime-gpu[cuda,cudnn]`。

**模型下载很慢或失败**

按上面"手动下载模型"的办法下载。程序默认先连 `hf-mirror.com`（直连，不走系统代理），失败后再试 GitHub 和 Hugging Face。

**提示找不到 ffmpeg**

视频换脸需要 ffmpeg。装好后重新打开一个 PowerShell 窗口，确认 `ffmpeg -version` 能运行。

**摄像头打不开，或者画面是黑白的**

- 换个摄像头编号：`--camera 1`。笔记本常带一个红外摄像头，画面是黑白的。
- 确认摄像头没有被别的程序占用（会议软件、相机应用等）。

**实时换脸帧率低**

- 用 `--benchmark 200` 看是哪一步慢：
  `.venv\Scripts\python realtime_swap\swap_live.py --camera 0 --benchmark 200`
- 关掉其他占用显卡的程序（游戏、渲染软件）。显卡被占用时会明显变慢。
- 不开增强（不按 `e`）。
- 加 `--no-eye-fix` 关闭闭眼修正，每帧省约 10 毫秒。

**闭眼时换出来的脸没有闭眼**

闭眼修正在戴眼镜时不生效，眼镜会挡住对眼睛睁闭的判断。

**换完不太像**

多半是源脸照片的问题，见"准备源脸照片"。也可以换个换脸模型试试，或者给多张照片。

**没有 NVIDIA 显卡**

把 `requirements.txt` 里的 `onnxruntime-gpu[cuda,cudnn]==1.32.0` 换成下面之一再安装：

- `onnxruntime-directml`：AMD 或 Intel 显卡。代码支持，但没有实测过。
- `onnxruntime`：纯 CPU。能跑，但在 i9-14900HX 上实测只有约 0.2 帧/秒，做不了实时。

## 八、目录结构

```
changeface/
├── faceswap_core.py      核心代码：检测、换脸、增强、闭眼修正，两个示例共用
├── requirements.txt      依赖清单
├── video_swap/           示例一：视频换脸
├── realtime_swap/        示例二：实时换脸
├── samples/              示例素材：一张合成人脸、一段开源电影片段
├── docs/                 文档
├── models/               模型文件，自动下载，不进版本库
└── faces/                自己的源脸照片，不进版本库
```

## 九、使用须知

- 三个换脸模型的权重都不能商用，详见 [README 的"授权与合规"](../README.md#授权与合规)。
- 只对你有权使用的肖像做换脸。公开发布换脸内容时，要加上 AI 生成标识。
