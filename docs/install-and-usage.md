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
| 磁盘空间 | 约 3.5~4.5 GB：虚拟环境 2.1 GB，模型 1.4~2.4 GB | |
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

这一步会把默认用到的 6 个模型（约 1.1 GB）下载到 `models\` 目录，逐个校验 SHA256，然后加载一遍。
其中换脸模型还会在本地转出一份半精度的版本（多占 278 MB，约十秒），以后在 NVIDIA 显卡上跑得更快。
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
| `inswapper_128.onnx` | 换脸（默认模型） | 555 MB | 默认 |
| `span_kendata_x4.onnx` | 把默认换脸模型的输出放大 4 倍 | 1.7 MB | 默认 |
| `bisenet_resnet_18.onnx` | 判断眼睛睁闭，用于闭眼修正 | 53 MB | 默认 |
| `gfpgan_1.4.onnx` | 增强，让皮肤和五官更干净 | 340 MB | 开增强时 |
| `hyperswap_1a_256.onnx` | 换脸（可选模型） | 403 MB | 选用它或并排对比时 |
| `alphaface_256.onnx` | 换脸（可选模型） | 556 MB | 选用它或并排对比时 |

`inswapper_128_half.onnx` 不用下载，是程序在本地从 `inswapper_128.onnx` 转出来的。

### 手动下载模型

自动下载失败时，可以用浏览器或下载工具手动下载，放进 `models\` 目录，**文件名不要改**。
地址的格式是：

```
https://hf-mirror.com/facefusion/<批次>/resolve/main/<文件名>
```

| 批次 | 文件 |
|---|---|
| `models-3.0.0` | `retinaface_10g.onnx`、`arcface_w600k_r50.onnx`、`gfpgan_1.4.onnx`、`inswapper_128.onnx`、`span_kendata_x4.onnx` |
| `models-3.1.0` | `bisenet_resnet_18.onnx` |
| `models-3.3.0` | `hyperswap_1a_256.onnx` |
| `models-3.9.0` | `alphaface_256.onnx` |

例如默认换脸模型的地址是
`https://hf-mirror.com/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx`。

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
| `--no-enhance` | 关闭 GFPGAN 增强，快一倍左右 |
| `--swapper hyperswap` | 换一个换脸模型，可选 `inswapper`（默认）、`hyperswap`、`alphaface` |

处理速度参考（RTX 4090 Laptop，1280×534 的视频，默认模型）：开增强约 15 帧/秒，不开增强约 29 帧/秒。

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
| `e` | 开关 GFPGAN 增强。皮肤和五官更干净，但帧率会掉不少 |
| `m` | 轮流切换三个换脸模型 |
| `c` | 开关并排对比：原画面和三个模型的结果排成一行 |
| 空格 | 截图，保存到 `realtime_swap\snapshots\` |

每个开关第一次用到新模型时要加载，画面会停顿一两秒。

帧率参考（RTX 4090 Laptop）：默认设置约 30 帧/秒，也就是摄像头的上限，720p 和 1080p 都是；开增强 11~21 帧/秒；并排对比约 13 帧/秒。
后两个数字是显卡同时被别的程序占用三到六成时测的。别的程序占得越多越慢：占到八九成时，默认设置也会掉到 15~22 帧/秒。

摄像头默认按 1920×1080 打开，不支持时自动用它支持的分辨率。想省一点算力可以加 `--width 1280 --height 720`。

全部选项见 [realtime_swap/README.md](../realtime_swap/README.md)。

## 六、三个换脸模型选哪个

默认的 inswapper 换得最像，输出经过放大后也是最清晰的，一般用它就行。
手经常挡在脸前面的话换成 HyperSwap（`--swapper hyperswap`，或在窗口里按 `m`）：它能避开手和话筒，也更快，只是没那么像。
三个模型在口型上各有胜负，而且和源脸有关，最可靠的办法是自己对比：

```powershell
.venv\Scripts\python realtime_swap\swap_live.py --source faces\我.jpg --compare
```

实测数据和详细对比见 [README 的"三个换脸模型怎么选"](../README.md#三个换脸模型怎么选)。
项目之外还有哪些换脸模型、各自强在哪里，见[换脸模型调研](face-swap-model-survey.md)。
换脸具体是怎么做到的，见[换脸原理](how-face-swap-works.md)。

## 七、搁置的实验：换衣服和换发型

`outfit_swap\` 目录里有一个试过但**效果不好、已经搁置**的实验：把人换成另一身衣服、换发型，有照片、视频、摄像头实时三个版本。
照片版能用，视频版很慢，实时版的效果不好。不推荐使用，留着只作记录。

它用的是另一类模型（图像编辑扩散模型 FLUX.2 [klein]），依赖和虚拟环境都是独立的，要另外装约 5 GB 的依赖和约 15 GB 的模型。
本文档其余部分讲的都是换脸，不涉及它。安装方法、用法和问题所在，见 [outfit_swap/README.md](../outfit_swap/README.md)。

另一个独立的实验在 `wan_animate\`：在 NVIDIA GB10（DGX Spark）上用 Wan2.2-Animate-14B 把录像里的整个人换成参考照片里的人，
在别的电脑的浏览器里录像、看结果。它要 80 GB 级的显存，这台 Windows 电脑跑不了；不是实时的；还没有在 GB10 上实际跑过。
安装和用法见 [wan_animate/README.md](../wan_animate/README.md)。

## 八、常见问题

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
- 加 `--no-eye-fix` 关闭闭眼修正，每帧省 5~8 毫秒。戴眼镜时程序本来就会自动跳过这一步，加不加都一样。
- 换成更快的换脸模型：`--swapper hyperswap`，或在窗口里按 `m`。

**闭眼时换出来的脸没有闭眼**

闭眼修正在戴眼镜时不生效，眼镜会挡住对眼睛睁闭的判断。

**换完不太像**

多半是源脸照片的问题，见"准备源脸照片"。也可以换个换脸模型试试，或者给多张照片。

**没有 NVIDIA 显卡**

把 `requirements.txt` 里的 `onnxruntime-gpu[cuda,cudnn]==1.32.0` 换成下面之一再安装：

- `onnxruntime-directml`：AMD 或 Intel 显卡。代码支持，但没有实测过。
- `onnxruntime`：纯 CPU。能跑，但在 i9-14900HX 上实测只有约 0.2 帧/秒，做不了实时。

## 九、目录结构

```
changeface/
├── faceswap_core.py      换脸的核心代码：检测、换脸、增强、闭眼修正，两个换脸示例共用
├── video_io.py           把画面编码成视频并合回声音
├── requirements.txt      换脸示例的依赖清单
├── video_swap/           示例一：视频换脸
├── realtime_swap/        示例二：实时换脸
├── outfit_swap/          搁置的实验：换衣服和换发型，效果不好。有自己的依赖清单和示例照片
├── wan_animate/          实验：在 GB10 上用 Wan2.2-Animate 替换整个人，网页录像。有自己的依赖清单和安装脚本
├── samples/              换脸的示例素材：合成人脸、一段开源电影片段
├── docs/                 文档
├── models/               模型文件，自动下载，不进版本库
└── faces/                自己的源脸照片，不进版本库
```

## 十、使用须知

- 三个换脸模型的权重都不能商用，详见 [README 的"授权与合规"](../README.md#授权与合规)。
- 只对你有权使用的肖像做换脸。公开发布换脸内容时，要加上 AI 生成标识。
