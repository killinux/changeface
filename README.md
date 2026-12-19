# changeface

两个换脸示例：

| 目录 | 示例 | 说明 |
|---|---|---|
| [`video_swap/`](video_swap/) | 视频换脸 | 离线处理一个视频文件，逐帧换脸，保留原声音 |
| [`realtime_swap/`](realtime_swap/) | 实时换脸 | 摄像头画面实时换脸，窗口预览 |

两个示例走同一条技术路线——**单图换脸**：只要一张源脸照片，不需要训练。
核心代码在 `faceswap_core.py`，两个示例共用。所有模型都在本机运行，画面不会上传。

另外有两个独立的实验，依赖和环境都和换脸示例分开，互不影响，详见各自目录下的 README：

- [`outfit_swap/`](outfit_swap/)：换衣服和换发型。**效果不好，已搁置，不推荐使用**，只作记录。
- [`wan_animate/`](wan_animate/)：在 NVIDIA GB10（DGX Spark）上用 Wan2.2-Animate-14B 把录像里的整个人换成参考照片里的人，在别的电脑的浏览器里录像、看结果。
  **不是实时的**，一段几秒的视频要算几分钟到几十分钟。2026-11-29 写完，还没有在 GB10 上实际跑过。

还有一个和换脸无关的小工具：

- [`douyin_downloader/`](douyin_downloader/)：浏览器扩展，在抖音网页版上一键下载正在看的视频（无水印原画），也能下载图集、背景音乐和封面。
  Chrome / Edge 里“加载已解压的扩展程序”就能用，不需要 Python 环境。

从零开始的安装步骤、用法和常见问题，见 [docs/install-and-usage.md](docs/install-and-usage.md)。
行业里还有哪些换脸模型、和这里用的三个比怎么样，见 [docs/face-swap-model-survey.md](docs/face-swap-model-survey.md)（2026 年 11 月的调研）。

## 安装

需要 Python 3.11+ 和 ffmpeg（视频示例用它编码和合成声音）。推荐 NVIDIA 显卡；没有也能用 CPU 跑，但慢到不实用。

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
```

没有 uv 的话用 `python -m venv .venv` 和 `.venv\Scripts\pip install -r requirements.txt`。
下载慢可以加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。

不需要另外安装 CUDA：`onnxruntime-gpu[cuda,cudnn]` 会把 CUDA 13 和 cuDNN 9 的运行库一起装进虚拟环境，只要显卡驱动够新即可（实测驱动版本 581.95）。

## 模型

用到的模型在首次运行时自动下载到 `models/`，并校验 SHA256。也可以先下载默认用到的几个并自检：

```powershell
.venv\Scripts\python faceswap_core.py
```

| 模型 | 作用 | 大小 |
|---|---|---|
| `retinaface_10g.onnx` | 检测人脸和 5 个关键点（SCRFD-10GF） | 17 MB |
| `arcface_w600k_r50.onnx` | 从源脸照片提取身份向量（ArcFace） | 174 MB |
| `inswapper_128.onnx` | 换脸，原生 128×128（默认） | 555 MB |
| `span_kendata_x4.onnx` | 超分辨率，把 inswapper 的输出放大 4 倍 | 1.7 MB |
| `hyperswap_1a_256.onnx` | 换脸，原生 256×256（选用它或并排对比时才下载） | 403 MB |
| `alphaface_256.onnx` | 换脸，原生 256×256，较慢（选用它或并排对比时才下载） | 556 MB |
| `gfpgan_1.4.onnx` | 人脸修复增强（开增强时才用） | 340 MB |
| `bisenet_resnet_18.onnx` | 人脸解析，用来判断眼睛睁闭 | 53 MB |

第一次用到 inswapper 时，程序还会在本地把它转成一份半精度的版本 `inswapper_128_half.onnx`（278 MB，约十秒），在 NVIDIA 显卡上快约 1.5 倍。

## 运行

```powershell
# 示例一：视频换脸。不带参数时用 samples/ 里的示例素材，结果在 video_swap/output.mp4
.venv\Scripts\python video_swap\swap_video.py
.venv\Scripts\python video_swap\swap_video.py --source 我.jpg --target 输入.mp4 --output 输出.mp4

# 示例二：实时换脸，默认用 0 号摄像头
.venv\Scripts\python realtime_swap\swap_live.py --source 我.jpg
```

各自的参数见两个目录里的 README。自己找的源脸照片可以放在 `faces/` 目录，它已经加进 `.gitignore`。

## 工作原理

每一帧走这几步：

1. **检测**：SCRFD 找出人脸框和 5 个关键点（双眼、鼻尖、两个嘴角）。连续的画面里，关键点会和上一帧做平均，抹掉检测本身的抖动；实时示例还只在上一帧人脸的附近找，更快也更准。
2. **换脸**：按关键点把脸摆正、裁成小图，和源脸的身份向量一起送进换脸模型。它保留目标脸的表情、姿态和光照，只替换"长相"。默认的 inswapper 输出只有 128×128，所以紧接着用一个很小的超分辨率模型放大 4 倍。
3. **贴回**：用边缘渐变的蒙版把结果混合回原画面。
4. **增强**（可选）：用 GFPGAN 在 512×512 上再修复一遍，皮肤和五官更干净。
5. **修正闭眼**：换脸模型学不会闭眼，目标脸闭着眼时它仍会画出半睁的眼睛。所以用人脸解析模型判断原画面里眼睛是否闭着，闭着就把原画面的眼部融合回来。

源脸的身份向量只在启动时算一次。

更详细的解释，包括身份向量是什么、为什么一张照片就够、局限从哪来，见 [docs/how-face-swap-works.md](docs/how-face-swap-works.md)。

## 三个换脸模型怎么选

用 `--swapper` 选择，默认是 inswapper。

| | inswapper_128（默认） | HyperSwap 1a | AlphaFace 256 |
|---|---|---|---|
| 原生分辨率 | 128×128，再放大 4 倍 | 256×256 | 256×256 |
| 与源脸的相似度（ArcFace 余弦） | 0.87 | 0.75 | 0.85 |
| 口型保留（张嘴面积相对原画面） | 77% | 68% | 69% |
| 清晰度 | 放大之后是最清晰的 | 清晰 | 清晰 |
| 换脸这一步的耗时 | 约 22 ms | 约 12~18 ms | 约 54 ms，做不到流畅的实时 |
| 遮挡物 | 会被部分"画"掉 | 自带蒙版，能避开 | 会被部分"画"掉 |

相似度、口型保留和 AlphaFace 的耗时是早先在示例片段上实测的：inswapper 和 HyperSwap 用了 5 个不同源脸，AlphaFace 只测了其中 3 个，所以它那一列只能粗略参考。几点说明：

- **默认选 inswapper，是因为它最像**。在一段真实的摄像头录像上（一个源脸），它的相似度是 0.92，HyperSwap 是 0.80。
- **清晰度是在同一段录像上比的**：用拉普拉斯方差衡量，摄像头原画面里的脸是 189，HyperSwap 换出来是 173，inswapper 放大后是 310，再叠加 GFPGAN 是 431。不放大的话 inswapper 只有 63，这也是它以前没被选作默认的原因。
- **两个模型的耗时也是在那段录像上测的**，当时显卡被别的程序占着三到六成，空闲时会更快。inswapper 的 22 ms 里包含了放大。
- **手经常挡在脸前面，就换成 HyperSwap**。它自带的蒙版能避开手、话筒这些遮挡物，inswapper 会把它们部分"画"成脸。
- **口型保留和源脸强相关**。同一个模型换不同的源脸，结果从 22% 到 96% 都出现过；5 个源脸里 inswapper 赢 3 个，HyperSwap 1a 赢 2 个。
- 相似度那一行 inswapper 占便宜：它训练时用的就是同一个识别模型。

最直接的办法是自己看：实时示例加 `--compare`（或在窗口里按 `c`）会把三个模型的结果和原画面并排显示。

HyperSwap 还有 1b、1c 两个版本没有采用：1b 在全部 5 个源脸上口型保留都低于 1a（中位数 55%），1c 只测了一个源脸，结果和 1b 接近。

## 已知局限

- **只换五官区域**：发型、头型、脸的轮廓仍是原视频里那个人的。
- **大角度侧脸不换**：侧转超过约 65° 时换脸模型的结果会崩，所以代码让换脸强度随侧转角度渐隐，纯侧脸保持原样。
- **闭眼修正在戴眼镜时不生效**：眼镜会挡住对眼睛睁闭的判断，这种情况保持换脸模型的原始输出。
- **闭眼时露出的是原来那个人的眼皮**：闭着的眼睛看不出身份，一般没有违和感；半睁半闭的过渡帧可能有轻微重影。
- **多人画面不能指定换谁**：只能选"换最大的那张脸"或"全部都换"。
- **默认的换脸模型不避让遮挡物**：手、话筒挡在脸前面时会被部分"画"成脸。需要时用 `--swapper hyperswap`。
- **逐帧独立处理**：除了关键点的平滑之外没有别的时序约束，个别镜头可能有轻微闪烁。
- **源脸照片质量直接决定像不像**：正脸、清晰、光线均匀的照片效果最好；又小又糊的侧脸照效果差。

想要更好的效果：离线视频可以换成视频扩散模型路线（如 DreamID-V），实时可以换成针对某个人训练的 DFM 模型，或者接 TensorRT 提速。

## 授权与合规

- 三个换脸模型的权重都**不能商用**。FaceFusion 源码（3.9.2）里对它们的授权标注是：HyperSwap 为 `ResearchRAIL`（FaceFusion 自己发布，限研究用途），`inswapper_128` 为 `Non-Commercial`（InsightFace 发布，商用需要向其取得授权），AlphaFace 为 `Non-Commercial`。条款原文请以各自官方为准。
- 超分辨率模型 `span_kendata_x4` 在 FaceFusion 源码里的授权标注也是 `Non-Commercial`。
- 只对你有权使用的肖像做换脸。公开发布换脸内容时，按《人工智能生成合成内容标识办法》加上 AI 生成标识。
- 示例素材：`samples/source.jpg` 是 AI 生成的虚构人脸（来自 this-person-does-not-exist.com）；`samples/target.mp4` 截取自开源电影 *Tears of Steel*，(CC) Blender Foundation | mango.blender.org，CC BY 3.0。
