# changeface

两个换脸示例：

| 目录 | 示例 | 说明 |
|---|---|---|
| [`video_swap/`](video_swap/) | 视频换脸 | 离线处理一个视频文件，逐帧换脸，保留原声音 |
| [`realtime_swap/`](realtime_swap/) | 实时换脸 | 摄像头画面实时换脸，窗口预览 |

两个示例走同一条技术路线——**单图换脸**：只要一张源脸照片，不需要训练。
核心代码在 `faceswap_core.py`，两个示例共用。所有模型都在本机运行，画面不会上传。

从零开始的安装步骤、用法和常见问题，见 [docs/install-and-usage.md](docs/install-and-usage.md)。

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
| `hyperswap_1a_256.onnx` | 换脸，原生 256×256（默认） | 403 MB |
| `inswapper_128.onnx` | 换脸，原生 128×128（选用它或并排对比时才下载） | 555 MB |
| `alphaface_256.onnx` | 换脸，原生 256×256，较慢（选用它或并排对比时才下载） | 556 MB |
| `gfpgan_1.4.onnx` | 人脸修复增强（开增强时才用） | 340 MB |
| `bisenet_resnet_18.onnx` | 人脸解析，用来判断眼睛睁闭 | 53 MB |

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

1. **检测**：SCRFD 找出人脸框和 5 个关键点（双眼、鼻尖、两个嘴角）。
2. **换脸**：按关键点把脸摆正、裁成 256×256，和源脸的身份向量一起送进 HyperSwap。它保留目标脸的表情、姿态和光照，只替换"长相"。
3. **增强**（可选）：用 GFPGAN 在 512×512 上修复细节，脸在画面里很大时更清晰。
4. **贴回**：用换脸模型给出的人脸蒙版把结果混合回原画面。蒙版会避开头发和挡在脸前面的手、话筒。
5. **修正闭眼**：换脸模型学不会闭眼，目标脸闭着眼时它仍会画出半睁的眼睛。所以用人脸解析模型判断原画面里眼睛是否闭着，闭着就把原画面的眼部融合回来。

源脸的身份向量只在启动时算一次。

## 三个换脸模型怎么选

用 `--swapper` 选择，默认是 HyperSwap。

| | HyperSwap 1a（默认） | inswapper_128 | AlphaFace 256 |
|---|---|---|---|
| 原生分辨率 | 256×256 | 128×128 | 256×256 |
| 清晰度 | 明显更清晰，不开增强也够用 | 偏糊，特写要靠增强 | 清晰 |
| 单次推理耗时 | 约 15 ms | 约 15 ms | 约 54 ms，做不到流畅的实时 |
| 口型保留（张嘴面积相对原画面） | 68% | 77% | 69% |
| 与源脸的相似度（ArcFace 余弦） | 0.75 | 0.87 | 0.85 |
| 遮挡物 | 自带蒙版，能避开 | 会被部分"画"掉 | 会被部分"画"掉 |

数字都是在示例片段上实测的。HyperSwap 和 inswapper 用了 5 个不同源脸，AlphaFace 只测了其中 3 个，所以它那一列只能粗略参考。另外两点说明：

- **口型保留和源脸强相关**。同一个模型换不同的源脸，结果从 22% 到 96% 都出现过；5 个源脸里 inswapper 赢 3 个，HyperSwap 1a 赢 2 个。所以哪个更好要对着自己的源脸看。
- 相似度那一行 inswapper 占便宜：它训练时用的就是同一个识别模型。

最直接的办法是自己看：实时示例加 `--compare`（或在窗口里按 `c`）会把三个模型的结果和原画面并排显示。

HyperSwap 还有 1b、1c 两个版本没有采用：1b 在全部 5 个源脸上口型保留都低于 1a（中位数 55%），1c 只测了一个源脸，结果和 1b 接近。

## 已知局限

- **只换五官区域**：发型、头型、脸的轮廓仍是原视频里那个人的。
- **大角度侧脸不换**：侧转超过约 65° 时换脸模型的结果会崩，所以代码让换脸强度随侧转角度渐隐，纯侧脸保持原样。
- **闭眼修正在戴眼镜时不生效**：眼镜会挡住对眼睛睁闭的判断，这种情况保持换脸模型的原始输出。
- **闭眼时露出的是原来那个人的眼皮**：闭着的眼睛看不出身份，一般没有违和感；半睁半闭的过渡帧可能有轻微重影。
- **多人画面不能指定换谁**：只能选"换最大的那张脸"或"全部都换"。
- **逐帧独立处理**：没有时序约束，个别镜头可能有轻微闪烁。
- **源脸照片质量直接决定像不像**：正脸、清晰、光线均匀的照片效果最好；又小又糊的侧脸照效果差。

想要更好的效果：离线视频可以换成视频扩散模型路线（如 DreamID-V），实时可以换成针对某个人训练的 DFM 模型，或者接 TensorRT 提速。

## 授权与合规

- 三个换脸模型的权重都**不能商用**。FaceFusion 源码（3.9.2）里对它们的授权标注是：HyperSwap 为 `ResearchRAIL`（FaceFusion 自己发布，限研究用途），`inswapper_128` 为 `Non-Commercial`（InsightFace 发布，商用需要向其取得授权），AlphaFace 为 `Non-Commercial`。条款原文请以各自官方为准。
- 只对你有权使用的肖像做换脸。公开发布换脸内容时，按《人工智能生成合成内容标识办法》加上 AI 生成标识。
- 示例素材：`samples/source.jpg` 是 AI 生成的虚构人脸（来自 this-person-does-not-exist.com）；`samples/target.mp4` 截取自开源电影 *Tears of Steel*，(CC) Blender Foundation | mango.blender.org，CC BY 3.0。
