# 换脸模型调研（2026 年 11 月）

调研日期：2026-11-29

这份调研想回答两个问题：行业里现在最好的换脸模型有哪些？和本项目用的三个模型比怎么样？

数字都取自论文和评测的原文，或者本项目自己的实测，每一条都附了链接，文末还有完整的链接清单。
不同论文用的测试数据、打分用的人脸识别模型和评测方法都不一样，所以数字只能在同一张表里比，不能跨表比。

## 结论

- **实时、只要一张照片**：inswapper_128 仍然是公开模型里换得最像的。在 2026 年的一份独立评测里，它在三种测试条件下的身份保留都排第一。
  它的短板是只有 128 像素、画面偏糊，本项目用一个 4 倍超分辨率模型补上了。比它更强的 inswapper-512-live 不公开下载。
- **效果上限最高的是给一个人专门训练**：DeepFaceLab、DeepFaceLive 这一路。代价是要准备这个人的大量素材、训练好几天，而且训练出的模型只能换成这一个人。
- **画质和视频连贯性最好的是扩散模型**：DreamID-V、LivingSwap 等。都很慢，只能离线处理。
- **扩散类方法开始做到实时**：StreamingSwap 在一张 RTX 4090 上达到 20 帧/秒，但像的程度明显不如 inswapper，代码也还没公开。
- **对本项目**：项目里的三个换脸模型（inswapper、HyperSwap、AlphaFace）已经是 FaceFusion 最新版里最新、最强的三个。目前没有能直接换上来、又明显更好的公开模型。
- **机器**：实时换脸在 RTX 4090 笔记本版上就够了；扩散类的视频模型大多要 24 GB 以上的台式显卡，14B 级别的要 80 GB 或者 GB10 这种大内存机器。各模型的要求见第五节。

## 怎么算"好"

换脸效果一般从四个方面衡量：

| 方面 | 常用指标 | 含义 |
|---|---|---|
| 像不像源脸 | 身份检索准确率、身份相似度 | 用人脸识别模型比较换出来的脸和源脸。前者是在一批人里能不能认出是源脸那个人，后者是两张脸特征向量的余弦相似度 |
| 表情和姿态保没保住 | 姿态误差、表情误差 | 换出来的脸和原画面相比，头部角度、表情差多少。越小越好 |
| 逼不逼真 | FID；视频还看 FVD 和前后帧是否稳定 | 和真实画面的统计分布差多少。越小越好 |
| 能不能用 | 速度、显存、授权 | 能不能实时，能不能商用 |

注意：打分用的人脸识别模型如果和换脸模型训练时用的是同一个，身份分数会偏高。inswapper 训练时用的就是 ArcFace，而多数评测也用 ArcFace 打分。

## 一、实时、只要一张照片

本项目属于这一类：给一张源脸照片就能换，不需要训练，每帧只要几十毫秒。

### 主要模型

| 模型 | 发布方 | 年份 | 原生分辨率 | 特点 | 授权 |
|---|---|---|---|---|---|
| [inswapper_128](https://github.com/deepinsight/insightface) | InsightFace | 2023 | 128 | 换得最像，画面偏糊。最流行的实时换脸工具 Deep-Live-Cam 用的就是它 | 非商用 |
| [inswapper-512-live](https://github.com/deepinsight/inswapper-512-live) | InsightFace | 2025 | 512 | 高分辨率的实时版。InsightFace 自家的 Picsi.ai 实时换脸 App 在用 | 不公开，要联系 InsightFace 授权 |
| [HyperSwap 1a / 1b / 1c](https://huggingface.co/facefusion/models-3.3.0) | FaceFusion | 2025 | 256 | 清晰，自带人脸蒙版，能避开挡在脸前面的手 | 仅限研究（ResearchRAIL） |
| [AlphaFace](https://arxiv.org/abs/2601.16429) | AlphaFace | 2026 | 256 | 大角度侧脸更稳。论文称约 40 帧/秒 | 非商用 |
| [SimSwap](https://github.com/neuralchen/SimSwap) | neuralchen | 2020 | 256（另有非官方 512 版） | 姿态保留最好（见下面的评测） | 非商用 |
| [GHOST 1 / 2 / 3](https://github.com/ai-forever/ghost) | ai-forever | 2022 | 256 | 整体不如上面几个 | Apache-2.0，可以商用 |
| [BlendSwap](https://github.com/mapooon/BlendFace) | mapooon | 2023 | 256 | | 非商用 |
| [UniFace](https://github.com/xc-csc101/UniFace) | xc-csc101 | 2022 | 256 | | 未注明 |
| [HifiFace](https://arxiv.org/abs/2106.09965)（非官方实现） | GuijiAI | 2021 | 256 | | 未注明 |

授权一栏取自 [FaceFusion 3.9.2 源码](https://github.com/facefusion/facefusion/blob/3.9.2/facefusion/processors/modules/face_swapper/core.py)里对每个模型的标注；inswapper-512-live 的说明见 [InsightFace 的 README](https://github.com/deepinsight/insightface)。

### 独立评测：中国科学院自动化研究所，2026 年 4 月

这份综述和评测（[项目页](https://casia-nlprai.github.io/face-swapping-survey/)、[论文](https://arxiv.org/abs/2605.00883)、[代码](https://github.com/CASIA-NLPRAI/face-swapping-survey)）新采集了一批 4K 视频，在常规、跨人种、跨属性三种条件下测了 14 个方法：
HifiFace、FSGAN、FaceShifter、BlendFace、FaceDancer、SimSwap、CSCS、InsightFace、MegaFS、FSLSD、RAFSwap、RGISwap、DiffSwap、FaceAdapter。

常规条件下，身份检索准确率最高的五个：

| 方法 | 身份检索 ↑ | 身份相似度 ↑ | 姿态误差 ↓ | 表情误差 ↓ | FID ↓ |
|---|---|---|---|---|---|
| InsightFace | 96.92% | 0.73 | 2.84 | 2.64 | 30.50 |
| FaceAdapter | 95.49% | 0.66 | 4.38 | 2.95 | 23.83 |
| HifiFace | 93.37% | 0.62 | 3.59 | 3.12 | 20.40 |
| SimSwap | 90.00% | 0.61 | 2.14 | 2.43 | 21.75 |
| CSCS | 88.75% | 0.63 | 3.81 | 3.41 | 33.28 |

- **InsightFace 最像**：三种条件下身份检索都排第一。评测没写具体型号，不过 InsightFace 公开发布过的换脸模型只有 inswapper_128。
- **姿态误差最低的是 SimSwap**（2.14），**表情误差最低的是 FSGAN**（2.35，不在上表里）。
- **画面最逼真的是 RGISwap 和 FaceDancer**，FID 分别是 18.77 和 19.14。InsightFace 是 30.50，排得靠后，原因就是 128 像素的输出偏糊。
- HyperSwap 和 AlphaFace 没有参加这次评测。

### 本项目的实测

在一段 720p 的真实摄像头录像上（一张源脸，画面里的脸宽约 200 像素）：

| | 和源脸的相似度（ArcFace 余弦） | 脸部清晰度（拉普拉斯方差） |
|---|---|---|
| 摄像头原画面 | — | 189 |
| HyperSwap 1a | 0.80 | 173 |
| inswapper_128 | 0.92 | 63 |
| inswapper_128 + 4 倍超分辨率（本项目默认） | 0.92 | 310 |
| inswapper_128 + 超分辨率 + GFPGAN | 0.89 | 431 |

结论和上面的评测一致：inswapper 最像，只是糊；放大之后它也是最清晰的。
AlphaFace 论文称约 40 帧/秒；在本项目的笔记本（RTX 4090 Laptop，显卡同时被别的程序占用）上，它单次推理约 54 毫秒。
更多数据见 [README 的"三个换脸模型怎么选"](../README.md#三个换脸模型怎么选)。

### 工具现状

- [FaceFusion](https://github.com/facefusion/facefusion) 是目前最活跃的开源换脸工具。最新正式版 [3.9.2](https://github.com/facefusion/facefusion/releases/tag/3.9.2) 发布于 2026-10-26，带 14 个换脸模型，就是上表里那些，外加一个半精度版的 inswapper。
  2026-11-27 还在更新的 v4 开发分支里，换脸模型和 3.9.2 完全一样，没有新增。
- [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) 是最流行的实时换脸工具，换脸模型用的是 inswapper_128。

## 二、给一个人专门训练

- 代表是 [DeepFaceLab](https://github.com/iperov/DeepFaceLab)（训练）和 [DeepFaceLive](https://github.com/iperov/DeepFaceLive)（实时使用）。两个仓库都已经归档，不再更新。
- 要准备这个人几千张照片或视频帧，显卡训练好几天；训练出的模型只能换成这一个人。
- 换来的是明显更好的相似度和清晰度：模型见过这个人在各种角度、表情、光照下的样子，不用像单图换脸那样只凭一张照片去猜。
- 影视行业已经在拍摄现场用实时换脸：电影《Here》（2024）拍摄时用 Metaphysic Live 给演员实时换脸、减龄（[维基百科](https://en.wikipedia.org/wiki/Here_%282024_film%29)）。这类商业方案的模型和做法都没有公开。

## 三、扩散模型：画质最好，但慢

### 图片

- [FaceAdapter](https://arxiv.org/abs/2405.12970)（2024，[代码](https://github.com/FaceAdapter/Face-Adapter)）：在上面的评测里身份检索 95.49%，仅次于 InsightFace，FID 23.83，比 InsightFace 逼真。
- [DreamID](https://arxiv.org/abs/2504.14509)（字节跳动，2025）：论文称 512×512 的图约 0.6 秒换完，在复杂光照、大角度和遮挡下表现好。

### 视频

- [DreamID-V](https://arxiv.org/abs/2601.01425)（字节跳动，2026 年 1 月，[代码](https://github.com/bytedance/DreamID-V)，代码是 Apache-2.0）：
  基于通义万相 Wan2.1 的 1.3B 视频模型，支持 480P 和 720P，官方建议 1280×720 效果最好。社区做了 16 GB 显存能跑的 ComfyUI 版本。
  在 StreamingSwap 论文的对比里，它的身份相似度是 0.734，和 inswapper 的 0.735 持平，前后帧更连贯。
- [LivingSwap](https://arxiv.org/abs/2512.07951)（CVPR 2026，[论文页](https://openaccess.thecvf.com/content/CVPR2026/html/Luo_Preserving_Source_Video_Realism_High-Fidelity_Face_Swapping_for_Cinematic_Quality_CVPR_2026_paper.html)）：
  论文称是第一个以原视频为参考的换脸模型，主打电影级画质。
- [VFace](https://openaccess.thecvf.com/content/WACV2026/html/Baliah_VFace_A_Training-Free_Approach_for_Diffusion-Based_Video_Face_Swapping_WACV_2026_paper.html)（WACV 2026）：
  不用训练、即插即用，给基于扩散的图片换脸方法加上前后帧的连贯性。
- 更早的几个：[CanonSwap](https://arxiv.org/abs/2507.02691)（2025）、[DynamicFace](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_DynamicFace_High-Quality_and_Consistent_Face_Swapping_for_Image_and_Video_ICCV_2025_paper.pdf)（ICCV 2025）、
  [HiFiVFS](https://arxiv.org/abs/2411.18293)（2024）、[VividFace](https://arxiv.org/abs/2412.11279)（2024）；另有用三维高斯泼溅做的 [GaussianSwap](https://arxiv.org/abs/2601.05511)（2026）。

### 走向实时

- [StreamingSwap](https://arxiv.org/abs/2610.26681)（2026 年 10 月，[项目页](https://aim-uofa.github.io/StreamingSwap/)）：论文称在一张 RTX 4090 上 20 帧/秒，能稳定处理长达 10 分钟的视频。
  它的身份相似度是 0.577，低于 inswapper（0.735）和 DreamID-V（0.734），但姿态和光照误差更小，视频质量（FVD）更好。arXiv 页面没有给出代码或权重。
- ALADDIN（2026 年 10 月）：把流匹配模型蒸馏成一步完成换脸。见 [InsightFace 的 2026 年 10 月换脸论文汇总](https://www.insightface.ai/blog/october-2026-face-swapping-papers)。

## 四、换掉整个人，不只是脸

[Wan2.2-Animate-14B](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B)（阿里通义万相，2025 年 9 月，Apache-2.0，[代码](https://github.com/Wan-Video/Wan2.2)）有一个替换模式：
把视频里的人整个换成参考图里的角色，保留原视频的动作和表情。只能离线处理，对机器的要求见下一节。
本项目在 NVIDIA GB10 上试它的实验见 [wan_animate/](../wan_animate/README.md)。

## 五、需要什么样的机器

先分清两种 4090：本项目实测用的是 **RTX 4090 笔记本版**，16 GB 显存。论文和教程里说"一张 RTX 4090"，一般指**台式版**：
24 GB 显存，CUDA 核心是笔记本版的 1.7 倍（16384 对 9728），显存带宽约 1 TB/s。

| 模型 | 类型 | 需要的机器 | 依据 |
|---|---|---|---|
| inswapper_128 + 4 倍超分辨率（本项目默认） | 实时，单图 | RTX 4090 笔记本版上约 30 帧/秒 | 本项目实测 |
| HyperSwap 1a | 实时，单图 | RTX 4090 笔记本版上约 30 帧/秒 | 本项目实测 |
| AlphaFace | 实时，单图 | 论文称约 40 帧/秒；RTX 4090 笔记本版上单次推理约 54 毫秒 | 论文、本项目实测 |
| inswapper-512-live | 实时，单图 | 未公开，无从得知 | — |
| FaceAdapter | 扩散，图片 | 底模是 Stable Diffusion 1.5，16 GB 显存应该够用（没有实测） | 仓库说明 |
| DreamID | 扩散，图片 | 底模是 SD-Turbo，要求不高；但没有公开代码和权重 | 论文、仓库 |
| DreamID-V | 扩散，视频 | 官方实现针对台式 RTX 4090 / 5090（24 / 32 GB）；社区有支持 16 GB 显卡的版本，靠把一部分模型挪到内存里 | 社区移植版的说明 |
| LivingSwap | 扩散，视频 | 基于 140 亿参数的 VACE 14B，作者用 8 张 H200 训练了约 14 天；推理的规模和万相的 14B 模型相当，官方说明里这类模型单卡要 80 GB 显存；代码未公开 | 论文、万相说明 |
| StreamingSwap | 扩散，视频，实时 | 论文在一张 RTX 4090 上测得 21 帧/秒；代码未公开 | 论文、仓库 |
| Wan2.2-Animate-14B | 整个人替换 | 官方单卡运行要 80 GB 显存；社区有逐层把模型挪到内存、FP8 量化的办法，有教程建议 24 GB，但会慢很多；NVIDIA GB10 的 128 GB 统一内存可以整个放下 | 万相说明、DiffSynth-Studio、第三方教程、按模型文件大小估算 |
| DeepFaceLab / DeepFaceLive | 按人训练 | 一张消费级 NVIDIA 显卡就能训练，但要连续跑几天；训练好后实时使用 | 社区常见做法，没有核实具体数字 |

**NVIDIA GB10**（DGX Spark 及同类机器）：CPU 和显卡共用 128 GB 内存，20 核 ARM CPU，稀疏 FP4 下标称 1 PFLOP。
优点是"显存"大，14B 的模型可以整个放进去；缺点是内存带宽只有 273 GB/s，比台式 RTX 4090 低得多，所以放得下、但跑得慢。
它是 ARM 架构，很多现成的 Python 包没有 ARM 版，本项目的 `wan_animate/` 为此做了几处兼容处理。

## 六、对本项目的建议

1. **实时换脸保持现在的方案**（inswapper + 4 倍超分辨率）。公开模型里没有明显更好的替代；唯一更强的 inswapper-512-live 要找 InsightFace 授权。
2. **想让某个固定的人更像、更清楚，只能换成按人训练的路线**（DeepFaceLive）。要准备大量素材、训练好几天，训练出的模型也只能换成这一个人。
3. **离线的视频换脸可以试 DreamID-V**：画质和连贯性更好，但一段视频要算很久，显存要求也高。
4. **关注 StreamingSwap**：等代码公开、像的程度追上 inswapper，才可能替代现在的实时方案。
5. **想试 14B 级别的模型**（Wan2.2-Animate、将来公开的 LivingSwap），要么用 GB10 这种大内存的机器（见 `wan_animate/`），要么按小时租 80 GB 显存的云显卡。
6. **授权**：上面明确允许商用的只有 GHOST 和 Wan2.2-Animate（都是 Apache-2.0）。本项目用到的三个换脸模型和超分辨率模型都不能商用。其余模型请看各自仓库的条款。

## 链接清单

评测与综述

- CASIA 换脸综述与评测，项目页：<https://casia-nlprai.github.io/face-swapping-survey/>
- CASIA 换脸综述与评测，论文：<https://arxiv.org/abs/2605.00883>
- CASIA 换脸综述与评测，代码：<https://github.com/CASIA-NLPRAI/face-swapping-survey>
- InsightFace 2026 年 10 月换脸论文汇总：<https://www.insightface.ai/blog/october-2026-face-swapping-papers>

实时、单图换脸

- InsightFace（inswapper_128）：<https://github.com/deepinsight/insightface>
- inswapper-512-live：<https://github.com/deepinsight/inswapper-512-live>
- InsightFace 模型商用授权：<https://www.insightface.ai/services/models-commercial-licensing>
- HyperSwap 模型文件：<https://huggingface.co/facefusion/models-3.3.0>
- AlphaFace 论文：<https://arxiv.org/abs/2601.16429>
- SimSwap：<https://github.com/neuralchen/SimSwap>
- GHOST：<https://github.com/ai-forever/ghost>
- BlendFace（BlendSwap）：<https://github.com/mapooon/BlendFace>
- UniFace：<https://github.com/xc-csc101/UniFace>
- HifiFace 论文：<https://arxiv.org/abs/2106.09965>
- FaceFusion：<https://github.com/facefusion/facefusion>
- FaceFusion 3.9.2 发布页：<https://github.com/facefusion/facefusion/releases/tag/3.9.2>
- FaceFusion 3.9.2 换脸模型清单与授权标注：<https://github.com/facefusion/facefusion/blob/3.9.2/facefusion/processors/modules/face_swapper/core.py>
- Deep-Live-Cam：<https://github.com/hacksider/Deep-Live-Cam>

按人训练

- DeepFaceLab：<https://github.com/iperov/DeepFaceLab>
- DeepFaceLive：<https://github.com/iperov/DeepFaceLive>
- 电影《Here》（2024）：<https://en.wikipedia.org/wiki/Here_%282024_film%29>

扩散模型

- FaceAdapter 论文：<https://arxiv.org/abs/2405.12970>
- FaceAdapter 代码：<https://github.com/FaceAdapter/Face-Adapter>
- DreamID 论文：<https://arxiv.org/abs/2504.14509>
- DreamID 仓库（只有项目主页）：<https://github.com/superhero-7/DreamID>
- DreamID-V 论文：<https://arxiv.org/abs/2601.01425>
- DreamID-V 代码：<https://github.com/bytedance/DreamID-V>
- DreamID-V 支持 16 GB 显卡的社区版本：<https://github.com/Goldlionren/ComfyUI_JR_DreamID-V>
- LivingSwap 论文：<https://arxiv.org/abs/2512.07951>
- LivingSwap（CVPR 2026 论文页）：<https://openaccess.thecvf.com/content/CVPR2026/html/Luo_Preserving_Source_Video_Realism_High-Fidelity_Face_Swapping_for_Cinematic_Quality_CVPR_2026_paper.html>
- VFace（WACV 2026 论文页）：<https://openaccess.thecvf.com/content/WACV2026/html/Baliah_VFace_A_Training-Free_Approach_for_Diffusion-Based_Video_Face_Swapping_WACV_2026_paper.html>
- CanonSwap 论文：<https://arxiv.org/abs/2507.02691>
- DynamicFace 论文：<https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_DynamicFace_High-Quality_and_Consistent_Face_Swapping_for_Image_and_Video_ICCV_2025_paper.pdf>
- HiFiVFS 论文：<https://arxiv.org/abs/2411.18293>
- VividFace 论文：<https://arxiv.org/abs/2412.11279>
- GaussianSwap 论文：<https://arxiv.org/abs/2601.05511>
- StreamingSwap 论文：<https://arxiv.org/abs/2610.26681>
- StreamingSwap 项目页：<https://aim-uofa.github.io/StreamingSwap/>
- StreamingSwap 仓库（代码还没放出）：<https://github.com/aim-uofa/StreamingSwap>

整个人替换

- Wan2.2-Animate-14B 模型：<https://huggingface.co/Wan-AI/Wan2.2-Animate-14B>
- Wan2.2 代码：<https://github.com/Wan-Video/Wan2.2>
- Wan 2.2 Animate 显存说明（第三方教程）：<https://wink.ai/blog/wan-2-2-animate>
- DiffSynth-Studio（万相模型的省显存运行方案）：<https://github.com/modelscope/DiffSynth-Studio>

机器

- NVIDIA DGX Spark（GB10）硬件说明：<https://docs.nvidia.com/dgx/dgx-spark/hardware.html>
