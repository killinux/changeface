# 示例一：视频换脸

离线处理一个视频文件：逐帧检测人脸 → 换脸 → GFPGAN 增强 → 修正闭眼 → 重新编码成 H.264，并把原视频的声音合回去。

## 运行

在项目根目录下执行：

```powershell
# 用自带的示例素材跑一遍，结果在 video_swap/output.mp4
.venv\Scripts\python video_swap\swap_video.py

# 换成自己的照片和视频
.venv\Scripts\python video_swap\swap_video.py --source 我.jpg --target 输入.mp4 --output 输出.mp4

# 先只处理前 100 帧，快速看效果
.venv\Scripts\python video_swap\swap_video.py --source 我.jpg --target 输入.mp4 --max-frames 100
```

## 参数

| 参数 | 说明 |
|---|---|
| `--source` | 源脸照片。可以给多张同一个人的照片，身份向量取平均，通常更像、更稳 |
| `--target` | 要处理的视频 |
| `--output` | 输出路径，默认 `video_swap/output.mp4` |
| `--all-faces` | 换掉画面里所有人脸。默认只换最大的那一张 |
| `--no-enhance` | 关闭 GFPGAN 增强。快一倍左右。默认的换脸模型自带放大，不开增强也清晰，只是皮肤和五官没那么干净 |
| `--no-eye-fix` | 关闭闭眼修正。更快，但闭眼、眨眼时换出来的脸仍半睁着眼 |
| `--swapper` | 换脸模型：`inswapper`（默认）、`hyperswap` 或 `alphaface`。区别见根目录 README |
| `--crf` | H.264 画质，越小越清晰、文件越大，默认 18 |
| `--max-frames N` | 只处理前 N 帧 |
| `--device` | `auto`（默认）/ `cuda` / `dml` / `cpu` |

## 源脸照片怎么选

正脸、清晰、光线均匀、五官没有遮挡的照片效果最好。照片里有多个人时，取最大的那张脸。

## 流程说明

1. OpenCV 逐帧解码视频。
2. 每帧交给 `FaceSwapPipeline.process()` 换脸（见根目录的 `faceswap_core.py`）。
3. 处理完的画面通过管道送给 ffmpeg 编码，先得到一个不带声音的中间文件。
4. 再用 ffmpeg 把原视频的声音合进去。这一步画面直接复制、不重新编码，声音按画面长度截断。

速度主要取决于显卡。默认设置下每帧要跑五次模型（检测、眼部解析、换脸、放大、增强），其中增强最慢。
在 RTX 4090 Laptop 上处理 1280×534 的示例片段约 15 帧/秒，加 `--no-enhance` 约 29 帧/秒。
