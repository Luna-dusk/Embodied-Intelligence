# Jetson Nano + Astra Pro Plus 部署笔记

## 实测环境

| 项目 | 版本 / 型号 |
|---|---|
| 开发板 | Jetson Nano Developer Kit B01（4GB） |
| 系统 | JetPack 4.6.1 / L4T 32.7.1 / Ubuntu 18.04 |
| Python | 3.6.9 |
| OpenCV | 4.1.1（系统自带） |
| TensorRT | 8.2.1（系统自带） |
| CUDA / cuDNN | 10.2 / 8.2.1 |
| 摄像头 | Orbbec Astra Pro Plus（USB `2bc5:050f` + `2bc5:060f`） |

## 摄像头

Astra Pro Plus 的 **RGB 流是标准 UVC 设备**，在 JetPack 上枚举为 `/dev/video0`：

```bash
v4l2-ctl --list-devices
PYTHONPATH=src python3 -m pose_squat_coach --list-cameras
```

支持的分辨率（MJPG，30fps）：640×480、1280×720、1280×960、1920×1080、2048×1536、320×240。
本项目默认 640×480，姿态识别够用、CPU 解码压力最小。

深度流走 OpenNI，本项目不使用；如果以后要做 3D 姿态，再单独接 OpenNI / ROS 驱动。

实测采集帧率（OpenCV 4.1.1，预热 10 帧后）：

| 格式 | 分辨率 | 实测帧率 |
|---|---|---|
| MJPG | 640×480 | **30 FPS** |
| YUYV | 640×480 | 29.5 FPS |
| MJPG | 320×240 | 30 FPS |
| MJPG | 1280×720 | 15 FPS |
| MJPG | 1920×1080 | 15 FPS |
| YUYV | 1280×720 | 7.1 FPS |

冷启动第一秒会低一些（自动曝光还在收敛），预热后 640×480 MJPG 稳定在 30 FPS。
GStreamer 的 `jpegdec` 和 `nvjpegdec`（硬件 JPEG 解码）都可用，但 640×480 下 CPU 解码
已经够 30 FPS，不需要换管线。

## 为什么不在 Nano 上用 ultralytics

- ultralytics 8.x 要求 Python ≥ 3.8，JetPack 4.6 只有 Python 3.6；
- PyTorch 2.x 没有 JetPack 4.6 的 aarch64 轮子，NVIDIA 旧的 PyTorch 索引也已经 404；
- ONNX Runtime 也没有 Python 3.6 的 aarch64 轮子。

所以 Nano 上的推理走 **ONNX → TensorRT**：

1. 在 PC 上用 `scripts/export_onnx.py` 导出 ONNX（**opset 12**，TensorRT 8.2 不认 opset 20）；
2. 把 ONNX 拷到板子；
3. 用 `scripts/build_engine.sh` 调 `trtexec` 构建 FP16 引擎；
4. 程序用 `--backend tensorrt` 加载引擎。

## 部署步骤

```bash
# 1. 系统依赖
sudo apt install python3-dev python3-venv espeak-ng v4l-utils

# 2. 虚拟环境（带系统包，继续用系统的 OpenCV / numpy / TensorRT）
python3 -m venv --system-site-packages ~/embodied-ai/venv
source ~/embodied-ai/venv/bin/activate
pip install -r requirements/jetson.txt

# 3. pycuda（TensorRT 的 Python 绑定需要；没有 arm64 轮子，源码编译）
export CUDA_ROOT=/usr/local/cuda-10.2
export PATH=$CUDA_ROOT/bin:$PATH
pip install pycuda==2019.1.2

# 4. 在 PC 上导出 ONNX（opset 12），拷到板子的 models/ 目录
python scripts/export_onnx.py --model yolov8n-pose.pt --imgsz 640 --opset 12
scp models/yolov8n-pose.onnx nano:~/embodied-ai/pose-squat-coach/models/

# 5. 在板子上构建 TensorRT 引擎
cd ~/embodied-ai/pose-squat-coach
bash scripts/build_engine.sh models/yolov8n-pose.onnx models/yolov8n-pose.engine

# 6. 运行
PYTHONPATH=src python3 -m pose_squat_coach --backend tensorrt --source /dev/video0
```

## 验证

- **ONNX 后处理与 ultralytics 对比**（同一张测试图）：检测框差 ≤ 3.6 像素，
  关键点平均差 6.6 像素，关键点置信度的 sigmoid 处理正确。
- **摄像头**：640×480 MJPG 采集 20.9 FPS。
- **TensorRT**：引擎构建与推理帧率见下方「实测记录」。

## 实测记录

| 项目 | 结果 |
|---|---|
| 摄像头采集（640×480 MJPG） | 30 FPS（预热后） |
| ONNX 推理（PC，CPU） | 40 ms/帧（约 23 FPS） |
| TensorRT 引擎构建（FP16，workspace 1024） | 约 13 分钟 |
| TensorRT 推理（640×640 静态图，含前处理/后处理） | 76 ms/帧（约 13 FPS） |
| 端到端（Astra 640×480 + TensorRT + 后处理） | 9.2 FPS（8 秒 75 帧） |

耗时拆解（640×640）：

| 阶段 | 耗时 |
|---|---|
| 前处理（letterbox + blobFromImage） | 约 7 ms |
| TensorRT 引擎 | 约 56 ms |
| 后处理（解码 + NMS） | 约 6 ms |
| 应用层（画图、规则、采集线程） | 约 20–30 ms |

前处理最初用 numpy 的 transpose/astype/除法，约 34 ms；换成 `cv2.copyMakeBorder` +
`cv2.dnn.blobFromImage` 后降到约 7 ms，检测结果不变。

> 测试图用的是 ultralytics 的 `bus.jpg`，板子上检测到 3 个人，框与 ONNX 结果一致
> （误差 < 1 像素）。端到端测试时镜头前没有人，所以没有触发计数；完整计数流程
> 需要在有人做动作时再验一次。

## 已知问题

- **ONNX opset**：必须 12；默认的 opset 20 会让 TensorRT 8.2 解析失败。
- **pycuda 编译**：首次需要几分钟，`CUDA_ROOT` 必须指向 `/usr/local/cuda-10.2`。
- **显存**：4GB 与系统共用，构建引擎时如果 `workspace` 太大可能跳过部分 tactic；
  构建失败时把 `--workspace` 降到 512 或 256。
- **语音**：Linux 用 espeak-ng（`-v cmn` 普通话音色）；没装时程序自动关闭语音，不影响计数。
