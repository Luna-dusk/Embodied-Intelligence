# increment1-vision：人脸识别 F1（检测）

Jetson Nano 人脸识别系统的第一步：**摄像头画面里框出人脸**，并测量帧率。
对应《[方案-人脸识别系统-设计方案](../方案-人脸识别系统-设计方案.md)》的 F1。

F1 范围内：

- 摄像头（V4L2，`/dev/video0` 或索引）、MJPEG 网页流、视频文件、图片循环
- `--list-cameras` 列出设备
- SCRFD-500M 检测（TensorRT FP16 / ONNX Runtime），5 个关键点已解出（F2 用来对齐）
- 画框、分数、FPS；`--snapshot-dir` 定时存标注图
- Python 3.6 / numpy 1.13 兼容

F1 范围外（按方案后续做）：识别与特征库（F2）、跟踪（F3）、网页查看与中文叠加（F5）、语音（F5）。

## 快速开始

本机（有显示器的 PC）：

```bash
cd increment1-vision
bash scripts/fetch_models.sh
PYTHONPATH=src python -m vision_face --list-cameras
PYTHONPATH=src python -m vision_face --source 0 --show
```

板子（Jetson，无显示器）：

```bash
# 1) 把本机的模型拷过来（板子连不了 GitHub）
scp models/det_500m.onnx nano:~/embodied-ai/increment1-vision/models/

# 2) 建引擎（检测器约 7–8 分钟，识别模型约 4 分钟）
cd ~/embodied-ai/increment1-vision
bash scripts/build_engines.sh

# 3) 运行。board_stream.py 占着 /dev/video0 时用网页流：
PYTHONPATH=src python -m vision_face --source http://127.0.0.1:8080/stream.mjpg --no-show
# 或者先停掉 board_stream.py，直接用摄像头：
PYTHONPATH=src python -m vision_face --source /dev/video0 --no-show
```

常用参数：

| 参数 | 作用 |
|---|---|
| `--source` | `auto` / `0` / `/dev/video0` / `http://.../stream.mjpg` / `视频` / `图片` |
| `--backend` | `auto`（按扩展名）/ `tensorrt` / `onnxruntime` |
| `--no-show` / `--show` | 无显示器时关窗口（打不开会自动关） |
| `--snapshot-dir DIR --snapshot-every 5` | 每 5 秒存一张标注图 |
| `--duration 60` / `--max-frames 300` | 跑够就退出（做基准用） |
| `--detect-only` | F1 默认行为，仅为兼容方案里的命令名 |

## 目录

```
increment1-vision/
├── src/vision_face/
│   ├── camera.py    输入源（摄像头 / MJPEG / 文件 / 图片）
│   ├── backend.py   TensorRT 与 ONNX Runtime 执行器
│   ├── detect.py    SCRFD 前处理 / 解码 / NMS
│   ├── overlay.py   画框与 FPS
│   ├── config.py    配置加载
│   └── cli.py       命令行与主循环
├── tests/           pytest（Python 3.6 与 3.14 都能跑）
├── scripts/         fetch_models.sh（本机）/ build_engines.sh（板子）
└── models/          *.onnx *.engine（不进 git）
```

## 测试

```bash
python3 -m pytest tests -q        # PC
~/embodied-ai/venv/bin/python -m pytest tests -q   # 板上
```

## 注意事项

- **摄像头独占**：一个 V4L2 设备同一时刻只能被一个进程打开。板上常驻的
  `board_stream.py` 会占着 `/dev/video0`，这时用 `--source http://127.0.0.1:8080/stream.mjpg`，
  或先停掉它。
- **黑屏不重连**：摄像头对着暗处时画面本来就是全黑，程序只按「读不到帧」判断掉线。
- **首次推理约 1.5 秒**：TensorRT 建 tactic，启动时已经空跑一帧预热，不计入帧率。
- **检测器输入是动态的**：建引擎必须带 `--shapes=input.1:1x3x640x640`。
- **输出顺序**：TensorRT 按步长分组、ONNX 按类型分组，解码按形状识别，别按下标取。
