# 姿态识别健身教练 · YOLOv8-Pose + 规则引擎 + LLM 反馈

用摄像头（或视频）实时识别深蹲、哑铃弯举、站立、举手等动作，**按关节角度与状态机精确计数**，
再由 LLM 根据结构化事件给出不超过 40 字的个性化点评，支持语音播报与屏幕叠加。

支持三种运行环境：

| 环境 | 推理后端 | 语音 | 说明 |
|---|---|---|---|
| Windows 10/11 | ultralytics（PyTorch） | SAPI5 | 原开发环境 |
| Linux 电脑 | ultralytics（PyTorch） | espeak-ng | 有 NVIDIA 显卡更佳 |
| Jetson Nano（JetPack 4.6） | TensorRT | espeak-ng | 摄像头用 Astra Pro Plus 的 RGB 流 |

> 注意：Jetson Nano 的 Python 3.6 装不上 ultralytics 8.x / PyTorch 2.x。
> 在 Nano 上请用 ONNX + TensorRT 后端（见下文「Jetson 部署」）。

---

## 目录

- [效果](#效果)
- [功能特性](#功能特性)
- [快速开始](#快速开始)
- [推理后端](#推理后端)
- [Jetson 部署（Astra Pro Plus）](#jetson-部署astra-pro-plus)
- [配置说明](#配置说明)
- [动作与判定规则](#动作与判定规则)
- [目录结构](#目录结构)
- [测试](#测试)
- [已知限制](#已知限制)
- [许可与致谢](#许可与致谢)

---

## 效果

```
[校准] 深蹲：自适应阈值完成：UP=168° DOWN=107°（站立角中位数 178°，UP=站立-10°，DOWN=站立×60%）
[Event] 第1次 squat side=right min_angle=83.9° 用时0.80s 提示音=ok
[LLM] 首字 0.53s，总计 0.76s
[LLM] 深蹲 第1次（右侧，min=84°）-> 下蹲太浅了，再往下蹲点
[统计] 已写入 stats/daily.csv（今天已完成：squat 1 个（最深 84°））
结束：处理 359 帧，用时 8.0s，平均 44.8 FPS（推理 20 ms/帧）；深蹲 1 次
```

窗口内会叠加显示：骨架连线、计数、当前膝角/肘角、LLM 点评文字。

---

## 功能特性

| 特性 | 说明 |
|---|---|
| **多动作并行** | 深蹲 / 哑铃弯举 / 站立 / 举手，`RuleEngine` 统一注册，同一帧各引擎独立计算 |
| **精确计数** | 关节角阈值 + 四状态机（站/下降/蹲底/上升），杜绝反复抖动重复计数 |
| **抗噪** | Hampel 单帧跳变抑制 + 零相位中值，互不干扰 |
| **自适应阈值** | 开场 3 秒静止校准，UP = 站立角 − 10°，DOWN = 站立角 × 60% |
| **多人场景** | IoU 跟踪 + 迟滞锁定目标；真有多人时自动作废进行中的动作 |
| **左右串位保护** | 髋/膝左右顺序连续 8 帧相反即暂停计数并提示 |
| **LLM 点评** | OpenAI 兼容接口（DeepSeek / Ollama），流式输出、会话记忆 |
| **语音播报** | Windows SAPI5 / Linux espeak-ng，`m` 键静音 |
| **数据落盘** | `logs/session_YYYYMMDD.log` + `stats/daily.csv` |
| **多推理后端** | ultralytics / ONNX Runtime / TensorRT，配置文件或 `--backend` 切换 |

---

## 快速开始

### 安装（Linux / Windows 电脑）

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # base + ultralytics
# Windows 另加：
pip install -r requirements/windows.txt
```

### 运行

```bash
# 方式一：包入口（推荐）
PYTHONPATH=src python -m pose_squat_coach

# 方式二：兼容入口（等价）
python pose_squat.py

# 列出摄像头设备（Linux / Jetson）
PYTHONPATH=src python -m pose_squat_coach --list-cameras

# 指定设备或视频
PYTHONPATH=src python -m pose_squat_coach --source /dev/video0
PYTHONPATH=src python -m pose_squat_coach --source demo.mp4 --no-show --no-voice
```

### 快捷键

| 键 | 作用 |
|---|---|
| `q` | 退出 |
| `r` | 计数归零 |
| `c` | 重新校准阈值 |
| `s` | 截图（存 `snapshots/`） |
| `m` | 静音 / 取消静音 |

### 接入 LLM（可选）

```bash
export LLM_API_KEY="sk-..."        # Windows CMD: set LLM_API_KEY=sk-...
PYTHONPATH=src python -m pose_squat_coach
```

未配置 Key 时程序照常运行，只是点评换成内置文案。API Key 只从环境变量读取，不写进配置文件。

---

## 推理后端

`runtime.backend` 可选 `auto` / `ultralytics` / `onnx` / `tensorrt`，也可以用 `--backend` 临时指定。

| 后端 | 依赖 | 适用 |
|---|---|---|
| `ultralytics` | torch + ultralytics | Windows / Linux 电脑 |
| `onnx` | onnxruntime | 有 onnxruntime 的环境 |
| `tensorrt` | TensorRT + pycuda | Jetson Nano / JetPack 4.6 |

`auto` 的尝试顺序：ultralytics → onnx → tensorrt。

模型文件在 `configs/config.yaml` 的 `model` 段配置：

```yaml
model:
  path: yolov8n-pose.pt                  # ultralytics
  onnx_path: models/yolov8n-pose.onnx    # ONNX
  engine_path: models/yolov8n-pose.engine  # TensorRT
```

---

## Jetson 部署（Astra Pro Plus）

### 1. 摄像头

Astra Pro Plus 的 **RGB 流是标准 UVC 设备**（`lsusb` 里是 `2bc5:060f`），在 JetPack 上通常枚举为
`/dev/video0`，支持 640×480 / 1280×720 / 1920×1080 @30fps（MJPG）。深度流走 OpenNI，本项目不用。

```bash
sudo apt install v4l-utils
v4l2-ctl --list-devices
PYTHONPATH=src python3 -m pose_squat_coach --list-cameras
```

确认设备后，`configs/config.yaml` 里设置：

```yaml
runtime:
  camera_device: /dev/video0
  camera_width: 640
  camera_height: 480
  camera_fourcc: MJPG
```

### 2. 导出 ONNX（在 PC 上）

```bash
python scripts/export_onnx.py --model yolov8n-pose.pt --imgsz 640 --opset 12
```

把生成的 `yolov8n-pose.onnx` 拷到板子的 `models/` 目录。**必须用 opset 12**：
TensorRT 8.2 解析不了 ultralytics 默认的 opset 20。

### 3. 构建 TensorRT 引擎（在板子上）

```bash
bash scripts/build_engine.sh models/yolov8n-pose.onnx models/yolov8n-pose.engine
```

### 4. 安装 pycuda

TensorRT 的 Python 绑定需要 pycuda。JetPack 4.6 没有现成的 arm64 轮子，需要源码编译：

```bash
sudo apt install python3-dev
export CUDA_ROOT=/usr/local/cuda-10.2
export PATH=$CUDA_ROOT/bin:$PATH
pip install pycuda==2019.1.2
```

编译需要几分钟。装好后 `python3 -c "import pycuda.autoinit"` 不报错即可。

### 5. 运行

```bash
PYTHONPATH=src python3 -m pose_squat_coach --backend tensorrt --source /dev/video0
```

无窗口自检（适合先验证链路）：

```bash
PYTHONPATH=src python3 -m pose_squat_coach --backend tensorrt --source /dev/video0 \
    --no-show --no-voice --max-seconds 10
```

### 6. 语音（可选）

```bash
sudo apt install espeak-ng
PYTHONPATH=src python3 -m pose_squat_coach --test-voice
```

---

## 配置说明

所有参数集中在 `configs/config.yaml`，**API Key 只从环境变量读取**。

```yaml
model:
  path: yolov8n-pose.pt
  onnx_path: models/yolov8n-pose.onnx
  engine_path: models/yolov8n-pose.engine

runtime:
  backend: auto
  source: auto
  camera_device: /dev/video0
  camera_width: 640
  camera_height: 480
  camera_fourcc: MJPG

exercises:
  squat:
    adaptive: true
    min_rep_frames: 6
  curl:
    min_kp: 6
    down_angle: 60
    up_angle: 150

llm:
  base_url: https://api.deepseek.com/v1
  model: deepseek-chat
  stream: true
  timeout_sec: 15
```

也可以用 `POSE_CONFIG=/path/to/config.yaml` 指定另一份配置。

---

## 动作与判定规则

| 动作 | 关节 | 判据 | 计数方式 |
|---|---|---|---|
| 深蹲 | 髋-膝-踝 | 膝角 < DOWN 视为蹲底，回到 > UP 记一次 | 状态机 + 最少持续帧数 |
| 哑铃弯举 | 肩-肘-腕 | 肘角 < 60° 视为到位，回到 > 150° 记一次 | 单侧择高置信 |
| 站立 | 髋-膝-踝 | 膝角 > 160° 视为站立 | 状态提醒型，5 秒内只报一次 |
| 举手 | 肩-肘-腕 | 手腕高出肩膀 ≥ 0.6×上臂长 | 状态提醒型，5 秒内只报一次 |

**深度指标**：深蹲取整轮采样的中值再求最小（零相位），避免单帧噪声把“半蹲”读成“标准”。
可用 `scripts/depth_calib.py` 做两点标定（站立 180° / 椅子坐姿 90°）。

---

## 目录结构

```text
.
├── configs/config.yaml          # 配置
├── src/pose_squat_coach/        # 主包
│   ├── app.py                   #   主循环 / HUD / 命令行
│   ├── config.py                #   配置加载
│   ├── voice.py                 #   语音（SAPI5 / espeak-ng）
│   ├── stats.py                 #   日志与每日统计
│   ├── camera/                  #   摄像头（V4L2 / DSHOW）与设备发现
│   ├── inference/               #   推理后端：ultralytics / ONNX / TensorRT
│   ├── rules/                   #   动作规则引擎
│   ├── tracking/                #   多人选择、NMS、左右串位检测
│   ├── feedback/                #   LLM 点评
│   └── ui/                      #   中文文字叠加
├── scripts/                     # 评估、标注、训练、标定、导出、构建引擎
├── tests/                       # pytest 用例
├── docs/                        # 技术博客与复盘
├── requirements/                # 按平台拆分的依赖
└── models/                      # 模型文件（gitignore）
```

---

## 测试

```bash
PYTHONPATH=src python -m pytest tests -q
```

覆盖：关节角计算、状态机计数、抗噪滤波、帧数门槛、深度标定、多人选择与跟踪、
YOLO pose 标签编解码、手写 IoU / NMS / Soft-NMS、日志双写、摄像头断线重连、语音队列。

---

## 已知限制

- **单目 2D 深度**：换分辨率会带来约 10° 的绝对角度漂移，需要 `scripts/depth_calib.py` 标定。
- **正面机位前缩**：大腿朝镜头时深度读数偏浅，建议侧前方 45° 架机位。
- **Nano 性能**：实测 640×480 摄像头 + TensorRT 端到端约 9.2 FPS（含前处理/后处理约 76 ms/帧；
  其中 TensorRT 引擎本身约 56 ms）。4GB 内存下建议 `imgsz: 640` 起步，构建引擎时
  `workspace` 不要超过 1024。想更快可以把输入降到 416 并重建引擎（计数仍可用，
  但关键点精度会下降）。
- **ONNX 导出**：必须 `--opset 12`，否则 TensorRT 8.2 解析失败。
- **pycuda**：JetPack 4.6 需要源码编译，首次部署耗时较长。

---

## 许可与致谢

- 本仓库代码以 **AGPL-3.0** 发布，见 [LICENSE](LICENSE)。
- 姿态估计依赖 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0），
  由 `requirements.txt` 通过 pip 安装，本仓库不携带其源码。
- 动作规则引擎、LLM 反馈链路、工具链、测试与文档为本项目原创。
