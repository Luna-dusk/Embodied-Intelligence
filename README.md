# 姿态识别健身教练 · YOLOv8-Pose + 规则引擎 + LLM 反馈

用摄像头（或视频）实时识别深蹲、哑铃弯举、站立、举手四个动作，**按关节角度与状态机精确计数**，
再由 LLM 根据结构化事件给出不超过 40 字的个性化点评，支持语音播报与屏幕叠加。

> 这是「YOLO 视觉识别学习路线」的结业项目：从关键点检测 → 几何规则 → 事件 → LLM 反馈的完整闭环。

---

## 目录

- [效果](#效果)
- [功能特性](#功能特性)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [动作与判定规则](#动作与判定规则)
- [架构](#架构)
- [实测数据](#实测数据)
- [已知限制](#已知限制)
- [测试](#测试)
- [目录结构](#目录结构)
- [常见问题](#常见问题)
- [后续计划](#后续计划)
- [许可与致谢](#许可与致谢)
- [复现实测数据](#复现实测数据)

---

## 效果

```
[校准] 深蹲：自适应阈值完成：UP=168° DOWN=107°（站立角中位数 178°，UP=站立-10°，DOWN=站立×60%）
[Event] 第1次 squat side=right min_angle=83.9° 用时0.80s 提示音=ok
[LLM] 首字 0.53s，总计 0.76s
[LLM] 深蹲 第1次（右侧，min=84°）-> 下蹲太浅了，再往下蹲点
[统计] 已写入 stats\daily.csv（今天已完成：squat 1 个（最深 84°））
结束：处理 359 帧，用时 8.0s，平均 44.8 FPS（推理 20 ms/帧）；深蹲 1 次
```

窗口内会叠加显示：骨架连线、计数、当前膝角/肘角、LLM 点评文字。

---

## 功能特性

| 特性 | 说明 |
|---|---|
| **多动作并行** | 深蹲 / 哑铃弯举 / 站立 / 举手，`RuleEngine` 统一注册，同一帧各引擎独立计算 |
| **精确计数** | 关节角阈值 + 四状态机（站/下降/蹲底/上升），杜绝反复抖动重复计数 |
| **抗噪** | Hampel 单帧跳变抑制（计数路径）+ 零相位中值（深度路径），互不干扰 |
| **自适应阈值** | 开场 3 秒静止校准，UP = 站立角 − 10°，DOWN = 站立角 × 60% |
| **多人场景** | IoU 跟踪 + 迟滞锁定目标，旁边有人经过不会串人；真有多人时自动作废进行中的动作 |
| **LLM 点评** | OpenAI 兼容接口（DeepSeek / Ollama），流式输出、会话记忆、跨会话上下文 |
| **语音播报** | Windows SAPI5 中文播报，`m` 键随时静音 |
| **数据落盘** | `logs/session_YYYYMMDD.log` 全过程日志 + `stats/daily.csv` 每日统计 |
| **降级兜底** | 无 API Key / 网络异常时自动退回内置规则点评，不阻塞画面 |

---

## 快速开始

### 环境要求

- Windows 10/11，Python 3.10+
- 有 NVIDIA 显卡更佳（CPU 也能跑，帧率约 1/3）

### 安装

```powershell
conda create -n yolov8 python=3.11 -y
conda activate yolov8
pip install -r requirements.txt
```

### 运行

```powershell
# 摄像头实时（默认）
python pose_squat.py

# 视频文件（按原始分辨率显示，超出屏幕自动等比缩小）
python pose_squat.py --source 素材视频.mp4

# 只测某个动作
python pose_squat.py --source demo.mp4 --action-mode curl

# 无窗口批处理（适合跑评测）
python pose_squat.py --source demo.mp4 --no-show --no-voice
```

### 接入 LLM（可选）

```powershell
# 云端（DeepSeek）
$env:LLM_API_KEY="sk-..."
python tools\llm_check.py --repeat 2 --stream     # 先自检

# 本地 Ollama（无需 Key）
ollama run qwen2.5:3b
python tools\llm_check.py --base-url http://localhost:11434/v1 --model qwen2.5:3b --key ollama
```

未配置 Key 时程序照常运行，只是点评换成内置文案。

### 快捷键

| 键 | 作用 |
|---|---|
| `q` | 退出 |
| `r` | 计数归零 |
| `c` | 重新校准阈值 |
| `s` | 截图（存 `snapshots/`） |
| `m` | 静音 / 取消静音 |

---

## 配置说明

所有参数集中在 `config.yaml`，**API Key 只从环境变量读取，绝不写进配置文件**。

```yaml
model:
  path: yolov8n-pose.pt        # 也可换成自己微调的权重

runtime:
  imgsz: 640                   # 推理分辨率；416/640/960 延迟几乎相同，640 关键点更准
  person_conf: 0.35            # 检测框置信度阈值
  person_lost_frames: 5        # 跟丢后保持目标的帧数
  person_switch_frames: 6      # 连续多少帧指向新目标才换人
  camera_width: 960
  camera_height: 540
  display_height: 720          # 摄像头窗口固定高度（宽度按画面比例自动算）

pose:
  min_kp: 8                    # 完整人形门槛（各动作可单独覆盖）
  angle_spike_deg: 25.0        # Hampel 跳变阈值
  depth_median_window: 3       # 深度零相位中值窗口

exercises:
  squat:
    adaptive: true             # 开场 3 秒自适应校准
    min_rep_frames: 6          # 动作最少持续帧数
  curl:
    min_kp: 6                  # 弯举只需肩/肘/腕
    down_angle: 60
    up_angle: 150

llm:
  base_url: https://api.deepseek.com/v1
  model: deepseek-chat
  stream: true
  timeout_sec: 15
```

---

## 动作与判定规则

| 动作 | 关节 | 判据 | 计数方式 |
|---|---|---|---|
| 深蹲 | 髋-膝-踝 | 膝角 < DOWN 视为蹲底，回到 > UP 记一次 | 状态机 + 最少持续帧数 |
| 哑铃弯举 | 肩-肘-腕 | 肘角 < 60° 视为到位，回到 > 150° 记一次 | 单侧择高置信 |
| 站立 | 髋-膝-踝 | 膝角 > 160° 视为站立 | 状态提醒型，5 秒内只报一次 |
| 举手 | 肩-肘-腕 | 手腕高出肩膀 ≥ 0.6×上臂长 | 状态提醒型，5 秒内只报一次 |

**深度指标**：深蹲取整轮采样的中值再求最小（零相位），避免单帧噪声把“半蹲”读成“标准”。
可用 `tools/depth_calib.py` 做两点标定（站立 180° / 椅子坐姿 90°）把读数校到真实角度。

---

## 架构

```text
┌──────────────┐   frames   ┌──────────────────┐   events   ┌─────────────────┐
│ Camera/Video │ ─────────▶ │ YOLOv8-Pose 推理  │ ─────────▶ │ RuleEngine ×N    │
│ (后台线程)    │            │ imgsz=640         │            │ 角度+状态机+抗噪  │
└──────────────┘            └──────────────────┘            └────────┬────────┘
                                                                     │ 结构化事件
                      ┌──────────────────────────────────────────────┴────┐
                      │  event_queue (线程安全) + 冷却/过期判断             │
                      └───────────────┬───────────────────────────────────┘
                                      ▼
                        ┌──────────────────────────┐
                        │ LLM Worker（独立线程）     │
                        │ 流式 + 会话记忆 + 今日累计 │
                        └────────────┬─────────────┘
                                     ▼
                    ┌────────────────────────────────┐
                    │ OpenCV 叠加显示 + TTS 语音播报   │
                    │ + 日志落盘 + 每日统计 CSV        │
                    └────────────────────────────────┘
```

关键设计：**视觉线程与 LLM 线程完全分离**，LLM 再慢也不会卡画面。

---

## 实测数据

测试环境：RTX 5060 Laptop / i7 / 素材视频 720×1280。

| 动作 / 指标 | 人工真值 | 程序识别 | 误差 | 测试视频 |
|---|---|---|---|---|
| 深蹲 | 72 | **72** | 0 | 素材视频（深蹲）.mp4（4302 帧 / 2.4 分钟） |
| 开合跳 | 23 | **23** | 0 | 素材视频（开合跳1）.mp4（723 帧 / 24 秒） |
| 高抬腿（左右合计） | 58 | 55 | −3 | 素材视频（高抬腿）.mp4（806 帧 / 27 秒） |
| 哑铃弯举 | 11 | 10 | −1 | 素材视频（哑铃弯举）.mp4（964 帧 / 32 秒） |
| 弯腿（浅蹲） | 12 | 13 | +1（开头抖动多计） | 素材视频（浅蹲）.mp4（807 帧 / 27 秒） |

| 性能指标 | 结果 |
|---|---|
| 完整人形率（弯举视频） | **99.1%** |
| 关键点推理耗时 | 12–13 ms/帧 |
| 无窗口吞吐 | 60–80 FPS |
| 带窗口吞吐 | ~25 FPS（约实时） |
| LLM 首字延迟 | 0.38–0.88 s |
| LLM 整句耗时 | 0.59–1.24 s |

> 所有数字都对应一段具体视频和一个人工真值，可复跑验证：
> `python pose_squat.py --source "素材视频（深蹲）.mp4" --no-show --no-voice`
>
> 分辨率对计数几乎无影响：416 / 640 / 960 都能数到 72。
> 但**深度读数**跨分辨率最大差 10.6°（单目 2D 的固有限制），需标定后使用绝对值。

---

## 已知限制

诚实记录，避免误用：

1. **深度未闭环**：不同分辨率/机位下膝角读数差 10° 量级，绝对精度需用标定视频校验；
2. **弯举差 1 次**：视频末尾手臂只回到 148°（UP=150），两次弯举被合并；已知原因，未修；
3. **`--action-mode all` 有交叉误计**：深蹲时可能被记为弯举（实测 8 次），建议按 `legs` / `arms` 分模式测试；
4. **微调模型泛化不足**：用 294 帧伪标签 + 40 帧人工修正训练的权重，在未见场景下完整人形率从 0.975 掉到 0.816，暂未启用；
5. **依赖 2D 单目**：正面拍摄时大腿前缩会让深度偏浅，深蹲建议侧前方 45°。
6. **多动作交叉误计（已修复）**：旧判据只看「整轮里两腿各自的最低角」，高抬腿是左右交替、
   两腿先后都会弯到 80°，于是 55 次抬腿会给深蹲引擎贡献 18 次假计数。
   现在改用**相位判据**：最深那一刻，另一条腿若离它自己的最低点还差 15° 以上
   （`both_legs_lag_deg`）、且左右差超过 20°（`symmetry_tol_deg`），判为单腿动作、静默不计。
   实测高抬腿视频：**深蹲误计 18 → 0**，深蹲视频 72 → **72**（无误杀）。
7. **弓步时左右膝关键点串位**：双腿在画面上交叠时，模型会把同一膝盖判给左右两侧，
   导致膝角失真。属模型层面局限（COCO 训练集缺少此类遮挡样本），需专门数据微调才能根治。
8. **ONNX 暂未采用**：已实现导出与对比（`tools/export_onnx.py`），但本机 GPU 版
   ONNX Runtime 因 CUDA/cuDNN 版本不匹配回落到 CPU，实测 31.3 ms/帧，慢于 PyTorch 的 9.4 ms/帧。
   项目推理仅占链路一小部分（30 FPS 采集下余量充足），故暂不引入；边缘端部署再考虑 TensorRT EP。


---

## 测试

```powershell
python -m pytest test_pose_rules.py test_pose_squat_runner.py test_person_select.py `
                 test_batch_c.py test_session_stats.py test_reconnect.py `
                 test_voice.py -q
```

**61 个用例**，覆盖：

- 关节角计算、状态机计数、抗噪滤波、帧数门槛、深度标定
- 多人选择与跟踪迟滞
- YOLO pose 标签编解码、手写 IoU / NMS / Soft-NMS
- 日志双写、每日统计合并写
- 摄像头断线重连（注入假 capture）、语音队列顺序与背压

### 辅助工具

| 工具 | 用途 |
|---|---|
| `tools/eval_pose.py` | 关键点质量评估（完整人形率、抖动、FPS） |
| `tools/make_pose_dataset.py` | 视频 → YOLO pose 数据集 + 自动挑难帧 |
| `tools/import_xany_labels.py` | 导回 X-AnyLabeling 的人工修正 |
| `tools/train_pose.py` | 微调训练（支持 `--freeze` / `--lr0` 防过拟合） |
| `tools/sweep_curl.py` | 弯举阈值网格搜索 |
| `tools/depth_calib.py` | 深度两点标定 |
| `tools/llm_check.py` | LLM 连通性自检 |

---

## 目录结构

```text
.
├── pose_squat.py              # 主程序：采集 → 推理 → 规则 → LLM → 显示
├── config.py / config.yaml    # 配置默认值与用户配置
├── pose_rules/                # 动作规则引擎
│   ├── base.py                #   状态机、抗噪滤波、校准、骨架绘制
│   ├── squat.py / curl.py     #   深蹲 / 弯举（计数型）
│   ├── stand.py / hand_raise.py  # 站立 / 举手（提醒型）
│   ├── registry.py            #   注册与配置分发
│   └── labels.py              #   YOLO pose 标签编解码
├── person_select.py           # 多人选择与 IoU 跟踪
├── nms.py                     # 手写 IoU / NMS / Soft-NMS
├── session_stats.py           # 日志落盘 + 每日统计
├── voice.py                   # TTS 播报
├── tools/                     # 评估、标注、训练、标定工具
├── tests 7 个文件              # 61 个用例
└── logs/ stats/ snapshots/    # 运行时产物（gitignore）
```

---

## 常见问题

**Q：窗口显示不出来？**
命令里带了 `--no-show`。去掉即可。

**Q：一直提示「未检测到完整人形」？**
后退到 1.5–2 米让全身入镜；提示会直接告诉你缺的是头还是脚。

**Q：计数偏少？**
先确认没戴遮挡关节的宽松衣服；再按下 `c` 重新校准；弯举类快速动作可适当减小 `min_rep_sec`。

**Q：LLM 没反应？**
先跑 `python tools\llm_check.py`，它会直接告诉你 Key 无效、地址不通还是模型名错误。没有 Key 不影响计数。

**Q：CPU 能跑吗？**
可以，约 15–20 FPS，建议 `imgsz: 416`。

---

## 后续计划

- [x] ONNX 导出 + onnxruntime 对比（结论：本机不采用，见「已知限制 8」）
- [x] 摄像头断线自动重连、显存不足自动降级（`CameraSource` 重连 + OOM 后切 CPU）
- [x] 结业复盘：对照 70 天路线逐条自评 → [结业复盘.md](结业复盘.md)
- [ ] 更多场景数据微调，提升跨环境泛化
- [x] 交叉误计抑制：深蹲加「两腿同时性（相位）」判据，高抬腿误计 18 → 0
- [x] 技术博客 A（计数）：[从 84% 误判到 98.3%：一个实时动作计数器的六个坑](技术博客-动作计数.md)
- [x] 技术博客 B（全景）：[从关键点到教练话术：一个「视觉 × LLM」健身应用的全景](技术博客-项目全景.md)

---

## 许可与致谢

- 本仓库代码以 **AGPL-3.0** 发布，见 [LICENSE](LICENSE)。
- 姿态估计依赖 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0），由 `requirements.txt` 通过 pip 安装，本仓库不携带其源码。
- 动作规则引擎、LLM 反馈链路、工具链、测试与文档为本项目原创。

## 复现实测数据

仓库不包含素材视频与模型权重（体积原因）。要复跑 README 里的计数对比：

1. 把 `yolov8n-pose.pt` 放到仓库根目录（首次运行 `ultralytics` 也会自动下载）；
2. 按 README「实测数据」表里标注的时长与动作录制视频，或用 `tools/make_pose_dataset.py` 生成数据集；
3. `python pose_squat.py --source 你的视频.mp4 --no-show --no-voice --action-mode squat`。
