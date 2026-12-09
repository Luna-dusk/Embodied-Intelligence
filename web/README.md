# 网页看板：实时摄像头 + YOLO 姿态 + DeepSeek 点评

## 文件在哪

| 文件 | 作用 |
|---|---|
| `web/server.py` | 电脑上运行的网页服务：拉取摄像头画面、跑 YOLO、显示计数和点评 |
| `web/board_stream.py` | 板子上运行的 MJPEG 共享服务：把 Astra 的 RGB 流共享给电脑 |
| `web/static/` | 网页界面（HTML / CSS / JS） |
| `web/.env` | **DeepSeek API Key 填在这里**（已被 gitignore） |
| `web/.env.example` | Key 的示例格式 |

## 填 DeepSeek Key

打开 `web/.env`，把 Key 填在等号后面：

```ini
LLM_API_KEY=sk-你的Key
```

保存后重启 `server.py` 生效。没有 Key 也能用，点评会退回内置规则。

## 启动板子的摄像头共享

先把 `web/` 同步到板子（仓库里已经有板子的副本 `~/embodied-ai/pose-squat-coach`），然后在板子上：

```bash
cd ~/embodied-ai/pose-squat-coach
python3 web/board_stream.py --device /dev/video0 --port 8080
```

板子会打印访问地址，通常是：

```
http://192.168.55.1:8080/stream.mjpg    # USB 直连
http://10.42.0.108:8080/stream.mjpg     # 网线共享
```

可以先用浏览器或 `curl` 确认能看到画面：

```bash
curl -s http://192.168.55.1:8080/snapshot.jpg -o /tmp/snap.jpg
```

## 启动电脑上的网页看板

```bash
cd "/home/violet/Linux/Embodied Intelligence/pose-squat-coach"
python web/server.py
```

默认会拉板子的 `http://192.168.55.1:8080/stream.mjpg`；连不上时自动退回电脑摄像头 `0`。
也可以手动指定：

```bash
python web/server.py --source 0                        # 电脑自带摄像头
python web/server.py --source http://192.168.55.1:8080/stream.mjpg
python web/server.py --backend onnx                    # 用 ONNX 后端
```

然后打开：

```
http://127.0.0.1:8000
```

## 页面上有什么

- 实时画面（MJPEG，约 20–25 FPS 推送到浏览器）
- 姿态骨架、深蹲计数、当前关节角
- 人数、FPS、左右腿串位提示
- DeepSeek 点评（或内置规则点评）
- 「计数清零」「重新校准」按钮

## 说明

- 电脑上跑的是 ultralytics 后端（有 NVIDIA 显卡时约 20–40 FPS），所以网页看板比板子本机跑快。
- 板子只负责推流，CPU 占用很低；推理在电脑上完成。
- 也可以不依赖电脑，直接在板子上跑 `server.py --backend tensorrt --source /dev/video0`，
  但帧率约 9 FPS，且需要板子的 Python 3.6 环境。
- `.env` 不进 git；不要把 Key 写进 `server.py` 或 `configs/config.yaml`。
