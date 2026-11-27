# -*- coding: utf-8 -*-
"""pose_squat.py —— 基于 YOLOv8-Pose 的动作计数 + LLM 实时教练（主程序）。

结构
----
    config.yaml          阈值 / 模型路径 / LLM 参数 / 运行时段（API Key 不在其中）
    config.py            配置加载；API Key 只从环境变量 LLM_API_KEY 读
    voice.py             语音播报（Windows SAPI5，后台线程，离线；失败自动降级）
    pose_rules/          计数规则：基类 BaseRuleEngine + 各动作子类
      ├─ base.py         通用状态机 / 几何工具 / 骨架绘制
      ├─ squat.py        深蹲专属（阈值、点评措辞、提示词）
      └─ registry.py     动作注册表 + create_engine
    pose_squat.py        本文件：取流 / 推理 / 画图，串起上面的模块

运行时仍然是「生产者 / 消费者」，主线程与 LLM 完全解耦：
    主线程：取流 -> YOLO 姿态推理 -> 各规则引擎计数 -> 绘制
    计数 +1 时 put 事件 -> llm_worker 线程 -> 冷却判断 -> 调 LLM -> 文字入队
    主线程每帧检查反馈队列，有文字就叠加到画面上。

运行（Windows）::

    conda activate yolov8
    cd /d pose-squat-coach

    # API Key 只走环境变量（不写进 config.yaml）；不配或调用失败会自动用规则兜底。
    set LLM_API_KEY=sk-xxxx
    python pose_squat.py

    # 常用调试参数（命令行优先于 config.yaml 的 runtime 段）
    python pose_squat.py --source 1 --flip                # 换摄像头 + 镜像
    python pose_squat.py --source 动作视频.mp4 --no-show  # 跑视频、不开窗口（复盘/评测）
    python pose_squat.py --source 动作视频.mp4 --no-show --csv reps.csv --max-seconds 120

    # 语音播报（开关在 config.yaml 的 voice 段；--no-voice 可临时静音）
    python pose_squat.py --test-voice                     # 只播一句测试，不打开摄像头

退出：在视频窗口里按 q 键；无头模式跑完视频自动退出。
"""

import argparse
import collections
import csv
import json
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

from config import get_llm_api_key, load_config
from session_stats import SessionStats, enable_file_log
from ultralytics import YOLO

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
import person_select
from person_select import PersonSelector, pick_person_tracked
from side_check import SideSanity
from pose_rules import SIDE_CN, create_engine
from pose_rules.base import SKIP_REASON_CN
from voice import BeepPlayer, VoiceEngine

# 两个队列 + 一个停止信号：主线程 与 LLM 线程 的桥梁
event_queue = queue.Queue()       # 主线程 -> LLM 线程：事件（每完成一次动作一条）
feedback_queue = queue.Queue()    # LLM 线程 -> 主线程：反馈文字
STOP = threading.Event()


# ====================== 动作模式（全局开关）======================
# 想切换“算哪个部位”，改这一行即可（不用动 config.yaml）：
#   "legs"       只算腿   -> 深蹲 + 站立
#   "arms"       只算手臂 -> 哑铃弯举 + 举手
#   "squat"      只算腿   -> 深蹲
#   "curl"       只算手臂 -> 哑铃弯举
#   "stand"      只算腿   -> 站立
#   "hand_raise" 只算手臂 -> 举手
#   "all"        腿 + 手臂 -> 深蹲 + 站立 + 哑铃弯举 + 举手
#   "auto"       用 config.yaml 里的 active_exercises（默认）
ACTION_MODE = "auto"

# ACTION_MODE -> 要启用的动作名列表（引擎名即 pose_rules/registry.py 里的注册名）
ACTION_MODE_PRESETS = {
    "legs": ["squat", "stand"],
    "arms": ["curl", "hand_raise"],
    "squat": ["squat"],
    "curl": ["curl"],
    "stand": ["stand"],
    "hand_raise": ["hand_raise"],
    "jumping_jack": ["jumping_jack"],
    "shallow_squat": ["shallow_squat"],
    "cardio": ["jumping_jack", "high_knee"],
    "high_knee": ["high_knee"],
    "all": ["squat", "stand", "curl", "hand_raise"],
    "auto": None,                 # None -> 交给 config.yaml 的 active_exercises
}


def resolve_active_exercises(cfg, mode=None):
    """把 ACTION_MODE 解析成“要启用哪些动作”的名字列表。

    mode=None 时用全局 ACTION_MODE；"auto" / 未配置 / 未知值 -> 回退到
    config.yaml 的 active_exercises，再兜底 ["squat"]。
    """
    mode = ACTION_MODE if mode is None else mode
    names = ACTION_MODE_PRESETS.get(mode)
    if names:
        return list(names)

    # 支持任意组合：--action-mode squat,high_knee 或 squat+high_knee
    if mode not in (None, "auto") and isinstance(mode, str):
        parts = [p.strip() for p in mode.replace("+", ",").replace(" ", ",").split(",") if p.strip()]
        if parts:
            from pose_rules import create_engine
            known, unknown = [], []
            for name in parts:
                try:
                    create_engine(name, cfg)      # 能建出来才算合法动作
                    known.append(name)
                except Exception:
                    unknown.append(name)
            if unknown:
                print("[Warn] 未知动作：{}".format("、".join(unknown)))
            if known:
                print("[动作] 指定组合：{}".format(" + ".join(known)))
                return known

    if mode not in ACTION_MODE_PRESETS:
        print("[Warn] 未知 ACTION_MODE={!r}，回退到 config.yaml 的 active_exercises。".format(mode))
    names = cfg.get("active_exercises") or ["squat"]
    return list(names)


# ====================== 输入源 ======================
class CameraSource:
    """摄像头：后台线程只保留「最新一帧」。

    直接在主循环里 cap.read() 时，一旦推理比采集慢，驱动缓冲会持续积压旧帧，
    画面上的动作会比真实动作慢半秒以上。这里让采集线程不断取帧并覆盖最新帧，
    主循环永远只拿最新的一帧。
    """

    is_live = True

    def __init__(self, index=0, width=640, height=480, fourcc="MJPG"):
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        # 记住打开参数，断线重连时要用同样的一组重新打开
        self.index, self._backend = index, backend
        self._want = (width, height, fourcc)
        self.reconnects = 0
        self.cap = cv2.VideoCapture(index, backend)
        try:
            # 先定 FOURCC 再定分辨率：不指定格式时，很多相机给的是又软又糊的一路。
            if fourcc:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if not self.cap.isOpened():
            raise RuntimeError("无法打开摄像头 {}！请检查是否被占用，或把索引改成 1 / 2 再试。".format(index))
        # 记录相机实际给出的采集分辨率（设置不生效时会和请求值不同），启动日志会打印。
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height or 0)
        self._frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self):
        lost_since = 0.0          # 连续读不到帧的起始时刻
        dark_since = 0.0          # 连续全黑的起始时刻
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                now = time.time()
                if not lost_since:
                    lost_since = now
                # 设备被禁用时 read() 每次可能阻塞近 1 秒，所以按"时间"判定而不是帧数
                if now - lost_since >= 1.0:
                    lost_since = 0.0
                    if self._reopen():
                        self.reconnects += 1
                        print("[相机] 已重新连接（第 {} 次）".format(self.reconnects))
                time.sleep(0.01)
                continue

            # 摄像头被禁用/拔掉时，驱动往往不返回 False，而是持续给全黑帧。
            # 只看 ok 会一直"显示黑屏但认为一切正常"，所以用亮度兜底。
            if float(frame.mean()) < 3.0:
                now = time.time()
                if not dark_since:
                    dark_since = now
                if now - dark_since >= 1.5:
                    dark_since = 0.0
                    if self._reopen():
                        self.reconnects += 1
                        print("[相机] 检测到黑屏，已重新连接（第 {} 次）".format(self.reconnects))
                with self._lock:
                    self._frame = frame
                time.sleep(0.01)
                continue

            lost_since = 0.0
            dark_since = 0.0
            with self._lock:
                self._frame = frame

    def _reopen(self):
        """掉线后重建采集对象；成功返回 True。"""
        try:
            self.cap.release()
        except Exception:
            pass
        time.sleep(0.3)
        try:
            self.cap = cv2.VideoCapture(self.index, self._backend)
            if not self.cap.isOpened() and self._backend != cv2.CAP_ANY:
                # DSHOW 在设备刚恢复时可能按索引打不开，退回默认后端（MSMF）再试一次
                self.cap.release()
                self.cap = cv2.VideoCapture(self.index)
            width, height, fourcc = self._want
            if fourcc:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return bool(self.cap.isOpened())
        except Exception:
            return False

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def reopen(self):
        """外部主动重连（预留接口）。"""
        return self._reopen()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass


class VideoFileSource:
    """视频文件：顺序读取，读到结尾返回 None（用于复盘 / 评测）。"""

    is_live = False

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开视频文件：{}".format(path))
        self.path = path
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


def make_source(spec, cfg):
    """按 --source / config.yaml 的 runtime.source 建输入源。"""
    token = str(spec).strip()
    if token.isdigit():
        runtime = cfg.get("runtime") or {}
        return CameraSource(
            int(token),
            width=int(runtime.get("camera_width") or 640),
            height=int(runtime.get("camera_height") or 480),
            fourcc=str(runtime.get("camera_fourcc") or "MJPG"),
        )
    return VideoFileSource(token)


WINDOW_NAME = "Pose Squat Counter"

def screen_workarea(fallback=(1920, 1080)):
    """返回可用屏幕尺寸（粗略扣掉标题栏/任务栏）。拿不到就返回兜底值。"""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        width = int(user32.GetSystemMetrics(0))
        height = int(user32.GetSystemMetrics(1))
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    return fallback


def fit_scale(frame_w, frame_h, reserve_h=120, reserve_w=60):
    """算出"塞进屏幕"所需的缩放比（<=1）。"""
    screen_w, screen_h = screen_workarea()
    max_h = max(240, screen_h - reserve_h)
    max_w = max(320, screen_w - reserve_w)
    return min(1.0, max_h / max(1, frame_h), max_w / max(1, frame_w))

# 关键点分组：用来判断"人没完整入镜时，缺的是哪一块"
_KP_GROUPS = (
    ("头部", (0, 1, 2, 3, 4)),
    ("肩臂", (5, 6, 7, 8, 9, 10)),
    ("髋部", (11, 12)),
    ("膝盖", (13, 14)),
    ("脚踝", (15, 16)),
)


def missing_part_hint(keypoints, conf_thres=0.5):
    """按缺失的关键点分组，给一句可执行的构图建议；没缺就返回空串。

    原来只会说"未检测到完整人形"，用户不知道该后退、抬高还是放低镜头 ——
    这条提示把"缺哪一块"翻译成动作。
    """
    if keypoints is None:
        return ""
    conf = keypoints[:, 2]
    missing = [name for name, idx in _KP_GROUPS
               if (conf[list(idx)] >= conf_thres).sum() == 0]
    if not missing:
        return ""
    head_out = "头部" in missing
    feet_out = "脚踝" in missing
    if head_out and feet_out:
        return "头和脚都没进画面：请后退约 1 米，让整个人进画面"
    if head_out:
        return "头部没进画面：请后退或把镜头抬高"
    if feet_out:
        return "脚没进画面：请后退或把镜头放低"
    return "缺少{}：请后退，让整个人进入画面".format("、".join(missing))


def pick_person(result, conf_thres=0.5, kp_conf=0.5, min_kp=8):
    """从一帧推理结果里挑「最该被跟踪的那个人」。

    实现已移到 ``person_select.py``，这里保留同名函数做兼容入口
    （``from pose_squat import pick_person`` 的老写法照旧可用）：

    * 按检测框面积选主体（面积最大 ≈ 离镜头最近的人）；
    * 只认「检测框置信度达标 **且** 高置信关键点数够多」的检测 —— 海报 / 人影 /
      杂物常常也能被当成"人"，但它们只有零星几个关键点，靠这条滤掉；
    * 拿不到框、或框与关键点数量不匹配时退回置信度最高那个，保证永远有输出。

    返回 ``(keypoints | None, box_area | None, person_count, valid)``。
    ``valid`` 为 False 说明是靠兜底逻辑硬选出来的（置信度不够 / 关键点太少），
    主程序应当暂停计数，而不是拿这副半截骨架去算角度。
    """
    return person_select.pick_person(result, conf_thres, kp_conf, min_kp)


# ====================== 事件落 CSV（复盘 / 评测用）======================
class CsvRecorder:
    """把每次动作/告警按行追加写入 CSV，方便事后算准确率和看趋势。"""

    FIELDS = ["time", "exercise", "type", "count", "side", "min_angle", "target_angle",
              "left_min", "right_min", "asymmetry", "duration", "descend_sec",
              "ascend_sec", "reason"]

    def __init__(self, path):
        self.handle = None
        self.writer = None
        if not path:
            return
        is_new = not os.path.exists(path)
        self.handle = open(path, "a", newline="", encoding="utf-8-sig")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.FIELDS)
        if is_new:
            self.writer.writeheader()
        print("[CSV] 事件将追加写入 {}".format(path))

    def write(self, event):
        if self.writer is None:
            return
        row = {}
        for key in self.FIELDS:
            if key == "time":
                stamp = event.get("wall_ts") or event.get("ts") or time.time()
                row[key] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp))
                continue
            value = event.get(key)
            if isinstance(value, float):
                value = round(value, 2)
            row[key] = value
        self.writer.writerow(row)
        self.handle.flush()

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


# ====================== 中文文字绘制 ======================
class CnTextRenderer:
    """中文叠加层：按 (文本, 字号) 渲染一次并缓存，之后只做 alpha 合成。

    旧实现每帧都要 BGR->RGB、整帧转 PIL、再 RGB->BGR，反馈常驻时开销很大；
    点评文字几秒才变一次，缓存后每帧只剩一次小区域混合。
    """

    FONT_CANDIDATES = [
        "C:/Windows/Fonts/msyh.ttc",     # 微软雅黑
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",   # 黑体
        "C:/Windows/Fonts/simsun.ttc",   # 宋体
    ]

    def __init__(self, cache_size=32):
        self._fonts = {}
        self._cache = {}
        self._cache_size = cache_size

    def _get_font(self, size):
        if size in self._fonts:
            return self._fonts[size]
        font = None
        try:
            from PIL import ImageFont
            for path in self.FONT_CANDIDATES:
                if os.path.exists(path):
                    try:
                        font = ImageFont.truetype(path, size)
                        break
                    except Exception:
                        continue
        except Exception:
            font = None
        self._fonts[size] = font
        return font

    def _overlay(self, text, size, color):
        key = (text, size, tuple(color))
        if key in self._cache:
            return self._cache[key]
        layer = None
        font = self._get_font(size)
        if font is not None:
            try:
                from PIL import Image, ImageDraw
                pad = 8
                probe = Image.new("RGBA", (8, 8))
                draw = ImageDraw.Draw(probe)
                try:
                    bbox = draw.textbbox((0, 0), text, font=font)
                except Exception:
                    w, h = draw.textsize(text, font=font)
                    bbox = (0, 0, w, h)
                w, h = int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
                img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 170))
                ImageDraw.Draw(img).text(
                    (pad - bbox[0], pad - bbox[1]), text, font=font,
                    fill=(int(color[0]), int(color[1]), int(color[2]), 255))
                layer = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
            except Exception:
                layer = None
        if len(self._cache) >= self._cache_size:
            self._cache.clear()
        self._cache[key] = layer
        return layer

    def draw(self, frame, text, org=(20, 165), size=28, color=(0, 255, 255)):
        """在画面上叠加中文；字体/Pillow 缺失时退回 cv2.putText 英文。返回 frame。"""
        layer = self._overlay(text, size, color)
        if layer is None:
            cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            return frame
        x, y = int(org[0]), int(org[1])
        height, width = layer.shape[:2]
        frame_h, frame_w = frame.shape[:2]
        if x >= frame_w or y >= frame_h:
            return frame
        x, y = max(0, x), max(0, y)
        width, height = min(width, frame_w - x), min(height, frame_h - y)
        if width <= 0 or height <= 0:
            return frame
        roi = frame[y:y + height, x:x + width].astype(np.float32)
        lay = layer[:height, :width].astype(np.float32)
        alpha = lay[:, :, 3:4] / 255.0
        frame[y:y + height, x:x + width] = (lay[:, :, :3] * alpha + roi * (1.0 - alpha)).astype(np.uint8)
        return frame


_RENDERER = CnTextRenderer()


def draw_cn_text(frame, text, org=(20, 165), size=28, color=(0, 255, 255)):
    """兼容旧调用方式的薄封装。"""
    return _RENDERER.draw(frame, text, org, size, color)


# ====================== LLM 反馈 ======================
def _new_http_session():
    """建一个可复用的 HTTP 连接池；requests 缺失时返回 None（走规则点评）。"""
    try:
        import requests
        return requests.Session()
    except Exception:
        return None


# 会话记忆：最近 6 轮（12 条消息）。模块级状态，调用方无需改动。
_LLM_HISTORY = collections.deque(maxlen=12)

# 跨会话上下文：由主程序在启动时挂上来，每次请求实时取摘要。
_LLM_STATS = None


def set_llm_stats(stats):
    """把会话统计挂到 LLM 上，让它知道"今天已经做了多少"。"""
    global _LLM_STATS
    _LLM_STATS = stats


SYSTEM_PROMPT = (
    "你是用户的 AI 私人教练。根据动作事件给出不超过 40 字的鼓励或纠正建议，"
    "语气自然、口语化，不要罗列要点，不要重复上一句。"
)


def event_to_line(event):
    """把事件压成一行，供会话记忆使用（比完整 prompt 省 token）。"""
    return "{}：第{}次，最低{}°，用时{:.1f}s".format(
        event.get("exercise", "动作"), event.get("count", 0),
        event.get("min_angle", 0.0), float(event.get("duration") or 0.0))


def call_llm(event, engine, llm_cfg, api_key, session=None, stream=False):
    """调用 OpenAI 兼容的 chat/completions 接口。

    返回 ``(点评文本, 是否真正调通了 LLM)``：
    返回 False 时调用方不该吃掉整个冷却期，否则一次网络抖动会让教练沉默十几秒。
    """
    if not api_key:
        return engine.rule_based_feedback(event), True   # 规则模式，冷却照常生效

    prompt = engine.build_prompt(event)
    # 会话记忆：带上最近几轮的「事件 + 点评」，让教练能说"刚才那次比这次深"，
    # 而不是每句都从零开始（路线 D53 的要求）。maxlen 控制上下文长度与成本。
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # 跨会话上下文：让教练知道今天累计做了什么，能说"比昨天多"这种话。
    if _LLM_STATS is not None:
        try:
            _today = _LLM_STATS.summary()
        except Exception:
            _today = ""
        if _today:
            messages.append({"role": "system", "content": _today})

    messages.extend(list(_LLM_HISTORY))
    messages.append({"role": "user", "content": prompt})

    try:
        import requests  # 延迟导入，避免无请求库时整个脚本 import 失败
        url = str(llm_cfg["base_url"]).rstrip("/") + "/chat/completions"
        payload = {
            "model": llm_cfg["model"],
            "messages": messages,
            "temperature": float(llm_cfg.get("temperature", 0.7)),
            "max_tokens": int(llm_cfg.get("max_tokens", 60)),
        }
        headers = {
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        }
        timeout = float(llm_cfg.get("timeout_sec", 15))
        poster = session.post if session is not None else requests.post

        started = time.perf_counter()
        if stream:
            # 流式：SSE 逐块解析，边收边拼。首字延迟决定了"教练反应快不快"，
            # 总耗时决定了冷却期会不会被撑满，两者都记下来便于调优。
            payload["stream"] = True
            resp = poster(url, headers=headers, json=payload, timeout=timeout, stream=True)
            resp.raise_for_status()
            first_at, chunks = None, []
            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    delta = json.loads(chunk)["choices"][0]["delta"].get("content") or ""
                except Exception:
                    continue
                if delta and first_at is None:
                    first_at = time.perf_counter()
                chunks.append(delta)
            text = "".join(chunks)
            if first_at is not None:
                print("[LLM] 首字 {:.2f}s，总计 {:.2f}s".format(
                    first_at - started, time.perf_counter() - started))
        else:
            resp = poster(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            text = (data["choices"][0]["message"].get("content") or "").strip()

        text = " ".join(text.split())
        if not text:
            return engine.rule_based_feedback(event), False
        text = text[:40]              # 硬截断，避免长句画出屏幕

        # 记入会话记忆（只留简短版，控制 token）
        _LLM_HISTORY.append({"role": "user", "content": event_to_line(event)})
        _LLM_HISTORY.append({"role": "assistant", "content": text})
        return text, True
    except Exception as exc:
        print("[LLM] 调用失败（{}），使用规则点评。".format(exc))
        return engine.rule_based_feedback(event), False


def event_is_stale(event, now, stale_sec=2.5):
    """事件是否已过期（压队列太久，别再放马后炮）。

    视频文件模式下引擎时钟被换成「视频时间」（秒），事件里的 ts 不是 Unix 时间戳，
    拿它和 time.time() 相减会得到几十亿秒，把每条事件都判成过期、点评全被丢掉。所以：
    * 优先用主循环写入的 wall_ts（墙上时间）；
    * 只有 ts 且它看起来像 Unix 时间戳时才用它判断；
    * 视频时间基准的 ts 判断不了新旧，按「不过期」处理。
    """
    ts = float(event.get("wall_ts") or 0.0)
    if not ts:
        ts = float(event.get("ts") or 0.0)
        if ts < 1e9:            # 1970 年以来的秒数远大于 1e9；更小的只可能是视频时间
            return False
    return (now - ts) > stale_sec


def llm_worker(event_q, feedback_q, engines, llm_cfg, api_key, cooldown, stop_event,
               retry_delay=2.0, stale_sec=2.5):
    """LLM 工作线程：取事件 -> 冷却/过期判断 -> 调 LLM -> 反馈文字入队。

    engines 是 {动作名: 引擎} 字典；事件自带 exercise 字段，据此找到对应引擎，
    因此多个动作共用一个反馈线程也不会串味。

    三处细节：
    * 冷却期内的事件直接丢弃，避免每做一次动作就叨叨一句；
    * 事件已经过期（压队列太久）就跳过，避免“人已经站起来了才点评上一个蹲”；
    * 调用失败只等 retry_delay 就允许重试，而不是白等一个完整冷却期。
    """
    session = _new_http_session()
    tag = "[LLM]" if api_key else "[规则]"     # 没配 Key 时说的是规则点评，别再印成 [LLM] 误导
    last_feedback_ts = {}          # {动作名: 上次真正出反馈的时间}；各动作冷却互不挤占
    while not stop_event.is_set():
        try:
            event = event_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if event is None:            # 停止哨兵
            break

        engine = engines.get(event.get("exercise"))
        if engine is None:           # 未知动作（理论上不会发生），忽略
            continue

        now = time.time()
        last_ts = last_feedback_ts.get(engine.name, 0.0)
        if now - last_ts < cooldown:               # 该动作冷却中，跳过这次事件
            continue
        if event_is_stale(event, now, stale_sec):
            continue                               # 事件已过期，别再放马后炮

        text, ok = call_llm(event, engine, llm_cfg, api_key, session,
                             stream=bool(llm_cfg.get("stream", False)))
        if text:
            feedback_q.put({"text": text, "ts": time.time()})
            if event.get("type") == "warning":
                print("{} {} 告警({}) -> {}".format(
                    tag, engine.display_name, event.get("reason"), text))
            else:
                print("{} {} 第{}次 ({}侧, min={:.0f}°) -> {}".format(
                    tag, engine.display_name, event["count"],
                    SIDE_CN.get(event["side"], ""), event["min_angle"], text))
        if ok:
            last_feedback_ts[engine.name] = time.time()
        else:
            # 失败：只等 retry_delay 就允许重试
            last_feedback_ts[engine.name] = time.time() - max(0.0, cooldown - retry_delay)


# ====================== 命令行参数 ======================
def build_parser():
    parser = argparse.ArgumentParser(
        description="YOLOv8-Pose 动作计数 + LLM 中文教练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--source", default=None,
                        help='摄像头索引(如 0/1) 或视频文件路径；默认取 config.yaml 的 runtime.source')
    parser.add_argument("--imgsz", type=int, default=None,
                        help="推理输入尺寸，越小越快；0 = 原始分辨率")
    parser.add_argument("--device", default=None, help='推理设备，如 0 / cpu')
    parser.add_argument("--flip", action=argparse.BooleanOptionalAction, default=None,
                        help="镜像画面（--flip 开，--no-flip 关；留空则用 config.yaml）")
    parser.add_argument("--csv", default=None, help="把每次动作/告警追加写入 CSV")
    parser.add_argument("--no-show", action="store_true", default=None,
                        help="不开窗口（无头模式，跑视频复盘时用）")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="最多跑这么多秒后自动退出（0 或留空 = 不限）")
    parser.add_argument("--action-mode", default=None,
                        help="覆盖文件顶部的 ACTION_MODE，如 legs / arms / squat / auto")
    parser.add_argument("--voice", action=argparse.BooleanOptionalAction, default=None,
                        help="语音播报（--voice 开，--no-voice 关；留空则用 config.yaml）")
    parser.add_argument("--test-voice", action="store_true",
                        help="只测语音：播报一句示例后退出（不打开摄像头）")
    return parser


# ====================== 主程序 ======================
def _enable_dpi_awareness():
    """Windows 高 DPI（如 150% 缩放）下，OpenCV 窗口默认不是 DPI 感知的：
    系统会把窗口整体拉伸放大，画面因此发虚。进程级声明 DPI 感知后，
    窗口按真实像素 1:1 渲染就清晰了。"""
    if os.name != "nt":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # PER_MONITOR_AWARE_V2（Win8.1+）
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()     # 更老系统的兜底
        except Exception:
            pass


def main(argv=None):
    _enable_dpi_awareness()
    # Windows 控制台默认代码页常是 GBK，中文日志会乱码；先切到 UTF-8。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = build_parser().parse_args(argv)

    # 0. 读配置（阈值 / 模型路径 / LLM 参数来自 config.yaml；API Key 走环境变量）
    cfg = load_config()
    runtime = cfg.get("runtime") or {}
    model_path = cfg["model"]["path"]
    llm_cfg = cfg["llm"]
    api_key = get_llm_api_key()
    cooldown = float(cfg["feedback"]["cooldown_sec"])
    show_sec = float(cfg["feedback"]["show_sec"])

    # 命令行 > config.yaml(runtime) > 内置默认
    source_spec = args.source if args.source is not None else runtime.get("source", "0")
    imgsz = args.imgsz if args.imgsz is not None else runtime.get("imgsz", 416)
    imgsz = int(imgsz or 0)
    device = args.device if args.device is not None else runtime.get("device")
    flip = args.flip if args.flip is not None else bool(runtime.get("flip", False))
    csv_path = args.csv if args.csv is not None else (runtime.get("csv") or "")
    show = (not args.no_show) if args.no_show is not None else bool(runtime.get("show", True))
    action_mode = args.action_mode or ACTION_MODE
    max_seconds = float(args.max_seconds or 0.0)
    person_conf = float(runtime.get("person_conf", 0.5))   # 只把置信度达标的检测算作“人”
    pose_cfg = cfg.get("pose") or {}
    pose_kp_conf = float(pose_cfg.get("conf_thres", 0.5))
    pose_min_kp = int(pose_cfg.get("min_kp", 8))   # 完整人形至少要有这么多高置信关键点
    voice_cfg = cfg.get("voice") or {}

    if args.test_voice:
        backend = str(voice_cfg.get("backend", "auto"))
        if backend.lower() == "none":
            print("语音已被配置禁用（config.yaml 里 voice.backend = none），没有可测的内容。")
            return 3
        tester = VoiceEngine(
            enabled=True,
            backend=backend,
            voice_name=str(voice_cfg.get("voice", "")),
            rate=int(voice_cfg.get("rate", 165)),
            volume=float(voice_cfg.get("volume", 1.0)),
        )
        # 等后台线程初始化（成功或失败都会置位），别还没起来就宣布“测试结束”。
        deadline = time.time() + 5.0
        while tester.enabled and not tester.available and time.time() < deadline:
            time.sleep(0.1)
        if not tester.available:
            print("语音不可用：{}".format(
                tester.error or "SAPI 初始化失败，请检查默认音频输出设备。"))
            tester.close()
            return 3
        print("使用音色：{}".format(tester.resolved_voice or "系统默认"))
        tester.say_feedback("语音测试：第十二次，很好，保持背部挺直。")
        time.sleep(4.0)
        tester.close(timeout=8.0)          # 等这句念完，别把句尾截掉
        print("语音测试结束。没听到声音的话，检查系统音量 / 默认输出设备。")
        return 0

    # 1. 加载姿态估计模型
    model = YOLO(model_path)
    cpu_fallback = False        # 显存不足降级到 CPU 后置为 True

    # 2. 打开输入源（摄像头或视频文件）
    try:
        source = make_source(source_spec, cfg)
    except RuntimeError as exc:
        print(exc)
        return 2

    # 3. 创建规则引擎（多动作并行；启用哪些由 ACTION_MODE 决定，
    #    "auto" 时读 config.yaml 的 active_exercises）
    active = resolve_active_exercises(cfg, action_mode)
    engines = [create_engine(name, cfg) for name in active]

    # 完整人形门槛按"动作实际需要的关节点数"来定：
    # 弯举只需要肩/肘/腕 6 个点，没必要逼着人把脚也放进画面；
    # 深蹲仍保留较高门槛（全身构图对深度更准）。
    ex_cfgs = cfg.get("exercises") or {}
    for name in active:
        own = (ex_cfgs.get(name) or {}).get("min_kp")
        if own:
            pose_min_kp = min(pose_min_kp, int(own))

    # 多人时锁定同一个人（IoU + 迟滞）；关掉就退回"每帧挑框最大的那个"
    selector = None
    if bool(runtime.get("person_lock", True)):
        selector = PersonSelector(
            iou_thresh=float(runtime.get("person_iou", 0.25)),
            lost_frames=int(runtime.get("person_lost_frames", 12)),
            switch_frames=int(runtime.get("person_switch_frames", 6)),
        )
    engine_by_name = {eng.name: eng for eng in engines}
    # 左右腿串位检测（弓步时模型会把膝盖判给错误的一侧）：连续 N 帧顺序翻转
    # 就暂停计数，宁可少算也不要算错。0 = 关闭。
    side_sanity = SideSanity(max_cross_frames=int(runtime.get("side_check_frames", 8)),
                             conf_thres=pose_kp_conf)
    side_warn_ts = 0.0
    # 视频文件模式默认静音：文件跑得比实时快，播报会变成一路连读；
    # 要看播报请显式加 --voice。摄像头（实时）仍按 config.yaml 的开关。
    if args.voice is None:
        voice_enabled = bool(voice_cfg.get("enabled", True)) and bool(getattr(source, "is_live", True))
        if bool(voice_cfg.get("enabled", True)) and not voice_enabled:
            print("提示：视频文件模式默认静音，需要语音播报请加 --voice。")
    else:
        voice_enabled = bool(args.voice)
    voice = VoiceEngine(
        enabled=voice_enabled,
        backend=str(voice_cfg.get("backend", "auto")),
        voice_name=str(voice_cfg.get("voice", "")),
        rate=int(voice_cfg.get("rate", 165)),
        volume=float(voice_cfg.get("volume", 1.0)),
        announce_reps=bool(voice_cfg.get("announce_reps", True)),
        announce_feedback=bool(voice_cfg.get("announce_feedback", True)),
    )
    # 启动时播一句确认音：能听到就说明音频通路正常，听不到再查设备/音量。
    if bool(voice_cfg.get("greet", True)):
        voice.say_feedback("语音播报已开启")
    # 计数提示音：独立于 TTS，语音播报失败也能“滴”一声确认记上了。
    beep = BeepPlayer(
        enabled=voice_enabled and bool(voice_cfg.get("beep", True)),
        freq=int(voice_cfg.get("beep_freq", 880)),
        ms=int(voice_cfg.get("beep_ms", 180)),
    )
    recorder = CsvRecorder(csv_path)

    # 可重入：清掉上一次运行残留的停止信号 / 队列，保证 LLM 线程这次能正常起来。
    STOP.clear()
    _LLM_HISTORY.clear()      # 同一进程再次调用 main() 时，不带上一次的会话记忆
    for _q in (event_queue, feedback_queue):
        while not _q.empty():
            try:
                _q.get_nowait()
            except queue.Empty:
                break

    worker = threading.Thread(
        target=llm_worker,
        args=(event_queue, feedback_queue, engine_by_name, llm_cfg, api_key, cooldown, STOP),
        daemon=True,
    )
    worker.start()

    current_feedback = None            # (文字, 过期时间戳)
    frame_count = 0
    frame_index = 0                    # 视频文件的时间基准（帧号 / fps）
    infer_total = 0.0
    started_at = time.time()
    person_count = 0
    multi_warn_ts = 0.0
    invalid_warn_ts = 0.0
    fatal = None

    src_desc = source_spec
    if getattr(source, "is_live", False):
        src_desc = "{}（采集 {}x{}）".format(source_spec, getattr(source, "width", "?"), getattr(source, "height", "?"))
    # ---- 日志落盘 + 会话统计（D58）----
    print("[日志] {}".format(enable_file_log(os.path.join(ROOT_DIR, "logs"))))
    stats = SessionStats(os.path.join(ROOT_DIR, "stats", "daily.csv"))
    print("[统计] {}".format(stats.summary()))
    set_llm_stats(stats)          # 让 LLM 拿到跨会话上下文

    print("开始运行：动作={}，源={}，imgsz={}，LLM 冷却 {:.0f}s，窗口={}。".format(
        " / ".join(eng.display_name for eng in engines), src_desc, imgsz or "原始", cooldown,
        "开" if show else "关"))
    fit_window = False
    fit_video = False
    disp_scale = 1.0
    if show:
        # 窗口策略按输入源区分：
        #   * 摄像头：固定一个大窗口（默认 1280x720，可用 display_width/height 改），
        #     目的是方便检查全身构图；窗口仍可拖拽、可最大化。
        #   * 视频文件：按视频原始分辨率显示（WINDOW_AUTOSIZE 不缩放）。
        # 注意：窗口大小只影响"你看得清不清"，不影响检测 —— 检测用的是采集帧。
        live_src = bool(getattr(source, "is_live", False))
        screen_w, screen_h = screen_workarea()
        disp_w = int(runtime.get("display_width", 0) or 1280)
        disp_h = int(runtime.get("display_height", 0) or 720)
        max_h = max(240, screen_h - 120)
        if disp_h > max_h:                      # 屏幕放不下就压到屏幕内，别让窗口跑到屏幕外
            print("[窗口] display_height {} 超过屏幕，已降到 {}".format(disp_h, max_h))
            disp_h = max_h
        if live_src:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, disp_w, disp_h)
            fit_window = True          # 首帧到了再按画面长宽比校正一次
            print("[窗口] 摄像头模式：固定高度 {}px（可拖拽放大）".format(disp_h))
        else:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            fit_video = True           # 首帧到了判断是否需要等比缩小
            print("[窗口] 视频模式：按原始分辨率显示（超出屏幕时自动等比缩小）")
    if not api_key:
        print("提示：未设置 LLM_API_KEY，将使用内置规则点评。")

    try:
        while True:
            frame = source.read()
            frame_index += 1
            if frame is None:
                if source.is_live:
                    time.sleep(0.005)
                    continue
                print("视频读取完毕。")
                break
            if flip:
                frame = cv2.flip(frame, 1)

            if show and fit_window:
                # WINDOW_NORMAL 会把画面拉伸到窗口大小：这里按"首帧长宽比"重算宽度，
                # 保证人看起来不变形（换 4:3 采集也不会被压扁）；同时不超出屏幕。
                fit_window = False
                fh_, fw_ = frame.shape[:2]
                target_w = int(round(disp_h * fw_ / max(1, fh_)))
                max_w = max(320, screen_w - 60)
                if target_w > max_w:
                    target_w = max_w
                    disp_h = int(round(target_w * fh_ / max(1, fw_)))
                cv2.resizeWindow(WINDOW_NAME, max(320, target_w), disp_h)
                print("[窗口] 已按画面比例校正为 {}x{}".format(max(320, target_w), disp_h))

            if show and fit_video:
                # 视频按原始分辨率显示；但竖屏/4K 素材可能比屏幕还高，
                # 这种情况等比缩小到屏幕内（只缩"显示帧"，录像和 CSV 仍是原分辨率）。
                fit_video = False
                fh_, fw_ = frame.shape[:2]
                disp_scale = fit_scale(fw_, fh_)
                if disp_scale < 0.999:
                    print("[窗口] 视频 {}x{} 超出屏幕，等比缩小到 {:.0%}（{}x{}）".format(
                        fw_, fh_, disp_scale,
                        int(fw_ * disp_scale), int(fh_ * disp_scale)))

            # 视频文件用「视频时间」而不是墙上时间：文件是能跑多快跑多快的，
            # 用墙上时钟会把 1 秒的动作压成 0.6 秒，min_rep_sec / 时长统计全失真。
            if not getattr(source, "is_live", True):
                vfps = float(getattr(source, "fps", 0) or 30.0)
                vt = frame_index / vfps
                for eng in engines:
                    eng._time = lambda t=vt: t

            # ---- YOLO 姿态推理 ----
            predict_kwargs = {"verbose": False}
            if imgsz:
                predict_kwargs["imgsz"] = imgsz
            if device:
                predict_kwargs["device"] = device
            t0 = time.perf_counter()
            try:
                results = model.predict(frame, **predict_kwargs)
            except RuntimeError as _oom:
                # 显存不足：清缓存后切 CPU 再试一次，别让整个程序崩掉
                if "out of memory" not in str(_oom).lower() or cpu_fallback:
                    raise
                print("[降级] 显存不足（{}），切换到 CPU 推理".format(_oom))
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001 没有 CUDA 或清理失败都不影响后续
                    pass
                model = YOLO(model_path).to("cpu")
                predict_kwargs.pop("device", None)
                cpu_fallback = True
                results = model.predict(frame, **predict_kwargs)
            infer_total += time.perf_counter() - t0
            frame_count += 1

            result = results[0]
            keypoints, _box_area, person_count, pose_valid, person_switched = pick_person_tracked(
                result, selector, person_conf, kp_conf=pose_kp_conf, min_kp=pose_min_kp)
            if person_switched and person_count > 1:
                # 只有画面里真有多个人时，"切换目标"才意味着换了个人，才需要作废。
                # 单人场景下的 switched 多半只是遮挡后重新捕获到同一个人，
                # 此时作废会把正在做的一次动作凭空抹掉（实测弯举少 1 次）。
                for eng in engines:
                    eng.abort_rep()
            side_ok = side_sanity.update(keypoints if pose_valid else None)
            if not side_ok and time.time() - side_warn_ts > 5.0:
                side_warn_ts = time.time()
                print("[Warn] 左右腿关键点疑似串位（连续 {} 帧顺序翻转），已暂停计数；"
                      "请调整机位，避免双腿在画面上交叠。".format(side_sanity.crossed_frames))
            if not pose_valid and time.time() - invalid_warn_ts > 5.0:
                invalid_warn_ts = time.time()
                print("[Warn] 未检测到完整人形（高置信关键点 < {} 个），已暂停计数；"
                      "请让头到脚都进入画面。".format(pose_min_kp))
            if person_count > 1 and time.time() - multi_warn_ts > 10.0:
                multi_warn_ts = time.time()
                print("[Warn] 画面里有 {} 个人，当前按检测框最大的那位计数；"
                      "请尽量保证画面里只有你一个人。".format(person_count))

            # ---- 交给各个规则引擎：多动作并行，每个引擎吃同一帧、各算各的 ----
            for eng in engines:
                # pose_valid=False 时喂 None：不计数，同时触发引擎的“超时作废”，
                # 清掉人离开前残留的动作窗口。
                _side, _angle, events = eng.update(
                    keypoints if (pose_valid and side_ok) else None)
                for event in events:
                    # 视频模式下 event["ts"] 是视频时间（秒）；另存墙上时间给点评线程判新旧。
                    event["wall_ts"] = time.time()
                    event_queue.put(event)
                    recorder.write(event)
                    if event.get("type") != "warning":
                        stats.add(event)
                    if event.get("type") == "warning":
                        print("[Warn] {} 动作不标准（{}），未计数。".format(
                            event["exercise"], event.get("reason")))
                    else:
                        beep_ok = beep.play()
                        print("[Event] 第{}次 {} side={} min_angle={:.1f}° 用时{:.2f}s 提示音={}".format(
                            event["count"], event["exercise"], event["side"],
                            event["min_angle"], event.get("duration") or 0.0,
                            "ok" if beep_ok else "off/fail"))
                        if len(engines) > 1:
                            voice.say_rep("{} 第{}次".format(eng.display_name, event["count"]))
                        else:
                            voice.say_rep("第{}次".format(event["count"]))
                # 画骨架：每个引擎只画自己的关节，互不干扰
                if pose_valid:
                    frame = eng.draw_skeleton(frame, keypoints)
                # 自适应校准完成时，打印一次锁定后的阈值
                if getattr(eng, "calibrate_note_pending", False):
                    eng.calibrate_note_pending = False
                    stand = getattr(eng, "calibration_stand", None)
                    print("[校准] {} 自适应阈值完成：UP={:.0f}° DOWN={:.0f}°"
                          "（站立角中位数 {:.0f}°，UP=站立-{:.0f}°，DOWN=站立×{:.0f}%）".format(
                              eng.display_name, eng.up_angle, eng.down_angle,
                              stand if stand is not None else eng.up_angle,
                              getattr(eng, "up_margin_deg", 0.0), eng.down_ratio * 100))

            # ---- 每帧检查反馈队列：有文字就更新当前屏显 ----
            try:
                while True:
                    fb = feedback_queue.get_nowait()
                    current_feedback = (fb["text"], time.time() + show_sec)
                    voice.say_feedback(fb["text"])
            except queue.Empty:
                pass

            # ---- 绘制 HUD：每个动作一行计数（英文用 cv2，中文反馈用 PIL）----
            fps = frame_count / max(1e-6, time.time() - started_at)
            cv2.putText(frame, "FPS {:.1f}  infer {:.0f}ms".format(
                fps, 1000.0 * infer_total / max(1, frame_count)),
                (frame.shape[1] - 260, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            if person_count > 1:
                cv2.putText(frame, "persons: {} (largest tracked)".format(person_count),
                            (frame.shape[1] - 260, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 165, 255), 1)
            if not pose_valid:
                hint = missing_part_hint(keypoints)
                text = "未检测到完整人形，已暂停计数" + ("｜" + hint if hint else "")
                frame = draw_cn_text(frame, text, org=(20, frame.shape[0] - 40), size=26,
                                     color=(0, 165, 255))
            elif not side_ok:
                frame = draw_cn_text(frame, "左右腿交叉，疑似关键点串位，已暂停计数",
                                     org=(20, frame.shape[0] - 40), size=26,
                                     color=(0, 165, 255))
            y = 60
            for eng in engines:
                if getattr(eng, "calibrating", False):
                    line = "{}: calibrating... stand still {:.0f}s".format(
                        eng.count_label, float(getattr(eng, "calibrate_sec", 3)))
                else:
                    line = "{}: {}  [{}]".format(eng.count_label, eng.count, eng.state)
                    if eng.joint_angle is not None:
                        line += "  {}: {:.1f}".format(eng.angle_label, eng.joint_angle)
                    asym = getattr(eng, "asymmetry", None)
                    if asym is not None:
                        line += "  dLR: {:.0f}".format(asym)
                    skip = getattr(eng, "last_skip_reason", None)
                    if skip:
                        line += "  skip: {}".format(SKIP_REASON_CN.get(skip, skip))
                cv2.putText(frame, line, (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                y += 34

            if current_feedback is not None:
                text, expire_at = current_feedback
                if time.time() < expire_at:
                    frame = draw_cn_text(frame, "教练: " + text, org=(20, y + 25), size=28)
                else:
                    current_feedback = None

            if show:
                if disp_scale < 0.999:
                    cv2.imshow(WINDOW_NAME, cv2.resize(
                        frame, None, fx=disp_scale, fy=disp_scale,
                        interpolation=cv2.INTER_AREA))
                else:
                    cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    _snap_dir = os.path.join(ROOT_DIR, "snapshots")
                    os.makedirs(_snap_dir, exist_ok=True)
                    _snap = os.path.join(_snap_dir, time.strftime("snap_%Y%m%d_%H%M%S.jpg"))
                    cv2.imwrite(_snap, frame)
                    print("[截图] {}".format(_snap))
                elif key == ord("m"):
                    voice.enabled = not bool(getattr(voice, "enabled", True))
                    print("[声音] {}".format("开" if voice.enabled else "关（静音）"))
                elif key == ord("q"):
                    break
                if key == ord("r"):
                    for eng in engines:
                        eng.count = 0
                    print("[Reset] 计数已清零。")
                elif key == ord("c"):
                    restarted = [eng for eng in engines if eng.restart_calibration()]
                    if restarted:
                        print("[校准] 重新开始自适应校准，请站立不动 {:.0f} 秒。".format(
                            float(getattr(restarted[0], "calibrate_sec", 3))))
                    else:
                        print("[校准] 当前动作没有自适应校准，忽略。")

            if max_seconds and time.time() - started_at >= max_seconds:
                print("达到 --max-seconds {:.0f}s，停止。".format(max_seconds))
                break
    except KeyboardInterrupt:
        print("收到 Ctrl+C，退出。")
    except Exception as exc:
        fatal = exc
    finally:
        # 收尾：通知线程退出，释放资源
        STOP.set()
        event_queue.put(None)
        worker.join(timeout=2.0)
        source.release()
        recorder.close()
        voice.close()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.time() - started_at
    counts = "，".join("{} {} 次".format(eng.display_name, eng.count) for eng in engines)
    try:
        stats.flush()
        print("[统计] 已写入 {}（{}）".format(stats.path, stats.summary()))
    except Exception as _stats_exc:
        print("[统计] 写入失败：{}".format(_stats_exc))

    print("结束：处理 {} 帧，用时 {:.1f}s，平均 {:.1f} FPS（推理 {:.0f} ms/帧）；{}".format(
        frame_count, elapsed, frame_count / max(1e-6, elapsed),
        1000.0 * infer_total / max(1, frame_count), counts))
    if fatal is not None:
        raise fatal
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
