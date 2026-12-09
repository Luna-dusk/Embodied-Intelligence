# -*- coding: utf-8 -*-
"""集中配置管理。

约定
----
* 阈值 / 模型路径 / LLM 参数等**一律放在 config.yaml**；
* **API Key 例外**：只从环境变量读取（``os.getenv("LLM_API_KEY")``），
  绝不写进 config.yaml，也不从 YAML 里取。

少量常用项允许用环境变量临时覆盖（优先级高于 YAML），方便调试；
但一切的默认值仍以 ``config.yaml`` 为准。
"""

import copy
import os

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
DEFAULT_CONFIG_PATH = os.path.join(_ROOT, "configs", "config.yaml")

# LLM API Key 固定的环境变量名（唯一来源）
API_KEY_ENV = "LLM_API_KEY"

# 环境变量 -> 配置路径（可选覆盖层）。POSE_CONFIG 单独处理：指定配置文件位置。
_ENV_OVERRIDES = {
    "MODEL_PATH": ("model", "path"),
    "CONF_THRES": ("pose", "conf_thres"),
    "LLM_BASE_URL": ("llm", "base_url"),
    "LLM_MODEL": ("llm", "model"),
    "LLM_TIMEOUT_SEC": ("llm", "timeout_sec"),
    "FEEDBACK_COOLDOWN_SEC": ("feedback", "cooldown_sec"),
    "FEEDBACK_SHOW_SEC": ("feedback", "show_sec"),
    "POSE_SOURCE": ("runtime", "source"),
    "POSE_IMGSZ": ("runtime", "imgsz"),
    "VOICE_ENABLED": ("voice", "enabled"),
}

# 内置兜底默认值：config.yaml 缺失或字段没写时用它，保证脚本永远能跑起来。
_DEFAULTS = {
    "model": {
        "path": "yolov8n-pose.pt",
        "onnx_path": "models/yolov8n-pose.onnx",
        "engine_path": "models/yolov8n-pose.engine",
    },
    "pose": {
        "conf_thres": 0.5, "min_kp": 8,
        # 抗噪：实时角度离群抑制（Hampel）+ 本次动作深度的零相位中值
        "angle_median_window_sec": 0.12, "angle_spike_deg": 25.0,
        "depth_median_window": 3,
        # 深度两点标定：true = a*measured + b（默认 1/0 = 不标定）
        "depth_calib_a": 1.0, "depth_calib_b": 0.0,
    },
    # 运行时：取流与推理（命令行参数优先，其次这里，最后是内置默认）
    "runtime": {
        "backend": "auto",  # auto / ultralytics / onnx / tensorrt
        "source": "auto",   # auto / 摄像头索引 / 设备路径 / 视频文件
        "camera_device": "",  # Linux 可写 "/dev/video0"；auto 时优先使用
        "imgsz": 640,       # 推理输入尺寸；0 = 用原始分辨率
        "flip": False,      # 镜像画面
        "device": None,     # "0" / "cpu" / None(自动)
        "csv": "",          # 每次动作落 CSV 的路径（留空则关闭）
        "show": True,       # 是否开窗口显示（关掉可无头批处理视频）
        "camera_width": 960,     # 摄像头采集宽度（本机支持 640x480/960x540/1280x720）
        "camera_height": 540,    # 摄像头采集高度
        "camera_fourcc": "MJPG", # 采集格式；MJPG 画质更稳，空字符串=不指定
        "person_conf": 0.35,      # 判定“画面里有几个人”的检测框置信度阈值
        "display_width": 1280,   # 显示窗口初始大小（只影响观感，不影响检测）
        "display_height": 720,
        # 多人时锁同一人：按上一帧框的 IoU 关联，失配先沉默、确认丢失才换人
        "person_lock": True,
        "person_iou": 0.25,
        "person_lost_frames": 5,
        "person_switch_frames": 6,
        # 左右腿关键点串位检测：连续多少帧「膝的左右顺序」与「髋的左右顺序」相反
        # 就暂停计数（实测正常动作最长 4 帧，含弓步的视频 70 帧）。0 = 关闭
        "side_check_frames": 8,
    },
    "active_exercises": ["squat", "curl", "stand", "hand_raise"],
    "exercises": {
        "squat": {
            "down_angle": 90, "up_angle": 160,
            "adaptive": True, "calibrate_sec": 3, "down_ratio": 0.6,
            "up_margin_deg": 10,
            "min_rep_sec": 0.5, "symmetry_tol_deg": 20, "symmetry_enforce": True,
            "rep_timeout_sec": 15, "calib_min_angle": 140,
            "both_legs_lag_deg": 15,   # 两腿同时性判据（见 pose_rules/squat.py）
            "min_rep_frames": 6,     # 本次深蹲至少看到 6 个有效帧（低帧率防误计）
        },
        "curl": {"down_angle": 60, "up_angle": 150, "min_kp": 6,
                 "recover_rise_deg": 80},
        "stand": {"up_angle": 160, "dedup_sec": 5},
        "hand_raise": {"dedup_sec": 5},
    },
    "llm": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "timeout_sec": 15,
        "temperature": 0.7,
        "max_tokens": 60,
    },
    "feedback": {"cooldown_sec": 8, "show_sec": 5},
    "voice": {"enabled": True, "backend": "auto", "voice": "", "rate": 165,
              "volume": 1.0, "announce_reps": True, "announce_feedback": True},
}


def _deep_merge(base, override):
    """递归合并字典：override 覆盖 base，未提及的键保留 base 的值。"""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _coerce(value):
    """把环境变量字符串尽量转成 int / float / bool，转不了就原样返回。"""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return value


def load_config(path=None):
    """读取配置：config.yaml -> 叠加环境变量覆盖层，返回嵌套 dict。"""
    path = path or os.environ.get("POSE_CONFIG") or DEFAULT_CONFIG_PATH
    raw = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    cfg = _deep_merge(_DEFAULTS, raw)

    for env_name, dotted in _ENV_OVERRIDES.items():
        if env_name in os.environ:
            section, key = dotted
            cfg.setdefault(section, {})[key] = _coerce(os.environ[env_name])
    return cfg


def get_llm_api_key():
    """返回 LLM API Key —— 只认环境变量 LLM_API_KEY，绝不从 YAML 读。"""
    return os.getenv(API_KEY_ENV, "")
