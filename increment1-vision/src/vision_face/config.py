# -*- coding: utf-8 -*-
"""配置加载：内置默认值 < config.yaml < 命令行参数。

config.yaml 里的相对路径一律相对项目根目录（本文件往上三层），
这样在哪个目录下启动都一样。
"""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULTS = {
    "model": {
        "det_onnx": "models/det_500m.onnx",
        "det_engine": "models/det_500m.engine",
        "rec_onnx": "models/w600k_mbf.onnx",
        "rec_engine": "models/w600k_mbf.engine",
        "input_size": 640,
        "det_thresh": 0.5,
        "nms_thresh": 0.4,
    },
    "runtime": {
        "backend": "auto",
        "source": "auto",
        "camera_device": "/dev/video0",
        "camera_width": 640,
        "camera_height": 480,
        "camera_fourcc": "MJPG",
        "show": True,
        "snapshot_dir": "",
        "snapshot_every": 0.0,
    },
}


def _merge(base, extra):
    """把 extra 递归合并进 base 的副本。"""
    out = {}
    for key in base:
        value = base[key]
        if isinstance(value, dict):
            out[key] = _merge(value, extra.get(key) or {})
        else:
            out[key] = value
    for key, value in (extra or {}).items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            continue  # 已在第一轮处理
        out[key] = value
    return out


def load_config(path=None):
    """读取 config.yaml；文件不存在或 PyYAML 缺失时只用默认值。"""
    cfg = _merge(DEFAULTS, {})
    candidates = []
    if path:
        candidates.append(path)
    else:
        candidates.append(os.path.join(ROOT, "config.yaml"))
    for candidate in candidates:
        if not os.path.exists(candidate):
            continue
        try:
            import yaml
        except ImportError:
            print("[配置] 没装 PyYAML，忽略 {}，使用默认值".format(candidate))
            return cfg
        with open(candidate, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise RuntimeError("配置文件 {} 的顶层必须是字典".format(candidate))
        cfg = _merge(cfg, data)
        cfg["_path"] = candidate
        return cfg
    return cfg


def resolve(path):
    """相对路径按项目根目录展开；空值原样返回。"""
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.join(ROOT, path)
