# -*- coding: utf-8 -*-
"""动作计数规则引擎注册表。

新增一个动作时，只需在 ``pose_rules/`` 下新建模块，继承
``BaseRuleEngine``，并用 ``@register`` 装饰即可被这里检索到，
无需改动主程序。
"""

import inspect

REGISTRY = {}


def register(cls):
    """类装饰器：把一个动作引擎登记进 REGISTRY（键为 cls.name）。"""
    name = getattr(cls, "name", None)
    if not name or name == "base":
        raise ValueError("动作引擎必须定义非 'base' 的 name 属性：{}".format(cls))
    REGISTRY[name] = cls
    return cls


def available():
    """返回已注册的动作名列表。"""
    return sorted(REGISTRY)


def create_engine(name, config=None):
    """按动作名创建引擎实例。

    config 为 load_config() 的结果；会自动把
    ``exercises.<name>.down_angle/up_angle`` 与 ``pose.conf_thres`` 传进去。
    """
    if name not in REGISTRY:
        raise KeyError(
            "未知动作 '{}'，可选：{}".format(name, available() or "(空)"))
    cls = REGISTRY[name]
    cfg = config or {}
    ex_cfg = (cfg.get("exercises") or {}).get(name, {}) or {}
    conf_thres = (cfg.get("pose") or {}).get("conf_thres", 0.5)
    params = inspect.signature(cls.__init__).parameters
    kwargs = {
        "down_angle": ex_cfg.get("down_angle"),
        "up_angle": ex_cfg.get("up_angle"),
        "conf_thres": conf_thres,
    }
    # 可选参数（防作弊 / 左右对称 / 自适应阈值 / 状态提醒冷却）按需透传：
    # 只有「引擎签名支持」且「config.yaml 里写了」才传，其余走引擎默认值。
    pose_cfg = cfg.get("pose") or {}
    for key in ("dedup_sec", "min_rep_sec", "symmetry_tol_deg",
                "symmetry_enforce", "adaptive", "calibrate_sec", "down_ratio",
                "up_margin_deg", "rep_timeout_sec", "calib_min_angle",
                "calib_min_samples", "min_rep_frames",
                "angle_median_window_sec", "angle_spike_deg", "depth_median_window",
                "depth_calib_a", "depth_calib_b", "recover_rise_deg"):
        if key not in params:
            continue
        if key in ex_cfg:                 # 动作级配置优先
            kwargs[key] = ex_cfg[key]
        elif key in pose_cfg:             # 其次是 pose 通用段（抗噪参数属于这一类）
            kwargs[key] = pose_cfg[key]
    return cls(**kwargs)
