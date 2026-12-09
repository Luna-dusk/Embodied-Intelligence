# -*- coding: utf-8 -*-
"""深度校准：用"物理上已知的姿势"把 2D 膝角映射到真实角度。

为什么需要
----------
单目 2D 的膝角会因为大腿前缩（透视）系统性偏小/偏大，而且随分辨率漂移
（实测同一段素材：416/640/960 = 72.2/78.0/67.4°）。没有任何 2D 指标能摆脱这一点，
所以要么上 3D，要么用一个**已知真值的姿势**把刻度标定出来。

两个天然锚点（不需要量角器）
----------------------------
1. **自然站立**：膝盖伸直 = 180°（近似，通常 175~180）；
2. **坐在椅子上、小腿垂直地面、大腿水平**：膝盖 = 90°（椅子这个姿势是几何上确定的）。

两点定一条直线：true = a * measured + b。

用法
----
录一段 10 秒左右的视频：先站 4~5 秒别动，再坐到椅子上摆好姿势停 4~5 秒。

    python tools/depth_calib.py --video calib.mp4 --write-config

工具会把视频里所有帧的膝角聚成两类（站立/坐姿），取各自中位数，算出 a、b，
并把它们写进 config.yaml 的 pose 段。
"""

import argparse
import os
import re
import statistics as st
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pose_squat_coach.config import load_config
from pose_squat_coach.rules import create_engine
from pose_squat_coach.app import pick_person


def collect_angles(video, imgsz, cfg, model):
    """逐帧取"当前主导侧的膝角"（不计数，只要角度样本）。"""
    eng = create_engine("squat", cfg)
    eng.adaptive = False          # 不做自适应校准，避免阈值随姿势漂移
    eng.calibrating = False
    eng.calibrated = True

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频：{}".format(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    angles = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        eng._time = lambda t=idx / fps: t
        results = model.predict(frame, imgsz=imgsz, verbose=False)
        kp = None
        if results:
            kp, _area, _n, valid = pick_person(results[0])
            if not valid:
                kp = None
        _side, ang, _events = eng.update(kp)
        if ang is not None:
            angles.append(float(ang))
    cap.release()
    return angles


def two_clusters(angles):
    """一维 2-means：返回 (低簇中位, 高簇中位)。"""
    if len(angles) < 10:
        raise SystemExit("有效角度样本太少（{} 个），视频录长一点或让人完整入镜".format(len(angles)))
    lo, hi = min(angles), max(angles)
    low_c, high_c = lo + (hi - lo) * 0.25, lo + (hi - lo) * 0.75
    for _ in range(50):
        low = [a for a in angles if abs(a - low_c) <= abs(a - high_c)]
        high = [a for a in angles if abs(a - low_c) > abs(a - high_c)]
        if not low or not high:
            break
        new_low, new_high = st.median(low), st.median(high)
        if abs(new_low - low_c) < 1e-3 and abs(new_high - high_c) < 1e-3:
            break
        low_c, high_c = new_low, new_high
    return st.median(low), st.median(high)


def fit(measured_low, measured_high, true_low, true_high):
    """两点线性标定：true = a * measured + b。"""
    if abs(measured_high - measured_low) < 1e-6:
        raise SystemExit("两个姿势测出来一样，无法标定（人没动？）")
    a = (true_high - true_low) / (measured_high - measured_low)
    b = true_low - a * measured_low
    return a, b


def write_config(a, b, path):
    """只改动两行数值，保留 config.yaml 里其它注释与结构。"""
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    text, n1 = re.subn(r"(?m)^(\s*)depth_calib_a:.*$",
                       lambda m: "{}depth_calib_a: {:.4f}".format(m.group(1), a), text)
    text, n2 = re.subn(r"(?m)^(\s*)depth_calib_b:.*$",
                       lambda m: "{}depth_calib_b: {:.4f}".format(m.group(1), b), text)
    if n1 == 0 or n2 == 0:
        raise SystemExit("config.yaml 里找不到 depth_calib_a / depth_calib_b 两行，请手动填入")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("已写入 {}".format(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description="用站立 + 椅子坐姿给深度做两点标定")
    parser.add_argument("--video", required=True, help="含 站立 与 坐姿 两段的视频")
    parser.add_argument("--imgsz", type=int, default=None, help="默认用 config.yaml 的 runtime.imgsz")
    parser.add_argument("--stand", type=float, default=180.0, help="站立姿势的真实膝角")
    parser.add_argument("--sit", type=float, default=90.0, help="坐姿（小腿垂直、大腿水平）的真实膝角")
    parser.add_argument("--write-config", action="store_true", help="把结果写回 config.yaml")
    args = parser.parse_args(argv)

    cfg = load_config()
    imgsz = args.imgsz or int(cfg["runtime"].get("imgsz") or 640)
    from ultralytics import YOLO
    model = YOLO(cfg["model"]["path"])

    print("正在分析 {}（imgsz={}）…".format(args.video, imgsz))
    angles = collect_angles(args.video, imgsz, cfg, model)
    m_sit, m_stand = two_clusters(angles)
    print("有效角度样本 {} 帧".format(len(angles)))
    print("  低簇（应为坐姿） 中位 {:.1f}°".format(m_sit))
    print("  高簇（应为站立） 中位 {:.1f}°".format(m_stand))

    a, b = fit(m_sit, m_stand, args.sit, args.stand)
    print("\n标定：true = {:.4f} × measured {:+.4f}".format(a, b))
    for name, measured in (("坐姿", m_sit), ("站立", m_stand)):
        print("  {}：measured {:.1f}° -> true {:.1f}°".format(name, measured, a * measured + b))

    print("\n把这两行填进 config.yaml 的 pose 段（或加 --write-config 自动写）：")
    print("  depth_calib_a: {:.4f}".format(a))
    print("  depth_calib_b: {:.4f}".format(b))
    if args.write_config:
        write_config(a, b, os.path.join(ROOT, "config.yaml"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
