# -*- coding: utf-8 -*-
"""哑铃弯举阈值标定：用**真实引擎**离线重放，扫 (down, up) 组合。

做法
----
1. 逐帧用引擎同口径记录主导侧肘角，存成 CSV；
2. 用严格标准数"物理上发生了多少次"（角度 <70° 后再回到 >130°，间隔 >=0.4s）；
3. 把记录到的角度重建成合成关键点，喂给真正的 CurlRuleEngine（带 Hampel、
   min_rep_sec、帧数门槛、择侧粘性），扫不同阈值看计数。

这样扫出来的数就是引擎真实会数的数，而不是另一套简化逻辑的估计。

用法：
    python tools/curl_tune.py --video 素材视频（哑铃弯举）.mp4
"""

import argparse
import csv
import math
import os
import statistics as st
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pose_squat_coach.config import load_config
from pose_squat_coach.rules.base import joint_angle
from pose_squat_coach.rules.curl import CurlRuleEngine
from pose_squat_coach.app import pick_person

FPS = 30.0
DT = 1.0 / FPS


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt=DT):
        self.t += dt


def record(video, imgsz, model):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频：{}".format(video))
    joints = CurlRuleEngine.joints
    series = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model.predict(frame, imgsz=imgsz, verbose=False)
        kp = None
        if results:
            kp, _a, _n, _v = pick_person(results[0])
        if kp is None:
            series.append(None)
            continue
        left, lc = joint_angle(kp, *joints[0][1:], 0.5)
        right, rc = joint_angle(kp, *joints[1][1:], 0.5)
        if left is None and right is None:
            series.append(None)
        elif right is None or (left is not None and (lc or 0) >= (rc or 0)):
            series.append(left)
        else:
            series.append(right)
    cap.release()
    return series


def kp_from_angle(angle_deg, scale=80.0):
    """按给定肘角造一副关键点：肩在肘正上方，腕按角度摆开（与测试夹具同构）。"""
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[:, 2] = 0.9
    for side, (sh, el, wr) in enumerate(((5, 7, 9), (6, 8, 10))):
        ex, ey = 300.0 + side * 120.0, 400.0
        th = math.radians(angle_deg)
        kp[sh] = (ex, ey - scale, 0.9)
        kp[el] = (ex, ey, 0.9)
        kp[wr] = (ex + scale * math.sin(th), ey - scale * math.cos(th), 0.9)
    return kp


def run_engine(vals, down, up, min_rep_sec=0.6, min_rep_frames=6):
    """用真实引擎重放角度序列，返回计数。"""
    engine = CurlRuleEngine(down_angle=down, up_angle=up, min_rep_sec=min_rep_sec,
                            min_rep_frames=min_rep_frames, time_fn=FakeClock())
    clock = engine._time
    count = 0
    for v in vals:
        if v is None:
            engine.update(None)
            clock.advance(DT)
            continue
        _s, _a, events = engine.update(kp_from_angle(v))
        count += sum(1 for e in events if e.get("type", "rep") == "rep")
        clock.advance(DT)
    return count


def physical_reps(vals, low=70.0, high=130.0, min_gap_sec=0.4):
    """按物理定义数：角度跌破 low 之后再回到 high 之上算一次。"""
    count = 0
    armed = False
    last_ts = -1e9
    for i, v in enumerate(vals):
        if v is None:
            continue
        ts = i * DT
        if v < low:
            armed = True
        elif v > high and armed:
            if ts - last_ts >= min_gap_sec:
                count += 1
                last_ts = ts
            armed = False
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description="弯举阈值标定（真实引擎重放）")
    parser.add_argument("--video", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--csv", default="", help="把逐帧角度存成 CSV")
    args = parser.parse_args(argv)

    cfg = load_config()
    from ultralytics import YOLO
    model = YOLO(cfg["model"]["path"])
    print("分析 {} …".format(os.path.basename(args.video)))
    vals = record(args.video, args.imgsz, model)
    valid = [v for v in vals if v is not None]
    print("有效角度帧 {}/{}，范围 {:.0f}°~{:.0f}°，中位 {:.0f}°".format(
        len(valid), len(vals), min(valid), max(valid), st.median(valid)))

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "t", "elbow_angle"])
            for i, v in enumerate(vals):
                w.writerow([i, round(i * DT, 3), "" if v is None else round(float(v), 1)])
        print("角度序列已存：{}".format(args.csv))

    for low, high in ((70, 130), (60, 140), (80, 120)):
        print("物理动作数（跌破{}°/回到{}°）：{}".format(low, high,
                                                  physical_reps(vals, low, high)))

    print("\n真实引擎重放（行=down，列=up）：")
    ups = [130, 140, 150, 160, 170]
    print("  down\\up " + "".join("{:>6}".format(u) for u in ups))
    best = None
    for down in (40, 45, 50, 55, 60, 65, 70):
        row = []
        for up in ups:
            n = run_engine(vals, down, up)
            row.append(n)
        print("  {:>7} ".format(down) + "".join("{:>6}".format(n) for n in row))
    print("\n当前配置 down=50 up=150 -> {} 次".format(run_engine(vals, 50, 150)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
