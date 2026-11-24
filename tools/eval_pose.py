# -*- coding: utf-8 -*-
"""模型对比评估：同一段视频跑两个权重，比较关键点质量与角度稳定性。

这是批次 C 的"验收尺"：微调前跑一次、微调后跑一次，看三项指标有没有改善。

指标
----
* 完整人形率：高置信关键点 >= 8 的帧占比（越高越好）
* 平均关键点置信度
* 膝角抖动：相邻帧膝角变化的中位数 / P95（越小越稳）
* 检测帧率 FPS

用法：
    python tools/eval_pose.py --video 素材视频.mp4 --model yolov8n-pose.pt
    python tools/eval_pose.py --video 素材视频.mp4 --model runs/pose/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import os
import statistics as st
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from pose_squat import pick_person


def knee_angle(kp):
    if min(kp[11][2], kp[13][2], kp[15][2]) < 0.5:
        return None
    ba = kp[11][:2] - kp[13][:2]
    bc = kp[15][:2] - kp[13][:2]
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-9
    cos = float(np.dot(ba, bc)) / denom
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, cos)))))


def evaluate(video, model, imgsz=640):
    from ultralytics import YOLO
    net = YOLO(model)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("打不开视频：{}".format(video))
    frames = 0
    full = 0
    confs = []
    angles = []
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        res = net.predict(frame, imgsz=imgsz, verbose=False)
        kp = pick_person(res[0])[0] if res else None
        if kp is None:
            angles.append(None)
            continue
        n_ok = int((kp[:, 2] >= 0.5).sum())
        confs.append(float(np.mean(kp[:, 2])))
        if n_ok >= 8:
            full += 1
        angles.append(knee_angle(kp))
    elapsed = time.perf_counter() - t0
    cap.release()

    jitter = [abs(b - a) for a, b in zip(angles, angles[1:])
              if a is not None and b is not None]
    jitter.sort()

    def pct(p):
        if not jitter:
            return 0.0
        return jitter[min(len(jitter) - 1, int(p * len(jitter)))]

    return {
        "model": os.path.basename(model),
        "frames": frames,
        "fps": round(frames / max(1e-6, elapsed), 1),
        "full_body_rate": round(full / max(1, frames), 3),
        "mean_kp_conf": round(st.mean(confs), 3) if confs else 0.0,
        "jitter_med": round(st.median(jitter), 2) if jitter else 0.0,
        "jitter_p95": round(pct(0.95), 2),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="关键点质量对比评估")
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", action="append", required=True, help="可传多个做对比")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)

    rows = [evaluate(args.video, m, args.imgsz) for m in args.model]
    header = "{:<28}{:>7}{:>8}{:>14}{:>14}{:>12}{:>12}".format(
        "model", "fps", "frames", "full_body_rate", "mean_kp_conf",
        "jitter_med", "jitter_p95")
    print(header)
    print("-" * len(header))
    for r in rows:
        print("{:<28}{:>7}{:>8}{:>14}{:>14}{:>12}{:>12}".format(
            r["model"], r["fps"], r["frames"], r["full_body_rate"],
            r["mean_kp_conf"], r["jitter_med"], r["jitter_p95"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
