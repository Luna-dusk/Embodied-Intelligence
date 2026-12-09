# -*- coding: utf-8 -*-
"""深度指标稳健性分析（不引入新依赖）。

思路：同一段视频里，同一次深蹲的"物理深度"是固定的。把推理分辨率当扰动，
分别用 416 / 640 / 960 跑一遍，比较两个候选指标的读数：

  1. 膝角最小值（现用指标，3 点夹角，受大腿前缩/透视影响）
  2. 髋下降比   = (蹲底髋 y - 站立髋 y) / 站立腿长像素
     —— 只用髋/踝两个大关节，尺度归一化，理论上对距离不敏感

哪个指标在三种分辨率下读数稳定，哪个才适合喂给 LLM 和做深度分级。

用法：
    python tools/depth_metrics.py --video 素材视频.mp4 --imgsz 640
"""

import argparse
import os
import statistics as st
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pose_squat_coach.config import load_config
from pose_squat_coach.rules import create_engine
from pose_squat_coach.app import pick_person

HIP = (11, 12)      # 左髋 / 右髋
ANKLE = (15, 16)    # 左踝 / 右踝


def _joint_y(kp, pair, conf_thres=0.5):
    """取左右两侧中置信度更高的那个 y；都不够置信返回 None。"""
    best = None
    for idx in pair:
        x, y, conf = kp[idx]
        if float(conf) >= conf_thres and (best is None or float(conf) > best[1]):
            best = (float(y), float(conf))
    return best[0] if best is not None else None


def run(video, imgsz, cfg, model):
    eng = create_engine("squat", cfg)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    reps = []

    stand_leg_px = None          # 站立时 髋-踝 的像素长度
    stand_hip_y = None           # 站立时的髋 y（最近一次）
    rep_stand_hip_y = None       # 本次动作开始时的站立髋 y
    rep_bottom_hip_y = None      # 本次动作里最低的髋 y
    rep_bottom_ankle_y = None
    dbg = {"kp": 0, "hip": 0, "inrep": 0, "stand_set": 0, "bottom_set": 0}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vid_t = idx / fps
        idx += 1
        eng._time = lambda t=vid_t: t          # 视频时间，避免用墙钟

        results = model.predict(frame, imgsz=imgsz, verbose=False)
        kp = None
        if results:
            kp, _area, _n, valid = pick_person(results[0])
            if not valid:
                kp = None

        if kp is not None:
            dbg["kp"] += 1
            hip_y = _joint_y(kp, HIP)
            ankle_y = _joint_y(kp, ANKLE)
            if hip_y is not None and ankle_y is not None:
                dbg["hip"] += 1
                if not eng._in_rep:
                    stand_hip_y = hip_y
                    stand_leg_px = ankle_y - hip_y      # 图像 y 向下增大，腿长要取正
                    dbg["stand_set"] += 1
                else:
                    dbg["inrep"] += 1
                    if rep_stand_hip_y is None:
                        rep_stand_hip_y = stand_hip_y
                    if rep_bottom_hip_y is None or hip_y > rep_bottom_hip_y:
                        rep_bottom_hip_y = hip_y
                        rep_bottom_ankle_y = ankle_y
                        dbg["bottom_set"] += 1

        _side, _ang, events = eng.update(kp)
        for ev in events:
            if ev.get("type", "rep") != "rep":
                continue
            ratio = None
            if (rep_stand_hip_y is not None and rep_bottom_hip_y is not None
                    and stand_leg_px and stand_leg_px > 1e-6):
                ratio = (rep_bottom_hip_y - rep_stand_hip_y) / stand_leg_px
            reps.append({"angle": float(ev["min_angle"]), "ratio": ratio})
            rep_stand_hip_y = None
            rep_bottom_hip_y = None
            rep_bottom_ankle_y = None

    cap.release()
    print("  [debug]", dbg, "reps:", len(reps))
    return reps


def summarize(tag, reps):
    angles = [r["angle"] for r in reps]
    ratios = [r["ratio"] for r in reps if r["ratio"] is not None]
    line = "{}: n={:<3} 膝角 中位{:.1f}° 标准差{:.1f}".format(
        tag, len(reps), st.median(angles), st.pstdev(angles))
    if ratios:
        line += " | 髋下降比 中位{:.3f} 标准差{:.4f}".format(
            st.median(ratios), st.pstdev(ratios))
    print(line)
    return angles, ratios


def main(argv=None):
    parser = argparse.ArgumentParser(description="深度指标稳健性分析")
    parser.add_argument("--video", required=True)
    parser.add_argument("--imgsz", type=int, nargs="+", default=[416, 640, 960])
    args = parser.parse_args(argv)

    cfg = load_config()
    cfg["exercises"]["squat"]["min_rep_frames"] = 6
    from ultralytics import YOLO
    model = YOLO(cfg["model"]["path"])

    results = {}
    for imgsz in args.imgsz:
        reps = run(args.video, imgsz, cfg, model)
        results[imgsz] = summarize("imgsz={:<4}".format(imgsz), reps)

    print("\n跨分辨率稳定性（相对 640 的偏差，越小越可信）：")
    base_a = st.median(results[640][0]) if 640 in results and results[640][0] else None
    base_r = st.median(results[640][1]) if 640 in results and results[640][1] else None
    for imgsz, (angles, ratios) in results.items():
        if not angles:
            continue
        da = st.median(angles) - base_a if base_a else 0.0
        dr = (st.median(ratios) - base_r) if (ratios and base_r) else 0.0
        print("  {:<5} 膝角 {:+.1f}°   髋下降比 {:+.4f}".format(imgsz, da, dr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
