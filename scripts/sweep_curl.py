# -*- coding: utf-8 -*-
"""弯举阈值网格搜索（喂真实关键点，跑真实引擎）。

先录一遍关键点，再离线用不同的 (down, up) 重建引擎重放。
这样扫出来的数 = 程序真实会数的数。

用法：
    python tools/sweep_curl.py --video 素材视频（哑铃弯举）.mp4 --target 11
"""

import argparse
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pose_squat_coach.config import load_config
from pose_squat_coach.rules import create_engine
from pose_squat_coach.app import pick_person


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def record(video, model, conf, imgsz):
    """录下每帧（或 None）目标人物的关键点。"""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    seq = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        res = model.predict(frame, imgsz=imgsz, verbose=False)
        kp = None
        if res:
            kp, _a, _n, valid = pick_person(res[0], conf)
            if not valid:
                kp = None
        seq.append(kp)
    cap.release()
    return seq, fps


def replay(seq, fps, cfg, down, up, min_rep_sec=None):
    engine = create_engine("curl", cfg)
    engine.down_angle = float(down)
    engine.up_angle = float(up)
    if min_rep_sec is not None:
        engine.min_rep_sec = float(min_rep_sec)
    clock = Clock()
    engine._time = clock
    n = 0
    dt = 1.0 / fps
    for kp in seq:
        _s, _a, evs = engine.update(kp)
        n += sum(1 for e in evs if e.get("type", "rep") == "rep")
        clock.t += dt
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description="弯举阈值网格搜索")
    parser.add_argument("--video", required=True)
    parser.add_argument("--target", type=int, default=0, help="人工真值，用于标出正确组合")
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config()
    imgsz = args.imgsz or int(cfg["runtime"].get("imgsz") or 640)
    person_conf = float(cfg["runtime"].get("person_conf", 0.35))
    from ultralytics import YOLO
    model = YOLO(cfg["model"]["path"])

    print("录关键点中（person_conf={}）…".format(person_conf))
    seq, fps = record(args.video, model, person_conf, imgsz)
    valid = sum(1 for k in seq if k is not None)
    print("{} 帧，其中 {} 帧通过门槛（{:.1f}%）".format(len(seq), valid, 100 * valid / len(seq)))

    downs = [45, 50, 55, 60, 65, 70, 75]
    ups = [135, 140, 145, 150, 155, 160]
    print("\n引擎重放（行=down，列=up）：")
    print("  down\\up " + "".join("{:>6}".format(u) for u in ups))
    hits = []
    for d in downs:
        row = []
        for u in ups:
            n = replay(seq, fps, cfg, d, u)
            row.append(n)
            if args.target and n == args.target:
                hits.append((d, u))
        print("  {:>7} ".format(d) + "".join("{:>6}".format(n) for n in row))

    cur_d = cfg["exercises"]["curl"].get("down_angle")
    cur_u = cfg["exercises"]["curl"].get("up_angle")
    print("\n当前配置：down={} up={} -> {} 次".format(
        cur_d, cur_u, replay(seq, fps, cfg, cur_d, cur_u)))
    print("\n时长门槛扫描（down=60）：")
    print("  up \\ min_rep_sec " + "".join("{:>7}".format(m) for m in (0.3, 0.4, 0.5, 0.6, 0.8)))
    for u in (135, 140, 145, 150, 155):
        print("  {:>14} ".format(u) + "".join("{:>7}".format(replay(seq, fps, cfg, 60, u, m)) for m in (0.3, 0.4, 0.5, 0.6, 0.8)))

    if args.target:
        print("能数到 {} 次的组合：{}".format(args.target, hits or "无（需要别的改动）"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
