# -*- coding: utf-8 -*-
"""把一段视频做成 YOLO pose 训练集（伪标签）+ 挑出最该人工修正的难帧。

为什么这样设计
--------------
从零标 17 个关键点成本极高，而"用现模型自动打标 + 人工只改最差的几十帧"
是实践中最划算的闭环：
  1. 抽样若干帧，用 `yolov8n-pose` 伪标注（YOLO pose 格式）；
  2. 按"关键点缺失 + 置信度低 + 相邻帧角度跳变"给每帧打分；
  3. 分数最差的 N 帧单独导出到 `hard/`，你在 labelme / X-AnyLabeling 里只改这些；
  4. 改完把标签覆盖回 `labels/`，再训练。

用法：
    python tools/make_pose_dataset.py --video 素材视频.mp4 --out datasets/squat_pose
    python tools/make_pose_dataset.py --video a.mp4 --video b.mp4 --max-frames 300 --hard 40
"""

import argparse
import csv
import math
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from pose_squat_coach.rules.labels import FLIP_IDX, keypoints_to_line
from pose_squat_coach.app import pick_person

LEFT = (11, 13, 15)


def knee_angle(kp):
    """左腿膝角；关键点不够置信返回 None。"""
    if min(kp[11][2], kp[13][2], kp[15][2]) < 0.5:
        return None
    ba = kp[11][:2] - kp[13][:2]
    bc = kp[15][:2] - kp[13][:2]
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-9
    cos = float(np.dot(ba, bc)) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def main(argv=None):
    parser = argparse.ArgumentParser(description="视频 -> YOLO pose 训练集（伪标签）")
    parser.add_argument("--video", action="append", required=True, help="可重复传入多段")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--model", default="yolov8n-pose.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=300, help="每段视频最多抽多少帧")
    parser.add_argument("--hard", type=int, default=40, help="导出多少张难帧给人改")
    parser.add_argument("--conf", type=float, default=0.5, help="关键点可见阈值")
    args = parser.parse_args(argv)

    from ultralytics import YOLO
    model = YOLO(args.model)

    img_dir = os.path.join(args.out, "images", "train")
    val_dir = os.path.join(args.out, "images", "val")
    lab_dir = os.path.join(args.out, "labels", "train")
    lab_val_dir = os.path.join(args.out, "labels", "val")
    hard_dir = os.path.join(args.out, "hard")
    for d in (img_dir, val_dir, lab_dir, lab_val_dir, hard_dir):
        os.makedirs(d, exist_ok=True)

    scored = []            # (score, img_path, label_text, note)
    saved = 0
    for video in args.video:
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print("[跳过] 打不开 {}".format(video))
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        stride = max(1, total // max(1, args.max_frames))
        stem = os.path.splitext(os.path.basename(video))[0]
        idx = 0
        prev_angle = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride:
                continue
            h, w = frame.shape[:2]
            res = model.predict(frame, imgsz=args.imgsz, verbose=False)
            if not res:
                prev_angle = None
                continue
            kp, _area, _n, valid = pick_person(res[0])
            if kp is None or not valid:
                prev_angle = None
                continue
            angle = knee_angle(kp)
            jitter = abs(angle - prev_angle) if (angle is not None and prev_angle is not None) else 0.0
            prev_angle = angle

            n_ok = int((kp[:, 2] >= args.conf).sum())
            mean_conf = float(np.mean(kp[:, 2]))
            score = (17 - n_ok) * 0.5 + (1.0 - mean_conf) * 6.0 + min(30.0, jitter) * 0.1

            name = "{}_{:05d}".format(stem, idx)
            img_path = os.path.join(img_dir, name + ".jpg")
            cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            label = keypoints_to_line(kp, box=None, conf_thres=args.conf, img_w=w, img_h=h)
            with open(os.path.join(lab_dir, name + ".txt"), "w", encoding="utf-8") as fh:
                fh.write(label + "\n")
            scored.append((score, img_path, label, "n_kp={} conf={:.2f} jitter={:.0f}".format(
                n_ok, mean_conf, jitter)))
            saved += 1
        cap.release()

    if not saved:
        print("没抽到可用帧（人没完整入镜？）")
        return 1

    # 9:1 划分：按文件名哈希，保证同一段视频两边的分布接近
    moved_val = 0
    for score, img_path, label, note in scored:
        if hash(os.path.basename(img_path)) % 10 == 0:
            base = os.path.splitext(os.path.basename(img_path))[0]
            shutil.move(img_path, os.path.join(val_dir, base + ".jpg"))
            shutil.move(os.path.join(lab_dir, base + ".txt"), os.path.join(lab_val_dir, base + ".txt"))
            moved_val += 1

    # 难帧：分数最高（最差）的 N 张，连图带标签放一起，方便直接改
    scored.sort(key=lambda x: -x[0])
    for score, img_path, label, note in scored[:max(0, args.hard)]:
        base = os.path.splitext(os.path.basename(img_path))[0]
        src_img = img_path if os.path.exists(img_path) else os.path.join(val_dir, base + ".jpg")
        if os.path.exists(src_img):
            shutil.copy2(src_img, os.path.join(hard_dir, base + ".jpg"))
        with open(os.path.join(hard_dir, base + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(label + "\n")

    with open(os.path.join(args.out, "hard_frames.csv"), "w", newline="",
              encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["score", "frame", "note"])
        for score, img_path, _label, note in scored[:max(0, args.hard)]:
            writer.writerow([round(score, 2), os.path.basename(img_path), note])

    data = {
        "path": os.path.abspath(args.out).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [17, 3],
        "flip_idx": FLIP_IDX,
        "names": {0: "person"},
    }
    import yaml
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)

    print("完成：{} 帧入库（train {} / val {}），难帧 {} 张 -> {}".format(
        saved, saved - moved_val, moved_val, min(args.hard, saved), hard_dir))
    print("数据配置：{}".format(os.path.join(args.out, "data.yaml")))
    print("下一步：人工修正 hard/ 里的图与 txt，再跑训练命令（见 README）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
