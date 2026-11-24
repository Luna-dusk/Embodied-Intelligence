# -*- coding: utf-8 -*-
"""把 X-AnyLabeling 的人工修正（.json）导回 YOLO pose 数据集，并做一次标签体检。

X-AnyLabeling 的 pose 标注存的是"一个 rectangle + 17 个 point 形状"，
不直接是 YOLO txt，所以要转换一次。

用法：
    # 1) 导回数据集（会覆盖对应帧的伪标签）
    python tools/import_xany_labels.py --json-dir datasets/squat_pose/hard \
        --dataset datasets/squat_pose

    # 2) 只做体检，不写文件
    python tools/import_xany_labels.py --json-dir datasets/squat_pose/hard \
        --dataset datasets/squat_pose --check-only
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# COCO-17 的名字与顺序（YOLO pose 的下标必须按这个来）
COCO_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
NAME_TO_IDX = {n: i for i, n in enumerate(COCO_NAMES)}


def parse_json(path):
    """X-AnyLabeling json -> (bbox, kps(17,2 或 nan), img_w, img_h)。"""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    w = float(data.get("imageWidth") or 0)
    h = float(data.get("imageHeight") or 0)
    box = None
    kps = np.full((17, 2), np.nan)
    seen = []
    for shape in data.get("shapes", []):
        stype = shape.get("shape_type")
        label = shape.get("label")
        pts = shape.get("points") or []
        if stype == "rectangle" and box is None and pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            box = (min(xs), min(ys), max(xs), max(ys))
        elif stype == "point" and label in NAME_TO_IDX and len(pts) == 1:
            kps[NAME_TO_IDX[label]] = (pts[0][0], pts[0][1])
            seen.append(label)
    return box, kps, w, h, seen


def to_yolo_line(box, kps, w, h, conf_thres=0.0, box_margin=0.0):
    """生成 YOLO pose 一行；缺失的关键点写 (0,0,0) 且不参与训练。

    box_margin > 0 时忽略 json 里的框，改用"关键点外接框 + margin 边距"重算 ——
    XYZ 工具导出的框通常比人宽 1.6 倍，训练检测分支时会学成松框。
    """
    norm = np.array([w, h], dtype=float)
    if box_margin > 0:
        valid = kps[~np.isnan(kps[:, 0])]
        x1, y1 = valid.min(axis=0)
        x2, y2 = valid.max(axis=0)
        mx = (x2 - x1) * box_margin
        my = (y2 - y1) * box_margin
        x1, x2 = max(0.0, x1 - mx), min(w, x2 + mx)
        y1, y2 = max(0.0, y1 - my), min(h, y2 + my)
    elif box is None:
        valid = kps[~np.isnan(kps[:, 0])]
        x1, y1 = valid.min(axis=0)
        x2, y2 = valid.max(axis=0)
    else:
        x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = max(1e-6, (x2 - x1) / w), max(1e-6, (y2 - y1) / h)
    parts = ["0", "{:.6f}".format(cx), "{:.6f}".format(cy),
             "{:.6f}".format(bw), "{:.6f}".format(bh)]
    for i in range(17):
        x, y = kps[i]
        if np.isnan(x):
            parts += ["0", "0", "0"]
        else:
            parts += ["{:.6f}".format(min(1.0, max(0.0, x / w))),
                      "{:.6f}".format(min(1.0, max(0.0, y / h))), "2"]
    return " ".join(parts)


def label_stats(kps, box, w, h):
    """单帧体检指标：大腿/小腿段长比、左右对称性、框的松紧。"""
    out = {}
    if not (np.isnan(kps[11, 0]) or np.isnan(kps[13, 0]) or np.isnan(kps[15, 0])):
        out["thigh_l"] = float(np.linalg.norm(kps[11] - kps[13]))
        out["shin_l"] = float(np.linalg.norm(kps[13] - kps[15]))
    if not (np.isnan(kps[12, 0]) or np.isnan(kps[14, 0]) or np.isnan(kps[16, 0])):
        out["thigh_r"] = float(np.linalg.norm(kps[12] - kps[14]))
        out["shin_r"] = float(np.linalg.norm(kps[14] - kps[16]))
    valid = kps[~np.isnan(kps[:, 0])]
    if len(valid) and box is not None:
        kx1, ky1 = valid.min(axis=0)
        kx2, ky2 = valid.max(axis=0)
        kp_area = max(1.0, (kx2 - kx1) * (ky2 - ky1))
        box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        out["box_ratio"] = box_area / kp_area
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="导回 X-AnyLabeling 修正 + 标签体检")
    parser.add_argument("--json-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--box-margin", type=float, default=0.06,
                        help="按关键点外接框重算 bbox 时的边距（0 = 用 json 里的框）")
    args = parser.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.json_dir, "*.json")))
    if not files:
        print("没找到 .json，确认一下 X-AnyLabeling 是不是把标注存在这个目录")
        return 1

    written, skipped, issues = 0, 0, []
    ratios, box_ratios, missing = [], [], []
    for path in files:
        box, kps, w, h, seen = parse_json(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        n_missing = int(np.isnan(kps[:, 0]).sum())
        if n_missing:
            missing.append((stem, n_missing))
        if w <= 0 or h <= 0:
            issues.append((stem, "json 里没有 imageWidth/Height"))
            skipped += 1
            continue
        stats = label_stats(kps, box, w, h)
        if "thigh_l" in stats and "shin_l" in stats and stats["shin_l"] > 1:
            ratios.append(stats["thigh_l"] / stats["shin_l"])
        if "box_ratio" in stats:
            box_ratios.append(stats["box_ratio"])

        if args.check_only:
            continue
        line = to_yolo_line(box, kps, w, h, box_margin=args.box_margin)
        img = None
        for split in ("train", "val"):
            cand = os.path.join(args.dataset, "images", split, stem + ".jpg")
            if os.path.exists(cand):
                img = split
                break
        if img is None:
            issues.append((stem, "数据集里找不到对应图片"))
            skipped += 1
            continue
        out = os.path.join(args.dataset, "labels", img, stem + ".txt")
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
        written += 1

    print("解析 {} 个 json；写入 {} 个标签；跳过 {}".format(len(files), written, skipped))
    if ratios:
        print("大腿/小腿 段长比：中位 {:.2f}，范围 [{:.2f}, {:.2f}]（人体参考约 1.0-1.2）".format(
            st.median(ratios), min(ratios), max(ratios)))
    if box_ratios:
        print("框松紧（框面积 / 关键点外接框面积）：中位 {:.2f}，最大 {:.2f}"
              "（越接近 1 越贴合）".format(st.median(box_ratios), max(box_ratios)))
    if missing:
        print("有点缺失的文件 {} 个：{}".format(
            len(missing), ", ".join("{}缺{}个".format(s, n) for s, n in missing[:5])))
    if issues:
        print("问题：")
        for stem, why in issues[:10]:
            print("  - {}: {}".format(stem, why))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
