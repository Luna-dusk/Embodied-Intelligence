# -*- coding: utf-8 -*-
"""YOLO pose 标签的纯 numpy 工具（不依赖 cv2 / ultralytics，可单测）。

标签格式（ultralytics pose，每行一个人）：
    cls cx cy w h  px1 py1 v1 ... px17 py17 v17
坐标全部归一化到 [0, 1]；v=2 表示可见并参与训练，v=0 表示不参与。
"""

from __future__ import annotations

import numpy as np

# COCO-17 左右翻转时的关键点置换（训练时做水平翻转增强必须用这个）
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def keypoints_to_line(keypoints, box=None, cls=0, conf_thres=0.5,
                      img_w=1.0, img_h=1.0) -> str:
    """(17,3) 关键点 -> 一行 YOLO pose 标签。

    box 传入检测框 (x1,y1,x2,y2)（像素），不传则由关键点外接框推导。
    """
    pts = np.asarray(keypoints, dtype=float).reshape(-1, 3)
    if pts.shape[0] != 17:
        raise ValueError("需要 17 个关键点，拿到 {}".format(pts.shape[0]))
    norm = np.array([float(img_w), float(img_h)], dtype=float)
    xy = np.clip(pts[:, :2] / norm, 0.0, 1.0)
    vis = np.where(pts[:, 2] >= float(conf_thres), 2, 0)

    if box is None:
        x1, y1 = xy.min(axis=0)
        x2, y2 = xy.max(axis=0)
    else:
        bx1, by1, bx2, by2 = [float(v) for v in box]
        x1, x2 = np.clip(bx1 / img_w, 0, 1), np.clip(bx2 / img_w, 0, 1)
        y1, y2 = np.clip(by1 / img_h, 0, 1), np.clip(by2 / img_h, 0, 1)

    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
    parts = ["{}".format(int(cls)), "{:.6f}".format(cx), "{:.6f}".format(cy),
             "{:.6f}".format(w), "{:.6f}".format(h)]
    for (px, py), v in zip(xy, vis):
        parts += ["{:.6f}".format(px), "{:.6f}".format(py), "{}".format(int(v))]
    return " ".join(parts)


def line_to_keypoints(line, img_w=1.0, img_h=1.0):
    """一行标签 -> ((17,3) 关键点数组, 归一化框或 None)。反向操作用于校验。"""
    vals = line.split()
    if len(vals) < 5 + 17 * 3:
        raise ValueError("标签字段不足：{} 个".format(len(vals)))
    nums = [float(v) for v in vals[1:]]
    cx, cy, w, h = nums[:4]
    kp = np.zeros((17, 3), dtype=float)
    rest = nums[4:]
    for i in range(17):
        kp[i, 0] = rest[i * 3] * img_w
        kp[i, 1] = rest[i * 3 + 1] * img_h
        kp[i, 2] = 2.0 if rest[i * 3 + 2] >= 1 else 0.0
    box = ((cx - w / 2) * img_w, (cy - h / 2) * img_h,
           (cx + w / 2) * img_w, (cy + h / 2) * img_h)
    return kp, box


def keypoint_count_ok(keypoints, conf_thres=0.5) -> int:
    """高置信关键点个数（用来判断这一帧值不值得当训练样本）。"""
    pts = np.asarray(keypoints, dtype=float)
    return int((pts[:, 2] >= conf_thres).sum())
