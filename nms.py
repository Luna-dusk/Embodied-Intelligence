# -*- coding: utf-8 -*-
"""手写 IoU / NMS / Soft-NMS（纯 numpy，顺序课 P5 的作业，也用于推理后处理理解）。

为什么手写：ultralytics 一份 NMS 藏在 C++/torch 里，面试问"抑制到底怎么做的"
只能背概念。这 40 行能跑、能测，也能解释 mAP 里"同一个目标被重复框出来"为什么扣分。
"""

from __future__ import annotations

import numpy as np


def iou(a, b) -> float:
    """两个框 (x1,y1,x2,y2) 的交并比。"""
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_thres=0.45) -> list:
    """贪心 NMS：按分数从高到低，压掉与已保留框 IoU 超阈值的框。返回保留下标。"""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = np.array([iou(boxes[i], boxes[j]) for j in rest])
        order = rest[ious <= float(iou_thres)]
    return keep


def soft_nms(boxes, scores, sigma=0.5, thresh=0.001, method="gaussian") -> list:
    """Soft-NMS：不直接删，而是按重叠度衰减分数（密集人群里比硬 NMS 少漏）。

    返回按最终分数降序的下标列表（已剔除衰减到 thresh 以下的框）。
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).astype(float).reshape(-1)
    if len(boxes) == 0:
        return []
    remaining = list(range(len(boxes)))
    result = []
    while remaining:
        idx = max(remaining, key=lambda k: scores[k])
        result.append(idx)
        remaining.remove(idx)
        if not remaining:
            break
        for j in list(remaining):
            overlap = iou(boxes[idx], boxes[j])
            if method == "linear":
                if overlap > 0.5:
                    scores[j] *= (1.0 - overlap)
            else:
                scores[j] *= np.exp(-(overlap ** 2) / float(sigma))
            if scores[j] < thresh:
                remaining.remove(j)
    result.sort(key=lambda k: scores[k], reverse=True)
    return result
