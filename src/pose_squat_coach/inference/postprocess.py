# -*- coding: utf-8 -*-
"""YOLOv8-Pose ONNX/TensorRT 输出的前处理与后处理（纯 numpy）。"""

import numpy as np

from ..tracking.nms import nms
from .base import PoseFrame


def letterbox(image, size=640, color=(114, 114, 114)):
    """等比缩放到 ``size × size``，空白用灰边填充。返回 (图, 缩放比, 左填充, 上填充)。"""
    height, width = image.shape[:2]
    ratio = min(float(size) / max(1, height), float(size) / max(1, width))
    new_h, new_w = int(round(height * ratio)), int(round(width * ratio))
    resized = cv2_resize(image, new_w, new_h)
    pad_w = (size - new_w) // 2
    pad_h = (size - new_h) // 2
    canvas = np.full((size, size, 3), color, dtype=image.dtype)
    canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
    return canvas, ratio, pad_w, pad_h


def cv2_resize(image, width, height):
    """小封装，避免在本模块顶层 import cv2（便于纯 numpy 单测）。"""
    import cv2
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode_pose(output, conf_thres=0.35, iou_thres=0.45,
                ratio=1.0, pad_w=0, pad_h=0,
                orig_shape=None, n_kp=17):
    """把 YOLOv8-Pose 的原始输出解码成 :class:`PoseFrame`。

    ``output`` 形如 (1, 4+1+3*n_kp, N) 或 (N, 4+1+3*n_kp)；
    坐标在 letterbox 后的输入图上，返回时换算回原图。
    """
    pred = np.asarray(output)
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        return PoseFrame.empty()

    expected = 5 + 3 * n_kp
    if pred.shape[0] == expected and pred.shape[1] != expected:
        pred = pred.T
    if pred.shape[1] < expected:
        return PoseFrame.empty()

    boxes = pred[:, :4].astype(float).copy()
    scores = pred[:, 4].astype(float).copy()
    kpts = pred[:, 5:5 + 3 * n_kp].astype(float).reshape(-1, n_kp, 3).copy()

    keep = scores >= float(conf_thres)
    if not np.any(keep):
        return PoseFrame.empty()
    boxes, scores, kpts = boxes[keep], scores[keep], kpts[keep]

    # cx, cy, w, h -> x1, y1, x2, y2（仍在 letterbox 坐标）
    xyxy = np.empty_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0

    # 关键点置信度：ONNX 导出后可能是 logits，也可能已 sigmoid；按数值范围判断。
    kp_conf = kpts[:, :, 2]
    if kp_conf.size and (kp_conf.min() < 0.0 or kp_conf.max() > 1.0):
        kpts[:, :, 2] = _sigmoid(kp_conf)

    # 去掉 letterbox 的填充并缩放回原图
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_w) / max(1e-9, ratio)
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_h) / max(1e-9, ratio)
    kpts[:, :, 0] = (kpts[:, :, 0] - pad_w) / max(1e-9, ratio)
    kpts[:, :, 1] = (kpts[:, :, 1] - pad_h) / max(1e-9, ratio)

    if orig_shape is not None:
        height, width = orig_shape[:2]
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, width - 1)
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, height - 1)
        kpts[:, :, 0] = np.clip(kpts[:, :, 0], 0, width - 1)
        kpts[:, :, 1] = np.clip(kpts[:, :, 1], 0, height - 1)

    keep_idx = nms(xyxy, scores, iou_thres=iou_thres)
    if not keep_idx:
        return PoseFrame.empty()
    keep_idx = np.asarray(keep_idx, dtype=int)
    return PoseFrame(xyxy[keep_idx], scores[keep_idx], kpts[keep_idx])
